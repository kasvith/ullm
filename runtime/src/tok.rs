// BPE tokenizer driven by a HF tokenizer.json. Two flavours:
//  byte-level (GPT-2 / Llama 3 / Qwen / SmolLM): vocab strings are bytes mapped to printable chars
//  sentencepiece-style (Llama 2 / TinyLlama / Mistral v0.1): "▁" is space, unknown chars fall back to <0xNN>
// Regex pre-tokenization runs on the host's RegExp (host_split): patterns come verbatim from tokenizer.json.
use crate::json::J;
use std::collections::HashMap;

const GPT2_SPLIT: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub struct Tok {
    pub vocab: Vec<Vec<u8>>,                 // id -> decoded bytes
    ids: HashMap<Vec<u8>, u32>,              // encoding key -> id (byte-level: raw bytes, sp: utf-8 with ' ' for ▁)
    merges: HashMap<(u32, u32), (u32, u32)>, // (a, b) -> (rank, merged id)
    pub special: Vec<(String, u32, bool, bool)>, // added tokens: text, id, lstrip, rstrip (they eat the whitespace there)
    byte_id: [u32; 256], // byte-level: single-byte token; sp: <0xNN>. u32::MAX = absent (dropped)
    splits: Vec<String>, // regex pre-tokenizers, applied in order (Isolated)
    sp: bool,
    prepend: Prepend,
    ignore_merges: bool,
    unk: Option<u32>,
}

// sentencepiece dummy prefix: "▁" (a space in our key space) put before text segments
#[derive(PartialEq)]
enum Prepend {
    No,
    Always,                 // Prepend normalizer: every segment between added tokens
    Meta { first: bool },   // Metaspace: only if not already starting with ▁; `first`: only at the start of the text
}

// GPT-2 bytes_to_unicode: byte -> printable char
fn byte_chars() -> [char; 256] {
    let mut m = ['\0'; 256];
    let mut n = 0;
    for b in 0..256u32 {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        m[b as usize] = char::from_u32(if keep {
            b
        } else {
            n += 1;
            255 + n
        })
        .unwrap();
    }
    m
}

fn kind(j: &J) -> &str {
    if j.is_null() { "" } else { j.get("type").str() }
}

// flatten Sequence { pretokenizers | normalizers } into a list
fn flat<'a>(j: &'a J, key: &str) -> Vec<&'a J> {
    match kind(j) {
        "" => vec![],
        "Sequence" => j.get(key).arr().iter().flat_map(|x| flat(x, key)).collect(),
        _ => vec![j],
    }
}

impl Tok {
    /// `cfg`: tokenizer_config.json, if any. Only its `legacy` flag is read.
    pub fn new(t: &J, cfg: Option<&J>) -> Tok {
        let m = t.get("model");
        assert!(m.get("type").str() == "BPE", "tokenizer: only BPE models supported");
        let sp = matches!(m.get("byte_fallback"), J::Bool(true));

        let mut rev = [0u8; 324];
        for (b, c) in byte_chars().iter().enumerate() {
            rev[*c as usize] = b as u8;
        }
        // vocab string -> encoding key bytes
        let key = |s: &str| -> Vec<u8> {
            if sp { s.replace('▁', " ").into_bytes() } else { s.chars().map(|c| rev.get(c as usize).copied().unwrap_or(b'?')).collect() }
        };

        let mut vocab = Vec::new();
        let mut ids = HashMap::new();
        let mut byte_id = [u32::MAX; 256];
        for (s, id) in m.get("vocab").obj() {
            let id = id.num() as u32;
            let fallback = sp && s.len() == 6 && s.starts_with("<0x") && s.ends_with('>');
            let bytes = match fallback {
                true => vec![u8::from_str_radix(&s[3..5], 16).unwrap()],
                false => key(s),
            };
            if fallback {
                byte_id[bytes[0] as usize] = id;
            } else {
                if !sp && bytes.len() == 1 {
                    byte_id[bytes[0] as usize] = id;
                }
                ids.insert(bytes.clone(), id);
            }
            if vocab.len() <= id as usize {
                vocab.resize(id as usize + 1, Vec::new());
            }
            vocab[id as usize] = bytes;
        }

        let mut special = Vec::new();
        for a in t.get("added_tokens").arr() {
            let id = a.get("id").num() as usize;
            let s = a.get("content").str().to_string();
            if vocab.len() <= id {
                vocab.resize(id + 1, Vec::new());
            }
            vocab[id] = s.clone().into_bytes();
            special.push((s, id as u32, matches!(a.get("lstrip"), J::Bool(true)), matches!(a.get("rstrip"), J::Bool(true))));
        }
        special.sort_by_key(|(s, ..)| std::cmp::Reverse(s.len())); // longest match first

        let mut merges = HashMap::new();
        for (rank, mj) in m.get("merges").arr().iter().enumerate() {
            let (a, b) = match mj {
                J::Arr(p) => (key(p[0].str()), key(p[1].str())),
                _ => {
                    let (a, b) = mj.str().split_once(' ').unwrap();
                    (key(a), key(b))
                }
            };
            let ab = [&a[..], &b[..]].concat();
            if let (Some(&ia), Some(&ib), Some(&iab)) = (ids.get(&a), ids.get(&b), ids.get(&ab)) {
                merges.insert((ia, ib), (rank as u32, iab));
            }
        }

        let mut splits = Vec::new();
        let mut prepend = Prepend::No;
        for p in flat(t.get("pre_tokenizer"), "pretokenizers") {
            match kind(p) {
                "Split" => {
                    // Removed + invert (Phi-4) keeps the matches: Isolated, as its pattern matches every character.
                    // ponytail: a gap no alternative matches would be kept, not dropped
                    let inv = matches!(p.get("invert"), J::Bool(true));
                    assert!(matches!((p.get("behavior").str(), inv), ("Isolated", false) | ("Removed", true)), "tokenizer: Split must be Isolated");
                    let pat = p.get("pattern");
                    splits.push(match pat.get("Regex") {
                        J::Str(r) => r.clone(),
                        _ => pat.get("String").str().chars().map(|c| format!("\\u{{{:x}}}", c as u32)).collect(),
                    });
                }
                "ByteLevel" => {
                    if !matches!(p.get("use_regex"), J::Bool(false)) {
                        splits.push(GPT2_SPLIT.into());
                    }
                }
                "Digits" => splits.push(if matches!(p.get("individual_digits"), J::Bool(true)) { r"\p{N}" } else { r"\p{N}+" }.into()),
                "Metaspace" => {
                    let scheme = p.get("prepend_scheme");
                    let scheme = if scheme.is_null() { "always" } else { scheme.str() };
                    if scheme != "never" {
                        prepend = Prepend::Meta { first: scheme == "first" };
                    }
                    if !matches!(p.get("split"), J::Bool(false)) {
                        splits.push(r"\u0020?[^\u0020]*".into()); // split before each ▁ (MergedWithNext)
                    }
                }
                other => panic!("tokenizer: pre_tokenizer {other} not supported"),
            }
        }
        for n in flat(t.get("normalizer"), "normalizers") {
            match kind(n) {
                "Prepend" => prepend = Prepend::Always,
                "Replace" | "NFC" => {} // ponytail: NFC skipped (prompts are almost always NFC already)
                other => panic!("tokenizer: normalizer {other} not supported"),
            }
        }

        let unk = match m.get("unk_token") {
            J::Str(s) => ids.get(&key(s)).copied(),
            _ => None,
        };
        // transformers v5 rebuilds sentencepiece-style tokenizers with legacy=false as Metaspace(prepend_scheme=first),
        // ignoring tokenizer.json's Prepend normalizer. Match it: it is what users of these models get.
        if sp && prepend == Prepend::Always && cfg.is_some_and(|c| matches!(c.get("legacy"), J::Bool(false))) {
            prepend = Prepend::Meta { first: true };
        }
        let ignore_merges = matches!(m.get("ignore_merges"), J::Bool(true));
        Tok { vocab, ids, merges, special, byte_id, splits, sp, prepend, ignore_merges, unk }
    }

    /// An added token's id
    pub fn id(&self, s: &str) -> Option<u32> {
        self.special.iter().find(|t| t.0 == s).map(|t| t.1)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // earliest added token; specials are sorted longest-first so ties pick the longest
            let hit = self.special.iter().filter_map(|(s, id, l, r)| rest.find(s.as_str()).map(|p| (p, s.len(), *id, *l, *r))).min_by_key(|h| h.0);
            let (p, n, id, l, r) = hit.unwrap_or((rest.len(), 0, 0, false, false));
            let before = if l { rest[..p].trim_end() } else { &rest[..p] };
            if !before.is_empty() {
                self.plain(before, rest.len() == text.len(), &mut out);
            }
            if n > 0 {
                out.push(id);
            }
            rest = &rest[p + n..];
            if r {
                rest = rest.trim_start();
            }
        }
        out
    }

    fn plain(&self, s: &str, at_start: bool, out: &mut Vec<u32>) {
        let owned;
        let pre = match self.prepend {
            Prepend::No => false,
            Prepend::Always => true,
            Prepend::Meta { first } => !s.starts_with(' ') && (at_start || !first),
        };
        let s = if pre {
            owned = format!(" {s}");
            &owned
        } else {
            s
        };
        let mut pieces = vec![s];
        for re in &self.splits {
            pieces = pieces.iter().flat_map(|p| crate::split(re, p)).collect();
        }
        for p in pieces {
            self.bpe(p, out);
        }
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        if self.ignore_merges
            && let Some(&id) = self.ids.get(piece.as_bytes())
        {
            return out.push(id);
        }
        let mut s: Vec<u32> = Vec::with_capacity(piece.len());
        if self.sp {
            for c in piece.chars() {
                let mut b = [0; 4];
                let b = c.encode_utf8(&mut b).as_bytes();
                match self.ids.get(b) {
                    Some(&id) => s.push(id),
                    None => b.iter().for_each(|&x| s.push(self.byte_id[x as usize])),
                }
            }
        } else {
            s.extend(piece.bytes().map(|b| self.byte_id[b as usize]));
        }
        if let Some(unk) = self.unk {
            s.iter_mut().filter(|i| **i == u32::MAX).for_each(|i| *i = unk);
        }
        s.retain(|&i| i != u32::MAX); // bytes with no token: dropped, as HF does without unk
        // ponytail: O(n^2) merge loop per piece; fine for prompts, use a heap for huge inputs
        while let Some((_, i, id)) = s
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(rank, id)| (rank, i, id)))
            .min()
        {
            s[i] = id;
            s.remove(i + 1);
        }
        out.extend(s);
    }
}
