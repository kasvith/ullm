// unllm: LLM inference runtime in wasm. The host (host.js) is a dumb syscall layer:
// named files in, GPU buffers/kernels/dispatches out, plus its RegExp engine for tokenizer splits.
// Everything model-specific lives here.
mod json;
mod tok;

use json::J;
use std::collections::HashMap;

#[link(wasm_import_module = "host")]
unsafe extern "C" {
    fn host_log(p: *const u8, n: usize);
    fn host_split(re: *const u8, re_n: usize, s: *const u8, s_n: usize, ends: *mut u32) -> usize;
    fn file_find(name: *const u8, n: usize) -> i32;
    fn file_len(f: u32) -> f64;
    fn file_read(f: u32, off: f64, p: *mut u8, n: usize);
    fn gpu_buf(size: f64) -> u32;
    fn gpu_write(b: u32, off: u32, p: *const u8, n: usize);
    fn gpu_upload(b: u32, f: u32, off: f64, n: f64);
    fn gpu_kernel(p: *const u8, n: usize) -> u32;
    fn gpu_bind(k: u32, bufs: *const u32, n: usize) -> u32;
    fn gpu_run(prog: *const u32, n: usize);
    fn gpu_read(b: u32, p: *mut u8, n: usize);
}

fn log(s: &str) {
    unsafe { host_log(s.as_ptr(), s.len()) }
}

/// Split s into pieces with a JS regex (matches and the gaps between them, in order).
fn split<'a>(re: &str, s: &'a str) -> Vec<&'a str> {
    let mut ends = vec![0u32; s.len()];
    let n = unsafe { host_split(re.as_ptr(), re.len(), s.as_ptr(), s.len(), ends.as_mut_ptr()) };
    let mut a = 0;
    ends[..n]
        .iter()
        .map(|&e| {
            let p = &s[a..e as usize];
            a = e as usize;
            p
        })
        .collect()
}

fn file(name: &str) -> Option<u32> {
    let f = unsafe { file_find(name.as_ptr(), name.len()) };
    (f >= 0).then_some(f as u32)
}

fn read(f: u32, off: f64, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    unsafe { file_read(f, off, v.as_mut_ptr(), n) };
    v
}

fn read_json(name: &str) -> Option<J> {
    let f = file(name)?;
    Some(json::parse(&read(f, 0.0, unsafe { file_len(f) } as usize)))
}

fn buf(size: u32) -> u32 {
    unsafe { gpu_buf(size as f64) }
}

// WGSL for reading weight pairs of a given safetensors dtype: `WT` storage element, `unpack` -> 2 x f32
fn dtype_wgsl(dtype: &str) -> &'static str {
    match dtype {
        "BF16" => "alias WT = u32;\nfn unpack(w: u32) -> vec2f { return vec2f(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u)); }",
        "F16" => "alias WT = u32;\nfn unpack(w: u32) -> vec2f { return unpack2x16float(w); }",
        "F32" => "alias WT = vec2u;\nfn unpack(w: vec2u) -> vec2f { return bitcast<vec2f>(w); }",
        d => panic!("weights: dtype {d} not supported"),
    }
}

struct Tensor {
    file: u32,
    off: f64,
    len: f64,
    dtype: String,
    shape: Vec<u32>,
}

#[derive(Clone, Copy)]
struct W {
    buf: u32,
    ty: &'static str, // dtype_wgsl prelude
}

struct Rt {
    tok: tok::Tok,
    kernels: HashMap<String, u32>,
    prog: Vec<[u32; 4]>, // (bind group, x, y, z) replayed every token
    params: u32,         // [pos, token]
    logits_buf: u32,
    logits: Vec<f32>,
    hist: Vec<u32>, // tokens of the context; KV is computed for hist[..pos]
    pos: usize,
    ctx: usize,
    eos: Vec<u32>,
    rng: u64,
    inbuf: Vec<u8>,
    out: Vec<u8>,
}

impl Rt {
    fn kernel(&mut self, src: &str, head: &str) -> u32 {
        let code = format!("{head}\n{src}");
        if let Some(&k) = self.kernels.get(&code) {
            return k;
        }
        let k = unsafe { gpu_kernel(code.as_ptr(), code.len()) };
        self.kernels.insert(code, k);
        k
    }
    fn op(&mut self, k: u32, bufs: &[u32], x: u32, y: u32) {
        let bg = unsafe { gpu_bind(k, bufs.as_ptr(), bufs.len()) };
        self.prog.push([bg, x, y, 1]);
    }
    fn matvec(&mut self, w: W, bias: Option<W>, x: u32, y: u32, rows: u32, cols: u32, add: bool) {
        let mut head = format!("const ROWS = {rows}u; const C2 = {}u; const ADD = {add};\n{}\n", cols / 2, w.ty);
        let mut bufs = vec![w.buf, x, y];
        match bias {
            Some(b) => {
                assert!(b.ty == w.ty, "bias dtype differs from weight dtype");
                head += "@group(0) @binding(3) var<storage, read> B: array<WT>;\n\
                         fn bias(r: u32) -> f32 { let b = unpack(B[r / 2u]); return select(b.x, b.y, (r & 1u) == 1u); }";
                bufs.push(b.buf);
            }
            None => head += "fn bias(r: u32) -> f32 { return 0.0; }",
        }
        let k = self.kernel(include_str!("wgsl/matvec.wgsl"), &head);
        self.op(k, &bufs, rows.min(65535), rows.div_ceil(65535));
    }
}

static mut RT: Option<Rt> = None;

fn rt() -> &'static mut Rt {
    unsafe { (*(&raw mut RT)).as_mut().expect("init() first") }
}

// cos/sin per (pos, j < hd/2), f64 on the CPU (WGSL sin/cos are only accurate near [-pi, pi]).
// RoPE variants only change the frequencies, so they all live here.
fn rope_table(cfg: &J, hd: u32, ctx: u32) -> Vec<f32> {
    let rp = cfg.get("rope_parameters"); // newer transformers configs
    let theta = [cfg.get("rope_theta"), rp.get("rope_theta")].iter().find(|j| !j.is_null()).map_or(10000.0, |j| j.num());
    let rs = if cfg.get("rope_scaling").is_null() { rp } else { cfg.get("rope_scaling") };
    let kind = [rs.get("rope_type"), rs.get("type")].iter().find(|j| !j.is_null()).map_or("default", |j| j.str());
    let pf = cfg.get("partial_rotary_factor");
    assert!(pf.is_null() || pf.num() == 1.0, "rope: partial_rotary_factor not supported");

    let inv: Vec<f64> = (0..hd / 2)
        .map(|j| {
            let f = theta.powf(-2.0 * j as f64 / hd as f64);
            match kind {
                "default" => f,
                "linear" => f / rs.get("factor").num(),
                "llama3" => {
                    let (factor, lo, hi, old) =
                        (rs.get("factor").num(), rs.get("low_freq_factor").num(), rs.get("high_freq_factor").num(), rs.get("original_max_position_embeddings").num());
                    let wl = 2.0 * std::f64::consts::PI / f;
                    if wl < old / hi {
                        f
                    } else if wl > old / lo {
                        f / factor
                    } else {
                        let s = (old / wl - lo) / (hi - lo);
                        (1.0 - s) * f / factor + s * f
                    }
                }
                k => panic!("rope: type {k} not supported"),
            }
        })
        .collect();
    let mut cs = Vec::with_capacity((ctx * hd) as usize);
    for pos in 0..ctx {
        for f in &inv {
            let a = pos as f64 * f;
            cs.extend([a.cos() as f32, a.sin() as f32]);
        }
    }
    cs
}

#[unsafe(no_mangle)]
pub extern "C" fn init(ctx: u32) {
    std::panic::set_hook(Box::new(|i| log(&format!("panic: {i}"))));

    let cfg = read_json("config.json").expect("config.json missing");
    let mt = cfg.get("model_type").str();
    assert!(matches!(mt, "llama" | "mistral" | "qwen2" | "qwen3"), "model_type {mt} not supported yet");
    let act = cfg.get("hidden_act");
    assert!(act.is_null() || act.str() == "silu", "hidden_act {} not supported", act.str());
    let n = |k: &str| cfg.get(k).num() as u32;
    let (d, layers, nh, nkv, f) = (n("hidden_size"), n("num_hidden_layers"), n("num_attention_heads"), n("num_key_value_heads"), n("intermediate_size"));
    let hd = if cfg.get("head_dim").is_null() { d / nh } else { n("head_dim") };
    let (half, kvd) = (hd / 2, nkv * hd);
    let eps = cfg.get("rms_norm_eps").num() as f32;
    let ctx = match cfg.get("max_position_embeddings") {
        J::Num(m) => ctx.min(*m as u32),
        _ => ctx,
    };

    let mut eos = Vec::new();
    for c in [Some(&cfg), read_json("generation_config.json").as_ref()].into_iter().flatten() {
        match c.get("eos_token_id") {
            J::Arr(v) => eos.extend(v.iter().map(|x| x.num() as u32)),
            J::Num(x) => eos.push(*x as u32),
            _ => {}
        }
    }

    let tok = tok::Tok::new(&read_json("tokenizer.json").expect("tokenizer.json missing"), read_json("tokenizer_config.json").as_ref());

    // safetensors shards: u64 header len, JSON header, raw tensor bytes
    let shards: Vec<String> = match read_json("model.safetensors.index.json") {
        Some(ix) => {
            let mut s: Vec<String> = ix.get("weight_map").obj().iter().map(|(_, v)| v.str().to_string()).collect();
            s.sort();
            s.dedup();
            s
        }
        None => vec!["model.safetensors".into()],
    };
    let mut tensors = HashMap::new();
    for s in &shards {
        let fid = file(s).unwrap_or_else(|| panic!("{s} missing"));
        let hlen = u64::from_le_bytes(read(fid, 0.0, 8).try_into().unwrap()) as f64;
        let h = json::parse(&read(fid, 8.0, hlen as usize));
        for (name, t) in h.obj().iter().filter(|(k, _)| k != "__metadata__") {
            let o = t.get("data_offsets").arr();
            let shape = t.get("shape").arr().iter().map(|x| x.num() as u32).collect();
            let t = Tensor { file: fid, off: 8.0 + hlen + o[0].num(), len: o[1].num() - o[0].num(), dtype: t.get("dtype").str().into(), shape };
            tensors.insert(name.clone(), t);
        }
    }
    let get = |name: &str| -> Option<W> {
        let t = tensors.get(name)?;
        let g = unsafe { gpu_buf(t.len) };
        unsafe { gpu_upload(g, t.file, t.off, t.len) };
        Some(W { buf: g, ty: dtype_wgsl(&t.dtype) })
    };
    let w = |name: &str| get(name).unwrap_or_else(|| panic!("missing tensor {name}"));

    let embed_name = "model.embed_tokens.weight";
    let head_name = if tensors.contains_key("lm_head.weight") { "lm_head.weight" } else { embed_name };
    let vocab = tensors[head_name].shape[0];

    let cs = rope_table(&cfg, hd, ctx);
    let rope_tab = buf(cs.len() as u32 * 4);
    unsafe { gpu_write(rope_tab, 0, cs.as_ptr() as *const u8, cs.len() * 4) };

    let mut r = Rt {
        tok,
        kernels: HashMap::new(),
        prog: Vec::new(),
        params: buf(8),
        logits_buf: buf(vocab * 4),
        logits: vec![0.0; vocab as usize],
        hist: Vec::new(),
        pos: 0,
        ctx: ctx as usize,
        eos,
        rng: 0x9E3779B97F4A7C15,
        inbuf: Vec::new(),
        out: Vec::new(),
    };

    let (x, xn, q, k, v, att, g, u) = (buf(d * 4), buf(d * 4), buf(nh * hd * 4), buf(kvd * 4), buf(kvd * 4), buf(nh * hd * 4), buf(f * 4), buf(f * 4));
    let embed = w(embed_name);
    let p = r.params;

    let dims = format!("const D = {d}u; const D2 = {}u; const EPS = {eps:?};", d / 2);
    let k_rope = r.kernel(
        include_str!("wgsl/rope.wgsl"),
        &format!("const NH = {nh}u; const NKV = {nkv}u; const HD = {hd}u; const HALF = {half}u; const KVD = {kvd}u;"),
    );
    let k_attn = r.kernel(
        include_str!("wgsl/attn.wgsl"),
        &format!("const CTX = {ctx}u; const HD = {hd}u; const KVD = {kvd}u; const GRP = {}u; const SCALE = {:?};", nh / nkv, 1.0 / (hd as f32).sqrt()),
    );
    let k_silu = r.kernel(include_str!("wgsl/silu.wgsl"), &format!("const F = {f}u;"));
    let norm = |r: &mut Rt, nw: W, src: u32, dst: u32| {
        let k = r.kernel(include_str!("wgsl/rmsnorm.wgsl"), &format!("{dims}\n{}", nw.ty));
        r.op(k, &[src, nw.buf, dst], 1, 1);
    };
    let headnorm = |r: &mut Rt, nw: W, xb: u32, heads: u32| {
        let k = r.kernel(include_str!("wgsl/headnorm.wgsl"), &format!("const HD = {hd}u; const EPS = {eps:?};\n{}", nw.ty));
        r.op(k, &[xb, nw.buf], heads, 1);
    };

    let k_embed = r.kernel(include_str!("wgsl/embed.wgsl"), &format!("{dims}\n{}", embed.ty));
    r.op(k_embed, &[p, embed.buf, x], (d / 2).div_ceil(64), 1);
    for l in 0..layers {
        let lw = |s: &str| w(&format!("model.layers.{l}.{s}.weight"));
        let lb = |s: &str| get(&format!("model.layers.{l}.{s}.bias"));
        let (kc, vc) = (buf(ctx * kvd * 4), buf(ctx * kvd * 4));
        norm(&mut r, lw("input_layernorm"), x, xn);
        r.matvec(lw("self_attn.q_proj"), lb("self_attn.q_proj"), xn, q, nh * hd, d, false);
        r.matvec(lw("self_attn.k_proj"), lb("self_attn.k_proj"), xn, k, kvd, d, false);
        r.matvec(lw("self_attn.v_proj"), lb("self_attn.v_proj"), xn, v, kvd, d, false);
        if let Some(qn) = get(&format!("model.layers.{l}.self_attn.q_norm.weight")) {
            headnorm(&mut r, qn, q, nh);
            headnorm(&mut r, lw("self_attn.k_norm"), k, nkv);
        }
        r.op(k_rope, &[p, rope_tab, q, k, v, kc, vc], ((nh + nkv) * half).div_ceil(64), 1);
        r.op(k_attn, &[p, q, kc, vc, att], nh, 1);
        r.matvec(lw("self_attn.o_proj"), lb("self_attn.o_proj"), att, x, d, nh * hd, true);
        norm(&mut r, lw("post_attention_layernorm"), x, xn);
        r.matvec(lw("mlp.gate_proj"), None, xn, g, f, d, false);
        r.matvec(lw("mlp.up_proj"), None, xn, u, f, d, false);
        r.op(k_silu, &[g, u], f.div_ceil(64), 1);
        r.matvec(lw("mlp.down_proj"), None, g, x, d, f, true);
    }
    norm(&mut r, w("model.norm.weight"), x, xn);
    let head = if head_name == embed_name { embed } else { w(head_name) };
    r.matvec(head, None, xn, r.logits_buf, vocab, d, false);

    log(&format!(
        "unllm: {mt} {layers}L d={d} heads={nh}/{nkv}x{hd} ffn={f} vocab={vocab} ctx={ctx} | {} kernels, {} dispatches/token",
        r.kernels.len(),
        r.prog.len()
    ));
    unsafe { RT = Some(r) };
}

/// Scratch buffer the host writes text into.
#[unsafe(no_mangle)]
pub extern "C" fn inbuf(n: u32) -> *mut u8 {
    let r = rt();
    r.inbuf.resize(n as usize, 0);
    r.inbuf.as_mut_ptr()
}

fn input() -> Vec<u32> {
    let r = rt();
    r.tok.encode(std::str::from_utf8(&r.inbuf).unwrap())
}

/// Token ids of inbuf text (in out_ptr/out_len as u32s). No state change.
#[unsafe(no_mangle)]
pub extern "C" fn tokenize() -> i32 {
    let ids = input();
    let r = rt();
    r.out = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    ids.len() as i32
}

/// Set the whole context to inbuf text. KV for the longest token prefix already computed is kept,
/// so re-sending a growing conversation only processes the new tail.
/// Returns tokens left to process, or -1 if empty / longer than ctx.
#[unsafe(no_mangle)]
pub extern "C" fn prompt() -> i32 {
    let ids = input();
    let r = rt();
    if ids.is_empty() || ids.len() >= r.ctx {
        return -1;
    }
    let keep = r.hist[..r.pos].iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
    r.hist = ids;
    r.pos = keep;
    (r.hist.len() - keep) as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn reset() {
    let r = rt();
    r.hist.clear();
    r.pos = 0;
}

/// Run the next unprocessed token. Returns 1 when that was the last one and logits were requested:
/// host awaits the readback, then calls sample().
#[unsafe(no_mangle)]
pub extern "C" fn forward() -> i32 {
    let r = rt();
    if r.pos >= r.hist.len() {
        return 1;
    }
    unsafe {
        gpu_write(r.params, 0, [r.pos as u32, r.hist[r.pos]].as_ptr() as *const u8, 8);
        gpu_run(r.prog.as_ptr() as *const u32, r.prog.len());
    }
    r.pos += 1;
    if r.pos < r.hist.len() {
        return 0;
    }
    unsafe { gpu_read(r.logits_buf, r.logits.as_mut_ptr() as *mut u8, r.logits.len() * 4) };
    1
}

/// Pick the next token from logits. temp <= 0: greedy. Returns id (bytes in out_ptr/out_len) or -1 on eos / full ctx.
#[unsafe(no_mangle)]
pub extern "C" fn sample(temp: f32, top_k: u32) -> i32 {
    let r = rt();
    let lg = &r.logits;
    let id = if temp <= 0.0 {
        (0..lg.len()).max_by(|&a, &b| lg[a].total_cmp(&lg[b])).unwrap()
    } else {
        let mut ix: Vec<usize> = (0..lg.len()).collect();
        let k = (top_k as usize).clamp(1, ix.len());
        ix.select_nth_unstable_by(k - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
        ix.truncate(k);
        let mx = ix.iter().map(|&i| lg[i]).fold(f32::MIN, f32::max);
        let p: Vec<f32> = ix.iter().map(|&i| ((lg[i] - mx) / temp).exp()).collect();
        r.rng ^= r.rng << 13;
        r.rng ^= r.rng >> 7;
        r.rng ^= r.rng << 17;
        let mut t = (r.rng >> 40) as f32 / (1u64 << 24) as f32 * p.iter().sum::<f32>();
        let mut pick = ix[k - 1];
        for (j, &pj) in p.iter().enumerate() {
            t -= pj;
            if t <= 0.0 {
                pick = ix[j];
                break;
            }
        }
        pick
    } as u32;
    if r.eos.contains(&id) || r.hist.len() + 1 >= r.ctx {
        return -1;
    }
    r.hist.push(id);
    r.out = r.tok.vocab.get(id as usize).cloned().unwrap_or_default(); // padded vocab rows have no text
    id as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn seed(s: u32) {
    rt().rng = 0x9E3779B97F4A7C15 ^ s as u64;
}

#[unsafe(no_mangle)]
pub extern "C" fn out_ptr() -> *const u8 {
    rt().out.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn out_len() -> u32 {
    rt().out.len() as u32
}
