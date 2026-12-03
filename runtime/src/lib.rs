// ullm: LLM inference runtime in wasm. The host (host/host.ts) is a dumb syscall layer:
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
    fn gpu_upload(b: u32, f: u32, off: f64, n: f64, dst: f64);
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

// 16-byte weight loads (vec4u): PER weights each; unq(w, j) = weight j of one. dotq(w, i) = w . x[i*PER ..][..PER]
// for matvec (xv(j): vec4 j of x).
fn dtype_quad(dtype: &str) -> Quad {
    match dtype {
        "BF16" => (
            "const PER = 8u;\nfn unq(w: vec4u, j: u32) -> f32 { let u = w[j / 2u]; return bitcast<f32>(select(u << 16u, u & 0xffff0000u, (j & 1u) == 1u)); }",
            "fn bf(w: u32) -> vec2f { return vec2f(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u)); }\n\
             fn dotq(w: vec4u, i: u32) -> f32 { return dot(vec4f(bf(w.x), bf(w.y)), xv(2u * i)) + dot(vec4f(bf(w.z), bf(w.w)), xv(2u * i + 1u)); }",
            8,
        ),
        "F16" => (
            "const PER = 8u;\nfn unq(w: vec4u, j: u32) -> f32 { return unpack2x16float(w[j / 2u])[j & 1u]; }",
            "fn dotq(w: vec4u, i: u32) -> f32 { return dot(vec4f(unpack2x16float(w.x), unpack2x16float(w.y)), xv(2u * i)) + dot(vec4f(unpack2x16float(w.z), unpack2x16float(w.w)), xv(2u * i + 1u)); }",
            8,
        ),
        "F32" => ("const PER = 4u;\nfn unq(w: vec4u, j: u32) -> f32 { return bitcast<f32>(w[j]); }", "fn dotq(w: vec4u, i: u32) -> f32 { return dot(bitcast<vec4f>(w), xv(i)); }", 4),
        d => panic!("weights: dtype {d} not supported"),
    }
}
type Quad = (&'static str, &'static str, u32);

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
    ty: &'static str,          // dtype_wgsl prelude
    quad: Quad,       // dtype_quad preludes, weights per 16 bytes
}

struct Rt {
    tok: tok::Tok,
    kernels: HashMap<String, u32>,
    prog: Vec<[u32; 4]>, // decode: (bind group, x, y, z) replayed every token
    pre: Vec<[u32; 4]>,  // prefill: the same for a chunk of up to CHUNK prompt tokens
    params: u32,         // [pos0, n, n tokens]: decode n = 1
    logits_buf: u32,
    logits: Vec<f32>,
    best_buf: u32, // argmax of the logits, computed on the GPU
    best: u32,
    hist: Vec<u32>, // tokens of the context; KV is computed for hist[..pos]
    pos: usize,
    ctx: usize,
    eos: Vec<u32>,
    rng: u64,
    inbuf: Vec<u8>,
    out: Vec<u8>,
}

const CHUNK: u32 = 128; // prefill: prompt tokens per run

// The head matvec and matmul share: shapes, flags, and the optional gate/up, bias and norm bindings (from binding
// `at` on: returns their buffers).
#[allow(clippy::too_many_arguments)]
fn mv_head(w: &W, up: Option<W>, bias: Option<W>, norm: Option<(W, f32)>, rows: u32, cols: u32, add: bool, at: usize) -> (String, Vec<u32>) {
    let (unq, _, per) = w.quad;
    assert!(cols % per == 0, "matvec: {cols} columns, not a multiple of {per}");
    assert!(up.is_none() || bias.is_none(), "matvec: a gate/up pair with a bias");
    let mut head = format!(
        "const ROWS = {rows}u; const COLS = {cols}u; const CQ = {}u; const ADD = {add}; const GLU = {}; const NORM = {};\n{}\n{unq}\n",
        cols / per,
        up.is_some(),
        norm.is_some(),
        w.ty
    );
    let mut bufs = vec![];
    let mut extra = |head: &mut String, b: W, decl: &str| {
        assert!(b.ty == w.ty, "matvec: {decl} has another dtype than the weights");
        *head += &format!("@group(0) @binding({}) var<storage, read> {decl};\n", at + bufs.len());
        bufs.push(b.buf);
    };
    match up {
        Some(u) => {
            extra(&mut head, u, "U: array<vec4u>");
            head += "fn uw(i: u32) -> vec4u { return U[i]; }\nfn act(a: f32) -> f32 { return a / (1.0 + exp(-a)); }\n";
        }
        None => head += "fn uw(i: u32) -> vec4u { return vec4u(0u); }\nfn act(a: f32) -> f32 { return a; }\n",
    }
    match bias {
        Some(b) => {
            extra(&mut head, b, "B: array<WT>");
            head += "fn bias(r: u32) -> f32 { let b = unpack(B[r / 2u]); return select(b.x, b.y, (r & 1u) == 1u); }\n";
        }
        None => head += "fn bias(r: u32) -> f32 { return 0.0; }\n",
    }
    match norm {
        Some((n, eps)) => {
            extra(&mut head, n, "N: array<WT>");
            head += &format!("const EPS = {eps:?};\nfn nw(i: u32) -> vec4f {{ return vec4f(unpack(N[2u * i]), unpack(N[2u * i + 1u])); }}\n");
        }
        None => head += "const EPS = 0.0;\nfn nw(i: u32) -> vec4f { return vec4f(1.0); }\n",
    }
    (head, bufs)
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
    fn bind(&mut self, k: u32, bufs: &[u32]) -> u32 {
        unsafe { gpu_bind(k, bufs.as_ptr(), bufs.len()) }
    }
    fn op(&mut self, k: u32, bufs: &[u32], x: u32, y: u32) {
        let bg = self.bind(k, bufs);
        self.prog.push([bg, x, y, 1]);
    }
    fn op_pre(&mut self, k: u32, bufs: &[u32], x: u32, y: u32) {
        let bg = self.bind(k, bufs);
        self.pre.push([bg, x, y, 1]);
    }
    // decode: y[r] (+)= W[r,:]·x + bias[r]. up (gate/up pair): y[r] = silu(W[r,:]·x) * (up[r,:]·x).
    // norm: x is RMS-normalized first, inside the matvec (see matvec.wgsl): no dispatch of its own to wait for.
    #[allow(clippy::too_many_arguments)]
    fn matvec(&mut self, w: W, up: Option<W>, bias: Option<W>, norm: Option<(W, f32)>, x: u32, y: u32, rows: u32, cols: u32, add: bool) {
        let (head, extra) = mv_head(&w, up, bias, norm, rows, cols, add, 3);
        let k = self.kernel(include_str!("wgsl/matvec.wgsl"), &format!("{head}{}", w.quad.1));
        let wgs = rows.div_ceil(4);
        self.op(k, &[vec![w.buf, x, y], extra].concat(), wgs.min(65535), wgs.div_ceil(65535));
    }
    // prefill: the same for each row of x and y ([CHUNK, cols] and [CHUNK, rows])
    #[allow(clippy::too_many_arguments)]
    fn matmul(&mut self, w: W, up: Option<W>, bias: Option<W>, norm: Option<(W, f32)>, x: u32, y: u32, rows: u32, cols: u32, add: bool) {
        let (head, extra) = mv_head(&w, up, bias, norm, rows, cols, add, 4);
        let k = self.kernel(include_str!("wgsl/matmul.wgsl"), &format!("{head}const US = {}u;", if up.is_some() { 2048 } else { 1 }));
        self.op_pre(k, &[vec![self.params, w.buf, x, y], extra].concat(), rows.div_ceil(64), CHUNK / 32);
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
    // tensors back to back in one GPU buffer (q/k/v: one matvec); None if any is missing
    let cat = |names: &[String]| -> Option<W> {
        let ts = names.iter().map(|n| tensors.get(n)).collect::<Option<Vec<_>>>()?;
        assert!(ts.iter().all(|t| t.dtype == ts[0].dtype && t.len % 4.0 == 0.0), "{names:?}: mixed dtypes, or odd sizes");
        let g = unsafe { gpu_buf(ts.iter().map(|t| t.len).sum()) };
        let mut at = 0.0;
        for t in &ts {
            unsafe { gpu_upload(g, t.file, t.off, t.len, at) };
            at += t.len;
        }
        Some(W { buf: g, ty: dtype_wgsl(&ts[0].dtype), quad: dtype_quad(&ts[0].dtype) })
    };
    let get = |name: &str| cat(&[name.into()]);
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
        pre: Vec::new(),
        params: buf((2 + CHUNK) * 4),
        logits_buf: buf(vocab * 4),
        logits: vec![0.0; vocab as usize],
        best_buf: buf(4),
        best: 0,
        hist: Vec::new(),
        pos: 0,
        ctx: ctx as usize,
        eos,
        rng: 0x9E3779B97F4A7C15,
        inbuf: Vec::new(),
        out: Vec::new(),
    };

    let qkv_rows = nh * hd + 2 * kvd;
    let (x, xn, qkv, att, g) = (buf(d * 4), buf(d * 4), buf(qkv_rows * 4), buf(nh * hd * 4), buf(f * 4));
    let c = CHUNK; // prefill's activations: a row per token
    let (xs, qkvs, atts, gs) = (buf(c * d * 4), buf(c * qkv_rows * 4), buf(c * nh * hd * 4), buf(c * f * 4));
    let embed = w(embed_name);
    let p = r.params;

    let dims = format!("const D = {d}u; const D2 = {}u; const EPS = {eps:?};", d / 2);
    assert!(hd <= 256 && hd % 4 == 0, "head_dim {hd}: attn wants a multiple of 4, at most 256");
    let attn_head = format!(
        "const CTX = {ctx}u; const HD = {hd}u; const HALF = {half}u; const NH = {nh}u; const KVD = {kvd}u; const QKVR = {qkv_rows}u; const GRP = {}u; const SCALE = {:?};",
        nh / nkv,
        1.0 / (hd as f32).sqrt()
    );
    let norm = |r: &mut Rt, nw: W, src: u32, dst: u32| {
        let k = r.kernel(include_str!("wgsl/rmsnorm.wgsl"), &format!("{dims}\n{}", nw.ty));
        r.op(k, &[src, nw.buf, dst], 1, 1);
    };

    let k_embed = r.kernel(include_str!("wgsl/embed.wgsl"), &format!("{dims}\n{}", embed.ty));
    r.op(k_embed, &[p, embed.buf, x], (d / 2).div_ceil(64), 1);
    r.op_pre(k_embed, &[p, embed.buf, xs], (d / 2).div_ceil(64), c);
    for l in 0..layers {
        let name = |s: &str| format!("model.layers.{l}.{s}");
        let lw = |s: &str| w(&name(&format!("{s}.weight")));
        let lb = |s: &str| get(&name(&format!("{s}.bias")));
        let (kc, vc) = (buf(ctx * kvd * 4), buf(ctx * kvd * 4));
        let proj = |part: &str| ["q", "k", "v"].map(|h| name(&format!("self_attn.{h}_proj.{part}")));
        let (qkv_w, qkv_b, n_in) = (cat(&proj("weight")).expect("missing q/k/v weights"), cat(&proj("bias")), Some((lw("input_layernorm"), eps)));
        let (o_w, o_b, n_post) = (lw("self_attn.o_proj"), lb("self_attn.o_proj"), Some((lw("post_attention_layernorm"), eps)));
        let (gate, up, down) = (lw("mlp.gate_proj"), lw("mlp.up_proj"), lw("mlp.down_proj"));
        // q/k norm weights (Qwen3), bound from binding `at` on
        let qk = get(&name("self_attn.q_norm.weight")).map(|qn| (qn, lw("self_attn.k_norm")));
        let no_qkn = "const QKNORM = false; const EPS = 0.0;\nfn nq(i: u32) -> f32 { return 1.0; }\nfn nk(i: u32) -> f32 { return 1.0; }";
        let qkn = |at: usize| match qk {
            Some((qn, _)) => format!(
                "const QKNORM = true; const EPS = {eps:?};\n{}\n@group(0) @binding({at}) var<storage, read> QN: array<WT>;\n@group(0) @binding({}) var<storage, read> KN: array<WT>;\n\
                 fn nq(i: u32) -> f32 {{ let w = unpack(QN[i / 2u]); return select(w.x, w.y, (i & 1u) == 1u); }}\n\
                 fn nk(i: u32) -> f32 {{ let w = unpack(KN[i / 2u]); return select(w.x, w.y, (i & 1u) == 1u); }}",
                qn.ty,
                at + 1
            ),
            None => no_qkn.into(),
        };
        let qk_bufs: Vec<u32> = qk.iter().flat_map(|(a, b)| [a.buf, b.buf]).collect();

        // decode
        r.matvec(qkv_w, None, qkv_b, n_in, x, qkv, qkv_rows, d, false);
        let k_attn = r.kernel(include_str!("wgsl/attn.wgsl"), &format!("{attn_head} const PREP = true;\n{}", qkn(6)));
        r.op(k_attn, &[vec![p, rope_tab, qkv, kc, vc, att], qk_bufs.clone()].concat(), nh, 1);
        r.matvec(o_w, None, o_b, None, att, x, d, nh * hd, true);
        r.matvec(gate, Some(up), None, n_post, x, g, f, d, false);
        r.matvec(down, None, None, None, g, x, d, f, true);

        // prefill: the same over a chunk of tokens
        r.matmul(qkv_w, None, qkv_b, n_in, xs, qkvs, qkv_rows, d, false);
        let k_prep = r.kernel(include_str!("wgsl/qkprep.wgsl"), &format!("{attn_head}\n{}", qkn(5)));
        r.op_pre(k_prep, &[vec![p, rope_tab, qkvs, kc, vc], qk_bufs].concat(), nh + nkv, c);
        let k_attn = r.kernel(include_str!("wgsl/attn.wgsl"), &format!("{attn_head} const PREP = false;\n{no_qkn}")); // qkprep did the norms
        r.op_pre(k_attn, &[p, rope_tab, qkvs, kc, vc, atts], nh, c);
        r.matmul(o_w, None, o_b, None, atts, xs, d, nh * hd, true);
        r.matmul(gate, Some(up), None, n_post, xs, gs, f, d, false);
        r.matmul(down, None, None, None, gs, xs, d, f, true);
    }
    let k_last = r.kernel(include_str!("wgsl/last.wgsl"), &format!("const D = {d}u;"));
    r.op_pre(k_last, &[p, xs, x], d.div_ceil(64), 1);
    let tail = r.prog.len();
    norm(&mut r, w("model.norm.weight"), x, xn);
    let head = if head_name == embed_name { embed } else { w(head_name) };
    r.matvec(head, None, None, None, xn, r.logits_buf, vocab, d, false); // final norm stays a dispatch: lm_head has ~40k workgroups
    assert!(vocab >= 256, "vocab under 256");
    let k_argmax = r.kernel(include_str!("wgsl/argmax.wgsl"), &format!("const V = {vocab}u;"));
    r.op(k_argmax, &[r.logits_buf, r.best_buf], 1, 1);
    let tail = r.prog[tail..].to_vec(); // final norm, lm_head, argmax: prefill's last token goes through them too
    r.pre.extend(tail);

    log(&format!(
        "ullm: {mt} {layers}L d={d} heads={nh}/{nkv}x{hd} ffn={f} vocab={vocab} ctx={ctx} | {} kernels, {} dispatches/token, {} per prefill chunk",
        r.kernels.len(),
        r.prog.len(),
        r.pre.len()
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

/// Run the next unprocessed tokens: one (decode), or a chunk of up to CHUNK through the prefill program.
/// Returns 1 when that was the last of them, after starting the readback of the next token's logits
/// (logits = 0: just the GPU's argmax): host awaits it, then calls sample().
#[unsafe(no_mangle)]
pub extern "C" fn forward(logits: u32) -> i32 {
    let r = rt();
    if r.pos >= r.hist.len() {
        return 1;
    }
    let n = (r.hist.len() - r.pos).min(CHUNK as usize);
    let params = [&[r.pos as u32, n as u32], &r.hist[r.pos..r.pos + n]].concat();
    let prog = if n > 1 { &r.pre } else { &r.prog };
    unsafe {
        gpu_write(r.params, 0, params.as_ptr() as *const u8, params.len() * 4);
        gpu_run(prog.as_ptr() as *const u32, prog.len());
    }
    r.pos += n;
    if r.pos < r.hist.len() {
        return 0;
    }
    match logits {
        0 => unsafe { gpu_read(r.best_buf, &raw mut r.best as *mut u8, 4) }, // greedy: the GPU's argmax is all sample() needs
        _ => unsafe { gpu_read(r.logits_buf, r.logits.as_mut_ptr() as *mut u8, r.logits.len() * 4) },
    }
    1
}

/// Pick the next token from logits. temp <= 0: greedy. Returns id (bytes in out_ptr/out_len) or -1 on eos / full ctx.
#[unsafe(no_mangle)]
pub extern "C" fn sample(temp: f32, top_k: u32) -> i32 {
    let r = rt();
    let lg = &r.logits;
    let id = if temp <= 0.0 {
        r.best as usize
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
