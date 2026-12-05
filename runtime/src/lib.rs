// ullm: LLM (and Whisper speech to text) inference runtime in wasm. The host (host/host.ts) is a dumb syscall layer:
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
    fn gpu_convert(k: u32, b: u32, f: u32, off: f64, n: f64, g: f64, gb: u32, qoff: f64);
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

// 16-byte weight loads (vec4u), PER weights each: unq(w, j) = weight j of one as stored, dotq(w, xs, z) = the dot
// product of (its weights - z) with the x it multiplies (matvec's XS: PER / 4 vec4s), which matvec has multiplied by
// `xsc` (an expression in j, for vec4 j of the chunk) first. Both still to be multiplied by the chunk's scale; z is
// its zero point: `scale` and `zero`, expressions in chunk index k of buffer B. Quantized (Q8, Q4): a chunk is one
// group, its f16 scale after the QOFF chunks (quant.wgsl); Q4Z: below.
#[derive(Clone, Copy)]
struct Quad {
    per: u32,
    unq: &'static str,
    dotq: &'static str,
    xsc: &'static str,
    scale: &'static str,
    zero: &'static str,
}
fn dtype_quad(dtype: &str) -> Quad {
    let raw = |per, unq, dotq| Quad { per, unq, dotq, xsc: "vec4f(1.0)", scale: "1.0", zero: "0.0" };
    match dtype {
        "BF16" => raw(
            8,
            "const PER = 8u;\nfn unq(w: vec4u, j: u32) -> f32 { let u = w[j / 2u]; return bitcast<f32>(select(u << 16u, u & 0xffff0000u, (j & 1u) == 1u)); }",
            "fn bf(w: u32) -> vec2f { return vec2f(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u)); }\n\
             fn dotq(w: vec4u, xs: XS, z: f32) -> f32 { return dot(vec4f(bf(w.x), bf(w.y)), xs[0]) + dot(vec4f(bf(w.z), bf(w.w)), xs[1]); }",
        ),
        "F16" => raw(
            8,
            "const PER = 8u;\nfn unq(w: vec4u, j: u32) -> f32 { return unpack2x16float(w[j / 2u])[j & 1u]; }",
            "fn dotq(w: vec4u, xs: XS, z: f32) -> f32 { return dot(vec4f(unpack2x16float(w.x), unpack2x16float(w.y)), xs[0]) + dot(vec4f(unpack2x16float(w.z), unpack2x16float(w.w)), xs[1]); }",
        ),
        "F32" => raw(4, "const PER = 4u;\nfn unq(w: vec4u, j: u32) -> f32 { return bitcast<f32>(w[j]); }", "fn dotq(w: vec4u, xs: XS, z: f32) -> f32 { return dot(bitcast<vec4f>(w), xs[0]); }"),
        d => panic!("weights: dtype {d} not supported"),
    }
}
const QSCALE: &str = "unpack2x16float(B[QOFF + k / 8u][(k / 2u) % 4u])[k % 2u]";
// 16 signed bytes
const Q8: Quad = Quad {
    per: 16,
    unq: "const PER = 16u;\nfn unq(w: vec4u, j: u32) -> f32 { return f32(unpack4xI8(w[j / 4u])[j % 4u]); }",
    dotq: "fn d8(u: u32, x: vec4f) -> f32 { return dot(vec4f(unpack4xI8(u)), x); }\n\
           fn dotq(w: vec4u, xs: XS, z: f32) -> f32 { return d8(w.x, xs[0]) + d8(w.y, xs[1]) + d8(w.z, xs[2]) + d8(w.w, xs[3]); }",
    xsc: "vec4f(1.0)",
    scale: QSCALE,
    zero: "0.0",
};
// 32 nibbles, 8 per u32: its bytes' low nibbles, then their high ones; stored + 8 (zero point 8). dotq masks each
// nibble where it lies, n * 2^s, without shifting it down: x comes pre-scaled by 2^-s (xsc; even vec4s meet low
// nibbles, odd ones high), so (n * 2^s - z * 2^s) * (x * 2^-s) is exactly (n - z) * x. A mask and a convert per weight
// instead of unpack4xU8's shift, mask and convert: Qwen2.5-0.5B q4 decode 4.25 -> 3.95 GPU ms per token (M1 Pro).
const Q4: Quad = Quad {
    per: 32,
    unq: "const PER = 32u;\nfn unq(w: vec4u, j: u32) -> f32 { let e = j % 8u; return f32((w[j / 8u] >> (8u * (e % 4u) + 4u * (e / 4u))) & 15u); }",
    dotq: "fn d4(u: u32, x0: vec4f, x1: vec4f, z0: vec4f, z1: vec4f) -> f32 { let v = vec4u(u); return dot(vec4f(v & vec4u(0xfu, 0xf00u, 0xf0000u, 0xf000000u)) - z0, x0) + dot(vec4f(v & vec4u(0xf0u, 0xf000u, 0xf00000u, 0xf0000000u)) - z1, x1); }\n\
           fn dotq(w: vec4u, xs: XS, z: f32) -> f32 { let z0 = z * vec4f(1.0, 0x1p8, 0x1p16, 0x1p24); let z1 = z * vec4f(0x1p4, 0x1p12, 0x1p20, 0x1p28); \
           return d4(w.x, xs[0], xs[1], z0, z1) + d4(w.y, xs[2], xs[3], z0, z1) + d4(w.z, xs[4], xs[5], z0, z1) + d4(w.w, xs[6], xs[7], z0, z1); }",
    xsc: "select(vec4f(1.0, 0x1p-8, 0x1p-16, 0x1p-24), vec4f(0x1p-4, 0x1p-12, 0x1p-20, 0x1p-28), (j & 1u) == 1u)",
    scale: QSCALE,
    zero: "8.0",
};
// Q4's nibbles as a pre-quantized repo has them (AWQ, GPTQ: repack.wgsl), 0..15, with a zero point per group of 128
// (4 chunks): an f16 (scale, zero) pair each after the QOFF chunks. (q - z) * s is exact in f32, as is Q4's.
const Q4Z: Quad = Quad { scale: "unpack2x16float(B[QOFF + k / 16u][(k / 4u) % 4u]).x", zero: "unpack2x16float(B[QOFF + k / 16u][(k / 4u) % 4u]).y", ..Q4 };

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
    ty: &'static str, // dtype_wgsl prelude (of the files' dtype)
    quad: Quad,       // how its 16-byte chunks are read
    groups: u32,      // quantized: chunks (QOFF; the scales follow them), else 0
}

struct Rt {
    tok: tok::Tok,
    kernels: HashMap<String, u32>,
    prog: Vec<[u32; 4]>, // decode: (bind group, x, y, z) replayed every token
    pre: [Vec<[u32; 4]>; PRE.len()], // prefill: the same for a chunk of up to PRE[i].0 prompt tokens
    params: u32,         // [pos0, n, n tokens]: decode n = 1
    logits_buf: u32,
    logits: Vec<f32>, // of the output vocabulary's rows: row r is token r, or past `keep` token r + skip
    keep: u32,
    skip: u32,
    best_buf: u32, // argmax of the logits, computed on the GPU
    best: [u32; 2], // its readbacks: sample() takes best[cur]; a step run ahead reads into the other
    cur: usize,
    prompt: usize, // hist[..prompt] came as a prompt: it runs through a prefill program, even a token alone (below)
    ahead: bool, // the GPU has run hist[pos] ahead, on its own argmax: the token sample() is about to pick (greedy)
    sg: u32,      // subgroup size the GPU guarantees (0: no subgroups)
    act: &'static str, // the MLP's activation: WGSL body of fn act(a: f32) -> f32
    kv: Vec<u32>, // each layer's K and V cache: [ctx, kvd] f16
    kvd: usize,
    hist: Vec<u32>, // tokens of the context; KV is computed for hist[..pos]
    pos: usize,
    ctx: usize,
    eos: Vec<u32>,
    rng: u64,
    inbuf: Vec<u8>,
    out: Vec<u8>,
    // Whisper: the encoder's program (listen()), its audio buffer (pcm: 0 for an LLM) of `samples` f32s, and mel.wgsl's
    // max, zeroed before each run. erows: while init() records enc, its rows (op_pre and matmul record into enc then)
    enc: Vec<[u32; 4]>,
    erows: u32,
    pcm: u32,
    samples: usize,
    mx: u32,
}

const CHUNK: u32 = 128; // prefill: prompt tokens per run
// The prefill programs, (most tokens, T): a chunk runs the shortest that fits. Their matmuls: T = 0, matmul.wgsl's
// tiles of 32 tokens, which a few tokens mostly leave idle; else matmulrow.wgsl, a row per thread, which reads the
// weights once per T tokens. Ms to the first token of n = 1 / 16 / 32 / 48 new on a cached context, M1 Pro:
//   Qwen2.5-0.5B q4: tiles 37 / 38 / 39 / 58; T = 1 10 / 53; T = 8 18 / 23 / 33 / 51; T = 16 - / 36 / 42 / 49
//   Qwen2.5-0.5B q8: tiles 37 / 37 / 38 / 57; T = 8 - / 32 / 44 / 69; T = 16 - / 37 / 45 / 52
//   Llama-3.2-1B q8: tiles 70 / 70 / 71 / 123; T = 8 - / 59 / 82 / 153; T = 16 - / 55 / 83 / 123
const PRE: [(u32, u32); 5] = [(CHUNK, 0), (48, 16), (32, 0), (16, 8), (1, 1)];

// The head matvec and matmul share: shapes, flags, and the optional gate/up, bias and norm bindings (from binding
// `at` on: returns their buffers).
#[allow(clippy::too_many_arguments)]
fn mv_head(w: &W, up: Option<W>, act: &str, bias: Option<W>, norm: Option<(W, f32)>, rows: u32, cols: u32, add: bool, at: usize) -> (String, Vec<u32>) {
    let Quad { per, unq, scale, zero, .. } = w.quad;
    assert!(cols % per == 0, "matvec: {cols} columns, not a multiple of {per}");
    assert!(up.is_none() || bias.is_none(), "matvec: a gate/up pair with a bias");
    assert!(up.is_none() || !act.is_empty(), "matvec: a gate/up pair without an activation");
    assert!(w.groups == 0 || w.groups >= rows * cols / per, "matvec: {rows}x{cols}, but {} groups", w.groups); // lm_head: some of its rows
    let mut head = format!(
        "const ROWS = {rows}u; const COLS = {cols}u; const CQ = {}u; const QOFF = {}u; const ADD = {add}; const GLU = {}; const NORM = {};\n{}\n{unq}\nfn sw(k: u32) -> f32 {{ return {}; }}\nfn zw(k: u32) -> f32 {{ return {}; }}\n",
        cols / per,
        w.groups,
        up.is_some(),
        norm.is_some(),
        w.ty,
        scale.replace("B[", "W["),
        zero.replace("B[", "W[")
    );
    head += &format!("fn act(a: f32) -> f32 {{ {} }}\n", if act.is_empty() { "return a;" } else { act });
    let mut bufs = vec![];
    let mut extra = |head: &mut String, b: W, decl: &str| {
        assert!(b.ty == w.ty, "matvec: {decl} has another dtype than the weights");
        *head += &format!("@group(0) @binding({}) var<storage, read> {decl};\n", at + bufs.len());
        bufs.push(b.buf);
    };
    match up {
        Some(u) => {
            assert!(u.quad.per == per && u.groups == w.groups, "matvec: gate and up stored differently");
            extra(&mut head, u, "U: array<vec4u>");
            head += &format!(
                "fn uw(i: u32) -> vec4u {{ return U[i]; }}\nfn su(k: u32) -> f32 {{ return {}; }}\nfn zu(k: u32) -> f32 {{ return {}; }}\n",
                u.quad.scale.replace("B[", "U["),
                u.quad.zero.replace("B[", "U[")
            );
        }
        None => head += "fn uw(i: u32) -> vec4u { return vec4u(0u); }\nfn su(k: u32) -> f32 { return 1.0; }\nfn zu(k: u32) -> f32 { return 0.0; }\n",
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
        let (enable, rest): (Vec<&str>, Vec<&str>) = code.lines().partition(|l| l.starts_with("enable ")); // directives go first
        let code = [enable, rest].concat().join("\n");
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
    // into each prefill program: the workgroup counts for a chunk of up to c tokens
    fn op_pre(&mut self, k: u32, bufs: &[u32], xy: impl Fn(u32) -> (u32, u32)) {
        let bg = self.bind(k, bufs);
        if self.erows > 0 {
            let (x, y) = xy(self.erows);
            return self.enc.push([bg, x, y, 1]);
        }
        for (p, &(c, _)) in self.pre.iter_mut().zip(&PRE) {
            let (x, y) = xy(c);
            p.push([bg, x, y, 1]);
        }
    }
    // decode: y[r] (+)= W[r,:]·x + bias[r]. up (gate/up pair): y[r] = act(W[r,:]·x) * (up[r,:]·x); else act: y[r] =
    // act(W[r,:]·x + bias[r]). norm: x is RMS-normalized first, inside the matvec (see matvec.wgsl): no dispatch of
    // its own to wait for. am (lm_head): each workgroup's largest row and its token id go there, for argmax; its rows
    // are the output vocabulary's (keep, skip).
    #[allow(clippy::too_many_arguments)]
    fn matvec(&mut self, w: W, up: Option<W>, act: bool, bias: Option<W>, norm: Option<(W, f32)>, x: u32, y: u32, rows: u32, cols: u32, add: bool, am: Option<u32>) {
        let (mut head, mut extra) = mv_head(&w, up, if act { self.act } else { "" }, bias, norm, rows, cols, add, 3);
        head += &match am {
            Some(b) => {
                extra.push(b);
                format!(
                    "const AM = true;\n@group(0) @binding({}) var<storage, read_write> M: array<vec2u>;\nfn amax(i: u32, v: vec2u) {{ M[i] = v; }}\nfn id(r: u32) -> u32 {{ return select(r, r + {}u, r >= {}u); }}\n",
                    2 + extra.len(),
                    self.skip,
                    self.keep
                )
            }
            None => "const AM = false;\nfn amax(i: u32, v: vec2u) {}\nfn id(r: u32) -> u32 { return r; }\n".into(),
        };
        // Lanes per row: measured on Qwen2.5-0.5B and Llama-3.2-1B, M1 Pro, q4/q8/bf16: 8 beat 16 and 32. A row per
        // thread: with x in workgroup memory, 2 rows sharing a thread's x loads no longer pay for the workgroups they
        // cost (GPU ms per token, Qwen2.5 q4: 4.34 -> 4.20).
        let lpr = 8;
        let lanesum = if self.sg >= lpr {
            format!("enable subgroups;\nconst SEG = {lpr}u;\nfn lanesum(v: vec3f) -> vec3f {{ var a = v; for (var k = SEG / 2u; k > 0u; k >>= 1u) {{ a += subgroupShuffleXor(a, k); }} return a; }}")
        } else {
            "const SEG = 1u;\nfn lanesum(v: vec3f) -> vec3f { return v; }".into()
        };
        let tq = (cols / w.quad.per).min(2048 / w.quad.per); // x tiles: 8 KB
        // workgroup size: gate/up runs best at 128 (GPU ms per token, M1 Pro, Qwen2.5-0.5B: q4 1.13 -> 1.08, q8 1.63 ->
        // 1.56, bf16 2.45 -> 2.41; Llama-3.2-1B q4 the same), the rest at 256
        let wg = if up.is_some() { 128 } else { 256 };
        let k = self.kernel(include_str!("wgsl/matvec.wgsl"), &format!("{head}const WG = {wg}u; const LPR = {lpr}u; const TQ = {tq}u;\n{lanesum}\n{}\nfn xsc(j: u32) -> vec4f {{ return {}; }}", w.quad.dotq, w.quad.xsc));
        let wgs = rows.div_ceil(wg / lpr);
        assert!(am.is_none() || wg / lpr == 32, "matvec: lm_head's argmax parts are per 32 rows");
        self.op(k, &[vec![w.buf, x, y], extra].concat(), wgs.min(65535), wgs.div_ceil(65535));
    }
    // prefill: the same for each row of x and y ([CHUNK, cols] and [CHUNK, rows]), per program (PRE): as matmul.wgsl's
    // tiles, or a row per thread (matmulrow.wgsl), summed in the same order, so a token's results don't depend on how
    // its prompt was chunked
    #[allow(clippy::too_many_arguments)]
    fn matmul(&mut self, w: W, up: Option<W>, act: bool, bias: Option<W>, norm: Option<(W, f32)>, x: u32, y: u32, rows: u32, cols: u32, add: bool) {
        let (head, extra) = mv_head(&w, up, if act { self.act } else { "" }, bias, norm, rows, cols, add, 4);
        let bufs = [vec![self.params, w.buf, x, y], extra].concat();
        // matmulrow's weights j4 .. j4 + 3 of a chunk, minus its zero point z, times its scale s: exactly matmul's
        // (unq - z) * s, but q4's nibbles masked in place (Q4's dotq) and q8's bytes unpacked 4 at a time
        let unq4 = match w.quad.per {
            32 => "fn unq4(w: vec4u, j4: u32, s: f32, z: f32) -> vec4f { let v = vec4u(w[j4 / 2u]); if ((j4 & 1u) == 0u) { return (vec4f(v & vec4u(0xfu, 0xf00u, 0xf0000u, 0xf000000u)) - z * vec4f(1.0, 0x1p8, 0x1p16, 0x1p24)) * (s * vec4f(1.0, 0x1p-8, 0x1p-16, 0x1p-24)); } return (vec4f(v & vec4u(0xf0u, 0xf000u, 0xf00000u, 0xf0000000u)) - z * vec4f(0x1p4, 0x1p12, 0x1p20, 0x1p28)) * (s * vec4f(0x1p-4, 0x1p-12, 0x1p-20, 0x1p-28)); }",
            16 => "fn unq4(w: vec4u, j4: u32, s: f32, z: f32) -> vec4f { return (vec4f(unpack4xI8(w[j4])) - z) * s; }",
            _ => "fn unq4(w: vec4u, j4: u32, s: f32, z: f32) -> vec4f { let j = 4u * j4; return (vec4f(unq(w, j), unq(w, j + 1u), unq(w, j + 2u), unq(w, j + 3u)) - z) * s; }",
        };
        if self.erows > 0 {
            let k = self.kernel(include_str!("wgsl/matmul.wgsl"), &format!("{head}const US = {}u;", if up.is_some() { 2048 } else { 1 }));
            let bg = self.bind(k, &bufs);
            return self.enc.push([bg, rows.div_ceil(64), self.erows.div_ceil(32), 1]);
        }
        for (i, &(c, t)) in PRE.iter().enumerate() {
            let k = match t {
                0 => self.kernel(include_str!("wgsl/matmul.wgsl"), &format!("{head}const US = {}u;", if up.is_some() { 2048 } else { 1 })),
                _ => self.kernel(include_str!("wgsl/matmulrow.wgsl"), &format!("{head}const T = {t}u;\n{unq4}")),
            };
            let bg = self.bind(k, &bufs);
            self.pre[i].push([bg, rows.div_ceil(64), c.div_ceil(if t == 0 { 32 } else { t }), 1]);
        }
    }
}

static mut RT: Option<Rt> = None;

fn rt() -> &'static mut Rt {
    unsafe { (*(&raw mut RT)).as_mut().expect("init() first") }
}

// the RoPE scaling parameters (rope_parameters in newer transformers configs), their type, and the original context
// length they extend
fn rope_scaling(cfg: &J) -> (&J, &str, Option<f64>) {
    let rs = if cfg.get("rope_scaling").is_null() { cfg.get("rope_parameters") } else { cfg.get("rope_scaling") };
    let kind = [rs.get("rope_type"), rs.get("type")].into_iter().find(|j| !j.is_null()).map_or("default", |j| j.str());
    let orig = [cfg.get("original_max_position_embeddings"), rs.get("original_max_position_embeddings")].into_iter().find(|j| !j.is_null());
    (rs, kind, orig.map(|j| j.num()))
}

// cos/sin per (pos, j < rd/2), f64 on the CPU (WGSL sin/cos are only accurate near [-pi, pi]). rd: the rotary dims
// (head_dim, or its first partial_rotary_factor of it). RoPE variants only change the frequencies and (longrope) the
// scale of cos and sin, so they all live here.
fn rope_table(cfg: &J, rd: u32, ctx: u32) -> Vec<f32> {
    let rp = cfg.get("rope_parameters"); // newer transformers configs
    let theta = [cfg.get("rope_theta"), rp.get("rope_theta")].iter().find(|j| !j.is_null()).map_or(10000.0, |j| j.num());
    let (rs, kind, orig) = rope_scaling(cfg);
    // longrope (Phi-3): short factors while the sequence fits the original context (init caps ctx there), and a scale
    // on cos and sin, sqrt(1 + ln(scale) / ln(original ctx)) unless given
    let mscale = match (kind, rs.get("attention_factor")) {
        ("longrope", J::Num(a)) => *a,
        ("longrope", _) => {
            let (o, s) = (orig.expect("longrope without original_max_position_embeddings"), cfg.get("max_position_embeddings").num());
            if s <= o { 1.0 } else { (1.0 + (s / o).ln() / o.ln()).sqrt() }
        }
        _ => 1.0,
    };

    let inv: Vec<f64> = (0..rd / 2)
        .map(|j| {
            let f = theta.powf(-2.0 * j as f64 / rd as f64);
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
                "longrope" => f / rs.get("short_factor").arr()[j as usize].num(),
                k => panic!("rope: type {k} not supported"),
            }
        })
        .collect();
    let mut cs = Vec::with_capacity((ctx * rd) as usize);
    for pos in 0..ctx {
        for f in &inv {
            let a = pos as f64 * f;
            cs.extend([(a.cos() * mscale) as f32, (a.sin() * mscale) as f32]);
        }
    }
    cs
}

// Whisper's mel filters [mels, bins], as transformers' feature extractor makes them (mel_filter_bank, Slaney scale and
// norm): triangles through mels + 2 points spaced evenly on the mel scale from 0 to 8 kHz, each scaled to unit area
fn mel_filters(mels: u32, bins: u32) -> Vec<f32> {
    let step = 27.0 / 6.4f64.ln();
    let mel = |f: f64| if f >= 1000.0 { 15.0 + (f / 1000.0).ln() * step } else { 3.0 * f / 200.0 };
    let hz = |m: f64| if m >= 15.0 { 1000.0 * ((m - 15.0) / step).exp() } else { 200.0 * m / 3.0 };
    let top = mel(8000.0);
    let pts: Vec<f64> = (0..mels + 2).map(|i| hz(if i == mels + 1 { top } else { i as f64 * top / (mels + 1) as f64 })).collect();
    let mut fb = Vec::with_capacity((mels * bins) as usize);
    for m in 0..mels as usize {
        let (a, b, c) = (pts[m], pts[m + 1], pts[m + 2]);
        for k in 0..bins {
            let f = k as f64 * 8000.0 / (bins - 1) as f64;
            fb.push(((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0) * 2.0 / (c - a));
        }
    }
    fb.into_iter().map(|v| v as f32).collect()
}

// Whisper's GELU, 0.5 a (1 + erf(a / sqrt 2)): erf as Abramowitz and Stegun 7.1.26 (error under 1.5e-7)
const GELU_ERF: &str = "let x = abs(a) * 0.7071067811865476; let t = 1.0 / (1.0 + 0.3275911 * x); \
    let e = 1.0 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * exp(-x * x); \
    return 0.5 * a * (1.0 + select(-e, e, a >= 0.0));";
const NOQK: &str = "const QKNORM = false; const EPS = 0.0;\nfn nq(i: u32) -> f32 { return 1.0; }\nfn nk(i: u32) -> f32 { return 1.0; }";

/// ctx: context length in tokens; 0: as long as a KV cache within `budget` bytes allows (at least 2048), up to what
/// the model takes. keep: outputs only ids below it, and the special tokens past it (0: all). Returns the ctx it got.
#[unsafe(no_mangle)]
pub extern "C" fn init(ctx: u32, bits: u32, sg: u32, budget: f64, keep: u32) -> u32 {
    std::panic::set_hook(Box::new(|i| log(&format!("panic: {i}"))));

    let cfg = read_json("config.json").expect("config.json missing");
    let mt = cfg.get("model_type").str();
    assert!(matches!(mt, "llama" | "mistral" | "qwen2" | "qwen3" | "phi3" | "phi" | "whisper"), "model_type {mt} not supported yet");
    // Whisper (speech to text): its decoder is the LLM here, LayerNorms with biases, learned positions and no RoPE, and
    // after its self-attention a cross-attention over the encoder's output, which listen() makes from audio (below)
    let wh = mt == "whisper";
    assert!(!wh || bits == 0, "Whisper: quantization not supported yet");
    // pre-quantized repos (Some(AWQ or not: GPTQ)): their 4-bit matrices load as Q4Z, the rest as usual
    let qc = cfg.get("quantization_config");
    let pq = (!qc.is_null()).then(|| {
        let m = qc.get("quant_method").str();
        let s = |k: &str| match qc.get(k) {
            J::Str(s) => s.to_lowercase(),
            J::Num(n) => n.to_string(),
            J::Bool(b) => b.to_string(),
            _ => String::new(),
        };
        let ok = s("bits") == "4"
            && s("group_size") == "128"
            && match m {
                "awq" => s("version") == "gemm" && s("zero_point") == "true",
                "gptq" => s("desc_act") != "true" && matches!(s("checkpoint_format").as_str(), "" | "gptq") && s("lm_head") != "true",
                _ => false,
            };
        assert!(ok, "{m} quantization not supported: only 4-bit AWQ (GEMM) or GPTQ (no act order), in groups of 128");
        m == "awq"
    });
    // Phi-1/1.5/2: LayerNorm with a bias, and attention and MLP side by side on the same normed x (fc1 -> act -> fc2,
    // with biases). The rest: RMSNorm, attention then a SwiGLU MLP (gate, up, down).
    let ln = mt == "phi" || wh;
    let act = match cfg.get(if wh { "activation_function" } else { "hidden_act" }) {
        J::Null => "silu",
        a => a.str(),
    };
    let act = match act {
        "silu" => "return a / (1.0 + exp(-a));",
        // 0.5 a (1 + tanh(u)) = a sigmoid(2u): no tanh to overflow
        "gelu_new" | "gelu_pytorch_tanh" => "return a / (1.0 + exp(-1.5957691216057308 * (a + 0.044715 * a * a * a)));",
        "gelu" => GELU_ERF,
        a => panic!("hidden_act {a} not supported"),
    };
    let n = |k: &str| cfg.get(k).num() as u32;
    let (d, layers, nh, f) = match wh {
        true => (n("d_model"), n("decoder_layers"), n("decoder_attention_heads"), n("decoder_ffn_dim")),
        false => (n("hidden_size"), n("num_hidden_layers"), n("num_attention_heads"), n("intermediate_size")),
    };
    let nkv = if cfg.get("num_key_value_heads").is_null() { nh } else { n("num_key_value_heads") };
    let hd = if cfg.get("head_dim").is_null() { d / nh } else { n("head_dim") };
    let pf = [cfg.get("partial_rotary_factor"), rope_scaling(&cfg).0.get("partial_rotary_factor")].into_iter().find(|j| !j.is_null()).unwrap_or(&J::Null);
    let rd = if wh { 0 } else if pf.is_null() { hd } else { (hd as f64 * pf.num()).round() as u32 }; // rotary dims: the first rd of a head
    let (half, kvd) = (rd / 2, nkv * hd);
    let eps = if wh { 1e-5 } else { cfg.get(if ln { "layer_norm_eps" } else { "rms_norm_eps" }).num() as f32 };
    let ctx = if ctx > 0 { ctx } else { ((budget / (layers * 2 * kvd * 2) as f64) as u32).max(2048) }; // f16 K and V rows
    let mut ctx = match cfg.get(if wh { "max_target_positions" } else { "max_position_embeddings" }) {
        J::Num(m) => ctx.min(*m as u32),
        _ => ctx,
    };
    // ponytail: ctx capped where attention would need more: at a sliding window (Phi-3-mini-4k: 2047), and for
    // longrope at the original context (past it HF switches the whole sequence to the long factors)
    if let J::Num(w) = cfg.get("sliding_window")
        && !matches!(cfg.get("use_sliding_window"), J::Bool(false))
    {
        ctx = ctx.min(*w as u32);
    }
    if let (_, "longrope", Some(o)) = rope_scaling(&cfg) {
        ctx = ctx.min(o as u32);
    }

    let mut eos = Vec::new();
    for c in [Some(&cfg), read_json("generation_config.json").as_ref()].into_iter().flatten() {
        match c.get("eos_token_id") {
            J::Arr(v) => eos.extend(v.iter().map(|x| x.num() as u32)),
            J::Num(x) => eos.push(*x as u32),
            _ => {}
        }
    }

    // transformers takes Phi-3's tokenizer.json as it is, not as the class tokenizer_config names (no legacy rebuild)
    let tcfg = if mt == "phi3" { None } else { read_json("tokenizer_config.json") };
    let tok = tok::Tok::new(&read_json("tokenizer.json").expect("tokenizer.json missing"), tcfg.as_ref());
    // no eos in the configs (Phi-1.5): the tokenizer's, so a reply still ends
    if eos.is_empty()
        && let Some(c) = read_json("tokenizer_config.json")
    {
        let e = match c.get("eos_token") {
            J::Str(s) => s.as_str(),
            J::Obj(_) => c.get("eos_token").get("content").str(),
            _ => "",
        };
        eos.extend(tok.id(e));
    }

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
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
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
    // fused projections (Phi-3): split by rows into the separate tensors the rest expects
    let fused: Vec<String> = tensors.keys().filter(|k| k.contains("qkv_proj.") || k.contains("gate_up_proj.")).cloned().collect();
    for name in fused {
        let t = tensors.remove(&name).unwrap();
        let parts = if name.contains("qkv_proj.") { vec![("qkv_proj", "q_proj", nh * hd), ("qkv_proj", "k_proj", kvd), ("qkv_proj", "v_proj", kvd)] } else { vec![("gate_up_proj", "gate_proj", f), ("gate_up_proj", "up_proj", f)] };
        assert!(parts.iter().map(|p| p.2).sum::<u32>() == t.shape[0], "{name}: {} rows", t.shape[0]);
        let row = t.len / t.shape[0] as f64;
        let mut off = t.off;
        for (from, to, rows) in parts {
            let shape = [&[rows][..], &t.shape[1..]].concat();
            tensors.insert(name.replace(from, to), Tensor { file: t.file, off, len: rows as f64 * row, dtype: t.dtype.clone(), shape });
            off += rows as f64 * row;
        }
    }
    // bits (4 or 8; 0: as the files have them): matrices are stored quantized, converted on the GPU as they stream in
    // (quant.wgsl; one kernel per width, for the dtype of the embeddings)
    assert!(matches!(bits, 0 | 4 | 8), "quantization to {bits} bits not supported");
    let embed_name = if wh { "model.decoder.embed_tokens.weight" } else { "model.embed_tokens.weight" };
    let mdtype = tensors.get(embed_name).unwrap_or_else(|| panic!("missing tensor {embed_name}")).dtype.clone();
    let qkern = |b: u32| {
        let src = format!("const GS = {}u; const Q4 = {};\n{}\n{}", if b == 4 { 32 } else { 16 }, b == 4, dtype_wgsl(&mdtype), include_str!("wgsl/quant.wgsl"));
        unsafe { gpu_kernel(src.as_ptr(), src.len()) }
    };
    let qk = if bits > 0 { [qkern(8), qkern(4)] } else { [0, 0] };
    let rk = std::cell::RefCell::new(HashMap::new()); // repack.wgsl kernels, per (mode, rows, cols)
    let repack = |mode: usize, rows: u32, cols: u32| {
        *rk.borrow_mut().entry((mode, rows, cols)).or_insert_with(|| {
            let src = format!("const MODE = {mode}u; const AWQ = {}; const ROWS = {rows}u; const COLS = {cols}u;\n{}", pq == Some(true), include_str!("wgsl/repack.wgsl"));
            unsafe { gpu_kernel(src.as_ptr(), src.len()) }
        })
    };
    // tensors back to back in one GPU buffer (q/k/v: one matvec); None if any is missing. bits: quantized, if they are
    // matrices whose rows split into whole groups. Pre-quantized: name.qweight, .scales and .qzeros instead of
    // name.weight, repacked into Q4Z as they stream in (repack.wgsl; GPTQ's g_idx is just k / 128 without act order)
    let cat = |names: &[String], bits: u32| -> Option<W> {
        let pre: Option<Vec<[&Tensor; 3]>> = names
            .iter()
            .map(|n| {
                let t = |s: &str| tensors.get(&format!("{}.{s}", n.strip_suffix(".weight")?));
                Some([t("qweight")?, t("scales")?, t("qzeros")?])
            })
            .collect();
        if let (Some(awq), Some(qs)) = (pq, pre) {
            let shape = |q: &[&Tensor; 3]| (q[1].shape[1], q[1].shape[0] * 128); // (rows, cols): scales are [cols / 128, rows]
            let cols = shape(&qs[0]).1;
            let groups: u32 = qs.iter().map(|q| shape(q).0 * cols / 32).sum();
            let g = unsafe { gpu_buf(groups as f64 * 17.0) }; // 16-byte chunks, then a (scale, zero) pair per 4
            let mut rows0 = 0;
            for q in &qs {
                let (rows, c) = shape(q);
                let packed = if awq { [cols, rows / 8] } else { [cols / 8, rows] };
                assert!(c == cols && q[0].shape == packed && q[1].dtype == "F16", "{names:?}: qweight {:?}, {} scales", q[0].shape, q[1].dtype);
                for (mode, t) in q.iter().enumerate() {
                    let base = if mode == 0 { rows0 * cols / 8 } else { groups * 4 + rows0 * cols / 128 };
                    unsafe { gpu_convert(repack(mode, rows, cols), g, t.file, t.off, t.len, 0.0, 4, base as f64) };
                }
                rows0 += rows;
            }
            return Some(W { buf: g, ty: dtype_wgsl(&qs[0][1].dtype), quad: Q4Z, groups });
        }
        let ts = names.iter().map(|n| tensors.get(n)).collect::<Option<Vec<_>>>()?;
        assert!(ts.iter().all(|t| t.dtype == ts[0].dtype && t.len % 4.0 == 0.0), "{names:?}: mixed dtypes, or odd sizes");
        let raw = W { buf: 0, ty: dtype_wgsl(&ts[0].dtype), quad: dtype_quad(&ts[0].dtype), groups: 0 };
        let cols = *ts[0].shape.last().unwrap();
        if bits == 0 || cols % 64 != 0 || ts[0].dtype != mdtype || ts.iter().any(|t| t.shape.len() != 2 || t.shape[1] != cols) {
            let g = unsafe { gpu_buf(ts.iter().map(|t| t.len).sum()) };
            let mut at = 0.0;
            for t in &ts {
                unsafe { gpu_upload(g, t.file, t.off, t.len, at) };
                at += t.len;
            }
            return Some(W { buf: g, ..raw });
        }
        let quad = if bits == 4 { Q4 } else { Q8 };
        let groups: u32 = ts.iter().map(|t| t.shape[0] * cols / quad.per).sum();
        let g = unsafe { gpu_buf(groups as f64 * 18.0) }; // 16-byte chunks, then a f16 scale each
        let mut at = 0;
        for t in &ts {
            let n = t.shape[0] * cols / quad.per;
            unsafe { gpu_convert(qk[(bits == 4) as usize], g, t.file, t.off, t.len, at as f64, (t.len / n as f64) as u32, groups as f64) };
            at += n;
        }
        Some(W { buf: g, quad, groups, ..raw })
    };
    let get = |name: &str| cat(&[name.into()], 0);
    let w = |name: &str| get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
    let mat = |name: &str, bits: u32| cat(&[name.into()], bits).unwrap_or_else(|| panic!("missing tensor {name}"));
    let eb = bits.min(1) * 8; // embeddings (and so a tied lm_head): 8-bit when quantizing at all
    // biases back to back, zeros for a projection without one (Whisper's k_proj): all the size of the first found
    let biases = |names: &[String]| -> W {
        let ts: Vec<Option<&Tensor>> = names.iter().map(|n| tensors.get(n)).collect();
        let t0 = ts.iter().flatten().next().unwrap_or_else(|| panic!("no biases {names:?}"));
        let g = unsafe { gpu_buf(t0.len * ts.len() as f64) };
        for (i, t) in ts.iter().enumerate() {
            if let Some(t) = t {
                unsafe { gpu_upload(g, t.file, t.off, t.len, i as f64 * t0.len) };
            }
        }
        W { buf: g, ty: dtype_wgsl(&t0.dtype), quad: dtype_quad(&t0.dtype), groups: 0 }
    };

    // tied (as transformers ties them): the embeddings, even if the file has a copy (Qwen3-0.6B, AWQ repos)
    let tied = matches!(cfg.get("tie_word_embeddings"), J::Bool(true));
    let head_name = if tensors.contains_key("lm_head.weight") && !tied { "lm_head.weight" } else { embed_name };
    let vocab = tensors[head_name].shape[0];
    // The output vocabulary (keep): ids below keep, then the block of added tokens and eos past it, which byte-level
    // BPE vocabs keep at the end (or the start). Those number the rest in merge order, about frequency order: lm_head
    // (decode's largest matvec) scores only these rows, and the rest are never picked. Row r is token r, or past keep
    // token r + skip. Qwen2.5 / Llama 3 q4 decode +20% at keep = 32768 (M1 Pro), but 6-10% of English greedy picks
    // fall past it there (the rest of the cl100k range, ~100k, holds English whole), and most of other scripts'.
    let keep = if keep == 0 { vocab } else { keep.min(vocab) };
    let past = || tok.special.iter().map(|t| t.1).chain(eos.iter().copied()).filter(|&i| i >= keep && i < vocab);
    let (skip, rows) = match (past().min(), past().max()) {
        (Some(lo), Some(hi)) => (lo - keep, keep + hi - lo + 1),
        _ => (0, keep),
    };

    let cs = rope_table(&cfg, rd, ctx);
    let rope_tab = buf(cs.len() as u32 * 4); // (none: 16 bytes)
    unsafe { gpu_write(rope_tab, 0, cs.as_ptr() as *const u8, cs.len() * 4) };

    let mut r = Rt {
        tok,
        kernels: HashMap::new(),
        prog: Vec::new(),
        pre: Default::default(),
        params: buf((2 + CHUNK) * 4),
        logits_buf: buf(rows * 4),
        logits: vec![0.0; rows as usize],
        keep,
        skip,
        best_buf: buf(4),
        best: [0; 2],
        cur: 0,
        prompt: 0,
        ahead: false,
        sg,
        act,
        kv: Vec::new(),
        kvd: kvd as usize,
        hist: Vec::new(),
        pos: 0,
        ctx: ctx as usize,
        eos,
        rng: 0x9E3779B97F4A7C15,
        inbuf: Vec::new(),
        out: Vec::new(),
        enc: Vec::new(),
        erows: 0,
        pcm: 0,
        samples: 0,
        mx: 0,
    };

    let qkv_rows = nh * hd + 2 * kvd;
    let (x, xn, qkv, att, g) = (buf(d * 4), buf(d * 4), buf(qkv_rows * 4), buf(nh * hd * 4), buf(f * 4));
    let c = CHUNK; // prefill's activations: a row per token
    let (xs, qkvs, atts, gs) = (buf(c * d * 4), buf(c * qkv_rows * 4), buf(c * nh * hd * 4), buf(c * f * 4));
    let xns = if ln { buf(c * d * 4) } else { 0 }; // prefill's normed x (LayerNorm models)
    let embed = mat(embed_name, eb);
    let p = r.params;

    let dims = format!("const D = {d}u; const D2 = {}u; const EPS = {eps:?};", d / 2);
    assert!(hd <= 256 && hd % 4 == 0, "head_dim {hd}: attn wants a multiple of 4, at most 256");
    // the KV cache's vec4s: KV as stored, kv4 / kvw to and from vec4f
    // f16 (half the memory and bandwidth of f32), packed in u32s: WGSL core, so no shader-f16 needed
    let kv_wgsl = "alias KV = vec2u;\nfn kv4(w: KV) -> vec4f { return vec4f(unpack2x16float(w.x), unpack2x16float(w.y)); }\nfn kvw(v: vec4f) -> KV { return vec2u(pack2x16float(v.xy), pack2x16float(v.zw)); }";
    // the attention kernels' constants: NH q heads, in rows of QKVR (q | k | v); XN > 0: not causal, over XN positions
    let ah = |nh: u32, qkvr: u32, xn: u32| {
        format!(
            "const CTX = {ctx}u; const HD = {hd}u; const HALF = {half}u; const NH = {nh}u; const KVD = {kvd}u; const QKVR = {qkvr}u; const GRP = {}u; const SCALE = {:?}; const XN = {xn}u;\n{kv_wgsl}",
            nh / nkv,
            1.0 / (hd as f32).sqrt()
        )
    };
    let attn_head = ah(nh, qkv_rows, 0);
    // prefill attention (attnpre.wgsl): flash-attention tiles of BQ tokens; tmax / tsum combine a token's 8 threads.
    // Last chunk of a 1500-token prompt, M1 Pro: 25 -> 15.5 ms (Qwen2.5-0.5B q4), 42 -> 21 ms (Llama-3.2-1B q4);
    // 4096: 93 -> 50, 130 -> 77 ms. 32 tokens: slower (twice the workgroup memory)
    let bq = 16;
    assert!(hd <= 128 && hd % 8 == 0, "head_dim {hd}: prefill attention wants a multiple of 8, at most 128");
    let tred = if r.sg >= 8 {
        "enable subgroups;\nfn tmax(v: f32, t: u32) -> f32 { var a = v; for (var k = 1u; k < 8u; k <<= 1u) { a = max(a, subgroupShuffleXor(a, k)); } return a; }\n\
         fn tsum(v: f32, t: u32) -> f32 { var a = v; for (var k = 1u; k < 8u; k <<= 1u) { a += subgroupShuffleXor(a, k); } return a; }"
    } else {
        "fn tmax(v: f32, t: u32) -> f32 { red[t] = v; workgroupBarrier(); var a = red[t & ~7u]; for (var k = 1u; k < 8u; k++) { a = max(a, red[(t & ~7u) + k]); } return a; }\n\
         fn tsum(v: f32, t: u32) -> f32 { red[t] = v; workgroupBarrier(); var a = 0.0; for (var k = 0u; k < 8u; k++) { a += red[(t & ~7u) + k]; } return a; }"
    };
    // decode attention: each kv head's positions in up to `splits` workgroups of at least PMIN (attn.wgsl), then
    // attnmerge. TP: positions per tile, as many as 16 KB of workgroup memory takes (twice that ran 30% slower: fewer
    // workgroups fit a core). M1 Pro, q4: PMIN 64 beat 32 (Llama-3.2-1B at 1500: 0.70 vs 0.86 ms); up to 128 splits
    // of 16 and 32 of 64 were no faster than 64 of 64.
    let grp = nh / nkv;
    assert!(grp * hd <= 1024 && hd % 8 == 0 && half % 4 == 0, "attn: {grp} q heads of {hd} per kv head, {half} RoPE pairs");
    assert!((grp + 1) * (hd / 4 - half / 4) <= 256, "attn: prep wants a thread per block of 4 dims");
    let splits = (256 / nkv).clamp(2, 64);
    let pmin = 64;
    let tp = ((16384 - 8196 - 8 * 2048 / hd - 4 * (grp + 1) * (hd + 4)) / (4 * grp)).min(256);
    let dec = format!("const S = {splits}u; const PMIN = {pmin}u; const TP = {tp}u;");
    let part = buf(nh * splits * (hd / 4 + 1) * 16);
    let merge = |r: &mut Rt, xn: u32| r.kernel(include_str!("wgsl/attnmerge.wgsl"), &format!("const HD = {hd}u; {dec} const XN = {xn}u;"));
    let k_merge = merge(&mut r, 0);
    // RMSNorm, or LayerNorm with bias nb, of x's one row (decode) or each row of a chunk (pre)
    let norm = |r: &mut Rt, nw: W, nb: Option<W>, src: u32, dst: u32, pre: bool| {
        let lnh = match nb {
            Some(_) => "const LN = true;\n@group(0) @binding(3) var<storage, read> nbw: array<WT>;\nfn nb(i: u32) -> vec2f { return unpack(nbw[i]); }",
            None => "const LN = false;\nfn nb(i: u32) -> vec2f { return vec2f(0.0); }",
        };
        let k = r.kernel(include_str!("wgsl/rmsnorm.wgsl"), &format!("{dims}\n{}\n{lnh}", nw.ty));
        let bufs = [&[src, nw.buf, dst][..], nb.map(|b| b.buf).as_slice()].concat();
        if pre { r.op_pre(k, &bufs, |c| (c, 1)) } else { r.op(k, &bufs, 1, 1) }
    };

    // embed.wgsl for table e, plus pos's rows (learned positions: Whisper's decoder), bound after the rest
    let embedk = |r: &mut Rt, e: &W, pos: Option<W>| {
        let pe = match pos {
            Some(pw) => format!("{}\n@group(0) @binding(4) var<storage, read> P: array<WT>;\nfn pe(e: u32) -> f32 {{ let v = unpack(P[e / 2u]); return select(v.x, v.y, (e & 1u) == 1u); }}", pw.ty),
            None => "fn pe(e: u32) -> f32 { return -0.0; }".into(),
        };
        let (s, z) = (e.quad.scale.replace("B[", "W["), e.quad.zero.replace("B[", "W["));
        r.kernel(include_str!("wgsl/embed.wgsl"), &format!("{dims}\nconst QOFF = {}u;\n{}\nfn sw(k: u32) -> f32 {{ return {s}; }}\nfn zw(k: u32) -> f32 {{ return {z}; }}\n{pe}", e.groups, e.quad.unq))
    };
    let pos = wh.then(|| w("model.decoder.embed_positions.weight"));
    let k_embed = embedk(&mut r, &embed, pos);
    let pb: Vec<u32> = pos.iter().map(|w| w.buf).collect();
    r.op(k_embed, &[&[p, embed.buf, x, r.best_buf][..], &pb].concat(), d.div_ceil(64), 1);
    r.op_pre(k_embed, &[&[p, embed.buf, xs, r.best_buf][..], &pb].concat(), |c| (d.div_ceil(64), c));

    // Whisper's encoder: listen()'s program, enc. 30 s of 16 kHz audio -> log-mel spectrogram (mel.wgsl) -> conv1,
    // GELU -> conv2 (stride 2), GELU (each im2col.wgsl, then a matmul), plus positions -> its layers (as the decoder's
    // prefill, but each position sees all the others) -> LayerNorm -> each decoder layer's cross-attention K and V
    // (cross), f16 as the KV cache is. All of it in one go over all 1500 positions (matmul.wgsl's tiles).
    let mut cross = vec![];
    if wh {
        let (el, ef, mels, ea) = (n("encoder_layers"), n("encoder_ffn_dim"), n("num_mel_bins"), n("max_source_positions"));
        assert!(n("encoder_attention_heads") == nh && mels <= 128, "Whisper: encoder heads unlike the decoder's, or over 128 mels");
        let (fr, nfft, hop, bins) = (2 * ea, 400, 160, 201); // frames, conv2 halves them; the STFT's
        r.samples = (fr * hop) as usize;
        r.pcm = buf(fr * hop * 4);
        r.mx = buf(4);
        let tw: Vec<f32> = (0..nfft).map(|m| (2.0 * std::f64::consts::PI * m as f64 / nfft as f64).sin_cos()).flat_map(|(s, c)| [c as f32, s as f32]).collect();
        let fb = mel_filters(mels, bins);
        let (twb, fbb, lm) = (buf(nfft * 8), buf(mels * bins * 4), buf(fr * mels * 4));
        // the activations, a row per position. ge: also conv1's and conv2's im2col rows; qe: conv1's output, and the
        // cross K | V rows
        let (xe, xen, ae) = (buf(ea * d * 4), buf(ea * d * 4), buf(ea * d * 4));
        let (qe, ge) = (buf(ea * qkv_rows * 4), buf((fr * mels * 3).max(ea * 3 * d).max(ea * ef) * 4));
        let (ekc, evc) = (buf(ea * kvd * 2), buf(ea * kvd * 2));
        // params: [0, positions, 0, 1, 2 ..] (the tokens: the positions' rows, for embed.wgsl), and conv1's [0, frames]
        let pe: Vec<u32> = [0, ea].into_iter().chain(0..ea).collect();
        let (pe_b, pf_b) = (buf(pe.len() as u32 * 4), buf(8));
        unsafe {
            gpu_write(twb, 0, tw.as_ptr() as *const u8, tw.len() * 4);
            gpu_write(fbb, 0, fb.as_ptr() as *const u8, fb.len() * 4);
            gpu_write(pe_b, 0, pe.as_ptr() as *const u8, pe.len() * 4);
            gpu_write(pf_b, 0, [0, fr].as_ptr() as *const u8, 8);
        }
        let k_mel = r.kernel(include_str!("wgsl/mel.wgsl"), &format!("const NF = {nfft}u; const HOP = {hop}u; const SAMPLES = {}u; const MELS = {mels}u; const BINS = {bins}u;", fr * hop));
        let bg = r.bind(k_mel, &[r.pcm, twb, fbb, lm, r.mx]);
        r.enc.push([bg, fr, 1, 1]);
        let im2col = |r: &mut Rt, c: u32, s: u32, ti: u32, to: u32, x: u32, y: u32| {
            let k = r.kernel(include_str!("wgsl/im2col.wgsl"), &format!("const C = {c}u; const K = 3u; const S = {s}u; const TI = {ti}u; const TO = {to}u; const LOGMEL = {};", x == lm));
            let bg = r.bind(k, &[x, y, r.mx]);
            r.enc.push([bg, (to * c * 3).div_ceil(256), 1, 1]);
        };
        let ew = |s: &str| w(&format!("model.encoder.{s}.weight"));
        let ebi = |s: &str| get(&format!("model.encoder.{s}.bias"));
        im2col(&mut r, mels, 1, fr, fr, lm, ge);
        (r.params, r.erows) = (pf_b, fr);
        r.matmul(ew("conv1"), None, true, ebi("conv1"), None, ge, qe, d, mels * 3, false);
        (r.params, r.erows) = (pe_b, ea);
        im2col(&mut r, d, 2, fr, ea, qe, ge);
        let k_pos = embedk(&mut r, &embed, None); // (the positions' dtype is the embeddings')
        r.op_pre(k_pos, &[pe_b, ew("embed_positions").buf, xe, r.best_buf], |c| (d.div_ceil(64), c));
        r.matmul(ew("conv2"), None, true, ebi("conv2"), None, ge, xe, d, 3 * d, true);
        let k_prep = r.kernel(include_str!("wgsl/qkprep.wgsl"), &format!("{attn_head}\n{NOQK}"));
        let k_attn = r.kernel(include_str!("wgsl/attnpre.wgsl"), &format!("{} const BQ = {bq}u;\n{tred}", ah(nh, qkv_rows, ea)));
        for l in 0..el {
            let ew = |s: &str| ew(&format!("layers.{l}.{s}"));
            let ebi = |s: &str| ebi(&format!("layers.{l}.{s}"));
            let proj = |part: &str| ["q", "k", "v"].map(|h| format!("model.encoder.layers.{l}.self_attn.{h}_proj.{part}"));
            norm(&mut r, ew("self_attn_layer_norm"), ebi("self_attn_layer_norm"), xe, xen, true);
            r.matmul(cat(&proj("weight"), 0).unwrap(), None, false, Some(biases(&proj("bias"))), None, xen, qe, qkv_rows, d, false);
            r.op_pre(k_prep, &[pe_b, rope_tab, qe, ekc, evc], |c| (nh + nkv, c));
            r.op_pre(k_attn, &[pe_b, qe, ekc, evc, ae], |c| (nh, c.div_ceil(bq)));
            r.matmul(ew("self_attn.out_proj"), None, false, ebi("self_attn.out_proj"), None, ae, xe, d, nh * hd, true);
            norm(&mut r, ew("final_layer_norm"), ebi("final_layer_norm"), xe, xen, true);
            r.matmul(ew("fc1"), None, true, ebi("fc1"), None, xen, ge, ef, d, false);
            r.matmul(ew("fc2"), None, false, ebi("fc2"), None, ge, xe, d, ef, true);
        }
        norm(&mut r, ew("layer_norm"), ebi("layer_norm"), xe, xen, true);
        // cross K and V: k_proj and v_proj as one matmul into rows k | v, which qkprep (no q heads) puts in place
        let k_kv = r.kernel(include_str!("wgsl/qkprep.wgsl"), &format!("{}\n{NOQK}", ah(0, 2 * kvd, 0)));
        for l in 0..layers {
            let kv = |part: &str| ["k", "v"].map(|h| format!("model.decoder.layers.{l}.encoder_attn.{h}_proj.{part}"));
            let (xk, xv) = (buf(ea * kvd * 2), buf(ea * kvd * 2));
            r.matmul(cat(&kv("weight"), 0).unwrap(), None, false, Some(biases(&kv("bias"))), None, xen, qe, 2 * kvd, d, false);
            r.op_pre(k_kv, &[pe_b, rope_tab, qe, xk, xv], |c| (nkv, c));
            cross.push((xk, xv, ea));
        }
        (r.params, r.erows) = (p, 0);
    }
    for l in 0..layers {
        if wh {
            // Whisper's decoder layer: LayerNorm -> self-attention; LayerNorm -> cross-attention, its q against the
            // encoder's K and V (cross[l]); LayerNorm -> fc1, GELU -> fc2; each added to x
            let name = |s: &str| format!("model.decoder.layers.{l}.{s}");
            let lw = |s: &str| w(&name(&format!("{s}.weight")));
            let lb = |s: &str| get(&name(&format!("{s}.bias")));
            let ln = |s: &str| (lw(s), lb(s));
            let (kc, vc) = (buf(ctx * kvd * 2), buf(ctx * kvd * 2));
            r.kv.extend([kc, vc]);
            let (xk, xv, ea) = cross[l as usize];
            let proj = |part: &str| ["q", "k", "v"].map(|h| name(&format!("self_attn.{h}_proj.{part}")));
            let (qkv_w, qkv_b) = (cat(&proj("weight"), 0).unwrap(), Some(biases(&proj("bias"))));
            let [n1, n2, n3] = ["self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"].map(ln);
            let [o, xq, xo, fc1, fc2] = ["self_attn.out_proj", "encoder_attn.q_proj", "encoder_attn.out_proj", "fc1", "fc2"].map(ln);
            let k_self = r.kernel(include_str!("wgsl/attn.wgsl"), &format!("{attn_head} {dec}\n{NOQK}"));
            let k_cross = r.kernel(include_str!("wgsl/attn.wgsl"), &format!("{} {dec}\n{NOQK}", ah(nh, qkv_rows, ea)));
            // decode
            norm(&mut r, n1.0, n1.1, x, xn, false);
            r.matvec(qkv_w, None, false, qkv_b, None, xn, qkv, qkv_rows, d, false, None);
            let bg = r.bind(k_self, &[p, rope_tab, qkv, kc, vc, part]);
            r.prog.push([bg, nkv, 1, splits]);
            r.op(k_merge, &[p, part, att], nh, 1);
            r.matvec(o.0, None, false, o.1, None, att, x, d, nh * hd, true, None);
            norm(&mut r, n2.0, n2.1, x, xn, false);
            r.matvec(xq.0, None, false, xq.1, None, xn, qkv, nh * hd, d, false, None);
            let bg = r.bind(k_cross, &[p, rope_tab, qkv, xk, xv, part]);
            r.prog.push([bg, nkv, 1, splits]);
            let k_xmerge = merge(&mut r, ea);
            r.op(k_xmerge, &[p, part, att], nh, 1);
            r.matvec(xo.0, None, false, xo.1, None, att, x, d, nh * hd, true, None);
            norm(&mut r, n3.0, n3.1, x, xn, false);
            r.matvec(fc1.0, None, true, fc1.1, None, xn, g, f, d, false, None);
            r.matvec(fc2.0, None, false, fc2.1, None, g, x, d, f, true, None);
            // prefill
            let k_prep = r.kernel(include_str!("wgsl/qkprep.wgsl"), &format!("{attn_head}\n{NOQK}"));
            let k_attn = r.kernel(include_str!("wgsl/attnpre.wgsl"), &format!("{attn_head} const BQ = {bq}u;\n{tred}"));
            let k_xattn = r.kernel(include_str!("wgsl/attnpre.wgsl"), &format!("{} const BQ = {bq}u;\n{tred}", ah(nh, nh * hd, ea)));
            norm(&mut r, n1.0, n1.1, xs, xns, true);
            r.matmul(qkv_w, None, false, qkv_b, None, xns, qkvs, qkv_rows, d, false);
            r.op_pre(k_prep, &[p, rope_tab, qkvs, kc, vc], |c| (nh + nkv, c));
            r.op_pre(k_attn, &[p, qkvs, kc, vc, atts], |c| (nh, c.div_ceil(bq)));
            r.matmul(o.0, None, false, o.1, None, atts, xs, d, nh * hd, true);
            norm(&mut r, n2.0, n2.1, xs, xns, true);
            r.matmul(xq.0, None, false, xq.1, None, xns, qkvs, nh * hd, d, false);
            r.op_pre(k_xattn, &[p, qkvs, xk, xv, atts], |c| (nh, c.div_ceil(bq)));
            r.matmul(xo.0, None, false, xo.1, None, atts, xs, d, nh * hd, true);
            norm(&mut r, n3.0, n3.1, xs, xns, true);
            r.matmul(fc1.0, None, true, fc1.1, None, xns, gs, f, d, false);
            r.matmul(fc2.0, None, false, fc2.1, None, gs, xs, d, f, true);
            continue;
        }
        let name = |s: &str| format!("model.layers.{l}.{s}");
        let lw = |s: &str| w(&name(&format!("{s}.weight")));
        let lm = |s: &str| mat(&name(&format!("{s}.weight")), bits);
        // At 4 bits, the matrices 4 bits hurt most for their size stay at 8 (eb): q/k/v, and down_proj (fc2) in the
        // first 4 and last 3 layers. That halves KL(16-bit || q4), teacher-forced over check/refs (SmolLM2-135M,
        // Qwen2.5-0.5B, Qwen3-0.6B, Llama-3.2-1B: 0.24-0.26 -> 0.11-0.13; q8 0.001), for 9-19% more weight bytes
        // (Phi-1.5: 0.033 -> 0.017, 26%). The rest of the error is spread over every matrix: no few layers hold it.
        let ld = |s: &str| mat(&name(&format!("{s}.weight")), if l < 4 || l + 3 >= layers { eb } else { bits });
        let lb = |s: &str| get(&name(&format!("{s}.bias")));
        let (kc, vc) = (buf(ctx * kvd * 2), buf(ctx * kvd * 2));
        r.kv.extend([kc, vc]);
        let proj = |part: &str| ["q", "k", "v"].map(|h| name(&format!("self_attn.{h}_proj.{part}")));
        let (qkv_w, qkv_b) = (cat(&proj("weight"), eb).expect("missing q/k/v weights"), cat(&proj("bias"), 0));
        // RMSNorms are fused into the matvecs; a LayerNorm is a dispatch of its own, into xn (xns), that both branches read
        let ln_in = ln.then(|| (lw("input_layernorm"), lb("input_layernorm")));
        let (n_in, n_post) = if ln { (None, None) } else { (Some((lw("input_layernorm"), eps)), Some((lw("post_attention_layernorm"), eps))) };
        let o = if ln { "self_attn.dense" } else { "self_attn.o_proj" };
        let (o_w, o_b) = (lm(o), lb(o));
        // MLP: m1 (gate, with up; or fc1, with a bias) -> act -> m2 (down; or fc2, with a bias)
        let (m1, up, m1_b, m2, m2_b) = match ln {
            true => (lm("mlp.fc1"), None, lb("mlp.fc1"), ld("mlp.fc2"), lb("mlp.fc2")),
            false => (lm("mlp.gate_proj"), Some(lm("mlp.up_proj")), None, ld("mlp.down_proj"), None),
        };
        // q/k norm weights (Qwen3), bound from binding `at` on
        let qk = get(&name("self_attn.q_norm.weight")).map(|qn| (qn, lw("self_attn.k_norm")));
        let qkn = |at: usize| match qk {
            Some((qn, _)) => format!(
                "const QKNORM = true; const EPS = {eps:?};\n{}\n@group(0) @binding({at}) var<storage, read> QN: array<WT>;\n@group(0) @binding({}) var<storage, read> KN: array<WT>;\n\
                 fn nq(i: u32) -> f32 {{ let w = unpack(QN[i / 2u]); return select(w.x, w.y, (i & 1u) == 1u); }}\n\
                 fn nk(i: u32) -> f32 {{ let w = unpack(KN[i / 2u]); return select(w.x, w.y, (i & 1u) == 1u); }}",
                qn.ty,
                at + 1
            ),
            None => "const QKNORM = false; const EPS = 0.0;\nfn nq(i: u32) -> f32 { return 1.0; }\nfn nk(i: u32) -> f32 { return 1.0; }".into(),
        };
        let qk_bufs: Vec<u32> = qk.iter().flat_map(|(a, b)| [a.buf, b.buf]).collect();

        // decode. Phi: fc1 reads xn before o_proj adds to x, so both branches see the same x
        let src = if let Some((nw, nb)) = ln_in {
            norm(&mut r, nw, nb, x, xn, false);
            xn
        } else {
            x
        };
        r.matvec(qkv_w, None, false, qkv_b, n_in, src, qkv, qkv_rows, d, false, None);
        let k_attn = r.kernel(include_str!("wgsl/attn.wgsl"), &format!("{attn_head} {dec}\n{}", qkn(6)));
        let bg = r.bind(k_attn, &[vec![p, rope_tab, qkv, kc, vc, part], qk_bufs.clone()].concat());
        r.prog.push([bg, nkv, 1, splits]);
        r.op(k_merge, &[p, part, att], nh, 1);
        if !ln {
            r.matvec(o_w, None, false, o_b, None, att, x, d, nh * hd, true, None);
        }
        r.matvec(m1, up, true, m1_b, n_post, src, g, f, d, false, None);
        if ln {
            r.matvec(o_w, None, false, o_b, None, att, x, d, nh * hd, true, None);
        }
        r.matvec(m2, None, false, m2_b, None, g, x, d, f, true, None);

        // prefill: the same over a chunk of tokens
        let src = if let Some((nw, nb)) = ln_in {
            norm(&mut r, nw, nb, xs, xns, true);
            xns
        } else {
            xs
        };
        r.matmul(qkv_w, None, false, qkv_b, n_in, src, qkvs, qkv_rows, d, false);
        let k_prep = r.kernel(include_str!("wgsl/qkprep.wgsl"), &format!("{attn_head}\n{}", qkn(5)));
        r.op_pre(k_prep, &[vec![p, rope_tab, qkvs, kc, vc], qk_bufs].concat(), |c| (nh + nkv, c));
        let k_attn = r.kernel(include_str!("wgsl/attnpre.wgsl"), &format!("{attn_head} const BQ = {bq}u;\n{tred}"));
        r.op_pre(k_attn, &[p, qkvs, kc, vc, atts], |c| (nh, c.div_ceil(bq)));
        if !ln {
            r.matmul(o_w, None, false, o_b, None, atts, xs, d, nh * hd, true);
        }
        r.matmul(m1, up, true, m1_b, n_post, src, gs, f, d, false);
        if ln {
            r.matmul(o_w, None, false, o_b, None, atts, xs, d, nh * hd, true);
        }
        r.matmul(m2, None, false, m2_b, None, gs, xs, d, f, true);
    }
    let k_last = r.kernel(include_str!("wgsl/last.wgsl"), &format!("const D = {d}u;"));
    r.op_pre(k_last, &[p, xs, x], |_| (d.div_ceil(64), 1));
    let tail = r.prog.len();
    let fin = if wh { "model.decoder.layer_norm" } else if ln { "model.final_layernorm" } else { "model.norm" };
    norm(&mut r, w(&format!("{fin}.weight")), get(&format!("{fin}.bias")), x, xn, false);
    let head = if head_name == embed_name { embed } else { mat(head_name, eb) };
    // lm_head's bias (Phi); Whisper: -inf for the tokens its generation config suppresses (no captions, music...)
    let head_b = match wh {
        false => get("lm_head.bias"),
        true => {
            let gc = read_json("generation_config.json");
            let sup = gc.as_ref().map(|g| g.get("suppress_tokens")).filter(|j| !j.is_null()).unwrap_or(cfg.get("suppress_tokens"));
            let (es, ninf) = match mdtype.as_str() {
                "F32" => (4, f32::NEG_INFINITY.to_le_bytes().to_vec()),
                "F16" => (2, 0xfc00u16.to_le_bytes().to_vec()),
                _ => (2, 0xff80u16.to_le_bytes().to_vec()),
            };
            let mut v = vec![0u8; rows.next_multiple_of(2) as usize * es];
            for id in sup.arr().iter().map(|j| j.num() as usize).filter(|&i| i < rows as usize) {
                v[id * es..(id + 1) * es].copy_from_slice(&ninf);
            }
            let b = buf(v.len() as u32);
            unsafe { gpu_write(b, 0, v.as_ptr(), v.len()) };
            Some(W { buf: b, ty: dtype_wgsl(&mdtype), quad: dtype_quad(&mdtype), groups: 0 })
        }
    };
    let parts = rows.div_ceil(32); // lm_head's workgroups (matvec: 32 rows each), each leaving its largest row
    let am = buf(parts * 8);
    // the final norm stays a dispatch: fused, each of lm_head's ~5k workgroups norms x again (Qwen2.5-0.5B q4: lm_head
    // 0.85 -> 0.95 GPU ms per token, for the norm's 0.03)
    r.matvec(head, None, false, head_b, None, xn, r.logits_buf, rows, d, false, Some(am));
    let k_argmax = r.kernel(include_str!("wgsl/argmax.wgsl"), &format!("const N = {parts}u;"));
    r.op(k_argmax, &[am, r.best_buf], 1, 1);
    let tail = r.prog[tail..].to_vec(); // final norm, lm_head, argmax: prefill's last token goes through them too
    for p in &mut r.pre {
        p.extend(&tail);
    }

    log(&format!(
        "ullm: {mt} {layers}L d={d} heads={nh}/{nkv}x{hd} ffn={f} vocab={vocab}{} ctx={ctx} {}{} | {} kernels, {} dispatches/token, {} per prefill chunk",
        if rows < vocab { format!(" ({rows} out)") } else { String::new() },
        ["", "gptq q4 + ", "awq q4 + "][pq.map_or(0, |a| 1 + a as usize)],
        if bits > 0 { format!("q{bits}") } else { mdtype.to_lowercase() },
        r.kernels.len(),
        r.prog.len(),
        r.pre[0].len()
    ));
    unsafe { RT = Some(r) };
    ctx
}

/// Scratch buffer the host writes text into.
#[unsafe(no_mangle)]
pub extern "C" fn inbuf(n: u32) -> *mut u8 {
    let r = rt();
    r.inbuf.resize(n as usize, 0);
    r.inbuf.as_mut_ptr()
}

/// Whisper: hear inbuf's audio (16 kHz mono f32 samples, up to 30 s): the encoder runs, and its K and V are what the
/// decoder's cross-attention reads from now on. The context is cleared (its KV came from other audio). -1: no encoder
/// (an LLM), or too long.
#[unsafe(no_mangle)]
pub extern "C" fn listen() -> i32 {
    let r = rt();
    if r.pcm == 0 || r.inbuf.len() > r.samples * 4 {
        return -1;
    }
    let mut a = std::mem::take(&mut r.inbuf);
    a.resize(r.samples * 4, 0);
    unsafe {
        gpu_write(r.pcm, 0, a.as_ptr(), a.len());
        gpu_write(r.mx, 0, [0u8; 4].as_ptr(), 4);
        gpu_run(r.enc.as_ptr() as *const u32, r.enc.len());
    }
    reset();
    0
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
    context(input())
}

/// prompt() with token ids (u32s) in inbuf.
#[unsafe(no_mangle)]
pub extern "C" fn prompt_ids() -> i32 {
    let r = rt();
    context(r.inbuf.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn context(ids: Vec<u32>) -> i32 {
    let r = rt();
    if ids.is_empty() || ids.len() >= r.ctx {
        return -1;
    }
    let keep = r.hist[..r.pos].iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
    r.hist = ids;
    r.prompt = r.hist.len();
    r.pos = keep;
    r.ahead = false;
    (r.hist.len() - keep) as i32
}

/// A snapshot is the context (save()) and the GPU state that goes with it: (buffer, bytes from its start) pairs, as u32s
/// in out_ptr/out_len: each layer's K and V rows for hist[..pos]. All else on the GPU is weights, or rewritten before
/// it is read; all else in memory is what init() makes of the model files, the same every time.
#[unsafe(no_mangle)]
pub extern "C" fn state() -> i32 {
    let r = rt();
    let n = (r.pos * r.kvd * 2) as u32;
    r.out = r.kv.iter().flat_map(|&b| [b, n]).flat_map(u32::to_le_bytes).collect();
    r.kv.len() as i32
}

/// The context, for a snapshot: [pos, rng lo, rng hi, hist..] as u32s in out_ptr/out_len.
#[unsafe(no_mangle)]
pub extern "C" fn save() -> i32 {
    let r = rt();
    let v: Vec<u32> = [r.pos as u32, r.rng as u32, (r.rng >> 32) as u32].into_iter().chain(r.hist.iter().copied()).collect();
    r.out = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    v.len() as i32
}

/// save()'s u32s, from inbuf, back (then state()'s rows go back into its buffers). -1 if they don't fit this ctx.
#[unsafe(no_mangle)]
pub extern "C" fn load() -> i32 {
    let r = rt();
    let v: Vec<u32> = r.inbuf.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if v.len() < 3 || v.len() - 3 >= r.ctx || v[0] as usize > v.len() - 3 {
        return -1;
    }
    r.rng = v[1] as u64 | (v[2] as u64) << 32;
    r.hist = v[3..].to_vec();
    r.prompt = 0;
    r.pos = (v[0] as usize).min(r.hist.len().saturating_sub(1)); // the last token runs again: its argmax isn't saved
    r.ahead = false;
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn reset() {
    let r = rt();
    r.hist.clear();
    r.prompt = 0;
    r.pos = 0;
    r.ahead = false;
}

/// Run the next unprocessed tokens: a generated one (decode), or a prompt's, up to CHUNK through the shortest
/// prefill program that fits.
/// Returns 1 when that was the last of them, after starting the readback of the next token's logits
/// (logits = 0: just the GPU's argmax): host awaits it, then calls sample().
#[unsafe(no_mangle)]
pub extern "C" fn forward(logits: u32) -> i32 {
    let r = rt();
    if logits != 0 && r.pos > 0 && r.pos == r.hist.len() {
        // the last token's step ran without its logits read back (run ahead, or before an eos), or a step run ahead
        // has written over them since: run it again
        r.ahead = false;
        r.pos -= 1;
    }
    if r.pos >= r.hist.len() {
        return 1;
    }
    let n = (r.hist.len() - r.pos).min(CHUNK as usize);
    let params = [&[r.pos as u32, n as u32], &r.hist[r.pos..r.pos + n]].concat();
    // A prompt's tokens all go through a prefill program, the last one too when it runs alone (a prompt cached
    // but for its last token, or one CHUNK·k + 1 long): decode's kernels round differently, so the same prompt would
    // otherwise answer differently depending on how much of it was cached. Generated tokens go through decode.
    let prog = if n > 1 || r.pos < r.prompt { &r.pre[PRE.iter().rposition(|&(c, _)| n <= c as usize).unwrap()] } else { &r.prog };
    unsafe {
        gpu_write(r.params, 0, params.as_ptr() as *const u8, params.len() * 4);
        gpu_run(prog.as_ptr() as *const u32, prog.len());
    }
    r.pos += n;
    if r.pos < r.hist.len() {
        return 0;
    }
    match logits {
        0 => unsafe { gpu_read(r.best_buf, &raw mut r.best[r.cur] as *mut u8, 4) }, // greedy: the GPU's argmax is all sample() needs
        _ => unsafe { gpu_read(r.logits_buf, r.logits.as_mut_ptr() as *mut u8, r.logits.len() * 4) },
    }
    1
}

/// Greedy decoding, once forward() has started reading back the argmax: run the next step now, on the GPU's own copy
/// of that argmax (embed reads it when the token is ~0), so the GPU is busy while the host waits for the readback.
/// Its argmax is read back into the other slot. Returns 0 if there is nothing to run ahead.
#[unsafe(no_mangle)]
pub extern "C" fn run_ahead() -> i32 {
    let r = rt();
    if r.ahead || r.pos == 0 || r.pos != r.hist.len() || r.pos + 1 >= r.ctx {
        return 0;
    }
    let params = [r.pos as u32, 1, u32::MAX];
    unsafe {
        gpu_write(r.params, 0, params.as_ptr() as *const u8, params.len() * 4);
        gpu_run(r.prog.as_ptr() as *const u32, r.prog.len());
        gpu_read(r.best_buf, &raw mut r.best[r.cur ^ 1] as *mut u8, 4);
    }
    r.ahead = true;
    1
}

/// Pick the next token from logits. temp <= 0: greedy. Returns id (bytes in out_ptr/out_len) or -1 on eos / full ctx.
#[unsafe(no_mangle)]
pub extern "C" fn sample(temp: f32, top_k: u32) -> i32 {
    let r = rt();
    let lg = &r.logits;
    let id = if temp <= 0.0 {
        r.best[r.cur] as usize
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
        pick + if pick >= r.keep as usize { r.skip as usize } else { 0 }
    } as u32;
    if r.eos.contains(&id) || r.hist.len() + 1 >= r.ctx {
        return -1;
    }
    r.hist.push(id);
    if r.ahead {
        // run_ahead() ran this very token (the argmax it was read from): its step is done, and the next one's is coming
        r.ahead = false;
        r.pos += 1;
        r.cur ^= 1;
    }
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
