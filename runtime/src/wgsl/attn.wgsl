// attn: causal attention, one workgroup of 256 per (q head, token): decode's one token, or each of the n = p[1]
// tokens of a prefill chunk (token b sits at position p[0] + b and sees the positions up to it). GQA via h / GRP.
// PREP (decode): first the head's prep, so it needs no dispatches of its own: q and its k head get the optional
// per-head RMSNorm (Qwen3 q_norm / k_norm) and RoPE (HF rotate_half), then this position's k and v go into the
// cache. Every workgroup of a kv group writes those same cache rows: identical values, so the overlap is harmless.
// Prefill runs qkprep for the whole chunk first instead: a token's keys must be in the cache before others read them.
// scores: a thread per position. weighted V sum: L threads per head (a vec4 of dims each) x G position groups.
// consts: CTX, HD, HALF, NH, KVD, QKVR, GRP, SCALE, PREP, QKNORM, EPS. prelude: nq, nk (norm weights)
// ponytail: whole score row in workgroup memory, 1 workgroup/head; split positions over workgroups (flash-decoding) for long ctx
@group(0) @binding(0) var<storage, read> p: array<u32>;          // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> cs: array<f32>;         // RoPE [CTX, HALF, 2] cos, sin
@group(0) @binding(2) var<storage, read> qkv: array<f32>;        // [tokens, QKVR]: q NH*HD | k KVD | v KVD
@group(0) @binding(3) var<storage, read_write> kc: array<vec4f>; // [CTX, KVD]
@group(0) @binding(4) var<storage, read_write> vc: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> o: array<vec4f>;  // [tokens, NH*HD]
const L = HD / 4u;
const G = 256u / L;
const KV4 = KVD / 4u;
var<workgroup> s: array<f32, CTX>;
var<workgroup> red: array<vec2f, 256>;
var<workgroup> acc: array<vec4f, 256>;
var<workgroup> qh: array<f32, HD>;
var<workgroup> kh: array<f32, HD>;
var<workgroup> wn: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wn = p[1]; }
  let nt = workgroupUniformLoad(&wn);
  if (wg.y >= nt) { return; }
  let pos = p[0] + wg.y;
  let row = wg.y * QKVR;
  let kvh = wg.x / GRP;
  let kb = row + NH * HD + kvh * HD;
  let ko = kvh * L;

  var qv = 0.0;
  var kv = 0.0;
  if (t < HD) { qv = qkv[row + wg.x * HD + t]; kv = qkv[kb + t]; }
  if (PREP && QKNORM) {
    red[t] = vec2f(qv * qv, kv * kv);
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
      if (t < k) { red[t] += red[t + k]; }
      workgroupBarrier();
    }
    let rs = inverseSqrt(red[0] / f32(HD) + EPS);
    if (t < HD) { qv *= rs.x * nq(t); kv *= rs.y * nk(t); }
    workgroupBarrier();
  }
  if (t < HD) { qh[t] = qv; kh[t] = kv; }
  workgroupBarrier();
  if (PREP && t < HALF) {
    let c = cs[(pos * HALF + t) * 2u];
    let sn = cs[(pos * HALF + t) * 2u + 1u];
    let a = qh[t];
    let b = qh[t + HALF];
    qh[t] = a * c - b * sn;
    qh[t + HALF] = b * c + a * sn;
    let ka = kh[t];
    let kz = kh[t + HALF];
    kh[t] = ka * c - kz * sn;
    kh[t + HALF] = kz * c + ka * sn;
  }
  workgroupBarrier();
  if (PREP && t < L) {
    let i = 4u * t;
    let vb = kb + KVD + i;
    kc[pos * KV4 + ko + t] = vec4f(kh[i], kh[i + 1u], kh[i + 2u], kh[i + 3u]);
    vc[pos * KV4 + ko + t] = vec4f(qkv[vb], qkv[vb + 1u], qkv[vb + 2u], qkv[vb + 3u]);
  }
  storageBarrier();

  let n = pos + 1u;
  var m = -3.4e38;
  for (var j = t; j < n; j += 256u) {
    var d = 0.0;
    for (var e = 0u; e < L; e++) { d += dot(vec4f(qh[4u * e], qh[4u * e + 1u], qh[4u * e + 2u], qh[4u * e + 3u]), kc[j * KV4 + ko + e]); }
    s[j] = d * SCALE;
    m = max(m, s[j]);
  }
  red[t].x = m;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { red[t].x = max(red[t].x, red[t + k].x); }
    workgroupBarrier();
  }
  let mx = red[0].x;
  workgroupBarrier();

  var z = 0.0;
  for (var j = t; j < n; j += 256u) {
    let e = exp(s[j] - mx);
    s[j] = e;
    z += e;
  }
  red[t].x = z;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { red[t].x += red[t + k].x; }
    workgroupBarrier();
  }

  let e = t % L;
  let g = t / L;
  var a = vec4f(0.0);
  if (g < G) {
    for (var j = g; j < n; j += G) { a += s[j] * vc[j * KV4 + ko + e]; }
  }
  acc[t] = a;
  workgroupBarrier();
  if (t < L) {
    var sum = vec4f(0.0);
    for (var k = 0u; k < G; k++) { sum += acc[k * L + t]; }
    o[(wg.y * NH + wg.x) * L + t] = sum / red[0].x;
  }
}
