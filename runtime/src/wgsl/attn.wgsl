// attn: causal attention, one workgroup of 256 per (q head, token, split): decode's one token, or each of the n = p[1]
// tokens of a prefill chunk (token b sits at position p[0] + b and sees the positions up to it). GQA via h / GRP.
// PREP (decode): first the head's prep, so it needs no dispatches of its own: q and its k head get the optional
// per-head RMSNorm (Qwen3 q_norm / k_norm) and RoPE (HF rotate_half, on the first 2 HALF dims), then this position's
// k and v go into the cache (by the split that reads them back). Every workgroup of a kv group writes those same
// cache rows: identical values, so the overlap is harmless.
// Prefill runs qkprep for the whole chunk first instead: a token's keys must be in the cache before others read them.
// The positions a token sees are cut into up to S splits of at least PMIN, a workgroup each (flash-decoding: decode
// alone is NH workgroups, too few to keep the GPU busy deep into a context). S = 1 (prefill): the head's output; else
// the split's weighted V sum, max and sum of exps, for attnmerge.
// A split goes through its positions in tiles of 256: a thread scores one, then each of L x G threads (a vec4 of the
// head's dims, a group of positions) folds its group's scores and V rows into an online softmax of its own. No
// reductions until the groups merge at the end: it is latency-bound, so few barriers and loads in flight together
// are what keep it short, not fewer FLOPs.
// consts: HD, HALF, NH, KVD, QKVR, GRP, SCALE, PREP, QKNORM, EPS, S. prelude: nq, nk (norm weights); KV, kv4, kvw
// (the cache's vec4s: stored type, and to / from vec4f)
@group(0) @binding(0) var<storage, read> p: array<u32>;          // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> cs: array<f32>;         // RoPE [CTX, HALF, 2] cos, sin
@group(0) @binding(2) var<storage, read> qkv: array<f32>;        // [tokens, QKVR]: q NH*HD | k KVD | v KVD
@group(0) @binding(3) var<storage, read_write> kc: array<KV>;    // [CTX, KVD / 4]
@group(0) @binding(4) var<storage, read_write> vc: array<KV>;
@group(0) @binding(5) var<storage, read_write> o: array<vec4f>;  // S = 1: [tokens, NH*HD]; else [NH, S, L + 1]
const L = HD / 4u;
const G = 256u / L;
const KV4 = KVD / 4u;
const PMIN = 64u;
var<workgroup> s: array<f32, 256>;
var<workgroup> red: array<vec2f, 256>;
var<workgroup> acc: array<vec4f, 256>;
var<workgroup> qh: array<f32, HD>;
var<workgroup> kh: array<f32, HD>;
var<workgroup> wp: vec2u;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wp = vec2u(p[0], p[1]); }
  let pn = workgroupUniformLoad(&wp);
  if (wg.y >= pn.y) { return; }
  let pos = pn.x + wg.y;
  let n = pos + 1u;
  let per = max((n + S - 1u) / S, PMIN);
  let a = min(wg.z * per, n); // this split's positions: a..b
  let b = min(a + per, n);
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
  }
  if (t < HD) { qh[t] = qv; kh[t] = kv; }
  workgroupBarrier();
  if (PREP && t < 2u * HALF) {
    // RoPE: dims t and its partner u, HALF away, turn together; each thread computes its own from both
    let j = t % HALF;
    let u = select(t - HALF, t + HALF, t < HALF);
    let c = cs[(pos * HALF + j) * 2u];
    let sn = select(1.0, -1.0, t < HALF) * cs[(pos * HALF + j) * 2u + 1u];
    qv = qv * c + sn * qh[u];
    kv = kv * c + sn * kh[u];
  }
  workgroupBarrier();
  if (PREP && t < HD) { qh[t] = qv; kh[t] = kv; }
  workgroupBarrier();
  if (PREP && t < L && a <= pos && pos < b) {
    let i = 4u * t;
    let vb = kb + KVD + i;
    kc[pos * KV4 + ko + t] = kvw(vec4f(kh[i], kh[i + 1u], kh[i + 2u], kh[i + 3u]));
    vc[pos * KV4 + ko + t] = kvw(vec4f(qkv[vb], qkv[vb + 1u], qkv[vb + 2u], qkv[vb + 3u]));
  }
  storageBarrier();

  let e = t % L;
  let g = t / L;
  var m = -3.4e38; // this thread's group of positions: running max of their scores, sum of exps, weighted V sum
  var z = 0.0;
  var av = vec4f(0.0);
  for (var j0 = a; j0 < b; j0 += 256u) {
    let j = j0 + t;
    if (j < b) {
      var d = 0.0;
      for (var i = 0u; i < L; i++) { d += dot(vec4f(qh[4u * i], qh[4u * i + 1u], qh[4u * i + 2u], qh[4u * i + 3u]), kv4(kc[j * KV4 + ko + i])); }
      s[t] = d * SCALE;
    }
    workgroupBarrier();
    if (g < G) {
      // the group's max in this tile first, so a position costs one exp; then its V rows four at a time, so their
      // loads are in flight together
      let lim = min(256u, b - j0);
      var mn = m;
      for (var jj = g; jj < lim; jj += G) { mn = max(mn, s[jj]); }
      let c = exp(m - mn);
      z *= c;
      av *= c;
      m = mn;
      let vb = j0 * KV4 + ko + e;
      var jj = g;
      for (; jj + 3u * G < lim; jj += 4u * G) {
        let v0 = kv4(vc[vb + jj * KV4]);
        let v1 = kv4(vc[vb + (jj + G) * KV4]);
        let v2 = kv4(vc[vb + (jj + 2u * G) * KV4]);
        let v3 = kv4(vc[vb + (jj + 3u * G) * KV4]);
        let pe = exp(vec4f(s[jj], s[jj + G], s[jj + 2u * G], s[jj + 3u * G]) - m);
        z += pe.x + pe.y + pe.z + pe.w;
        av += pe.x * v0 + pe.y * v1 + pe.z * v2 + pe.w * v3;
      }
      for (; jj < lim; jj += G) {
        let pe = exp(s[jj] - m);
        z += pe;
        av += pe * kv4(vc[vb + jj * KV4]);
      }
    }
    workgroupBarrier();
  }
  acc[t] = av;
  if (e == 0u) { red[g] = vec2f(m, z); }
  workgroupBarrier();
  if (t < L) {
    var mx = -3.4e38;
    for (var k = 0u; k < G; k++) { mx = max(mx, red[k].x); }
    var sum = vec4f(0.0);
    var zs = 0.0;
    for (var k = 0u; k < G; k++) {
      let w = exp(red[k].x - mx);
      sum += w * acc[k * L + t];
      zs += w * red[k].y;
    }
    if (S == 1u) {
      o[(wg.y * NH + wg.x) * L + t] = sum / zs;
    } else {
      let at = (wg.x * S + wg.z) * (L + 1u);
      o[at + t] = sum;
      if (t == 0u) { o[at + L] = vec4f(mx, zs, 0.0, 0.0); }
    }
  }
}
