// attn: decode's causal attention, one workgroup of 256 per (kv head, split): the token at position p[0] sees the
// positions up to it. The GRP q heads that share a kv head (GQA) are handled together, so the split's K and V rows
// come from memory once for all of them. (Prefill: qkprep, then attnpre.)
// First the heads' prep, so it needs no dispatches of its own: a thread per block of a head's dims (4 RoPE pairs, or 4
// dims past the rotary ones) loads its q or k values and their cos / sin at once, applies the optional per-head RMSNorm
// (Qwen3 q_norm / k_norm) and RoPE (HF rotate_half, on the first 2 HALF dims) in registers; the split that holds this
// position writes its k and v into the cache.
// The positions are cut into up to S splits of at least PMIN, a workgroup each (flash-decoding: a workgroup per kv head
// alone is too few to keep the GPU busy); splits past the context return at once. Each writes, per q head, its weighted
// V sum, max and sum of exps, for attnmerge.
// A split goes through its positions in tiles of TP: a thread scores each (position, head) pair, a position's heads on
// neighbouring threads so they share their K row's loads; then each of L8 x GRP x G threads (8 of the dims, a head, a
// group of positions) folds its group's scores and V rows into an online softmax of its own, the GRP heads of the
// same dims sharing their V loads. K and V go 8 f16 to a 16-byte load. No reductions until the groups merge at the end:
// it is latency-bound, so few barriers and loads in flight together are what keep it short, not fewer FLOPs.
// XN > 0 (Whisper's cross-attention): the token sees all XN positions of K and V (the encoder's), and writes none.
// consts: HD, HALF, NH, KVD, QKVR, GRP, SCALE, XN, QKNORM, EPS, S, PMIN, TP. prelude: nq, nk (norm weights)
@group(0) @binding(0) var<storage, read> p: array<u32>;          // [pos, 1, token]
@group(0) @binding(1) var<storage, read> cs: array<f32>;         // RoPE [CTX, HALF, 2] cos, sin
@group(0) @binding(2) var<storage, read> qkv: array<f32>;        // [QKVR]: q NH*HD | k KVD | v KVD
@group(0) @binding(3) var<storage, read_write> kc: array<vec4u>; // [CTX, KVD / 8]: f16, 8 to a vec4u
@group(0) @binding(4) var<storage, read_write> vc: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> o: array<vec4f>;  // [NH, S, L + 1]
const L = HD / 4u;
const L8 = HD / 8u;
const G = 256u / (L8 * GRP); // groups of positions
const KV8 = KVD / 8u;
const R = HALF / 4u; // prep: blocks of 4 RoPE pairs per head, then blocks of 4 dims past them
const IH = R + (HD - 2u * HALF) / 4u;
const ITEMS = (GRP + 1u) * IH; // the group's q heads, then its k head
const LP = L + 1u; // a head's vec4s in qh, padded so the heads' reads fall in different banks
var<workgroup> qh: array<vec4f, (GRP + 1u) * LP>;
var<workgroup> s: array<f32, max(GRP * TP, ITEMS)>; // scores [GRP, TP]; first the prep's sums of squares
var<workgroup> acc: array<vec4f, 512>;
var<workgroup> mz: array<vec2f, GRP * G>;
var<workgroup> wp: u32;

fn lo(w: vec4u) -> vec4f { return vec4f(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn hi(w: vec4u) -> vec4f { return vec4f(unpack2x16float(w.z), unpack2x16float(w.w)); }
fn pk(a: vec4f, b: vec4f) -> vec4u { return vec4u(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw)); }
fn nw(k: bool, d: u32) -> vec4f {
  if (k) { return vec4f(nk(d), nk(d + 1u), nk(d + 2u), nk(d + 3u)); }
  return vec4f(nq(d), nq(d + 1u), nq(d + 2u), nq(d + 3u));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wp = p[0]; }
  let pos = workgroupUniformLoad(&wp);
  let n = select(pos + 1u, XN, XN > 0u);
  let per = max((n + S - 1u) / S, PMIN);
  let a = wg.z * per; // this split's positions: a..b
  if (a >= n) { return; }
  let b = min(a + per, n);
  let kvh = wg.x;
  let last = XN == 0u && pos < b; // the split that holds pos: it writes pos's k and v

  // prep: item t is block bk of head h
  let it = t < ITEMS;
  let h = t / IH;
  let bk = t % IH;
  let rot = bk < R;
  let d0 = select(2u * HALF + 4u * (bk - R), 4u * bk, rot);
  let src = select(NH * HD + kvh * HD, (kvh * GRP + h) * HD, h < GRP) + d0;
  var x = vec4f(0.0);
  var y = vec4f(0.0);
  var c = vec4f(1.0);
  var sn = vec4f(0.0);
  if (it) {
    x = vec4f(qkv[src], qkv[src + 1u], qkv[src + 2u], qkv[src + 3u]);
    if (rot) {
      y = vec4f(qkv[src + HALF], qkv[src + HALF + 1u], qkv[src + HALF + 2u], qkv[src + HALF + 3u]);
      let cb = (pos * HALF + d0) * 2u;
      c = vec4f(cs[cb], cs[cb + 2u], cs[cb + 4u], cs[cb + 6u]);
      sn = vec4f(cs[cb + 1u], cs[cb + 3u], cs[cb + 5u], cs[cb + 7u]);
    }
  }
  if (last && t < L8) {
    let v = NH * HD + KVD + kvh * HD + 8u * t;
    vc[pos * KV8 + kvh * L8 + t] =
      pk(vec4f(qkv[v], qkv[v + 1u], qkv[v + 2u], qkv[v + 3u]), vec4f(qkv[v + 4u], qkv[v + 5u], qkv[v + 6u], qkv[v + 7u]));
  }
  if (QKNORM) {
    if (it) { s[t] = dot(x, x) + dot(y, y); }
    workgroupBarrier();
    if (it) {
      var ss = 0.0;
      for (var k = 0u; k < IH; k++) { ss += s[h * IH + k]; }
      let rs = inverseSqrt(ss / f32(HD) + EPS);
      x *= rs * nw(h == GRP, d0);
      y *= rs * nw(h == GRP, d0 + HALF);
    }
  }
  if (it) {
    let q = h * LP + d0 / 4u;
    if (rot) {
      qh[q] = x * c - y * sn;
      qh[q + HALF / 4u] = y * c + x * sn;
    } else {
      qh[q] = x;
    }
  }
  workgroupBarrier();
  if (last && t < L8) {
    let k = GRP * LP + 2u * t;
    kc[pos * KV8 + kvh * L8 + t] = pk(qh[k], qh[k + 1u]);
  }
  storageBarrier();

  let e = t % L8;
  let hv = (t / L8) % GRP;
  let g = t / (L8 * GRP);
  var m = -3.4e38; // this thread's head and group of positions: running max of their scores, sum of exps, weighted V sum
  var z = 0.0;
  var a0 = vec4f(0.0);
  var a1 = vec4f(0.0);
  for (var j0 = a; j0 < b; j0 += TP) {
    let lim = min(TP, b - j0);
    for (var i = t; i < lim * GRP; i += 256u) {
      let j = i / GRP;
      let hq = (i % GRP) * LP;
      let kr = (j0 + j) * KV8 + kvh * L8;
      var d = 0.0;
      for (var k = 0u; k < L8; k++) {
        let w = kc[kr + k];
        d += dot(qh[hq + 2u * k], lo(w)) + dot(qh[hq + 2u * k + 1u], hi(w));
      }
      s[(i % GRP) * TP + j] = d * SCALE;
    }
    workgroupBarrier();
    if (g < G) {
      // the group's max in this tile first, so a position costs one exp; then its V rows four at a time, so their
      // loads are in flight together
      let sh = hv * TP;
      var mn = m;
      for (var jj = g; jj < lim; jj += G) { mn = max(mn, s[sh + jj]); }
      let r = exp(m - mn);
      z *= r;
      a0 *= r;
      a1 *= r;
      m = mn;
      let vb = j0 * KV8 + kvh * L8 + e;
      var jj = g;
      for (; jj + 3u * G < lim; jj += 4u * G) {
        let v0 = vc[vb + jj * KV8];
        let v1 = vc[vb + (jj + G) * KV8];
        let v2 = vc[vb + (jj + 2u * G) * KV8];
        let v3 = vc[vb + (jj + 3u * G) * KV8];
        let pe = exp(vec4f(s[sh + jj], s[sh + jj + G], s[sh + jj + 2u * G], s[sh + jj + 3u * G]) - m);
        z += pe.x + pe.y + pe.z + pe.w;
        a0 += pe.x * lo(v0) + pe.y * lo(v1) + pe.z * lo(v2) + pe.w * lo(v3);
        a1 += pe.x * hi(v0) + pe.y * hi(v1) + pe.z * hi(v2) + pe.w * hi(v3);
      }
      for (; jj < lim; jj += G) {
        let pe = exp(s[sh + jj] - m);
        let v = vc[vb + jj * KV8];
        z += pe;
        a0 += pe * lo(v);
        a1 += pe * hi(v);
      }
    }
    workgroupBarrier();
  }
  acc[t] = a0;
  acc[256u + t] = a1;
  if (e == 0u && g < G) { mz[hv + GRP * g] = vec2f(m, z); }
  workgroupBarrier();
  if (t < GRP * L8) {
    // thread (e, hv) of group 0: its head's groups merged
    var mx = -3.4e38;
    for (var k = 0u; k < G; k++) { mx = max(mx, mz[hv + GRP * k].x); }
    var s0 = vec4f(0.0);
    var s1 = vec4f(0.0);
    var zs = 0.0;
    for (var k = 0u; k < G; k++) {
      let w = exp(mz[hv + GRP * k].x - mx);
      s0 += w * acc[t + k * GRP * L8];
      s1 += w * acc[256u + t + k * GRP * L8];
      zs += w * mz[hv + GRP * k].y;
    }
    let at = ((kvh * GRP + hv) * S + wg.z) * (L + 1u);
    o[at + 2u * e] = s0;
    o[at + 2u * e + 1u] = s1;
    if (e == 0u) { o[at + L] = vec4f(mx, zs, 0.0, 0.0); }
  }
}
