// attnpre: prefill's causal attention as a flash-attention tile: one workgroup of NT = 8 BQ threads per (q head, BQ
// tokens of the chunk); token b sits at position p[0] + b and sees the positions up to it. qkprep has already normed
// and turned q and k, and put the chunk's k and v into the cache. GQA via h / GRP.
// The workgroup walks the positions in tiles of 32: their K and V rows go into workgroup memory once for all BQ
// tokens, as cached (f16), 8 dims per vec4u: on Apple GPUs a workgroup-memory load costs about the same whatever its
// width. A token's 8 threads each score 4 of a tile's positions against its q, share the tile's max (tmax: subgroup
// shuffles, or workgroup memory) and turn each score into its exp once, for an online softmax; then each adds the
// tile's p-weighted V rows into its own 8-dim slices of the token's output: all 32 of them, p being 0 past the last
// position and the V row too, so the loop has a constant bound and unrolls (attnpre 48 -> 34 ms of a 4096-token
// prompt's last chunk, Qwen2.5-0.5B q4, M1 Pro).
// XN > 0 (Whisper's encoder and cross-attention): every token sees all XN positions, not causal.
// consts: HD, NH, KVD, QKVR, GRP, SCALE, XN, BQ. prelude: KV (4 f16 in a vec2u: the cache's); tmax, tsum (max and sum
// over a token's 8 threads)
@group(0) @binding(0) var<storage, read> p: array<u32>;         // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> qkv: array<f32>;       // [CHUNK, QKVR]: q NH*HD | k KVD | v KVD
@group(0) @binding(2) var<storage, read> kc: array<KV>;         // [CTX, KVD / 4]
@group(0) @binding(3) var<storage, read> vc: array<KV>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>; // [CHUNK, NH*HD]
const L = HD / 4u;
const L8 = HD / 8u;
const LP = L8 + 1u; // a K or V row in workgroup memory, padded: the rows read at once fall in different banks
const KV4 = KVD / 4u;
const NT = 8u * BQ;
const BKV = 32u;
const DT = (L8 + 7u) / 8u; // a thread's 8-dim slices of the output (the last may be past HD)
const MASK = -1e30;
var<workgroup> qs: array<vec4f, BQ * L>;  // [token][dims / 4]
var<workgroup> ks: array<vec4u, BKV * LP>; // [position][dims / 8]
var<workgroup> vs: array<vec4u, BKV * LP>;
var<workgroup> ps: array<f32, BKV * BQ>;  // [position][token]: exp(score - max)
var<workgroup> red: array<f32, NT>;
var<workgroup> wp: vec2u;

fn lo(u: vec4u) -> vec4f { return vec4f(unpack2x16float(u.x), unpack2x16float(u.y)); }
fn hi(u: vec4u) -> vec4f { return vec4f(unpack2x16float(u.z), unpack2x16float(u.w)); }

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wp = vec2u(p[0], p[1]); }
  let pn = workgroupUniformLoad(&wp);
  let b0 = wg.y * BQ;
  if (b0 >= pn.y) { return; }
  let n = select(pn.x + min(b0 + BQ, pn.y), XN, XN > 0u); // the positions the last token sees
  let ko = wg.x / GRP * L;
  for (var i = t; i < BQ * L; i += NT) {
    let qi = (b0 + i / L) * QKVR + wg.x * HD + 4u * (i % L); // (tokens past n: unused)
    qs[i] = vec4f(qkv[qi], qkv[qi + 1u], qkv[qi + 2u], qkv[qi + 3u]);
  }
  let tq = t / 8u; // this thread's token, b0 + tq
  let tk = t % 8u; // its positions in a tile: tk + 8 i; its output slices: tk + 8 d
  let pos = pn.x + b0 + tq;
  var m = -3.4e38;
  var z = 0.0;
  var acc: array<vec4f, 2u * DT>;
  for (var j0 = 0u; j0 < n; j0 += BKV) {
    workgroupBarrier(); // the last tile's readers are done (first: qs is written)
    for (var i = t; i < BKV * L8; i += NT) {
      let j = j0 + i / L8;
      var kk = vec4u(0u);
      var vv = vec4u(0u);
      if (j < n) {
        let c = j * KV4 + ko + 2u * (i % L8);
        kk = vec4u(kc[c], kc[c + 1u]);
        vv = vec4u(vc[c], vc[c + 1u]);
      }
      ks[i / L8 * LP + i % L8] = kk;
      vs[i / L8 * LP + i % L8] = vv;
    }
    workgroupBarrier();
    var s = vec4f(0.0);
    for (var e = 0u; e < L8; e++) {
      let q0 = qs[tq * L + 2u * e];
      let q1 = qs[tq * L + 2u * e + 1u];
      let k0 = ks[tk * LP + e];
      let k1 = ks[(tk + 8u) * LP + e];
      let k2 = ks[(tk + 16u) * LP + e];
      let k3 = ks[(tk + 24u) * LP + e];
      s += vec4f(dot(q0, lo(k0)) + dot(q1, hi(k0)), dot(q0, lo(k1)) + dot(q1, hi(k1)), dot(q0, lo(k2)) + dot(q1, hi(k2)), dot(q0, lo(k3)) + dot(q1, hi(k3)));
    }
    let jt = j0 + tk + vec4u(0u, 8u, 16u, 24u);
    s = select(vec4f(MASK), s * SCALE, select(jt <= vec4u(pos), (jt < vec4u(n)), XN > 0u));
    let mt = tmax(max(m, max(max(s.x, s.y), max(s.z, s.w))), t);
    let c = exp(m - mt);
    m = mt;
    let pe = exp(s - m);
    z = z * c + pe.x + pe.y + pe.z + pe.w;
    ps[tk * BQ + tq] = pe.x;
    ps[(tk + 8u) * BQ + tq] = pe.y;
    ps[(tk + 16u) * BQ + tq] = pe.z;
    ps[(tk + 24u) * BQ + tq] = pe.w;
    for (var d = 0u; d < 2u * DT; d++) { acc[d] *= c; }
    workgroupBarrier();
    for (var j = 0u; j < BKV; j++) { // all of the tile: p is 0 past n, and so is the V row
      let pj = ps[j * BQ + tq];
      for (var d = 0u; d < DT; d++) {
        let e = tk + 8u * d;
        if (e < L8) {
          let v = vs[j * LP + e];
          acc[2u * d] += pj * lo(v);
          acc[2u * d + 1u] += pj * hi(v);
        }
      }
    }
  }
  z = tsum(z, t);
  if (b0 + tq < pn.y) {
    for (var d = 0u; d < DT; d++) {
      let e = tk + 8u * d;
      if (e < L8) {
        let ob = ((b0 + tq) * NH + wg.x) * L + 2u * e;
        o[ob] = acc[2u * d] / z;
        o[ob + 1u] = acc[2u * d + 1u] / z;
      }
    }
  }
}
