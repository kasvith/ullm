// attnpre: prefill's causal attention, one workgroup of 256 per (q head, TQ tokens of the chunk); token b sits at
// position p[0] + b and sees the positions up to it. qkprep has already normed and turned q and k, and put the chunk's
// k and v into the cache. GQA via h / GRP.
// Each K and V row loaded serves all TQ tokens (a token past its own position scores MASK there): that sharing is what
// makes it faster than a workgroup per token. Otherwise it works as decode's attn.wgsl does, in one split: tiles of
// 256 positions, a thread scores one for each token, then each of L x G threads (a vec4 of the head's dims, a group of
// positions) folds its group's scores and V rows into an online softmax per token; the groups merge at the end.
// consts: HD, NH, KVD, QKVR, GRP, SCALE, TQ. prelude: KV, kv4 (the cache's vec4s: stored type, to vec4f)
@group(0) @binding(0) var<storage, read> p: array<u32>;         // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> qkv: array<f32>;       // [CHUNK, QKVR]: q NH*HD | k KVD | v KVD
@group(0) @binding(2) var<storage, read> kc: array<KV>;         // [CTX, KVD / 4]
@group(0) @binding(3) var<storage, read> vc: array<KV>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>; // [CHUNK, NH*HD]
const L = HD / 4u;
const G = 256u / L;
const KV4 = KVD / 4u;
const MASK = -1e30; // above the -3.4e38 a running max starts at: a group of masked scores only weighs 0 in the merge
var<workgroup> s: array<f32, TQ * 256u>; // [token][tile position]: scores
var<workgroup> red: array<vec2f, 256>;
var<workgroup> acc: array<vec4f, 256>;
var<workgroup> qh: array<f32, TQ * HD>;
var<workgroup> wp: vec2u;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wp = vec2u(p[0], p[1]); }
  let pn = workgroupUniformLoad(&wp);
  let b0 = wg.y * TQ;
  if (b0 >= pn.y) { return; }
  let pos = pn.x + b0;               // the first token's position
  let n = pn.x + min(b0 + TQ, pn.y); // the positions the last one sees
  let ko = wg.x / GRP * L;
  if (t < HD) {
    for (var q = 0u; q < TQ; q++) { qh[q * HD + t] = qkv[(b0 + q) * QKVR + wg.x * HD + t]; } // (past n: unused)
  }
  workgroupBarrier();

  let e = t % L;
  let g = t / L;
  // this thread's group of positions, per token: running max of their scores, sum of exps, weighted V sum
  var m: array<f32, TQ>;
  var z: array<f32, TQ>;
  var av: array<vec4f, TQ>;
  for (var q = 0u; q < TQ; q++) { m[q] = -3.4e38; }
  for (var j0 = 0u; j0 < n; j0 += 256u) {
    let j = j0 + t;
    if (j < n) {
      var d: array<f32, TQ>;
      for (var i = 0u; i < L; i++) {
        let k4 = kv4(kc[j * KV4 + ko + i]);
        for (var q = 0u; q < TQ; q++) {
          let qi = q * HD + 4u * i;
          d[q] += dot(vec4f(qh[qi], qh[qi + 1u], qh[qi + 2u], qh[qi + 3u]), k4);
        }
      }
      for (var q = 0u; q < TQ; q++) { s[q * 256u + t] = select(MASK, d[q] * SCALE, j <= pos + q); }
    }
    workgroupBarrier();
    if (g < G) {
      // the group's max in this tile first, so a position costs one exp per token; then its V rows four at a time, so
      // their loads are in flight together
      let lim = min(256u, n - j0);
      for (var q = 0u; q < TQ; q++) {
        var mn = m[q];
        for (var jj = g; jj < lim; jj += G) { mn = max(mn, s[q * 256u + jj]); }
        let c = exp(m[q] - mn);
        z[q] *= c;
        av[q] *= c;
        m[q] = mn;
      }
      let vb = j0 * KV4 + ko + e;
      var jj = g;
      for (; jj + 3u * G < lim; jj += 4u * G) {
        let v0 = kv4(vc[vb + jj * KV4]);
        let v1 = kv4(vc[vb + (jj + G) * KV4]);
        let v2 = kv4(vc[vb + (jj + 2u * G) * KV4]);
        let v3 = kv4(vc[vb + (jj + 3u * G) * KV4]);
        for (var q = 0u; q < TQ; q++) {
          let sb = q * 256u + jj;
          let pe = exp(vec4f(s[sb], s[sb + G], s[sb + 2u * G], s[sb + 3u * G]) - m[q]);
          z[q] += pe.x + pe.y + pe.z + pe.w;
          av[q] += pe.x * v0 + pe.y * v1 + pe.z * v2 + pe.w * v3;
        }
      }
      for (; jj < lim; jj += G) {
        let v = kv4(vc[vb + jj * KV4]);
        for (var q = 0u; q < TQ; q++) {
          let pe = exp(s[q * 256u + jj] - m[q]);
          z[q] += pe;
          av[q] += pe * v;
        }
      }
    }
    workgroupBarrier();
  }
  for (var q = 0u; q < TQ; q++) {
    acc[t] = av[q];
    if (e == 0u) { red[g] = vec2f(m[q], z[q]); }
    workgroupBarrier();
    if (t < L && b0 + q < pn.y) {
      var mx = -3.4e38;
      for (var k = 0u; k < G; k++) { mx = max(mx, red[k].x); }
      var sum = vec4f(0.0);
      var zs = 0.0;
      for (var k = 0u; k < G; k++) {
        let w = exp(red[k].x - mx);
        sum += w * acc[k * L + t];
        zs += w * red[k].y;
      }
      o[((b0 + q) * NH + wg.x) * L + t] = sum / zs;
    }
    workgroupBarrier();
  }
}
