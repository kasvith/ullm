// qkprep: prefill's attention prep for every token of the chunk (decode's attn does it inline): optional per-head
// RMSNorm (Qwen3 q_norm / k_norm) and RoPE for q heads (in place) and k heads (into the cache at their position),
// v into the cache. One workgroup of 64 per (head, token): heads 0..NH are q, NH.. are the kv heads. RoPE turns the
// first 2 HALF dims of a head (all of them, unless partial rotary).
// consts: HD, HALF, NH, KVD, QKVR (a token's row in qkv), QKNORM, EPS. prelude: nq, nk; KV, kvw (the cache's vec4s)
@group(0) @binding(0) var<storage, read> p: array<u32>;          // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> cs: array<f32>;         // RoPE [CTX, HALF, 2] cos, sin
@group(0) @binding(2) var<storage, read_write> qkv: array<f32>;  // [chunk, QKVR]: q NH*HD | k KVD | v KVD
@group(0) @binding(3) var<storage, read_write> kc: array<KV>;    // [CTX, KVD / 4]
@group(0) @binding(4) var<storage, read_write> vc: array<KV>;
var<workgroup> red: array<f32, 64>;
var<workgroup> hv: array<f32, HD>;
var<workgroup> wn: u32;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wn = p[1]; }
  let n = workgroupUniformLoad(&wn);
  if (wg.y >= n) { return; }
  let pos = p[0] + wg.y;
  let isq = wg.x < NH;
  let base = wg.y * QKVR + wg.x * HD; // q heads, then k heads, sit back to back in the row
  var s = 0.0;
  for (var i = t; i < HD; i += 64u) {
    hv[i] = qkv[base + i];
    s += hv[i] * hv[i];
  }
  if (QKNORM) {
    red[t] = s;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
      if (t < k) { red[t] += red[t + k]; }
      workgroupBarrier();
    }
    let rs = inverseSqrt(red[0] / f32(HD) + EPS);
    for (var i = t; i < HD; i += 64u) { hv[i] *= rs * select(nk(i), nq(i), isq); }
  }
  workgroupBarrier();
  for (var j = t; j < HALF; j += 64u) {
    let c = cs[(pos * HALF + j) * 2u];
    let sn = cs[(pos * HALF + j) * 2u + 1u];
    let a = hv[j];
    let z = hv[j + HALF];
    hv[j] = a * c - z * sn;
    hv[j + HALF] = z * c + a * sn;
  }
  workgroupBarrier();
  if (isq) {
    for (var i = t; i < HD; i += 64u) { qkv[base + i] = hv[i]; }
  } else {
    let kd = pos * (KVD / 4u) + (wg.x - NH) * (HD / 4u); // kv heads: this position's cache row
    for (var e = t; e < HD / 4u; e += 64u) {
      let i = 4u * e;
      let vb = base + KVD + i;
      kc[kd + e] = kvw(vec4f(hv[i], hv[i + 1u], hv[i + 2u], hv[i + 3u]));
      vc[kd + e] = kvw(vec4f(qkv[vb], qkv[vb + 1u], qkv[vb + 2u], qkv[vb + 3u]));
    }
  }
}
