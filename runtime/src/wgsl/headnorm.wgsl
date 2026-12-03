// headnorm: per-head RMSNorm in place (Qwen3 q_norm / k_norm). one workgroup per head. consts: HD, EPS. prelude: WT, unpack
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<WT>; // weight pairs [HD/2], shared by all heads
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let o = wg.x * HD;
  var s = 0.0;
  for (var i = t; i < HD; i += 64u) { s += x[o + i] * x[o + i]; }
  red[t] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }
  let r = inverseSqrt(red[0] / f32(HD) + EPS);
  for (var i = t; i < HD / 2u; i += 64u) {
    let ww = unpack(w[i]);
    x[o + 2u * i] *= r * ww.x;
    x[o + 2u * i + 1u] *= r * ww.y;
  }
}
