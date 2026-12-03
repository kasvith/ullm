// rmsnorm: y = x * rsqrt(mean(x^2) + EPS) * w. one workgroup. consts: D, D2, EPS. prelude: WT, unpack
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<WT>; // weight pairs [D2]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var s = 0.0;
  for (var i = t; i < D; i += 256u) { s += x[i] * x[i]; }
  red[t] = s;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }
  let r = inverseSqrt(red[0] / f32(D) + EPS);
  for (var i = t; i < D2; i += 256u) {
    let ww = unpack(w[i]);
    y[2u * i] = x[2u * i] * r * ww.x;
    y[2u * i + 1u] = x[2u * i + 1u] * r * ww.y;
  }
}
