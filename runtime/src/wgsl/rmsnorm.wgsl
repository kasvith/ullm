// rmsnorm: y = x * rsqrt(mean(x^2) + EPS) * w. LN (LayerNorm): y = (x - mean(x)) * rsqrt(mean((x - mean)^2) + EPS) * w
// + b. A workgroup per row: decode's one, or each of a prefill chunk's (rows past its n get normed too, never read).
// consts: D, D2, EPS, LN. prelude: WT, unpack, nb (bias pairs)
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<WT>; // weight pairs [D2]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;

fn total(v: f32, t: u32) -> f32 {
  red[t] = v;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }
  let s = red[0];
  workgroupBarrier();
  return s;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let o = wg.x * D;
  var mean = 0.0;
  if (LN) {
    var s = 0.0;
    for (var i = t; i < D; i += 256u) { s += x[o + i]; }
    mean = total(s, t) / f32(D);
  }
  var s = 0.0;
  for (var i = t; i < D; i += 256u) {
    let v = x[o + i] - mean;
    s += v * v;
  }
  let r = inverseSqrt(total(s, t) / f32(D) + EPS);
  for (var i = t; i < D2; i += 256u) {
    let v = (vec2f(x[o + 2u * i], x[o + 2u * i + 1u]) - mean) * r * unpack(w[i]) + nb(i);
    y[o + 2u * i] = v.x;
    y[o + 2u * i + 1u] = v.y;
  }
}
