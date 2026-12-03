// matvec: y[r] (+)= W[r,:] . x + bias(r), or with GLU: y[r] = act(W[r,:] . x) * (U[r,:] . x)
// NORM: x RMS-normalized first (x * rsqrt(mean(x^2) + EPS) * nw). The lanes of a row read all of x once anyway,
// so they sum its squares on the way and the scale lands on the reduced dot product: no extra pass, no extra barrier.
// 4 rows per workgroup, 64 threads per row, 16-byte weight loads; 2D grid past 65535 workgroups.
// consts: ROWS, COLS, CQ (16-byte chunks per row), ADD, GLU, NORM, EPS. prelude: PER, dotq (reads xv), uw, bias, act, nw
@group(0) @binding(0) var<storage, read> W: array<vec4u>;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<vec4f, 256>;

fn xv(i: u32) -> vec4f { return x[i] * nw(i); }
fn up(j: u32, i: u32) -> f32 { return dotq(uw(j), i); }
fn sq(i: u32) -> f32 { // sum of squares of the x elements chunk i multiplies
  var s = 0.0;
  for (var k = 0u; k < PER / 4u; k++) { let v = x[i * (PER / 4u) + k]; s += dot(v, v); }
  return s;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let lane = t & 63u;
  let r = (wg.x + wg.y * 65535u) * 4u + (t >> 6u);
  var s = vec4f(0.0); // dot, up dot, sum of squares
  if (r < ROWS) {
    for (var i = lane; i < CQ; i += 64u) {
      s.x += dotq(W[r * CQ + i], i);
      if (GLU) { s.y += up(r * CQ + i, i); }
      if (NORM) { s.z += sq(i); }
    }
  }
  red[t] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (lane < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }
  if (lane == 0u && r < ROWS) {
    let v = red[t] * select(1.0, inverseSqrt(red[t].z / f32(COLS) + EPS), NORM);
    if (GLU) { y[r] = act(v.x) * v.y; } else if (ADD) { y[r] += v.x + bias(r); } else { y[r] = v.x + bias(r); }
  }
}
