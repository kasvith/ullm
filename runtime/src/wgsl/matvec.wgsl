// y[r] (+)= W[r,:] . x + bias(r)   W row-major [ROWS, C2*2]. one workgroup per row, 2D grid past 65535 rows.
// consts: ROWS, C2, ADD. prelude: WT, unpack, bias
// ponytail: 1 row/workgroup + shared-mem reduce; tile rows / use subgroups when decode speed matters
@group(0) @binding(0) var<storage, read> W: array<WT>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let r = wg.x + wg.y * 65535u;
  if (r >= ROWS) { return; }
  let base = r * C2;
  var s = 0.0;
  for (var i = t; i < C2; i += 64u) {
    let w = unpack(W[base + i]);
    s += w.x * x[2u * i] + w.y * x[2u * i + 1u];
  }
  red[t] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let v = red[0] + bias(r);
    if (ADD) { y[r] += v; } else { y[r] = v; }
  }
}
