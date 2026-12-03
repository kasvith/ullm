// g = silu(g) * u. consts: F
@group(0) @binding(0) var<storage, read_write> g: array<f32>;
@group(0) @binding(1) var<storage, read> u: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= F) { return; }
  let a = g[i];
  g[i] = a / (1.0 + exp(-a)) * u[i];
}
