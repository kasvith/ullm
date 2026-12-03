// last: x = X[n - 1], the chunk's last token, which goes on through the decode tail (final norm, lm_head, argmax).
// consts: D
@group(0) @binding(0) var<storage, read> p: array<u32>; // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < D) { x[g.x] = X[(p[1] - 1u) * D + g.x]; }
}
