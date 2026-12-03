// embed: x = E[token]. consts: D2 = D/2. prelude: WT, unpack
@group(0) @binding(0) var<storage, read> p: array<u32>; // [pos, token]
@group(0) @binding(1) var<storage, read> E: array<WT>;  // weight pairs [V, D2]
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= D2) { return; }
  let w = unpack(E[p[1] * D2 + i]);
  x[2u * i] = w.x;
  x[2u * i + 1u] = w.y;
}
