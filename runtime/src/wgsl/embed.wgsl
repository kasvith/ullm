// embed: x[b] = E[token b] for the n = p[1] tokens at p[2..] (decode: n = 1). consts: D2 = D/2. prelude: WT, unpack
@group(0) @binding(0) var<storage, read> p: array<u32>; // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> E: array<WT>;  // weight pairs [V, D2]
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  let b = g.y;
  if (i >= D2 || b >= p[1]) { return; }
  let w = unpack(E[p[2u + b] * D2 + i]);
  x[(b * D2 + i) * 2u] = w.x;
  x[(b * D2 + i) * 2u + 1u] = w.y;
}
