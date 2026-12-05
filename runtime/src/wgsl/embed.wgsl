// embed: x[b] = W[token b] for the n = p[1] tokens at p[2..] (decode: n = 1). A token ~0 is the last argmax: decode
// run ahead on the GPU's own pick (run_ahead in lib.rs). Plus pe: the learned position's row (Whisper), else -0.0.
// consts: D. prelude: PER, unq, sw, zw, pe
@group(0) @binding(0) var<storage, read> p: array<u32>;   // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> W: array<vec4u>; // [V, D] in 16-byte chunks
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<storage, read> best: array<u32>; // argmax.wgsl's

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  let b = g.y;
  if (i >= D || b >= p[1]) { return; }
  let tok = p[2u + b];
  let e = select(tok, best[0], tok == 0xffffffffu) * D + i;
  x[b * D + i] = (unq(W[e / PER], e % PER) - zw(e / PER)) * sw(e / PER) + pe((p[0] + b) * D + i);
}
