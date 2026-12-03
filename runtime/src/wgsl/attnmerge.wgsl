// attnmerge: decode's attention splits (attn.wgsl) -> each head's output: the splits' weighted V sums and sums of
// exps, each rescaled from its own max to the largest. One workgroup per head, a thread per vec4 of its dims.
// consts: HD, S
@group(0) @binding(0) var<storage, read> part: array<vec4f>;    // [NH, S, L + 1]: weighted V sum, then (max, sum, 0, 0)
@group(0) @binding(1) var<storage, read_write> o: array<vec4f>; // [NH * HD]
const L = HD / 4u;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t >= L) { return; }
  let h = wg.x * S;
  var mx = -3.4e38;
  for (var s = 0u; s < S; s++) { mx = max(mx, part[(h + s) * (L + 1u) + L].x); }
  var sum = vec4f(0.0);
  var z = 0.0;
  for (var s = 0u; s < S; s++) {
    let mz = part[(h + s) * (L + 1u) + L];
    let w = exp(mz.x - mx);
    sum += w * part[(h + s) * (L + 1u) + t];
    z += w * mz.y;
  }
  o[wg.x * L + t] = sum / z;
}
