// attnmerge: decode's attention splits (attn.wgsl) -> each head's output: the splits' weighted V sums and sums of
// exps, each rescaled from its own max to the largest. Only the splits the context reaches (the same cut as attn's);
// the rest hold stale values. One workgroup per head: each of L x G threads (a vec4 of the dims, a group of splits)
// merges its group's splits, then the groups merge (deep in a context there are up to S splits: one thread walking
// them all would be a long chain of loads).
// consts: HD, S, PMIN, XN (as attn's: XN > 0, all XN positions)
@group(0) @binding(0) var<storage, read> p: array<u32>;         // [pos, 1, token]
@group(0) @binding(1) var<storage, read> part: array<vec4f>;    // [NH, S, L + 1]: weighted V sum, then (max, sum, 0, 0)
@group(0) @binding(2) var<storage, read_write> o: array<vec4f>; // [NH * HD]
const L = HD / 4u;
const G = 256u / L;
var<workgroup> acc: array<vec4f, 256>;
var<workgroup> red: array<vec2f, G>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let n = select(p[0] + 1u, XN, XN > 0u);
  let per = max((n + S - 1u) / S, PMIN);
  let ns = (n + per - 1u) / per;
  let e = t % L;
  let g = t / L;
  var m = -3.4e38;
  var z = 0.0;
  var sum = vec4f(0.0);
  if (g < G) {
    for (var s = g; s < ns; s += G) {
      let at = (wg.x * S + s) * (L + 1u);
      let mz = part[at + L];
      let v = part[at + e];
      let mn = max(m, mz.x);
      let c = exp(m - mn);
      let w = exp(mz.x - mn);
      sum = sum * c + w * v;
      z = z * c + w * mz.y;
      m = mn;
    }
    if (e == 0u) { red[g] = vec2f(m, z); }
  }
  acc[t] = sum;
  workgroupBarrier();
  if (t < L) {
    var mx = -3.4e38;
    for (var k = 0u; k < G; k++) { mx = max(mx, red[k].x); }
    var sm = vec4f(0.0);
    var zs = 0.0;
    for (var k = 0u; k < G; k++) {
      let w = exp(red[k].x - mx);
      sm += w * acc[k * L + t];
      zs += w * red[k].y;
    }
    o[wg.x * L + t] = sm / zs;
  }
}
