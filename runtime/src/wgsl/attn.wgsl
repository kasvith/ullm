// attn: causal attention for the newest token. one workgroup of 256 per q head, GQA via h / GRP.
// scores: a thread per position. weighted V sum: L threads per head (a vec4 of dims each) x G position groups.
// consts: CTX, HD, KVD, GRP, SCALE
// ponytail: whole score row in workgroup memory, 1 workgroup/head; split positions over workgroups (flash-decoding) for long ctx
@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<vec4f>;
@group(0) @binding(2) var<storage, read> kc: array<vec4f>;
@group(0) @binding(3) var<storage, read> vc: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;
const L = HD / 4u;
const G = 256u / L;
const KV4 = KVD / 4u;
var<workgroup> s: array<f32, CTX>;
var<workgroup> red: array<f32, 256>;
var<workgroup> acc: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let qo = wg.x * L;
  let ko = (wg.x / GRP) * L;
  let n = p[0] + 1u;

  var m = -3.4e38;
  for (var j = t; j < n; j += 256u) {
    var d = 0.0;
    for (var e = 0u; e < L; e++) { d += dot(q[qo + e], kc[j * KV4 + ko + e]); }
    s[j] = d * SCALE;
    m = max(m, s[j]);
  }
  red[t] = m;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] = max(red[t], red[t + k]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();

  var z = 0.0;
  for (var j = t; j < n; j += 256u) {
    let e = exp(s[j] - mx);
    s[j] = e;
    z += e;
  }
  red[t] = z;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }

  let e = t % L;
  let g = t / L;
  var a = vec4f(0.0);
  if (g < G) {
    for (var j = g; j < n; j += G) { a += s[j] * vc[j * KV4 + ko + e]; }
  }
  acc[t] = a;
  workgroupBarrier();
  if (t < L) {
    var sum = vec4f(0.0);
    for (var k = 0u; k < G; k++) { sum += acc[k * L + t]; }
    o[qo + t] = sum / red[0];
  }
}
