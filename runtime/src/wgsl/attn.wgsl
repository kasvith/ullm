// causal attention for the newest token. one workgroup per q head, GQA via h / GRP.
// consts: CTX, HD, KVD, GRP, SCALE
// ponytail: whole score row in workgroup memory, 1 workgroup/head; split over positions (flash-decoding) for long ctx
@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> s: array<f32, CTX>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let h = wg.x;
  let qo = h * HD;
  let ko = (h / GRP) * HD;
  let n = p[0] + 1u;

  var m = -3.4e38;
  for (var j = t; j < n; j += 64u) {
    var d = 0.0;
    for (var e = 0u; e < HD; e++) { d += q[qo + e] * kc[j * KVD + ko + e]; }
    d *= SCALE;
    s[j] = d;
    m = max(m, d);
  }
  red[t] = m;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] = max(red[t], red[t + k]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();

  var z = 0.0;
  for (var j = t; j < n; j += 64u) {
    let e = exp(s[j] - mx);
    s[j] = e;
    z += e;
  }
  red[t] = z;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (t < k) { red[t] += red[t + k]; }
    workgroupBarrier();
  }
  let inv = 1.0 / red[0];

  for (var e = t; e < HD; e += 64u) {
    var acc = 0.0;
    for (var j = 0u; j < n; j++) { acc += s[j] * vc[j * KVD + ko + e]; }
    o[qo + e] = acc * inv;
  }
}
