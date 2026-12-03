// matmul: prefill's matvec, for the n = p[1] tokens of a chunk at once: weights are read once per 32 tokens.
// Y[b, r] (+)= act(W[r,:] . X[b,:] + bias(r)); GLU: Y[b, r] = act(W[r,:] . X[b,:]) * (U[r,:] . X[b,:]);
// NORM: each X row RMS-normalized first (x * rsqrt(mean(x^2) + EPS) * nw; the scale lands on the sums at the end).
// Workgroup tile: 64 rows x 32 tokens, K in steps of 32 through workgroup memory; each thread 4 rows x 2 tokens.
// (Tried: 64x64 tiles with 4x4 per thread, K steps of 32 or 16: 20-35% slower on M1 Pro, fewer workgroups.)
// consts: ROWS, COLS, CQ, ADD, GLU, NORM, EPS, US. prelude: PER, unq (weight j of a 16-byte chunk), sw/su (chunk
// scales of W/U), uw, bias, act, nw
// ponytail: plain shared-memory tiling, ~1 TFLOPS on M1 Pro; subgroup matrices when they leave experimental
@group(0) @binding(0) var<storage, read> p: array<u32>;       // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> W: array<vec4u>;
@group(0) @binding(2) var<storage, read> X: array<vec4f>;     // [chunk, COLS]
@group(0) @binding(3) var<storage, read_write> Y: array<f32>; // [chunk, ROWS]
const CPR = 32u / PER; // 16-byte weight chunks per row per K step
var<workgroup> ws: array<f32, 2048>; // [32 k][64 rows]
var<workgroup> us: array<f32, US>;   // GLU: U's tile, same layout
var<workgroup> xs: array<f32, 1024>; // [32 k][32 tokens]
var<workgroup> ss: array<f32, 256>;  // NORM: partial sums of squares [32 tokens][8 loaders]
var<workgroup> wn: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wn = p[1]; }
  let n = workgroupUniformLoad(&wn);
  let b0 = wg.y * 32u;
  if (b0 >= n) { return; }
  let r0 = wg.x * 64u;
  let ry = t % 16u; // rows r0 + 4 ry ..
  let bx = t / 16u; // tokens b0 + 2 bx ..
  let lt = t / 8u;  // X loader: token b0 + lt, columns k0 + 4 (t % 8) ..
  var acc: array<vec4f, 2>;
  var accu: array<vec4f, 2>;
  var sq = 0.0;
  for (var k0 = 0u; k0 < COLS; k0 += 32u) {
    for (var l = t; l < 64u * CPR; l += 256u) {
      let row = l % 64u;
      let c = l / 64u;
      let ci = k0 / PER + c;
      var w = vec4u(0u);
      var u = vec4u(0u);
      var sc = vec2f(0.0);
      if (r0 + row < ROWS && ci < CQ) {
        let k = (r0 + row) * CQ + ci;
        w = W[k];
        sc.x = sw(k);
        if (GLU) { u = uw(k); sc.y = su(k); }
      }
      for (var j = 0u; j < PER; j++) {
        ws[(c * PER + j) * 64u + row] = unq(w, j) * sc.x;
        if (GLU) { us[(c * PER + j) * 64u + row] = unq(u, j) * sc.y; }
      }
    }
    let kc = k0 / 4u + t % 8u;
    var xv = vec4f(0.0);
    if (b0 + lt < n && kc < COLS / 4u) {
      xv = X[(b0 + lt) * (COLS / 4u) + kc];
      sq += dot(xv, xv);
      xv *= nw(kc);
    }
    for (var j = 0u; j < 4u; j++) { xs[((t % 8u) * 4u + j) * 32u + lt] = xv[j]; }
    workgroupBarrier();
    for (var k = 0u; k < 32u; k++) {
      let wi = k * 64u + 4u * ry;
      let w4 = vec4f(ws[wi], ws[wi + 1u], ws[wi + 2u], ws[wi + 3u]);
      let x0 = xs[k * 32u + 2u * bx];
      let x1 = xs[k * 32u + 2u * bx + 1u];
      acc[0] += w4 * x0;
      acc[1] += w4 * x1;
      if (GLU) {
        let u4 = vec4f(us[wi], us[wi + 1u], us[wi + 2u], us[wi + 3u]);
        accu[0] += u4 * x0;
        accu[1] += u4 * x1;
      }
    }
    workgroupBarrier();
  }
  var rs = vec2f(1.0);
  if (NORM) {
    ss[t] = sq;
    workgroupBarrier();
    var s = vec2f(0.0);
    for (var j = 0u; j < 8u; j++) { s += vec2f(ss[(2u * bx) * 8u + j], ss[(2u * bx + 1u) * 8u + j]); }
    rs = inverseSqrt(s / f32(COLS) + EPS);
  }
  for (var bt = 0u; bt < 2u; bt++) {
    let b = b0 + 2u * bx + bt;
    for (var i = 0u; i < 4u; i++) {
      let r = r0 + 4u * ry + i;
      if (b >= n || r >= ROWS) { continue; }
      let v = acc[bt][i] * rs[bt];
      var y = act(v + bias(r));
      if (GLU) { y = act(v) * accu[bt][i] * rs[bt]; }
      if (ADD) { Y[b * ROWS + r] += y; } else { Y[b * ROWS + r] = y; }
    }
  }
}
