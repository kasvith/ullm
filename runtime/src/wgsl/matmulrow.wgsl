// matmulrow: matmul.wgsl for a chunk of a few tokens, where matmul's 32-token tiles would mostly compute nothing:
// a row per thread, its T tokens' sums in registers. Weights straight from memory (no workgroup tile to fill), each
// 16-byte chunk loaded 2 chunks ahead; x through workgroup memory, 8 KB at a time.
// Every sum is taken in the same order as in matmul.wgsl, so a token comes out bit for bit the same either way
// (however a prompt is chunked): Y[b, r] is fma(w, x, ·) over k in order, w = (unq - zero point) * chunk scale (exact),
// x = X * nw;
// NORM's sum of squares is matmul's 8 loaders' partial sums (vec4 columns kc = j mod 8, in order), then those in
// order; the epilogue pins the same values.
// consts: ROWS, COLS, CQ, ADD, GLU, NORM, EPS, T. prelude: PER, unq4 (4 weights of a chunk, less its zero point, times
// its scale), sw/su, zw/zu, uw, bias, act, nw
@group(0) @binding(0) var<storage, read> p: array<u32>;       // [pos0, n, tokens]
@group(0) @binding(1) var<storage, read> W: array<vec4u>;
@group(0) @binding(2) var<storage, read> X: array<vec4f>;     // [chunk, COLS]
@group(0) @binding(3) var<storage, read_write> Y: array<f32>; // [chunk, ROWS]
const XK = 2048u / T; // columns of x per tile: 8 KB
const G = XK / PER;
const X4 = XK / 4u;
const P4 = PER / 4u;
var<workgroup> xs: array<vec4f, T * X4>; // [token][column / 4], times nw
var<workgroup> ss: array<f32, T * 8u>;   // NORM: matmul's partial sums of squares [token][loader]
var<workgroup> wn: u32;

// x as is, but opaque to the compiler (z is 0 at run time): see matmul.wgsl
fn pin(x: f32, z: u32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | z); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (t == 0u) { wn = p[1]; }
  let n = workgroupUniformLoad(&wn);
  let z = n >> 31u;
  let b0 = wg.y * T;
  if (b0 >= n) { return; }
  let r = wg.x * 64u + t;
  let row = min(r, ROWS - 1u) * CQ; // rows past the end: computed, never written
  var rs: array<f32, T>;
  for (var b = 0u; b < T; b++) { rs[b] = 1.0; }
  if (NORM) {
    for (var i = t; i < T * 8u; i += 64u) {
      var sq = 0.0;
      if (b0 + i / 8u < n) {
        for (var kc = i % 8u; kc < COLS / 4u; kc += 8u) {
          let xv = X[(b0 + i / 8u) * (COLS / 4u) + kc];
          sq = fma(xv.w, xv.w, fma(xv.z, xv.z, fma(xv.y, xv.y, fma(xv.x, xv.x, sq))));
        }
      }
      ss[i] = sq;
    }
    workgroupBarrier();
    for (var b = 0u; b < T; b++) {
      var s = 0.0;
      for (var j = 0u; j < 8u; j++) { s = pin(s + ss[b * 8u + j], z); }
      rs[b] = inverseSqrt(s / f32(COLS) + EPS);
    }
  }
  var acc: array<f32, T>;
  var accu: array<f32, T>;
  // weights 2 chunks ahead: in flight while a chunk is summed
  var w0 = W[row];
  var w1 = W[row + min(1u, CQ - 1u)];
  var u0 = vec4u(0u);
  var u1 = vec4u(0u);
  var s0 = vec4f(sw(row), 0.0, zw(row), 0.0); // scales of W and U, then their zero points
  var s1 = vec4f(sw(row + min(1u, CQ - 1u)), 0.0, zw(row + min(1u, CQ - 1u)), 0.0);
  if (GLU) {
    u0 = uw(row);
    u1 = uw(row + min(1u, CQ - 1u));
    s0.y = su(row);
    s1.y = su(row + min(1u, CQ - 1u));
    s0.w = zu(row);
    s1.w = zu(row + min(1u, CQ - 1u));
  }
  for (var c0 = 0u; c0 < CQ; c0 += G) {
    workgroupBarrier();
    for (var i = t; i < T * X4; i += 64u) {
      let kc = c0 * P4 + i % X4;
      var xv = vec4f(0.0);
      if (b0 + i / X4 < n && kc < COLS / 4u) {
        xv = X[(b0 + i / X4) * (COLS / 4u) + kc];
        xv *= nw(kc);
      }
      xs[i] = xv;
    }
    workgroupBarrier();
    for (var g = 0u; g < G; g++) {
      if (c0 + g >= CQ) { break; }
      let k2 = row + min(c0 + g + 2u, CQ - 1u);
      let w2 = W[k2];
      var u2 = vec4u(0u);
      var s2 = vec4f(sw(k2), 0.0, zw(k2), 0.0);
      if (GLU) { u2 = uw(k2); s2.y = su(k2); s2.w = zu(k2); }
      for (var j4 = 0u; j4 < P4; j4++) {
        let wq = unq4(w0, j4, s0.x, s0.z);
        var uq = vec4f(0.0);
        if (GLU) { uq = unq4(u0, j4, s0.y, s0.w); }
        for (var b = 0u; b < T; b++) {
          let x4 = xs[b * X4 + g * P4 + j4];
          for (var e = 0u; e < 4u; e++) {
            acc[b] = fma(wq[e], x4[e], acc[b]);
            if (GLU) { accu[b] = fma(uq[e], x4[e], accu[b]); }
          }
        }
      }
      w0 = w1;
      w1 = w2;
      u0 = u1;
      u1 = u2;
      s0 = s1;
      s1 = s2;
    }
  }
  if (r >= ROWS) { return; }
  for (var b = 0u; b < T; b++) {
    if (b0 + b >= n) { break; }
    let v = pin(acc[b] * rs[b], z);
    var y = act(pin(v + bias(r), z));
    if (GLU) { y = pin(act(v), z) * pin(accu[b] * rs[b], z); }
    y = pin(y, z);
    if (ADD) { Y[(b0 + b) * ROWS + r] += y; } else { Y[(b0 + b) * ROWS + r] = y; }
  }
}
