// matvec: y[r] (+)= W[r,:] . x + bias(r), or with GLU: y[r] = act(W[r,:] . x) * (U[r,:] . x). Not adding:
// y[r] = act(W[r,:] . x + bias(r)) (act: the identity unless asked for)
// x goes through workgroup memory, in tiles of TQ chunks' worth: loaded once per workgroup instead of once per row.
// NORM: times the norm weights, its squares summed on the way; the RMS scale lands on the reduced dot product. Then
// times xsc, the pre-scaling dotq expects. Stored transposed (vec4 j of chunk i at j * TQ + i), so a row's lanes read
// consecutive vec4s.
// WG threads (gate/up: 128), LPR lanes per row, 16-byte weight loads; 2D grid past 65535 workgroups. A row's lanes are summed by lanesum (with
// subgroups: a shuffle butterfly over SEG = LPR lanes, which a subgroup holds as consecutive invocations), then per
// SEG lanes in the epilogue (without: SEG = 1).
// AM (lm_head): each workgroup's largest row, as (value bits, token id; the last on ties), goes to amax, for argmax.
// Its row r is W's row id(r): the output vocabulary's tokens (lib.rs, keep), in order.
// consts: ROWS, COLS, CQ (16-byte chunks per row), TQ, WG, LPR, SEG, ADD, GLU, NORM, EPS, AM.
// prelude: PER, dotq, xsc, sw/su and zw/zu (chunk scales and zero points of W/U), uw, bias, act, nw, lanesum, amax, id
@group(0) @binding(0) var<storage, read> W: array<vec4u>;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
alias XS = array<vec4f, PER / 4u>; // x for one chunk
const P4 = PER / 4u;
var<workgroup> xw: array<vec4f, TQ * P4>;
var<workgroup> red: array<vec3f, WG / SEG>; // per SEG lanes: dot, up dot, sum of squares
var<workgroup> am: array<vec2u, WG / LPR>;   // AM: each row's (value bits, index)

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let lane = t % LPR;
  let r = (wg.x + wg.y * 65535u) * (WG / LPR) + t / LPR;
  let row = id(min(r, ROWS - 1u)) * CQ; // rows past the end: computed, never written
  var s = vec3f(0.0);
  for (var c0 = 0u; c0 < CQ; c0 += TQ) {
    let tq = min(TQ, CQ - c0);
    if (c0 > 0u) { workgroupBarrier(); }
    for (var v = t; v < tq * P4; v += WG) {
      let xv = x[c0 * P4 + v];
      if (NORM) { s.z += dot(xv, xv); }
      xw[(v % P4) * TQ + v / P4] = xv * nw(c0 * P4 + v) * xsc(v % P4);
    }
    workgroupBarrier();
    for (var i = lane; i < tq; i += LPR) {
      var xs: XS;
      for (var j = 0u; j < P4; j++) { xs[j] = xw[j * TQ + i]; }
      let k = row + c0 + i;
      s.x += dotq(W[k], xs, zw(k)) * sw(k);
      if (GLU) { s.y += dotq(uw(k), xs, zu(k)) * su(k); }
    }
  }
  s = lanesum(s);
  if (t % SEG == 0u) { red[t / SEG] = s; }
  workgroupBarrier();
  if (lane == 0u) {
    var out = -3.4e38; // rows past the end: never the largest
    if (r < ROWS) {
      var v = vec2f(0.0);
      for (var g = t / SEG; g < (t + LPR) / SEG; g++) { v += red[g].xy; }
      if (NORM) {
        var ss = 0.0;
        for (var g = 0u; g < WG / SEG; g++) { ss += red[g].z; } // every thread's share of x
        v *= inverseSqrt(ss / f32(COLS) + EPS);
      }
      if (GLU) { out = act(v.x) * v.y; } else if (ADD) { out = y[r] + (v.x + bias(r)); } else { out = act(v.x + bias(id(r))); }
      y[r] = out;
    }
    if (AM) { am[t / LPR] = vec2u(bitcast<u32>(out), id(r)); }
  }
  if (AM) {
    workgroupBarrier();
    if (t == 0u) {
      var best = am[0];
      for (var i = 1u; i < WG / LPR; i++) {
        if (bitcast<f32>(am[i].x) >= bitcast<f32>(best.x)) { best = am[i]; }
      }
      amax(wg.x + wg.y * 65535u, best);
    }
  }
}
