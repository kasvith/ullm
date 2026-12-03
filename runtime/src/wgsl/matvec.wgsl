// matvec: y[r] (+)= W[r,:] . x + bias(r), or with GLU: y[r] = act(W[r,:] . x) * (U[r,:] . x). Not adding:
// y[r] = act(W[r,:] . x + bias(r)) (act: the identity unless asked for)
// NORM: x RMS-normalized first (x * rsqrt(mean(x^2) + EPS) * nw). The lanes of a row read all of x once anyway,
// so they sum its squares on the way and the scale lands on the reduced dot product: no extra pass, no extra barrier.
// LPR lanes per row, each thread R rows: the slice of x a lane loads (and normalizes) serves R rows' weights, which
// is what keeps compact (quantized) weights from being outnumbered by x loads. 16-byte weight loads; 2D grid past
// 65535 workgroups. A row's lanes are summed by lanesum (with subgroups: a shuffle butterfly over SEG = LPR lanes,
// which a subgroup holds as consecutive invocations), then per SEG lanes in the epilogue (without: SEG = 1).
// consts: ROWS, COLS, CQ (16-byte chunks per row), LPR, R, SEG, ADD, GLU, NORM, EPS.
// prelude: PER, dotq, sw/su (chunk scales of W/U), uw, bias, act, nw, lanesum
@group(0) @binding(0) var<storage, read> W: array<vec4u>;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
alias XS = array<vec4f, PER / 4u>; // x for one chunk
var<workgroup> red: array<array<vec2f, R>, 256 / SEG>; // per SEG lanes, per row: dot, up dot
var<workgroup> rsq: array<f32, 256 / SEG>;             // sum of squares

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let lane = t % LPR;
  let r0 = ((wg.x + wg.y * 65535u) * (256u / LPR) + t / LPR) * R;
  var s: array<vec2f, R>;
  var sq = 0.0;
  if (r0 < ROWS) {
    for (var i = lane; i < CQ; i += LPR) {
      var xs: XS;
      for (var j = 0u; j < PER / 4u; j++) {
        let v = x[i * (PER / 4u) + j];
        if (NORM) { sq += dot(v, v); }
        xs[j] = v * nw(i * (PER / 4u) + j);
      }
      for (var q = 0u; q < R; q++) {
        let k = min(r0 + q, ROWS - 1u) * CQ + i; // rows past the end: computed, never written
        s[q].x += dotq(W[k], xs) * sw(k);
        if (GLU) { s[q].y += dotq(uw(k), xs) * su(k); }
      }
    }
  }
  for (var q = 0u; q < R; q++) { s[q] = lanesum(vec3f(s[q], 0.0)).xy; }
  sq = lanesum(vec3f(sq)).x;
  if (t % SEG == 0u) { red[t / SEG] = s; rsq[t / SEG] = sq; }
  workgroupBarrier();
  let r = r0 + lane;
  if (lane < R && r < ROWS) {
    var v = vec2f(0.0);
    var ss = 0.0;
    for (var g = (t - lane) / SEG; g < (t - lane + LPR) / SEG; g++) { v += red[g][lane]; ss += rsq[g]; }
    v *= select(1.0, inverseSqrt(ss / f32(COLS) + EPS), NORM);
    if (GLU) { y[r] = act(v.x) * v.y; } else if (ADD) { y[r] += v.x + bias(r); } else { y[r] = act(v.x + bias(r)); }
  }
}
