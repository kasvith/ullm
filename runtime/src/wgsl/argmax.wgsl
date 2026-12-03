// argmax: index of the largest logit, the last one on ties (like the CPU sampler's max_by). One workgroup, vec4 loads
// (the buffer is padded to 16 bytes; past V is skipped): a quarter of the serial loads, 0.28 -> 0.08 ms for 152k
// logits.
// consts: V
@group(0) @binding(0) var<storage, read> lg: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> best: array<u32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var v = -3.4e38;
  var i = 0u;
  for (var j = t; j < (V + 3u) / 4u; j += 256u) {
    let x = lg[j];
    for (var c = 0u; c < 4u; c++) {
      if (4u * j + c < V && x[c] >= v) { v = x[c]; i = 4u * j + c; }
    }
  }
  bv[t] = v;
  bi[t] = i;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (t < k && (bv[t + k] > bv[t] || (bv[t + k] == bv[t] && bi[t + k] > bi[t]))) {
      bv[t] = bv[t + k];
      bi[t] = bi[t + k];
    }
    workgroupBarrier();
  }
  if (t == 0u) { best[0] = bi[0]; }
}
