// argmax: index of the largest logit, the last one on ties (like the CPU sampler's max_by). one workgroup. consts: V
@group(0) @binding(0) var<storage, read> lg: array<f32>;
@group(0) @binding(1) var<storage, read_write> best: array<u32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var v = lg[t];
  var i = t;
  for (var j = t + 256u; j < V; j += 256u) {
    if (lg[j] >= v) { v = lg[j]; i = j; }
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
