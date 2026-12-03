// argmax: index of the largest logit, the last one on ties (like the CPU sampler's max_by), from the N (value bits,
// index) pairs lm_head's matvec leaves, its workgroups' largest rows: a few thousand instead of the whole vocab (one
// workgroup walking 152k logits took 0.09 ms of each token on its own).
// consts: N
@group(0) @binding(0) var<storage, read> part: array<vec2u>;
@group(0) @binding(1) var<storage, read_write> best: array<u32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  var v = -3.4e38;
  var i = 0u;
  for (var j = t; j < N; j += 256u) {
    let x = part[j];
    if (bitcast<f32>(x.x) >= v) { v = bitcast<f32>(x.x); i = x.y; }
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
