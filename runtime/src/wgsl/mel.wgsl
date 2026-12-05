// mel: Whisper's log-mel spectrogram, a workgroup per frame. The frame's NF samples, centered on frame * HOP (the audio
// reflected at either end, as torch.stft pads it), times a periodic Hann window; their power spectrum, BINS bins of a
// direct DFT (twiddles from a table, at exact angles: (k n) mod NF); then the mel filters, and log10. Each frame's
// largest value goes into mx too (atomicMax of an order-preserving u32 of it; mx is zeroed before the run), as the
// normalization wants the largest of the whole spectrogram (im2col.wgsl).
// consts: NF, HOP, SAMPLES, MELS (at most 128), BINS
@group(0) @binding(0) var<storage, read> pcm: array<f32>;      // [SAMPLES]: 30 s, zeros past the audio
@group(0) @binding(1) var<storage, read> tw: array<vec2f>;     // [NF]: cos, sin of 2 pi m / NF
@group(0) @binding(2) var<storage, read> fb: array<f32>;       // [MELS, BINS]: the mel filters
@group(0) @binding(3) var<storage, read_write> lm: array<f32>; // [frames, MELS]
@group(0) @binding(4) var<storage, read_write> mx: atomic<u32>;
var<workgroup> xs: array<f32, NF>;
var<workgroup> pw: array<f32, BINS>;
var<workgroup> top: array<f32, 128>;

// floats in the order of their u32s: positive ones above negative ones, larger magnitudes further out
fn key(v: f32) -> u32 {
  let b = bitcast<u32>(v);
  return select(b | 0x80000000u, ~b, (b >> 31u) == 1u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let f = wg.x;
  for (var n = t; n < NF; n += 256u) {
    var i = i32(f * HOP + n) - i32(NF / 2u);
    if (i < 0) { i = -i; }
    if (i >= i32(SAMPLES)) { i = 2 * i32(SAMPLES) - 2 - i; }
    xs[n] = pcm[i] * (0.5 - 0.5 * tw[n].x);
  }
  workgroupBarrier();
  for (var k = t; k < BINS; k += 256u) {
    var re = 0.0;
    var im = 0.0;
    for (var n = 0u; n < NF; n++) {
      let w = tw[k * n % NF];
      re += xs[n] * w.x;
      im += xs[n] * w.y;
    }
    pw[k] = re * re + im * im;
  }
  workgroupBarrier();
  var v = -3.4e38;
  if (t < MELS) {
    var s = 0.0;
    for (var k = 0u; k < BINS; k++) { s += fb[t * BINS + k] * pw[k]; }
    v = log(max(s, 1e-10)) * 0.4342944819032518; // log10
    lm[f * MELS + t] = v;
  }
  if (t < 128u) { top[t] = v; }
  workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) {
    if (t < k) { top[t] = max(top[t], top[t + k]); }
    workgroupBarrier();
  }
  if (t == 0u) { atomicMax(&mx, key(top[0])); }
}
