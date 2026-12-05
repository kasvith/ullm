// im2col: a conv1d's input windows as matmul rows, so the conv is a matmul (matmul.wgsl, its weight [OUT, C, K] read
// as [OUT, C K]): Y[t, c K + k] = X[t S + k - K / 2, c], 0 past either end (padding K / 2). LOGMEL (Whisper's first
// conv): X is mel.wgsl's log-mel spectrogram, normalized first as Whisper's feature extractor does it:
// (max(x, top - 8) + 4) / 4, top the largest value of the whole spectrogram.
// consts: C, K, S, TI (X's rows), TO (Y's), LOGMEL
@group(0) @binding(0) var<storage, read> X: array<f32>;       // [TI, C]
@group(0) @binding(1) var<storage, read_write> Y: array<f32>; // [TO, C K]
@group(0) @binding(2) var<storage, read> mx: array<u32>;      // mel.wgsl's top, as an order-preserving u32

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= TO * C * K) { return; }
  let t = i / (C * K);
  let c = i / K % C;
  let s = i32(t * S + i % K) - i32(K / 2u);
  var v = 0.0;
  if (s >= 0 && s < i32(TI)) {
    v = X[u32(s) * C + c];
    if (LOGMEL) {
      let m = mx[0];
      let top = bitcast<f32>(select(~m, m & 0x7fffffffu, (m >> 31u) == 1u));
      v = (max(v, top - 8.0) + 4.0) / 4.0;
    }
  }
  Y[i] = v;
}
