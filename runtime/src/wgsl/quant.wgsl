// quant: a piece of a float matrix, as its file has it (S), -> groups of GS weights as 8-bit ints or (Q4) 4-bit ones,
// each in one 16-byte chunk of Q (in the order the matvec/matmul unq/dotq preludes in lib.rs read them), with an f16
// scale each after the QOFF chunks. Q4 as llama.cpp's Q4_0: the weight of largest magnitude maps to -8.
// p = [g, n, QOFF]: the piece is groups g.. g+n of the buffer. One thread per pair of groups (one u32 of scales).
// consts: GS, Q4. prelude: WT, unpack (weight pairs)
@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read> S: array<WT>;
@group(0) @binding(2) var<storage, read_write> Q: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (2u * id.x >= p[1]) { return; }
  var sc = vec2f(0.0);
  for (var h = 0u; h < 2u; h++) {
    let lg = 2u * id.x + h;
    var v: array<f32, GS>;
    var m = 0.0; // the weight of largest magnitude
    for (var e = 0u; e < GS / 2u; e++) {
      let w = unpack(S[lg * (GS / 2u) + e]);
      v[2u * e] = w.x;
      v[2u * e + 1u] = w.y;
      if (abs(w.x) > abs(m)) { m = w.x; }
      if (abs(w.y) > abs(m)) { m = w.y; }
    }
    let d = select(abs(m) / 127.0, m / -8.0, Q4);
    let inv = select(0.0, 1.0 / d, d != 0.0);
    let g = p[0] + lg;
    for (var c = 0u; c < 4u; c++) {
      var u = 0u;
      if (Q4) {
        for (var e = 0u; e < 8u; e++) {
          u |= u32(clamp(round(v[8u * c + e] * inv) + 8.0, 0.0, 15.0)) << (8u * (e % 4u) + 4u * (e / 4u));
        }
      } else {
        u = pack4xI8(vec4i(round(vec4f(v[4u * c], v[4u * c + 1u], v[4u * c + 2u], v[4u * c + 3u]) * inv)));
      }
      Q[4u * g + c] = u;
    }
    sc[h] = d;
  }
  Q[4u * p[2] + (p[0] + 2u * id.x) / 2u] = pack2x16float(sc);
}
