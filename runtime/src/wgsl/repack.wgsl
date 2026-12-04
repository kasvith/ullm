// repack: a piece of a pre-quantized repo's 4-bit matrix (AWQ GEMM or GPTQ), as its file has it (S), into Q4Z (lib.rs):
// a row (output feature) per 16-byte chunk of 32 nibbles in Q4's order, then per group of 128 an f16 (scale, zero)
// pair after the chunks. MODE 0: qweight -> the nibbles; 1: scales -> the pairs' low halves; 2: qzeros -> their high
// halves (each a dispatch of its own, so a pair's halves never race).
// AWQ: qweight [COLS, ROWS / 8], qzeros [COLS / 128, ROWS / 8], 8 output columns per u32 in the order 0 2 4 6 1 3 5 7.
// GPTQ (v1): qweight [COLS / 8, ROWS], 8 input rows per u32 in order; qzeros as AWQ's but in order, stored minus 1.
// Both: scales [COLS / 128, ROWS] f16, nibble i at bits 4i.
// p = [u0, n, base]: the piece is the tensor's u32s u0 .. u0 + n; base: where its first row goes in Q, in u32s (the
// chunks, or the pairs: rows of the tensors cat() put before it come first). Q starts zeroed.
// consts: MODE, AWQ, ROWS, COLS
@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read_write> Q: array<u32>;

const NG = COLS / 128u; // groups per row
// Q4's place of nibble e of a u32: its bytes' low nibbles, then their high ones
fn at(e: u32) -> u32 { return 8u * (e % 4u) + 4u * (e / 4u); }
// output column j of 8 packed in u32 v (AWQ's order)
fn col(v: u32, j: u32) -> u32 { return (v >> (4u * select(j, (j % 2u) * 4u + j / 2u, AWQ))) & 15u; }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let u0 = p[0];
  let n = p[1];
  if (MODE == 0u && AWQ) {
    // an output u32 takes nibble k % 8 from each of 8 input rows: every u32 whose rows the piece touches gets those
    // the piece has (a row split between two pieces: each ORs in its part)
    let r0 = u0 / (ROWS / 8u);
    let kb0 = r0 / 8u;
    let words = ((u0 + n - 1u) / (ROWS / 8u) / 8u - kb0 + 1u) * ROWS;
    for (var i = id.x; i < words; i += nw.x * 64u) {
      let kb = kb0 + i / ROWS;
      let o = i % ROWS;
      var w = 0u;
      for (var e = 0u; e < 8u; e++) {
        let u = (8u * kb + e) * (ROWS / 8u) + o / 8u;
        if (u >= u0 && u < u0 + n) { w |= col(S[u - u0], o % 8u) << at(e); }
      }
      Q[p[2] + o * (COLS / 8u) + kb] |= w;
    }
    return;
  }
  for (var i = id.x; i < n; i += nw.x * 64u) {
    let u = u0 + i;
    let v = S[i];
    if (MODE == 0u) {
      var w = 0u;
      for (var e = 0u; e < 8u; e++) { w |= ((v >> (4u * e)) & 15u) << at(e); }
      Q[p[2] + (u % ROWS) * (COLS / 8u) + u / ROWS] = w;
    } else if (MODE == 1u) {
      for (var h = 0u; h < 2u; h++) {
        let e = 2u * u + h;
        let d = p[2] + (e % ROWS) * NG + e / ROWS;
        Q[d] = (Q[d] & 0xffff0000u) | ((v >> (16u * h)) & 0xffffu);
      }
    } else {
      for (var j = 0u; j < 8u; j++) {
        let z = f32(col(v, j) + select(1u, 0u, AWQ));
        let d = p[2] + (8u * (u % (ROWS / 8u)) + j) * NG + u / (ROWS / 8u);
        Q[d] = (Q[d] & 0xffffu) | (pack2x16float(vec2f(0.0, z)) & 0xffff0000u);
      }
    }
  }
}
