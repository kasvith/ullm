// rope: rotate q in place, rotate k into kc[pos], copy v into vc[pos] (HF rotate_half layout).
// one thread per (head, j<HALF) over NH q heads then NKV k heads. consts: NH, NKV, HD, HALF, KVD
@group(0) @binding(0) var<storage, read> p: array<u32>;   // [pos, token]
@group(0) @binding(1) var<storage, read> cs: array<f32>;  // [CTX, HALF, 2] cos,sin
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read> k: array<f32>;
@group(0) @binding(4) var<storage, read> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<f32>; // [CTX, KVD]
@group(0) @binding(6) var<storage, read_write> vc: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let pos = p[0];
  let h = g.x / HALF;
  let j = g.x % HALF;
  let c = cs[(pos * HALF + j) * 2u];
  let s = cs[(pos * HALF + j) * 2u + 1u];
  if (h < NH) {
    let o = h * HD + j;
    let a = q[o];
    let b = q[o + HALF];
    q[o] = a * c - b * s;
    q[o + HALF] = b * c + a * s;
  } else if (h < NH + NKV) {
    let o = (h - NH) * HD + j;
    let d = pos * KVD + o;
    let a = k[o];
    let b = k[o + HALF];
    kc[d] = a * c - b * s;
    kc[d + HALF] = b * c + a * s;
    vc[d] = v[o];
    vc[d + HALF] = v[o + HALF];
  }
}
