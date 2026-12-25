// The H8 rotation in registers, shared by h8.cl (h8r_colmax, h8r_weights, h8r_act), decode.cl (h8r_decode, -DH8RDEC)
// and ops.cl (rmsnorm_h8r, -DH8NORM): the engine puts this file in front of those sources (engine_setup.h kernel()).
//
// What it computes: the Walsh-Hadamard transform of one block of HB values (Sylvester's +-1 matrix of order HB,
// unnormalized; the 1 / sqrt(HB) goes into the int8 scales), the same on the weights and on the activations, so
// (H x) . (H w) = HB * x . w. One sub-group of 16 lanes holds one block, ROT_NV values per lane.
//
// Why it splits: entry (i, j) of the matrix is (-1)^popcount(i & j), a product over the bits of the index, so the
// transform is one butterfly stage per index bit and the stages can run in any order. A block's index has its low
// bits in a lane's registers and 4 bits in the lane number (in a layout of the caller's: h8r_load contiguous per lane,
// h8r_act 4 values of each 64), so the register stages move nothing between lanes and the 4 lane stages are one shuffle
// each, without local memory or barriers. The callers' layouts differ; the transform does not, since each value keeps
// its own index.
#ifdef HB
#define ROT_NV (HB / 16)  // values per lane
#if ROT_NV < 1 || (ROT_NV & (ROT_NV - 1))
#error "rot.cl: HB must be a power of two of at least 16"
#endif

// -DH8_D (ARC_H8_D=1): a fixed +-1 diagonal first, the sign of value i of the block taken from a hash of i, so a
// block's mean does not all land on its first coefficient. Without it the values pass as they are.
inline float rot_sign(float v, uint i) {
#ifdef H8_D
  uint x = i * 0x9E3779B1u;
  x ^= x >> 15;
  x *= 0x85EBCA77u;
  return as_float(as_uint(v) ^ (x & 0x80000000u));
#else
  return v;
#endif
}

// (a column's layout: lane l holds the block's values ROT_NV l .. ROT_NV l + ROT_NV - 1, their signs applied in a pass
// of their own from rot_sign's bits for values 0..1023. Its hash a value made h8r_decode spill 1,056-1,344 bytes)
#ifdef H8_D
__constant uint rot_bits[32] = {
    0xFE9BA324u, 0x004ED91Au, 0x20F2C090u, 0x15287F83u, 0x3620385Fu, 0xCF38AB93u,
    0x62089544u, 0x8DE86255u, 0xB9C1CF89u, 0x6FB639B6u, 0x12E74FC1u, 0x5927DE4Eu,
    0x08F7EB11u, 0x7008ADD0u, 0x783B45BFu, 0x15BC8685u, 0xE9919691u, 0xD6A11CA5u,
    0xA6E02CD0u, 0xDAB1F08Cu, 0x102D63B9u, 0xDE17A26Au, 0x710229ECu, 0xC9C3537Au,
    0xFDAED4F2u, 0x589BC270u, 0x87DDA327u, 0xC4F578FAu, 0xF65886ACu, 0xA9296BE4u,
    0x17EA2DFFu, 0x67036FE5u};
#endif
inline void rot_signs(float* v) {
#ifdef H8_D
  const uint i0 = get_sub_group_local_id() * ROT_NV;
#if ROT_NV >= 32
#pragma unroll
  for (int k = 0; k < ROT_NV / 32; ++k) {
    const uint w = rot_bits[i0 / 32 + k];
#pragma unroll
    for (int j = 0; j < 32; ++j) v[32 * k + j] = as_float(as_uint(v[32 * k + j]) ^ ((w << (31 - j)) & 0x80000000u));
  }
#else
  const uint w = rot_bits[i0 / 32] >> (i0 % 32);
#pragma unroll
  for (int j = 0; j < ROT_NV; ++j) v[j] = as_float(as_uint(v[j]) ^ ((w << (31 - j)) & 0x80000000u));
#endif
#endif
}

// (the activations' layout: values 64 r + 4 l .. + 3 of the block. r is known where the loop is unrolled)
inline void rot_signs4(float* v, int r) {
#ifdef H8_D
  const uint l = get_sub_group_local_id(), w = (l < 8 ? rot_bits[2 * r] : rot_bits[2 * r + 1]) >> (4 * (l & 7));
#pragma unroll
  for (int b = 0; b < 4; ++b) v[b] = as_float(as_uint(v[b]) ^ ((w << (31 - b)) & 0x80000000u));
#endif
}

// the stages over the register bits: value j without bit h pairs with j + h. (Two loops of constant bounds, so the
// compiler unrolls them whole and v[] stays in registers; a loop over runs of 2h, whose inner bounds depend on the
// outer one, was left partly rolled in h8r_decode and put v[] in memory on Xe-LPG: ocloc mtl, 2026-11-17.)
inline void rot_regs(float* v) {
#pragma unroll
  for (uint h = 1; h < ROT_NV; h <<= 1)
#pragma unroll
    for (uint j = 0; j < ROT_NV; ++j)
      if ((j & h) == 0) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
}

// the stages over the lane bits: lane l pairs with lane l ^ h; the lane without bit h keeps the sum, the one with it
// the partner's value minus its own. (A select of the two: flipping the own value's sign bit and adding, the same
// result, cost h8r_colmax and h8r_act a 1-2 KB spill on Xe-LPG.)
// -DROT_BYVAL (2026-12-04): value by value instead, each value's 4 stages one after the other. A value's stages see
// only that value's own lanes, so the order over j changes no result bit. Only where it spills less: ocloc 26.40
// built h8r_weights (SRC 100, the packed order) with 128 bytes of scratch on dg2-g10 and arl-h stage by stage, as
// an Alchemist owner reported (#99), and with none value by value; but value by value h8r_act (-DH8F) went from 0 to 14
// scratch messages there and the fused norms' form 0 changed too, so the other kernels keep stage by stage.
inline void rot_lanes(float* v) {
  const uint l = get_sub_group_local_id();
#ifdef ROT_BYVAL
#pragma unroll
  for (uint j = 0; j < ROT_NV; ++j)
#pragma unroll
    for (uint h = 1; h < 16; h <<= 1) {
      const float o = intel_sub_group_shuffle_xor(v[j], h);
      v[j] = (l & h) ? (o - v[j]) : (v[j] + o);
    }
#else
#pragma unroll
  for (uint h = 1; h < 16; h <<= 1)
#pragma unroll
    for (uint j = 0; j < ROT_NV; ++j) {
      const float o = intel_sub_group_shuffle_xor(v[j], h);
      v[j] = (l & h) ? (o - v[j]) : (v[j] + o);
    }
#endif
}

inline void rot_block(float* v) {
  rot_regs(v);
  rot_lanes(v);
}

// the largest |value| of the lane's ROT_NV
inline float rot_amax(const float* v) {
  float a = 0.0f;
#pragma unroll
  for (int j = 0; j < ROT_NV; ++j) a = fmax(a, fabs(v[j]));
  return a;
}

// (a column's layout, HB / 16 values a lane one after another: the lanes that share a 256-value superblock, and the
// largest |value| of this lane's superblock)
#define ROT_SBL (4096 / HB)
inline float rot_sb_amax(const float* v) {
  float a = rot_amax(v);
#pragma unroll
  for (uint h = 1; h < ROT_SBL; h <<= 1) a = fmax(a, intel_sub_group_shuffle_xor(a, h));
  return a;
}

// four values v[0..3] to int8 at inv (127 / the block's or column's largest value), packed low byte first
inline uint rot_pack(const float* v, float inv) {
  uint w = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = clamp((int)rint(v[i] * inv), -127, 127);
    w |= ((uint)(q & 0xFF)) << (8 * i);
  }
  return w;
}

// (-DWRES, ARC_H8_W2: what rot_pack's rounding leaves out of the same four values, in 1/254 of its step)
inline uint rot_pack_res(const float* v, float inv) {
  uint w = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x = v[i] * inv, q = (float)clamp((int)rint(x), -127, 127);
    w |= ((uint)(clamp((int)rint((x - q) * 254.0f), -127, 127) & 0xFF)) << (8 * i);
  }
  return w;
}

// the float scale stored for an int8 value at amax: amax / 127, and the transform's 1 / sqrt(HB)
inline float rot_scale(float amax) { return amax / (127.0f * sqrt((float)HB)); }
#endif  // HB
