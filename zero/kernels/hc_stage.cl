// The mixers' rows (Qwen4, Flash Next) as pairs of 16-bit floats for the products of hc_xm.cl (16 lanes, -DSG=16) and
// hc_xm8.cl (8 lanes, -DSG=8), made for each chunk from the rows as loaded: every form of zero/hc_rows.h, named by
// the same options the mixers' other kernels take (Engine::hc_wdefs). Each value is computed in floats and rounded
// once. Lane l of a thread has row SG g + l; a pair is two values that follow each other in the row.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#ifndef E
#define E 2048
#endif
#define HC 4
#ifndef LR
#define LR 256
#endif
#define KP ((LR + 255) / 256 * 256)  // (an up row as stored: zeros after its LR values)
#define NGR (LR / 16 + 1)
#if defined(HC_Q8S)
#define SBB 320
#elif defined(HC_Q6S)
#define SBB 224
#elif defined(HC_Q4S)
#define SBB 192
#else
#define SBB 272  // (Q8_0)
#endif
#define LOOP __attribute__((opencl_unroll_hint(1)))

// 16 values of row n of N from value k on, rows of K values
inline float16 hx_row(__global const uchar* w, int N, int K, int n, int k) {
#if defined(HC_F32) && !defined(HC_Q8F)
  return vload16(0, (__global const float*)w + (size_t)n * K + k);
#elif defined(HC_BF16)
  return as_float16(convert_uint16(vload16(0, (__global const ushort*)w + (size_t)n * K + k)) << 16);
#else
  const size_t rb = (size_t)(K / 256) * SBB;
#ifdef HC_Q8F
  if (n >= N - 16) return vload16(0, (__global const float*)(w + (size_t)(N - 16) * rb) + (size_t)(n - N + 16) * K + k);
#endif
  __global const uchar* p = w + (size_t)n * rb + k / 256 * SBB;
  const int q = k % 256 / 16;
#if defined(HC_Q8S)
  return ((__global const float*)p)[q] * convert_float16(as_char16(vload4(4 + q, (__global const uint*)p)));
#elif defined(HC_Q6S)
  // (zero/hc_rows.h q6s_sb: the steps' low 4 bits in words 0 and 1, their high 2 in word 2)
  const uint3 b = vload3(0, (__global const uint*)(p + 32 + 12 * q));
  const uint4 lo = (uint4)(b.x, b.x >> 4, b.y, b.y >> 4) & 0x0F0F0F0Fu,
              hi = (uint4)(b.z, b.z >> 2, b.z >> 4, b.z >> 6) & 0x03030303u;
  const float d = *(__global const float*)p * (float)((__global const char*)p)[16 + q];
  return d * (convert_float16(as_uchar16(lo | hi << 4)) - 32.0f);
#elif defined(HC_Q4S)
  const uchar8 b = vload8(q, p + 64), l = b & (uchar8)15, h = b >> (uchar8)4;
  const float16 v = convert_float16((uchar16)(l.s0, h.s0, l.s1, h.s1, l.s2, h.s2, l.s3, h.s3, l.s4, h.s4, l.s5, h.s5,
      l.s6, h.s6, l.s7, h.s7));
  return ((__global const float*)p)[q / 2] * v - ((__global const float*)p)[8 + q / 2];
#else
  return vload_half(q / 2, (__global const half*)p) *
         convert_float16(as_char16(vload4(1 + q, (__global const uint*)p)));
#endif
#endif
}
// (its 8 pairs, a lane's own, beside the other lanes')
#define HX_WR(p, v) intel_sub_group_block_write8((p), as_uint8(convert_half16(v)))

// The down projection's rows times the norm's weights nw [HC E]. grid (LR + 16, HC * E / 256), local (SG, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hx_stage_down(__global const uchar* w, __global const float* nw, __global uint* o) {
  const int g = get_group_id(0), s = get_group_id(1), c = s / (E / 256), s0 = s % (E / 256);
  const int n = g * SG + (int)get_sub_group_local_id();
  LOOP for (int q = 0; q < 16; ++q) {
    const int k = s * 256 + q * 16;
#if SG == 16
    const size_t at = (((size_t)g * HC + c) * (E / 16) + s0 * 16 + q) * 128;
#else
    const size_t at = (((size_t)c * (E / 16) + s0 * 16 + q) * 2 * NGR + g) * 64;
#endif
    HX_WR(o + at, hx_row(w, LR + 16, HC * E, n, k) * vload16(0, nw + k));
  }
}
// The up projection's. grid (HC * E), local (SG)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hx_stage_up(__global const uchar* w, __global uint* o) {
  const int g = get_group_id(0), n = g * SG + (int)get_sub_group_local_id();
  LOOP for (int q = 0; q < LR / 16; ++q) {
#if SG == 16
    const size_t at = ((size_t)g * (LR / 16) + q) * 128;
#else
    const size_t at = (((size_t)(g / 16) * (LR / 16) + q) * 16 + g % 16) * 64;
#endif
    HX_WR(o + at, hx_row(w, HC * E, KP, n, q * 16));
  }
}
