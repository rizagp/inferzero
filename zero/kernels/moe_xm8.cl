// Small expert tiles on SIMD8. One subgroup owns both halves of a turned strip so each read spans all 16 rows.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#define IQ4_XS 23
#define Q4_K 12
#define STR1(x) #x
#define STR(x) STR1(x)
#if SG != 8 || K % 256 || N % 16 || (QT != IQ4_XS && QT != Q4_K)
#error "Expected SIMD8, complete superblocks and complete strips of IQ4_XS or Q4_K"
#endif

#ifdef XM8_QUANT
// Only the slots of this launch are ready when the cache splits a token. One group per tile, 64 items.
// K/64 GRFs hold the row fragment, plus 8 for gate and up, 4 for exp and 4 for reduction and packing.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void xm8_quant(__global const int* tiles, __global const float* gu, __global uchar* q,
                        __global float* scale) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  const int first = tiles[2 + 3 * ti], count = tiles[3 + 3 * ti];
  for (int s = first; s < first + count; ++s) {
    float4 v[K / 256];
    float m = 0;
#pragma unroll
    for (int j = 0; j < K / 256; ++j) {
      const int x = j * 256 + get_sub_group_id() * SG * 4;
#ifdef XM8_H  // (gu: moe_gateup_q's rows, silu(gate) * up already)
      v[j] = as_float4(intel_sub_group_block_read4((__global const uint*)gu + (size_t)s * K + x));
#else
      __global const uint* p = (__global const uint*)gu + (size_t)s * 2 * K + x;
      const float4 g = as_float4(intel_sub_group_block_read4(p));
      const float4 u = as_float4(intel_sub_group_block_read4(p + K));
      v[j] = g / (1.0f + exp(-g)) * u;
#endif
      const float2 a = fmax(fabs(v[j].lo), fabs(v[j].hi));
      m = fmax(m, fmax(a.x, a.y));
    }
    m = fmax(work_group_reduce_max(m), 1e-30f);
    if (!get_local_id(0)) scale[s] = m / 127.0f;
    const float r = 127.0f / m;
#pragma unroll
    for (int j = 0; j < K / 256; ++j) {
      const int x = j * 256 + get_sub_group_id() * SG * 4;
      intel_sub_group_block_write_uc4(q + (size_t)s * K + x, as_uchar4(convert_char4_rte(v[j] * r)));
    }
  }
}
#else
#if TMX == 1
typedef int rows_t;
#elif TMX == 2
typedef int2 rows_t;
#elif TMX == 4
typedef int4 rows_t;
#elif TMX == 8
typedef int8 rows_t;
#else
#error "Expected 1, 2, 4 or 8 rows"
#endif

// The input is one GRF per repeat. A fresh result keeps all writes visible to the allocator.
inline rows_t xm8_dot(rows_t a, uint8 w) {
  rows_t c;
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=" STR(NA) " alias=<%1,0>\n"
                   ".decl WU v_type=G type=ud num_elts=64 alias=<%2,0>\n"
                   "dpas.s8.s8.8." STR(TMX) " (M1_NM, 8) %0.0 %%null.0 WU.0 AL(0,0)\n}\n"
                   : "=rw"(c) : "rw"(a), "rw"(w));
  return c;
}
#if NA != SG * TMX
#error "NA must cover the input tile"
#endif

inline float xm8_half(uint x) { return vload_half(0, (const __private half*)&x); }

#if QT == IQ4_XS
#define HD 2
__constant char xm8_code[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// One lookup gives both nibbles. Low codes precede high codes by 16 positions in the dot.
inline uint2 xm8_pair(__local const uint* lut, uint x) {
  const uchar8 b = as_uchar8((ushort4)(lut[x & 255], lut[(x >> 8) & 255], lut[(x >> 16) & 255], lut[x >> 24]));
  return (uint2)(as_uint(b.even), as_uint(b.odd));
}
#else
#define HD 4
#endif
#define SD (HD + 32)

// Live payload in 32-byte GRFs, allowing both weight halves and both products to overlap:
// 2*HD header + 16 codes + 16 decoded + 2*TMX inputs + 2*TMX sums + 3*TMX dots + 8 scale temporaries.
// At eight rows that is 100 IQ or 104 Q4 before addresses, lookup and compiler temporaries. No hidden updates.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void xm8_mm(__global const ulong* addr, int off, int up, __global const int* tiles,
                     __global const uint* aq, __global const float* scale, __global const int* stok,
                     __global const float* swt, __global float* out) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
#if QT == IQ4_XS
  __local uint lut[256];
  for (int i = get_local_id(0); i < 256; i += get_local_size(0))
    lut[i] = (uchar)xm8_code[i & 15] | ((uint)(uchar)xm8_code[i >> 4] << 8);
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  const int strip = get_global_id(0) / SG;
  if (strip >= N / 16 * (QT == IQ4_XS ? 2 : 1)) return;
  const int part = strip / (N / 16), col = strip % (N / 16) * 16;
  const int e = tiles[1 + 3 * ti], first = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti];
  __global const uint* p = (__global const uint*)((__global const uchar*)addr[e] + (part ? up : off))
                           + (size_t)col * (K / 256) * SD;
  int row[TMX];
  float sum[2][TMX] = {0};
#pragma unroll
  for (int t = 0; t < TMX; ++t) {
    const int s = first + min(t, nr - 1);
    row[t] = QT == IQ4_XS ? stok[s] : s;
  }
#pragma unroll 1
  for (int sb = 0; sb < K / 256; ++sb, p += SD * 16) {
#if QT == IQ4_XS
    const uint4 hdr = intel_sub_group_block_read4(p);
#else
    const uint8 hdr = intel_sub_group_block_read8(p);
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __global const uint* b = p + (HD + j * 8) * 16;
      const uint8 lo = intel_sub_group_block_read8(b), hi = intel_sub_group_block_read8(b + 64);
      rows_t act[2];
#pragma unroll
      for (int t = 0; t < TMX; ++t) {
        const int2 x = as_int2(intel_sub_group_block_read2(aq + (size_t)row[t] * (K / 4) + sb * 64 + j * 16));
        ((int*)&act[0])[t] = x.x;
        ((int*)&act[1])[t] = x.y;
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = 2 * j + k;
#if QT == Q4_K
#if defined(XM8_SUM) && TMX == 1  // (the row's four bytes a lane, summed over the lanes, without the matrix unit)
        const char4 ab = as_char4(act[k]);
        const rows_t sx = sub_group_reduce_add((int)ab.x + ab.y + ab.z + ab.w);
#else
        const rows_t sx = xm8_dot(act[k], (uint8)0x01010101u);
#endif
#endif
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint8 w;
          const float d = xm8_half(hdr[h]);
#if QT == IQ4_XS
          const uint8 raw = k ? hi : lo;
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            const uint2 pair = xm8_pair(lut, raw[2 * a + h]);
            w[a] = pair.x;
            w[a + 4] = pair.y;
          }
          const uint sc = ((hdr[2 + h] >> (4 * i)) & 15) | (((hdr[h] >> (16 + 2 * i)) & 3) << 4);
          const float ds = d * ((int)sc - 32);
#else
          // Q4_K pairs successive blocks in the low and high nibbles of the same 32 bytes.
          const uint8 raw = h ? (uint8)(lo.odd, hi.odd) : (uint8)(lo.even, hi.even);
          w = (raw >> (4 * k)) & 0x0f0f0f0fu;
          const int shift = 8 * (i & 3);
          const uint a = hdr[2 + h] >> shift, m = hdr[4 + h] >> shift, c = hdr[6 + h] >> shift;
          const float ds = d * (i < 4 ? a & 63 : (c & 15) | ((a >> 2) & 48));
          const float dm = xm8_half(hdr[h] >> 16) * (i < 4 ? m & 63 : ((c >> 4) & 15) | ((m >> 2) & 48));
#endif
          const rows_t dot = xm8_dot(act[k], w);
#pragma unroll
          for (int t = 0; t < TMX; ++t) {
            sum[h][t] = fma(ds, convert_float(((const int*)&dot)[t]), sum[h][t]);
#if QT == Q4_K
            sum[h][t] = fma(-dm, convert_float(((const int*)&sx)[t]), sum[h][t]);
#endif
          }
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TMX; ++t) {
    if (t >= nr) continue;
    const int s = first + t;
    const float f = scale[row[t]] * (QT == IQ4_XS ? 1.0f : swt[s]);
    const size_t dst = QT == IQ4_XS ? (size_t)s * 2 + part : (size_t)s;
    intel_sub_group_block_write2((__global uint*)out + dst * N + col, as_uint2((float2)(sum[0][t], sum[1][t]) * f));
  }
}
#endif
