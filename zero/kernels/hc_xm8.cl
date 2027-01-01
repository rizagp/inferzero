// The mixers of a prompt chunk in 16-bit floats on 8-lane XMX (Alchemist; the Arc 140T / 130T without -DSPLIT): what
// hc_xm.cl does on 16 lanes, with the same pieces in memory and the same steps (x, p, a, mixed, rinv, g: see there).
// Three things differ:
//  - DPAS sums halves in floats here, rounded to halves once, after the last one;
//  - half the register file: a thread has 32 tokens x 32 outputs (down), 32 x 16 (up), and a work-group of WR x 8
//    threads (down: WR x LR / 32), 32 WR tokens, shares what it reads through local memory. With up to 32 threads two
//    groups run on a core of 64, whose 64 KB hold both;
//  - the rows are staged from the ones as loaded, in any form (hc_stage.cl), which a pass of 1 - 8 rows goes on
//    reading as before; or, with the small passes' kernels at the end of this file, from rows turned at load.
// -DSPLIT: the split DPAS: two neighbours (the same tokens, other outputs) hold half the inputs' rows each.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#ifndef E
#define E 2048
#endif
#define HC 4
#ifndef LR
#define LR 256
#endif
#define NGR (LR / 16 + 1)  // (groups of 16 outputs of the down projection: the low-rank ones and the inject logits)
#define KE (E / 16)
#ifndef WR
#define WR 4
#endif
#define TG (32 * WR)  // (a work-group's tokens)
#define NT (8 * WR)   // (its threads; hx_down's ND)
// 8 tokens (t8) of piece q of stream c, 8 dwords a token: a lane has values 2 l and 2 l + 1 of each
#define HX_AT8(t8, c, q) ((((size_t)((t8) / 2) * HC + (c)) * KE + (q)) * 128 + ((t8) & 1) * 64)
#define RD8(p) intel_sub_group_block_read8((__global const uint*)(p))
#define WR8(p, v) intel_sub_group_block_write8((__global uint*)(p), (v))
#define RDL8(p) intel_sub_group_block_read8((__local const uint*)(p))
#define WRL8(p, v) intel_sub_group_block_write8((__local uint*)(p), (v))
#define UNROLL _Pragma("unroll")
#define LOOP __attribute__((opencl_unroll_hint(1)))
#define SG8 __attribute__((intel_reqd_sub_group_size(8)))

#ifdef HX_CONV
// float rows [T][HC E] into pieces of halves, and back. grid (8 * HC, T / 8), local (8, 1). Rows past T: zeros
SG8
__kernel void hx_in(__global const float* x, __global uint* xh, int T) {
  const int c = get_group_id(0), t = get_group_id(1);
  for (int q = 0; q < KE; ++q) {
    uint8 o = 0;
    UNROLL for (int i = 0; i < 8; ++i) if (t * 8 + i < T) {
      const float2 v = as_float2(intel_sub_group_block_read2((__global const uint*)x + ((size_t)(t * 8 + i) * HC + c)
          * E + q * 16));
      // (v.x: values 0 - 7, v.y: 8 - 15; lane l takes values 2 l and 2 l + 1)
      const int l = get_sub_group_local_id(), a = 2 * l, b = a + 1;
      const float w0 = a < 8 ? sub_group_shuffle(v.x, a & 7) : sub_group_shuffle(v.y, a & 7),
                  w1 = b < 8 ? sub_group_shuffle(v.x, b & 7) : sub_group_shuffle(v.y, b & 7);
      ((uint*)&o)[i] = as_uint((half2)(convert_half(w0), convert_half(w1)));
    }
    WR8(xh + HX_AT8(t, c, q), o);
  }
}
// (rows r0 .. r0 + T - 1 as rows `to` ..)
SG8
__kernel void hx_out(__global float* x, __global const uint* xh, int r0, int T, int to) {
  const int c = get_group_id(0), t = get_group_id(1), l = get_sub_group_local_id();
  if (t * 8 + 7 < r0 || t * 8 >= r0 + T) return;
  for (int q = 0; q < KE; ++q) {
    const uint8 h = RD8(xh + HX_AT8(t, c, q));
    UNROLL for (int i = 0; i < 8; ++i) if (t * 8 + i >= r0 && t * 8 + i < r0 + T)
      vstore2(convert_float2(as_half2(((const uint*)&h)[i])), 0, x + ((size_t)(t * 8 + i - r0 + to) * HC + c) * E
          + q * 16 + 2 * l);
  }
}
#endif

#ifdef HX_ADD
// x += g [token][stream] out [token][E] floats, where no mixer follows at once. grid (8 * HC, T / 8), local (8, 1)
SG8
__kernel void hx_add(__global uint* xh, __global const float* out, __global const float* g) {
  const int c = get_group_id(0), t = get_group_id(1), l = get_sub_group_local_id();
  const float gl = g[(size_t)(t * 8 + l) * HC + c];
  LOOP for (int q = 0; q < KE; ++q) {
    uint8 x = RD8(xh + HX_AT8(t, c, q));
    UNROLL for (int i = 0; i < 8; ++i) {
      const float2 o = vload2(0, out + (size_t)(t * 8 + i) * E + q * 16 + 2 * l);
      const half2 h = as_half2(((uint*)&x)[i]);
      ((uint*)&x)[i] = as_uint(convert_half2(fma((float2)(sub_group_broadcast(gl, i)), o, convert_float2(h))));
    }
    WR8(xh + HX_AT8(t, c, q), x);
  }
}
#endif

#if defined(HX_DOWN) || defined(HX_UP)
#ifdef SPLIT
float8 __attribute__((overloadable)) intel_sub_group_f16_f16_split_matrix_mad_k16(int4 a, int8 b, float8 acc);
typedef uint4 in_t;
#define RDIN(p) intel_sub_group_block_read4((__local const uint*)(p) + 32 * (sx & 1))
#define MUL(acc, a, b) acc = intel_sub_group_f16_f16_split_matrix_mad_k16(as_int4(a), as_int8(b), acc)
#else
typedef uint8 in_t;
#define RDIN(p) RDL8(p)
#define MUL(acc, a, b) acc = intel_sub_group_f16_f16_matrix_mad_k16(as_int8(a), as_int8(b), acc)
#endif
#define ARRIVE() intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE)
#define WAIT() intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE)
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
// 8 tokens by 16 outputs, two products' sums, as halves into half a piece of 16 by 16
inline void put16(__global uint* p, float8 l, float8 h) {
  const half8 a = convert_half8(l), b = convert_half8(h);
  intel_sub_group_block_write_us8((__global ushort*)p, as_ushort8((half8)(a.s0, b.s0, a.s1, b.s1, a.s2, b.s2, a.s3,
      b.s3)));
  intel_sub_group_block_write_us8((__global ushort*)p + 64, as_ushort8((half8)(a.s4, b.s4, a.s5, b.s5, a.s6, b.s6,
      a.s7, b.s7)));
}
#endif

#ifdef HX_DOWN
// p, rinv as hc_xm.cl's hx_down; -DHX_PEND: the block before's output (out, its weights g) added first, bit for bit
// hx_add's. w: [stream][k / 16][outputs / 8][8 pairs][8 outputs], the norm's weights in them. A work-group has all the
// outputs of one stream's 32 WR tokens: it reads the streams once, writes them back in place and sums their squares.
// Each step (16 values): a thread puts 4 tokens and its share of the 34 panels of rows into local memory, asks for the
// next ones, and multiplies. Tokens from `end` on: zeros, not written. grid (groups * 8 WC, WR), local
// (8 WC, WR)
#define WC (LR / 32)    // (its columns: 32 of the low-rank outputs each)
#define ND (WC * WR)
#if WC == 8
#define TK 1  // (a thread brings 4 tokens, and has 8 of them times 8 inject outputs)
#define IJ 1
#else
#define TK (id < 8 * WR)
#define IJ (sx < 8)
#endif
#define NB ((2 * NGR + ND - 1) / ND)  // (panels of rows a thread brings, at most)
#define DS ((4 * WR + 2 * NGR) * 64)  // (a step's dwords)
SG8
__kernel void hx_down(__global uint* xh, __global const uint* w, __global uint* p, __global const float* out,
                          __global const float* g, __global float* rinv, float eps, int end) {
  __local uint sl[2 * DS] __attribute__((aligned(64)));
  const int sx = get_local_id(0) / 8, sy = get_local_id(1), id = sy * WC + sx, lane = get_sub_group_local_id();
  const int c = get_group_id(0) % HC, t0 = get_group_id(0) / HC * TG, tr = t0 + 4 * id;
  const bool on = TK && tr < end;
  __global ushort* xp = (__global ushort*)(xh + HX_AT8(tr / 8, c, 0)) + (tr & 4) * 16;
  __global const uint* wp = w + (size_t)c * KE * 2 * NGR * 64;
  float8 acc[4][4], inj = 0, sq = 0;
  UNROLL for (int j = 0; j < 4; ++j) UNROLL for (int i = 0; i < 4; ++i) acc[j][i] = 0;
  half8 xn = 0;
  uint8 bn[NB];
#ifdef HX_PEND
  const float gl = lane < 4 && on ? g[(size_t)(tr + lane) * HC + c] : 0.0f;
  float8 yn = 0;
#define HX_Y(k) UNROLL for (int i = 0; i < 4; ++i) { \
    const float2 y = as_float2(intel_sub_group_block_read2((__global const uint*)out + (size_t)(tr + i) * E \
        + (k) * 16)); \
    ((float2*)&yn)[i] = y; }
#else
#define HX_Y(k)
#endif
#define HX_ASK(k) { \
    if (on) { xn = as_half8(intel_sub_group_block_read_us8(xp + (size_t)(k) * 256)); HX_Y(k) } \
    UNROLL for (int b = 0; b < NB; ++b) if (id + b * ND < 2 * NGR) \
      bn[b] = RD8(wp + ((size_t)(k) * 2 * NGR + id + b * ND) * 64); }
  HX_ASK(0)
  LOOP for (int k = 0; k < KE; ++k) {
    __local uint* s = sl + (k & 1) * DS;
    half8 x = xn;
#ifdef HX_PEND
    UNROLL for (int i = 0; i < 4; ++i) {
      const float gi = sub_group_broadcast(gl, i);
      const float2 y = ((const float2*)&yn)[i];
      ((half*)&x)[2 * i] = convert_half(fma(gi, y.x, convert_float(((const half*)&xn)[2 * i])));
      ((half*)&x)[2 * i + 1] = convert_half(fma(gi, y.y, convert_float(((const half*)&xn)[2 * i + 1])));
    }
    if (on) intel_sub_group_block_write_us8(xp + (size_t)k * 256, as_ushort8(x));
#endif
    if (TK) intel_sub_group_block_write_us8((__local ushort*)(s + id * 32), as_ushort8(x));
    UNROLL for (int b = 0; b < NB; ++b) if (id + b * ND < 2 * NGR) WRL8(s + (4 * WR + id + b * ND) * 64, bn[b]);
    const float8 xf = convert_float8(x);
    sq = fma(xf, xf, sq);
    ARRIVE();
    if (k + 1 < KE) HX_ASK(k + 1)
    WAIT();
    in_t a[4];
    UNROLL for (int i = 0; i < 4; ++i) a[i] = RDIN(s + (sy * 4 + i) * 64);
    UNROLL for (int j = 0; j < 4; ++j) {
      const uint8 b = RDL8(s + (4 * WR + sx * 4 + j) * 64);
      UNROLL for (int i = 0; i < 4; ++i) MUL(acc[j][i], a[i], b);
    }
    // (the inject logits: a pair of neighbours for 8 of the 32 tokens)
    if (!IJ) continue;
    const in_t ai = RDIN(s + (sy * 4 + sx / 2) * 64);
    const uint8 bi = RDL8(s + (4 * WR + LR / 8 + (sx & 1)) * 64);
    MUL(inj, ai, bi);
  }
  const int ty = t0 / 8 + sy * 4, ti = ty + sx / 2;  // (in eights)
  if (ty * 8 < end) {
#define HX_PAT(t8, n) (p + ((size_t)((t8) / 2 * HC + c) * NGR + (n)) * 128 + ((t8) & 1) * 64)
  UNROLL for (int i = 0; i < 4; ++i) UNROLL for (int j = 0; j < 2; ++j)
    put16(HX_PAT(ty + i, sx * 2 + j), acc[2 * j][i], acc[2 * j + 1][i]);
  if (IJ) UNROLL for (int i = 0; i < 8; ++i)
    intel_sub_group_block_write_us((__global ushort*)HX_PAT(ti, NGR - 1) + i * 16
      + (sx & 1) * 8, as_ushort(convert_half(((const float*)&inj)[i])));
  }
  UNROLL for (int i = 0; i < 4; ++i) {
    const float r = sub_group_reduce_add(((const float*)&sq)[2 * i] + ((const float*)&sq)[2 * i + 1]);
    if (lane == 0 && on) rinv[(size_t)(tr + i) * HC + c] = rsqrt(r * (1.0f / E) + eps);
  }
}
#endif

#ifdef HX_LO
// a, g as hc_xm.cl's hx_lo. grid (8, T / 8), local (8, 1)
SG8
__kernel void hx_lo(__global const uint* p, __global const float* rinv, __global uint* a, __global float* g,
                        int T) {
  const int t = get_group_id(1), lane = get_sub_group_local_id();
  float r[HC];
  UNROLL for (int c = 0; c < HC; ++c) r[c] = t * 8 + lane < T ? rinv[(size_t)(t * 8 + lane) * HC + c] * (1.0f / HC)
      : 0.0f;
  LOOP for (int n = 0; n < NGR; ++n) {
    float16 s = 0;
    UNROLL for (int c = 0; c < HC; ++c) {
      const half16 v = as_half16(RD8(p + ((size_t)(t / 2 * HC + c) * NGR + n) * 128 + (t & 1) * 64));
      UNROLL for (int i = 0; i < 16; ++i) ((float*)&s)[i] += convert_float(((const half*)&v)[i])
          * sub_group_broadcast(r[c], i / 2);
    }
    if (n < NGR - 1) {
      s = s * native_recip(1.0f + native_exp(-s));
      WR8(a + ((size_t)(t / 2) * (LR / 16) + n) * 128 + (t & 1) * 64, as_uint8(convert_half16(s)));
    } else if (lane < HC / 2) {
      UNROLL for (int i = 0; i < 16; ++i) g[(size_t)(t * 8 + i / 2) * HC + 2 * lane + i % 2] = 2.0f / (1.0f
          + exp(-((const float*)&s)[i]));
    }
  }
}
#endif

#ifdef HX_UP
// mixed as hc_xm.cl's hx_up. w: [stream][e / 128][k / 16][outputs / 8][8 pairs][8 outputs]. A work-group makes 128
// values of 32 WR tokens, a stream after the other, a thread 16 of 32. A step is 32 values of a: both halves' panels
// (4 WR of tokens, 16 of rows) are shared out over the threads. grid (groups * 64, WR), local (64, WR)
#define UP (4 * WR + 16)           // (panels of 16 values)
#define NU ((2 * UP + NT - 1) / NT)
SG8
__kernel void hx_up(__global const uint* xh, __global const uint* w, __global const uint* a,
                        __global const float* rinv, __global const float* nw, __global uint* mixed, int end) {
  __local uint sl[2 * 2 * UP * 64] __attribute__((aligned(64)));
  const int sx = get_local_id(0) / 8, sy = get_local_id(1), id = sy * 8 + sx, lane = get_sub_group_local_id();
  const int nt = (end + TG - 1) / TG, eb = get_group_id(0) / nt, t0 = get_group_id(0) % nt * TG / 8, ty = t0 + sy * 4;
  const int e = eb * 128 + sx * 16;
  const bool on = ty * 8 < end;
  half8 m[2][4];
  UNROLL for (int j = 0; j < 2; ++j) UNROLL for (int i = 0; i < 4; ++i) m[j][i] = 0;
  LOOP for (int c = 0; c < HC; ++c) {
    float8 acc[2][4];
    UNROLL for (int j = 0; j < 2; ++j) UNROLL for (int i = 0; i < 4; ++i) acc[j][i] = 0;
    __global const uint* wp = w + (size_t)(c * (E / 128) + eb) * (LR / 16) * 16 * 64;
    uint8 bn[NU];
#define HX_ASK(k) UNROLL for (int b = 0; b < NU; ++b) { \
      const int v = id + b * NT, q = 2 * (k) + v / UP, n = v % UP, t8 = t0 + n; \
      if (v < 2 * UP) { \
        if (n >= 4 * WR) bn[b] = RD8(wp + ((size_t)q * 16 + n - 4 * WR) * 64); \
        else if (t8 * 8 < end) bn[b] = RD8(a + ((size_t)(t8 / 2) * (LR / 16) + q) * 128 + (t8 & 1) * 64); \
        else bn[b] = 0; \
      } }
    HX_ASK(0)
    LOOP for (int k = 0; k < LR / 32; ++k) {
      __local uint* s = sl + (k & 1) * 2 * UP * 64;
      UNROLL for (int b = 0; b < NU; ++b) if (id + b * NT < 2 * UP) WRL8(s + (id + b * NT) * 64, bn[b]);
      ARRIVE();
      if (k + 1 < LR / 32) HX_ASK(k + 1)
      WAIT();
      UNROLL for (int h = 0; h < 2; ++h) {
        in_t v[4];
        UNROLL for (int i = 0; i < 4; ++i) v[i] = RDIN(s + (h * UP + sy * 4 + i) * 64);
        UNROLL for (int j = 0; j < 2; ++j) {
          const uint8 b = RDL8(s + (h * UP + 4 * WR + sx * 2 + j) * 64);
          UNROLL for (int i = 0; i < 4; ++i) MUL(acc[j][i], v[i], b);
        }
      }
    }
    if (!on) continue;
    const float2 nf = as_float2(intel_sub_group_block_read2((__global const uint*)nw + c * E + e));
    const half2 n2 = convert_half2(nf);
    UNROLL for (int i = 0; i < 4; ++i) {
      const half ri = convert_half(rinv[(size_t)((ty + i) * 8 + lane) * HC + c] * (1.0f / HC));
      __global const ushort* xp = (__global const ushort*)(xh + HX_AT8(ty + i, c, e / 16));
      const half8 x0 = as_half8(intel_sub_group_block_read_us8(xp)), x1 = as_half8(intel_sub_group_block_read_us8(xp
          + 64));
      UNROLL for (int j = 0; j < 2; ++j) {
        const half8 z = convert_half8(acc[j][i]), g = native_recip(1.0h + native_exp(-z));
        UNROLL for (int r = 0; r < 8; ++r) {
          const half x = r < 4 ? ((const half*)&x0)[2 * r + j] : ((const half*)&x1)[2 * (r - 4) + j];
          ((half*)&m[j][i])[r] += x * (j ? n2.y : n2.x) * ((const half*)&g)[r] * sub_group_broadcast(ri, r);
        }
      }
    }
  }
  if (!on) return;
  UNROLL for (int i = 0; i < 4; ++i) {
    __global ushort* o = (__global ushort*)(mixed + ((size_t)((ty + i) / 2) * KE + e / 16) * 128 + ((ty + i) & 1) * 64);
    const half8 l = m[0][i], h = m[1][i];
    intel_sub_group_block_write_us8(o, as_ushort8((half8)(l.s0, h.s0, l.s1, h.s1, l.s2, h.s2, l.s3, h.s3)));
    intel_sub_group_block_write_us8(o + 64, as_ushort8((half8)(l.s4, h.s4, l.s5, h.s5, l.s6, h.s6, l.s7, h.s7)));
  }
}
#endif

#ifdef HX_QUANT
// aq, asc, absum, xf as hc_xm.cl's hx_quant, its options too. grid (8 * E / 128, M / 8), local (8, 1)
#ifdef Q2_AQ
#define HX_PASSES 2
#else
#define HX_PASSES 1
#define Q2_AQ 0
#define Q2_SC 0
#define Q2_AB 0
#endif
SG8
__kernel void hx_quant(__global const uint* mixed, __global char* aq, __global float* asc, __global ushort* absum,
                       int M, int T
#ifdef HX_FLT
                       , __global float* xf
#endif
                       ) {
  const int c = get_group_id(0) * 128, t = get_group_id(1), lane = get_sub_group_local_id();
  uint8 x[8];
  UNROLL for (int j = 0; j < 8; ++j) x[j] = RD8(mixed + ((size_t)(t / 2) * KE + c / 16 + j) * 128 + (t & 1) * 64);
  UNROLL for (int i = 0; i < 8; ++i) {
    const int m = t * 8 + i;
    if (m >= M) break;
    float2 v[8];  // (values 2 l and 2 l + 1 of each 16)
    UNROLL for (int j = 0; j < 8; ++j)
      v[j] = m < T ? convert_float2(as_half2(((const uint*)&x[j])[i])) : (float2)(0.0f);
#ifdef HX_FLT
    UNROLL for (int j = 0; j < 8; ++j) vstore2(v[j], 0, xf + (size_t)m * E + c + j * 16 + 2 * lane);
#endif
    UNROLL for (int p = 0; p < HX_PASSES; ++p) {
      ushort8 q;
      float4 s;
      int8 ab;
      UNROLL for (int b = 0; b < 4; ++b) {
        const float2 w = fmax(fabs(v[2 * b]), fabs(v[2 * b + 1]));
        const float a = sub_group_reduce_max(fmax(w.x, w.y));
        const float r = a > 0.0f ? 127.0f / a : 0.0f, sc = a * (1.0f / 127.0f);
        ((float*)&s)[b] = sc;
        UNROLL for (int j = 2 * b; j < 2 * b + 2; ++j) {
          const char2 n = convert_char2_rte(v[j] * r);
          ((ushort*)&q)[j] = as_ushort(n), ((int*)&ab)[j] = sub_group_reduce_add((int)n.x + n.y);
          v[j] -= convert_float2(n) * sc;
        }
      }
      intel_sub_group_block_write_us8((__global ushort*)(aq + p * (size_t)Q2_AQ + (size_t)m * E + c), q);
      absum[p * (size_t)Q2_AB + (size_t)(c / 16 + lane) * M + m] = (ushort)(short)((const int*)&ab)[lane];
      if (lane < 4) asc[p * (size_t)Q2_SC + (size_t)(c / 32 + lane) * M + m] = ((const float*)&s)[lane];
    }
  }
}
#endif

// ==== A pass of 1 - 8 rows (TR): generation, a check of drafts, as in hc_xm.cl but for 8 lanes. The projections' rows
// lie 8 side by side (dword x of the group's row r at x * 8 + r; zero/gemm/strategies/mixer_xm.h turns them at load):
// down Q8_0 (68 dwords for 256 values: 8 half scales, the values), up the file's Q6_K (54: low nibbles, upper pairs of
// bits, 16 int8 scales, d) or, -DHX_UPQ8, Q8_0. Two launches a mixer, each a work-group a core of the A770 (32), whose
// threads have 8 rows each: every thread asks for all its rows at once, before the inputs the group shares are made.
#if defined(HX1_DOWN) || defined(HX1_UP) || defined(HX_STAGET)
#define KS (HC * E / 256)  // (slices of 256 values the down projection's sums are made in, KC a stream)
#define KC (E / 256)
#define NG8 (LR / 8 + 2)   // (the down projection's groups of 8 rows: the low-rank ones, the inject logits, zeros)
#define DNR (LR + 16)
inline float h2f(uint v) { return convert_float(as_half((ushort)v)); }
inline uint h2(half v) { return upsample(as_ushort(v), as_ushort(v)); }
// Four int8 (or, less 32, uint8) values of 8 rows times s (each row's, twice), as two pairs of halves: 1536 + b by its
// bits, less OFF. Written out: the compiler takes about three times as many instructions for convert_half4(v) * s
#define PAIRS(o, r, s, BT, OFF) __asm__("{\n.decl RB v_type=G type=" BT " num_elts=32 alias=<%1,0>\n" \
  ".decl P0 v_type=G type=hf num_elts=32 alias=<%0,0>\n.decl U0 v_type=G type=w num_elts=32 alias=<%0,0>\n" \
  ".decl SC v_type=G type=hf num_elts=16 alias=<%2,0>\n" \
  "add (M1_NM, 16) U0(0,0)<1> RB(0,0)<4;2,1> 0x6600:w\nadd (M1_NM, 16) U0(1,0)<1> RB(0,2)<4;2,1> 0x6600:w\n" \
  "add (M1_NM, 16) P0(0,0)<1> P0(0,0)<1;1,0> " OFF ":hf\nadd (M1_NM, 16) P0(1,0)<1> P0(1,0)<1;1,0> " OFF ":hf\n" \
  "mul (M1_NM, 16) P0(0,0)<1> P0(0,0)<1;1,0> SC(0,0)<1;1,0>\n" \
  "mul (M1_NM, 16) P0(1,0)<1> P0(1,0)<1;1,0> SC(0,0)<1;1,0>\n}\n" : "=rw"(o) : "rw"(r), "rw"(s));
inline uint2 pairs_s(uint v, uint s) { uint2 o; PAIRS(o, v, s, "b", "0xE600") return o; }
inline uint2 pairs_u(uint v, uint s) { uint2 o; PAIRS(o, v, s, "ub", "0xE620") return o; }
// (16 values of a Q6_K row, a quarter of a half of the block, from its words of nibbles and of upper bits)
inline uint q6(uint lo, uint hi, int u) {
  return ((lo >> (u >= 2 ? 4 : 0)) & 0x0F0F0F0Fu) | ((hi >> (2 * u)) & 0x03030303u) << 4;
}
#endif

#if defined(HX1_DOWN) || defined(HX1_UP)
#ifndef TR
#define TR 1
#endif
// (the DPAS takes 1, 2, 4 or 8 rows: zeros for the others)
#if TR == 1
#define TM 1
typedef int ain_t;
typedef float acc_t;
#elif TR == 2
#define TM 2
typedef int2 ain_t;
typedef float2 acc_t;
#elif TR <= 4
#define TM 4
typedef int4 ain_t;
typedef float4 acc_t;
#else
#define TM 8
typedef int8 ain_t;
typedef float8 acc_t;
#endif
#define MULR(acc, a, w) acc = intel_sub_group_f16_f16_matrix_mad_k16(a, as_int8(w), acc)
// (1 / rms of row t's stream c from its slices' squares)
inline float hx_ri(__global const float* sq, int t, int c, float eps) {
  const float8 v = vload8(0, sq + t * KS + c * KC);
  const float4 u = v.lo + v.hi;
  return rsqrt((u.x + u.y + u.z + u.w) / E + eps);
}
#endif

#ifdef HX1_DOWN
// p [t][NG8][KS][8]: the sums over each slice, a group of rows' together; sq [t][KS]: the streams' squares over it;
// gw [t][HC]: the weights of the block's output in the streams (2 sigmoid(inject / HC), 0 with add 0), kept for
// hx1_up. A work-group is a slice, its threads the groups of rows. grid (KS * NG8 * 8), local (NG8 * 8)
SG8
__kernel void hx1_down(__global const float* x, __global const float* out, __global const float* inj,
    __global const float* nw, __global const uint* w, __global float* p, __global float* sq, __global float* gw,
    int add) {
  __local ushort la[TR * 256];
  __local float ls[TR * 32];
  const int s = get_group_id(0), g = get_sub_group_id(), c = s / KC, k0 = s * 256 + g * 8, lane =
      get_sub_group_local_id();
  __global const uint* wp = w + ((size_t)g * KS + s) * 68 * 8;
  const uint4 sc = intel_sub_group_block_read4(wp);
  uint8 r[8];
  UNROLL for (int b = 0; b < 8; ++b) r[b] = RD8(wp + 32 + b * 64);
  if (g < 32) {
    const float nwv = as_float(intel_sub_group_block_read((__global const uint*)nw + k0));
    UNROLL for (int t = 0; t < TR; ++t) {
      float v = as_float(intel_sub_group_block_read((__global const uint*)x + (size_t)t * HC * E + k0));
      if (add) v += 2.0f / (1.0f + exp(-inj[t * DNR + LR + c] * (1.0f / HC))) *
                    as_float(intel_sub_group_block_read((__global const uint*)out + (size_t)t * E + k0 % E));
      intel_sub_group_block_write_us(la + t * 256 + g * 8, as_ushort(convert_half(v * nwv)));
      const float ss = sub_group_reduce_add(v * v);
      if (lane == 0) ls[t * 32 + g] = ss;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (g == 0) UNROLL for (int t = 0; t < TR; ++t) {
    const float4 v = as_float4(intel_sub_group_block_read4((__local const uint*)ls + t * 32));
    const float ss = sub_group_reduce_add(v.x + v.y + v.z + v.w);
    if (lane == 0) {
      sq[t * KS + s] = ss;
      if (s % KC == 0) gw[t * HC + c] = add ? 2.0f / (1.0f + exp(-inj[t * DNR + LR + c] * (1.0f / HC))) : 0.0f;
    }
  }
  acc_t acc = 0;
  uint8 a[TR];
  UNROLL for (int q = 0; q < 16; ++q) {  // (16 values; a scale for 32)
    if (q % 8 == 0) UNROLL for (int t = 0; t < TR; ++t) a[t] = RDL8((__local const uint*)la + t * 128 + q * 8);
    const uint sw = ((uint*)&sc)[q / 4];
    const uint sv = h2(as_half((ushort)(q / 2 & 1 ? sw >> 16 : sw)));
    const uint4 v = q & 1 ? r[q / 2].hi : r[q / 2].lo;
    ain_t an = 0;
    UNROLL for (int t = 0; t < TR; ++t) ((int*)&an)[t] = as_int(((uint*)&a[t])[q % 8]);
    MULR(acc, an, ((uint8)(pairs_s(v.x, sv), pairs_s(v.y, sv), pairs_s(v.z, sv), pairs_s(v.w, sv))));
  }
  UNROLL for (int t = 0; t < TR; ++t)
    intel_sub_group_block_write((__global uint*)p + (((size_t)t * NG8 + g) * KS + s) * 8, as_uint(((float*)&acc)[t]));
}
#endif

#ifdef HX1_UP
// Adds the block's output to the streams, x, and makes the next block's input: the sum of the normed, gated streams as
// floats (mixed) and as int8, a scale every 32 values (aq, asc, absum, with -DQ2_AQ's second pass; rows T .. M - 1 are
// left as they are); lo's inject logits into inj for the next step. A work-group has 64 outputs of all four streams,
// its threads 8 of one's. grid (HC * E), local (64 * HC)
// out and mixed are the same buffer: a group must read and write the same outputs of it, all reads before the second
// barrier, all writes after it. Another cut into groups needs another buffer.
#ifdef Q2_AQ
#define QPS 2
#else
#define QPS 1
#define Q2_AQ 0
#define Q2_SC 0
#define Q2_AB 0
#endif
// a group of 8 low-rank values of row t (or the inject logits'): the streams' sums, each by its 1 / rms
inline float hx_low(__global const float* p, __global const float* sq, int t, int n, float eps) {
  float v = 0;
  UNROLL for (int c = 0; c < HC; ++c) {
    const float8 d = as_float8(RD8(p + (((size_t)t * NG8 + n) * KS + c * KC) * 8));
    const float4 u = d.lo + d.hi;
    v += hx_ri(sq, t, c, eps) * (u.x + u.y + u.z + u.w);
  }
  return v;
}
SG8
__kernel void hx1_up(__global float* x, __global const float* out, __global float* inj, __global const float* nw,
    __global const uint* w, __global const float* p, __global const float* sq, __global const float* gw,
    __global float* mp, float eps, int add, __global float* mixed, __global uchar* aq, __global float* asc,
    __global ushort* absum, int M) {
  __local ushort la[TR * LR];
  __local float ms[TR * HC * 64];
  const int sg = get_sub_group_id(), nsg = get_num_sub_groups(), lane = get_sub_group_local_id(), gi = get_group_id(0);
  const int c = sg / 8, e = gi * 64 + sg % 8 * 8;
#ifdef HX_UPQ8
  __global const uint* wp = w + (size_t)(c * E + e) * 68;
  const uint4 sc = intel_sub_group_block_read4(wp);
  uint8 r[8];
  UNROLL for (int b = 0; b < 8; ++b) r[b] = RD8(wp + 32 + b * 64);
#else
  __global const uint* wp = w + (size_t)(c * E + e) * 54;
  uint8 lo[4], hi[2];
  UNROLL for (int b = 0; b < 4; ++b) lo[b] = RD8(wp + b * 64);
  UNROLL for (int b = 0; b < 2; ++b) hi[b] = RD8(wp + 256 + b * 64);
  const uint4 sd = intel_sub_group_block_read4(wp + 384);
  const float d = h2f(intel_sub_group_block_read(wp + 416));
#endif
  const float nwv = as_float(intel_sub_group_block_read((__global const uint*)nw + c * E + e)) * (1.0f / HC);
  float xv[TR];
  UNROLL for (int t = 0; t < TR; ++t) {
    __global uint* xp = (__global uint*)x + ((size_t)t * HC + c) * E + e;
    xv[t] = as_float(intel_sub_group_block_read(xp));
    if (add) {
      xv[t] += gw[t * HC + c] * as_float(intel_sub_group_block_read((__global const uint*)out + (size_t)t * E + e));
      intel_sub_group_block_write(xp, as_uint(xv[t]));
    }
  }
  for (int i = sg; i < TR * (LR / 8); i += nsg) {
    const int t = i / (LR / 8), n = i % (LR / 8);
    const float v = hx_low(p, sq, t, n, eps) * (1.0f / HC);
    intel_sub_group_block_write_us(la + t * LR + n * 8, as_ushort(convert_half(v / (1.0f + exp(-v)))));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  acc_t acc = 0;
  uint8 a[TR];
  UNROLL for (int q = 0; q < LR / 16; ++q) {  // (16 values)
    if (q % 8 == 0) UNROLL for (int t = 0; t < TR; ++t) a[t] = RDL8((__local const uint*)la + t * (LR / 2) + q * 8);
    ain_t an = 0;
    UNROLL for (int t = 0; t < TR; ++t) ((int*)&an)[t] = as_int(((uint*)&a[t])[q % 8]);
#ifdef HX_UPQ8
    const uint sw = ((uint*)&sc)[q / 4];
    const uint sv = h2(as_half((ushort)(q / 2 & 1 ? sw >> 16 : sw)));
    const uint4 v = q & 1 ? r[q / 2].hi : r[q / 2].lo;
    MULR(acc, an, ((uint8)(pairs_s(v.x, sv), pairs_s(v.y, sv), pairs_s(v.z, sv), pairs_s(v.w, sv))));
#else
    const int n = q / 8, u = q % 8 / 2;  // (quarter u of a half n of the block)
    const uint4 L = q & 1 ? lo[n * 2 + (u & 1)].hi : lo[n * 2 + (u & 1)].lo, H = q & 1 ? hi[n].hi : hi[n].lo;
    const uint sv = h2(convert_half(d * convert_float((char)(((uint*)&sd)[q / 4] >> (8 * (q % 4))))));
    MULR(acc, an, ((uint8)(pairs_u(q6(L.x, H.x, u), sv), pairs_u(q6(L.y, H.y, u), sv), pairs_u(q6(L.z, H.z, u), sv),
        pairs_u(q6(L.w, H.w, u), sv))));
#endif
  }
  UNROLL for (int t = 0; t < TR; ++t)
    intel_sub_group_block_write((__local uint*)ms + (t * HC + c) * 64 + sg % 8 * 8,
        as_uint(xv[t] * hx_ri(sq, t, c, eps) * nwv / (1.0f + exp(-((float*)&acc)[t]))));
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < TR * 2) {  // (32 values of a row)
    const int t = sg / 2, b = sg % 2, e0 = gi * 64 + b * 32;
    float4 v = 0;
    UNROLL for (int i = 0; i < HC; ++i)
      v += as_float4(intel_sub_group_block_read4((__local const uint*)ms + (t * HC + i) * 64 + b * 32));
    intel_sub_group_block_write4((__global uint*)mixed + (size_t)t * E + e0, as_uint4(v));
    UNROLL for (int j = 0; j < QPS; ++j) {
      const float4 f = fabs(v);
      const float m = sub_group_reduce_max(fmax(fmax(f.x, f.y), fmax(f.z, f.w))), k = m > 0.0f ? 127.0f / m : 0.0f;
      const int4 o = convert_int4_rte(v * k);
      const int s0 = sub_group_reduce_add(o.x + o.y), s1 = sub_group_reduce_add(o.z + o.w);
      intel_sub_group_block_write_uc4(aq + j * (size_t)Q2_AQ + (size_t)t * E + e0, convert_uchar4(o & 255));
      if (lane == 0) {
        __global ushort* ab = absum + j * (size_t)Q2_AB + (size_t)(e0 / 16) * M + t;
        ab[0] = (ushort)(short)s0, ab[M] = (ushort)(short)s1;
        asc[j * (size_t)Q2_SC + (size_t)(e0 / 32) * M + t] = m * (1.0f / 127.0f);
      }
      v -= convert_float4(o) * (m * (1.0f / 127.0f));
    }
  } else if (gi == 0 && sg >= 32 - TR) {  // (a thread without them: the inject logits)
    const int t = sg - (32 - TR);
    const float v = hx_low(p, sq, t, LR / 8, eps);
    if (lane < HC) inj[t * DNR + LR + lane] = v;
  }
}
#endif

#ifdef HX_STAGET
// The turned rows as pairs of halves for a chunk's products: hc_stage.cl's values and places bit for bit. down: times
// the norm's weights nw [HC][E], grid (LR + 16, HC * E / 256); up: grid (HC * E). local (8, 1)
#define ST8(SCALE, V, NW) { \
    uint8 o; \
    UNROLL for (int i = 0; i < 4; ++i) { \
      const float4 f = (SCALE) * (V) * (NW); \
      ((uint2*)&o)[i] = as_uint2(convert_half4(f)); \
    } \
    WR8(at, o); \
  }
SG8
__kernel void hx_stage_down(__global const uint* w, __global const float* nw, __global uint* o8) {
  const int g = get_group_id(0), s = get_group_id(1);
  __global const uint* wp = w + ((size_t)g * KS + s) * 68 * 8;
  const uint4 sc = intel_sub_group_block_read4(wp);
  LOOP for (int q = 0; q < 16; ++q) {
    const uint sw = ((const uint*)&sc)[q / 4];
    const float sv = h2f(q / 2 & 1 ? sw >> 16 : sw);
    const uint4 r = intel_sub_group_block_read4(wp + 32 + q * 32);
    __global uint* at = o8 + (((size_t)s * 16 + q) * 2 * NGR + g) * 64;
    ST8(sv, convert_float4(as_char4(((const uint*)&r)[i])), vload4(i, nw + s * 256 + q * 16))
  }
}
SG8
__kernel void hx_stage_up(__global const uint* w, __global uint* o8) {
  const int g = get_group_id(0);
#ifdef HX_UPQ8
  __global const uint* wp = w + (size_t)g * 68 * 8;
  const uint4 sc = intel_sub_group_block_read4(wp);
#else
  __global const uint* wp = w + (size_t)g * 54 * 8;
  const uint4 sd = intel_sub_group_block_read4(wp + 384);
  const float d = h2f(intel_sub_group_block_read(wp + 416));
#endif
  LOOP for (int q = 0; q < LR / 16; ++q) {
    __global uint* at = o8 + (((size_t)(g / 16) * (LR / 16) + q) * 16 + g % 16) * 64;
#ifdef HX_UPQ8
    const uint sw = ((const uint*)&sc)[q / 4];
    const float sv = h2f(q / 2 & 1 ? sw >> 16 : sw);
    const uint4 r = intel_sub_group_block_read4(wp + 32 + q * 32);
    ST8(sv, convert_float4(as_char4(((const uint*)&r)[i])), 1.0f)
#else
    const int n = q / 8, u = q % 8 / 2, h = q % 2;
    const uint4 L = intel_sub_group_block_read4(wp + (n * 16 + (u & 1) * 8 + h * 4) * 8),
                H = intel_sub_group_block_read4(wp + (32 + n * 8 + h * 4) * 8);
    const float sv = d * convert_float((char)(((const uint*)&sd)[q / 4] >> (8 * (q % 4))));
    ST8(sv, (convert_float4(as_uchar4(q6(((const uint*)&L)[i], ((const uint*)&H)[i], u))) - 32.0f), 1.0f)
#endif
  }
}
#endif
