// The mixers of a prompt chunk in 16-bit floats on 8-lane XMX (Alchemist; the Arc 140T / 130T without -DSPLIT): what
// hc_xm.cl does on 16 lanes, with the same pieces in memory and the same steps (x, p, a, mixed, rinv, g: see there).
// Three things differ:
//  - DPAS sums halves in floats here, rounded to halves once, after the last one;
//  - half the register file: a thread has 32 tokens x 32 outputs (down), 32 x 16 (up), and a work-group of WR x 8
//    threads, 32 WR tokens, shares what it reads through local memory. WR 4: two groups fill a core of 64 threads, its
//    64 KB hold both;
//  - the rows are staged from the plain ones (Q8_0; Q6_K as Q8S or Q6S rows), which a pass of 1 - 8 rows goes on
//    reading as before: nothing is turned at load.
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
// aq, asc, absum as hc_xm.cl's hx_quant. grid (8 * E / 128, M / 8), local (8, 1)
SG8
__kernel void hx_quant(__global const uint* mixed, __global char* aq, __global float* asc, __global ushort* absum,
                           int M, int T) {
  const int c = get_group_id(0) * 128, t = get_group_id(1), lane = get_sub_group_local_id();
  uint8 x[8];
  UNROLL for (int j = 0; j < 8; ++j) x[j] = RD8(mixed + ((size_t)(t / 2) * KE + c / 16 + j) * 128 + (t & 1) * 64);
  UNROLL for (int i = 0; i < 8; ++i) {
    const int m = t * 8 + i;
    if (m >= M) break;
    ushort8 q;
    float4 s;
    int8 ab;
    UNROLL for (int b = 0; b < 4; ++b) {
      const half2 u = m < T ? as_half2(((const uint*)&x[2 * b])[i]) : (half2)(0.0h),
                  v = m < T ? as_half2(((const uint*)&x[2 * b + 1])[i]) : (half2)(0.0h);
      const half2 w = fmax(fabs(u), fabs(v));
      const float a = convert_float(sub_group_reduce_max(fmax(w.x, w.y))), r = a > 0.0f ? 127.0f / a : 0.0f;
      ((float*)&s)[b] = a * (1.0f / 127.0f);
      const char2 i0 = convert_char2_rte(convert_float2(u) * r), i1 = convert_char2_rte(convert_float2(v) * r);
      ((ushort*)&q)[2 * b] = as_ushort(i0), ((ushort*)&q)[2 * b + 1] = as_ushort(i1);
      ((int*)&ab)[2 * b] = sub_group_reduce_add((int)i0.x + i0.y);
      ((int*)&ab)[2 * b + 1] = sub_group_reduce_add((int)i1.x + i1.y);
    }
    intel_sub_group_block_write_us8((__global ushort*)(aq + (size_t)m * E + c), q);
    absum[(size_t)(c / 16 + lane) * M + m] = (ushort)(short)((const int*)&ab)[lane];
    if (lane < 4) asc[(size_t)(c / 32 + lane) * M + m] = ((const float*)&s)[lane];
  }
}
#endif

#ifdef HX_STAGET
// The projections' rows as pairs of halves for the products above, from the plain rows, lane l row 8 g + l: made for
// each chunk. The same values as hc_xm.cl's: b scale (half) times the norm's weight (half), or b (d sc as a half).
// down: Q8_0 (272 bytes for 256 values), grid (8 * 2 * NGR, HC * E / 256); up: -DUP_SB=320 (Q8S: 16 float scales, 256
// int8) or 224 (Q6S: ops_flashnext.cl), grid (HC * E, 1). local (8, 1)
inline half2 two(uint v, half s) { const char4 b = as_char4(v); return convert_half2(b.xy) * s; }
SG8
__kernel void hx_stage_down(__global const uchar* w, __global const float* nw, __global uint* o) {
  const int g = get_group_id(0), s = get_group_id(1), c = s / (E / 256), s0 = s % (E / 256);
  __global const uchar* r = w + ((size_t)(g * 8 + (int)get_sub_group_local_id()) * (HC * E / 256) + s) * 272;
  const ushort8 sc = vload8(0, (__global const ushort*)r);
  LOOP for (int q = 0; q < 16; ++q) {
    const uint4 v = vload4(1 + q, (__global const uint*)r);
    const half16 n = convert_half16(vload16(0, nw + s * 256 + q * 16));
    const half d = as_half(((const ushort*)&sc)[q / 2]);
    uint8 p;
    UNROLL for (int j = 0; j < 8; ++j) ((uint*)&p)[j] = as_uint(two(((const uint*)&v)[j / 2] >> (16 * (j & 1)), d)
        * (half2)(((const half*)&n)[2 * j], ((const half*)&n)[2 * j + 1]));
    WR8(o + (((size_t)c * KE + s0 * 16 + q) * 2 * NGR + g) * 64, p);
  }
}
SG8
__kernel void hx_stage_up(__global const uchar* w, __global uint* o) {
  const int g = get_group_id(0);  // (8 rows: of stream g / (E / 8), panel g % 16 of 128 values)
  __global const uchar* r = w + (size_t)(g * 8 + (int)get_sub_group_local_id()) * UP_SB;
  LOOP for (int q = 0; q < 16; ++q) {
    uint4 v;
#if UP_SB == 224
    const half d = convert_half(*(__global const float*)r * (float)((__global const char*)r)[16 + q]);
    const uint3 b = vload3(0, (__global const uint*)(r + 32 + 12 * q));
    UNROLL for (int h = 0; h < 4; ++h) {
      const uint lo = (h < 2 ? b.x : b.y) >> (4 * (h & 1)) & 0x0F0F0F0Fu, hi = b.z >> (2 * h) & 0x03030303u;
      ((uint*)&v)[h] = ((lo | hi << 4) + 0x60606060u) ^ 0x80808080u;  // (- 32 in each byte)
    }
#else
    const half d = convert_half(((__global const float*)r)[q]);
    v = vload4(4 + q, (__global const uint*)r);
#endif
    uint8 p;
    UNROLL for (int j = 0; j < 8; ++j) ((uint*)&p)[j] = as_uint(two(((const uint*)&v)[j / 2] >> (16 * (j & 1)), d));
    WR8(o + (((size_t)(g / 16) * (LR / 16) + q) * 16 + g % 16) * 64, p);
  }
}
#endif
