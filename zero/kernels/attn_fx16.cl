// attn_fx16: a prompt chunk's attention over f16 K / V rows as flash attention on XMX: 8 query tokens a sub-group (the
// DPAS rows), f16 operands, f32 sums. attn_fa (kernels/ops_attn.cl -DFA_QSA) and attn_fa_g / attn_fa_gh
// (kernels/ops_attn_g.cl) compute the same in f32 FMAs.
//
//   scores  S[8 tokens][16 keys]  += Q[8][16 dims] . K[16 dims][16 keys]   K straight from the cache rows as B operand
//   P . V   O[8 tokens][dims]     += P[8][16 keys] . V[16 keys][dims]      P in f16 (lane = key), V from block reads
//
// Which keys a row sees:
//   default      QSA's selected blocks (Qwen4 / Flash Next's precise mode, ARC_QSA_FX16; engine_qwen.h
//                qsa_float_attention): key <= its position and (in the row's own tail block or its selected-block bit
//                set), as attn_fa's; a 16-key tile no row selects is skipped (no K / V read)
//   -DF16_WIN    the float attention's layers (ARC_FA_XMX; zero/gemm/float_attn.h): the last `win` keys (0: all), key
//                p in row p % cap (cap a multiple of 16: the context, or a ring of the window and a chunk)
//
// Precision (QSA, the laptop's emulation of exactly these roundings, q and P to f16 inside attn_fa: KL against f32 over
// 480 tokens 0.00232 -> 0.00381 prose, 0.00121 -> 0.00130 code; int8 attn_q8 0.0114 / 0.0106, docs/before-after.md).
// The scores in the log2 domain (log2(e) applied to the f32 sums), exp2; the online softmax without a branch on "the
// max grew", as attn_fx.
// -D: HD (a multiple of 64, up to 512), HPG (q heads per KV head), NT (token groups of 8 per work-group), NH (q heads
// per work-group, divides HPG); LN (16, or 8: the lanes of the GPU's DPAS); OP (sub-groups that share a token group:
// each scores its own of OP blocks for all of them, through local memory, and sums P . V for HD / OP dims. The sums
// take 32 x HD / OP bytes of registers of the 16 KB (16 lanes) or 8 KB (8 lanes) there are); VW (1, 2, 4 or 8: the
// groups of LN dims one read of a V row takes. At 1, the form measured on two Pro B60s on 2026-12-08, a 16-key block of
// 256 dims took 256 reads of 32 bytes, and the kernel was slower than attn_fa).
// -DATTN_XMX_EMU: the DPAS emulated (tile.h.cl TILE_EMU), for GPUs without XMX (correctness only).
// grid (ceil(M / (8 NT)) * LN NT NH OP, nkv * HPG / NH), local (LN NT NH OP, 1).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef LN
#define LN 16
#endif
#ifndef OP
#define OP 1
#endif
#ifndef VW
#define VW 1
#endif
#define F16_RT 8
#define F16_SK (16 / LN)      // keys a lane holds of a 16-key block
#define F16_KB (HD / 16)      // 16-dim slices of a row (the scores' DPAS depth)
#define F16_PD (HD / OP)      // output dims a sub-group sums
#define F16_DG (F16_PD / LN)  // LN-dim groups of them (P . V: DPAS columns)
#if HD % 64 || HD > 512 || HPG % NH || (LN != 16 && LN != 8) || HD % (OP * 16)
#error "attn_fx16: HD a multiple of 64 up to 512, NH dividing HPG, LN 16 or 8, OP dividing HD / 16"
#endif
#if VW != 1 && VW != 2 && VW != 4 && VW != 8 || HD / OP / LN % VW
#error "attn_fx16: VW 1, 2, 4 or 8, dividing HD / OP / LN"
#endif
// VW groups of LN dims of a V row, as uints
#if VW == 1
#define F16_VREAD(p) convert_uint(intel_sub_group_block_read_us(p))
#define F16_VT uint
#elif VW == 2
#define F16_VREAD(p) convert_uint2(intel_sub_group_block_read_us2(p))
#define F16_VT uint2
#elif VW == 4
#define F16_VREAD(p) convert_uint4(intel_sub_group_block_read_us4(p))
#define F16_VT uint4
#else
#define F16_VREAD(p) convert_uint8(intel_sub_group_block_read_us8(p))
#define F16_VT uint8
#endif

// The A operand of 8 rows x 16 values. 16 lanes: lane l holds value l of each row; 8 lanes: values 2l, 2l + 1
#if LN == 16
typedef short8 f16_a;
#define F16_MAD tile_f16_r8
#define F16_A(x) as_short8(convert_half8_rte((x)[0]))
#define F16_MAX8 tile_rmax8
#define F16_SUM8 tile_rsum8
#else
typedef int8 f16_a;
#define F16_MAD tile_f16_sg8
#define F16_A(x) f16_pairs((x)[0], (x)[1])
#define F16_MAX8 f16_max8
#define F16_SUM8 f16_sum8
inline int8 f16_pairs(float8 a, float8 b) {
  return as_int8(convert_uint8(as_ushort8(convert_half8_rte(a))) |
                 convert_uint8(as_ushort8(convert_half8_rte(b))) << 16);
}
inline float8 f16_max8(float8 v) {
  return (float8)(sub_group_reduce_max(v.s0), sub_group_reduce_max(v.s1), sub_group_reduce_max(v.s2),
                  sub_group_reduce_max(v.s3), sub_group_reduce_max(v.s4), sub_group_reduce_max(v.s5),
                  sub_group_reduce_max(v.s6), sub_group_reduce_max(v.s7));
}
inline float8 f16_sum8(float8 v) {
  return (float8)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1), sub_group_reduce_add(v.s2),
                  sub_group_reduce_add(v.s3), sub_group_reduce_add(v.s4), sub_group_reduce_add(v.s5),
                  sub_group_reduce_add(v.s6), sub_group_reduce_add(v.s7));
}
#endif

__attribute__((intel_reqd_sub_group_size(LN)))
__kernel void attn_fx16(__global const float* q, __global const half* kc, __global const half* vc, int cap, int nh,
                        int pos0, int M_valid, __global float* out,
#ifdef F16_WIN
                        int win
#else
                        __global const uint* qmask, int qmw, int qr
#endif
                        ) {
  const int lid = get_local_id(0), sg = lid / LN, lane = lid % LN;
  const int part = sg % OP, grp = sg / OP, tg = grp % NT, hh = grp / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);  // (the latest tokens, the most keys, first)
  const int g = (int)get_group_id(1) / (HPG / NH), h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh;
  const int m0 = (wt * NT + tg) * F16_RT;
#if OP == 1
  if (m0 >= M_valid) return;
#endif
  const int nrow = clamp(M_valid - m0, 0, F16_RT);  // (OP > 1: a token group past the last row keeps the barriers)
  const int pfirst = pos0 + m0, plast = pfirst + nrow - 1;
#ifdef F16_WIN
  const int kmin = win > 0 ? max(0, pfirst - win + 1) : 0;  // (the first key any of the rows sees)
#else
  const int kmin = 0;
#endif
  __global const half* kbase = kc + (size_t)g * cap * HD;
  __global const half* vbase = vc + (size_t)g * cap * HD;

  // q as the scores' A operand, 16 dims a slice, in f16 (rows past M_valid zero); kept in local memory (the output's
  // 128 registers and q's 64 spilled on the B-series at 256 registers)
  __local f16_a qsl[NT * NH][F16_KB][LN];
  __local f16_a (*qa)[LN] = qsl[grp];
  {
    __global const float* qrow = q + ((size_t)m0 * nh + h) * HD + F16_SK * lane;
    const size_t qs = (size_t)nh * HD;
#pragma unroll
    for (int kb = part; kb < F16_KB; kb += OP) {
      float8 x[F16_SK];
#pragma unroll
      for (int e = 0; e < F16_SK; ++e) {
        const int d = kb * 16 + e;
        x[e].s0 = 0 < nrow ? qrow[d] : 0.0f;
        x[e].s1 = 1 < nrow ? qrow[qs + d] : 0.0f;
        x[e].s2 = 2 < nrow ? qrow[2 * qs + d] : 0.0f;
        x[e].s3 = 3 < nrow ? qrow[3 * qs + d] : 0.0f;
        x[e].s4 = 4 < nrow ? qrow[4 * qs + d] : 0.0f;
        x[e].s5 = 5 < nrow ? qrow[5 * qs + d] : 0.0f;
        x[e].s6 = 6 < nrow ? qrow[6 * qs + d] : 0.0f;
        x[e].s7 = 7 < nrow ? qrow[7 * qs + d] : 0.0f;
      }
      qa[kb][lane] = F16_A(x);  // (OP 1: each lane reads back only its own, no barrier)
    }
  }
#if OP > 1
  barrier(CLK_LOCAL_MEM_FENCE);
  // the scores of a step's OP blocks, two steps' worth in turns: one barrier a step is enough, as a sub-group ahead
  // writes the other half while the rest still read this one
  __local float8 ssl[2][NT * NH][OP][16];
#endif

  float8 o[F16_DG];
#pragma unroll
  for (int i = 0; i < F16_DG; ++i) o[i] = (float8)0.0f;
  float8 mx = (float8)(-INFINITY), lp = (float8)0.0f;
#if OP == 1
  const int bfirst = kmin / 16, blast = plast / 16;
#else  // (every sub-group of the work-group takes the same steps: its first row's first key to its last row's)
#ifdef F16_WIN
  const int bfirst = win > 0 ? max(0, pos0 + wt * NT * F16_RT - win + 1) / 16 : 0;
#else
  const int bfirst = 0;
#endif
  const int blast = (pos0 + min((wt + 1) * NT * F16_RT, M_valid) - 1) / 16;
#endif

  for (int bs = bfirst; bs <= blast; bs += OP) {
    float8 s[F16_SK];
    const int bk = bs + part;  // (the block this sub-group scores)
    if (OP == 1 || bk <= blast) {
      // which rows see this lane's keys
      int8 sel[F16_SK];
      int seen = 0;
#pragma unroll
      for (int e = 0; e < F16_SK; ++e) {
        const int key = 16 * bk + F16_SK * lane + e;
        int sl[F16_RT];
#pragma unroll
        for (int r = 0; r < F16_RT; ++r) {
          const int pr = pfirst + r;
          bool ok = r < nrow && key <= pr;
#ifdef F16_WIN
          ok = ok && (win <= 0 || key > pr - win);
#else
          if (ok && qmw && key < (pr + 1) / qr * qr)
            ok = (qmask[(size_t)(m0 + r) * qmw + (key / qr) / 32] >> ((key / qr) & 31)) & 1u;
#endif
          sl[r] = ok ? -1 : 0;
        }
        sel[e] = (int8)(sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]);
        seen |= any(sel[e]);
      }
#ifdef F16_WIN
      const bool some = nrow > 0 && 16 * bk <= plast && 16 * bk + 15 >= kmin;
#else
      const bool some = sub_group_any(seen);
#if OP == 1
      if (!some) continue;  // (no row selects this tile: its K / V are not read)
#endif
#endif
      // scores: lane = keys, their K rows' 16-dim slices as the B operand
      const int slot0 = (16 * bk) % cap;
#pragma unroll
      for (int e = 0; e < F16_SK; ++e) {
        s[e] = (float8)(-INFINITY);
        if (!some) continue;
        // (a key no row sees at the chunk's ends reads the nearest one's row, which is written and inside the buffer
        //  whatever cap is; its score is masked below)
        const int key = clamp(16 * bk + F16_SK * lane + e, kmin, plast);
        __global const uint* krow = (__global const uint*)(kbase + (size_t)(slot0 + (key - 16 * bk)) * HD);
        float8 x = (float8)0.0f;
#pragma unroll
        for (int kb = 0; kb < F16_KB; ++kb) x = F16_MAD(qa[kb][lane], as_int8(vload8(0, krow + kb * 8)), x);
        s[e] = select((float8)(-INFINITY), x * M_LOG2E_F, sel[e]);
      }
#if OP > 1
#pragma unroll
      for (int e = 0; e < F16_SK; ++e) ssl[(bs - bfirst) / OP & 1][grp][part][F16_SK * lane + e] = s[e];
#endif
    }
#if OP > 1
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    for (int j = 0; j < OP; ++j) {
      const int b = bs + j;
#if OP > 1
      if (b > blast) break;
      int seen = 0;
#pragma unroll
      for (int e = 0; e < F16_SK; ++e) {
        s[e] = ssl[(bs - bfirst) / OP & 1][grp][j][F16_SK * lane + e];
        seen |= any(isgreater(s[e], (float8)(-INFINITY)));
      }
      if (!sub_group_any(seen)) continue;
#endif
      // online softmax step per row (attn_fx's: the rescale folded into the P . V update)
#if F16_SK == 1
      const float8 tm = F16_MAX8(s[0]);
#else
      const float8 tm = F16_MAX8(fmax(s[0], s[1]));
#endif
      const int8 grew = isgreater(tm, mx);
      const float8 mn = fmax(mx, tm);
      const float8 corr = select((float8)1.0f, exp2(mx - mn), grew);  // (mx = -inf: 0)
      lp *= corr;
      mx = mn;
      const float8 ms = select(mx, (float8)0.0f, isinf(mx));  // (a row that saw no key yet)
      float8 p[F16_SK];
#pragma unroll
      for (int e = 0; e < F16_SK; ++e) {
        p[e] = exp2(s[e] - ms);
        lp += p[e];
      }
      const f16_a pa = F16_A(p);  // P as the A operand

      // P . V per group i of LN dims: for key k a block read gives lane n the dim LN i + n; keys paired into the B
      // operand. Keys no row sees at the ends are not read (zero): their rows may hold anything (in a DPAS 0 x NaN is
      // NaN) or lie past the buffer's end. The condition is the same for the whole sub-group
      __global const ushort* vblk =
          (__global const ushort*)(vbase + (size_t)((16 * b) % cap) * HD) + part * F16_PD;
      const int vlo = kmin - 16 * b, vhi = plast - 16 * b;
#pragma unroll
      for (int i = 0; i < F16_DG; i += VW) {
        union {
          F16_VT v;
          uint u[VW];
        } vb[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int k0 = 2 * k, k1 = 2 * k + 1;
          const F16_VT lo = k0 >= vlo && k0 <= vhi ? F16_VREAD(vblk + k0 * HD + LN * i) : (F16_VT)0u;
          const F16_VT hi = k1 >= vlo && k1 <= vhi ? F16_VREAD(vblk + k1 * HD + LN * i) : (F16_VT)0u;
          vb[k].v = lo | hi << 16;
        }
#pragma unroll
        for (int w = 0; w < VW; ++w) {
          const uint8 b8 = (uint8)(vb[0].u[w], vb[1].u[w], vb[2].u[w], vb[3].u[w], vb[4].u[w], vb[5].u[w],
                                   vb[6].u[w], vb[7].u[w]);
          o[i + w] = F16_MAD(pa, as_int8(b8), o[i + w] * corr);
        }
      }
    }
  }

  const float8 L = F16_SUM8(lp);
  const float8 inv = select((float8)0.0f, (float8)1.0f / L, isgreater(L, (float8)0.0f));  // (a row that saw no key: 0)
#define F16_WR(r, c)                                                                    \
  if (r < nrow) {                                                                       \
    __global float* dst = out + ((size_t)(m0 + r) * nh + h) * HD + part * F16_PD + lane; \
    _Pragma("unroll") for (int i = 0; i < F16_DG; ++i) dst[LN * i] = o[i].c * inv.c;   \
  }
  F16_WR(0, s0) F16_WR(1, s1) F16_WR(2, s2) F16_WR(3, s3) F16_WR(4, s4) F16_WR(5, s5) F16_WR(6, s6) F16_WR(7, s7)
#undef F16_WR
}
