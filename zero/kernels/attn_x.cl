// attn_q8's integer sums on XMX (QUEUE F33.2, ARC_ATTN_XMX=1; zero/xe2/engine_xe2.h): placed in front of the ops
// kernel parts when attn_q8 is built with -DATTN_XMX (a kernel file of its own: discrete-card code). Discrete Xe2 /
// Xe3 cards, 16-lane DPAS; -DATTN_XMX_EMU emulates it with shuffles (tests on GPUs and CPUs without XMX).
//
// attn_q8's two integer dot products per 16-key tile become DPAS (k = 32 int8 values, M = 4 rows = up to 4 q heads of
// the sub-group, N = 16 lanes):
//   scores: acc[head][key] = q . k over the head dims        (A: q, 2 dims a lane; B: a key's 32 dims, lane = key)
//   P.V:    acc[head][dim] = P . V over the tile's 16 keys    (A: P as u8, keys 16..31 zero; B: Vt as attn_q8 holds it,
//                                                              lane = dim)
// DPAS sums integers exactly, as DP4a does, and every float operation around them is attn_q8's in the same order:
// the results are bit-identical to attn_q8 (HS <= 4). P quantized to 0..255 (u8), attn_q8's default (not -DP7).
// Scales: one per row (SB = 1), or one per 64-dim block (SB = KC = HD / 64, Qwen4's int8 KV in precise mode,
// 2026-12-23): a block's two 32-dim DPAS sums its integer score, multiplied as attn_q8 does by its K scale, and P is
// packed per block against its V scale, as PV_TILE's SB > 1 form. Before, that KV form's prompt attention ran on DP4a
// on every 16-lane card (#124)

// (this file comes before ops_attn.cl, whose default head size is not defined yet here: a build without -DHD (Qwen4)
//  read HD as 0 below, so SB = 4 failed the check and the XMX form never built)
#ifndef HD
#define HD 256
#endif
#if (SB != 1 && SB != HD / 64) || HS > 4
#error "attn_x: one scale per row (SB = 1) or per 64-dim block (SB = HD / 64), at most 4 q heads per sub-group"
#endif

// (one DPAS 4 x 16 x 32, int8 / u8 x int8, and its emulation with -DATTN_XMX_EMU: tile.h.cl's tile_i8_r4 /
//  tile_u8_r4, kernels/gemm/tile.h.cl, put in front of this file)

// q as the scores' A operand, once per work-item: qa[kb] row r = head r's dims 32 kb + 2 lane, + 1 (from qw[r][kb / 2],
// whose lane w holds dims 64 c + 4w .. 4w + 3); rows past HS zero
#define QK_PREP_X                                                                       \
  short4 qa[HD / 32];                                                                   \
  _Pragma("unroll") for (int kb = 0; kb < HD / 32; ++kb) {                              \
    short v_[4];                                                                        \
    _Pragma("unroll") for (int r = 0; r < 4; ++r) {                                     \
      const uint w_ = intel_sub_group_shuffle(qw[r < HS ? r : 0][kb / 2], (kb & 1) * 8 + lane / 2); \
      v_[r] = r < HS ? (short)(w_ >> (16 * (lane & 1))) : (short)0;                     \
    }                                                                                   \
    qa[kb] = (short4)(v_[0], v_[1], v_[2], v_[3]);                                      \
  }

// QK_TILE's scores (lane = key): the K words of chunk c, word w through KW_EXPR as attn_q8 reads them. 32 dims kb
// into acc_ (QK_KB_X); SB = 1: the row's sum, one scale; SB > 1: each 64-dim chunk's sum, its scale, fma'd in order
#define QK_KB_X(KW_EXPR, kb)                                                            \
  {                                                                                     \
    const int c = (kb) / 2;                                                             \
    uint k8_[8];                                                                        \
    _Pragma("unroll") for (int ww = 0; ww < 8; ++ww) {                                  \
      const int w = ((kb) & 1) * 8 + ww;                                                \
      k8_[ww] = KW_EXPR;                                                                \
    }                                                                                   \
    acc_ = tile_i8_r4(qa[kb], as_int8((uint8)(k8_[0], k8_[1], k8_[2], k8_[3], k8_[4], k8_[5], k8_[6], k8_[7])), acc_); \
  }
#if SB == 1
#define QK_TILE_X(KW_EXPR, sob)                                                         \
  {                                                                                     \
    int4 acc_ = (int4)0;                                                                \
    _Pragma("unroll") for (int kb = 0; kb < HD / 32; ++kb) QK_KB_X(KW_EXPR, kb)         \
    const float ks = ksc[sob];                                                          \
    const int ai_[4] = {acc_.x, acc_.y, acc_.z, acc_.w};                                \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = (float)ai_[r] * qs[r][0] * ks; \
  }
#else
#define QK_TILE_X(KW_EXPR, sob)                                                         \
  _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = 0.0f;                        \
  _Pragma("unroll") for (int cc = 0; cc < KC; ++cc) {                                   \
    int4 acc_ = (int4)0;                                                                \
    QK_KB_X(KW_EXPR, 2 * cc)                                                            \
    QK_KB_X(KW_EXPR, 2 * cc + 1)                                                        \
    const float ks = ksc[(sob) + cc * 16];                                              \
    const int ai_[4] = {acc_.x, acc_.y, acc_.z, acc_.w};                                \
    _Pragma("unroll") for (int r = 0; r < HS; ++r) sacc[r] = fma((float)ai_[r], qs[r][cc] * ks, sacc[r]); \
  }
#endif

// PV_TILE's update (lane = dim): P packed by PV_PACK (pw[r] word w = keys 4w..4w+3, the same in every lane), as the A
// operand (lane l < 8: keys 2l, 2l + 1; lanes 8..15: keys 16..31, zero), dotted with the tile's V words: dims 16 i of
// i0 <= i < i1 (SB > 1: P packed again per 64-dim block c, its dims 4c..4c + 3)
#define PV_DIMS_X(vt, c, valid, sob, i0, i1)                                            \
  {                                                                                     \
    PV_PACK(c, valid, sob)                                                              \
    ushort4 pa_;                                                                        \
    {                                                                                   \
      ushort v_[4];                                                                     \
      _Pragma("unroll") for (int r = 0; r < 4; ++r) {                                   \
        const uint4 pr_ = pw[r < HS ? r : 0];                                           \
        const int q_ = (lane >> 1) & 3;                                                 \
        const uint ws_ = q_ == 0 ? pr_.x : q_ == 1 ? pr_.y : q_ == 2 ? pr_.z : pr_.w;   \
        v_[r] = r < HS && lane < 8 ? (ushort)(ws_ >> (16 * (lane & 1))) : (ushort)0;    \
      }                                                                                 \
      pa_ = (ushort4)(v_[0], v_[1], v_[2], v_[3]);                                      \
    }                                                                                   \
    _Pragma("unroll") for (int i = (i0); i < (i1); ++i) {                               \
      const uint4 v = vt[16 * (i) + lane];                                              \
      const int4 a_ = tile_u8_r4(pa_, as_int8((uint8)(v.x, v.y, v.z, v.w, 0u, 0u, 0u, 0u)), (int4)0); \
      const int ai_[4] = {a_.x, a_.y, a_.z, a_.w};                                      \
      _Pragma("unroll") for (int r = 0; r < HS; ++r) o[r][i] = fma((float)ai_[r], ps[r], o[r][i]); \
    }                                                                                   \
  }
#if SB == 1
#define PV_TILE_X(vt, sob, valid) PV_DIMS_X(vt, 0, valid, sob, 0, DPL)
#else
#define PV_TILE_X(vt, sob, valid) \
  _Pragma("unroll") for (int c = 0; c < KC; ++c) PV_DIMS_X(vt, c, valid, sob, 4 * c, 4 * c + 4)
#endif
