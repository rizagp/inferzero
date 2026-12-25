// H8 (QUEUE 31.12): the prompt GEMM's weights and activations rotated by a normalized Walsh-Hadamard transform in
// blocks of HB values along K (the same rotation on both sides: (Hx).(Hw) = x.w), then rounded to int8 with one scale
// per column and per token (H8R, gemm.cl QTYPE 111), or with -DH8_SB one per 256-superblock (QTYPE 110). The GEMM then
// runs pure int8 dot products, over the row or over each superblock, instead of rescaling every 16 or 32 values (the
// scale epilogue: GEMM 9.7 -> 11.0 TOPS on the 125H without it; on a B60 the DPAS accumulates 256 values at
// a time). The rotation spreads the activations' outliers: plain per-row int8 had a 27B KL of 0.038 against f32,
// rotated in blocks of 1024 0.00057 (tools/ref_forward REF_HAD, 2026-11-03). Built with
// -DHB=<256 | 512 | 1024> (a power of two dividing K) and, for the weights, -DSRC=<the layout they were decoded into:
// 8 = Q8_0 repacked, 100..103 = W8>.
// (rot.cl's helpers come first, put in front by the engine since 2026-11-17: a runz / serverz older than these kernels
//  compiles this file alone, which said "use of undeclared identifier 'rot_pack'" (MaineTim, issue #19))
#ifndef ROT_NV
#error "h8.cl needs rot.cl in front of it: bin/runz and bin/serverz are older than zero/kernels; rebuild both"
#endif
//
// Layouts (gemm.cl): per 16-column group g and superblock s, value e (0..255) of column l is byte e % 4 of uint
// ((g * nsb + s) * 64 + e / 4) * 16 + l of wq; the W8 header is HDR uints per lane (word k of lane l at
// ((g * nsb + s) * HDR + k) * 16 + l): Q8_0 8 per-32 float scales; W8 d, dmin, 4 words of int8 scales (per 16, or per
// 32 in bytes 0 and 2 of a word), 4 words of uint8 mins (per 16). H8: the same values layout, one float per
// superblock and lane (header HDR 1).
#define SG 16
#ifndef HB
#error "HB: the rotation block (256, 512 or 1024)"
#endif

// ---- H8R (gemm.cl QTYPE 111): one int8 scale per weight column and one per token, the rotation in registers
// (rot.cl, put in front of this file by the engine). One sub-group rotates one block of HB values of one column or one
// token, ROT_NV per lane, with no barrier between stages.
//   weights: a work-group of 16 sub-groups = 16 columns x one block; lane l holds the block's values 4 WPL l ..
//            4 WPL l + ROT_NV - 1 (contiguous). h8r_colmax finds each column's largest rotated value over all its blocks
//            once per weight, then h8r_weights (or decode.cl h8r_decode straight from the raw rows) writes the int8
//            values at that scale, in place.
//   activations: h8r_act, one sub-group per block of a token's row; lane l holds values 64 r + 4 l + b (b < 4), the
//            order block reads give. The token's scale is its largest rotated value over all blocks.
// The two hold a block in different orders; each value keeps its own index, so both compute the same transform.
// -DH8_SB (ARC_H8_SB=1, gemm::ModeForm::h8_sb): a scale for every 256 values on both sides, the superblock's largest
// rotated value: no pass over the row first (no h8r_colmax, no local memory in h8r_act).
#if defined(H8_SB) && (defined(WRES) || defined(Q2) || defined(XW_PACKW_OUT) || defined(XW_PACKA_OUT))
#error "H8_SB: the plain order, one plane"
#endif
#define WPL (HB / 64)    // int8x4 words per lane (weights)
#define TP (HB / 4 + 1)  // a column's words in local memory, one word apart from the next column's (no bank clash)

#ifdef SRC
// The work-group's region of the values: its 16 columns x one block, 4 HB uints from the first (a block starts at a
// superblock). Word w of the block of column colm is uint 16 w + colm of the region, in the plain order; gemm_xw8's
// packed order (XW_PACKW_OUT) keeps each 16 words of the 16 columns in their 256 uints, so the same region.
inline size_t h8r_region(int K) { return (size_t)get_group_id(0) * 4 * K + (size_t)get_group_id(1) * (4 * HB); }

// the region into tw, one column after the other (a sub-group then reads its own column's words). Lane lid of the
// work-group takes uints lid, lid + 256, ...: words lid / 16 + 16 i of column lid % 16, every load a whole 1 KB row
inline void h8r_stage(__global const uint* restrict wq, int K, __local uint* tw) {
  const int lid = get_local_id(0), colm = lid % SG, w0 = lid / SG;
  __global const uint* restrict wr = wq + h8r_region(K);
#pragma unroll
  for (int i = 0; i < WPL; ++i) tw[colm * TP + w0 + SG * i] = wr[256 * i + lid];
  barrier(CLK_LOCAL_MEM_FENCE);
}

// this lane's ROT_NV values of its column as floats (the W8 / Q8_0 header's scales and mins applied, then the signs),
// rotated
inline void h8r_column(__global const uint* restrict wh, int K, __local const uint* tw, float* v) {
  const int c = get_sub_group_id(), l = get_sub_group_local_id();
  const int g = get_group_id(0), blk = get_group_id(1), nsb = K / 256;
  const int e0 = blk * HB + 4 * WPL * l;   // (the lane's first value in the row)
  const int s = e0 / 256, es = e0 % 256;    // (its superblock, and where in it)
#if SRC == 8
  __global const uint* hp = wh + ((size_t)g * nsb + s) * (8 * SG);
#else
  __global const uint* hp = wh + ((size_t)g * nsb + s) * (10 * SG);
  const float d = as_float(hp[c]), dmin = as_float(hp[SG + c]);
  const int b0 = es / 16;                   // (the lane's 16-blocks share one word of scales and one of mins)
  const uint hs = hp[(2 + b0 / 4) * SG + c];
#if SRC >= 102
  const uint hm = hp[(6 + b0 / 4) * SG + c];
#endif
#endif
#pragma unroll
  for (int i = 0; i < WPL; ++i) {
    const uint word = tw[c * TP + WPL * l + i];
#if SRC == 8
    const float dq = as_float(hp[((es + 4 * i) / 32) * SG + c]), off = 0.0f;
#else
    const int b16 = b0 + i / 4;
#if SRC & 1
    const int sc = (int)(char)(hs >> ((b16 & 2) ? 16 : 0));  // (per-32 scales: bytes 0 and 2 of the word)
#else
    const int sc = (int)(char)(hs >> (8 * (b16 & 3)));
#endif
#if SRC >= 102
    const float mn = (float)((hm >> (8 * (b16 & 3))) & 0xFF);
#else
    const float mn = 0.0f;
#endif
    const float dq = d * (float)sc, off = dmin * mn;
#endif
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float q = (float)(char)(word >> (8 * b));
#if SRC == 8
      const float x = dq * q;
#else
      const float x = dq * q - off;
#endif
      v[4 * i + b] = x;
    }
  }
  rot_signs(v);
  rot_block(v);
}

// grid (N / 16 * 256, K / HB), local (256, 1). col: N uints, zero before the first block; the largest scale wins
// (positive floats order as their bits)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void h8r_colmax(__global const uint* restrict wq, __global const uint* restrict wh,
                         __global uint* restrict col, int K) {
  __local uint tw[SG * TP];
  float v[ROT_NV];
  h8r_stage(wq, K, tw);
  h8r_column(wh, K, tw, v);
  const float amax = sub_group_reduce_max(rot_amax(v));
  if (get_sub_group_local_id() == 0)
    atomic_max((volatile __global uint*)(col + get_group_id(0) * SG + get_sub_group_id()), as_uint(rot_scale(amax)));
}

// the same grid: the weight rotated and rounded at its column scales, written back over the words it read
// (-DH8_SB: at its superblocks' scales, written to col as gemm.cl's header of one float: superblock s of column c of
//  group g at (g * K / 256 + s) * 16 + c)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void h8r_weights(__global uint* wq, __global const uint* restrict wh,
#ifdef H8_SB
                          __global float* restrict col,
#else
                          __global const float* restrict col,
#endif
                          int K
#ifdef WRES  // (as h8r_decode's)
                          , __global uint* wq2
#endif
                          ) {
  __local uint tw[SG * TP];
  __local uint tq[SG * TP];
#ifdef WRES
  __local uint tq2[SG * TP];
#endif
  float v[ROT_NV];
  h8r_stage(wq, K, tw);
  h8r_column(wh, K, tw, v);
  const int c = get_sub_group_id(), l = get_sub_group_local_id();
#ifdef H8_SB
  const float am = rot_sb_amax(v), iv = am > 0.0f ? 127.0f / am : 0.0f;
  if (l % ROT_SBL == 0)
    col[((size_t)get_group_id(0) * (K / 256) + get_group_id(1) * (HB / 256) + l / ROT_SBL) * SG + c] = rot_scale(am);
#else
  const float cs = col[get_group_id(0) * SG + c];
  const float iv = cs > 0.0f ? 1.0f / (cs * sqrt((float)HB)) : 0.0f;
#endif
#pragma unroll
  for (int i = 0; i < WPL; ++i) tq[c * TP + WPL * l + i] = rot_pack(v + 4 * i, iv);
#ifdef WRES
#pragma unroll
  for (int i = 0; i < WPL; ++i) tq2[c * TP + WPL * l + i] = rot_pack_res(v + 4 * i, iv);
  if (get_group_id(1) == 0 && l == 0)
    ((__global float*)(wq2 + get_num_groups(0) * 4 * K))[get_group_id(0) * SG + c] = cs / 254.0f;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  // (lane lid writes words lid / 16 + 16 i of column lid % 16, as h8r_stage read them)
  const int lid = get_local_id(0), colm = lid % SG, w0 = lid / SG;
#ifdef XW_PACKW_OUT
  // (gemm_xw8 -DXW_PACKW's order, engine_xw.h ARC_GEMM_XW_PACK: in each 64-value chunk's 256 uints, word j (0..15) of
  //  column colm at ((j / 8) * 2 + colm / 8) * 64 + (j % 8) * 8 + colm % 8 instead of 16 j + colm)
  const int o = ((w0 / 8) * 2 + colm / 8) * 64 + (w0 % 8) * 8 + colm % 8;
#else
  const int o = lid;
#endif
  __global uint* wr = wq + h8r_region(K);
#pragma unroll
  for (int i = 0; i < WPL; ++i) wr[256 * i + o] = tq[colm * TP + w0 + SG * i];
#ifdef WRES
#pragma unroll
  for (int i = 0; i < WPL; ++i) wq2[h8r_region(K) + 256 * i + o] = tq2[colm * TP + w0 + SG * i];
#endif
}
#else
// A token's row: its blocks, one sub-group each, into int8 at the token's one scale (asch[M]). The source: the f32
// copy at byte H8F of aq (-DH8F, the values before their first rounding: ops.cl quant_store16), or the int8 rows aq
// with their scales asc (per 32 values with act32, [K / 32][M], else per 256, [K / 256][M]).
// grid (16 * K / HB * M), local (16 * K / HB)
__attribute__((intel_reqd_sub_group_size(SG)))
// -DQ2 (ARC_H8_Q2=1, 2026-11-21, opt-in; QUEUE "H8's flips", step 1): a second int8 plane of what the first leaves
// out, r = v - q * amax / 127, with a per-token scale of its own (the token's largest |r|), the same layout and
// rounding; aqh2 / asch2. The GEMM runs a second time on it and adds (engine_h8.h h8_matmul), so a value is carried in
// ~15 bits instead of 8 (as precise mode's quant_act32_q2 for the plain path)
__kernel void h8r_act(__global const uint* restrict aq, __global const float* restrict asc, int act32,
                      __global uint* restrict aqh, __global float* restrict asch, int M, int K
#ifdef Q2
                      , __global uint* restrict aqh2, __global float* restrict asch2
#endif
                      ) {
#ifdef H8_SB  // (the blocks apart: any whole number of them a work-group)
  const int gid = get_global_id(0) / SG, m = gid / (K / HB), bk = gid % (K / HB);
#else
  __local float red[32];
  const int m = get_group_id(0), bk = get_sub_group_id();
#endif
  const uint l = get_sub_group_local_id();
  float v[ROT_NV];
#ifdef H8F
  __global const float* fr = (__global const float*)((__global const char*)aq + H8F) + (size_t)m * K + bk * HB + 4 * l;
#else
  __global const uint* qr = aq + (size_t)m * (K / 4) + bk * (HB / 4);
  // (the scales of value e of the row at asc[(e / 32) * M + m] with act32, else [(e / 256) * M + m])
  __global const float* sr = asc + (size_t)(act32 ? bk * (HB / 32) : bk * (HB / 256)) * M + m;
#ifdef Q2IN_AQ  // (the precise mode's input: value = scale * code + residual scale * residual code)
  __global const uint* qr2 = (__global const uint*)((__global const char*)qr + Q2IN_AQ);
  __global const float* sr2 = sr + Q2IN_SC;
#endif
#endif
#pragma unroll
  for (int r = 0; r < ROT_NV / 4; ++r) {
#ifdef H8F
    const float4 fv = vload4(0, fr + 64 * r);
    v[4 * r + 0] = fv.s0;
    v[4 * r + 1] = fv.s1;
    v[4 * r + 2] = fv.s2;
    v[4 * r + 3] = fv.s3;
#else
    const uint word = intel_sub_group_block_read(qr + r * SG);
    // (act32: lanes 0-7 hold the first 32 values of the 64, lanes 8-15 the second; each scale one load for the
    //  sub-group, then the lane's pick: a load per lane cost a 1 KB spill on Xe-LPG)
    float sc;
    if (act32) {
      const float s0 = sr[(size_t)(2 * r) * M], s1 = sr[(size_t)(2 * r + 1) * M];
      sc = l < 8 ? s0 : s1;
    } else {
      sc = sr[(size_t)(r / 4) * M];
    }
#ifdef Q2IN_AQ
    const uint word2 = intel_sub_group_block_read(qr2 + r * SG);
    float sc2;
    if (act32) {
      const float t0 = sr2[(size_t)(2 * r) * M], t1 = sr2[(size_t)(2 * r + 1) * M];
      sc2 = l < 8 ? t0 : t1;
    } else {
      sc2 = sr2[(size_t)(r / 4) * M];
    }
#pragma unroll
    for (int b = 0; b < 4; ++b)
      v[4 * r + b] = fma(sc, (float)(char)(word >> (8 * b)), sc2 * (float)(char)(word2 >> (8 * b)));
#else
#pragma unroll
    for (int b = 0; b < 4; ++b) v[4 * r + b] = sc * (float)(char)(word >> (8 * b));
#endif
#endif
    rot_signs4(v + 4 * r, r);
  }
  rot_block(v);
#ifdef H8_SB
  // (superblock s of the block: rows r = 4 s .. 4 s + 3 of 64 values, 16 values a lane. asch [K / 256][M])
  float sm[HB / 256];
#pragma unroll
  for (int s = 0; s < HB / 256; ++s) {
    float am = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) am = fmax(am, fabs(v[16 * s + i]));
    sm[s] = sub_group_reduce_max(am);
  }
#pragma unroll
  for (int s = 0; s < HB / 256; ++s) {
    const float am = sm[s];
    if (l == 0) asch[(size_t)(bk * (HB / 256) + s) * M + m] = rot_scale(am);
    const float iv = am > 0.0f ? 127.0f / am : 0.0f;
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4) + s * 64;
#pragma unroll
    for (int r = 0; r < 4; ++r) intel_sub_group_block_write(ar + r * SG, rot_pack(v + 16 * s + 4 * r, iv));
  }
#else
  // (the token's largest value over its blocks, one sub-group each, through local memory: a work_group_reduce_max
  //  here cost a 1 KB spill on Xe-LPG, ocloc mtl 2026-11-17)
  float amax = sub_group_reduce_max(rot_amax(v));
  if (l == 0) red[bk] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  amax = 0.0f;
  for (int i = 0; i < K / HB; ++i) amax = fmax(amax, red[i]);
  if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
  const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#ifdef XW_PACKA_OUT
  // (gemm_xw8 -DXW_PACKA's order, engine_xw.h ARC_GEMM_XW_PACK: [M / 8][K / 64][2 halves][8 rows][8 words]; lane l's
  //  word is word l % 8 of half l / 8 of chunk bk * HB / 64 + r, 128 uints a chunk)
#ifdef XW_WGLA
  // (-DXW_WGLA=U, ARC_GEMM_XW_WGL: gemm_xw8 -DXS_WGLA's order, the token groups of 8 in blocks of U (the big tile's
  //  work-group rows): chunk c of group t at ((t / U) * K / 64 + c) * U * 128 + (t % U) * 128, the same 128 words in it)
#define H8A_STEP (128 * XW_WGLA)
  const size_t ao = ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * H8A_STEP + (size_t)(m / 8 % XW_WGLA) * 128 +
                    (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#else
#define H8A_STEP 128
  const size_t ao = ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#endif
  __global uint* ar = aqh + ao;
#pragma unroll
  for (int r = 0; r < ROT_NV / 4; ++r) ar[H8A_STEP * r] = rot_pack(v + 4 * r, iv);
#else
  const size_t ao = (size_t)m * (K / 4) + bk * (HB / 4);
  __global uint* ar = aqh + ao;
#pragma unroll
  for (int r = 0; r < ROT_NV / 4; ++r) intel_sub_group_block_write(ar + r * SG, rot_pack(v + 4 * r, iv));
#endif
#ifdef Q2
  // (the residual of each value against its int8 code, as rot_pack rounds it; then the token's largest one, through
  //  local memory as above: a second slot set, after a barrier so the first reads are done)
  const float st = amax / 127.0f;
#pragma unroll
  for (int j = 0; j < ROT_NV; ++j) v[j] -= (float)clamp((int)rint(v[j] * iv), -127, 127) * st;
#ifdef Q2_FIX  // (the residual in 1/254 of the code's step, as the weights' one: gemm_xw8.cl XW_W2 adds the products)
  if (bk == 0 && l == 0) asch2[m] = rot_scale(amax) / 254.0f;
  const float iv2 = iv * 254.0f;
#else
  float amax2 = sub_group_reduce_max(rot_amax(v));
  barrier(CLK_LOCAL_MEM_FENCE);
  if (l == 0) red[bk] = amax2;
  barrier(CLK_LOCAL_MEM_FENCE);
  amax2 = 0.0f;
  for (int i = 0; i < K / HB; ++i) amax2 = fmax(amax2, red[i]);
  if (bk == 0 && l == 0) asch2[m] = rot_scale(amax2);
  const float iv2 = amax2 > 0.0f ? 127.0f / amax2 : 0.0f;
#endif
  __global uint* ar2 = aqh2 + ao;
#ifdef XW_PACKA_OUT
#pragma unroll
  for (int r = 0; r < ROT_NV / 4; ++r) ar2[H8A_STEP * r] = rot_pack(v + 4 * r, iv2);
#else
#pragma unroll
  for (int r = 0; r < ROT_NV / 4; ++r) intel_sub_group_block_write(ar2 + r * SG, rot_pack(v + 4 * r, iv2));
#endif
#endif
#endif  // H8_SB
}

// ARC_GEMM_XW_WGL (engine_xw.h xw_unwgl): an input in -DXW_WGLA=U's order copied back to gemm_xw8's packed one, for
// a GEMM the big tile does not take (its width not a multiple of the tile's). Word i of dst: chunk c of token group t
// (128 words each), from ((t / U) * nch + c) * U * 128 + (t % U) * 128. grid (M * K / 4)
__kernel void h8_unwgl(__global const uint* restrict src, __global uint* restrict dst, int nch, int U) {
  const size_t i = get_global_id(0), unit = i / 128, t = unit / nch, c = unit % nch;
  dst[i] = src[((t / U) * nch + c) * U * 128 + (t % U) * 128 + i % 128];
}
#endif
