// Prompt experts on 8-lane XMX. Each sub-group keeps one 256-input slice of eight columns for all the
// expert's slots. Only integer sums cross sub-groups, so K can be split without changing the rounding.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define XM_S (XM_K / 256)
#if XM_L != 8 || XM_K % 256 || XM_R % 8 || XM_N % XM_L
#error "Expected eight lanes, whole superblocks, whole repeats and whole column groups"
#endif

#ifdef XM_PACK
// One sub-group per slot. The block-major order gives DPAS eight adjacent rows in one block read.
__attribute__((intel_reqd_sub_group_size(XM_L)))
__kernel void xm8_pack(__global const char* aq, __global const float* asc, int stride, __global const int* slots,
                       __global const float* h, int n, __global uint* dst, __global float* scales) {
  const int r = get_group_id(0), lane = get_sub_group_local_id();
  float top = 0.0f;
#ifdef XM_DOWN
  __global const float4* p = (__global const float4*)(h + (size_t)r * XM_K);
#if XM_K <= 512
  float4 saved[XM_K / 32];  // At most 64 GRFs to avoid reading the row twice.
#pragma unroll
#endif
  for (int b = 0; b < XM_K / 32; ++b) {
    const float4 x = p[b * XM_L + lane];
#if XM_K <= 512
    saved[b] = x;
#endif
    const float4 v = fabs(x);
    top = fmax(top, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
  }
  top = sub_group_reduce_max(top) / 127.0f;
#else
  const int token = slots[r];
  float block[XM_S];
#pragma unroll
  for (int s = 0; s < XM_S; ++s) {
    block[s] = asc[(size_t)(s * XM_L + lane) * stride + token];
    top = fmax(top, block[s]);
  }
  top = sub_group_reduce_max(top);
  __global const uint* p = (__global const uint*)(aq + (size_t)token * XM_K);
#endif
  if (!lane) scales[r] = top;
  const float inv = top > 0.0f ? 1.0f / top : 0.0f;
#pragma unroll
  for (int b = 0; b < XM_K / 32; ++b) {
#if defined(XM_DOWN) && XM_K <= 512
    const float4 v = saved[b];
#elif defined(XM_DOWN)
    const float4 v = p[b * XM_L + lane];
#else
    const float4 v = convert_float4(as_char4(intel_sub_group_block_read(p + b * XM_L))) *
                     intel_sub_group_shuffle(block[b / XM_L], b % XM_L);
#endif
    const char4 q = convert_char4_sat_rte(clamp(v * inv, -127.0f, 127.0f));
    intel_sub_group_block_write(dst + ((size_t)b * n + r) * XM_L, as_uint(q));
  }
}
#else
// Fresh output operands let the allocator see every write. In the row loop 64 GRFs hold weights, 8 input,
// 8 sum and 8 result (88 of 256 before addresses). Decode needs 64 words, 32 scales/mins and at most
// 68 raw words per lane. The host checks the driver's spill count before enabling a layer.
inline int8 xm8_mad(uint8 a, uint8 w, int8 sum) {
  int8 out;
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n"
                   ".decl WU v_type=G type=ud num_elts=64 alias=<%2,0>\n"
                   "dpas.s8.s8.8.8 (M1_NM, 8) %0.0 %3.0 WU.0 AL(0,0)\n}\n"
                   : "=rw"(out) : "rw"(a), "rw"(w), "rw"(sum));
  return out;
}

__attribute__((intel_reqd_sub_group_size(XM_L)))
__attribute__((reqd_work_group_size(XM_L * XM_S, 1, 1)))
__kernel void xm8_mm(__global const ulong* records, int offset, __global const uint* tabs,
                     __global const int* starts, __global const int* ends, __global const uint* a,
                     __global const float* scales, int n, __global float* dst, __global const float* route, int up) {
  const int e = get_group_id(1), begin = starts[e], end = ends[e];
  if (begin == end) return;
  const int s = get_sub_group_id(), lane = get_sub_group_local_id(), col = get_group_id(0) * XM_L + lane;
  const int lid = get_local_id(0);
#ifdef GRID_OFF
  __local uint grid[GRID_N];
  for (int i = lid; i < GRID_N; i += XM_L * XM_S) grid[i] = tabs[GRID_OFF + i];
#else
  const uint* grid = tabs;
#endif
#ifdef AUX_OFF
  __local uint aux[AUX_N];
  for (int i = lid; i < AUX_N; i += XM_L * XM_S) aux[i] = tabs[AUX_OFF + i];
#else
  const uint* aux = tabs;
#endif
#ifdef XM_TURNED
  // ExpertStore::turn interleaves 16 rows a word at a time. The two groups read opposite halves.
#if XM_N % 16 || (QT != IQ4_XS && QT != Q4_K)
#error "Turned records need full strips of IQ4_XS or Q4_K"
#endif
  __global const uint* src = (__global const uint*)((__global const uchar*)records[e] + offset) +
                             ((col & ~15) * XM_S + 16 * s) * (BBP / 4) + (col & 15);
  uint raw[BBP / 4];
#pragma unroll
  for (int i = 0; i < BBP / 4; ++i) raw[i] = src[16 * i];
#else
  __global const uint* src = (__global const uint*)((__global const uchar*)records[e] + offset) +
                             (col * XM_S + s) * (BBP / 4);
  uint raw[BBP / 4];
#pragma unroll
  for (int i = 0; i < BBP / 8; ++i) vstore2(vload2(i, src), i, raw);
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  uint words[8][8];
  float mul[16], sub[16], top = 0.0f;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    int sc0, sc1, mn0, mn1;
    float d, dm;
    decode32((const uchar*)raw, b, grid, aux, words[b], &sc0, &sc1, &mn0, &mn1, &d, &dm);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = 2 * b + h;
      mul[j] = d * (h ? sc1 : sc0);
      sub[j] = dm * (h ? mn1 : mn0);
      // The extreme codes suffice for an affine block. Keep the decoded words across the reduction.
      char4 lo = as_char4(words[b][4 * h]), hi = lo;
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        const char4 v = as_char4(words[b][4 * h + k]);
        lo = min(lo, v);
        hi = max(hi, v);
      }
      const char2 l = min(lo.lo, lo.hi), u = max(hi.lo, hi.hi);
      top = fmax(top, fmax(fabs(mul[j] * min(l.x, l.y) - sub[j]), fabs(mul[j] * max(u.x, u.y) - sub[j])));
    }
  }
  __local float peaks[XM_S][XM_L];
  peaks[s][lane] = top;
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int i = 0; i < XM_S; ++i) top = fmax(top, peaks[i][lane]);
  const float inv = top > 0.0f ? 127.0f / top : 0.0f;
  uint8 weights[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int j = b * 2 + k / 4;
      const float4 v = convert_float4(as_char4(words[b][k])) * (mul[j] * inv) - sub[j] * inv;
      weights[b][k] = as_uint(convert_char4_sat_rte(clamp(v, -127.0f, 127.0f)));
    }
  }

  __local int partial[XM_S][XM_R][XM_L];
  for (int base = begin; base < end; base += XM_R) {
    const int count = min(end - base, XM_R);
    for (int m = 0; m < count; m += 8) {
      int8 sum = (int8)0;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        __global const uint* p = a + ((size_t)(s * 8 + b) * n + base + m) * XM_L;
        uint8 rows;
        if (base + m + 8 <= n) {
          rows = intel_sub_group_block_read8(p);
        } else {
          // The last slot can end exactly at the buffer boundary.
#pragma unroll
          for (int j = 0; j < 8; ++j) rows[j] = p[min(j, n - base - m - 1) * XM_L + lane];
        }
        sum = xm8_mad(rows, weights[b], sum);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) partial[s][m + j][lane] = sum[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int m = s; m < count; m += XM_S) {
      int total = partial[0][m][lane];
#pragma unroll
      for (int i = 1; i < XM_S; ++i) total += partial[i][m][lane];
      const int r = base + m;
      const size_t at = (size_t)r * XM_N + col;
      float y = (float)total * (top / 127.0f) * scales[r];
#ifdef XM_DOWN
      y *= route[r];
#else
      if (up) {
        const float g = dst[at];
        y *= g / (1.0f + exp(-g));
      }
#endif
      dst[at] = y;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
#endif
