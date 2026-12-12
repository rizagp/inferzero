// Tensor-sum int8 conversion kernels. The CPU reference is zero/mgpu/tp_sum8.h.
// One scale covers each 256-value block, matching tp_sum8_quantize exactly.
#pragma OPENCL FP_CONTRACT OFF

#define TP_SUM8_BLOCK_SIZE 256

// One work-item handles one block so the block maximum is known before any value is quantized.
__kernel void tp_sum8_pack(__global const float* src, __global char* values,
                           __global float* scales, ulong n) {
  const ulong block = get_global_id(0);
  const ulong begin = block * TP_SUM8_BLOCK_SIZE;
  if (begin >= n) return;
  const ulong end = min(n, begin + TP_SUM8_BLOCK_SIZE);
  float max_abs = 0.0f;
  for (ulong i = begin; i < end; ++i) max_abs = fmax(max_abs, fabs(src[i]));
  float scale = max_abs / 127.0f;
  if (max_abs != 0.0f && scale == 0.0f) scale = max_abs;
  scales[block] = scale;
  for (ulong i = begin; i < end; ++i) {
    const float rounded = scale == 0.0f ? 0.0f : round(src[i] / scale);
    values[i] = (char)clamp(rounded, -127.0f, 127.0f);
  }
}

// Decode and add each received value; callers preserve the fixed rank order between parts.
__kernel void tp_sum8_unpack_add(__global float* dst, __global const char* values,
                                 __global const float* scales, ulong value_off, ulong scale_off, ulong n) {
  const ulong i = get_global_id(0);
  if (i >= n) return;
  const float scale = scales[scale_off + i / TP_SUM8_BLOCK_SIZE];
  const float decoded = scale == 0.0f ? 0.0f : (float)values[value_off + i] * scale;
  dst[i] = dst[i] + decoded;
}
