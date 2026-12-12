#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// 256 keeps each scale local to a small, naturally aligned chunk of the sum buffer.
constexpr size_t kTpSum8BlockSize = 256;

inline bool tp_sum8_quantize(const float* input, size_t count, std::vector<int8_t>& values,
                              std::vector<float>& scales) {
  for (size_t i = 0; i < count; ++i)
    if (!std::isfinite(input[i])) return false;
  values.resize(count);
  scales.resize((count + kTpSum8BlockSize - 1) / kTpSum8BlockSize);
  for (size_t block = 0; block < scales.size(); ++block) {
    const size_t begin = block * kTpSum8BlockSize;
    const size_t end = std::min(count, begin + kTpSum8BlockSize);
    float max_abs = 0.0f;
    for (size_t i = begin; i < end; ++i) max_abs = std::max(max_abs, std::fabs(input[i]));
    float scale = max_abs / 127.0f;
    if (max_abs != 0.0f && scale == 0.0f) scale = max_abs;
    scales[block] = scale;
    for (size_t i = begin; i < end; ++i) {
      const float rounded = scale == 0.0f ? 0.0f : std::round(input[i] / scale);
      values[i] = (int8_t)std::max(-127.0f, std::min(127.0f, rounded));
    }
  }
  return true;
}

inline void tp_sum8_dequantize(const std::vector<int8_t>& values, const std::vector<float>& scales,
                               size_t count, float* output) {
  for (size_t i = 0; i < count; ++i) {
    const float scale = scales[i / kTpSum8BlockSize];
    output[i] = scale == 0.0f ? 0.0f : (float)values[i] * scale;
  }
}
