#include "../zero/mgpu/tp_sum8.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
void check(bool ok, const char* message) {
  if (!ok) {
    std::printf("FAIL: %s\n", message);
    std::exit(1);
  }
}

void round_trip(const std::vector<float>& input, std::vector<float>& output,
                std::vector<int8_t>& packed, std::vector<float>& scales) {
  check(tp_sum8_quantize(input.data(), input.size(), packed, scales), "finite input quantizes");
  tp_sum8_dequantize(packed, scales, input.size(), output.data());
}
}  // namespace

int main() {
  std::vector<float> input(513, 0.0f), output(input.size());
  std::vector<int8_t> packed;
  std::vector<float> scales;

  round_trip(input, output, packed, scales);
  check(packed.size() == input.size(), "all-zero quantized length");
  check(scales.size() == 3, "all-zero block count");
  for (float scale : scales) check(scale == 0.0f, "all-zero scale");
  for (float value : output) check(value == 0.0f, "all-zero output");

  for (size_t i = 0; i < input.size(); ++i) input[i] = (float)((int)(i % 19) - 9) / 7.0f;
  input[2] = 1000000.0f;
  input[3] = -1000000.0f;
  input[4] = 0.0f;
  input[5] = 1.0f;
  round_trip(input, output, packed, scales);
  check(scales.size() == 3, "odd-length block count");
  check(scales[0] == 1000000.0f / 127.0f, "scale follows the largest magnitude");
  check(scales[1] < scales[0], "outlier scale is local to its block");
  std::vector<float> other_block(input.begin() + kTpSum8BlockSize, input.end());
  std::vector<int8_t> other_packed;
  std::vector<float> other_scales;
  tp_sum8_quantize(other_block.data(), other_block.size(), other_packed, other_scales);
  check(scales[1] == other_scales[0], "other block scale is independent of the outlier");
  for (size_t i = 0; i < other_block.size(); ++i)
    check(packed[i + kTpSum8BlockSize] == other_packed[i], "other block quantization is independent");
  for (size_t i = 0; i < input.size(); ++i) {
    const size_t block = i / kTpSum8BlockSize;
    const float bound = scales[block] * 0.5001f + 0.0001f;
    check(std::fabs(output[i] - input[i]) <= bound, "per-block half-step error bound");
  }
  check(packed[2] == 127 && packed[3] == -127, "saturating endpoints");
  check(packed[4] == 0, "zero within a nonzero block");

  std::vector<float> equal(kTpSum8BlockSize, -3.5f), equal_out(equal.size());
  round_trip(equal, equal_out, packed, scales);
  check(scales.size() == 1 && scales[0] == 3.5f / 127.0f, "all-equal block scale");
  for (size_t i = 0; i < equal.size(); ++i) {
    check(packed[i] == -127, "all-equal block maps to full range");
    check(equal_out[i] == equal[i], "all-equal block round trips exactly");
  }
  std::vector<float> invalid = {1.0f, std::numeric_limits<float>::quiet_NaN()};
  std::vector<int8_t> preserved_values = {7};
  std::vector<float> preserved_scales = {2.0f};
  check(!tp_sum8_quantize(invalid.data(), invalid.size(), preserved_values, preserved_scales),
        "NaN input is rejected");
  check(preserved_values.size() == 1 && preserved_values[0] == 7, "rejected input leaves values unchanged");
  check(preserved_scales.size() == 1 && preserved_scales[0] == 2.0f,
        "rejected input leaves scales unchanged");
  invalid[1] = std::numeric_limits<float>::infinity();
  check(!tp_sum8_quantize(invalid.data(), invalid.size(), preserved_values, preserved_scales),
        "infinite input is rejected");
  std::vector<float> tiny = {std::numeric_limits<float>::denorm_min()};
  std::vector<float> tiny_out(1);
  check(tp_sum8_quantize(tiny.data(), tiny.size(), packed, scales), "tiny finite input quantizes");
  check(scales[0] > 0.0f, "tiny nonzero block has a nonzero scale");
  tp_sum8_dequantize(packed, scales, tiny.size(), tiny_out.data());
  check(tiny_out[0] == tiny[0], "tiny finite input round trips");

  std::puts("test_tp_sum8: all passed");
  return 0;
}
