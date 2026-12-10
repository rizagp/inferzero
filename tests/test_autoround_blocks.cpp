// Independent source-code oracle for the private AR4 CPU/GPU layouts: AR4_128 (groups of 128) and AR4_64 (groups of
// 64, 2026-12-10). The GPU superblock: the 256 / G f16 scales, then 8 x 16 Q4_0-order nibble bytes, zero bytes to 136.
#include "../src/quants.h"
#include <cstdio>

static int check(uint32_t type, int G, int& count) {
  const int bb = 2 + G / 2, S = 256 / G, HB = 2 * S;  // (CPU block bytes, scales per superblock, their bytes)
  if (gguf_sb_bytes(type) != S * bb || raw_padded_sb_bytes(type) != 136) return 1;
  for (int K : {128, 256, 640, 768, 1024}) {
    if (K % G) continue;
    const int Kp = padded_k(K), rows = 3;
    std::vector<uint8_t> source((size_t)rows * K / G * bb, 0);
    std::vector<float> expected((size_t)rows * K);
    for (int row = 0; row < rows; ++row) for (int b = 0; b < K / G; ++b) {
      const float d = (b + row) % 2 ? 0.25f : 2.0f + b;
      const uint16_t h = f32_to_fp16(d);
      uint8_t* p = source.data() + ((size_t)row * K / G + b) * bb;
      memcpy(p, &h, 2);
      for (int j = 0; j < G; ++j) {
        const int code = (j * 7 + b * 3 + row) % 16;
        p[2 + j / 32 * 16 + j % 16] |= code << (j % 32 < 16 ? 0 : 4);
        expected[(size_t)row * K + b * G + j] = d * (code - 8);
      }
    }
    std::vector<uint8_t> padded((size_t)rows * Kp / G * bb);
    pad_small_block_rows(type, source.data(), rows, K, padded.data());
    for (int row = 0; row < rows; ++row) {
      std::vector<float> decoded(Kp);
      dequant_row(type, padded.data() + (size_t)row * Kp / G * bb, Kp, decoded.data());
      for (int j = 0; j < Kp; ++j) {
        const float want = j < K ? expected[(size_t)row * K + j] : 0;
        if (decoded[j] != want) return 2;
      }
      for (int sb = 0; sb < Kp / 256; ++sb) {
        uint8_t gpu[160];  // (136 used; room for any type's raw form, which the compiler cannot rule out here)
        gpu_raw_sb(type, padded.data() + ((size_t)row * Kp / 256 + sb) * S * bb, gpu);
        for (int j = 0; j < 256; ++j) {
          const int code = (gpu[HB + j / 32 * 16 + j % 16] >> (j % 32 < 16 ? 0 : 4)) & 15;
          const float got = fp16_to_f32(rd16(gpu + (j / G) * 2)) * (code - 8);
          if (got != decoded[sb * 256 + j]) return 3;
          ++count;
        }
        for (int j = HB + 128; j < 136; ++j) if (gpu[j]) return 4;
      }
    }
  }
  float output[32] = {};
  bool rejected = false;
  try { dequant_row(type, nullptr, 32, output); }
  catch (const std::runtime_error&) { rejected = true; }
  if (!rejected) return 5;
  return 0;
}

int main() {
  int count = 0;
  if (const int r = check(GGML_AR4_128, 128, count)) { std::printf("FAIL: AR4_128 %d\n", r); return r; }
  if (const int r = check(GGML_AR4_64, 64, count)) { std::printf("FAIL: AR4_64 %d\n", r); return 10 + r; }
  std::printf("PASS: %d AR4 values (AR4_128, AR4_64), independent oracle, padding and invalid width\n", count);
}
