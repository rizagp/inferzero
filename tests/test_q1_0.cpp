// Q1_0 matrices (1 bit a value) read as Q2_0: the same values bit for bit, a fused matrix's views moved with it, a
// MoE's experts left as they are, a memory plan given the sizes alone. CPU only, on a file it writes itself.
#include "../src/quants.h"
#include <cstdio>
#include <filesystem>
#include <fstream>

template <typename T> static void put(std::string& s, T v) { s.append((const char*)&v, sizeof v); }
static void put_str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }

static const int kCols = 384, kRows = 6;  // (three blocks a row: not a multiple of 256, as some real matrices)

static void write_file(const std::string& path) {
  const size_t bytes = (size_t)kRows * kCols / 128 * 18, off = (bytes + 31) / 32 * 32;
  std::string s = "GGUF";
  put<uint32_t>(s, 3), put<uint64_t>(s, 2), put<uint64_t>(s, 2);
  put_str(s, "general.architecture"), put<uint32_t>(s, 8), put_str(s, "qwen4exp");
  put_str(s, "qwen4exp.ssm.inner_size"), put<uint32_t>(s, 4), put<uint32_t>(s, 2);
  const char* names[] = {"blk.0.attn_qkv_gate.weight", "blk.0.ffn_up_exps.weight"};
  for (int i = 0; i < 2; ++i) {
    put_str(s, names[i]), put<uint32_t>(s, 2), put<uint64_t>(s, kCols), put<uint64_t>(s, kRows);
    put<uint32_t>(s, GGML_Q1_0), put<uint64_t>(s, i * off);
  }
  s.resize((s.size() + 31) / 32 * 32);
  uint32_t r = 12345;
  for (int i = 0; i < 2; ++i) {
    for (size_t b = 0; b < bytes / 18; ++b) {
      put<uint16_t>(s, (uint16_t)(0x3000 + 37 * b));  // (a positive half float, another in every block)
      for (int j = 0; j < 16; ++j) r = r * 1664525u + 1013904223u, s.push_back((char)(r >> 24));
    }
    s.resize((s.size() + 31) / 32 * 32);
  }
  std::ofstream(path, std::ios::binary) << s;
}

static std::vector<float> values(const GgufTensor& t) {
  const int n = (int)t.dims[1], k = (int)t.dims[0];
  std::vector<float> v((size_t)n * k);
  for (int i = 0; i < n; ++i) dequant_row(t.type, t.data + (size_t)i * (t.nbytes / n), k, v.data() + (size_t)i * k);
  return v;
}

static int g_bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("  FAILED: %s\n", what), ++g_bad;
}

int main() try {
  const std::string path = (std::filesystem::temp_directory_path() / "inferzero-test-q1_0.gguf").string();
  write_file(path);
  {
    GgufFile g(path);
    const char* names[] = {"blk.0.attn_qkv_gate.weight", "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"};
    std::vector<std::vector<float>> before;
    for (const char* n : names) before.push_back(values(g.get(n)));
    // (the format itself: value j of a row is +d where bit j % 8 of byte j / 8 is set, else -d)
    const uint8_t* p = g.get(names[0]).data;
    uint16_t h;
    memcpy(&h, p, 2);
    bool signs = true;
    for (int j = 0; j < 128; ++j) signs &= before[0][j] == ((p[2 + j / 8] >> (j % 8)) & 1 ? 1 : -1) * fp16_to_f32(h);
    check(signs, "the values of a Q1_0 block");
    const uint64_t file_bytes = g.get(names[0]).nbytes;
    check(g.widen_q1_0() == 2 * file_bytes, "the bytes taken");
    for (int i = 0; i < 3; ++i) {
      const GgufTensor& t = g.get(names[i]);
      check(t.type == GGML_Q2_0, "the type after it");
      check(t.nbytes == t.dims[1] * kCols / 64 * 18, "the size after it");
      check(values(t) == before[i], names[i]);
    }
    check(g.get("blk.0.ffn_up_exps.weight").type == GGML_Q1_0, "the experts left alone");
    check(g.widen_q1_0() == 0, "a second call does nothing");
    GgufFile plan(path);
    check(plan.widen_q1_0(false) == 2 * file_bytes && plan.get(names[1]).nbytes == g.get(names[1]).nbytes,
          "a memory plan's sizes");
  }
  std::filesystem::remove(path);
  puts(g_bad ? "test_q1_0: FAILED" : "test_q1_0: all passed");
  return g_bad ? 1 : 0;
} catch (const std::exception& e) {
  printf("test_q1_0: FAILED: %s\n", e.what());
  return 1;
}
