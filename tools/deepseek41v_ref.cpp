// f32 CPU reference of DeepSeek-V4.1's image encoder (mmproj deepseek41v), written from the mmproj and what llama.cpp's
// tools/mtmd does with it (models/deepseek4v.cpp):
//   - the picture as vision_testz fitted it, p / 127.5 - 1 rounded to BF16; patches of 14 x 14; x = patches . W + b;
//   - per layer: x += attention(rms(x) * ln1), x += (silu(h . gate) * (h . up)) . down with h = rms(x) * ln2. The heads
//     of 64 dims turn by 2-D rotary positions, theta 10,000: pairs half a head apart, the first 16 by the row, the
//     other 16 by the column;
//   - rms(x) * post_ln; 3 x 3 patches into one row of 9,216 values, dim by dim (each dim's 9 patches together, zeros
//     where the picture ends), then gelu_erf(x . mm1 + b) . mm2 + b;
//   - START, every row of the grid followed by NEWLINE, END.
// Compares with what bin/vision_testz.exe writes (<image>.g4v.bin and the fitted picture <image>.g4v.rgb).
// usage: deepseek41v_ref mmproj.gguf image.png   (after: vision_testz model.gguf mmproj.gguf image.png)
#include "ref_vit.h"

namespace {

float bf16_round(float x) {  // (nearest even at 7 mantissa bits)
  uint32_t u;
  memcpy(&u, &x, 4);
  u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
  memcpy(&x, &u, 4);
  return x;
}

int run(const char* mmproj, const std::string& img) {
  const auto t0 = Clk::now();
  GgufFile f(mmproj);
  G = &f;
  if (f.get_str("clip.projector_type") != "deepseek41v") throw std::runtime_error("not a deepseek41v mmproj");
  int w, h;
  const std::vector<uint8_t> px = read_rgb(img, w, h);
  const int E = (int)f.get_int("clip.vision.embedding_length", 0);
  const int nh = (int)f.get_int("clip.vision.attention.head_count", 0);
  const int P = (int)f.get_int("clip.vision.patch_size", 0), L = (int)f.get_int("clip.vision.block_count", 0);
  const int R = (int)f.get_int("clip.vision.projector.scale_factor", 0), hd = E / nh, K0 = 3 * P * P;
  const float eps = (float)f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
  if (w % P || h % P || R < 1) throw std::runtime_error("the picture is not whole patches");
  const int nx = w / P, ny = h / P, N = nx * ny;
  Vec pt((size_t)N * K0);  // (each patch: channel, row, column)
  for (int n = 0; n < N; ++n)
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < P; ++r)
        for (int q = 0; q < P; ++q) {
          const size_t i = ((size_t)(n / nx * P + r) * w + n % nx * P + q) * 3 + c;
          pt[(size_t)n * K0 + (c * P + r) * P + q] = bf16_round((px[i] / 255.0f - 0.5f) / 0.5f);
        }
  Vec x((size_t)N * E);
  gemm(pt.data(), N, K0, tensor("v.patch_embd.weight").data(), E, x.data());
  auto add = [](Vec& a, const Vec& b) {  // (b: a row for all, or a row each)
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)a.size(); ++i) a[i] += b[i % b.size()];
  };
  add(x, tensor("v.patch_embd.bias"));
  auto normed = [&](const std::string& name) {
    Vec y = x;
    rms(y.data(), N, E, tensor(name).data(), eps);
    return y;
  };
  auto rope = [&](float* r, int row, int col) {
    const int hf = hd / 2, qt = hd / 4;
    for (int i = 0; i < hf; ++i) {
      const double a = (i < qt ? row : col) * std::pow(10000.0, -(double)(i % qt) / qt);
      const float c = (float)std::cos(a), s = (float)std::sin(a), u = r[i], v = r[i + hf];
      r[i] = u * c - v * s;
      r[i + hf] = u * s + v * c;
    }
  };
  int no = 0;
  for (int il = 0; il < L; ++il) {
    const std::string b = "v.blk." + std::to_string(il) + ".";
    const Vec qkv = linear(b + "attn_qkv", normed(b + "ln1.weight"), N, no);
    Vec o((size_t)N * E);
    for (int hh = 0; hh < nh; ++hh) {
      Vec qh((size_t)N * hd), kh(qh.size()), vh(qh.size()), oh(qh.size());
#pragma omp parallel for schedule(static)
      for (int n = 0; n < N; ++n) {
        const float* s = &qkv[(size_t)n * 3 * E + hh * hd];
        const size_t d0 = (size_t)n * hd;
        memcpy(&qh[d0], s, hd * 4), memcpy(&kh[d0], s + E, hd * 4), memcpy(&vh[d0], s + 2 * E, hd * 4);
        rope(&qh[d0], n / nx, n % nx), rope(&kh[d0], n / nx, n % nx);
        for (int d = 0; d < hd; ++d) qh[d0 + d] /= std::sqrt((float)hd);  // (attention() does not scale)
      }
      attention(qh.data(), kh.data(), vh.data(), N, hd, oh.data(), false);
      for (int n = 0; n < N; ++n) memcpy(&o[(size_t)n * E + hh * hd], &oh[(size_t)n * hd], hd * 4);
    }
    add(x, linear(b + "attn_out", o, N, no));
    const Vec y = normed(b + "ln2.weight");
    Vec g = linear(b + "ffn_gate", y, N, no);
    const Vec u = linear(b + "ffn_up", y, N, no);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
    add(x, linear(b + "ffn_down", g, N, no));
    zlog::eprintf("\rlayer %d / %d", il + 1, L);
  }
  x = normed("v.post_ln.weight");
  const int mx = (nx + R - 1) / R, my = (ny + R - 1) / R, M = mx * my;
  Vec g((size_t)M * R * R * E, 0.0f);
  for (int n = 0; n < N; ++n) {
    const int col = n % nx, row = n / nx, j = row % R * R + col % R;
    float* d = &g[(size_t)(row / R * mx + col / R) * R * R * E];
    for (int e = 0; e < E; ++e) d[(size_t)e * R * R + j] = x[(size_t)n * E + e];
  }
  Vec y = linear("mm.1", g, M, no);
  for (float& v : y) v = gelu_erf(v);
  const Vec grid = linear("mm.2", y, M, no), nl = tensor("v.image_newline");
  Vec ref = tensor("v.token_embd.img_start");
  for (int r = 0; r < my; ++r) {
    ref.insert(ref.end(), &grid[(size_t)r * mx * no], &grid[(size_t)r * mx * no] + (size_t)mx * no);
    ref.insert(ref.end(), nl.begin(), nl.end());
  }
  const Vec end = tensor("v.token_embd.img_end");
  ref.insert(ref.end(), end.begin(), end.end());
  zlog::eprintf("\rf32 reference in %.1f s (%d x %d patches; matrix products %.1f s, attention %.1f s)\n",
                std::chrono::duration<double>(Clk::now() - t0).count(), nx, ny, t_gemm, t_att);
  compare(img, ref, my * (mx + 1) + 2, no);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    zlog::eprintf("usage: deepseek41v_ref mmproj.gguf image.png\n");
    return 1;
  }
  try {
    return run(argv[1], argv[2]);
  } catch (const std::exception& e) {
    zlog::eprintf("deepseek41v_ref: %s\n", e.what());
    return 1;
  }
}
