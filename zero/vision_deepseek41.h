// DeepSeek-V4.1's image encoder (mmproj projector type deepseek41v) on the GPU: a ViT over 14x14 patches with RMS
// norms, 2-D rotary positions (the row first) and SwiGLU, no position table and no class token, then 3x3 patches side
// by side through two matrices into the language model's space: one token per 42x42 pixels. The layers are the shared
// ones (zero/encoder.h).
//
// A picture's rows in the text model: START, then each row of tokens ended by NEWLINE, then END (the three are learned
// rows of the mmproj): gh * (gw + 1) + 2. They are fed causally at plain positions.
//
// The picture keeps its shape: scaled up below clip.vision.image_min_pixels, down where its rows would pass max_tokens,
// its sides rounded up to whole patches, the rest filled with grey on both sides. Where the patches do not fill the
// last 3x3 groups, zeros do.
#pragma once
#include "encoder.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

class VisionDeepSeek41 : public ImageGridEncoder {
 public:
  static constexpr int kMerge = 3, kHead = 64;
  int patch = 14;

  VisionDeepSeek41(const std::string& path, Engine& eng)
      : ImageGridEncoder(path, eng, {"the vision encoder (DeepSeek-V4.1)", "vit_gemm", "vit_attn", "vit_ln",
                                     "vit_bias_act", "vit_add", 2, false, false, true, true}) {
    if (!usable(f_)) throw std::runtime_error("mmproj: this DeepSeek-V4.1 vision projector's shape is not supported");
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 0);
    patch = (int)f_.get_int("clip.vision.patch_size", 0);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    n_out = (int)f_.get("mm.2.weight").dims.back();
    min_pixels_ = f_.get_int("clip.vision.image_min_pixels", 0);
    max_tokens = 1024;  // (the model's own limit: START, NEWLINE and END counted)
    if (n_out % 16)
      throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 projector width " + std::to_string(n_out));
  }

  // whether this mmproj is a DeepSeek-V4.1 projector that these kernels run
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.projector_type") != "deepseek41v" && g.get_str("clip.vision.projector_type") != "deepseek41v")
      return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0);
    const int64_t h = g.get_int("clip.vision.attention.head_count", 0);
    const int64_t p = g.get_int("clip.vision.patch_size", 0), f = g.get_int("clip.vision.feed_forward_length", 0);
    return e > 0 && h > 0 && e == h * kHead && f > 0 && f % 16 == 0 && p > 0 &&
           g.get_int("clip.vision.projector.scale_factor", 0) == kMerge;
  }

  // GPU memory the encoder takes for pictures of up to max_tokens (weights + the buffers of reserve())
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    return weight_bytes(g) + ((size_t)max_tokens * kMerge * kMerge + 127) / 128 * 128 * row_bytes(g);
  }
  static size_t weight_bytes(const GgufFile& g) { return enc_weight_bytes(g, {"v.", "mm."}, {}); }
  static size_t row_bytes(const GgufFile& g) {  // (reserve()'s buffers, a patch row)
    const size_t E = g.get_int("clip.vision.embedding_length", 0), F = g.get_int("clip.vision.feed_forward_length", 0);
    const size_t P = g.get_int("clip.vision.patch_size", 0), mm1 = g.get("mm.1.weight").dims.back();
    const size_t out = g.get("mm.2.weight").dims.back(), K0 = (3 * P * P + 15) / 16 * 16;
    return K0 * 4 + 12 + 2 * E * 4 + std::max({3 * E, 2 * F, mm1}) * 4 + std::max(E, out) * 4 + 3 * E * 2 + F * 4;
  }

  // the size a picture is drawn at (whole patches) and its tokens' grid; returns the rows
  int plan(int w, int h, int& W, int& H, int& gw, int& gh) const {
    const int p = patch, cell = p * kMerge;
    const int64_t most = std::max(max_tokens, 16);
    auto up = [](int n, int m) { return (n + m - 1) / m; };
    auto rows = [&] { gw = up(W, cell), gh = up(H, cell); return (int64_t)gh * (gw + 1) + 2; };
    const double least = (double)std::min<int64_t>(min_tokens > 0 ? (int64_t)min_tokens * cell * cell : min_pixels_,
                                                   most * cell * cell);
    if ((double)w * h < least) {
      const double s = std::sqrt(least / ((double)w * h));
      w = std::max(1, (int)(w * s)), h = std::max(1, (int)(h * s));
    }
    W = up(w, p) * p, H = up(h, p) * p;
    if (rows() > most) {  // (the largest size of this shape whose rows fit)
      const double r = (double)h / w, mw = std::sqrt((most - 2) / r + 0.25) - 0.5, mh = mw * r;
      if (mw < 1.0) {
        W = cell, H = (int)(most - 2) / 2 * cell;
      } else if (mh < 1.0) {
        W = (int)(most - 3) * cell, H = cell;
      } else {
        const double s = std::min(std::floor(mw) * cell / w, std::floor(mh) * cell / h);
        W = std::max(1, (int)std::floor(w * s / p)) * p, H = std::max(1, (int)std::floor(h * s / p)) * p;
      }
    }
    return (int)rows();
  }
  int plan(int w, int h, int& W, int& H) const override {
    int gw, gh;
    return plan(w, h, W, H, gw, gh);
  }

  // the picture at W x H: scaled to fit, grey on both sides of the shorter way
  static ImageRGB fit(const ImageRGB& im, int W, int H) {
    int w = W, h = H;
    const double a = (double)im.w / im.h, b = (double)W / H;
    if (a > b) h = std::clamp((int)std::nearbyint((double)im.h / im.w * W), 1, H);
    else if (a < b) w = std::clamp((int)std::nearbyint((double)im.w / im.h * H), 1, W);
    const ImageRGB r = w == im.w && h == im.h ? im : img::resize_bicubic(im, w, h);
    if (w == W && h == H) return r;
    ImageRGB o;
    o.w = W, o.h = H;
    o.px.assign((size_t)W * H * 3, 127);
    const int x0 = (int)std::nearbyint((W - w) * 0.5), y0 = (int)std::nearbyint((H - h) * 0.5);
    for (int y = 0; y < h; ++y)
      std::copy_n(&r.px[(size_t)y * w * 3], (size_t)w * 3, &o.px[((size_t)(y + y0) * W + x0) * 3]);
    return o;
  }

  // Image -> n_tok x n_out embeddings (row-major): START, the rows of the gw x gh grid each with its NEWLINE, END
  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H, gw, gh);
    const int px = W / patch, py = H / patch, N = px * py, E = n_embd, n9 = kMerge * kMerge, cells = gw * gh;
    const int Mp = (N + 127) / 128 * 128, Mq = (cells + 15) / 16 * 16;
    const int rows = std::max(Mp, (Mq * n9 + 127) / 128 * 128);  // (the last groups' empty patches counted)
    e_.encoder_room((loaded_ ? 0 : weight_bytes(f_)) + (rows > cap_ ? (size_t)(rows - cap_) * row_bytes(f_) : 0),
                    "image", !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error)
    load_whole([&] { load(); });
    const ImageRGB r = fit(im, W, H);
    reserve(rows);
    const int K0 = patch_w_.K;
    // the patches row by row, each as (channel, row, column); the pixels rounded to BF16 as the model's own code does
    float val[256];
    for (int i = 0; i < 256; ++i) val[i] = bf16((i / 255.0f - 0.5f) / 0.5f);
    std::vector<float> P((size_t)Mp * K0, 0.0f);
    std::vector<int> pos((size_t)Mp * 2, 0), src((size_t)cells * n9, -1);
#pragma omp parallel for
    for (int p = 0; p < N; ++p) {
      const int y = p / px, x = p % px;
      float* a = &P[(size_t)p * K0];
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < patch; ++ky)
          for (int kx = 0; kx < patch; ++kx)
            a[(c * patch + ky) * patch + kx] = val[r.px[((size_t)(y * patch + ky) * W + x * patch + kx) * 3 + c]];
      pos[2 * p] = y;
      pos[2 * p + 1] = x;
      src[(size_t)(y / kMerge * gw + x / kMerge) * n9 + y % kMerge * kMerge + x % kMerge] = p;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& q = e_.cl_.queue;
    CL_CHECK(clEnqueueWriteBuffer(q, bin_, CL_FALSE, 0, P.size() * 4, P.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bpos_, CL_FALSE, 0, pos.size() * 4, pos.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(q, bsrc_, CL_FALSE, 0, src.size() * 4, src.data(), 0, nullptr, nullptr));
    gemm(bin_, K0, patch_w_, x_, E, 0, false, Mp, N);
    add(x_, E, patch_b_, false, N);
    run_layers(Mp, N, {{0, N}}, 4);
    rms(x_, post_w_, -FLT_MAX, FLT_MAX, hn_, N);
    // 9 patches side by side through the projector
    {
      cl_kernel k = kern("vit_gather");
      int e = E;
      set_args(k, 0, hn_, e, bsrc_, x_);
      size_t g[2] = {(size_t)E, (size_t)cells * n9};
      e_.run("vit_gather", k, 2, g, nullptr);
    }
    gemm(x_, n9 * E, mm1_, h_, mm1_.N, 0, false, Mq, cells);
    bias_act(h_, mm1_.N, mm1_b_, d_.act, cells);
    gemm(h_, mm1_.N, mm2_, o_, n_out, 0, false, Mq, cells);
    add(o_, n_out, mm2_b_, false, cells);
    std::vector<float> grid((size_t)cells * n_out), out((size_t)n_tok * n_out);
    CL_CHECK(clEnqueueReadBuffer(q, o_, CL_TRUE, 0, grid.size() * 4, grid.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    float* o = std::copy(start_.begin(), start_.end(), out.data());
    for (int y = 0; y < gh; ++y) {
      o = std::copy_n(&grid[(size_t)y * gw * n_out], (size_t)gw * n_out, o);
      o = std::copy(newline_.begin(), newline_.end(), o);
    }
    std::copy(end_.begin(), end_.end(), o);
    e_.collect_profile();
    return out;
  }

 private:
  // (the XMX forms of the products and the attention only where their switches ask: not compared on a card yet)
  bool kind_xmx() const override { return false; }
  bool loaded_ = false;
  int64_t min_pixels_ = 0;
  FW patch_w_, mm1_, mm2_;
  cl_mem patch_b_ = nullptr, post_w_ = nullptr, mm1_b_ = nullptr, mm2_b_ = nullptr;
  std::vector<float> start_, newline_, end_;
  int cap_ = 0;  // rows the buffers hold
  cl_mem bin_ = nullptr, bpos_ = nullptr, bsrc_ = nullptr;

  // (the float's nearest BF16, ties to even)
  static float bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + (0x7fff + (u >> 16 & 1))) & 0xffff0000u;
    memcpy(&v, &u, 4);
    return v;
  }
  // the biases, the rotary positions (first half of a head the row, second half the column), f16, q scaled
  void heads(const Layer& l, int Mp, int N) override {
    cl_kernel k = kern("vit_qkv_rope", "-DQD=" + std::to_string(kHead));
    int nh = n_head, mp = Mp;
    const float log2_base = (float)std::log2(10000.0);
    set_args(k, 0, h_, l.qkv_b, bpos_, nh, log2_base, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_embd / 2, (size_t)N};
    e_.run("vit_qkv_rope", k, 2, g, nullptr);
  }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &mm1_, &mm2_}, {&patch_b_, &post_w_, &mm1_b_, &mm2_b_});
  }
  void load() {
    if (loaded_) return;
    // (588 values a patch, padded with zeros to the products' multiple of 16)
    const int K = 3 * patch * patch, Kp = (K + 15) / 16 * 16;
    const std::vector<float> pw = host("v.patch_embd.weight");
    if (pw.size() != (size_t)n_embd * K)
      throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 patch embedding shape");
    std::vector<float> pp((size_t)n_embd * Kp, 0.0f);
    for (int n = 0; n < n_embd; ++n) std::copy_n(&pw[(size_t)n * K], K, &pp[(size_t)n * Kp]);
    patch_w_ = f16(pp, n_embd, Kp, false);
    patch_b_ = f32("v.patch_embd.bias");
    for (int il = 0; il < n_layer; ++il) load_layer("v", il);
    post_w_ = f32("v.post_ln.weight");
    // the file's columns are 9 patches' values of one dim after the other; here a patch's dims stay together
    const int E = n_embd, n9 = kMerge * kMerge;
    const std::vector<float> m = host("mm.1.weight");
    const int N1 = (int)f_.get("mm.1.weight").dims.back();
    if (N1 % 16 || m.size() != (size_t)N1 * n9 * E)
      throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 projector shapes");
    std::vector<float> t(m.size());
    for (int n = 0; n < N1; ++n)
      for (int c = 0; c < E; ++c)
        for (int p = 0; p < n9; ++p) t[((size_t)n * n9 + p) * E + c] = m[((size_t)n * E + c) * n9 + p];
    mm1_ = f16(t, N1, n9 * E, false);
    mm2_ = f16("mm.2.weight");
    mm1_b_ = f32("mm.1.bias");
    mm2_b_ = f32("mm.2.bias");
    start_ = host("v.token_embd.img_start");
    newline_ = host("v.image_newline");
    end_ = host("v.token_embd.img_end");
    if (mm2_.K != N1 || (int)start_.size() != n_out || start_.size() != newline_.size() || start_.size() != end_.size())
      throw std::runtime_error("mmproj: unexpected DeepSeek-V4.1 projector shapes");
    loaded_ = true;
  }
  // buffers for Mp rows (grown as needed: the smaller set released first)
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, F = std::max<size_t>({3 * E, 2 * (size_t)n_ff, (size_t)mm1_.N});
    cap_ = 0;  // (none held until all are made: a smaller picture after a failed one would take freed buffers)
    for (cl_mem* m : {&bin_, &bpos_, &bsrc_, &x_, &hn_, &h_, &o_, &g_, &q_, &k_, &v_}) e_.free_buf(*m);
    bin_ = e_.buf((size_t)Mp * patch_w_.K * 4);
    bpos_ = e_.buf((size_t)Mp * 8);
    bsrc_ = e_.buf((size_t)Mp * 4);
    x_ = e_.buf((size_t)Mp * E * 4);
    hn_ = e_.buf((size_t)Mp * E * 4);
    h_ = e_.buf((size_t)Mp * F * 4);
    o_ = e_.buf((size_t)Mp * std::max<size_t>(E, n_out) * 4);
    g_ = e_.buf((size_t)Mp * n_ff * 4);
    q_ = e_.buf((size_t)Mp * E * 2 + 64);  // (+64: the attention kernels read a block past the last row)
    k_ = e_.buf((size_t)Mp * E * 2 + 64);
    v_ = e_.buf((size_t)Mp * E * 2 + 64);
    cap_ = Mp;
  }
};
