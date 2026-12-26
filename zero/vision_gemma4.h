// Gemma 4's image encoders on the GPU, described for the shared layers (zero/encoder.h). One token a 48 x 48 pixels.
//   VisionGemma4 (projector gemma4v: the 26B, 31B, E2B, E4B): a ViT over 16 x 16 patches, learned positions a column
//     and a row, layers with a norm on both sides of each block (Encoder::Desc::sandwich; the small models' products
//     clamped to ranges in the file), 2-D rotary positions at base 100, unscaled attention; then the mean of 3 x 3
//     patches times sqrt(width), an RMS norm and the projection.
//   VisionGemma4U (gemma4uv: the 12B): no layers. A 48 x 48 patch goes through LayerNorm, a product, LayerNorm, its
//     column's and row's learned positions, LayerNorm, RMS norm and the projection.
// Both match llama.cpp's tools/mtmd (gemma4v.cpp, gemma4uv.cpp) but the FFN's GELU, which is Google's tanh form.
// Pictures are scaled to at least 1,120 tokens, where small text is read (a 550-pixel screenshot at ~140 tokens was
// misread, at 1,089 exact); the 12B's to at most 2,048, the others' to the 1,120 they were trained with.
#pragma once
#include "encoder.h"
#include "../src/image.h"
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

// what both share: the picture's size in tokens, its patches, the rows in and out of the GPU
class Gemma4Encoder : public ImageGridEncoder {
 public:
  int plan(int w, int h, int& W, int& H) const override {
    const int64_t px = (int64_t)unit_ * unit_;
    img::fit_size(w, h, unit_, (int64_t)min_tokens * px, (int64_t)max_tokens * px, W, H);
    if ((int64_t)W * H > (int64_t)max_tokens * px) {  // (scaling up rounds up: round down again)
      const int W0 = W, H0 = H;
      img::fit_size(W0, H0, unit_, 0, (int64_t)max_tokens * px, W, H);
    }
    return (W / unit_) * (H / unit_);
  }

 protected:
  int unit_ = 48;     // a token's side in pixels
  int pos_size_ = 0;  // columns and rows of the position table
  bool loaded_ = false;
  std::vector<float> pos_table_;  // [2][pos_size_][E]: the columns', then the rows'
  Gemma4Encoder(const std::string& path, Engine& eng, const Desc& d) : ImageGridEncoder(path, eng, d) {
    n_embd = (int)f_.get_int("clip.vision.embedding_length", 0);
    n_out = (int)f_.get_int("clip.vision.projection_dim", n_embd);
    eps = (float)f_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    unit_ = unit_of(f_);
    const GgufTensor& pe = f_.get("v.position_embd.weight");
    if (pe.dims.size() < 3 || (int)pe.dims[0] != n_embd || pe.dims[1] < 1 || pe.dims[2] != 2 || n_out % 16)
      throw std::runtime_error("mmproj: unexpected Gemma 4 vision position table or projection width");
    pos_size_ = (int)pe.dims[1];
    min_tokens = max_tokens = 1120;
  }
  static int unit_of(const GgufFile& g) {
    return (int)(g.get_int("clip.vision.patch_size", 16) * g.get_int("clip.vision.projector.scale_factor", 3));
  }
  // the picture as px x py patches of side p, row by row, each (channel, row, column) in v = pixel / 255 * mul + add
  static std::vector<float> patches(const ImageRGB& r, int p, int px, int py, int Mp, const float* mul,
                                    const float* add) {
    const int K = 3 * p * p;
    std::vector<float> P((size_t)Mp * K, 0.0f);
#pragma omp parallel for
    for (int m = 0; m < px * py; ++m) {
      float* a = &P[(size_t)m * K];
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < p; ++y)
          for (int x = 0; x < p; ++x)
            a[(c * p + y) * p + x] =
                r.px[((size_t)(m / px * p + y) * r.w + m % px * p + x) * 3 + c] / 255.0f * mul[c] + add[c];
    }
    return P;
  }
  // each patch's position: its column's row of the table plus its row's (past the table: its last)
  std::vector<float> positions(int px, int py) const {
    const size_t E = n_embd;
    std::vector<float> A((size_t)px * py * E);
#pragma omp parallel for
    for (int m = 0; m < px * py; ++m) {
      const float* tx = &pos_table_[(size_t)std::min(m % px, pos_size_ - 1) * E];
      const float* ty = &pos_table_[(size_t)(pos_size_ + std::min(m / px, pos_size_ - 1)) * E];
      for (size_t i = 0; i < E; ++i) A[m * E + i] = tx[i] + ty[i];
    }
    return A;
  }
  template <class T>
  void send(cl_mem b, const std::vector<T>& v) {
    CL_CHECK(clEnqueueWriteBuffer(e_.cl_.queue, b, CL_FALSE, 0, v.size() * sizeof(T), v.data(), 0, nullptr, nullptr));
  }
  std::vector<float> result(cl_mem b, int n_tok, std::chrono::steady_clock::time_point t0) {
    std::vector<float> out((size_t)n_tok * n_out);
    CL_CHECK(clEnqueueReadBuffer(e_.cl_.queue, b, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e_.collect_profile();
    return out;
  }
  FW projection() {
    FW w = f16("mm.input_projection.weight");
    if (w.K != n_embd || w.N != n_out) {
      drop({&w}, {});
      throw std::runtime_error("mmproj: unexpected Gemma 4 vision projection");
    }
    return w;
  }
  bool kind_xmx() const override { return true; }  // (the shapes of Qwen3-VL's encoder: heads of 64 and 72)
  bool rows128() const override { return true; }
};

class VisionGemma4 : public Gemma4Encoder {
 public:
  VisionGemma4(const std::string& path, Engine& eng)
      : Gemma4Encoder(path, eng, desc()) {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Gemma 4 vision projector's shape is not supported");
    n_ff = (int)f_.get_int("clip.vision.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.vision.block_count", 0);
    n_head = (int)f_.get_int("clip.vision.attention.head_count", 0);
    patch_ = (int)f_.get_int("clip.vision.patch_size", 16);
    pool_ = unit_ / patch_;
    hd_ = n_embd / n_head;
    const auto *m = f_.get_floats("clip.vision.image_mean"), *s = f_.get_floats("clip.vision.image_std");
    for (int c = 0; c < 3; ++c) {  // (2 (v - mean) / std - 1)
      const float mean = m && c < (int)m->size() ? (float)(*m)[c] : 0.0f;
      const float std = s && c < (int)s->size() ? (float)(*s)[c] : 1.0f;
      mul_[c] = 2.0f / std, add_[c] = -2.0f * mean / std - 1.0f;
    }
  }

  // whether these kernels run this projector: heads of 64 or 72, the products' sizes multiples of 16
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.vision.projector_type") != "gemma4v") return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0);
    const int64_t h = g.get_int("clip.vision.attention.head_count", 0);
    const int64_t p = g.get_int("clip.vision.patch_size", 16), f = g.get_int("clip.vision.feed_forward_length", 0);
    if (e <= 0 || h <= 0 || e % h || (e / h != 64 && e / h != 72) || e % 16 || f <= 0 || f % 16) return false;
    const GgufTensor* w = g.find("v.patch_embd.weight");
    return p > 0 && 3 * p * p % 16 == 0 && w && w->dims.size() == 4 && (int64_t)w->dims[3] == e &&
           (int64_t)(w->dims[0] * w->dims[1] * w->dims[2]) == 3 * p * p && g.find("mm.input_projection.weight");
  }
  // GPU memory the encoder takes for pictures of up to max_tokens
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    const size_t pool = unit_of(g) / g.get_int("clip.vision.patch_size", 16);
    return weight_bytes(g) + ((size_t)max_tokens * pool * pool + 127) / 128 * 128 * row_bytes(g);
  }
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm.input"}, {"v.position_embd.weight"});
  }
  // (the buffers of reserve() for one patch row; the FFN's width as pad_ffn may pad it)
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), P = g.get_int("clip.vision.patch_size", 16);
    const size_t F = (g.get_int("clip.vision.feed_forward_length", 0) + 127) / 128 * 128;
    const size_t out = g.get_int("clip.vision.projection_dim", 0);
    return 3 * P * P * 4 + 8 + 4 * E * 4 + std::max(3 * E, 2 * F) * 4 + F * 4 + std::max(E, out) * 4 + 3 * E * 2;
  }

  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H);
    gw = W / unit_, gh = H / unit_;
    const int px = W / patch_, py = H / patch_, N = px * py, E = n_embd, Mp = (N + 127) / 128 * 128;
    e_.encoder_room((Mp > cap_ ? (size_t)(Mp - cap_) * row_bytes(f_) : 0) + (loaded_ ? 0 : weight_bytes(f_)), "image",
                    !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error)
    load_whole([&] { load(); });
    const ImageRGB r = img::resize_bicubic(im, W, H);
    reserve(Mp);
    const std::vector<float> P = patches(r, patch_, px, py, Mp, mul_, add_), A = positions(px, py);
    std::vector<int> pos((size_t)Mp * 2, 0);
    for (int m = 0; m < N; ++m) pos[2 * m] = m % px, pos[2 * m + 1] = m / px;
    const auto t0 = std::chrono::steady_clock::now();
    send(bin_, P);
    send(badd_, A);
    send(bpos_, pos);
    gemm(bin_, 3 * patch_ * patch_, patch_w_, x_, E, 0, false, Mp, N);
    add(x_, E, badd_, true, N);
    run_sandwich(Mp, N, hd_ == 72 ? 8 : 4);
    cl_kernel k = kern("vit_pool_rms", "-DVE=" + std::to_string(E) + " -DPOOL=" + std::to_string(pool_) +
                                           (std_bias_ ? " -DPOOL_STD" : ""));
    int p = px;
    float sc = std::sqrt((float)E);
    set_args(k, 0, x_, p, sc, std_bias_ ? std_bias_ : x_, std_bias_ ? std_scale_ : x_, eps, hn_);
    size_t g[2] = {256, (size_t)n_tok}, lw[2] = {256, 1};
    e_.run(d_.ln, k, 2, g, lw);
    gemm(hn_, E, proj_, o_, n_out, 0, false, (n_tok + 127) / 128 * 128, n_tok);
    return result(o_, n_tok, t0);
  }

 private:
  int patch_ = 16, pool_ = 3, hd_ = 64, cap_ = 0;  // (cap_: rows the buffers hold)
  float mul_[3], add_[3];
  FW patch_w_, proj_;
  cl_mem std_bias_ = nullptr, std_scale_ = nullptr, bin_ = nullptr, badd_ = nullptr, bpos_ = nullptr;
  static Desc desc() {
    Desc d{"the vision encoder (Gemma 4)", "vit_gemm", "vit_attn", "vit_rms", "vit_geglu", "vit_add", 1};
    d.sandwich = true;
    return d;
  }

  void heads(const Layer& l, int Mp, int N) override {
    cl_kernel k = kern("vit_qkv_norm", "-DQD=" + std::to_string(hd_));
    int nh = n_head, mp = Mp;
    const float lb = (float)std::log2(100.0);
    const Clip* c = l.qkv.out;
    const F8 cl = {{c[0].lo, c[0].hi, c[1].lo, c[1].hi, c[2].lo, c[2].hi, 0.0f, 0.0f}};
    set_args(k, 0, h_, nh, l.qn, l.kn, bpos_, eps, cl, lb, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_head * 16, (size_t)N}, lw[2] = {16, 1};
    e_.run("vit_qkv_norm", k, 2, g, lw);
  }
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &proj_}, {&std_bias_, &std_scale_});
  }
  void load() {
    if (loaded_) return;
    patch_w_ = f16("v.patch_embd.weight");
    pos_table_ = host("v.position_embd.weight");
    for (int il = 0; il < n_layer; ++il) load_sandwich("v", il);
    if (f_.find("v.std_bias") && f_.find("v.std_scale")) {
      const std::vector<float> b = host("v.std_bias"), s = host("v.std_scale");
      if ((int)b.size() != n_embd || s.size() != b.size())
        throw std::runtime_error("mmproj: unexpected Gemma 4 vision std_bias / std_scale");
      std_bias_ = f32(b);
      std_scale_ = f32(s);
    }
    proj_ = projection();
    loaded_ = true;
  }
  // buffers for Mp patch rows (grown as needed: the smaller set released first)
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, F = n_ff, M = Mp;
    cap_ = 0;  // (none held until all are made)
    for (cl_mem* m : {&bin_, &badd_, &bpos_, &x_, &hn_, &h_, &g_, &t_, &o_, &q_, &k_, &v_}) e_.free_buf(*m);
    bin_ = e_.buf(M * 3 * patch_ * patch_ * 4);
    bpos_ = e_.buf(M * 8);
    for (cl_mem* m : {&badd_, &x_, &hn_, &t_}) *m = e_.buf(M * E * 4);
    h_ = e_.buf(M * std::max(3 * E, 2 * F) * 4);
    g_ = e_.buf(M * F * 4);
    o_ = e_.buf(M * std::max(E, (size_t)n_out) * 4);
    for (cl_mem* m : {&q_, &k_, &v_}) *m = e_.buf(M * E * 2 + 64);  // (+64: a block read past the last row)
    cap_ = Mp;
  }
};

class VisionGemma4U : public Gemma4Encoder {
 public:
  VisionGemma4U(const std::string& path, Engine& eng)
      : Gemma4Encoder(path, eng, {"the vision embedder (Gemma 4)", "vit_gemm", "vit_attn", "vit_ln", "vit_bias_act",
                                  "vit_add", 0}) {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Gemma 4 vision projector's shape is not supported");
    max_tokens = 2048;
  }
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.vision.projector_type") != "gemma4uv") return false;
    const int64_t e = g.get_int("clip.vision.embedding_length", 0), u = unit_of(g), K = 3 * u * u;
    auto is = [&](const char* n, int64_t want) {
      const GgufTensor* t = g.find(n);
      return t && (int64_t)t->nelements() == want;
    };
    return e > 0 && e % 16 == 0 && K % 16 == 0 && is("v.patch_embd.weight", K * e) && is("v.patch_embd.bias", e) &&
           is("v.patch_norm.1.weight", K) && is("v.patch_norm.1.bias", K) && is("v.patch_norm.2.weight", e) &&
           is("v.patch_norm.2.bias", e) && is("v.patch_norm.3.weight", e) && is("v.patch_norm.3.bias", e) &&
           g.find("mm.input_projection.weight");
  }
  static size_t gpu_bytes(const GgufFile& g, int max_tokens) {
    return weight_bytes(g) + (size_t)(max_tokens + 127) / 128 * 128 * row_bytes(g);
  }
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"v.", "mm.input"}, {"v.position_embd.weight"});
  }
  static size_t row_bytes(const GgufFile& g) {
    const size_t E = g.get_int("clip.vision.embedding_length", 0), u = unit_of(g);
    return 2 * 3 * u * u * 4 + 3 * E * 4 + g.get_int("clip.vision.projection_dim", 0) * 4;
  }

  std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) override {
    int W, H;
    n_tok = plan(im.w, im.h, W, H);
    gw = W / unit_, gh = H / unit_;
    const int E = n_embd, K = 3 * unit_ * unit_, Mp = (n_tok + 127) / 128 * 128;
    e_.encoder_room((Mp > cap_ ? (size_t)(Mp - cap_) * row_bytes(f_) : 0) + (loaded_ ? 0 : weight_bytes(f_)), "image",
                    !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error)
    load_whole([&] { load(); });
    const ImageRGB r = img::resize_bicubic(im, W, H);
    reserve(Mp);
    static const float one[3] = {1.0f, 1.0f, 1.0f}, none[3] = {0.0f, 0.0f, 0.0f};
    const std::vector<float> P = patches(r, unit_, gw, gh, Mp, one, none), A = positions(gw, gh);
    const auto t0 = std::chrono::steady_clock::now();
    send(bin_, P);
    send(badd_, A);
    ln(bin_, n1w_, n1b_, n_tok, pn_, K);
    gemm(pn_, K, patch_w_, x_, E, 0, false, Mp, n_tok);
    bias_act(x_, E, patch_b_, 0, n_tok);
    ln(x_, n2w_, n2b_, n_tok, hn_);
    add(hn_, E, badd_, true, n_tok);
    ln(hn_, n3w_, n3b_, n_tok, x_);
    rms_step(nullptr, nullptr, Clip(), ones_, Clip(), n_tok);
    gemm(hn_, E, proj_, o_, n_out, 0, false, Mp, n_tok);
    return result(o_, n_tok, t0);
  }

 private:
  int cap_ = 0;
  FW patch_w_, proj_;
  cl_mem n1w_ = nullptr, n1b_ = nullptr, n2w_ = nullptr, n2b_ = nullptr, n3w_ = nullptr, n3b_ = nullptr;
  cl_mem patch_b_ = nullptr, ones_ = nullptr, bin_ = nullptr, pn_ = nullptr, badd_ = nullptr;
  void heads(const Layer&, int, int) override {}  // (it has no layers)
  void drop_load() override {
    drop_layers();
    drop({&patch_w_, &proj_}, {&n1w_, &n1b_, &n2w_, &n2b_, &n3w_, &n3b_, &patch_b_, &ones_});
  }
  void load() {
    if (loaded_) return;
    patch_w_ = f16(host("v.patch_embd.weight"), n_embd, 3 * unit_ * unit_, false);
    patch_b_ = f32("v.patch_embd.bias");
    n1w_ = f32("v.patch_norm.1.weight"), n1b_ = f32("v.patch_norm.1.bias");
    n2w_ = f32("v.patch_norm.2.weight"), n2b_ = f32("v.patch_norm.2.bias");
    n3w_ = f32("v.patch_norm.3.weight"), n3b_ = f32("v.patch_norm.3.bias");
    ones_ = f32(std::vector<float>(n_embd, 1.0f));  // (the RMS norm before the projection has no weights)
    pos_table_ = host("v.position_embd.weight");
    proj_ = projection();
    loaded_ = true;
  }
  void reserve(int Mp) {
    if (Mp <= cap_) return;
    const size_t E = n_embd, K = 3 * unit_ * unit_, M = Mp;
    cap_ = 0;  // (none held until all are made)
    for (cl_mem* m : {&bin_, &pn_, &badd_, &x_, &hn_, &o_}) e_.free_buf(*m);
    for (cl_mem* m : {&bin_, &pn_}) *m = e_.buf(M * K * 4);
    for (cl_mem* m : {&badd_, &x_, &hn_}) *m = e_.buf(M * E * 4);
    o_ = e_.buf(M * n_out * 4);
    cap_ = Mp;
  }
};
