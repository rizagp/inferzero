// Gemma 4's audio encoders on the GPU, on the shared encoder's products (zero/encoder.h). One token a 40 ms.
//   AudioGemma4 (projector gemma4a: the E2B, E4B): 16 kHz samples in clips of up to 30 s -> log-mel (semicausal
//     padding, a 320-sample Hann window in a 512-point DFT, hop 160, 128 HTK bins, ln(max(mel, 0.001))) and two 3 x 3
//     convolutions of stride 2 (LayerNorm over the channels, ReLU) on the CPU; then a conformer on the GPU, rows [N][E]
//     in x_, every product's input and output clamped to the file's ranges:
//       x += rms(silu(rms(x) * n . W_up) . W_down) * p / 2          (both FFNs, before and after the rest)
//       x += rms(attention(rms(x) * n . [q | k | v]) . W_out) * p   (12 keys back, relative positions, a soft cap)
//       x += silu(rms(depthwise conv of 5(glu(rms(x) * n . W_1))) * n) . W_2;   at the layer's end x = rms(x) * n
//     and the output projection with its bias, an RMS norm and the projection into the model.
//   AudioGemma4U (gemma4ua: the 12B): no layers. 640 samples, RMS normed, through one product.
// Both match llama.cpp's tools/mtmd (gemma4a.cpp, gemma4ua.cpp), whose norms take 1e-6 whatever the file says.
// A layer is 16 launches: 8 products (q, k and v one), 4 norm steps, 2 SiLUs, the attention and the convolution.
#pragma once
#include "encoder.h"
#include "../src/audio_encoder.h"
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

// what both share: the projector, the rows out of the GPU
class Gemma4AudioEncoder : public AudioEncoder, public Encoder {
 public:
  double encode_ms = 0;  // the last clip
  int out_dim() const override { return n_out; }

 protected:
  bool loaded_ = false;
  int cap_ = 0;  // (rows the buffers hold)
  FW proj_;
  cl_mem bin_ = nullptr;
  Gemma4AudioEncoder(const std::string& path, Engine& eng, const char* who)
      : Encoder(path, eng, {who, "aud_gemm", "aud_attn", "aud_rms", "aud_act", "aud_add", 0}) {
    n_out = (int)f_.get("mm.a.input_projection.weight").dims[1];
  }
  bool kind_xmx() const override { return true; }
  bool rows128() const override { return true; }
  static int pad(int n) { return (n + 127) / 128 * 128; }
  void read(cl_mem b, int n, std::vector<float>& out) {
    const size_t at = out.size();
    out.resize(at + (size_t)n * n_out);
    CL_CHECK(clEnqueueReadBuffer(e_.cl_.queue, b, CL_TRUE, 0, (size_t)n * n_out * 4, &out[at], 0, nullptr, nullptr));
    e_.collect_profile();
  }
  void heads(const Layer&, int, int) override {}  // (its attention is its own)
};

class AudioGemma4 : public Gemma4AudioEncoder {
 public:
  AudioGemma4(const std::string& path, Engine& eng) : Gemma4AudioEncoder(path, eng, "the audio encoder (Gemma 4)") {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Gemma 4 audio projector's shape is not supported");
    n_embd = (int)f_.get_int("clip.audio.embedding_length", 0);
    n_ff = (int)f_.get_int("clip.audio.feed_forward_length", 0);
    n_layer = (int)f_.get_int("clip.audio.block_count", 0);
    n_head = (int)f_.get_int("clip.audio.attention.head_count", 8);
    build_mel();
  }

  // whether these kernels run this projector: 128 mel bins, heads of up to 128 dims, sizes multiples of 16
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.audio.projector_type") != "gemma4a") return false;
    const int64_t e = g.get_int("clip.audio.embedding_length", 0), f = g.get_int("clip.audio.feed_forward_length", 0);
    const int64_t h = g.get_int("clip.audio.attention.head_count", 8);
    if (e <= 0 || h <= 0 || e % h || e / h % 16 || e / h > 128 || f <= 0 || f % 16) return false;
    auto dims = [&](const char* n, std::initializer_list<int64_t> want) {
      const GgufTensor* t = g.find(n);
      if (!t || t->dims.size() != want.size()) return false;
      size_t i = 0;
      for (int64_t w : want)
        if ((int64_t)t->dims[i++] != w && w) return false;
      return true;
    };
    const GgufTensor *o = g.find("a.pre_encode.out.weight"), *p = g.find("mm.a.input_projection.weight");
    return g.get_int("clip.audio.num_mel_bins", 128) == kMel && o && p && o->dims.size() == 2 && p->dims.size() == 2 &&
           (int64_t)o->dims[0] == e && o->dims[1] % 16 == 0 && p->dims[0] == o->dims[1] && p->dims[1] % 16 == 0 &&
           dims("a.conv1d.0.weight", {3, 3, 1, 0}) &&
           dims("a.conv1d.1.weight", {3, 3, (int64_t)g.find("a.conv1d.0.weight")->dims[3], 0}) &&
           dims("a.input_projection.weight", {(int64_t)g.find("a.conv1d.1.weight")->dims[3] * (kMel / 4), e});
  }
  static size_t gpu_bytes(const GgufFile& g) { return weight_bytes(g) + pad(rows_of(kClip)) * row_bytes(g); }
  static size_t weight_bytes(const GgufFile& g) {
    return enc_weight_bytes(g, {"a.", "mm.a."}, {"a.conv1d.0.weight", "a.conv1d.1.weight"});
  }
  static size_t row_bytes(const GgufFile& g) {  // (reserve()'s buffers for one row)
    const size_t E = g.get_int("clip.audio.embedding_length", 0), F = g.get_int("clip.audio.feed_forward_length", 0);
    const auto &in = g.get("a.input_projection.weight").dims, &p = g.get("mm.a.input_projection.weight").dims;
    return 4 * (in[0] + E + 2 * std::max<size_t>(E, p[0]) + std::max<size_t>({F, 3 * E, (size_t)p[1]}));
  }

  size_t token_count(size_t samples) const override {
    return samples / kClip * rows_of(kClip) + (samples % kClip ? rows_of(samples % kClip) : 0);
  }
  // 16 kHz samples -> n_tok x n_out embeddings: the 30-second clips one after the other
  std::vector<float> encode(const std::vector<float>& s, int& n_tok) override {
    const int most = pad(rows_of(std::min(kClip, s.size())));
    e_.encoder_room((most > cap_ ? (size_t)(most - cap_) * row_bytes(f_) : 0) + (loaded_ ? 0 : weight_bytes(f_)),
                    "audio", !loaded_);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error)
    load_whole([&] { load(); });
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out;
    n_tok = 0;
    for (size_t at = 0; at < s.size(); at += kClip) n_tok += clip_rows(&s[at], std::min(kClip, s.size() - at), out);
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }

 private:
  static constexpr size_t kClip = 30 * 16000;
  static constexpr int kMel = 128, kWin = 320, kHop = 160, kFft = 512, kBins = kFft / 2 + 1;
  static constexpr int kKeys = 12, kConv = 5;  // the attention's keys (itself and 11 back), the depthwise convolution
  struct Block {
    FW up, down, qkv, out, pw1, pw2, up1, down1;
    cl_mem ff_norm = nullptr, ff_post = nullptr, attn_pre = nullptr, attn_post = nullptr, pds = nullptr, rel = nullptr;
    cl_mem conv_pre = nullptr, dw = nullptr, conv_post = nullptr, ff_norm1 = nullptr, ff_post1 = nullptr, end = nullptr;
  };
  std::vector<Block> B_;
  FW inp_, outp_;
  cl_mem outp_b_ = nullptr, ones_ = nullptr;
  struct Conv {  // 3 x 3, stride 2: [in * 9][out], and the channel norm's weights
    int in = 0, out = 0;
    std::vector<float> w, norm;
  };
  Conv c0_, c1_;
  std::vector<float> filt_, hann_, cos_, sin_;  // [kMel][kBins]; [kWin]; [kWin][kBins] twice

  static int half(int n) { return (n - 1) / 2 + 1; }
  static int mel_frames(size_t n) {
    return std::max(1, (int)(((int64_t)n + kWin / 2 - (kWin + 1)) / kHop + 1));
  }
  static int rows_of(size_t samples) { return half(half(mel_frames(samples))); }

  void build_mel() {  // the HTK mel scale over 0 .. 8000 Hz, its triangles not normalized; the window; the DFT
    std::vector<double> hz(kMel + 2);
    const double hi = 2595.0 * std::log10(1.0 + 8000.0 / 700.0);
    for (int i = 0; i < kMel + 2; ++i) hz[i] = 700.0 * (std::pow(10.0, hi * i / (kMel + 1) / 2595.0) - 1.0);
    filt_.assign((size_t)kMel * kBins, 0.0f);
    for (int m = 0; m < kMel; ++m)
      for (int k = 0; k < kBins; ++k) {
        const double f = k * 16000.0 / kFft, a = hz[m], b = hz[m + 1], c = hz[m + 2];
        if (f >= a && f <= b) filt_[(size_t)m * kBins + k] = (float)((f - a) / (b - a));
        else if (f > b && f <= c) filt_[(size_t)m * kBins + k] = (float)((c - f) / (c - b));
      }
    const double pi = 3.14159265358979323846;
    hann_.resize(kWin), cos_.resize((size_t)kWin * kBins), sin_.resize(cos_.size());
    for (int i = 0; i < kWin; ++i) {
      hann_[i] = (float)(0.5 - 0.5 * std::cos(2.0 * pi * i / kWin));
      for (int k = 0; k < kBins; ++k) {
        const double a = 2.0 * pi * (k * i % kFft) / kFft;
        cos_[(size_t)i * kBins + k] = (float)std::cos(a), sin_[(size_t)i * kBins + k] = (float)std::sin(a);
      }
    }
  }
  // the log-mel frames [T][kMel] of n samples, half a window of silence before them
  std::vector<float> mel(const float* x, size_t n, int& T) const {
    T = mel_frames(n);
    std::vector<float> out((size_t)T * kMel);
#pragma omp parallel for
    for (int t = 0; t < T; ++t) {
      float re[kBins] = {}, im[kBins] = {};
      for (int i = 0; i < kWin; ++i) {
        const int64_t at = (int64_t)t * kHop + i - kWin / 2;
        if (at < 0 || at >= (int64_t)n) continue;
        const float v = hann_[i] * x[at], *c = &cos_[(size_t)i * kBins], *s = &sin_[(size_t)i * kBins];
        for (int k = 0; k < kBins; ++k) re[k] += v * c[k], im[k] += v * s[k];
      }
      for (int k = 0; k < kBins; ++k) re[k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
      for (int m = 0; m < kMel; ++m) {
        double sum = 0.0;
        for (int k = 0; k < kBins; ++k) sum += (double)re[k] * filt_[(size_t)m * kBins + k];
        out[(size_t)t * kMel + m] = (float)std::log(std::max(sum, 0.001));
      }
    }
    return out;
  }
  // a convolution over (time, frequency), padding 1, LayerNorm over the channels (no bias), ReLU:
  // in [T][F][c.in] -> [T / 2][F / 2][c.out]
  static std::vector<float> convolve(const std::vector<float>& in, const Conv& c, int& T, int& F) {
    const int To = half(T), Fo = half(F), C = c.out;
    std::vector<float> out((size_t)To * Fo * C);
#pragma omp parallel for
    for (int r = 0; r < To * Fo; ++r) {
      float* o = &out[(size_t)r * C];
      for (int kt = 0; kt < 3; ++kt)
        for (int kf = 0; kf < 3; ++kf) {
          const int t = 2 * (r / Fo) + kt - 1, f = 2 * (r % Fo) + kf - 1;
          if (t < 0 || t >= T || f < 0 || f >= F) continue;
          const float* a = &in[((size_t)t * F + f) * c.in];
          for (int ci = 0; ci < c.in; ++ci) {
            const float v = a[ci], *w = &c.w[((size_t)ci * 9 + kt * 3 + kf) * C];
            for (int co = 0; co < C; ++co) o[co] += v * w[co];
          }
        }
      double mean = 0.0, var = 0.0;
      for (int co = 0; co < C; ++co) mean += o[co];
      mean /= C;
      for (int co = 0; co < C; ++co) var += (o[co] - mean) * (o[co] - mean);
      const double s = 1.0 / std::sqrt(var / C + 1e-6);
      for (int co = 0; co < C; ++co) o[co] = std::max(0.0f, (float)((o[co] - mean) * s * c.norm[co]));
    }
    T = To, F = Fo;
    return out;
  }

  int clip_rows(const float* x, size_t n, std::vector<float>& out) {
    int T = 0, F = kMel;
    // (a frame's features in the file's order: frequency by frequency, its channels together)
    const std::vector<float> in = convolve(convolve(mel(x, n, T), c0_, T, F), c1_, T, F);
    const int N = T, Mp = pad(N), E = n_embd, W = outp_.N;
    reserve(Mp);
    CL_CHECK(clEnqueueWriteBuffer(e_.cl_.queue, bin_, CL_TRUE, 0, in.size() * 4, in.data(), 0, nullptr, nullptr));
    gemm(bin_, inp_.K, inp_, x_, E, 0, false, Mp, N);
    rms_step(nullptr, nullptr, Clip(), B_[0].ff_norm, B_[0].up.in, N);
    for (size_t i = 0; i < B_.size(); ++i) {
      const Block &b = B_[i], *next = i + 1 < B_.size() ? &B_[i + 1] : nullptr;
      ffn(b.up, b.down, Mp, N);
      rms_step(t_, b.ff_post, b.down.out[0], b.attn_pre, b.qkv.in, N);
      gemm(hn_, E, b.qkv, h_, 3 * E, 0, false, Mp, N);
      attention(b, N);
      gemm(hn_, E, b.out, t_, E, 0, false, Mp, N);
      rms_step(t_, b.attn_post, b.out.out[0], b.conv_pre, b.pw1.in, N);
      gemm(hn_, E, b.pw1, h_, 2 * E, 0, false, Mp, N);
      convolution(b, N);
      gemm(hn_, E, b.pw2, t_, E, 0, false, Mp, N);
      rms_step(t_, nullptr, b.pw2.out[0], b.ff_norm1, b.up1.in, N);
      ffn(b.up1, b.down1, Mp, N);
      rms_step(t_, b.ff_post1, b.down1.out[0], next ? next->ff_norm : nullptr, next ? next->up.in : Clip(), N, b.end);
    }
    gemm(x_, E, outp_, t_, W, 0, false, Mp, N);
    add(t_, W, outp_b_, false, N);
    rms_rows(t_, ones_, W, hn_, N);
    gemm(hn_, W, proj_, h_, n_out, 0, false, Mp, N);
    read(h_, N, out);
    return N;
  }
  // hn_ -> t_
  void ffn(const FW& up, const FW& down, int Mp, int N) {
    gemm(hn_, n_embd, up, h_, n_ff, 0, false, Mp, N);
    cl_kernel k = kern("aud_silu");
    set_args(k, 0, h_, up.out[0].lo, up.out[0].hi, down.in.lo, down.in.hi);
    size_t g[2] = {(size_t)n_ff, (size_t)N};
    e_.run(d_.bias, k, 2, g, nullptr);
    gemm(h_, n_ff, down, t_, n_embd, 0, false, Mp, N);
  }
  void attention(const Block& b, int N) {  // h_ [q | k | v] -> hn_
    const int D = n_embd / n_head;
    cl_kernel k = kern("aud_attn", "-DAD=" + std::to_string(D) + " -DAW=" + std::to_string(kKeys));
    const float ln2 = std::log(2.0f), qs = 1.0f / std::sqrt((float)D) / ln2;
    const float ks = std::log(1.0f + std::exp(1.0f)) / ln2, cap = 50.0f;
    const Clip *o = b.qkv.out, &n = b.out.in;
    const F8 cl = {{o[0].lo, o[0].hi, o[1].lo, o[1].hi, o[2].lo, o[2].hi, n.lo, n.hi}};
    set_args(k, 0, h_, n_head, b.rel, b.pds, qs, ks, cap, cl, hn_);
    size_t g[2] = {(size_t)n_head * 16, (size_t)N}, lw[2] = {16, 1};
    e_.run(d_.attn, k, 2, g, lw);
  }
  void convolution(const Block& b, int N) {  // h_ [a | b] -> hn_
    cl_kernel k = kern("aud_conv", "-DVE=" + std::to_string(n_embd) + " -DAUD_CONV=" + std::to_string(kConv));
    const Clip &c = b.pw1.out[0], &n = b.pw2.in;
    set_args(k, 0, h_, b.dw, c.lo, c.hi, b.conv_post, n.lo, n.hi, eps, hn_);
    size_t g[2] = {256, (size_t)N}, lw[2] = {256, 1};
    e_.run("aud_conv", k, 2, g, lw);
  }

  void drop_load() override {
    for (Block& b : B_)
      drop({&b.up, &b.down, &b.qkv, &b.out, &b.pw1, &b.pw2, &b.up1, &b.down1},
           {&b.ff_norm, &b.ff_post, &b.attn_pre, &b.attn_post, &b.pds, &b.rel, &b.conv_pre, &b.dw, &b.conv_post,
            &b.ff_norm1, &b.ff_post1, &b.end});
    B_.clear();
    drop({&inp_, &outp_, &proj_}, {&outp_b_, &ones_});
  }
  Conv conv(const std::string& n) const {
    Conv c;
    const std::vector<float> v = host(n + ".weight");  // [out][in][3 (time)][3 (frequency)]
    c.in = (int)f_.get(n + ".weight").dims[2], c.out = (int)f_.get(n + ".weight").dims[3];
    c.norm = host(n + ".norm.weight");
    if ((int)c.norm.size() != c.out) throw std::runtime_error("mmproj: " + n + "'s norm is not a weight a channel");
    c.w.resize(v.size());
    const size_t K = (size_t)c.in * 9;
    for (int o = 0; o < c.out; ++o)
      for (size_t i = 0; i < K; ++i) c.w[i * c.out + o] = v[o * K + i];
    return c;
  }
  void load() {
    if (loaded_) return;
    const int E = n_embd, F = n_ff, R = kKeys + 1;
    c0_ = conv("a.conv1d.0"), c1_ = conv("a.conv1d.1");
    inp_ = f16("a.input_projection.weight");
    std::vector<float> pe((size_t)R * E);  // sinusoidal relative positions kKeys .. 0
    const float step = std::log(10000.0f) / std::max(E / 2 - 1, 1);
    for (int r = 0; r < R; ++r)
      for (int i = 0; i < E / 2; ++i) {
        const float a = (float)(kKeys - r) * std::exp(-(float)i * step);
        pe[(size_t)r * E + i] = std::sin(a), pe[(size_t)r * E + E / 2 + i] = std::cos(a);
      }
    for (int il = 0; il < n_layer; ++il) {
      const std::string p = "a.blk." + std::to_string(il) + ".";
      Block& b = B_.emplace_back();  // (in the list at once: a load that fails here drops it too)
      b.up = stacked(p, {"ffn_up"}, F, E, F, E), b.down = stacked(p, {"ffn_down"}, E, F, E, F);
      b.up1 = stacked(p, {"ffn_up_1"}, F, E, F, E), b.down1 = stacked(p, {"ffn_down_1"}, E, F, E, F);
      b.qkv = stacked(p, {"attn_q", "attn_k", "attn_v"}, E, E, E, E), b.out = stacked(p, {"attn_out"}, E, E, E, E);
      b.pw1 = stacked(p, {"conv_pw1"}, 2 * E, E, 2 * E, E), b.pw2 = stacked(p, {"conv_pw2"}, E, E, E, E);
      b.ff_norm = vec(p + "ffn_norm.weight", E), b.ff_post = vec(p + "ffn_post_norm.weight", E, 0.5f);
      b.ff_norm1 = vec(p + "ffn_norm_1.weight", E), b.ff_post1 = vec(p + "ffn_post_norm_1.weight", E, 0.5f);
      b.attn_pre = vec(p + "attn_pre_norm.weight", E), b.attn_post = vec(p + "attn_post_norm.weight", E);
      b.pds = vec(p + "per_dim_scale.weight", E / n_head), b.end = vec(p + "ln2.weight", E);
      // (the file's two names are swapped: conv_norm is the norm before the convolution module)
      b.conv_pre = vec(p + "conv_norm.weight", E), b.conv_post = vec(p + "norm_conv.weight", E);
      b.dw = vec(p + "conv_dw.weight", E * kConv);
      const std::vector<float> kr = host(p + "attn_k_rel.weight");  // (the positions' projection is a constant)
      if (kr.size() != (size_t)E * E) throw std::runtime_error("mmproj: " + p + "attn_k_rel is not square");
      std::vector<float> rel((size_t)R * E);
#pragma omp parallel for
      for (int i = 0; i < R * E; ++i) {
        double s = 0.0;
        for (int j = 0; j < E; ++j) s += (double)kr[(size_t)(i % E) * E + j] * pe[(size_t)(i / E) * E + j];
        rel[i] = (float)s;
      }
      b.rel = f32(rel);
    }
    outp_ = f16("a.pre_encode.out.weight");
    outp_b_ = vec("a.pre_encode.out.bias", outp_.N);
    ones_ = f32(std::vector<float>(outp_.N, 1.0f));  // (the RMS norm before the projection has no weights)
    proj_ = f16("mm.a.input_projection.weight");
    if (B_.empty()) throw std::runtime_error("mmproj: a Gemma 4 audio encoder without layers");
    loaded_ = true;
  }
  void reserve(int Mp) {  // (grown as needed: the smaller set released first)
    if (Mp <= cap_) return;
    const size_t M = Mp, E = n_embd, W = std::max<size_t>(E, outp_.N);
    cap_ = 0;  // (none held until all are made)
    for (cl_mem* m : {&bin_, &x_, &hn_, &t_, &h_}) e_.free_buf(*m);
    bin_ = e_.buf(M * inp_.K * 4);
    x_ = e_.buf(M * E * 4);
    for (cl_mem* m : {&hn_, &t_}) *m = e_.buf(M * W * 4);
    h_ = e_.buf(M * std::max<size_t>({(size_t)n_ff, 3 * E, (size_t)n_out}) * 4);
    cap_ = Mp;
  }
};

class AudioGemma4U : public Gemma4AudioEncoder {
 public:
  AudioGemma4U(const std::string& path, Engine& eng) : Gemma4AudioEncoder(path, eng, "the audio embedder (Gemma 4)") {
    if (!usable(f_)) throw std::runtime_error("mmproj: this Gemma 4 audio projector's shape is not supported");
    frame_ = (int)f_.get("mm.a.input_projection.weight").dims[0];
  }
  static bool usable(const GgufFile& g) {
    if (g.get_str("clip.audio.projector_type") != "gemma4ua") return false;
    const GgufTensor* t = g.find("mm.a.input_projection.weight");
    return t && t->dims.size() == 2 && t->dims[0] > 0 && t->dims[0] % 16 == 0 && t->dims[1] > 0 && t->dims[1] % 16 == 0;
  }
  static size_t gpu_bytes(const GgufFile& g) {
    const auto& d = g.get("mm.a.input_projection.weight").dims;
    return enc_weight_bytes(g, {"mm.a."}, {}) + kRows * (d[0] + d[1]) * 4;
  }
  size_t token_count(size_t samples) const override { return (samples + frame_ - 1) / frame_; }
  std::vector<float> encode(const std::vector<float>& s, int& n_tok) override {
    if (!loaded_) e_.encoder_room(gpu_bytes(f_), "audio", true);
    const zrt::OomThrows oom;  // (no GPU memory: this request's error)
    load_whole([&] { load(); });
    const auto t0 = std::chrono::steady_clock::now();
    n_tok = (int)token_count(s.size());
    std::vector<float> out, in;
    for (int at = 0; at < n_tok; at += (int)kRows) {
      const int N = std::min((int)kRows, n_tok - at);
      in.assign((size_t)N * frame_, 0.0f);
#pragma omp parallel for
      for (int t = 0; t < N; ++t) {  // (the last frame filled with silence)
        const size_t o = (size_t)(at + t) * frame_;
        double ss = 0.0;
        for (size_t i = 0; i < (size_t)frame_ && o + i < s.size(); ++i) ss += (double)s[o + i] * s[o + i];
        const float r = (float)(1.0 / std::sqrt(ss / frame_ + eps));
        for (size_t i = 0; i < (size_t)frame_ && o + i < s.size(); ++i) in[(size_t)t * frame_ + i] = s[o + i] * r;
      }
      CL_CHECK(clEnqueueWriteBuffer(e_.cl_.queue, bin_, CL_TRUE, 0, in.size() * 4, in.data(), 0, nullptr, nullptr));
      gemm(bin_, frame_, proj_, o_, n_out, 0, false, pad(N), N);
      read(o_, N, out);
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }

 private:
  static constexpr size_t kRows = 1024;  // rows a launch (41 s)
  int frame_ = 640;
  void drop_load() override { drop({&proj_}, {&bin_, &o_}); }
  void load() {
    if (loaded_) return;
    proj_ = f16("mm.a.input_projection.weight");
    bin_ = e_.buf(kRows * frame_ * 4);
    o_ = e_.buf(kRows * n_out * 4);
    loaded_ = true;
  }
};
