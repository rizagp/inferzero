// Whisper's encoder on the GPU: a description for the shared encoder (zero/encoder.h, Desc::joined) and what comes
// before and after its layers. A window's log-mel -> conv1 + GELU -> conv2 (stride 2) + GELU + positions, as im2col
// and the int8 GEMM -> the layers (pre-LayerNorm, q / k / v with bias, attention over the whole window, GELU FFN) ->
// the last LayerNorm. zero/whisper_engine.h runs it, or the NPU's (zero/npu/whisper_npu.h) in its place.
// docs/whisper-native.md.
#pragma once
#include "../src/whisper.h"
#include "encoder.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

// The CTranslate2 file's f16 variables as the engine's buffers and Q8_0 weights
struct WhisperWeights {
  Engine& e;
  const whisper::Model& m;

  cl_mem half(const std::string& name) const {
    const whisper::Ct2Var& v = f16(name);
    // (64 bytes of slack after the data, zeros, not the file's next bytes: the last variable's copy read past the
    //  file's mapping when it ended within 64 bytes of a page, audit 2026-11-18)
    std::vector<uint8_t> h((size_t)v.bytes + 64, 0);
    memcpy(h.data(), v.data, v.bytes);
    return e.buf(h.size(), h.data());
  }
  cl_mem f32(const std::string& name) const {  // (a norm's or a bias's vector; the f16 values are exact in f32)
    const whisper::Ct2Var& v = f16(name);
    std::vector<float> h(v.count());
    for (size_t i = 0; i < h.size(); ++i) h[i] = whisper::h2f(((const uint16_t*)v.data)[i]);
    return e.buf(h.size() * 4, h.data());
  }
  // a matrix [N][K] as the Q8_0 GEMM form, rows padded to Np with zeros
  // (raw: its raw Q8_0 rows kept too, for the GEMVs of the decoder's passes of 1-8 rows; the encoder never runs them)
  GpuWeight matrix(const std::string& name, int Np = 0, bool raw = false) const {
    const whisper::Ct2Var& v = f16(name);
    const int N = v.shape[0], K = (int)(v.count() / N);
    return q8(name, v, N, K, Np ? Np : N, K, raw);
  }
  // a convolution weight [N][C][3] as [N][C * 3] (K padded to Kp)
  GpuWeight conv(const std::string& name, int Kp) const {
    const whisper::Ct2Var& v = f16(name);
    if (v.shape.size() != 3) throw std::runtime_error("whisper: " + name + " is not a [N][C][3] convolution");
    return q8(name, v, v.shape[0], v.shape[1] * v.shape[2], v.shape[0], Kp, false);
  }

 private:
  const whisper::Ct2Var& f16(const std::string& name) const {
    const whisper::Ct2Var& v = m.file->get(name);
    if (v.dtype != 4) throw std::runtime_error("whisper: " + name + " is not f16");
    return v;
  }
  GpuWeight q8(const std::string& name, const whisper::Ct2Var& v, int N, int K, int Np, int Kp, bool raw) const {
    // (K <= Kp, N <= Np: conv1's K padded to 512 wrote past the rows for a model of more than 170 mel bins, audit
    //  2026-11-18)
    if (Np % 16 || Kp % 256 || K > Kp || N > Np || K <= 0 || N <= 0)
      throw std::runtime_error("whisper: " + name + " does not fit the GEMM tiles");
    std::vector<float> f((size_t)Np * Kp, 0.0f);
#pragma omp parallel for
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) f[(size_t)n * Kp + k] = whisper::h2f(((const uint16_t*)v.data)[(size_t)n * K + k]);
    const std::vector<uint8_t> rows = quantize_rows_q8_0(f.data(), Np, Kp);
    GpuWeight w = e.make_weight(GGML_Q8_0, rows.data(), rows.size(), Np, Kp);
    if (!raw) e.free_buf(w.raw);
    return w;
  }
};

class WhisperEncoder : public Encoder {
 public:
  static constexpr int kConv1K = 512;  // (conv1's rows, 3 x the mel bins, padded to whole superblocks)
  static int pad16(int n) { return (n + 15) / 16 * 16; }
  static int ffn_width(const whisper::Model& m) {
    return m.file->get("encoder/layer_0/ffn/linear_0/weight").shape[0];
  }
  // the most values one of its products reads: 3,008 rows of conv1, 1,504 of conv2 (3 D) and of the FFN's second
  // matrix (F)
  static size_t activations(const whisper::Model& m) {
    const size_t D = m.hp.d, F = ffn_width(m), A = pad16(m.hp.n_audio_ctx), T = pad16(whisper::kWindowFrames);
    return std::max({T * kConv1K, A * 3 * D, A * F, T * D});
  }

  // out: the encoder's output rows, f32 [pad16(n_audio_ctx)][d]; q2_from: the layers from this one on in two int8
  // passes (ARC_WH_Q2); loaded(l): layer l's weights are on the GPU
  WhisperEncoder(const whisper::Model& m, Engine& eng, cl_mem out, int q2_from, const std::function<void(int)>& loaded)
      : Encoder(eng, {"the speech encoder (Whisper)", "enc_gemm", "enc_attn", "ln_quant", "gelu_quant", "bias_res", 2,
                      false, false, true}),
        w_{eng, m}, mels_(m.hp.n_mels) {
    n_embd = m.hp.d, n_ff = ffn_width(m), n_layer = m.hp.enc_layers, n_head = m.hp.n_head;
    eps = 1e-5f;
    q2_from_ = q2_from;
    hn_ = out;
    load(loaded);
    const int D = n_embd, A = pad16(m.hp.n_audio_ctx), T = pad16(whisper::kWindowFrames);
    mel_ = e_.buf((size_t)mels_ * whisper::kWindowFrames * 4);
    col_ = e_.buf(std::max((size_t)T * kConv1K, (size_t)A * 3 * D) * 4);
    h1_ = e_.buf((size_t)T * D * 4);
    for (cl_mem* b : {&x_, &o_, &y_}) *b = e_.buf((size_t)A * D * 4);
    h_ = e_.buf((size_t)A * std::max(3 * D, n_ff) * 4);
    for (cl_mem* b : {&q_, &k_, &v_}) *b = e_.buf((size_t)n_head * A * 64 * 2 + 4096);
  }

  // the first T frames of a window (mel [bins][kWindowFrames]) -> A = T / 2 positions in `out`, the rows up to
  // pad16(A) as zeros
  void encode(const float* mel, int T, int A) {
    const int D = n_embd, C = mels_, W = whisper::kWindowFrames, Tp = pad16(T), Ap = pad16(A);
    if (T == W) {
      CL_CHECK(clEnqueueWriteBuffer(e_.cl_.queue, mel_, CL_FALSE, 0, (size_t)C * T * 4, mel, 0, nullptr, nullptr));
    } else {  // (the part's frames, rows of T)
      std::vector<float> m((size_t)C * T);
      for (int c = 0; c < C; ++c) memcpy(&m[(size_t)c * T], mel + (size_t)c * W, (size_t)T * 4);
      CL_CHECK(clEnqueueWriteBuffer(e_.cl_.queue, mel_, CL_TRUE, 0, m.size() * 4, m.data(), 0, nullptr, nullptr));
    }
    {  // conv1 + GELU
      cl_kernel k = wk("wh_im2col1");
      int c = C, t = T, kp = kConv1K;
      set_args(k, 0, mel_, c, t, kp, col_);
      size_t g[2] = {(size_t)kConv1K, (size_t)Tp};
      e_.run("im2col1", k, 2, g, nullptr);
      e_.quant_rows(col_, kConv1K, Tp, T, 1);
      product(conv1_, h1_, D, 0, Tp, false);
      conv_gelu(h1_, conv1_b_, Tp, nullptr);
    }
    {  // conv2 + GELU + positions
      cl_kernel k = wk("wh_im2col2");
      int t = T, d = D, a = A;
      set_args(k, 0, h1_, t, d, a, col_);
      size_t g[2] = {(size_t)3 * D, (size_t)Ap};
      e_.run("im2col2", k, 2, g, nullptr);
      e_.quant_rows(col_, 3 * D, Ap, A, 1);
      product(conv2_, x_, D, 0, Ap, false);
      conv_gelu(x_, conv2_b_, A, pos_);
    }
    if (watch_layers()) layer_out(-1, A);
    if (own_loop()) own_layers(Ap, A);
    else run_layers(Ap, A, std::vector<Span>(1, Span{0, A}), 4);
    cl_kernel k = wk("wh_layernorm");
    int d = D, mv = A;
    set_args(k, 0, x_, d, mv, ln_w_, ln_b_, hn_);
    size_t g[2] = {256, (size_t)Ap}, l[2] = {256, 1};
    e_.run("layernorm", k, 2, g, l);
  }

  // ARC_WH_SHARED=0: the encoder's layers through the loop they had before zero/encoder.h's, and the decoder's small
  // steps in launches of their own (zero/whisper_engine.h): the same values, until the GPUs have shown it
  static bool own_loop() {
    static const bool own = getenv("ARC_WH_SHARED") && atoi(getenv("ARC_WH_SHARED")) == 0;
    return own;
  }

 private:
  WhisperWeights w_;
  int mels_;
  FW conv1_, conv2_;
  cl_mem conv1_b_ = nullptr, conv2_b_ = nullptr, pos_ = nullptr, ln_w_ = nullptr, ln_b_ = nullptr;
  cl_mem mel_ = nullptr, col_ = nullptr, h1_ = nullptr;

  static FW rows(const GpuWeight& q) {
    FW w;
    w.q8 = q, w.N = q.N, w.K = q.K;
    return w;
  }
  void load(const std::function<void(int)>& loaded) {
    conv1_ = rows(w_.conv("encoder/conv1/weight", kConv1K));
    conv1_b_ = w_.half("encoder/conv1/bias");
    conv2_ = rows(w_.conv("encoder/conv2/weight", 3 * n_embd));
    conv2_b_ = w_.half("encoder/conv2/bias");
    pos_ = w_.half("encoder/position_encodings/encodings");
    for (int il = 0; il < n_layer; ++il) {
      const std::string p = "encoder/layer_" + std::to_string(il) + "/", a = p + "self_attention/", f = p + "ffn/";
      Layer& l = L_.emplace_back();
      l.ln1w = w_.f32(a + "layer_norm/gamma");
      l.ln1b = w_.f32(a + "layer_norm/beta");
      l.qkv = rows(w_.matrix(a + "linear_0/weight"));
      l.qkv_b = w_.half(a + "linear_0/bias");  // (f16: wh_qkv_split's)
      l.out = rows(w_.matrix(a + "linear_1/weight"));
      l.out_b = w_.f32(a + "linear_1/bias");
      l.ln2w = w_.f32(f + "layer_norm/gamma");
      l.ln2b = w_.f32(f + "layer_norm/beta");
      l.up = rows(w_.matrix(f + "linear_0/weight"));
      l.up_b = w_.f32(f + "linear_0/bias");
      l.down = rows(w_.matrix(f + "linear_1/weight"));
      l.down_b = w_.f32(f + "linear_1/bias");
      loaded(il);
    }
    ln_w_ = w_.half("encoder/layer_norm/gamma");
    ln_b_ = w_.half("encoder/layer_norm/beta");
  }
  void drop_load() override {}  // (a load that fails ends the engine it is on, and its buffers with it)

  cl_kernel wk(const char* name) { return e_.kernel("wh", "", name); }
  // y = gelu(y + b), + pos when given
  void conv_gelu(cl_mem y, cl_mem b, int M, cl_mem pos) {
    cl_kernel k = wk("wh_bias_gelu");
    int n = n_embd, wp = pos ? 1 : 0;
    set_args(k, 0, y, n, b, pos ? pos : b, wp);
    size_t g[2] = {(size_t)n, (size_t)M};
    e_.run("bias_gelu", k, 2, g, nullptr);
  }
  void heads(const Layer& l, int Mp, int) override {  // (no positions of its own: they are in the rows)
    cl_kernel k = wk("wh_qkv_split");
    int d = n_embd, mp = Mp;
    set_args(k, 0, h_, l.qkv_b, d, mp, q_, k_, v_);
    size_t g[2] = {(size_t)n_embd, (size_t)Mp};
    e_.run("qkv_split", k, 2, g, nullptr);
  }
  bool kind_xmx() const override { return true; }

  // (checks: WH_DUMP_DIR=<folder> writes the residual stream after each layer, L<n>.bin from 1 on, L-1: after the
  //  convolutions)
  static const char* dump_dir() {
    static const char* dir = getenv("WH_DUMP_DIR");
    return dir;
  }
  bool watch_layers() const override { return dump_dir() != nullptr; }
  void layer_out(int il, int N) override {
    std::vector<float> o((size_t)N * n_embd);
    CL_CHECK(clEnqueueReadBuffer(e_.cl_.queue, x_, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
    std::ofstream(std::string(dump_dir()) + "/L" + std::to_string(il < 0 ? -1 : il + 1) + ".bin", std::ios::binary)
        .write((const char*)o.data(), (std::streamsize)(o.size() * 4));
  }

  // the layers' loop from before zero/encoder.h ran them (ARC_WH_SHARED=0)
  void own_layers(int Ap, int A) {
    const int D = n_embd, F = n_ff;
    cl_mem pend = nullptr;  // (the FFN's last bias: its residual is added by the next layer's first LayerNorm)
    for (int il = 0; il < n_layer; ++il) {
      const Layer& l = L_[il];
      const bool two = il >= q2_from_;
      e_.ln_res_quant("ln_quant", x_, pend ? y_ : nullptr, pend, D, Ap, A, l.ln1w, l.ln1b);
      product(l.qkv, h_, 3 * D, 0, Ap, two);
      heads(l, Ap, A);
      gemm::VitAttnIn a;
      a.q = q_, a.k = k_, a.v = v_, a.out = o_;
      a.n = A, a.Mp = Ap, a.nh = n_head, a.hd = 64, a.kind_xmx = true;
      e_.vit_attention("enc_attn", a);
      e_.quant_rows(o_, D, Ap, A, 1);
      product(l.out, y_, D, 0, Ap, two);
      e_.ln_res_quant("ln_quant", x_, y_, l.out_b, D, Ap, A, l.ln2w, l.ln2b);
      product(l.up, h_, F, 0, Ap, two);
      e_.bias_gelu_quant("gelu_quant", h_, l.up_b, F, Ap, A);
      product(l.down, y_, D, 0, Ap, two);
      pend = l.down_b;
    }
    res_b_ = pend;
    settle(A);
  }
};
