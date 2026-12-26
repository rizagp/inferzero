// Whisper on an Arc GPU: src/whisper.h's Backend on an Engine without a language model (zero/engine.h Bare). Its
// matrices are the shared layer's Q8_0 weights (make_weight) and its products linear() (zero/gemm/layer.h: the prompt
// tile, on XMX where the GPU has it, and the GEMVs of 1-8 rows), the activations int8 with a scale per 32 values. The
// encoder is a description for the shared one (zero/audio_whisper.h, zero/encoder.h); the decoder is here, its
// embeddings, attention and keys / values in zero/kernels/whisper.cl.
// The decoder runs every token through the same products with the rows padded to 16 (its weights are read once per
// pass: beams and samples share it). docs/whisper-native.md.
#pragma once
#include "../src/load_progress.h"
#include "../src/quants.h"
#include "../src/whisper.h"
#include "audio_whisper.h"
#include "engine.h"
#include "npu/whisper_npu.h"
#include <chrono>

class WhisperEngine : public whisper::Backend {
 public:
  // npu: the encoder on the NPU (zero/npu/whisper_npu.h), the decoder here
  WhisperEngine(const whisper::Model& m, const std::string& kernel_dir = "zero/kernels", int max_seq = 5, bool npu = false)
      : e_(options(kernel_dir, npu), {"whisper", WhisperEncoder::activations(m), q2_env() < 1 << 30}), m_(m), hp_(m.hp),
        max_seq_(std::max(1, max_seq)) {
    init(m, npu);
  }

 private:
  Engine e_;
  static EngineOptions options(const std::string& kernel_dir, bool npu) {
    // (the NPU's driver is a second Level Zero driver: Level Zero initialized for every type before the GPU runtime,
    //  which asks for GPUs only)
    if (npu && ze_load()) zeInit(0);
    EngineOptions o;
    o.kernel_dir = kernel_dir;
    o.side = true;
    return o;
  }
  // ARC_WH_Q2=n: the encoder's layers from n on run their products in two int8 passes (the value, then its rounding
  // residual): the last layers carry rows with very large activations that one pass rounds too coarsely
  static int q2_env() { return getenv("ARC_WH_Q2") ? atoi(getenv("ARC_WH_Q2")) : 1 << 30; }

  void init(const whisper::Model& m, bool npu) {
    const auto t0 = std::chrono::steady_clock::now();
    e_.profile = getenv("ARC_PROF") && atoi(getenv("ARC_PROF")) != 0;
    const int D = hp_.d, A = hp_.n_audio_ctx;
    Ap_ = (A + 15) / 16 * 16;
    Vp_ = (hp_.n_vocab + 15) / 16 * 16;
    const int F = F_ = WhisperEncoder::ffn_width(m);
    // weights: Q8_0 GEMM form; biases f16 (the encoder's only when it runs here)
    const double nl = (npu ? 0 : hp_.enc_layers) + hp_.dec_layers;  // (the scripts' progress bar: layers loaded)
    const char* what = "loading Whisper";
    loadp::step(what, 0, nl);
    hn_ = buf((size_t)Ap_ * D * 4);
    if (!npu)
      enc_ = std::make_unique<WhisperEncoder>(m, e_, hn_, q2_from_, [&](int l) { loadp::step(what, l + 1, nl); });
    for (int l = 0; l < hp_.dec_layers; ++l) {
      const std::string p = "decoder/layer_" + std::to_string(l) + "/";
      DecL L;
      L.ln1g = w_.f32(p + "self_attention/layer_norm/gamma");
      L.ln1b = w_.f32(p + "self_attention/layer_norm/beta");
      L.qkv = w_.matrix(p + "self_attention/linear_0/weight", 0, true);
      L.qkv_b = w_.half(p + "self_attention/linear_0/bias");
      L.out = w_.matrix(p + "self_attention/linear_1/weight", 0, true);
      L.out_b = w_.f32(p + "self_attention/linear_1/bias");
      L.ln2g = w_.f32(p + "attention/layer_norm/gamma");
      L.ln2b = w_.f32(p + "attention/layer_norm/beta");
      L.cq = w_.matrix(p + "attention/linear_0/weight", 0, true);
      L.cq_b = w_.half(p + "attention/linear_0/bias");
      L.ckv = w_.matrix(p + "attention/linear_1/weight");
      L.ckv_b = w_.half(p + "attention/linear_1/bias");
      L.cout = w_.matrix(p + "attention/linear_2/weight", 0, true);
      L.cout_b = w_.f32(p + "attention/linear_2/bias");
      L.ln3g = w_.f32(p + "ffn/layer_norm/gamma");
      L.ln3b = w_.f32(p + "ffn/layer_norm/beta");
      L.fc1 = w_.matrix(p + "ffn/linear_0/weight", 0, true);
      L.fc1_b = w_.f32(p + "ffn/linear_0/bias");
      L.fc2 = w_.matrix(p + "ffn/linear_1/weight", 0, true);
      L.fc2_b = w_.f32(p + "ffn/linear_1/bias");
      L.ck16 = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);  // (the window's keys / values, f16, head-major)
      L.cv16 = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);
      L.ck16b = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);
      L.cv16b = buf((size_t)hp_.n_head * Ap_ * 64 * 2 + 64);
      dec_.push_back(L);
      loadp::step(what, (npu ? 0 : hp_.enc_layers) + l + 1, nl);
    }
    // (one f32 buffer for every layer's cross keys / values before wh_ckv_pack makes them f16: it was one per layer,
    //  0.46 GiB for large-v3's 32; the layers are packed one after the other on the in-order queue)
    ckv_buf_ = buf((size_t)Ap_ * 2 * D * 4);
    dec_lng_ = w_.f32("decoder/layer_norm/gamma");
    dec_lnb_ = w_.f32("decoder/layer_norm/beta");
    emb_ = w_.half("decoder/embeddings/weight");
    dec_pos_ = w_.half("decoder/position_encodings/encodings");
    head_ = w_.matrix("decoder/embeddings/weight", Vp_, true);  // (tied: the output head, rows padded to 16s)
    // the decoder: a KV cache per sequence, row inputs, logits
    if (hp_.n_text_ctx < 1 || hp_.n_text_ctx > 448)  // (wh_self_attn's scores: __local float sc[448])
      throw std::runtime_error("whisper: more than 448 text positions is not supported");
    kc_ = buf((size_t)max_seq_ * hp_.dec_layers * hp_.n_text_ctx * D * 4);
    vc_ = buf((size_t)max_seq_ * hp_.dec_layers * hp_.n_text_ctx * D * 4);
    const int maxR = (hp_.n_text_ctx + 15) / 16 * 16;
    x_ = buf((size_t)maxR * D * 4);
    qkv_ = buf((size_t)maxR * 3 * D * 4);
    att_ = buf((size_t)maxR * D * 4);
    y_ = buf((size_t)maxR * D * 4);
    ff_ = buf((size_t)maxR * F * 4);
    rtok_ = buf((size_t)maxR * 4);
    rseq_ = buf((size_t)maxR * 4);
    rpos_ = buf((size_t)maxR * 4);
    logits_ = buf((size_t)maxR * Vp_ * 4);
    {  // the split cross-attention's partial results (whisper.cl wh_cross_part)
      const size_t parts = (size_t)hp_.n_head * ((A + 191) / 192) * maxR;
      pm_ = buf(parts * 4);
      pl_ = buf(parts * 4);
      po_ = buf(parts * 64 * 4);
    }
    if (cross_fa()) fa_part_ = buf((size_t)8 * hp_.n_head * 64 * (64 + 2) * 4);
    hmap_ = buf((size_t)hp_.n_head * 4);
    no_save_ = buf((size_t)hp_.n_head * 4);
    {
      std::vector<int> none(hp_.n_head, -1);
      clEnqueueWriteBuffer(cl_.queue, no_save_, CL_TRUE, 0, none.size() * 4, none.data(), 0, nullptr, nullptr);
    }
    lens_.assign(max_seq_, 0);
    if (npu) {
      npu_ = std::make_unique<WhisperNpuEncoder>(m);
      h16_ = buf((size_t)A * D * 2 + 64);
    }
    load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

 public:
  double load_ms = 0, npu_ms = 0;  // (npu_ms: the NPU encoder's time)
  const size_t& gpu_bytes = e_.gpu_bytes;
  const WhisperNpuEncoder* npu() const { return npu_.get(); }
  const std::map<std::string, double>& prof_ms = e_.prof_ms;  // (ARC_PROF=1: GPU time per kernel name)
  const std::map<std::string, int>& prof_n = e_.prof_n;       // (... and launches)

  // ---------------------------------------------------------------- Backend
  void encode(const float* mel) override { encode_frames(mel, whisper::kWindowFrames, false, false); }
  // a part of the window for its language (its first `frames` frames, silence after them), into the second keys /
  // values, which the decoder reads until part_done() (the window's stay). short_context: the encoder on the first
  // 10 s of the window only (the part + 0.5 s when longer), ~1/4 of the work; the NPU's graphs have the whole
  // window's shape. Returns whether the context was the whole window
  bool encode_part(const float* mel, int frames, bool short_context) override {
    return encode_frames(mel, frames, true, short_context);
  }
  void part_done() override { part_ = false; }

  bool encode_frames(const float* mel, int frames, bool part, bool short_context) {
    const int D = hp_.d, W = whisper::kWindowFrames;
    // (the part alone, without the silence after it, came out English for most Indonesian utterances; with 10 s of
    //  context, a few low-confidence ones; whisper.h checks those on the whole window)
    const int A = short_context && !npu_ ? std::clamp(std::max((frames + 1) / 2 + 25, 500), 16, hp_.n_audio_ctx)
                                         : hp_.n_audio_ctx;
    const int Ap = (A + 15) / 16 * 16, T = std::min(W, 2 * A);
    part_ = part;
    part_a_ = A;
    if (npu_) {  // the encoder on the NPU; its output here for the cross-attention keys / values
      const auto t0 = std::chrono::steady_clock::now();
      const uint16_t* h = npu_->encode(mel);
      npu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, h16_, CL_FALSE, 0, (size_t)A * D * 2, h, 0, nullptr, nullptr));
      cl_kernel k = wk("wh_h2f");
      int d = D, a = A;
      set_args(k, 0, h16_, d, a, hn_);
      size_t g[2] = {(size_t)D, (size_t)Ap_};
      run("h2f", k, 2, g, nullptr);
      cross_kv(A, Ap_, part);
      return true;
    }
    enc_->encode(mel, T, A);
    two_ = q2_from_ <= hp_.enc_layers;  // (the cross-attention keys / values from the last layer's output too)
    cross_kv(A, Ap, part);
    return A == hp_.n_audio_ctx;
  }
  // the decoder layers' cross-attention keys / values of this window (or part: the second ones), from the encoder
  // output in hn_ (A positions, Ap rows); packed with the window's row stride either way
  void cross_kv(int A, int Ap, bool part) {
    const int D = hp_.d;
    e_.quant_rows(hn_, D, Ap, A, 1);
    for (DecL& L : dec_) {
      gemm(L.ckv, Ap, ckv_buf_, 2 * D);
      cl_kernel k = wk("wh_ckv_pack");
      int d = D, ap = Ap_;
      set_args(k, 0, ckv_buf_, L.ckv_b, d, ap, part ? L.ck16b : L.ck16, part ? L.cv16b : L.cv16);
      size_t g[2] = {(size_t)D, (size_t)A};
      run("ckv_pack", k, 2, g, nullptr);
    }
    two_ = false;
    collect();
  }
  // the encoder output (after the final LayerNorm) of the last window, [n_audio_ctx][d] f32 (checks)
  std::vector<float> encoder_output() {
    std::vector<float> o((size_t)hp_.n_audio_ctx * hp_.d);
    clEnqueueReadBuffer(cl_.queue, hn_, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr);
    return o;
  }

  void reset(int n) override {
    if (n > max_seq_) throw std::runtime_error("whisper: more decoder sequences than the engine holds");
    n_seq_ = n;
    std::fill(lens_.begin(), lens_.end(), 0);
  }
  void copy(int dst, int src) override {
    if (dst == src) return;
    cl_kernel k = wk("wh_kv_copy");
    int d = dst, s = src, L = hp_.dec_layers, ctx = hp_.n_text_ctx, len = lens_[src], D = hp_.d;
    set_args(k, 0, d, s, L, ctx, len, D, kc_, vc_);
    size_t g[2] = {(size_t)D, (size_t)ctx * L};
    run("kv_copy", k, 2, g, nullptr);
    lens_[dst] = lens_[src];
  }
  void append(int s, const int* tok, int n, int rows, float* logits) override {
    std::vector<int> seq(n, s), pos(n);
    for (int i = 0; i < n; ++i) pos[i] = lens_[s] + i;
    forward(tok, seq.data(), pos.data(), n, rows, logits, nullptr, nullptr);
    lens_[s] += n;
  }
  void append_batch(const int* seqs, const int* tok, int k, float* logits, int n_vocab) override {
    (void)n_vocab;
    std::vector<int> pos(k);
    for (int i = 0; i < k; ++i) pos[i] = lens_[seqs[i]];
    forward(tok, seqs, pos.data(), k, k, logits, nullptr, nullptr);
    for (int i = 0; i < k; ++i) ++lens_[seqs[i]];
  }
  void cross_attention(const int* tok, int n, const std::vector<std::pair<int, int>>& heads, std::vector<float>& scores,
                       std::vector<float>& p) override {
    reset(1);
    std::vector<float> lg((size_t)n * hp_.n_vocab);
    std::vector<int> seq(n, 0), pos(n);
    for (int i = 0; i < n; ++i) pos[i] = i;
    forward(tok, seq.data(), pos.data(), n, n, lg.data(), &heads, &scores);
    lens_[0] = n;
    p.assign(n > 0 ? n - 1 : 0, 0.0f);
#pragma omp parallel  // (the rows are independent: each the same arithmetic on its own thread)
    {
      std::vector<float> lp;
#pragma omp for schedule(static)
      for (int i = 0; i < n - 1; ++i) {
        whisper::log_softmax(&lg[(size_t)i * hp_.n_vocab], hp_.n_vocab, lp);
        p[i] = std::exp(lp[tok[i + 1]]);
      }
    }
  }

 private:
  struct DecL {
    cl_mem ln1g, ln1b, qkv_b, out_b, ln2g, ln2b, cq_b, ckv_b, cout_b, ln3g, ln3b, fc1_b, fc2_b, ck16, cv16;
    cl_mem ck16b, cv16b;  // (encode_part's keys / values: the window's stay)
    GpuWeight qkv, out, cq, ckv, cout, fc1, fc2;
  };
  const whisper::Model& m_;
  whisper::Hparams hp_;
  int max_seq_, n_seq_ = 1, Ap_ = 0, Vp_ = 0, F_ = 0;
  bool part_ = false;  // (the decoder on encode_part's output, of part_a_ positions)
  int part_a_ = 0;
  cl_mem ckv_buf_ = nullptr;  // (cross_kv: a layer's keys / values in f32, before they are packed)
  WhisperWeights w_{e_, m_};
  std::unique_ptr<WhisperEncoder> enc_;  // (none with the encoder on the NPU)
  std::vector<DecL> dec_;
  GpuWeight head_;
  cl_mem dec_lng_, dec_lnb_, emb_, dec_pos_;
  std::unique_ptr<WhisperNpuEncoder> npu_;
  cl_mem h16_ = nullptr;
  bool two_ = false;
  const int q2_from_ = q2_env();
  cl_mem hn_;                       // the encoder's output, [Ap_][d]
  cl_mem x_, qkv_, att_, y_, ff_;  // the decoder's rows
  cl_mem kc_, vc_, rtok_, rseq_, rpos_, logits_, hmap_, no_save_, pm_, pl_, po_;
  cl_mem fa_part_ = nullptr;  // (ARC_WH_FA=1: the shared float attention's partial results)
  cl_mem save_ = nullptr;
  size_t save_bytes_ = 0;
  std::vector<int> lens_;

  ClRt& cl_ = e_.cl_;
  cl_mem buf(size_t bytes, const void* host = nullptr) { return e_.buf(bytes, host); }
  cl_kernel wk(const char* name, const std::string& defs = "") { return e_.kernel("wh", defs, name); }
  void run(const char* name, cl_kernel k, int dims, const size_t* gws, const size_t* lws) {
    e_.run(name, k, dims, gws, lws);
  }
  void collect() { e_.collect_profile(); }

  // Whether the decoder's small steps run inside their neighbours' launches (the default) or in ones of their own, as
  // before 2026-12-26 (ARC_WH_SHARED=0): the same values
  static bool folds() { return !WhisperEncoder::own_loop(); }
  // ARC_WH_FA=1: the cross-attention on the shared float attention (float_cross_attention), not bit for bit; opt-in
  // until measured. The layers whose scores the word times read stay on wh_cross_part, which writes them
  static bool cross_fa() {
    static const bool on = getenv("ARC_WH_FA") && atoi(getenv("ARC_WH_FA")) != 0;
    return on;
  }
  // C[Mp][N] = act . W^T on the shared layer; rows: a decoder pass's (1-8 take the GEMVs on the raw rows, the weights
  // read once a pass), 0: all Mp of them, the cross-attention keys / values of the encoder's output
  void gemm(const GpuWeight& w, int Mp, cl_mem C, int ldc, int rows = 0) {
    e_.cur_T_ = rows ? rows : Mp;
    e_.q2_off_ = !two_;
    e_.linear(!rows ? "enc_gemm" : rows <= 8 ? "dec_gemv" : "dec_gemm", w, Mp, C, ldc, 0, 0, true);
  }
  // y = (y + b) * s
  void bias(cl_mem y, int N, cl_mem b, float s, int M) {
    cl_kernel k = wk("wh_bias");
    int n = N;
    set_args(k, 0, y, n, b, s);
    size_t g[2] = {(size_t)N, (size_t)M};
    run("bias", k, 2, g, nullptr);
  }
  // an attention kernel's output from argument `at` on: the f32 rows out, or (folded) the next product's activations
  void attn_out(cl_kernel k, int at, cl_mem out, int n, int Mp, bool fold) {
    int nn = n, mm = Mp;
    if (fold) set_args(k, at, nn, mm, e_.aq_, e_.asc_, e_.absum_);
    else set_args(k, at, out);
  }

  // ---- a decoder layer's two attentions, from their projections to the activations of the output product: n rows
  // (Mp padded), seq their sequences, D = n_head heads of 64
  // qkv_ -> the cache's rows and the attention over each row's sequence so far. Two launches of the pass's rows of one
  // sequence (each reads the ones before it), one where no two rows share a sequence (a token, beams, samples)
  void self_attention(const DecL& W, int l, const int* seq, int n, int Mp) {
    int d = hp_.d, LL = hp_.dec_layers, c = hp_.n_text_ctx, ll = l;
    bool alone = folds();
    for (int i = 1; i < n && alone; ++i) alone = std::find(seq, seq + i, seq[i]) == seq + i;
    if (!alone) {
      cl_kernel k = wk("wh_kv_store");
      set_args(k, 0, qkv_, W.qkv_b, d, rseq_, rpos_, LL, c, ll, kc_, vc_);
      size_t g[2] = {(size_t)d, (size_t)n};
      run("kv_store", k, 2, g, nullptr);
    }
    const bool fold = folds();
    cl_kernel k = wk("wh_self_attn", std::string(fold ? "-DQOUT" : "") + (alone ? " -DKV_ROW" : ""));
    set_args(k, 0, qkv_, W.qkv_b, d, rseq_, rpos_, LL, c, ll, kc_, vc_);
    attn_out(k, 10, att_, n, Mp, fold);
    size_t g[2] = {(size_t)64 * hp_.n_head, (size_t)(fold ? Mp : n)}, lw[2] = {64, 1};
    run("self_attn", k, 2, g, lw);
    if (!fold) e_.quant_rows(att_, d, Mp, n, 1);
  }
  // y_ (the queries, without their bias) -> the attention over the window's A keys. hmap: the slot in save_ of each
  // head whose scores are kept, or -1; keeps: this layer has one
  void cross_attention_rows(const DecL& W, int n, int Mp, int A, cl_mem hmap, bool keeps) {
    int d = hp_.d, nn = n, a = A, ap = Ap_;
    const cl_mem ck = part_ ? W.ck16b : W.ck16, cv = part_ ? W.cv16b : W.cv16;
    if (cross_fa() && !keeps) {
      bias(y_, d, W.cq_b, 0.125f, n);
      Engine::FloatCrossIn x;
      x.a.nh = x.a.nkv = hp_.n_head, x.a.hd = 64, x.a.cap = Ap_, x.a.kf16 = true;
      x.q = y_, x.k = ck, x.v = cv, x.out = att_, x.part = fa_part_, x.n = n, x.keys = A;
      e_.float_cross_attention("cross_attn", x);
      e_.quant_rows(att_, d, Mp, n, 1);
      return;
    }
    // (split over the positions: CP = 192 per work-group, then combined; whisper.cl wh_cross_part)
    // (RB: rows per work-group, as many as the pass has up to 5: one row's pass computes one row, a beam of 5
    //  reads the keys / values once instead of twice; more rows (word timestamps' pass) in groups of 5.
    //  ARC_WH_RB=n: up to n. 8 for the word timestamps' 100-row pass moved timestamps a little, and on the
    //  14-minute file that cascaded into windows starting elsewhere and 100 fewer words with beam 5: kept at 5)
    static const int rb_max = getenv("ARC_WH_RB") ? std::clamp(atoi(getenv("ARC_WH_RB")), 1, 8) : 5;
    const bool fold = folds();
    if (!fold) bias(y_, d, W.cq_b, 1.0f, n);
    const int S = (A + 191) / 192, rb = std::min(n, rb_max);
    cl_kernel k = wk("wh_cross_part", "-DRB=" + std::to_string(rb) + (fold ? " -DQBIAS" : ""));
    int s = S;
    set_args(k, 0, y_, d, nn, ck, cv, a, ap, s, pm_, pl_, po_, hmap, save_ ? save_ : att_);
    if (fold) set_args(k, 13, W.cq_b);
    size_t g[3] = {(size_t)256 * hp_.n_head, (size_t)S, (size_t)(n + rb - 1) / rb}, lw[3] = {256, 1, 1};
    run("cross_attn", k, 3, g, lw);
    cl_kernel kc = wk("wh_cross_comb", fold ? "-DQOUT" : "");
    set_args(kc, 0, d, nn, s, pm_, pl_, po_);
    attn_out(kc, 6, att_, n, Mp, fold);
    size_t g2[2] = {(size_t)64 * hp_.n_head, (size_t)(fold ? Mp : n)}, lw2[2] = {64, 1};
    run("cross_comb", kc, 2, g2, lw2);
    if (!fold) e_.quant_rows(att_, d, Mp, n, 1);
  }

  // n decoder rows (token tok[r] of sequence seq[r] at position pos[r]); logits of the last `rows` rows to the host;
  // heads: also the alignment heads' cross-attention scores of every row into scores [heads][n][A]
  void forward(const int* tok, const int* seq, const int* pos, int n, int rows, float* logits,
               const std::vector<std::pair<int, int>>* heads, std::vector<float>* scores) {
    const int D = hp_.d, L = hp_.dec_layers, ctx = hp_.n_text_ctx, F = F_, V = hp_.n_vocab;
    const int A = part_ ? part_a_ : hp_.n_audio_ctx;  // (the encoder positions the cross-attention reads)
    const int Mp = (n + 15) / 16 * 16;
    for (int i = 0; i < n; ++i) {
      if (pos[i] >= ctx) throw std::runtime_error("whisper: more than " + std::to_string(ctx) + " text positions");
      if (tok[i] < 0 || tok[i] >= V)  // (the embedding's rows: a token outside them reads past the GPU buffer)
        throw std::runtime_error("whisper: token " + std::to_string(tok[i]) + " outside the vocabulary");
    }
    if (heads)  // (map below has n_head entries)
      for (const auto& [hl, hh] : *heads)
        if (hl < 0 || hl >= L || hh < 0 || hh >= hp_.n_head) throw std::runtime_error("whisper: alignment head out of range");
    clEnqueueWriteBuffer(cl_.queue, rtok_, CL_FALSE, 0, (size_t)n * 4, tok, 0, nullptr, nullptr);
    clEnqueueWriteBuffer(cl_.queue, rseq_, CL_FALSE, 0, (size_t)n * 4, seq, 0, nullptr, nullptr);
    clEnqueueWriteBuffer(cl_.queue, rpos_, CL_FALSE, 0, (size_t)n * 4, pos, 0, nullptr, nullptr);
    if (heads) {
      const size_t need = heads->size() * (size_t)n * A * 4;
      if (need > save_bytes_) {
        if (save_) {
          clFinish(cl_.queue);
          e_.free_buf(save_);
        }
        save_ = buf(need);
        save_bytes_ = need;
      }
    }
    {
      cl_kernel k = wk("wh_embed");
      int nn = n, d = D;
      set_args(k, 0, rtok_, rpos_, nn, emb_, dec_pos_, d, x_);
      size_t g[2] = {(size_t)D, (size_t)Mp};
      run("embed", k, 2, g, nullptr);
    }
    cl_mem pend = nullptr;  // (fc2's bias: its residual is added by the next LayerNorm)
    for (int l = 0; l < L; ++l) {
      const DecL& W = dec_[l];
      e_.ln_res_quant("ln_quant", x_, pend ? y_ : nullptr, pend, D, Mp, n, W.ln1g, W.ln1b);
      gemm(W.qkv, Mp, qkv_, 3 * D, n);
      self_attention(W, l, seq, n, Mp);
      gemm(W.out, Mp, y_, D, n);
      e_.ln_res_quant("ln_quant", x_, y_, W.out_b, D, Mp, n, W.ln2g, W.ln2b);
      gemm(W.cq, Mp, y_, D, n);
      cl_mem hm = no_save_;
      if (heads) {
        std::vector<int> map(hp_.n_head, -1);
        bool any = false;
        for (size_t i = 0; i < heads->size(); ++i)
          if ((*heads)[i].first == l) { map[(*heads)[i].second] = (int)i; any = true; }
        if (any) {
          clEnqueueWriteBuffer(cl_.queue, hmap_, CL_TRUE, 0, map.size() * 4, map.data(), 0, nullptr, nullptr);
          hm = hmap_;
        }
      }
      cross_attention_rows(W, n, Mp, A, hm, hm == hmap_);
      gemm(W.cout, Mp, y_, D, n);
      e_.ln_res_quant("ln_quant", x_, y_, W.cout_b, D, Mp, n, W.ln3g, W.ln3b);
      gemm(W.fc1, Mp, ff_, F, n);
      e_.bias_gelu_quant("gelu_quant", ff_, W.fc1_b, F, Mp, n);
      gemm(W.fc2, Mp, y_, D, n);
      pend = W.fc2_b;
    }
    e_.ln_res_quant("ln_quant", x_, y_, pend, D, Mp, n, dec_lng_, dec_lnb_);
    gemm(head_, Mp, logits_, Vp_, n);
    std::vector<float> all((size_t)rows * Vp_);
    clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, (size_t)(n - rows) * Vp_ * 4, all.size() * 4, all.data(), 0, nullptr, nullptr);
    for (int r = 0; r < rows; ++r) memcpy(logits + (size_t)r * V, &all[(size_t)r * Vp_], (size_t)V * 4);
    if (heads && scores) {
      scores->resize(heads->size() * (size_t)n * A);
      clEnqueueReadBuffer(cl_.queue, save_, CL_TRUE, 0, scores->size() * 4, scores->data(), 0, nullptr, nullptr);
    }
    collect();
  }
};
