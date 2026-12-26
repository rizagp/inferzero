// A part of class Engine (zero/engine.h), included inside the class body: per-layer embeddings (Hparams::n_ple, Gemma
// 4's E2B and E4B). Every layer reads n_ple values of its own for each token: a row of a table in the file
// (per_layer_token_embd, one row a token with every layer's values, dequantized on the CPU), added to a projection of
// the token's input embedding. At a layer's end, x = (x + rmsnorm(proj(gelu(gate(x)) * values)) * w) * out_scale.
// (Flash Next's PLE is another thing, an n-gram table read by one layer: engine_flashnext.h.)

  const GgufTensor* ple_tok_embd_ = nullptr;
  GpuWeight ple_model_;            // per_layer_model_proj: n_embd -> n_layer * n_ple
  cl_mem ple_model_norm_ = nullptr;
  cl_mem ple_in_ = nullptr;        // the pass's values, [row][layer][n_ple] (first the projection, then combined)
  cl_mem ple_tok_ = nullptr;       // the table's rows
  cl_mem ple_g_ = nullptr;         // a layer's gate output, [row][n_ple]
  cl_kernel k_ple_comb_ = nullptr, k_ple_gate_ = nullptr;
  size_t ple_row() const { return (size_t)hp.n_ple * hp.n_layer; }

  void load_ple_inputs() {
    ple_tok_embd_ = &f_.get("per_layer_token_embd.weight");
    if (ple_tok_embd_->dims.size() < 2 || ple_tok_embd_->dims[0] != (uint64_t)ple_row() ||
        ple_tok_embd_->dims[1] < (uint64_t)hp.n_vocab)
      throw std::runtime_error("unexpected tensor shape: per_layer_token_embd.weight");
    plat::mapped_rows_at_random(ple_tok_embd_->data, ple_tok_embd_->nbytes);
    ple_model_ = load_w("per_layer_model_proj.weight");
    expect(ple_model_, (int)ple_row(), hp.n_embd, "per_layer_model_proj.weight");
    ple_model_norm_ = load_vec("per_layer_proj_norm.weight", hp.n_ple);
  }
  void load_ple_layer(Layer& L, const std::string& p) {
    L.ple_gate = load_w(p + "inp_gate.weight");
    expect(L.ple_gate, hp.n_ple, hp.n_embd, p + "inp_gate.weight");
    L.ple_proj = load_w(p + "proj.weight");
    expect(L.ple_proj, hp.n_embd, hp.n_ple, p + "proj.weight");
    L.ple_post = load_vec(p + "post_norm.weight", hp.n_embd);
  }
  void alloc_ple(size_t M) {
    ple_in_ = buf(M * ple_row() * 4);
    ple_tok_ = buf(M * ple_row() * 4);
    ple_g_ = buf(M * hp.n_ple * 4);
    if (!opt.dry) ple_host_.resize(M * ple_row());
  }

  // The pass's values from its T input rows in x_ (embed, forward_embd). A row of an image or a clip (med[t], or no
  // tokens at all) takes the table's row of token 0, as llama.cpp does
  void ple_inputs(const int* tokens, const float* const* med, int T, int Mp) {
    const size_t np = ple_row(), prb = ple_tok_embd_->nbytes / ple_tok_embd_->dims[1];
    std::vector<const uint8_t*> a(T);
    for (int t = 0; t < T; ++t) {
      const bool tok = tokens && !(med && med[t]) && tokens[t] >= 0 && tokens[t] < hp.n_vocab;
      a[t] = ple_tok_embd_->data + (size_t)(tok ? tokens[t] : 0) * prb;
    }
    if (T > 1) plat::prefetch_rows(a, prb);
    const float sc = std::sqrt((float)hp.n_ple);
#pragma omp parallel for if (T > 16)
    for (int t = 0; t < T; ++t) {
      float* r = &ple_host_[(size_t)t * np];
      dequant_row(ple_tok_embd_->type, a[t], (int)np, r);
      for (size_t i = 0; i < np; ++i) r[i] *= sc;
    }
    if (T == 1)
      write_nowait(nw_ple_tok_, ple_tok_, 0, ple_host_.data(), np * 4);
    else
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_tok_, CL_TRUE, 0, (size_t)T * np * 4, ple_host_.data(), 0, nullptr,
                                    nullptr));
    const int act = act32_for(false);
    ple_quant_x(T, Mp, act);
    linear("gemm_ple_model", ple_model_, Mp, ple_in_, (int)np, 0, 0, act);
    if (!k_ple_comb_) k_ple_comb_ = kernel("ops", "", "ple_combine");
    int nl = hp.n_layer, TT = T;
    float pre = 1.0f / std::sqrt((float)hp.n_embd), eps = hp.eps, post = 1.0f / std::sqrt(2.0f);
    set_args(k_ple_comb_, 0, ple_in_, ple_tok_, ple_model_norm_, nl, TT, pre, eps, post);
    size_t gws[2] = {(size_t)16 * hp.n_layer, (size_t)T}, lws[2] = {16, 1};
    run("ple", k_ple_comb_, 2, gws, lws);
  }
  // x_'s rows quantized as they are
  void ple_quant_x(int T, int Mp, int act) {
    const int fused = 1;
    set_args(k_swiglu_, 0, x_, hp.n_embd, Mp, T, aq_, asc_, absum_, act, fused);
    run_rows_quant("quant", hp.n_embd, T, Mp);
    h8_last_K_ = -1;  // (new rows in aq_: an H8Share scope's rotation is no longer theirs)
  }
  // The end of a layer, after its FFN's add (layer_ffn)
  void ple_layer(Layer& L, int T, int Mp) {
    const int act = act32_for(false);
    ple_quant_x(T, Mp, act);
    linear("gemm_ple_gate", L.ple_gate, Mp, ple_g_, hp.n_ple, 0, 0, act);
    if (!k_ple_gate_) k_ple_gate_ = kernel("ops", "", "ple_gate_quant");
    int il = L.il, nl = hp.n_layer, MM = Mp, TT = T, a32 = act;
    set_args(k_ple_gate_, 0, ple_g_, ple_in_, il, nl, MM, TT, aq_, asc_, absum_, a32);
    size_t gws[2] = {16, (size_t)Mp}, lws[2] = {16, 1};
    run("ple", k_ple_gate_, 2, gws, lws);
    h8_last_K_ = -1;
    linear("gemm_ple_proj", L.ple_proj, Mp, big_, hp.n_embd, 0, 0, act);
    post_norm_add(L.ple_post, T, L.out_scale);
  }
