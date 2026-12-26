// A drafter that reads the model's own K / V (a GGUF of architecture "<the model's>-assistant" beside the model:
// Gemma 4's mtp-*.gguf). A part of class Engine, included inside the class body: not a header of its own.
//
// Four layers of a small width. A step takes one row, the last token's embedding and the model's hidden state after
// its output norm side by side, through a projection to that width, the layers and the drafter's own output head; a
// second projection gives the hidden state for the next draft. The layers have a q and an output, no k and v: a
// sliding layer reads the K / V of the model's last sliding layer, a global one its last global layer's. Every draft
// of a step stands at the position of the token it starts from, so its keys end one position before it
// (AttnLayer::lag). (llama.cpp's graph and transformers do the same.)
//
// No kernel and no layer code of its own: layer_attn, layer_ffn and the shared GEMVs, within KvdDims, the scope that
// gives the engine the drafter's width, FFN and q heads. It holds no state, so a rejected draft leaves nothing behind.
  bool kvd_ = false;
  struct KvDrafter {
    int E = 0, F = 0, nh = 0;
    std::vector<Layer> layers;
    GpuWeight pre, post, head;
    cl_mem norm = nullptr, in = nullptr, x = nullptr, h = nullptr;  // (in: [embedding | hidden state])
    std::unique_ptr<GgufFile> file;
  } kvd_d_;
  bool kv_drafter_on() const { return kvd_; }
  // (the models whose drafter is one of these; before the load, for the drafts a step)
  bool kvd_model() const { return hp.gemma4; }

  struct KvdDims {
    Engine& e;
    int E, F, nh, n_ple;
    float cap;
    bool moe, beside, q2_off;
    cl_mem x;
    int T;
    explicit KvdDims(Engine& g)
        : e(g), E(g.hp.n_embd), F(g.hp.n_ff), nh(g.hp.n_head), n_ple(g.hp.n_ple), cap(g.hp.softcap), moe(g.hp.moe),
          beside(g.hp.moe_beside_ffn), q2_off(g.q2_off_), x(g.x_), T(g.cur_T_) {
      e.hp.n_embd = e.kvd_d_.E, e.hp.n_ff = e.kvd_d_.F, e.hp.n_head = e.kvd_d_.nh, e.hp.n_ple = 0;
      e.hp.softcap = 0.0f, e.hp.moe = e.hp.moe_beside_ffn = false;
      e.q2_off_ = true;  // (one int8 pass: a draft is checked by the model)
      e.x_ = e.kvd_d_.x, e.cur_T_ = 1;
    }
    ~KvdDims() {
      e.hp.n_embd = E, e.hp.n_ff = F, e.hp.n_head = nh, e.hp.n_ple = n_ple;
      e.hp.softcap = cap, e.hp.moe = moe, e.hp.moe_beside_ffn = beside;
      e.q2_off_ = q2_off, e.x_ = x, e.cur_T_ = T;
    }
    KvdDims(const KvdDims&) = delete;
    KvdDims& operator=(const KvdDims&) = delete;
  };

  bool kvd_fits(const GgufFile& g) const {
    const std::string a = g.get_str("general.architecture");
    return a == hp.arch + "-assistant" && g.get_int(a + ".embedding_length_out", -1) == hp.n_embd;
  }
  // the drafter's file: --mtp-model, else an mtp-*.gguf next to the model; empty: none
  std::string kvd_find() const {
    namespace fs = std::filesystem;
    const auto fits = [&](const std::string& p) {
      try {
        return kvd_fits(GgufFile(p));
      } catch (const std::exception&) {
        return false;
      }
    };
    if (!opt.mtp_model.empty()) {
      if (fits(opt.mtp_model)) return opt.mtp_model;
      LOG_WRN("--mtp-model %s: not a drafter of this model; one next to the model is taken instead, if any\n",
              opt.mtp_model.c_str());
    }
    std::error_code ec;
    const fs::path dir = fs::path(path_).parent_path();
    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(dir.empty() ? fs::path(".") : dir, ec)) {
      const std::string n = e.path().filename().string();
      if (n.rfind("mtp-", 0) == 0 && e.path().extension() == ".gguf" && fits(e.path().string()))
        found.push_back(e.path().string());
    }
    return found.empty() ? std::string() : *std::min_element(found.begin(), found.end());
  }
  // (a file that cannot be used: one line, its buffers released, and the model runs without a drafter)
  void kvd_load() {
    const std::string path = kvd_find();
    if (path.empty()) return;
    const size_t m0 = mems_.size();
    const zrt::OomThrows oom;
    try {
      kvd_read(path);
    } catch (const std::exception& e) {
      LOG_WRN("--mtp: the drafter %s: %s; the model runs without it\n", path.c_str(), e.what());
      while (mems_.size() > m0) {
        cl_mem m = mems_.back();
        free_buf(m);
      }
      kvd_d_ = KvDrafter{};
    }
  }
  void kvd_read(const std::string& path) {
    kvd_d_.file = std::make_unique<GgufFile>(path);
    const GgufFile& d = *kvd_d_.file;
    const std::string a = d.get_str("general.architecture") + ".";
    auto I = [&](const char* k) { return (int)d.get_int(a + k, -1); };
    KvDrafter& D = kvd_d_;
    const int nl = I("block_count");
    const auto* pat = d.get_ints(a + "attention.sliding_window_pattern");
    D.E = I("embedding_length"), D.F = I("feed_forward_length"), D.nh = I("attention.head_count");
    if (nl < 1 || nl > 64 || !pat || (int)pat->size() != nl || D.E < 256 || D.E > hp.n_embd || D.E % 256 || D.F < 256 ||
        D.F > 65536 || D.F % 256 || D.nh < 1 || D.nh > hp.n_head)
      throw std::runtime_error("unsupported sizes");
    // the model's layers whose K / V it reads: the last sliding one and the last global one
    const Layer *swa = nullptr, *full = nullptr;
    for (const Layer& L : layers_)
      if (hp.attends(L.il)) (L.att.window ? swa : full) = &L;
    const auto want = [&](const GpuWeight& w, int N, int K, const char* n) {
      if (w.N != N || w.K != K) throw std::runtime_error(std::string("unexpected tensor shape: ") + n);
    };
    const auto vec = [&](const std::string& n, int len) {
      if (d.get(n).nelements() != (uint64_t)len) throw std::runtime_error("unexpected tensor shape: " + n);
      return f32_from(d, n);
    };
    D.pre = gemv_weight(d, "nextn.pre_projection.weight");
    want(D.pre, D.E, 2 * hp.n_embd, "nextn.pre_projection");
    D.post = gemv_weight(d, "nextn.post_projection.weight");
    want(D.post, hp.n_embd, D.E, "nextn.post_projection");
    D.head = gemv_weight(d, "token_embd.weight");
    want(D.head, hp.n_vocab, D.E, "token_embd");
    D.norm = vec("output_norm.weight", D.E);
    D.layers.resize(nl);
    for (int il = 0; il < nl; ++il) {
      Layer& L = D.layers[il];
      const std::string p = "blk." + std::to_string(il) + ".";
      const bool sl = (*pat)[il] != 0;
      const Layer* S = sl ? swa : full;
      if (!S) throw std::runtime_error("the model's layer it reads is on another GPU");
      const int hd = att_hd(S->att), nkv = att_nkv(S->att);
      const double base = d.get_float(a + (sl ? "rope.freq_base_swa" : "rope.freq_base"), sl ? 1e4 : 1e6);
      if (D.nh % nkv || !gemm::attn_pow2(D.nh / nkv) || (float)base != S->att.rope_base ||
          (sl && I("attention.sliding_window") != S->att.window))
        throw std::runtime_error("its attention does not match the model's");
      L.il = hp.n_layer + il;
      L.att = S->att;  // (the head size, kv heads, window and rows of the cache it reads, the same RoPE)
      L.att.kv_from = S->att.kv_from >= 0 ? S->att.kv_from : S->il;
      L.att.lag = 1;
      L.rope_f = S->rope_f;
      L.kq = S->kq, L.vq = S->vq, L.ksc = S->ksc, L.vsc = S->vsc, L.kc = S->kc, L.vc = S->vc, L.vwin = S->vwin;
      L.wq = gemv_weight(d, p + "attn_q.weight");
      want(L.wq, D.nh * hd, D.E, "attn_q");
      L.wo = gemv_weight(d, p + "attn_output.weight");
      want(L.wo, D.E, D.nh * hd, "attn_output");
      L.gate = gemv_weight(d, p + "ffn_gate.weight");
      want(L.gate, D.F, D.E, "ffn_gate");
      L.up = gemv_weight(d, p + "ffn_up.weight");
      want(L.up, D.F, D.E, "ffn_up");
      L.down = gemv_weight(d, p + "ffn_down.weight");
      want(L.down, D.E, D.F, "ffn_down");
      L.q_norm = vec(p + "attn_q_norm.weight", hd);
      L.attn_norm = vec(p + "attn_norm.weight", D.E);
      L.attn_out_norm = vec(p + "post_attention_norm.weight", D.E);
      L.post_norm = vec(p + "ffn_norm.weight", D.E);
      L.ffn_out_norm = vec(p + "post_ffw_norm.weight", D.E);
      if (const GgufTensor* t = d.find(p + "layer_output_scale.weight")) {
        if (t->nelements() != 1) throw std::runtime_error("unexpected tensor shape: layer_output_scale");
        dequant_row(t->type, t->data, 1, &L.out_scale);
      }
    }
    D.in = buf((size_t)2 * hp.n_embd * 4);
    D.x = buf((size_t)16 * D.E * 4);
    D.h = buf((size_t)hp.n_embd * 4);
    clFinish(cl_.queue);
    // (the scratch rows hold the drafter's FFN too: the 26B's own is 2,304 wide, its drafter's 8,192)
    mtp_g_ff_ = std::max(mtp_g_ff_, D.F);
    has_mtp = kvd_ = true;
    if (!opt.dry)
      LOG_INF("inferzero: drafter %s: %d layers of %d, reading the model's K / V\n", path.c_str(), nl, D.E);
  }

  // one draft from token `tok` and the hidden state `h`: the logits to logits_, the next hidden state to kvd_d_.h
  void kvd_step(int tok, cl_mem h) {
    KvDrafter& D = kvd_d_;
    const int Em = hp.n_embd;
    const size_t rb = tok_embd_->nbytes / hp.n_vocab;
    dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tok * rb, Em, x_host_.data());
    if (hp.embd_scale != 1.0f)
      for (int i = 0; i < Em; ++i) x_host_[i] *= hp.embd_scale;
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, D.in, CL_TRUE, 0, (size_t)Em * 4, x_host_.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, h, D.in, 0, (size_t)Em * 4, (size_t)Em * 4, 0, nullptr, nullptr));
    const KvdDims dims(*this);
    quant_rows(D.in, 2 * Em, 16, 1, 1);
    linear("draft_in", D.pre, 16, x_, D.E, 0, 0, true);
    for (Layer& L : D.layers) {
      layer_attn(L, 1, 16);
      layer_ffn(L, 1, 16);
    }
    rmsnorm_quant(x_, 0, D.norm, D.E, 16, 1, 1);
    std::optional<zrt::LaunchGroup> lg;  // (the head and the next hidden state read the same row)
    if (dense_group_ok(1, {&D.head, &D.post})) dense_group(lg);
    linear("draft_head", D.head, 16, logits_, hp.n_vocab, 0, 0, true);
    linear("draft_out", D.post, 16, D.h, Em, 0, 0, true);
  }
  std::vector<int> kvd_draft(int tok, int max_drafts) {
    std::vector<int> drafts;
    if (pos < 1 || tok < 0 || tok >= hp.n_vocab) return drafts;  // (no key yet, or not a token: decoded alone)
    max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, kMaxDrafts));
    if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
    cl_mem h = hlast_;
    for (int t = tok;;) {
      kvd_step(t, h);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)hp.n_vocab * 4, mtp_logits_host_.data(), 0,
                                   nullptr, nullptr));
      t = (int)logit_scan::first_max(mtp_logits_host_.data(), mtp_logits_host_.size());
      drafts.push_back(t);
      if ((int)drafts.size() >= max_drafts) break;
      const double z = logit_scan::exp_sum(mtp_logits_host_.data(), mtp_logits_host_.size(), mtp_logits_host_[t]);
      if (1.0 / z < opt.mtp_min_p) break;  // (not confident: fewer drafts to verify)
      h = kvd_d_.h;
    }
    collect_profile();
    return drafts;
  }
