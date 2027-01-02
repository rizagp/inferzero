// Engine's small expert tiles for turned SIMD8 records. A layer needs readers for every pass before its first read.
  std::string xs8_src_;
  cl_kernel xs8_mm_[2][4] = {}, xs8_input_ = nullptr, xs8_quant_ = nullptr;
  cl_mem xs8_gu_ = nullptr;  // (mh_ holds only one float per output, gate and up need two)
  cl_mem xs8_scale_ = nullptr;

  bool xs8_layer(const Layer& L) const { return xs8_gu_ && xm_turned(L); }

  bool xs8_requested() const {
    return moe_xm_env() && !strcmp(moe_xm_env(), "1") && gemm_kind() == gemm::Kind::XeLPGPlus;
  }
  const char* xs8_refused() const {
    if (!cl_.sg8 || !cl_.xmx || xmx_emulated() || !(opt.dry || xmx_ || xmx_slow_))
      return "needs checked 8-lane XMX";
    if (!hp.qwen4 || !hp.moe_std || !hp.hc || !hp.expert_gate() || hp.ffn_relu2 || hp.n_embd_exp ||
        hp.n_embd != 2048 || hp.n_ff_exp != 512 || hp.n_ff_exp_pad != hp.n_ff_exp || hp.n_expert_used != 8)
      return "needs Qwen4 with 2048 inputs and eight 512-wide experts per token";
    if (!mode_form().one_scale || fn_precise() || q2mm_) return "Fast mode only";
    if (tp_on()) return "not on a tensor split";
    if (moe_seg_env()) return "not with ARC_MOE_SEG";
    if (xcpu_on()) return "not with ARC_XCPU";
    if (XCache::xhost_mode() == 1) return "not with ARC_XHOST=1";
    if (getenv("ARC_MOE_W8_CACHE_GB")) return "not with ARC_MOE_W8_CACHE_GB";
    if (getenv("ARC_XVERIFY") && atoi(getenv("ARC_XVERIFY"))) return "not with ARC_XVERIFY";
    return nullptr;
  }
  bool xs8_fits(const XCache& x, size_t l) const {
    if (l >= (size_t)hp.n_layer || !x.lrec[l] || !moe_xm_layer(x.st, l)) return false;
    const auto& i = x.st.layers[l];
    return i.rec >= i.part[0] + i.part[1] + i.part[2];
  }
  int xs8_layers(const XCache& x) const {
    int n = 0;
    for (size_t l = 0; l < x.st.layers.size(); ++l) n += xs8_fits(x, l);
    return n;
  }
  size_t xs8_gu_bytes() const { return 8ull * hp.n_expert_used * 2 * hp.n_ff_exp * sizeof(float); }
  size_t xs8_plan_bytes() {
    if (xs8_refused()) return 0;
    XCache x;
    plan_cache_layout(x);
    return xs8_layers(x) ? xs8_gu_bytes() + xm_a1_bytes() : 0;
  }

  void xs8_build(Xm8Plan& prompt, const uint32_t* type) {
    // A driver may refuse one repeat count. Keep the whole record in file order on any build failure.
    struct Soft {
      bool& flag;
      bool saved;
      ~Soft() { flag = saved; }
    } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    xm8_build(prompt, type, true);
    auto checked = [](cl_kernel k) {
      if (!kernel_group_fits(k, 64)) throw std::runtime_error("the driver refused a group of 64");
      return k;
    };
    xs8_input_ = checked(xm_row_kernel("moe_row_quant"));
    for (int down = 0; down < 2; ++down) {
      const int K = down ? hp.n_ff_exp : hp.n_embd, N = down ? hp.n_embd : hp.n_ff_exp;
      const std::string defs = "-DXCACHE -DSG=8 -DQT=" + std::to_string(type[down ? 2 : 0]) +
                               " -DK=" + std::to_string(K) + " -DN=" + std::to_string(N);
      if (down) xs8_quant_ = checked(kernel("xs8", defs + " -DXM8_QUANT", "xs8_quant"));
      for (int i = 0; i < 4; ++i) {
        const int r = 1 << i;
        const std::string opts = defs + " -DTMX=" + std::to_string(r) + " -DNA=" + std::to_string(8 * r) +
                                 (r == 8 ? " -cl-intel-256-GRF-per-thread" : "");
        xs8_mm_[down][i] = checked(kernel("xs8", opts, "xs8_mm"));
      }
    }
  }
  // The prompt packs reuse the float outputs. Check the largest pass before committing to either reader.
  void xs8_check_buffers() const {
    const size_t M = max_chunk, S = M * hp.n_expert_used, E = hp.n_embd, F = hp.n_ff_exp;
    auto fits = [](cl_mem b, size_t bytes) { return b && b->size >= bytes; };
    if (!M || (size_t)slots_ < S || !tabs_ ||
        !fits(moffs_, hp.n_expert * 4ull) || !fits(mcursor_, hp.n_expert * 4ull) ||
        !fits(mtiles_, (1 + 3 * S) * 4) || !fits(stok_, S * 4) || !fits(swt_, S * 4) ||
        !fits(xm_a1_, xm_a1_bytes()) || !fits(xs8_scale_, 8 * 4) || !fits(xs8_gu_, xs8_gu_bytes()) ||
        !fits(hco_, M * E * 4) || !fits(aq_, M * E) || !fits(asc_, M * (E / 32) * 4) ||
        !fits(mh_, S * F * 4) || !fits(mhq_, S * F) || !fits(mhsc_, S * 4) || !fits(my_, S * E * 4))
      throw std::runtime_error("missing or short expert buffers");
  }
  void xs8_setup() {
    const char* why = xs8_refused();
    if (!why && (!xc_ || !xc_->st.turn_rb.empty())) why = "needs an expert cache in file order";
    if (why) {
      LOG_WRN("inferzero: ARC_MOE_XM keeps the shared tiles (%s)\n", why);
      return;
    }
    auto& st = xc_->st;
    int ready = 0;
    try {
      zrt::OomThrows oom;
      std::vector<std::array<uint32_t, 3>> widths(st.layers.size());
      std::vector<Xm8Plan> plans(st.layers.size());
      Xm8Plan prompt;
      for (size_t l = 0; l < st.layers.size() && l < (size_t)hp.n_layer; ++l) {
        const auto& rec = st.layers[l];
        if (!xc_->lrec[l]) continue;
        if (!xs8_fits(*xc_, l)) {
          LOG_WRN("inferzero: ARC_MOE_XM layer %d keeps the shared tiles (expert types or sizes)\n", (int)l);
          continue;
        }
        if (!ready) xs8_build(prompt, rec.type);
        if (l >= xc_->xtab.size() || !xc_->xtab[l] || xc_->xtab[l]->size < hp.n_expert * 8ull)
          throw std::runtime_error("missing or short expert address table");
        plans[l] = prompt;
        for (int i = 0; i < 3; ++i) widths[l][i] = (uint32_t)(rec.part[i] / (i == 2 ? hp.n_embd : hp.n_ff_exp));
        ++ready;
      }
      if (!ready) return;
      xm_a1_ = buf(xm_a1_bytes());
      xs8_scale_ = xm_a1_scale();
      xs8_gu_ = buf(xs8_gu_bytes());
      xs8_check_buffers();
      // Publish both readers together. No fallback can read the record after this point.
      xm8_plan_ = std::move(plans);
      st.turn_rb = std::move(widths);
    } catch (const std::exception& e) {
      free_buf(xm_a1_);
      xs8_scale_ = nullptr;
      free_buf(xs8_gu_);
      LOG_WRN("inferzero: ARC_MOE_XM keeps the shared tiles (%s)\n", e.what());
      return;
    }
    LOG_INF("inferzero: ARC_MOE_XM on 8 lanes for %d layers, turned records for passes of every length\n", ready);
  }

  // The caller passes the same tiles and address table for both products, including a split token's misses.
  void xs8_product(const Layer& L, int T, cl_mem tiles, cl_mem xtab, bool down) {
    const size_t nt = (size_t)T * hp.n_expert_used;
    if (down) {
      set_args(xs8_quant_, 0, tiles, xs8_gu_, mhq_, mhsc_);
      size_t g[2] = {64, nt}, l[2] = {64, 1};
      run("moe_quant", xs8_quant_, 2, g, l);
    } else if (!xm_in_) {
      set_args(xs8_input_, 0, hco_, xm_a1_, xs8_scale_);
      size_t g[2] = {64, (size_t)T}, l[2] = {64, 1};
      run("moe_quant", xs8_input_, 2, g, l);
      xm_in_ = true;
    }
    cl_kernel k = xs8_mm_[down][T > 4 ? 3 : T > 2 ? 2 : T - 1];
    set_args(k, 0, xtab, xoff(L, down ? 2 : 0), xoff(L, 1), tiles, down ? mhq_ : xm_a1_,
             down ? mhsc_ : xs8_scale_, stok_, swt_, down ? my_ : xs8_gu_);
    const size_t cols = down ? hp.n_embd : 2 * hp.n_ff_exp;
    size_t g[2] = {cols / 16 * 8, nt}, l[2] = {64, 1};
    const auto& rec = xc_->st.layers[L.il];
    xm_bytes1(T, tiles, down ? rec.part[2] : rec.part[0] + rec.part[1]);
    run(down ? "moe_down" : "moe_gateup", k, 2, g, l);
  }
