// Engine's small expert tiles for turned SIMD8 records. A layer needs readers for every pass before its first read.
  std::string xm8_src_;
  cl_kernel xm8_mm_[2][4] = {}, xm8_input_ = nullptr, xm8_quant_ = nullptr;
  cl_mem xm8_gu_ = nullptr;  // (mh_ holds only one float per output, gate and up need two)
  cl_mem xm8_scale_ = nullptr;

  bool xm8_layer(const Layer& L) const { return xm8_gu_ && xm_turned(L); }

  // ExpertStore::turn has room for 512 dwords per row. The shared input quantizer takes groups of 512 floats.
  bool xm8_candidate() const {
    static const bool asked = getenv("ARC_MOE_XM") && atoi(getenv("ARC_MOE_XM")) == 1;
    if (!asked || !cl_.sg8 || !cl_.xmx || !(opt.dry || xmx_)) return false;
    const auto id = zrt::pci_device_id();
    if (gemm_kind() != gemm::Kind::XeLPGPlus &&
        !(gemm_kind() == gemm::Kind::XeHPG && (id == 0x56a0 || id == 0x56a1))) return false;
    const int E = hp.n_embd, F = hp.n_ff_exp;
    if (E <= 0 || E % 512 || E / 256 > 2048 / 136 || F <= 0 || F % 256 || F / 256 > 2048 / 144) return false;
    if (!hp.moe_std || !hp.hc || !hp.expert_gate() || hp.ffn_relu2 || hp.n_embd_exp || hp.n_ff_exp_pad != F ||
        hp.ds41 || hp.inkling || fn_precise() || q2mm_ || tp_on() || moe_seg_env() || xcpu_on()) return false;
    return XCache::xhost_mode() != 1 && !getenv("ARC_MOE_W8_CACHE_GB") &&
           !(getenv("ARC_XVERIFY") && atoi(getenv("ARC_XVERIFY")));
  }

  using Xm8Widths = std::vector<std::array<uint32_t, 3>>;
  Xm8Widths xm8_widths(const ExpertStore& st) const {
    Xm8Widths widths(st.layers.size(), {0u, 0u, 0u});
    const uint32_t E = hp.n_embd, F = hp.n_ff_exp, gu = E / 256 * 136, dn = F / 256 * 144;
    bool any = false;
    for (size_t l = 0; l < st.layers.size(); ++l) {
      const auto& i = st.layers[l];
      if (mtp_own_ && (int)l >= hp.n_layer) continue;
      if (!i.rec || i.type[0] != GGML_IQ4_XS || i.type[1] != GGML_IQ4_XS || i.type[2] != GGML_Q4_K ||
          i.part[0] != F * gu || i.part[1] != F * gu || i.part[2] != E * dn || i.rec < 2 * F * gu + E * dn)
        continue;
      widths[l] = {gu, gu, dn};
      any = true;
    }
    if (!any) widths.clear();
    return widths;
  }

  size_t xm8_gu_bytes() const { return 8ull * hp.n_expert_used * 2 * hp.n_ff_exp * sizeof(float); }
  // No prompt kernel accepts these strips yet. Keep both the dry plan and real load on the shared tiles.
  static constexpr bool xm8_prompt_ready() { return false; }
  size_t xm8_plan_bytes() {
    if (!xm8_prompt_ready() || !xm8_candidate()) return 0;
    XCache x;
    plan_cache_layout(x);
    return xm8_widths(x.st).empty() ? 0 : xm8_gu_bytes() + xm_a1_bytes();
  }

  void xm8_build() {
    // A driver may refuse one repeat count. Keep the whole record in file order on any build failure.
    struct Soft {
      bool& flag;
      bool saved;
      ~Soft() { flag = saved; }
    } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    xm8_input_ = xm_row_kernel("moe_row_quant");
    for (int down = 0; down < 2; ++down) {
      const int K = down ? hp.n_ff_exp : hp.n_embd, N = down ? hp.n_embd : hp.n_ff_exp;
      const std::string defs = std::string("-DXCACHE -DSG=8 -DQT=") + (down ? "12" : "23") +
                               " -DK=" + std::to_string(K) + " -DN=" + std::to_string(N);
      if (down) xm8_quant_ = kernel("xm8", defs + " -DXM8_QUANT", "xm8_quant");
      for (int i = 0; i < 4; ++i) {
        const int r = 1 << i;
        const std::string opts = defs + " -DTMX=" + std::to_string(r) + " -DNA=" + std::to_string(8 * r) +
                                 (r == 8 ? " -cl-intel-256-GRF-per-thread" : "");
        xm8_mm_[down][i] = kernel("xm8", opts, "xm8_mm");
      }
    }
  }
  void xm8_setup() {
    if (!xm8_prompt_ready() || !xc_ || !xm8_candidate() || !xc_->st.turn_rb.empty()) return;
    auto widths = xm8_widths(xc_->st);
    if (widths.empty()) return;
    try {
      xm8_build();
      xm_a1_ = buf(xm_a1_bytes());
      xm8_scale_ = xm_a1_scale();
      xm8_gu_ = buf(xm8_gu_bytes());
    } catch (const std::exception& e) {
      free_buf(xm_a1_);
      xm8_scale_ = nullptr;
      free_buf(xm8_gu_);
      LOG_WRN("inferzero: SIMD8 expert setup failed, keeping the shared tiles (%s)\n", e.what());
      return;
    }
    xc_->st.turn_rb = std::move(widths);
  }

  // The caller passes the same tiles and address table for both products, including a split token's misses.
  void xm8_product(const Layer& L, int T, cl_mem tiles, cl_mem xtab, bool down) {
    if (!xm8_layer(L) || T < 1 || T > 8 || slots_ < T * hp.n_expert_used)
      throw std::runtime_error("xm8_product needs a turned layer, 1-8 rows and their slot buffers");
    const size_t nt = (size_t)T * hp.n_expert_used;
    const size_t E = hp.n_embd, F = hp.n_ff_exp;
    auto fits = [](cl_mem b, size_t bytes) { return b && b->size >= bytes; };
    if (!fits(xtab, 8ull * hp.n_expert) || !fits(tiles, (1 + 3 * nt) * 4) || !fits(stok_, nt * 4) ||
        !fits(swt_, nt * 4) || !fits(xm_a1_, xm_a1_bytes()) || !fits(xm8_scale_, T * 4) || !fits(hco_, T * E * 4) ||
        !fits(xm8_gu_, nt * F * 8) || !fits(mhq_, nt * F) || !fits(mhsc_, nt * 4) || !fits(my_, nt * E * 4))
      throw std::runtime_error("xm8_product is missing a buffer or its tile does not fit");
    if (down) {
      set_args(xm8_quant_, 0, tiles, xm8_gu_, mhq_, mhsc_);
      size_t g[2] = {64, nt}, l[2] = {64, 1};
      run("moe_quant", xm8_quant_, 2, g, l);
    } else if (!xm_in_) {
      set_args(xm8_input_, 0, hco_, xm_a1_, xm8_scale_);
      size_t g[2] = {64, (size_t)T}, l[2] = {64, 1};
      run("moe_quant", xm8_input_, 2, g, l);
      xm_in_ = true;
    }
    cl_kernel k = xm8_mm_[down][T > 4 ? 3 : T > 2 ? 2 : T - 1];
    set_args(k, 0, xtab, xoff(L, down ? 2 : 0), xoff(L, 1), tiles, down ? mhq_ : xm_a1_,
             down ? mhsc_ : xm8_scale_, stok_, swt_, down ? my_ : xm8_gu_);
    const size_t cols = down ? hp.n_embd : 2 * hp.n_ff_exp;
    size_t g[2] = {cols / 16 * 8, nt}, l[2] = {64, 1};
    const auto& rec = xc_->st.layers[L.il];
    xm_bytes1(T, tiles, down ? rec.part[2] : rec.part[0] + rec.part[1]);
    run(down ? "moe_down" : "moe_gateup", k, 2, g, l);
  }
