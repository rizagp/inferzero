// Experts with one scale a row. Eight lanes read raw or turned records (moe_xm8.cl, expert_xs8.h).
// Qwen4's experts on 16-lane XMX read records whose rows lie side by side in memory
// (zero/kernels/moe_xe.cl, moe_xm.cl; ARC_MOE_XM): IQ4_XS gate / up and Q4_K down in fast mode, instead of the shared
// tiles (expert.h). A part of class Engine (zero/engine.h), included inside the class body, not a header of its own.
// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), changed for the RAM tier, the expert
// cache of a discrete card and a start that falls back to the shared tiles.
//
// What it changes in the numbers: an input row has one int8 scale, not one every 32 values, and a weight row one int8
// scale over the file's 4-bit values. The products and the sum a token are otherwise as before. Buffers: the weight
// rows' scales (xm_rows_, ~1.5 MB a layer), made once an expert: at load for those in a slot or in the RAM tier, whose
// records the kernels may read in place (ARC_XHOST=2), else at its first use; for a chunk my_ and mh_ hold halves and
// asct_ the tokens' scales.
//
// The records are turned as they are read (ExpertStore::turn), and no other kernel reads a turned record. So
// moe_turn_setup or xs8_setup decides once, after the XMX check and before the cache fills. A turned layer takes
// the kernels here in every pass. A discrete card's default takes them back where its cache and the RAM tier do not
// hold every expert (moe_turn_by_room), before the cache is made, so still before the first record: an expert read from
// the SSD costs more CPU time here than the kernels save. The choice holds for the run, whatever the cache or the tier
// give back later. The mode is the engine's own (a server's variant is an engine and cache of its own)

  // layer -> its rows' scales, halves: gate and up [NE][2][F], then down [NE][E]
  std::vector<cl_mem> xm_rows_;
  std::vector<std::vector<char>> xm_done_;  // layer -> the experts whose scales are there
  int xm_forgets_ = 0;                      // (XCache::forgets when they were made)
  cl_mem xm_ids_ = nullptr;  // (xm_rows: its experts' addresses [NE], then their numbers)
  cl_mem xm_span_ = nullptr;
  cl_mem xm_a1_ = nullptr;  // (a small pass's FFN input with one scale a row: 8 rows of int8, then their scales)
  bool xm_four_ = false;    // (a prompt's tiles in four launches: ARC_MOE_XE=0, or xe_mm spills with this driver)
  bool xe_done_ = false;    // (this chunk's outputs are in my_ already)
  bool xs_done_ = false;    // (msh_ holds halves: moe_xm_combine)
  uint64_t xm_plan_ = 0;    // (a dry load: the bytes it counts for them, moe_xm_plan_bytes)

  bool xm_turned(const Layer& L) const { return xc_ && xc_->st.turned(L.il); }
  // (built with -DXCACHE: the kernels take the experts' addresses from a table, zrt's indirect access)
  cl_kernel xm_kernel(const char* name, const std::string& defs, bool grf256 = true) {
    return kernel("xm", (grf256 ? "-cl-intel-256-GRF-per-thread -DXCACHE " : "-DXCACHE ") + defs, name);
  }
  cl_kernel xe_kernel(const char* name, const char* defs = "") {
    return kernel("xe", std::string("-cl-intel-256-GRF-per-thread -DXCACHE ") + defs, name);
  }
  static std::string xm_tmx(int T) {
    return " -DXM_ONE -DXM_PL -DTMX=" + std::to_string(T > 4 ? 8 : T > 2 ? 4 : T);
  }
  // (a work-group is a whole core of 64 threads: their number, 0 where the cores have another size)
  size_t xm_groups() const { return std::max<size_t>(1, zrt::cores64()); }
  size_t xm_rows_dn() const { return (size_t)hp.n_expert * 2 * hp.n_ff_exp * 2; }  // (the down's scales in xm_rows_)

  static const char* moe_xm_env() {  // (nullptr: not set)
    static const char* const e = getenv("ARC_MOE_XM");
    return e && *e ? e : nullptr;
  }
  bool moe_xm_on() const {  // (the kind's default or the switch)
    return moe_xm_env() ? atoi(moe_xm_env()) != 0 : gemm_defaults().moe_xm;
  }
  // The default's rule (ARC_MOE_XM=1: always): the GPU's expert cache, `cache` bytes of it, and the RAM tier hold every
  // expert. A B580 with UD-IQ4_XS, 44 % of the experts cached: with a tier of 11 GB, which holds the rest, generation
  // gained 3.2 %, with 4 GB it lost 1.6 to 1.8 % and a 4K prompt 1.7 to 2.2 % (2027-01-02). The tier's size is the one
  // it will have beside that cache (tier_fit). An iGPU takes them whatever its cache holds: it has no tier, its experts
  // are a far larger share of a token, and the fork's gains were measured on an Arc 140V (no run of ours on one)
  bool moe_xm_held(XCache& x, uint64_t cache) {
    if (zrt::integrated()) return true;
    cache = std::max<uint64_t>(std::min(cache, x.all_bytes()), x.min_bytes());
    if (x.share_of(cache) >= 1.0) return true;
    if (!x.st.ram_cap()) return false;
    if (!x.st.complement()) return x.st.ram_cap() >= xtier_share(x);
    const TierFit f = tier_fit(x, x.real_bytes_of(cache));
    return f.to >= f.need;
  }
  // (why none of this model's experts can take them on this GPU in this mode, nullptr: they can; a dry load, which
  //  checks no XMX, goes by what the GPU says it has)
  const char* moe_xm_refused() const {
    if (!hp.qwen4 || !hp.hc || hp.n_embd != 2048 || hp.n_ff_exp != 512 || hp.n_ff_exp_pad != 512 ||
        hp.n_expert_used != 8)
      return "Qwen4's experts only";
    if (fn_precise() || q2mm_) return "fast mode only";
    if (!(xmx_ || opt.dry) || !cl_.xmx || cl_.sg8) return "it needs 16-lane XMX that passed its check";
    if (!zrt::cores64()) return "it needs cores of 64 threads";
    if (tp_on()) return "not on a tensor split";
    if (moe_seg_env()) return "not with ARC_MOE_SEG";
    if (xcpu_on()) return "not with ARC_XCPU";
    if (XCache::xhost_mode() == 1) return "not with ARC_XHOST=1";
    if (getenv("ARC_XVERIFY") && atoi(getenv("ARC_XVERIFY")) != 0) return "not with ARC_XVERIFY";
    if (getenv("ARC_MOE_W8_CACHE_GB")) return "not with ARC_MOE_W8_CACHE_GB";
    return nullptr;
  }
  // (a layer with the types and sizes the kernels read)
  bool moe_xm_layer(const ExpertStore& st, size_t l) const {
    if (mtp_own_ && (int)l >= hp.n_layer) return false;  // (its records are built from its own file, engine_stream.h)
    const auto& i = st.layers[l];
    return i.rec && i.type[0] == GGML_IQ4_XS && i.type[1] == GGML_IQ4_XS && i.type[2] == GGML_Q4_K &&
           i.part[0] == 512ull * 1088 && i.part[1] == 512ull * 1088 && i.part[2] == 2048ull * 288;
  }
  // The buffers beside the records, bytes: a layer's scales; the experts' addresses; a small pass's input
  size_t xm_layer_bytes() const { return xm_rows_dn() + (size_t)hp.n_expert * hp.n_embd * 2; }
  size_t xm_ids_bytes() const { return (size_t)hp.n_expert * 12; }
  size_t xm_a1_bytes() const { return 8 * (size_t)hp.n_embd + 64; }
  // (xm_mm reads its rows in sixteens, up to 15 rows of 32 bytes past the last tile's: the bytes mhq_ has for them
  //  behind its rows, alloc_buffers; my_ is four times what its rows take)
  static constexpr size_t kXmPast = 512;
  size_t xm_past() const { return xc_ && !xs8_gu_ && !xc_->st.turn_rb.empty() ? kXmPast : 0; }
  int moe_xm_layers(const ExpertStore& st) const {
    int n = 0;
    for (size_t l = 0; l < st.layers.size(); ++l) n += moe_xm_layer(st, l);
    return n;
  }
  // Extra bytes for a dry load (--ctx auto, --plan-for), zero where the shared tiles will run
  uint64_t moe_xm_plan_bytes() {
    if (xs8_requested()) return xs8_plan_bytes();
    if (!moe_xm_on() || moe_xm_refused()) return 0;
    XCache x;
    plan_cache_layout(x);
    const uint64_t n = moe_xm_layers(x.st);
    return n ? n * xm_layer_bytes() + xm_ids_bytes() + xm_a1_bytes() + kXmPast : 0;
  }
  // ... and the load's own choice by room on a cache that is only planned (x: its layout and its tier), where
  // moe_turn_by_room makes it: the bytes are not counted where it says no
  void moe_xm_plan_by_room(XCache& x) {
    if (!xm_plan_ || moe_xm_env() || moe_xm_held(x, expert_cache_want(false, x))) return;
    gpu_bytes -= std::exchange(xm_plan_, 0);
  }
  void moe_xm_plan_by_room() {
    if (!xm_plan_ || moe_xm_env()) return;
    XCache x;
    plan_cache_layout(x);
    std::string note;
    const uint64_t ram = xram_size(x, note);
    if (ram >= (1ull << 30)) {  // (as plan_expert_cache: the tier's table only)
      x.st.set_ram(ram);
      x.st.set_complement(xtier_complement(x, ram));
    }
    moe_xm_plan_by_room(x);
  }
  // (these kernels' inline code changes values in place, so none may spill: kernel_spill, clrt.h)
  // told: the driver's answers, for the log
  static bool xm_spills(cl_kernel k, const char* name, std::string& told) {
    const uint32_t n = kernel_spill(k);
    told += std::string(" ") + name + " " + (n == ~0u ? "no count" : std::to_string(n));
    return n != 0;
  }
  static void xm_sound(cl_kernel k, const char* name, std::string& told) {
    if (xm_spills(k, name, told)) throw std::runtime_error("a kernel spills registers:" + told);
  }
  // Raw records stay readable by the small passes. Cache all handles before the first expert read.
  std::string xm8_src_;
  struct Xm8Plan {
    std::array<cl_kernel, 3> mm{};
  };
  std::vector<Xm8Plan> xm8_plan_;
  cl_kernel xm8_input_[2] = {};
  static constexpr int kXm8Lanes = 8, kXm8Rows = 64;

  static bool xm8_type(uint32_t t, bool down) {
    switch (t) {
      case GGML_IQ2_XXS: case GGML_IQ4_XS: return !down;
      case GGML_Q2_K: case GGML_IQ4_NL: case GGML_Q5_0: return down;
      case GGML_IQ2_S: case GGML_IQ3_XXS: case GGML_IQ3_S:
      case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K: case GGML_Q8_0: return true;
      default: return false;
    }
  }
  void xm8_build(Xm8Plan& plan, const uint32_t* type, bool turned) {
    const int E = hp.n_embd, F = hp.n_ff_exp;
    for (int i = 0; i < 3; ++i) {
      const bool dn = i == 2;
      const std::string shape = " -DXM_L=" + std::to_string(kXm8Lanes) + " -DXM_R=" + std::to_string(kXm8Rows) +
                                " -DXM_N=" + std::to_string(dn ? E : F) + " -DXM_K=" + std::to_string(dn ? F : E) +
                                (dn ? " -DXM_DOWN" : "");
      if (!xm8_input_[dn]) xm8_input_[dn] = kernel("xm8", "-DXM_PACK -DQT=8" + shape, "xm8_pack");
      const std::string defs = std::string(kGrf256) + "-DXCACHE -DQT=" + std::to_string(type[i]) + shape +
                               (turned ? " -DXM_TURNED" : "");
      plan.mm[i] = kernel("xm8", defs, "xm8_mm");
      if (!kernel_group_fits(xm8_input_[dn], kXm8Lanes) ||
          !kernel_group_fits(plan.mm[i], kXm8Lanes * ((dn ? F : E) / 256)))
        throw std::runtime_error("the driver refused the work-group size");
      // (its products write fresh registers, so a spill costs time, not the result; a few lie in the decode,
      //  once an expert and eight columns)
      std::string told;
      if (xm_spills(plan.mm[i], "xm8_mm", told))
        LOG_DBG("inferzero: xm8_mm spills:%s\n", told.c_str());
    }
  }
  void xm8_setup() {
    // Don't infer Alchemist from the lane count on an unknown card.
    if (!moe_xm_env() || strcmp(moe_xm_env(), "1") || zrt::integrated() ||
        gemm::kind_of(zrt::pci_device_id(), false, false, false) != gemm::Kind::XeHPG ||
        !cl_.xmx || (!xmx_ && !xmx_slow_) || xmx_emulated() || !mode_form().one_scale || fn_precise() || q2mm_ ||
        !hp.moe_std || !hp.expert_gate() || hp.n_embd_exp || hp.n_ff_exp_pad != hp.n_ff_exp ||
        tp_on() || moe_seg_env() || xcpu_on() || XCache::xhost_mode() == 1 || getenv("ARC_MOE_W8_CACHE_GB") ||
        (getenv("ARC_XVERIFY") && atoi(getenv("ARC_XVERIFY")))) return;
    const int E = hp.n_embd, F = hp.n_ff_exp;
    // At most eight slices share the local sums. Both directions use complete superblocks.
    if (E <= 0 || F <= 0 || E % 256 || F % 256 || E > 2048 || F > 2048) return;
    const auto& st = xc_->st;
    xm8_plan_.resize(st.layers.size());
    struct Soft {
      bool& flag;
      bool old;
      ~Soft() { flag = old; }
    } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    int ready = 0;
    for (size_t l = 0; l < st.layers.size() && l < (size_t)hp.n_layer; ++l) {
      const auto& rec = st.layers[l];
      bool fits = rec.rec != 0;
      for (int i = 0; i < 3; ++i)
        fits = fits && xm8_type(rec.type[i], i == 2) &&
               rec.part[i] == (size_t)E * F / 256 * raw_padded_sb_bytes(rec.type[i]);
      if (!fits) continue;
      Xm8Plan plan;
      try {
        xm8_build(plan, rec.type, false);
      } catch (const std::exception& e) {
        LOG_WRN("inferzero: ARC_MOE_XM layer %d keeps the shared tiles (%s)\n", (int)l, e.what());
        continue;
      }
      xm8_plan_[l] = plan;
      ++ready;
    }
    LOG_INF("inferzero: ARC_MOE_XM on 8 lanes for %d layers' prompt chunks, raw records\n", ready);
  }
  bool xm8_chunk(const Layer& L, int T) const {
    return T > 8 && (size_t)L.il < xm8_plan_.size() && xm8_plan_[L.il].mm[0] &&
           (xs8_gu_ || (!spec_ && batch_.empty()));
  }
  // my_ is free until down. Its first quarter holds the gathered inputs. mhsc_ serves both packs in turn.
  void xm8_pack(bool down, int n, int Mp) {
    cl_kernel k = xm8_input_[down];
    cl_mem out = down ? mhq_ : my_;
    const size_t K = down ? hp.n_ff_exp : hp.n_embd;
    if (!k || !out || !mhsc_ || !mh_ || !aq_ || !asc_ || !stok_ || n <= 0 || n > slots_ ||
        out->size < n * K || mhsc_->size < (size_t)n * sizeof(float) || stok_->size < (size_t)n * sizeof(int) ||
        (down ? mh_->size < n * K * sizeof(float)
              : Mp <= 0 || aq_->size < Mp * K || asc_->size < Mp * (K / 32) * sizeof(float)))
      throw std::runtime_error("xm8_pack: missing or short prompt buffers");
    set_args(k, 0, aq_, asc_, Mp, stok_, mh_, n, out, mhsc_);
    size_t local = kXm8Lanes, global = local * n;
    launch_bytes(n * (K * (down ? 5 : 2) + sizeof(float)));
    run(down ? "moe_quant" : "moe_gather", k, 1, &global, &local);
  }
  void xm8_mm(const Layer& L, int i, int n, cl_mem tab) {
    const bool dn = i == 2;
    const int N = dn ? hp.n_embd : hp.n_ff_exp, K = dn ? hp.n_ff_exp : hp.n_embd;
    cl_kernel k = xm8_plan_[L.il].mm[i];
    cl_mem out = dn ? my_ : mh_;
    if (!k || !tab || !tabs_ || !moffs_ || !mcursor_ || !swt_ || !out || out->size < (size_t)n * N * sizeof(float))
      throw std::runtime_error("xm8_mm: missing expert arguments or short output");
    // Scatter advances each cursor to the exclusive end of the expert's slot range.
    set_args(k, 0, tab, xoff(L, i), tabs_, moffs_, mcursor_, dn ? mhq_ : my_, mhsc_, n, out, swt_, (int)(i == 1));
    size_t local[2] = {(size_t)kXm8Lanes * (K / 256), 1};
    size_t global[2] = {local[0] * (N / kXm8Lanes), (size_t)hp.n_expert};
    const ProfX p = prof_x(8);
    if (p.known)
      launch_bytes(p.experts * xc_->st.layers[L.il].part[i] + p.slots * (K + N * (i == 1 ? 8 : 4)),
                   2 * p.padded * N * K, true);
    launch_tag(L.ex_type[i], dn ? "down" : i ? "up" : "gate");
    run(dn ? "moe_down" : "moe_gateup", k, 2, global, local);
  }

  // Which layers' records are turned: called once, after init_xmx and before the expert cache's first read. Anything
  // that reads a record another way (the CPU's experts, ARC_XHOST=1, the debug check, kept decoded copies, a split
  // model) leaves them all as the file has them
  void moe_turn_setup() {
    if (!xc_ || !moe_xm_on()) return;
    if (cl_.sg8) return xm8_setup();
    if (const char* why = moe_xm_refused()) {
      if (getenv("ARC_MOE_XM")) LOG_WRN("inferzero: ARC_MOE_XM: not taken (%s)\n", why);
      return;
    }
    auto& st = xc_->st;
    // (not even the whole card would do: no kernel is built for it)
    if (!moe_xm_env() && moe_xm_layers(st) && !moe_xm_held(*xc_, device_mem())) return moe_xm_no_room();
    std::vector<std::array<uint32_t, 3>> rb(st.layers.size(), {0u, 0u, 0u});
    int n = 0;
    for (size_t l = 0; l < st.layers.size(); ++l)
      if (moe_xm_layer(st, l)) rb[l] = {1088u, 1088u, 288u}, ++n;
    if (!n) return;
    std::string told;
    try {  // (every kernel a turned layer can need, built before a record is turned)
      for (const char* d : {"-DXM_ROWS -DXM_PL -DXM_GU", "-DXM_ROWS -DXM_PL"})
        xm_sound(xm_kernel("xm_rows", d), "xm_rows", told);
      for (int T : {1, 2, 4, 8}) {
        xm_sound(xm_kernel("xm_gu1", xm_gu1_defs(T), false), "xm_gu1", told);
        xm_sound(xm_kernel("xm_dn1", xm_tmx(T), T > 2), "xm_dn1", told);
      }
      if (moe_addr() & 2) {
        xm_sound(xm_kernel("xm_gu1", xm_gu1_defs(1) + " -DXM_XD", false), "xm_gu1", told);
        xm_sound(xm_kernel("xm_dn1", xm_tmx(1) + " -DXM_XD", false), "xm_dn1", told);
      }
      for (const char* k : {"moe_row_quant", "moe_route1"}) xm_row_kernel(k);
      xm_kernel("xm_scale", "-DXM_SMALL");
      for (const char* d : {"-DXM_SMALL", "-DXM_SMALL -DXM_SHH"}) xm_kernel("xm_combine", d);
      for (const char* k : {"xs_stage", "xs_mm"}) xm_sound(xe_kernel(k, "-DXE_SH"), k, told);
      // (xe_mm takes all 256 registers: ocloc 26.40 spills one on the B390)
      xm_four_ = xm_spills(xe_kernel("xe_mm"), "xe_mm", told) || !moe_xe_env();
      if (xm_four_) {
        for (const char* d : {"-DXM_MM -DXM_PL -DXM_GU", "-DXM_MM -DXM_PL"})
          xm_sound(xm_kernel("xm_mm", d), "xm_mm", told);
        for (const char* k : {"xm_gather", "xm_quant"}) xm_kernel(k, "-DXM_SMALL");
      }
    } catch (const std::exception& e) {
      LOG_WRN("inferzero: the experts with one scale a row did not build, the shared tiles instead: %s\n", e.what());
      return;
    }
    if (getenv("ARC_MOE_XM")) LOG_INF("inferzero: ARC_MOE_XM: bytes its kernels spill:%s\n", told.c_str());
    // (their buffers now, before the expert cache takes the room that is left)
    xm_rows_.assign(st.layers.size(), nullptr);
    xm_done_.assign(st.layers.size(), {});
    for (size_t l = 0; l < rb.size(); ++l)
      if (rb[l][0]) {
        xm_rows_[l] = buf(xm_layer_bytes());
        xm_done_[l].assign(hp.n_expert, 0);
      }
    xm_ids_ = buf(xm_ids_bytes());
    xm_a1_ = buf(xm_a1_bytes());
    st.turn_rb = std::move(rb);
  }
  void moe_xm_no_room() const {
    LOG_INF("inferzero: the experts keep a scale for every 32 columns: the GPU's cache and the RAM tier (%.1f GiB) do "
            "not hold all %.1f GiB of them (ARC_MOE_XM=1: one scale a row all the same)\n",
            xc_->st.ram_cap() / 1073741824.0, xc_->all_bytes() / 1073741824.0);
  }
  // The default's choice, once the weights and buffers are there and before the cache takes its room
  // (size_expert_cache). No: the records stay as in the file and the buffers are free again
  void moe_turn_by_room() {
    auto& st = xc_->st;
    if (xs8_gu_ || st.turn_rb.empty()) return;
    if (moe_xm_env() || moe_xm_held(*xc_, expert_cache_want(false, *xc_))) {
      LOG_INF("inferzero: %d layers' experts with one scale a row, their records turned (ARC_MOE_XM)%s\n",
              moe_xm_layers(st), xm_four_ ? ", a prompt's tiles in four launches (ARC_MOE_XE)" : "");
      return;
    }
    st.turn_rb.clear();
    for (cl_mem& m : xm_rows_) free_buf(m);
    xm_rows_.clear(), xm_done_.clear();
    free_buf(xm_ids_), free_buf(xm_a1_);
    moe_xm_no_room();
  }

  // The scales of this layer's experts that have none yet. kXmUse: before the layer's kernels, its experts in a slot
  // and those this step reads in the RAM tier; kXmTier: the tier's; kXmAll: both. Returns how many it made. The
  // addresses go in a table of its own, not through the layer's row in host memory: ensure() may just have written it,
  // and a kernel can still see the entries of before (engine_moe.h, issue #56)
  enum XmRows { kXmUse, kXmTier, kXmAll };
  int xm_rows(const Layer& L, XmRows what = kXmUse) {
    // (the cache forgot its records: some had failed to load and were zeros, and their scales with them)
    if (std::exchange(xm_forgets_, xc_->forgets) != xc_->forgets)
      for (auto& d : xm_done_) std::fill(d.begin(), d.end(), (char)0);
    auto& done = xm_done_[L.il];
    const size_t NE = hp.n_expert, row = (size_t)L.il * NE;
    std::vector<uint64_t> tab;  // (empty in nearly every call: no allocation)
    std::vector<int> ids;
    for (size_t e = 0; e < NE; ++e) {
      if (done[e]) continue;
      const int s = xc_->where[row + e];
      uint64_t a = 0;
      if (s >= 0 && what != kXmTier)
        a = (uint64_t)xc_->pools[xc_->pool_of[L.il]].addr[s];
      else if (s < 0 && (what != kXmUse || xc_->xh_busy(row + e)))
        a = (uint64_t)xc_->st.ram_src(L.il, (int)e);
      if (!a) continue;
      if (tab.empty()) tab.resize(NE + (NE + 1) / 2, 0);
      tab[e] = a;
      ids.push_back((int)e);
    }
    if (ids.empty()) return 0;
    memcpy(tab.data() + NE, ids.data(), ids.size() * 4);
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xm_ids_, CL_TRUE, 0, NE * 8 + ids.size() * 4, tab.data(), 0, nullptr,
                                  nullptr));
    for (int s = 0; s < 2; ++s) {
      cl_kernel k = xm_kernel("xm_rows", s ? "-DXM_ROWS -DXM_PL" : "-DXM_ROWS -DXM_PL -DXM_GU");
      const int o0 = xoff(L, s ? 2 : 0), o1 = xoff(L, 1);
      set_args(k, 0, xm_ids_, o0, o1, s ? from(xm_rows_[L.il], xm_rows_dn()) : xm_rows_[L.il], from(xm_ids_, NE * 8));
      size_t gws[2] = {(size_t)(s ? hp.n_embd : 2 * hp.n_ff_exp), ids.size()}, lws[2] = {16, 1};
      run("moe_rows", k, 2, gws, lws);
    }
    for (int e : ids) done[e] = 1;
    return (int)ids.size();
  }
  // Outside a request: at load every expert in a slot or the tier, while the server fills the tier those it added. The
  // kernels have run when it returns (a record of the tier may be given to another expert later). A failure leaves the
  // rest to their first use
  void xm_rows_ahead(XmRows what) {
    if (!xc_ || xs8_gu_ || xc_->st.turn_rb.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    int n = 0;
    try {
      for (const Layer& L : layers_)
        if (xm_turned(L)) n += xm_rows(L, what);
      if (n) clFinish(cl_.queue);
    } catch (const std::exception& e) {
      for (auto& d : xm_done_) std::fill(d.begin(), d.end(), (char)0);
      LOG_WRN("inferzero: the experts' row scales: %s; they are made when an expert is used\n", e.what());
      return;
    }
    if (what == kXmAll)
      LOG_INF("inferzero: the row scales of %d experts made at load in %.2f s (ARC_MOE_XM)\n", n,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }

  // ---- a pass of 1 - 8 rows: gate and up as sums (mh_ [slot][2][F] floats), then the down with its input made inside
  void xm_bytes1(int T, cl_mem tiles, uint64_t part) {  // (--prof)
    if (tiles != mtiles_) return;
    if (T == 1) return launch_bytes((uint64_t)hp.n_expert_used * (part + 8192));
    const ProfX p = prof_x(8);
    if (p.known) launch_bytes(p.experts * part + p.slots * 8192ull);
  }
  // (an item is 16 rows of an expert's gate or up. At one row a B580 has 1,280 threads for 512 items: then two threads
  //  an item, each half of its inputs)
  std::string xm_gu1_defs(int T) const {
    const size_t items = (size_t)T * hp.n_expert_used * 2 * hp.n_ff_exp / 16;
    return "-DXM_GU" + xm_tmx(T) + (items <= xm_groups() * 32 ? " -DXM_HALF" : "");
  }
  // (their input, a row with one scale, in xm_a1_: made beside one token's routing (moe.cl moe_route1 -DROW_KI), else
  //  before the first gate / up launch of the layer; a token's missing experts run in a second one, on the same rows)
  bool xm_in_ = false;  // (xm_a1_ holds this layer's)
  cl_mem xm_a1_scale() { return from(xm_a1_, 8 * (size_t)hp.n_embd); }
  cl_kernel xm_row_kernel(const char* name) {
    return kernel("moe", "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) + " -DNU=" +
                             std::to_string(hp.n_expert_used) + " -DTM=8 -DROW_KI=" + std::to_string(hp.n_embd), name);
  }
  // one token's routing (rl: its router's logits) and the experts' input, a work-group each
  void moe_xm_route1(cl_mem rl) {
    cl_kernel k = xm_row_kernel("moe_route1");
    set_args(k, 0, rl, sgate_, mtiles_, stok_, swt_, minv_, hco_, xm_a1_, xm_a1_scale());
    size_t g1 = 128, l1 = 64;
    run("moe_route", k, 1, &g1, &l1);
    xm_in_ = true;
  }
  // (tl: one token's tiles as the kernels' arguments, -DXM_XD: ARC_MOE_ADDR bit 2, expert.h with_expert_args)
  void moe_xm_gu1(const Layer& L, int T, cl_mem tiles, cl_mem xtab, const std::vector<int>* tl = nullptr) {
    xm_rows(L);
    cl_mem fs = xm_a1_scale();
    if (!std::exchange(xm_in_, true)) {
      cl_kernel k = xm_row_kernel("moe_row_quant");
      set_args(k, 0, hco_, xm_a1_, fs);
      size_t gws[2] = {64, (size_t)T}, lws[2] = {64, 1};
      run("moe_quant", k, 2, gws, lws);
    }
    cl_kernel k = xm_kernel("xm_gu1", xm_gu1_defs(T) + (tl ? " -DXM_XD" : ""), false);
    const int o0 = xoff(L, 0), o1 = xoff(L, 1);
    set_args(k, 0, xtab, o0, o1, tiles, xm_a1_, mh_, fs, stok_, xm_rows_[L.il]);
    size_t gws[1] = {xm_groups() * 1024}, lws[1] = {1024};
    xm_bytes1(T, tiles, 2ull * 512 * 1088);
    const auto go = [&] { run("moe_gateup", k, 1, gws, lws); };
    if (tl) with_expert_args(k, 9, L.il, *tl, go);
    else go();
  }
  // (each item makes its experts' input itself: made once a core instead, in a kernel of its own for one row, it was
  //  slower on the B580, docs/before-after.md)
  void moe_xm_dn1(const Layer& L, int T, cl_mem tiles, cl_mem xtab, const std::vector<int>* tl = nullptr) {
    const bool big = T > 2;  // (more rows' inputs than 128 registers hold)
    cl_kernel k = xm_kernel("xm_dn1", xm_tmx(T) + (tl ? " -DXM_XD" : ""), big);
    const int o0 = xoff(L, 2);
    set_args(k, 0, xtab, o0, tiles, mh_, my_, swt_, from(xm_rows_[L.il], xm_rows_dn()));
    const size_t l = big ? 512 : 1024;
    size_t gws[1] = {xm_groups() * l}, lws[1] = {l};
    xm_bytes1(T, tiles, 2048ull * 288);
    const auto go = [&] { run("moe_down", k, 1, gws, lws); };
    if (tl) with_expert_args(k, 7, L.il, *tl, go);
    else go();
  }

  // ---- a prompt's chunk
  void xm_mm(const char* name, Layer& L, bool down, cl_mem act, cl_mem out, cl_mem fa) {
    cl_kernel k = xm_kernel("xm_mm", down ? "-DXM_MM -DXM_PL" : "-DXM_MM -DXM_PL -DXM_GU");
    const int o0 = xoff(L, down ? 2 : 0), o1 = xoff(L, 1);
    set_args(k, 0, xc_->xtab[L.il], o0, o1, mtiles_, act, out, fa, stok_, swt_,
             down ? from(xm_rows_[L.il], xm_rows_dn()) : xm_rows_[L.il]);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    const int N = down ? hp.n_embd : 2 * hp.n_ff_exp, K = down ? hp.n_ff_exp : hp.n_embd;
    launch_bytes((uint64_t)hp.n_expert * N * (K / 256) * (down ? 144 : 136) +
                 (uint64_t)cur_T_ * hp.n_expert_used * (K + (down ? N * 2 : N)));
    run(name, k, 1, gws, lws);
  }
  // A tile from its tokens' rows to its outputs in one work-group, a whole core (moe_xe.cl; ARC_MOE_XE): instead of the
  // gathering, gate / up, the quantizing and down (=0), whose results go through memory
  static bool moe_xe_env() {
    static const bool on = !getenv("ARC_MOE_XE") || atoi(getenv("ARC_MOE_XE")) != 0;
    return on;
  }
  void moe_xe(Layer& L, int T, cl_mem fs) {
    cl_kernel k = xe_kernel("xe_mm");
    const int o0 = xoff(L, 0), o1 = xoff(L, 1), o2 = xoff(L, 2);
    set_args(k, 0, xc_->xtab[L.il], o0, o1, o2, mtiles_, aq_, asct_, fs, stok_, swt_, xm_rows_[L.il],
             from(xm_rows_[L.il], xm_rows_dn()), my_);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    launch_bytes((uint64_t)hp.n_expert * (2ull * 512 * 1088 + 2048ull * 288) +
                 (uint64_t)T * hp.n_expert_used * hp.n_embd * 3);
    run("moe_xe", k, 1, gws, lws);
    xe_done_ = true;
  }
  // (asct_: the scales as parts of their token's, halves, then the tokens' scales)
  cl_mem xm_fs() { return from(asct_, (size_t)max_chunk * (hp.n_embd / 32) * 2); }
  // gate / up: the tiles' inputs, then silu(gate) up into mh_ [slot][F] halves; or the whole of the experts (moe_xe)
  void moe_xm_gu(Layer& L, int T, int Mp) {
    xm_rows(L);
    cl_mem fs = xm_fs();
    xe_done_ = false;
    {
      cl_kernel k = xm_kernel("xm_scale", "-DXM_SMALL");
      set_args(k, 0, asc_, Mp, fs, asct_);
      size_t gws[1] = {((size_t)T + 15) / 16 * 16}, lws[1] = {16};
      run("moe_gather", k, 1, gws, lws);
    }
    if (!xm_four_) return moe_xe(L, T, fs);
    if (!xm_span_) xm_span_ = buf((size_t)slots_ * 8);
    cl_kernel k = xm_kernel("xm_gather", "-DXM_SMALL");
    set_args(k, 0, aq_, asct_, stok_, mtiles_, my_, xm_span_);
    size_t gws[2] = {16, ((size_t)T * hp.n_expert_used / 64 + hp.n_expert) * 8}, lws[2] = {16, 1};
    launch_bytes(2ull * T * hp.n_expert_used * hp.n_embd);
    run("moe_gather", k, 2, gws, lws);
    xm_mm("moe_gateup", L, false, my_, mh_, fs);
  }
  void moe_xm_quant(int T) {
    if (xe_done_) return;
    cl_kernel k = xm_kernel("xm_quant", "-DXM_SMALL");
    const int n = T * hp.n_expert_used;
    set_args(k, 0, mh_, xm_span_, n, mhq_, mhsc_);
    size_t gws[2] = {16, (size_t)n}, lws[2] = {16, 1};
    run("moe_quant", k, 2, gws, lws);
  }
  void moe_xm_dn(Layer& L) {
    if (!xe_done_) xm_mm("moe_down", L, true, mhq_, my_, mhsc_);
    xe_done_ = false;
  }
  // The shared expert of a chunk the same way (moe_xe.cl -DXE_SH; ARC_MOE_XS): its Q8_0 rows staged at one scale a row
  // (in the staging buffers of their roles), then 64 tokens a core from the block's input to its output, halves in
  // msh_. Without (=0): three products with a scale every 32 values
  bool moe_xs_on(const Layer& L, int T) const {
    static const bool env = !getenv("ARC_MOE_XS") || atoi(getenv("ARC_MOE_XS")) != 0;
    auto ok = [&](const GpuWeight& w, int N, int K) {
      return w.type == GGML_Q8_0 && w.raw && !w.host && w.N == N && w.K == K && stage_q_[w.role] && stage_h_[w.role];
    };
    return env && T > 8 && !xs8_gu_ && xm_turned(L) && ok(L.gate_sh, 512, 2048) && ok(L.up_sh, 512, 2048) &&
           ok(L.down_sh, 2048, 512) && L.gate_sh.role != L.up_sh.role && L.up_sh.role != L.down_sh.role &&
           L.gate_sh.role != L.down_sh.role;
  }
  void moe_xs(Layer& L, int T) {
    const GpuWeight* w[3] = {&L.gate_sh, &L.up_sh, &L.down_sh};
    for (const GpuWeight* p : w) {
      cl_kernel k = xe_kernel("xs_stage", "-DXE_SH");
      const int S = p->K / 256;
      set_args(k, 0, p->raw, S, stage_q_[p->role], stage_h_[p->role]);
      stage_owner_[p->role] = nullptr;  // (not decode_w8's form)
      size_t g1 = p->N, l1 = 16;
      launch_bytes((uint64_t)p->N * (S * 272 + p->K));
      run("moe_sh_stage", k, 1, &g1, &l1);
    }
    cl_kernel k = xe_kernel("xs_mm", "-DXE_SH");
    set_args(k, 0, aq_, asct_, xm_fs(), T, stage_q_[w[0]->role], stage_q_[w[1]->role], stage_q_[w[2]->role],
             stage_h_[w[0]->role], stage_h_[w[1]->role], stage_h_[w[2]->role], msh_);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    launch_bytes((uint64_t)T * hp.n_embd * 3 + 3ull * 512 * 2048);
    run("moe_shared", k, 1, gws, lws);
    xs_done_ = true;
  }
  void moe_xm_combine(int T) {
    cl_kernel k = xm_kernel("xm_combine", xs_done_ ? "-DXM_SMALL -DXM_SHH" : "-DXM_SMALL");
    xs_done_ = false;
    set_args(k, 0, hco_, msh_, sgate_, my_, minv_);
    size_t gws[2] = {(size_t)16 * hp.n_embd / 256, (size_t)T}, lws[2] = {16, 1};
    run("moe_combine", k, 2, gws, lws);
  }
