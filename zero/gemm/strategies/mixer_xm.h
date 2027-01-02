// Qwen4's hyper-connection mixers in 16-bit floats on XMX (zero/kernels/hc_xm.cl, hc_xm8.cl; ARC_HC_XM),
// instead of hc_mix's int8 form; from inferzero-140V (NOTICE), changed. A part of class Engine (zero/engine.h),
// included inside the class body, not a header of its own.
//
// At load every layer's down (Q8_0) and up (the file's Q6_K, or Q8_0) rows are laid 16 side by side (hx_turn); no
// other kernel reads such rows, so hx_turn decides once, after the XMX check and once every kernel has built, and a
// pass of any length takes the kernels here afterwards. The output's mixer and the MTP block's keep hc_mix.
//
// A prompt chunk (over 8 rows): from its first layer to its last the residual streams lie in x_ (or the chunk's view of
// it) as halves in tiles of 16 tokens, in the buffer's first half; the streams' 1 / rms follow in its second half.
// Whoever reads the streams as floats comes after hx_leave (the n-gram block, the end of the layers). hc_gate_, which
// the int8 form fills with gates, holds the small arrays between these kernels.
//
// Without turned rows (hx_small_ false): prompt chunks only. hc_stage.cl stages a chunk's rows from the ones as
// loaded, in any form of zero/hc_rows.h, and a pass of 1 - 8 rows runs as without ARC_HC_XM. So on 8 lanes (hx8_:
// Alchemist, the Arc 140T / 130T; hc_xm8.cl) unless ARC_HC_XM has 4 added, and on 16 for Flash Next and for the files
// whose rows are not Q8_0 (down) and Q6_K or Q8_0 (up). With the 4 the rows are turned on 8 lanes too, 8 side by side,
// and hc_xm8.cl has the small passes: two launches for any number of rows, each a work-group of 8-row threads a core.
//
// In the modes of two passes (Balanced, Precise) the block's input keeps what its int8 values miss too (-DQ2_AQ), a
// chunk's made from the 16-bit values, a small pass's from the floats; and a chunk's stands in hco_ as floats for a
// layer with float products of it (-DHX_FLT, hx_floats), as a small pass's always does.

  bool hx_turned_ = false;             // the layers' mixers run here
  bool hx_small_ = false;              // ... passes of 1 - 8 rows too: the rows are turned, for no other kernel
  bool hx_upq8_ = false;               // ... and up's are Q8_0 (-DHX_UPQ8), not Q6_K
  bool hx8_ = false;                   // ... on 8 lanes
  // (the threads a work-group there has at most. Not 64, a core's: no faster with Qwen4, and Flash Next's first two
  //  layers did not end within 20 minutes on an A770, 2027-01-02, the cause not known)
  static constexpr int hx8_th_ = 32;
  cl_mem hx_w_[2][2] = {};             // a chunk's staged rows: [attention / FFN mixer][down / up]
  const void* hx_own_[2] = {};         // (whose they are: a layer's chunks after the first find them made)
  std::set<cl_mem> hx_live_;           // the streams that are in halves now
  bool hx_due_ = false;                // (a chunk's block output still to be added: by the next hx_down, or hx_flush)
  int hx_gi_ = 0;                      // (which of the two hx_g the last hx_lo wrote)
  bool hx_pend_ = false;               // (a small pass's block output still to be added: hco_, weights in hc_lo_)
  cl_mem hx1_b_ = nullptr;
  int hx_n() const { return hp.hc_lr + 16; }  // (down's outputs: the low rank, the 4 inject logits, zeros)
  cl_kernel hx_kernel(const char* name, const std::string& defs, bool big = true) {
    return kernel(hx8_ ? "hxm8" : "hxm", (big ? "-cl-intel-256-GRF-per-thread " : "") + defs + hx_sizes(), name);
  }
  // (the sizes the kernels are built for where they are not Qwen4's: Flash Next's 2,560 values a stream, low rank 320)
  std::string hx_sizes() const {
    return (hp.n_embd == 2048 ? "" : " -DE=" + std::to_string(hp.n_embd)) +
           (hp.hc_lr == 256 ? "" : " -DLR=" + std::to_string(hp.hc_lr));
  }
  // the kernel that stages a matrix's rows from the ones as loaded
  cl_kernel hx_stage_kernel(const char* name, const GpuWeight& w) {
    return kernel("hxs", "-DSG=" + std::to_string(hx_ln()) + hc_weight_defs(w) + hx_sizes(), name);
  }
  const char* hx_upd() const { return hx_upq8_ ? " -DHX_UPQ8" : ""; }
  size_t hx_up_row() const { return hx_upq8_ ? 272 : 216; }  // (bytes of 256 values, turned)
  std::string hx1_defs(int T) const {
    return " -DTR=" + std::to_string(T) + (hx1_slice(T) == 512 ? "" : " -DSL=" + std::to_string(hx1_slice(T)));
  }
  // The values of a slice of the down projection's sums (-DSL), a thread for 16 of its rows: 256 where the GPU has the
  // threads for all of those at once (128 registers: one row to four), else 512
  int hx1_slice(int T) const {
    if (hx8_) return 256;
    const size_t items = (size_t)(hx_n() / 16) * (hp.hce() / 256);
    return T <= 4 && xm_groups() * 64 >= items ? 256 : 512;
  }
  // hx1_up's outputs a work-group where it quantizes the block's input itself (-DHX_QEND, one row to four), 0: a launch
  // of its own does (hx1_quant). A group's threads are all four streams' of those outputs, and there are as many groups
  // as the cores hold one each, in powers of two: 16 of 128 on 20 cores, 8 of 256 on 8
  int hx1_qend(int T) const {
    if (hx8_) return 64;  // (32 threads of 8 rows, 32 groups)
    if (T > 4) return 0;
    int n = 256;
    while (n > 64 && (size_t)hp.n_embd / n * 2 <= xm_groups()) n /= 2;
    return n;
  }
  std::string hx_passes() const { return q2mm_ ? q2_defs_ : std::string(); }  // (the block's input: its int8 passes)
  std::string hx1_qdefs(int T) const {
    if (hx8_) return hx_passes();
    const int n = hx1_qend(T);
    return n ? " -DHX_QEND=" + std::to_string(n) + hx_passes() : "";
  }
  // (hx_down with the block before's output still to add)
  std::string hx_pend_defs() const {
    if (hx8_) return hx_down_defs() + " -DHX_PEND";
    return "-DHX_DOWN -DHX_PEND -DHX_YB=" + std::to_string(hp.n_embd * 4 - 1);
  }
  std::string hx_down_defs() const { return "-DHX_DOWN" + (hx8_ ? hx8_defs(hx8_wr_down()) : ""); }
  std::string hx_up_defs() const { return "-DHX_UP" + (hx8_ ? hx8_defs(hx8_wr_up()) : ""); }
  // (the block's input in front of block b: with the second pass's rows where the mode has two, and as floats in hco_
  //  where the layer reads those: the DeltaNet's decay / update projections, the router)
  bool hx_floats(const Layer& L, int b) const { return b ? L.router_bf16 != nullptr : L.ab_f32 != nullptr; }
  std::string hx_quant_defs(bool floats) const {
    return "-DHX_QUANT" + hx_passes() + (floats ? " -DHX_FLT" : "");
  }
  bool hx_quant_big(bool floats) const { return hx8_ || floats; }  // (with 128 registers these spill)
  bool hx_on(int T) const { return hx_turned_ && T > 8; }
  // whether a pass of T rows runs here (run_layer)
  bool hx_takes(int T) const { return hx_turned_ && (hx_small_ || T > 8); }
  size_t hx_ln() const { return hx8_ ? 8 : 16; }  // (the lanes; a thread of the small launches has as many tokens)
  // (a work-group's rows of threads on 8 lanes, 32 tokens each: the down projection has LR / 32 threads in a row, 10
  //  for Flash Next, where 3 rows let two groups into a core of 64 threads; the up projection 8)
  int hx8_wr_down() const { return hx8_th_ / (hp.hc_lr / 32); }
  int hx8_wr_up() const { return hx8_th_ / 8; }
  std::string hx8_defs(int wr) const {
    return " -DWR=" + std::to_string(wr) + (gemm_kind() == gemm::Kind::XeHPG ? " -DSPLIT" : "");
  }
  // hc_gate_'s parts: down's sums [T][4][LR + 16] halves, the up projection's input [T][LR] halves, the streams'
  // weights [T][4] floats (the last block's and the next one's), the block's input [T][E] halves
  cl_mem hx_p() { return hc_gate_; }
  cl_mem hx_a() { return from(hc_gate_, (size_t)max_chunk * 4 * hx_n() * 2); }
  cl_mem hx_g(int i) {
    return from(hc_gate_, (size_t)max_chunk * ((4 * hx_n() + hp.hc_lr) * 2 + (i ? 16 + hp.n_embd * 2 : 0)));
  }
  cl_mem hx_m() { return from(hc_gate_, (size_t)max_chunk * ((4 * hx_n() + hp.hc_lr) * 2 + 16)); }
  // the streams' 1 / rms [T][4] floats
  cl_mem hx_rinv() { return from(x_, (size_t)max_chunk * hp.hce() * 2); }

  // x_'s float rows into tiles
  void hx_enter(int T) {
    const size_t tiles = ((size_t)T + 63) / 64 * 4;
    cl_kernel k = hx_kernel("hx_in", "-DHX_CONV");
    set_args(k, 0, x_, hc_gate_, T);
    size_t gws[2] = {4 * hx_ln(), tiles * 16 / hx_ln()}, lws[2] = {hx_ln(), 1};
    run("hc_conv", k, 2, gws, lws);
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_gate_, x_, 0, 0, tiles * 16 * hp.hce() * 2, 0, nullptr, nullptr));
    hx_live_.insert(x_), hx_due_ = false;
  }
  // and back
  void hx_leave(int T) {
    hx_flush(T);
    if (!hx_live_.erase(x_)) return;
    const size_t tiles = ((size_t)T + 15) / 16;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hc_gate_, 0, 0, tiles * 16 * hp.hce() * 2, 0, nullptr, nullptr));
    cl_kernel k = hx_kernel("hx_out", "-DHX_CONV");
    int r0 = 0;
    set_args(k, 0, x_, hc_gate_, r0, T, r0);
    size_t gws[2] = {4 * hx_ln(), tiles * 16 / hx_ln()}, lws[2] = {hx_ln(), 1};
    run("hc_conv", k, 2, gws, lws);
  }
  // the streams += their weights times the block's output (hco_, floats): by the next mixer of these rows where it
  // follows at once (hx_down -DHX_PEND; the same bits), else here (hx_flush)
  void hx_flush(int T) {
    if (!hx_due_) return;
    cl_kernel k = hx_kernel("hx_add", "-DHX_ADD");
    set_args(k, 0, x_, hco_, hx_g(hx_gi_));
    size_t gws[2] = {4 * hx_ln(), ((size_t)T + hx_ln() - 1) / hx_ln()}, lws[2] = {hx_ln(), 1};
    launch_bytes((uint64_t)T * hp.hce() * 4 + (uint64_t)T * hp.n_embd * 4);
    run("hc_combine", k, 2, gws, lws);
    hx_due_ = false;
  }
  // a chunk's mixer in front of block b (0 the attention's, 1 the FFN's): its input quantized into aq_ / asc_ / absum_
  void hx_mix(Layer& L, int b, int T, int Mp) {
    const GpuWeight &down = L.hc_down[b], &up = L.hc_up[b];
    if (hx_own_[b] != &L) {
      cl_kernel k = hx_small_ ? hx_kernel("hx_stage_down", "-DHX_STAGET") : hx_stage_kernel("hx_stage_down", down);
      set_args(k, 0, down.raw, L.hc_norm[b], hx_w_[b][0]);
      size_t gws[2] = {(size_t)hx_n(), (size_t)hp.hce() / 256}, lws[2] = {hx_ln(), 1};
      run("hc_stage", k, 2, gws, lws);
      cl_kernel u = hx_small_ ? hx_kernel("hx_stage_up", std::string("-DHX_STAGET") + hx_upd())
                              : hx_stage_kernel("hx_stage_up", up);
      set_args(u, 0, up.raw, hx_w_[b][1]);
      size_t g1 = hp.hce(), l1 = hx_ln();
      run("hc_stage", u, 1, &g1, &l1);
      hx_own_[b] = &L;
    }
    int tiles = (T + 63) / 64, MM = Mp, end = tiles * 64;
    // (8 lanes: work-groups of 32 x wr tokens)
    const auto groups8 = [&](size_t wr) { return ((size_t)end + 32 * wr - 1) / (32 * wr); };
    {
      cl_kernel k = hx_kernel("hx_down", hx_due_ ? hx_pend_defs() : hx_down_defs());
      float eps = hp.eps;
      set_args(k, 0, x_, hx_w_[b][0], hx_p(), hco_, hx_g(hx_gi_), hx_rinv(), eps);
      if (hx8_) set_args(k, 7, end);
      const size_t wr = hx8_wr_down(), l8[2] = {(size_t)hp.hc_lr / 4, wr}, g8[2] = {groups8(wr) * hp.hc_n * l8[0], wr};
      size_t ld = hp.hc_lr / 4, gd = (size_t)tiles * hp.hc_n * ld;  // (LR / 64 threads a group)
      launch_bytes((uint64_t)T * (hp.hce() * 2 + (hx_due_ ? hp.hce() * 2 + hp.hce() * 4 : 0)) +
                       (uint64_t)hx_n() * hp.hce() * 2,
                   2ull * T * hx_n() * hp.hce(), false);
      if (hx8_) run("hc_down", k, 2, g8, l8);
      else run("hc_down", k, 1, &gd, &ld);
      hx_due_ = false, hx_gi_ ^= 1;
    }
    {
      cl_kernel k = hx_kernel("hx_lo", "-DHX_LO");
      set_args(k, 0, hx_p(), hx_rinv(), hx_a(), hx_g(hx_gi_), T);
      size_t gws[2] = {hx_ln(), (size_t)end / hx_ln()}, lws[2] = {hx_ln(), 1};
      run("hc_lo", k, 2, gws, lws);
    }
    {
      cl_kernel k = hx_kernel("hx_up", hx_up_defs());
      int n = hx8_ ? end : tiles;
      set_args(k, 0, x_, hx_w_[b][1], hx_a(), hx_rinv(), L.hc_norm[b], hx_m(), n);
      launch_bytes((uint64_t)T * (hp.hce() * 2 + hp.n_embd * 2) + (uint64_t)hp.hce() * hp.hc_lr * 2,
                   2ull * T * hp.hc_lr * hp.hce(), false);
      const size_t wr = hx8_wr_up(), l8[2] = {64, wr}, g8[2] = {groups8(wr) * (hp.n_embd / 128) * 64, wr};
      size_t g1 = xm_groups() * 512, l1 = 512;
      if (hx8_) run("hc_up", k, 2, g8, l8);
      else run("hc_up", k, 1, &g1, &l1);
    }
    {
      const bool fl = hx_floats(L, b);
      cl_kernel k = hx_kernel("hx_quant", hx_quant_defs(fl), hx_quant_big(fl));
      set_args(k, 0, hx_m(), aq_, asc_, absum_, MM, T);
      if (fl) set_args(k, 6, hco_);
      size_t gws[2] = {hx_ln() * hp.n_embd / 128, ((size_t)Mp + hx_ln() - 1) / hx_ln()}, lws[2] = {hx_ln(), 1};
      run("hc_quant", k, 2, gws, lws);
    }
    h8_pre_live_ = false, h8_last_K_ = -1;
  }

  // (whether a small pass's kernels take the larger register file: with 128 they spill from these rows on)
  bool hx1_big(int T) const { return T > (hx8_ ? 2 : 4); }

  // ---- a pass of 1 - 8 rows: the mixer in front of block b, with the block output before it still to add (hx_pend_)
  void hx1_mix(Layer& L, int b, int T, int Mp) {
    const size_t KS = hp.hce() / 256, P = 8 * KS * hx_n() * 4, S = (8 * KS * 4 + 63) / 64 * 64, G = 8 * 4 * 4;
    cl_mem p = hx1_b_, sq = from(hx1_b_, P), gw = from(hx1_b_, P + S), mp = from(hx1_b_, P + S + (G + 63) / 64 * 64);
    const bool big = hx1_big(T);
    const size_t l = big ? 512 : 1024;
    size_t g1 = xm_groups() * l, l1 = l;
    if (hx8_) l1 = (size_t)hx_n(), g1 = KS * l1;  // (a work-group a slice: a thread for 8 of the rows)
    int add = hx_pend_ ? 1 : 0;
    float eps = hp.eps;
    {
      cl_kernel k = hx_kernel("hx1_down", "-DHX1_DOWN" + hx1_defs(T), big);
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_down[b].raw, p, sq, gw, add);
      launch_bytes((uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)T * (hp.hce() * 4 + hp.n_embd * 4));
      run("hc_down1", k, 1, &g1, &l1);
    }
    const int qend = hx1_qend(T);
    int MM = Mp;
    {
      cl_kernel k = hx_kernel("hx1_up", "-DHX1_UP" + hx1_defs(T) + hx1_qdefs(T) + hx_upd(), big);
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_up[b].raw, p, sq, gw, mp, eps, add);
      if (qend) set_args(k, 11, hco_, aq_, asc_, absum_, MM);
      launch_bytes((uint64_t)hp.hce() * hx_up_row() + (uint64_t)T * hp.hce() * 12);
      // (a thread makes 16 outputs and no more: as many groups as all of them take)
      size_t lu = qend ? (size_t)qend * hp.hc_n : l;
      size_t gu = qend ? (size_t)hp.hce() : std::max(g1, ((size_t)hp.hce() + l - 1) / l * l);
      run("hc_up1", k, 1, &gu, &lu);
    }
    if (!qend) {
      cl_kernel k = hx_kernel("hx1_quant", "-DHX1_QUANT" + hx_passes(), false);
      set_args(k, 0, mp, hco_, aq_, asc_, absum_, MM, T);
      const size_t lq = hp.n_embd / 8;
      size_t gws[2] = {lq, (size_t)Mp}, lws[2] = {lq, 1};
      run("quant", k, 2, gws, lws);
    }
    rd_bytes += (uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)hp.hce() * hx_up_row();
    hx_pend_ = false;
    h8_pre_live_ = false, h8_last_K_ = -1;
  }
  void hx1_flush(int T) {
    if (hx_pend_) hc_combine(hx_n(), T);
    hx_pend_ = false;
  }
  void hx1_layer(Layer& L, int T, int Mp) {
    if (&L == &layers_.front()) hx_pend_ = false;  // (a cancelled pass may have left its mark)
    if (L.il == hp.ple_layer) hx1_flush(T), ple_block(L, T, Mp);
    hx1_mix(L, 0, T, Mp);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    hx_pend_ = true;
    hx1_mix(L, 1, T, Mp);
    layer_moe(L, T, Mp);
    hx_pend_ = true;
    if (&L == &layers_.back()) hx1_flush(T);
  }
  // a layer of a pass of any length (run_layer)
  void hx_layer(Layer& L, int T, int Mp) {
    hc_pend_ld_ = -1;
    if (T <= 8) return hx1_layer(L, T, Mp);
    if (&L == &layers_.front()) hx_live_.erase(x_), hx_due_ = false;  // (a cancelled pass may have left its marks)
    if (L.il == hp.ple_layer) hx_leave(T), ple_block(L, T, Mp);
    if (!hx_live_.count(x_)) hx_enter(T);
    hx_mix(L, 0, T, Mp);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    hx_due_ = true;
    hx_mix(L, 1, T, Mp);
    layer_moe(L, T, Mp);
    hx_due_ = true;
    if (!hc_lfuse_seq_) hx_flush(T);  // (another chunk's layer runs next, in the same output and weight rows)
    if (&L == &layers_.back()) hx_leave(T);
  }

  // ---- at load: the projections' rows 16 side by side, 8 on 8 lanes
  // (rb: a row's bytes, a multiple of 4)
  void hx_turn_rows(uint32_t* o, const uint8_t* in, size_t rb, int rows) const {
    const size_t nd = rb / 4;
    const int n = (int)hx_ln();
#pragma omp parallel for
    for (int g = 0; g < rows / n; ++g)
      for (int r = 0; r < n; ++r) {
        const uint32_t* p = (const uint32_t*)(in + (size_t)(g * n + r) * rb);
        uint32_t* q = o + (size_t)g * nd * n + r;
        for (size_t x = 0; x < nd; ++x) q[x * n] = p[x];
      }
  }
  const GgufTensor* hx_up_file(const Layer& L, int b) const {
    return f_.find("blk." + std::to_string(L.il) + (b ? ".hc_ffn_up.weight" : ".hc_attn_up.weight"));
  }
  // (whether a mixer's rows can be turned: down Q8_0, up Q6_K in the file or Q8_0 on the card)
  bool hx_rows_ok(const Layer& L, int b, bool q8) const {
    const GpuWeight &d = L.hc_down[b], &u = L.hc_up[b];
    const GgufTensor* t = hx_up_file(L, b);
    return d.type == GGML_Q8_0 && d.N == hx_n() && d.raw && !d.wq && !d.host && u.raw && !u.wq && !u.host &&
           (q8 ? u.type == GGML_Q8_0 && u.N == hp.hce() && u.K == hp.hc_lr
               : t && t->type == GGML_Q6_K && t->data && t->nbytes == (size_t)hp.hce() * 210);
  }
  // (whether hc_stage.cl reads the rows as loaded: every form of zero/hc_rows.h, on this card)
  bool hx_plain_ok(const Layer& L, int b) const {
    const auto form = [](uint32_t t) {
      return t == GGML_Q8_0 || t == GGML_F32 || t == GGML_BF16 || t == kHcQ8S || t == kHcQ6S || t == kHcQ4S;
    };
    const GpuWeight &d = L.hc_down[b], &u = L.hc_up[b];
    return (form(d.type) || d.type == kHcQ8F) && d.raw && !d.host && d.N == hx_n() && d.K == hp.hce() &&
           form(u.type) && u.raw && !u.host && u.N == hp.hce() && u.K == hc_lr_pad();
  }
  // (ARC_HC_XM on 8 lanes: 1 prompt chunks, 5 the small passes too)
  void hx_turn() {
    const char* e = getenv("ARC_HC_XM");
    const bool x8 = cl_.sg8, asked = e && *e;
    if (!hp.hc || opt.dry || opt.no_weights || !(e && *e ? atoi(e) != 0 : gemm_defaults().hc_xm)) return;
    const char* why = nullptr;
    if (hp.n_embd % 512 || hp.hc_n != 4 || (hp.hc_lr != 256 && hp.hc_lr != 320)) why = "not for mixers of this size";
    // (right but slower than DP4a in the GEMMs, as on every A770, is a pass: these kernels are timed by themselves)
    else if ((!xmx_ && !xmx_slow_) || !cl_.xmx) why = "it needs XMX that passed its check";
    else if (!x8 && !zrt::cores64()) why = "it needs cores of 64 threads";
    else if (tp_on() || opt.pp_size > 1) why = "not on a split model";
    else if (moe_seg_env()) why = "not with ARC_MOE_SEG";
    else if (dfl_ || !opt.dflash.empty()) why = "not with DFlash2";
    else if (opt.slots > 8) why = "not with more than 8 chats at once";
    else if (dbg_rows) why = "not with the debug rows";
    else if (max_chunk % 64) why = "it needs prompt chunks of a multiple of 64 tokens";
    else if (!act32_for(false)) why = "it needs input scales a block of 32";
    const bool qwen4 = hp.qwen4 && hp.n_embd == 2048 && hp.hc_lr == 256, two = fn_precise() || q2mm_;
    const int xm = e ? atoi(e) : 0;
    bool turn = (!x8 || (xm > 0 && (xm & 4))) && qwen4, plain = true, floats = false;
    const bool q8 = !layers_.empty() && layers_.front().hc_up[0].type == GGML_Q8_0;
    for (const Layer& L : layers_) {
      if (why) break;
      if (L.ix_w) why = "the sparse attention's indexer reads the mixers' output as floats";
      floats = floats || hx_floats(L, 0) || hx_floats(L, 1);
      turn = turn && hx_rows_ok(L, 0, q8) && hx_rows_ok(L, 1, q8);
      plain = plain && hx_plain_ok(L, 0) && hx_plain_ok(L, 1);
    }
    if (!why && !turn && !plain) why = "a mixer's rows are not on the card in a form it reads";
    // (the default: Qwen4 in Fast and Balanced. Not in Precise, whose right tool calls fell from 216 to 202 of 240 on a
    //  B580, 2027-01-02, and not for Flash Next, whose KL and tool calls with them were not measured)
    if (!why && !asked && (!hp.qwen4 || mode_form().runs == 1)) return;
    if (why) {
      if (asked) LOG_WRN("inferzero: ARC_HC_XM: not taken (%s)\n", why);
      return;
    }
    hx_upq8_ = turn && q8;
    const size_t nd = (size_t)hx_n() * (hp.hce() / 256) * 272, nu = (size_t)hp.hce() * hx_up_row(), W = hp.hce();
    const size_t KS = W / 256, P = 8 * KS * hx_n() * 4, S = (8 * KS * 4 + 63) / 64 * 64;
    hx8_ = x8, hx_small_ = turn;
    const bool was = zrt::oom_throws;
    zrt::oom_throws = true;    // (no room: the int8 mixers, not the end of the load)
    std::vector<cl_mem> made;  // (the staged rows' four, the small passes', each layer's two up projections)
    try {  // (every kernel and buffer first: once a row is turned there is no way back)
      const auto need = [&](const char* name, const std::string& defs, bool big = true) {
        if (kernel_spill(hx_kernel(name, defs, big))) throw std::runtime_error(std::string(name) + " spills");
      };
      for (const char* k : {"hx_in", "hx_out"}) need(k, "-DHX_CONV");
      need("hx_add", "-DHX_ADD"), need("hx_down", hx_down_defs()), need("hx_down", hx_pend_defs());
      need("hx_lo", "-DHX_LO"), need("hx_up", hx_up_defs());
      need("hx_quant", hx_quant_defs(false), hx_quant_big(false));
      if (floats) need("hx_quant", hx_quant_defs(true), hx_quant_big(true));
      if (turn) for (const char* k : {"hx_stage_down", "hx_stage_up"}) need(k, std::string("-DHX_STAGET") + hx_upd());
      for (size_t i = 0; !turn && i < 2 * layers_.size(); ++i) {
        const Layer& L = layers_[i / 2];
        if (kernel_spill(hx_stage_kernel("hx_stage_down", L.hc_down[i % 2])) ||
            kernel_spill(hx_stage_kernel("hx_stage_up", L.hc_up[i % 2])))
          throw std::runtime_error("hc_stage.cl spills");
      }
      for (int T = 1; T <= 8 && turn; ++T)
        need("hx1_down", "-DHX1_DOWN" + hx1_defs(T), hx1_big(T)),
            need("hx1_up", "-DHX1_UP" + hx1_defs(T) + hx1_qdefs(T) + hx_upd(), hx1_big(T));
      if (turn && !x8) need("hx1_quant", "-DHX1_QUANT" + hx_passes(), false);
      const auto room = [&](size_t n) { made.push_back(buf(n)); };
      for (int b = 0; b < 2; ++b) room((size_t)hx_n() * W * 2 + 4096), room(W * hp.hc_lr * 2 + 4096);
      if (turn) room(P + S + 8 * 4 * 4 + 8 * W * 4 + 192);
      for (size_t i = 0; turn && !hx_upq8_ && i < 2 * layers_.size(); ++i) room(nu + kRawSlack);
    } catch (const std::exception& x) {
      zrt::oom_throws = was;
      for (cl_mem m : made) free_buf(m);
      hx8_ = hx_small_ = hx_upq8_ = false;
      LOG_WRN("inferzero: the mixers in 16-bit floats left out, the int8 ones instead: %s\n", x.what());
      return;
    }
    zrt::oom_throws = was;
    for (int b = 0; b < 2; ++b) hx_w_[b][0] = made[2 * b], hx_w_[b][1] = made[2 * b + 1];
    if (!turn) {
      hx_turned_ = true;
      LOG_INF("inferzero: a prompt chunk's mixers in 16-bit floats on %d lanes%s (ARC_HC_XM)\n", (int)hx_ln(),
              two ? ", the blocks' input in two passes" : "");
      return;
    }
    hx1_b_ = made[4];
    size_t next = 5;
    std::vector<uint8_t> a(std::max(nd, nu));
    std::vector<uint32_t> o(std::max(nd, nu) / 4);
    for (Layer& L : layers_)
      for (int b = 0; b < 2; ++b) {
        GpuWeight &d = L.hc_down[b], &u = L.hc_up[b];
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, d.raw, CL_TRUE, 0, nd, a.data(), 0, nullptr, nullptr));
        // (a row of 32 blocks of 256: the same turn, as a block's 68 dwords follow each other)
        hx_turn_rows(o.data(), a.data(), W / 256 * 272, hx_n());
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, d.raw, CL_TRUE, 0, nd, o.data(), 0, nullptr, nullptr));
        if (hx_upq8_) {  // (a row: one block)
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, a.data(), 0, nullptr, nullptr));
          hx_turn_rows(o.data(), a.data(), 272, (int)W);
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
          continue;
        }
        // (up from the file's Q6_K, 210 bytes for 256 values, padded to 216)
        const GgufTensor& t = *hx_up_file(L, b);
        for (size_t n = 0; n < W; ++n)
          memcpy(&a[n * 216], t.data + n * 210, 210), memset(&a[n * 216 + 210], 0, 6);
        hx_turn_rows(o.data(), a.data(), 216, (int)W);
        free_buf(u.raw);
        u.raw = made[next++];
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
      }
    hx_turned_ = true;
    LOG_INF("inferzero: the mixers in 16-bit floats, their rows turned%s (ARC_HC_XM)\n",
            two ? ", the blocks' input in two passes" : "");
  }
