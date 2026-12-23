// The expert GEMMs of prompt chunks on XMX straight from the raw expert rows (the 2026-11-17 Arc plan, item X1: docs/arc-plan-2026-11-17.md at commit 6994503):
// moe_rg (zero/kernels/decode_moe.cl), the int8 GEMM that decodes each expert row in registers instead of a decode_w8
// pass, with its 64-value chunks' dot products as int8 DPAS (-DRG_XMX) for the types with one scale per 32 values.
// A part of class Engine (zero/engine.h), included inside the class body like zero/xe2/engine_xe2.h: not a header of
// its own.
//
// Why: a Pro B70's Flash Next spent 45 % of its 4K prompt in the per-tile gate / up kernel (DP4a), and a B60's 35B
// prompt had its expert GEMMs at ~21 TOPS against the dense GEMMs' ~50 (issues #4, #27).
//
// ARC_MOE_RG_XMX=1 (opt-in until a card measures it): where decode + GEMM ran (unpadded MoE models such as the 35B:
// chunks of 1,152+ tokens), moe_rg on XMX instead, from rg_min (320) tokens a chunk, when all three of a layer's expert
// types have one scale per 32 values; and every moe_rg that already ran (Flash Next's down projection, Gemma 4 26B,
// split models) takes the XMX form for those types. Flash Next's gate / up stay per tile (moe_rg there is not the
// per-tile kernel's results: KL 0.0181). Where XMX is on (16 lanes, its start-time checks passed). The results are
// moe_rg's bit for bit, and moe_rg's are decode + GEMM's: checked once per expert type at its first use, on the chunk
// itself (the DP4a kernel writes the layer's output, the XMX one a copy, compared byte for byte; any difference, or an
// XMX kernel that does not build, keeps DP4a for that type, with a line; the copy is freed after each check).
// ARC_MOE_RG_XEMU=1: DPAS emulated with DP4a, on any GPU (tests); =2 on an 8-lane GPU a wrong one, which must fail.

  static bool rgx_emu() {
    static const bool e = getenv("ARC_MOE_RG_XEMU") && atoi(getenv("ARC_MOE_RG_XEMU")) != 0;
    return e;
  }
  // (ARC_MOE_RG_XMX: 1 on, 0 off, -1 not set)
  static int moe_rgx_env() {
    static const int env = getenv("ARC_MOE_RG_XMX") ? (atoi(getenv("ARC_MOE_RG_XMX")) != 0 ? 1 : 0) : -1;
    return env;
  }
  // (the switch, else the kind's default: gemm::KindEntry::moe_rg_xmx, on the B-series since 2026-12-08
  //  and Xe3-LPG since 2026-12-16, where moe_rg
  //  already runs; rgx_layer below only with the switch)
  bool moe_rgx_on() const {
    const int env = moe_rgx_env();
    const bool on = env >= 0 ? env == 1 : gemm_defaults().moe_rg_xmx;
    return on && hp.moe_std && !hp.ds41 && (rgx_emu() || (xmx_ && cl_.xmx));
  }
  // (8-lane GPUs, Alchemist and the 140T, since 2026-11-24: moe_rg's 8-lane XMX form, -DRG_SG8 (decode_moe.cl), the same
  //  rule and the same first-use check; for an A770's 35B, whose decode_w8 pass was about as long as its expert GEMMs
  //  (#45). ARC_MOE_RG_XEMU=1 on an 8-lane GPU emulates that form's DPAS)
  // moe_rg's RG_SC32 types: one scale per 32 values (the DPAS sums are its c0 / c1)
  // (and Q4_K / Q5_K on 16 lanes since 2026-12-08, with their mins, decode_moe.cl RG_MIN: Unsloth's UD files' down
  //  projections kept whole layers off XMX, Qwen4 UD-IQ4_XS's 67 % of a B60's prompt; moe_rg takes them only where
  //  ARC_MOE_RG_KQ is on, moe_rg_type, and the first-use check compares with that DP4a form)
  bool rgx_type(uint32_t t) const {
    return t == GGML_IQ4_XS || t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_XXS || is_per32_type(t) ||
           ((t == GGML_Q4_K || t == GGML_Q5_K) && !cl_.sg8);
  }
  std::map<uint32_t, int> rgx_state_;  // (per form, rgx_key: 0 not checked yet, 1 the XMX form passed, -1 it differed)
  // (the form: the expert type x 2, + 1 for Inkling 2's up pass, built with -DMOE_SITU (I1.7 step 4), so that variant
  //  gets its own first-use check; keyed by the type alone, the gate pass's check stood for it. The Researcher's review
  //  of 117c938. Other models: one form a type, as before)
  uint32_t rgx_key(const Layer& L, int i) const { return L.ex_type[i] * 2u + (hp.inkling && i == 1 ? 1u : 0u); }
  cl_mem rgx_scratch_ = nullptr;
  size_t rgx_scratch_bytes_ = 0;
  // the layer takes moe_rg for this matrix on XMX (or will check it now)
  bool rgx_part(const Layer& L, int i) const {
    if (!moe_rgx_on() || !rgx_type(L.ex_type[i])) return false;
    const auto it = rgx_state_.find(rgx_key(L, i));
    return it == rgx_state_.end() || it->second >= 0;
  }
  // a whole layer through moe_rg instead of decode + GEMM: all three matrices on XMX (a type on DP4a moe_rg would be
  // slower there than decode + GEMM at 1,280+ tokens: 565 against 595 tok/s at 1,536; audit 2026-11-17); a type whose
  // XMX form failed its check sends the layer back to decode + GEMM. Only with ARC_MOE_RG_XMX=1, not the kind's default:
  // a Pro B70's 35B took this path slower (4K 5,177 -> 4,371 tok/s, 2026-11-17, #27), unmeasured since
  bool rgx_layer(const Layer& L) const {
    return moe_rgx_env() == 1 && moe_rgx_on() && moe_rg_layer_ok(L) && rgx_part(L, 0) && rgx_part(L, 1) && rgx_part(L, 2);
  }
  // the XMX kernel, built without ending the process if the driver cannot (cl_.soft_fail): DP4a kept for the type
  cl_kernel rgx_kernel(uint32_t key, const std::string& opts) {
    const uint32_t type = key / 2;
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    try {
      return kernel("decode", opts, "moe_rg");
    } catch (const std::exception& e) {
      rgx_state_[key] = -1;
      zlog::eprintf("inferzero: moe_rg on XMX for %s experts%s does not build (%s): DP4a kept (please report)\n",
                    ggml_type_name(type), key & 1 ? " (situ)" : "", e.what());
      return nullptr;
    }
  }
  std::string rgx_defs(const Layer& L, int i) const {
    if (!rgx_part(L, i)) return std::string();
    return std::string(" -DRG_XMX") + (cl_.sg8 ? " -DRG_SG8" : "") + (cl_.sg8 && moe_dpasw_on() ? " -DRG_DPASW" : "") +
           (rgx_emu() ? " -DRG_XEMU" : "") +
           (cl_.sg8 && rgx_emu() && atoi(getenv("ARC_MOE_RG_XEMU")) == 2 ? " -DRG_XBAD" : "");
  }
  // The first use of a type on XMX: run the DP4a kernel as always into C, the XMX kernel into a copy of C taken before
  // either ran, then compare the two buffers whole (the same tiles, rows and columns written by both). run(k) sets the
  // arguments with the C it is given and launches.
  template <class Run>
  void rgx_first_use(uint32_t key, cl_mem C, size_t cbytes, cl_kernel k_dp4a, cl_kernel k_xmx, const Run& run) {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    const uint32_t type = key / 2;  // (rgx_key: the type x 2, + 1 for Inkling's situ up pass)
    // (the copy is outside the memory plan: on a nearly full card its allocation may fail, which ends the process
    //  unless zrt::oom_throws is set; so it throws here and a failure keeps DP4a for this type, as a failed build
    //  does; freed on every way out, an exception from a run or a read included. A Gemini review, 2026-11-17)
    free_buf(rgx_scratch_);
    rgx_scratch_bytes_ = 0;
    cl_mem sc = nullptr;
    {
      struct Throws { bool was = zrt::oom_throws; Throws() { zrt::oom_throws = true; } ~Throws() { zrt::oom_throws = was; } } t;
      try {
        sc = clCreateBuffer(cl_.ctx, CL_MEM_READ_WRITE, cbytes, nullptr, nullptr);
      } catch (const std::exception&) {
        sc = nullptr;
      }
    }
    if (!sc) {
      rgx_state_[key] = -1;
      zlog::eprintf("inferzero: moe_rg on XMX for %s experts: no room for its check's copy (%.0f MiB): DP4a kept\n",
                    ggml_type_name(type), cbytes / 1048576.0);
      run(k_dp4a, C);
      return;
    }
    mems_.push_back(sc);
    gpu_bytes += cbytes;
    rgx_scratch_ = sc;
    rgx_scratch_bytes_ = cbytes;
    struct Free {
      Engine& e;
      ~Free() {
        e.free_buf(e.rgx_scratch_);
        e.rgx_scratch_bytes_ = 0;
      }
    } free_after{*this};
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, C, rgx_scratch_, 0, 0, cbytes, 0, nullptr, nullptr));
    run(k_dp4a, C);
    run(k_xmx, rgx_scratch_);
    std::vector<uint8_t> a(cbytes), b(cbytes);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, C, CL_TRUE, 0, cbytes, a.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, rgx_scratch_, CL_TRUE, 0, cbytes, b.data(), 0, nullptr, nullptr));
    const bool same = a == b;
    rgx_state_[key] = same ? 1 : -1;
    // (the copy only lives for a check: up to slots x max(n_embd, Fp) floats, 128 MiB for the 35B at 2,048-token chunks,
    //  outside the memory plan; freed at once by free_after, audit 2026-11-17)
    static std::once_flag said;
    const char* form = !cl_.sg8 ? "" : moe_dpasw_on() ? ", 8 lanes, the split DPAS: ARC_MOE_DPASW=1" : ", 8 lanes";
    std::call_once(said, [form] { zlog::eprintf("inferzero: expert GEMMs of prompt chunks on XMX from the raw rows (ARC_MOE_RG_XMX=1%s)\n", form); });
    zlog::eprintf("inferzero: moe_rg on XMX for %s experts%s: %s\n", ggml_type_name(type), key & 1 ? " (situ)" : "",
                  same ? "the same results as DP4a bit for bit" : "DIFFERS from DP4a: DP4a kept for this type (please report)");
  }
  // ---- Qwen4's expert products of a prompt chunk in one f16 pass (kernels/gemm_x16.cl: act_rows16 and moe_x16;
  // ARC_MOE_PLAN f16=1, opt-in until a card's A B B A and its KL measure it). Prompt chunks only: a token's experts
  // are as before.
  // Why: the precise mode keeps 15 bits of every activation as two int8 rows (the values and their residual), so
  // its expert tiles run every product twice, and the down projection's types with mins on DP4a. f16 keeps 11 bits in
  // one number: the rows as f16, straight from the f32 values (the mixer's block input hco_, the slots' h mh_), the
  // decoded weights as f16 with their scales applied, one DPAS accumulator per 8 slots over the whole row.
  // One pass, on XMX, and no silu(gate) x up launch (fused, as one-pass models have it). The fast mode's one int8
  // pass keeps 7 bits: there f16 is for its accuracy.
  // The results are not the int8 passes' bit for bit. A layout's first use for a matrix runs the chunk's first group
  // of experts on the int8 passes and its f16 pass into a copy of the output, and the two are compared
  // (moe_f16_check): f16 from there on, or the int8 passes kept, with a line. A kernel that does not build and a
  // buffer with no room keep the int8 passes too. Where XMX is off the key is left out; ARC_MOE_XEMU runs it with the
  // DPAS emulated (tests: slow).
  cl_mem mf16_ah_[2] = {nullptr, nullptr}, mf16_rs_[2] = {nullptr, nullptr};  // (0: gate / up's rows, 1: down's)
  size_t mf16_ah_bytes_[2] = {0, 0}, mf16_rs_bytes_[2] = {0, 0};
  std::map<uint32_t, int> mf16_state_;  // (per layout and matrix: 0 not checked yet, 1 f16, -1 the int8 passes)
  // (a buffer outside the memory plan: a failed allocation keeps the int8 passes, as the slab route's check does)
  struct MoeF16Throws {
    bool was = zrt::oom_throws;
    MoeF16Throws() { zrt::oom_throws = true; }
    ~MoeF16Throws() { zrt::oom_throws = was; }
  };
  // whether the key applies here: Qwen4 (its rows' f32 values), XMX on or emulated
  bool moe_f16_on() const { return moe_plan().f16 && hp.hc && (moe_f16_xmx() || moe_xemu()); }
  bool moe_f16_xmx() const { return xmx_ && (!cl_.sg8 || moe_x8_ok_); }
  // whether moe_gemm's matrix i of this chunk is one the f16 pass takes (other: a form it has no kernel for)
  bool moe_f16_takes(const gemm::ExpertParams& x, int i, int gqt, bool other, int N, int K, int what,
                     int only_e0) const {
    return x.f16 && (i < 2 || !x.q2gemm || x.q2dn) && gqt >= 100 && gqt <= 103 && !other && N % 16 == 0 &&
           K % 256 == 0 && what == 7 && only_e0 < 0 && !moe_b_;
  }
  cl_kernel moe_f16_kernel(int gqt) {
    return kernel("x16", "-cl-intel-256-GRF-per-thread -DX16_MOE -DX16_TM=16 -DQTYPE=" + std::to_string(gqt) +
                             (moe_f16_xmx() ? "" : " -DX16_EMU") + (cl_.sg8 ? " -DX16_SG8" : ""),
                  "moe_x16");
  }
  cl_kernel moe_f16_act_kernel() { return kernel("x16", "-DACT_ONLY -DACT_F32", "act_rows16"); }
  // its two kernels built (a layout's first use): false, with a line, where one does not build
  bool moe_f16_builds(int gqt) {
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;  // (a failed build throws, it does not end the process)
    try {
      return moe_f16_act_kernel() && moe_f16_kernel(gqt);
    } catch (const std::exception& e) {
      LOG_WRN("inferzero: the f16 expert pass (layout %d) does not build: the int8 passes kept (%s)\n", gqt, e.what());
      return false;
    }
  }
  // the chunk's rows as f16: gate / up's (the layer's input, a row per token) or down's (h, a row per slot).
  // src: which of them the buffers hold for this moe_gemm call (-1 none yet), so gate and up share one launch.
  // false: no room
  bool moe_f16_act(bool down, int rows, int K, int& src) {
    const int w = down ? 1 : 0;
    if (src == w) return true;
    const size_t ab = (size_t)rows * K * 2, rb = (size_t)rows * 4;
    if (mf16_ah_bytes_[w] < ab || mf16_rs_bytes_[w] < rb) {
      MoeF16Throws t;
      try {
        if (mf16_ah_bytes_[w] < ab) {
          free_buf(mf16_ah_[w]);
          mf16_ah_[w] = nullptr, mf16_ah_bytes_[w] = 0;
          mf16_ah_[w] = buf(ab);
          mf16_ah_bytes_[w] = mf16_ah_[w] ? ab : 0;
        }
        if (mf16_rs_bytes_[w] < rb) {
          free_buf(mf16_rs_[w]);
          mf16_rs_[w] = nullptr, mf16_rs_bytes_[w] = 0;
          mf16_rs_[w] = buf(rb);
          mf16_rs_bytes_[w] = mf16_rs_[w] ? rb : 0;
        }
      } catch (const std::exception&) {
        mf16_ah_bytes_[w] = mf16_ah_[w] ? mf16_ah_bytes_[w] : 0;
      }
      if (mf16_ah_bytes_[w] < ab || mf16_rs_bytes_[w] < rb) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
          LOG_WRN("inferzero: the f16 expert pass: no room for its rows (%.0f MiB): the int8 passes for this chunk\n",
                  ab / 1048576.0);
        return false;
      }
    }
    cl_kernel k = moe_f16_act_kernel();
    int KK = K;
    set_args(k, 0, down ? mh_ : hco_, KK, mf16_ah_[w], mf16_rs_[w]);
    size_t gws[2] = {256, (size_t)rows}, lws[2] = {256, 1};
    // (--prof's bytes: the f32 row read, the f16 row and its factor written)
    launch_bytes((uint64_t)rows * K * 6 + (uint64_t)rows * 4);
    run("moe_f16_act", k, 2, gws, lws);
    src = w;
    return true;
  }
  // one group of experts' tiles of matrix i into C (acc 2: C holds the gate projection, silu(gate) x up written)
  void moe_f16_tile(Layer& L, int i, int gqt, cl_mem C, int N, int K, int ldc, int acc, int e0, int e1, size_t ny,
                    int wy, int tm) {
    cl_kernel k = moe_f16_kernel(gqt);
    const int w = i == 2 ? 1 : 0;
    int NN = N, KK = K, ld = ldc, ac = acc, ea = e0, eb = e1, um = i == 2 ? 0 : 1, us = i == 2 ? 1 : 0;
    set_args(k, 0, moe_wq_, moe_wh_, mf16_ah_[w], mf16_rs_[w], C, NN, KK, ld, ac, mtiles_, mtstart_, ea, eb, stok_, um,
             swt_, us);
    size_t gws[2] = {(size_t)N, ny}, lws[2] = {16, (size_t)wy};
    // (--prof's bytes: the int8 tile's, a slot's row f16 (2 K bytes and its factor) where that one counts K and a
    //  scale per 32. Its products count against the f16 peak)
    const ProfX p = prof_x(tm, e0, e1);
    if (p.known)
      launch_flops(prof_x_bytes(p, N, K, (uint64_t)K + (uint64_t)(K / 256) * w8_hdr_bytes(gqt), acc) +
                       p.slots * (uint64_t)(K - K / 8), prof_x_ops(p, N, K), moe_f16_xmx());
    launch_tag(L.ex_type[i], i == 2 ? "down" : i == 1 ? "up" : "gate");
    run(i == 2 ? "moe_down" : "moe_gateup", k, 2, gws, lws);
  }
  // a copy of the int8 passes' output before they run, for the first use's check (nullptr: no room)
  cl_mem moe_f16_copy(cl_mem C, size_t cbytes) {
    cl_mem sc = nullptr;
    {
      MoeF16Throws t;
      try {
        sc = clCreateBuffer(cl_.ctx, CL_MEM_READ_WRITE, cbytes, nullptr, nullptr);
      } catch (const std::exception&) {
        sc = nullptr;
      }
    }
    if (sc) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, C, sc, 0, 0, cbytes, 0, nullptr, nullptr));
    return sc;
  }
  // The first use's check, after the int8 passes wrote the first group's rows into C: the f16 pass into sc (C's
  // copy from before them), then both read back. Passed: every f16 value finite, and over the values that differ
  // the f16 results within 1 % of two int8 passes' and 10 % of one's (two: the precise modes; one int8 pass's own
  // rounding is far larger), as the root of the squared differences' sum against the squares' sum; a wrong kernel
  // is off by about 100 %. 1 passed, -1 not
  int moe_f16_check(Layer& L, int i, int gqt, cl_mem C, cl_mem sc, size_t cbytes, int rows, int N, int K, int ldc,
                    int acc, int e0, int e1, size_t ny, int wy, int tm, bool two, int& src) {
    zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
    const char* what = i == 2 ? "down" : i == 1 ? "up" : "gate";
    struct Release {
      cl_mem m;
      ~Release() {
        if (m) clReleaseMemObject(m);
      }
    } release{sc};
    if (!sc) {
      LOG_WRN("inferzero: the f16 expert pass's %s (layout %d): no room for its check's copy (%.0f MiB): the int8 "
              "passes kept\n", what, gqt, cbytes / 1048576.0);
      return -1;
    }
    if (!moe_f16_act(i == 2, rows, K, src)) return -1;
    moe_f16_tile(L, i, gqt, sc, N, K, ldc, acc, e0, e1, ny, wy, tm);
    std::vector<float> a(cbytes / 4), b(cbytes / 4);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, C, CL_TRUE, 0, cbytes, a.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, sc, CL_TRUE, 0, cbytes, b.data(), 0, nullptr, nullptr));
    double num = 0, den = 0;
    bool finite = true;
    size_t differ = 0;
    for (size_t j = 0; j < a.size(); ++j) {
      if (std::memcmp(&a[j], &b[j], 4) == 0) continue;
      if (!std::isfinite(b[j])) finite = false;
      const double d = (double)a[j] - b[j];
      num += d * d, den += (double)a[j] * a[j], differ++;
    }
    const double rel = den > 0 ? std::sqrt(num / den) : num > 0 ? 1.0 : 0.0;
    const bool ok = finite && rel < (two ? 0.01 : 0.1);
    const char* form = !moe_f16_xmx() ? ", DPAS emulated" : cl_.sg8 ? ", 8 lanes" : "";
    if (ok)
      LOG_INF("inferzero: the f16 expert pass's %s (layout %d%s): within %.4f %% of the int8 passes (%zu values): f16 "
              "from here on\n", what, gqt, form, rel * 100, differ);
    else
      LOG_WRN("inferzero: the f16 expert pass's %s (layout %d) is off the int8 passes by %.2f %%%s: the int8 passes "
              "kept for it (please report)\n", what, gqt, rel * 100, finite ? "" : ", with values not finite");
    return ok ? 1 : -1;
  }
