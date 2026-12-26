// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the float
// attention of the models whose KL needs more than the int8 one (Qwen3 dense, Nemotron-H). A model file describes a
// layer (FloatAttnLayer) and calls float_attention between its q / k / v products and its output product; the form,
// build options and grids come from gemm::plan_float_attn (zero/gemm/float_attn.h).

struct FloatAttnLayer {
  gemm::FloatAttn a;               // its shape
  const char* prof = "attention";  // the attention launches' name in the profile
  float rope_base = 0.0f;          // (0: no RoPE)
  float q_scale = 1.0f;            // the scores' scale, on the query
  bool plain = false;              // q and k as projected: no norms, no positions (attn_prep_g -DPREP_PLAIN)
};

// big_'s rows [q | k | v] of the pass to o_'s rows: the norms, RoPE, the cache's rows and the attention. A batched
// pass: each sequence's rows with its slot's cache and position
void float_attention(const Layer& L, const FloatAttnLayer& d, int T) {
  if (batch_.empty()) {
    float_prep(L, d, 0, T, pos);
    float_scores(L, d, 0, T, pos);
    return;
  }
  for (const BatchSeq& q : batch_) {
    point_to(q.slot);
    float_prep(L, d, q.row, q.n, q.pos);
    float_scores(L, d, q.row, q.n, q.pos);
  }
}

// rows r0 .. r0 + n of the pass, at position p0: q for the attention, K / V into the cache
void float_prep(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0) {
  // (the large register file: it spilled 8.8 KB per thread; ARC_GPREP_GRF=128: the default file)
  static const bool small = getenv("ARC_GPREP_GRF") && std::string(getenv("ARC_GPREP_GRF")) == "128";
  int nn = d.a.nh, nk = d.a.nkv, cap = d.a.cap, TT = n, pp = p0;
  const int hd = d.a.hd;
  int ld = (nn + 2 * nk) * hd;
  float eps = hp.eps, base = d.rope_base, qs = d.q_scale;
  cl_kernel k = kernel("ops", (small ? std::string() : std::string("-cl-intel-256-GRF-per-thread ")) + "-DHD=" +
                                  std::to_string(hd) + sb_opt(hd) + (d.a.kf16 ? " -DK_F16" : "") +
                                  (d.plain ? " -DPREP_PLAIN" : ""),
                       "attn_prep_g");
  // (a plain layer's kernel reads neither weights nor angles: any buffer stands for them)
  const cl_mem qnw = d.plain ? qsc_ : L.q_norm, knw = d.plain ? qsc_ : L.k_norm;
  const cl_mem rt = d.plain || base <= 0.0f ? qsc_ : rope_table(hd, base, p0, n);
  set_args(k, 0, from(big_, (size_t)r0 * ld * 4), ld, nn, nk, qnw, knw, TT, pp, eps, base, qs, cap, rt,
           from(qf_, (size_t)r0 * nn * hd * 4), L.kc, L.vc);
  size_t gws[2] = {(size_t)(nn + nk) * 16, (size_t)n}, lws[2] = {16, 1};
  run("attn_prep", k, 2, gws, lws);
}

// layer_attn's f16 form at the sized prep's head sizes (srows_): attn_prep left the f32 queries in qrope_ and the f16
// rows in the layer's cache, laid out as attn_prep_g's
void sized_float_scores(const Layer& L, int n, int p0) {
  FloatAttnLayer d;
  d.a = {hp.n_head, hp.n_head_kv, hp.head_dim, att_cap(L.att, ctx), L.att.window ? L.att.window - L.att.lag : 0,
         true};
  if (joined(L)) d.a.span_lo = p0, d.a.span_hi = p0 + n - 1;
  float_scores(L, d, 0, n, p0, qrope_);
}

// ... and their attention over the cache, to o_ (qf: the f32 queries, qf_ without one)
void float_scores(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0, cl_mem qf = nullptr) {
  const gemm::AttnFx16 x = n > 8 ? float_x_shape(d.a) : gemm::AttnFx16();
  float_launch(d, x, qf ? qf : qf_, L.kc, L.vc, o_, r0, n, p0);
}
void float_launch(const FloatAttnLayer& d, const gemm::AttnFx16& x, cl_mem qf, cl_mem kc, cl_mem vc, cl_mem out, int r0,
                  int n, int p0) {
  static const gemm::FloatAttnEnv env = gemm::float_attn_env_read();
  int nn = d.a.nh, nk = d.a.nkv, cap = d.a.cap, pp = p0, MM = n, w = d.a.window;
  const int hd = d.a.hd;
  const size_t row = (size_t)r0 * nn * hd;
  const gemm::FloatLaunch l = gemm::plan_float_attn(d.a, n, p0, env, x);
  const bool xmx = l.form == gemm::FloatForm::Xmx;
  cl_kernel k = kernel(l.program(), l.defs + (xmx && float_x_mode() > 1 ? " -DATTN_XMX_EMU" : ""), l.kernel());
  if (xmx)
    set_args(k, 0, from(qf, row * 4), kc, vc, cap, nn, pp, MM, from(out, row * 4), w);
  else
    set_args(k, 0, from(qf, row * 4), kc, vc, cap, nn, nk, pp, MM, from(out, row * 4), w);
  if (d.a.span()) set_args(k, 10, d.a.span_lo, d.a.span_hi);  // (-DFA_SPAN)
  if (l.form == gemm::FloatForm::Split) {
    if (!fa_part_) fa_part_ = buf((size_t)8 * hp.n_head * 64 * (att_hd_max() + 2) * 4);
    int ns = l.splits;
    set_args(k, 10, ns, fa_part_);
  }
  const int keys = p0 + n - gemm::float_key_lo(d.a, p0);
  launch_flops(attn_f_bytes(nk, hd, keys, n, nn), attn_ops(nn, hd, p0, n, w), xmx);
  run(d.prof, k, 3, l.gws, l.lws);
  if (l.form != gemm::FloatForm::Split) return;
  cl_kernel comb = kernel("ops", l.defs, "attn_fa_gc");
  set_args(comb, 0, fa_part_, nn, pp, MM, from(out, row * 4), w);
  size_t g2[3] = {(size_t)hd, (size_t)nn, (size_t)n};
  run(d.prof, comb, 3, g2, nullptr);
}

// The XMX form (gemm::FloatForm::Xmx, kernels/attn_fx16.cl). ARC_FA_XMX: 1 on, 0 off, unset the GPU kind's default
// (GpuDefaults::fa_xmx); 2 / 3 its DPAS emulated at 16 / 8 lanes, on any GPU (tests). ARC_FA_XMX_WG="NT,NH,OP,VW" its
// shape (gemm::attn_fx16_shape). KL-checked, not the plain forms' bits
int float_x_mode() const {
  static const int env = getenv("ARC_FA_XMX") ? atoi(getenv("ARC_FA_XMX")) : -1;
  if (env == 2 || env == 3) return env;
  return cl_.xmx && (env < 0 ? gemm_defaults().fa_xmx : env != 0) ? 1 : 0;
}
gemm::AttnFx16 float_x_shape(const gemm::FloatAttn& a) {
  const int mode = float_x_mode();
  if (!mode || !gemm::float_x_takes(a)) return {};
  static const char* wg = getenv("ARC_FA_XMX_WG");
  const int lanes = mode == 3 || (mode == 1 && cl_.sg8) ? 8 : 16;
  const long slm = plan_dev_ ? (long)zrt::slm_bytes(plan_dev_->dev) : 0;
  const gemm::AttnFx16 f = gemm::attn_fx16_shape(a.hd, a.hpg(), lanes, wg, slm);
  return f.lanes && float_x_ok(a, f) ? f : gemm::AttnFx16();
}
// Its first-use check for this layer's shape passed: once a device, head shape and windowed or not
bool float_x_ok(const gemm::FloatAttn& a, const gemm::AttnFx16& f) {
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + f.defs(a.hd, a.hpg()) + (a.window ? "|w" : "");
  auto it = known.find(key);
  if (it == known.end()) it = known.emplace(key, float_x_check(a, f)).first;
  return it->second;
}
// ... against the plain form on random rows: two kv heads, 77 rows from position 151. A windowed layer: a window of 70
// in a ring of 160 rows, so the chunk's keys wrap around; else NaNs in the rows past the chunk's last
bool float_x_check(const gemm::FloatAttn& like, const gemm::AttnFx16& f) {
  FloatAttnLayer d;
  d.prof = "attention_check";
  d.a = like;
  d.a.nkv = 2, d.a.nh = 2 * like.hpg(), d.a.window = like.window ? 70 : 0, d.a.cap = like.window ? 160 : 256;
  const int n = 77, p0 = 151, hd = d.a.hd, nh = d.a.nh, rows = 80;
  uint32_t seed = 40127;
  const auto rnd = [&] {
    seed = seed * 1664525u + 1013904223u;
    return (float)(seed >> 8) / 8388608.0f - 1.0f;  // [-1, 1)
  };
  std::vector<float> q((size_t)rows * nh * hd, 0.0f), out(q.size(), 0.0f);
  // (rows with flat, middling and sharp scores)
  for (size_t i = 0; i < (size_t)n * nh * hd; ++i) q[i] = rnd() * 0.1f * (float)(1 << (i / (nh * hd)) % 3);
  std::vector<uint16_t> k((size_t)d.a.nkv * d.a.cap * hd), v(k.size());
  for (size_t i = 0; i < k.size(); ++i) {
    const int slot = (int)(i / hd) % d.a.cap;
    const bool written = like.window || slot < p0 + n;
    k[i] = written ? f32_to_fp16(rnd()) : 0x7E00, v[i] = written ? f32_to_fp16(rnd()) : 0x7E00;
  }
  cl_mem bq = nullptr, bk = nullptr, bv = nullptr;
  return enc_x_check("the float attention", "attn_fx16", "attn_fa_g", out, nh * hd, n, 0, 1,
                     [&](int, bool x, cl_mem o, const auto& mk) {
    if (!bq) bq = mk(q.data(), q.size() * 4), bk = mk(k.data(), k.size() * 2), bv = mk(v.data(), v.size() * 2);
    float_launch(d, x ? f : gemm::AttnFx16(), bq, bk, bv, o, 0, n, p0);
  });
}
