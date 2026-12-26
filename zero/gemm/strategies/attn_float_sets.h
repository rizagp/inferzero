// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the float attention
// over two key sets (gemm::plan_float_attn_sets, kernels/ops_attn_g.cl -DFA_SETS), and the ring of its recent keys.
// A model file describes a layer's rows (FloatSets); K and V are the same rows.

struct FloatSets {
  gemm::FloatAttn a;  // its shape: window = cap = the ring's rows
  cl_mem q = nullptr;          // the queries [T][nh][hd], f32, positions applied
  cl_mem rows = nullptr;       // this pass's keys, from position rows_from on
  int rows_from = 0;
  cl_mem ring = nullptr;       // the keys before them, position p at row p % cap
  cl_mem more = nullptr;       // the second set's rows (null: none) ...
  cl_mem sel = nullptr, nsel = nullptr;  // ... the indices chosen for each query [T][ldsel] and how many
  int ldsel = 1;
  cl_mem sinks = nullptr;      // a score a head whose key has no value
  cl_mem tab = nullptr;        // the output's RoPE taken back: (cos, sin) rows, query t at row t + toff ...
  int nrot = 0, toff = 0;      // ... for its last nrot values
  int groups = 1;              // the output [groups][Mp][heads of a group][hd]
};

// ARC_FA_SETS=0: the model's own kernels; 1 (the default): prompt chunks here, the same bits
static int fa_sets_env() {
  static const int e = getenv("ARC_FA_SETS") ? std::clamp(atoi(getenv("ARC_FA_SETS")), 0, 1) : 1;
  return e;
}
bool float_sets_ok(const gemm::FloatAttn& a, int T) const {
  if (!fa_sets_env() || T <= 8 || a.nh % 16) return false;
  return gemm::plan_float_attn_sets(a, T, gemm::FloatAttnEnv{}).form == gemm::FloatForm::Shared;
}

// out = the attention of rows 0 .. T - 1, at positions p0 on
void float_sets(const FloatSets& d, int T, int Mp, int p0, cl_mem out) {
  const gemm::FloatLaunch l = gemm::plan_float_attn_sets(d.a, T, gemm::FloatAttnEnv{});
  cl_kernel k = kernel("ops", l.defs, "attn_fa_gh");
  int cap = d.a.cap, nh = d.a.nh, nk = d.a.nkv, pp = p0, n = T, w = d.a.window, none = -1;
  set_args(k, 0, d.q, d.ring, d.ring, cap, nh, nk, pp, n, out, w, none, none);
  int from0 = d.rows_from, use2 = d.more ? 1 : 0, ls = d.ldsel, R = d.nrot, to = d.toff, hpo = nh / d.groups, MM = Mp;
  // (without a second set its arguments are never read: any buffer stands for them)
  set_args(k, 12, d.rows, from0, d.more ? d.more : d.ring, d.sel, d.nsel, use2, ls, d.sinks, d.tab, R, to, hpo, MM);
  run("attention", k, 3, l.gws, l.lws);
}
// the pass's rows [T][stride elements] into the ring of W rows, after its attention read the rows they replace
void float_ring_store(cl_mem rows, cl_mem ring, int W, int stride, bool kf16, int p0, int T) {
  cl_kernel k = kernel("ops", std::string("-DFA_RING_STORE") + (kf16 ? " -DK_F16" : ""), "fa_ring_store");
  int w = W, ks = stride, pp = p0, n = T;
  set_args(k, 0, rows, ring, w, ks, pp, n);
  size_t gws[2] = {(size_t)stride, (size_t)std::min(T, W)};
  run("ring_store", k, 2, gws, nullptr);
}
