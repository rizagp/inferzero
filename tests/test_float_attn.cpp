// The float attention's plan (zero/gemm/float_attn.h) against the two attentions it replaced: the
// one with a sliding window and heads of up to 512, and Qwen3 dense's (engine_qwen.h layer_qwen3_attn), their choices
// copied below as they were (main 05ed98d): the kernel, its build options, its grid and its splits, for real shapes and
// others, 1 to 4,096 rows, shallow and deep positions, f16 and f32 K rows, and each ARC_FA_* switch.
// No GPU needed.
//   .\build.ps1 tests\test_float_attn.cpp; .\bin\test_float_attn.exe   (ALL OK)
#include "../zero/gemm/float_attn.h"
#include <cstdio>
#include <vector>

static int fails = 0, cases = 0;

struct Old {
  std::string name, defs;
  int ns = 0;
  size_t gws[3] = {}, lws[3] = {};
};
static int gq_div(int hpg, int cap) {
  for (int g = std::min(hpg, cap); g > 1; --g)
    if (hpg % g == 0) return g;
  return 1;
}
static void grid(Old& o, std::vector<size_t> g, std::vector<size_t> l) {
  for (int i = 0; i < 3; ++i) o.gws[i] = g[i], o.lws[i] = l[i];
}

static Old windowed(const gemm::FloatAttn& a, int n, int p0, const gemm::FloatAttnEnv& e) {
  const int hd = a.hd, nh = a.nh, nkv = a.nkv, hpg = nh / nkv, win = a.window;
  const int fa_rows = e.rows, fa_gq = e.gq, fa_fs_env = e.fs, fa_gr_env = e.gr, fa_kb_env = e.kb;
  const std::string kdef = a.kf16 ? " -DK_F16" : "";
  Old o;
  if (e.split && n <= 8) {
    const int gq = gq_div(hpg, fa_gq ? fa_gq : hd >= 512 ? 2 : 4);
    o.name = "attn_fa_g";
    o.defs = "-cl-intel-256-GRF-per-thread -DFA_G -DFA_SPLIT -DHD=" + std::to_string(hd) +
             " -DGQ=" + std::to_string(gq) + kdef;
    const int hi = p0 + n - 1, lo0 = win > 0 ? std::max(0, p0 - win + 1) : 0;
    const int nb = hi / 16 - lo0 / 16 + 1, ns = std::min(64, (nb + 7) / 8);
    o.ns = ns;
    grid(o, {16, (size_t)(nh / gq), (size_t)n * ns}, {16, 1, 1});
    return o;
  }
  const int fa_fs = fa_fs_env ? fa_fs_env : hd >= 512 ? 8 : hd >= 256 ? 4 : 2;
  if (e.gh && n > 8 && hd >= 128 && hpg * (hd / fa_fs / 16) <= 64 && hd % (fa_fs * 16) == 0 &&
      (hd / fa_fs / 16 == 4 || hd / fa_fs / 16 == 8 || hd / fa_fs / 16 == 16)) {
    const int fa_gr = fa_gr_env ? fa_gr_env : std::clamp(64 / (hpg * (hd / fa_fs / 16)), 1, 4);
    const int fa_kb = fa_kb_env ? fa_kb_env : hd < 512 && hpg * fa_gr <= 8 ? 2 : 1;
    const int fa_hl = e.hl > 0 && e.hl < hpg && hpg % e.hl == 0 ? e.hl : hpg;
    const int fa_qb = fa_kb == 1 && (e.qb == 2 || e.qb == 4) ? e.qb : 1;
    o.name = "attn_fa_gh";
    o.defs = "-cl-intel-256-GRF-per-thread -DFA_GH -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
             " -DFS=" + std::to_string(fa_fs) + " -DGR=" + std::to_string(fa_gr) +
             (fa_hl < hpg ? " -DHL=" + std::to_string(fa_hl) : std::string()) + " -DKB=" + std::to_string(fa_kb) +
             (fa_qb > 1 ? " -DFA_QB=" + std::to_string(fa_qb) : std::string()) + kdef;
    grid(o, {(size_t)16 * fa_fs, (size_t)nkv * (hpg / fa_hl), (size_t)(n + fa_gr - 1) / fa_gr},
         {(size_t)16 * fa_fs, 1, 1});
    return o;
  }
  const int gq = gq_div(hpg, fa_gq ? fa_gq : hd >= 512 ? 2 : 4);
  const int R = n <= 8 || a.kf16 ? 1 : fa_rows ? fa_rows : hd >= 512 ? 1 : 32;
  o.name = "attn_fa_g";
  o.defs = "-cl-intel-256-GRF-per-thread -DFA_G -DHD=" + std::to_string(hd) + " -DGQ=" + std::to_string(gq) +
           (R > 1 ? " -DFA_ROWS=" + std::to_string(R) : std::string()) + kdef;
  grid(o, {16, (size_t)(nh / gq), (size_t)(n + R - 1) / R * R}, {16, 1, (size_t)R});
  return o;
}

// (its attn_fa_gh options had -DK_F16 before -DHD: the same defines, so the same kernel; put last here)
static Old qwen3(const gemm::FloatAttn& a, int n, int p0) {
  const int hd = a.hd, nh = a.nh, nkv = a.nkv, hpg = nh / nkv;
  const std::string kdef = a.kf16 ? " -DK_F16" : "";
  Old o;
  if (n <= 8) {
    const int gq = gq_div(hpg, 4);
    o.name = "attn_fa_g";
    o.defs = "-cl-intel-256-GRF-per-thread -DFA_G -DFA_SPLIT -DHD=" + std::to_string(hd) +
             " -DGQ=" + std::to_string(gq) + kdef;
    const int nb = (p0 + n - 1) / 16 + 1;
    o.ns = std::min(64, (nb + 7) / 8);
    grid(o, {16, (size_t)(nh / gq), (size_t)n * o.ns}, {16, 1, 1});
    return o;
  }
  const int fs = 2, gr = std::clamp(64 / (hpg * (hd / fs / 16)), 1, 4), kb = hpg * gr <= 8 ? 2 : 1;
  o.name = "attn_fa_gh";
  o.defs = "-cl-intel-256-GRF-per-thread -DFA_GH -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
           " -DFS=" + std::to_string(fs) + " -DGR=" + std::to_string(gr) + " -DKB=" + std::to_string(kb) + kdef;
  grid(o, {(size_t)16 * fs, (size_t)nkv, (size_t)(n + gr - 1) / gr}, {(size_t)16 * fs, 1, 1});
  return o;
}

static void same(const char* what, const gemm::FloatAttn& a, int n, int p0, const Old& o, const gemm::FloatLaunch& l) {
  ++cases;
  const std::string name = l.form == gemm::FloatForm::Shared ? "attn_fa_gh" : "attn_fa_g";
  bool ok = o.name == name && o.defs == l.defs && o.ns == l.splits;
  for (int i = 0; i < 3; ++i) ok = ok && o.gws[i] == l.gws[i] && o.lws[i] == l.lws[i];
  if (ok) return;
  if (++fails <= 10)
    printf("FAIL %s: %d q / %d kv heads of %d, window %d, %d rows at %d\n  was %s [%s] %d splits, grid %zu %zu %zu\n"
           "  is  %s [%s] %d splits, grid %zu %zu %zu\n",
           what, a.nh, a.nkv, a.hd, a.window, n, p0, o.name.c_str(), o.defs.c_str(), o.ns, o.gws[0], o.gws[1],
           o.gws[2], name.c_str(), l.defs.c_str(), l.splits, l.gws[0], l.gws[1], l.gws[2]);
}

int main() {
  const std::vector<int> rows = {1, 2, 5, 8, 9, 16, 31, 512, 1000, 2048, 4096};
  const std::vector<int> at = {0, 1, 15, 16, 127, 1023, 1024, 4096, 40000, 262000};
  struct Shape { int nh, nkv, hd, window; };
  // (sliding and global layers, heads of 256 and 512; then other ratios and sizes)
  const std::vector<Shape> shapes = {{16, 8, 256, 1024}, {16, 1, 512, 0},  {32, 16, 256, 1024}, {32, 4, 512, 0},
                                     {8, 8, 256, 1024},  {16, 2, 512, 0},  {8, 2, 256, 512},    {8, 2, 512, 0},
                                     {8, 1, 256, 512},   {8, 1, 512, 0},   {10, 2, 256, 512},   {32, 1, 512, 0},
                                     {12, 4, 128, 0},    {16, 4, 64, 256}};
  std::vector<gemm::FloatAttnEnv> envs(1);
  auto with = [&](auto set) { envs.emplace_back(); set(envs.back()); };
  for (int v : {1, 8, 32}) with([&](gemm::FloatAttnEnv& e) { e.rows = v; });
  for (int v : {1, 2, 8}) with([&](gemm::FloatAttnEnv& e) { e.gq = v; });
  for (int v : {1, 4, 8}) with([&](gemm::FloatAttnEnv& e) { e.fs = v; });
  for (int v : {1, 2}) with([&](gemm::FloatAttnEnv& e) { e.gr = v; });
  for (int v : {1, 2}) with([&](gemm::FloatAttnEnv& e) { e.kb = v; });
  for (int v : {3, 4, 8}) with([&](gemm::FloatAttnEnv& e) { e.hl = v; });
  for (int v : {0, 2, 3, 4}) with([&](gemm::FloatAttnEnv& e) { e.qb = v; });
  with([](gemm::FloatAttnEnv& e) { e.gh = false; });
  with([](gemm::FloatAttnEnv& e) { e.split = false; });
  with([](gemm::FloatAttnEnv& e) { e.gh = false, e.split = false, e.rows = 16; });
  for (const Shape& g : shapes)
    for (bool f16 : {true, false})
      for (int n : rows)
        for (int p0 : at)
          for (const auto& e : envs) {
            const gemm::FloatAttn a{g.nh, g.nkv, g.hd, 262144, g.window, f16};
            same("windowed", a, n, p0, windowed(a, n, p0, e), gemm::plan_float_attn(a, n, p0, e));
          }
  // (Qwen3 0.6B to 32B, and Qwen3-ASR's text model: heads of 128)
  for (const Shape& q : {Shape{16, 8, 128, 0}, Shape{12, 2, 128, 0}, Shape{20, 8, 128, 0}, Shape{32, 8, 128, 0},
                         Shape{40, 8, 128, 0}, Shape{64, 8, 128, 0}, Shape{16, 2, 128, 0}, Shape{16, 1, 128, 0}}) {
    if (q.nh % q.nkv) continue;
    for (bool f16 : {true, false})
      for (int n : rows)
        for (int p0 : at) {
          const gemm::FloatAttn a{q.nh, q.nkv, q.hd, 262144, 0, f16};
          same("Qwen3", a, n, p0, qwen3(a, n, p0), gemm::plan_float_attn(a, n, p0, {}));
        }
  }
  // the XMX form (ARC_FA_XMX): its shape on both lane counts, prompt chunks with f16 K rows only, a grid that covers
  // every row and q head once in whole work-groups
  auto want = [&](bool ok, const char* what) {
    ++cases;
    if (!ok) ++fails, printf("FAIL xmx: %s\n", what);
  };
  for (int lanes : {16, 8})
    for (const Shape& q : shapes) {
      const gemm::FloatAttn a{q.nh, q.nkv, q.hd, 262144, q.window, true};
      const gemm::AttnFx16 x = gemm::attn_fx16_shape(q.hd, a.hpg(), lanes, nullptr, 65536);
      want(x.lanes == lanes && q.hd / x.op <= lanes * 16 && x.nt * x.nh * x.op <= 32, "shape");
      want(gemm::attn_fx16_slm(q.hd, x.nt, x.nh, x.op) <= 65536, "local memory");
      for (int n : rows) {
        const gemm::FloatLaunch l = gemm::plan_float_attn(a, n, 100, {}, x);
        want((l.form == gemm::FloatForm::Xmx) == (n > 8), "form");
        if (n <= 8) continue;
        want(l.gws[0] % l.lws[0] == 0 && l.gws[0] / l.lws[0] * x.nt * 8 >= (size_t)n &&
             (l.gws[0] / l.lws[0] - 1) * x.nt * 8 < (size_t)n && (int)l.gws[1] * x.nh == q.nh, "grid");
      }
      gemm::FloatAttn f32 = a;
      f32.kf16 = false;
      want(gemm::plan_float_attn(f32, 512, 0, {}, x).form != gemm::FloatForm::Xmx, "f32 K rows");
    }
  // an image's rows that see each other (FloatAttn::span): never the split form (its key ranges are causal) nor XMX,
  // and the kernel built with the span's arguments; the same grid as without it past 8 rows
  for (const Shape& q : shapes)
    for (bool f16 : {true, false})
      for (int n : rows) {
        gemm::FloatAttn a{q.nh, q.nkv, q.hd, 262144, q.window, f16};
        const gemm::FloatLaunch plain = gemm::plan_float_attn(a, n, 100, {});
        a.span_lo = 100, a.span_hi = 100 + n - 1;
        const gemm::FloatLaunch l = gemm::plan_float_attn(a, n, 100, {}, gemm::attn_fx16_shape(q.hd, a.hpg(), 16));
        want(l.form != gemm::FloatForm::Split && l.form != gemm::FloatForm::Xmx &&
             l.defs.find(" -DFA_SPAN") != std::string::npos, "span form");
        want(n <= 8 || (l.form == plain.form && l.gws[0] == plain.gws[0] && l.gws[1] == plain.gws[1] &&
                        l.gws[2] == plain.gws[2]), "span grid");
      }
  want(gemm::attn_fx16_shape(256, 2, 16, "2,2,1,8").nh == 2 && gemm::attn_fx16_shape(256, 2, 16, "2,3").nh == 1 &&
       gemm::attn_fx16_shape(256, 2, 16, "4,1,2,8").op == 2 && gemm::attn_fx16_shape(128, 4, 8, "4,1,2,16").vw == 4 &&
       !gemm::attn_fx16_shape(256, 2, 16, nullptr, 1024).lanes, "by hand");
  printf("%d cases, %d failed: %s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails ? 1 : 0;
}
