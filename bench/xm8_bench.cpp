// One token's (and eight tokens') experts on 8-lane XMX, without a model: moe_xm8.cl's products on turned records
// against today's moe_gateup_q / moe_down_q on the records as files have them. Made-up experts of Qwen4's shape (2,048
// wide, 512 hidden, gate / up IQ4_XS, down Q4_K). First the outputs: the same int8 input with one scale a row gives the
// same sums in both, up to the order of float additions. Then the time, old new new old, each kernel alone and the
// expert part of a layer: today's as the engine launches it on Alchemist (one token: the down quantizes its own input).
// Both read the experts' addresses from the GPU's memory here; the input's quantizing counts on neither side but is
// shown for the new form.
//   ./build.sh xm8_bench && bin/xm8_bench [launches a turn, 400]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>

#include "../src/quants.h"
#include "../zero/clrt.h"

namespace {
constexpr int E = 2048, F = 512, NE = 256, NU = 8, kLayers = 4, kDistinct = 8, kSets = 64;
constexpr int kSlots = 32768;  // (the engine's slots at chunks of 4,096: the stride of the down input's block scales)
constexpr size_t kGu = 136, kDn = 144;  // bytes a superblock on the GPU
constexpr size_t kUp = F * (E / 256) * kGu, kDown = 2 * kUp, kRec = (kDown + E * (F / 256) * kDn + 4095) / 4096 * 4096;
const std::string kStd = "-cl-std=CL3.0 -cl-mad-enable ", kBig = "-cl-intel-256-GRF-per-thread ";

cl_mem mem(ClRt& cl, size_t bytes, const void* p = nullptr) {
  return cl.buffer(CL_MEM_READ_WRITE, bytes, const_cast<void*>(p));
}
template <class T> cl_mem mem(ClRt& cl, const std::vector<T>& v) { return mem(cl, v.size() * sizeof(T), v.data()); }
std::vector<float> read(ClRt& cl, cl_mem b, size_t n) {
  std::vector<float> v(n);
  CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, n * 4, v.data(), 0, nullptr, nullptr));
  return v;
}

struct Launch {
  cl_kernel k;
  size_t g[2], l[2];
};
void run(ClRt& cl, const Launch& x) {
  CL_CHECK(clEnqueueNDRangeKernel(cl.queue, x.k, 2, nullptr, x.g, x.l, 0, nullptr, nullptr));
}

// Rows of random codes with scales as files have them, in the GPU's raw form
void fill(uint8_t* to, uint32_t type, int rows, int nsb, std::mt19937& g, float* values = nullptr) {
  std::vector<uint8_t> f(gguf_sb_bytes(type));
  const size_t bp = raw_padded_sb_bytes(type);
  std::uniform_real_distribution<double> u(-0.5, 0.5);
  for (int i = 0; i < rows * nsb; ++i) {
    for (auto& b : f) b = (uint8_t)g();
    const uint16_t d = f32_to_fp16((float)(std::exp(1.5 * u(g)) * 2e-4)), m = f32_to_fp16((float)(8e-4 * (u(g) + 1)));
    memcpy(f.data(), &d, 2);
    if (type == GGML_Q4_K) memcpy(f.data() + 2, &m, 2);
    gpu_raw_sb(type, f.data(), to + i * bp);
    if (values) dequant_row(type, f.data(), 256, values + (size_t)i * 256);
  }
}
// 16 rows side by side, one double word each in turn (ExpertStore::turn)
void turn(const uint8_t* from, uint8_t* to, int rows, size_t row_bytes) {
  const size_t nd = row_bytes / 4;
  for (int r = 0; r < rows; ++r)
    for (size_t x = 0; x < nd; ++x)
      memcpy(to + ((r / 16) * 16 * nd + x * 16 + r % 16) * 4, from + (r * nd + x) * 4, 4);
}

struct Experts {
  cl_mem plain, turned;
  std::vector<float> down;  // the distinct experts' down weights, for the sums on the CPU
};
Experts experts(ClRt& cl) {
  std::mt19937 g(5);
  std::vector<uint8_t> a(kRec * kDistinct), b(a.size());
  std::vector<float> values((size_t)kDistinct * E * F);
  for (int e = 0; e < kDistinct; ++e) {
    uint8_t *p = a.data() + e * kRec, *q = b.data() + e * kRec;
    fill(p, GGML_IQ4_XS, 2 * F, E / 256, g);
    fill(p + kDown, GGML_Q4_K, E, F / 256, g, values.data() + (size_t)e * E * F);
    turn(p, q, 2 * F, E / 256 * kGu);
    turn(p + kDown, q + kDown, E, F / 256 * kDn);
  }
  const size_t all = kRec * NE * kLayers;
  Experts x{mem(cl, all), mem(cl, all), std::move(values)};
  for (size_t at = 0; at < all; at += a.size()) {
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, x.plain, CL_TRUE, at, a.size(), a.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, x.turned, CL_TRUE, at, b.size(), b.data(), 0, nullptr, nullptr));
  }
  return x;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
double us_of(ClRt& cl, int n, const std::function<void(int)>& f) {
  const auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) f(i);
  clFinish(cl.queue);
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / n;
}

// T rows: a step's tiles (expert, first slot, slots), each slot's row and its routing weight
struct Step {
  cl_mem tiles, tokens, weights;
  std::vector<int> t, tok;
  std::vector<float> w;
  int experts = 0;
};
Step step(ClRt& cl, int T, std::mt19937& g) {
  std::vector<std::vector<int>> rows(NE);
  std::vector<int> ids(NE);
  for (int i = 0; i < NE; ++i) ids[i] = i;
  std::shuffle(ids.begin(), ids.end(), g);
  // (eight tokens in a row share experts: theirs come from 32 of the 256)
  for (int t = 0; t < T; ++t) {
    if (T > 1) std::shuffle(ids.begin(), ids.begin() + 32, g);
    for (int k = 0; k < NU; ++k) rows[ids[k]].push_back(t);
  }
  Step s;
  s.t.push_back(0);
  for (int e = 0; e < NE; ++e) {
    if (rows[e].empty()) continue;
    s.t.insert(s.t.end(), {e, (int)s.tok.size(), (int)rows[e].size()});
    ++s.t[0];
    for (int t : rows[e]) s.tok.push_back(t), s.w.push_back(0.05f + (g() % 100) * 0.003f);
  }
  s.experts = s.t[0];
  std::vector<int> padded = s.t;
  padded.resize(1 + 3 * T * NU, 0);
  s.tiles = mem(cl, padded), s.tokens = mem(cl, s.tok), s.weights = mem(cl, s.w);
  return s;
}

// The largest difference between two rows of outputs against the row's root mean square
double apart(const float* a, const float* b, size_t n) {
  double ss = 0, d = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
    ss += (double)a[i] * a[i], d = std::max(d, std::fabs((double)a[i] - b[i]));
  }
  return ss > 0 ? d / std::sqrt(ss / n) : 1e9;
}

int part(ClRt& cl, const Experts& x, const std::string& dec, const std::string& moe, const std::string& xm8,
         cl_mem tabs, int T, int turns) {
  std::mt19937 g(11 + T);
  const size_t nt = (size_t)T * NU;
  const bool one = T == 1;
  const std::string r = std::to_string(T);
  // (expert.h's forms on Alchemist. Eight rows: both products with 256 registers, gate / up's scales transposed)
  const std::string q = kStd + "-DMOE_Q -DXCACHE -DTM=" + r;
  const std::string gu8 = " -DQT=23 -DGROWS=1 -DGU_RL=2 -DASCT", dn8 = " -DQT=12 -DGROWS=4 -DDN_RL=2";
  auto old_kernel = [&](const std::string& o, const char* name) {
    return cl.kernel(cl.build(dec, (one ? std::string() : kBig) + q + o), name);
  };
  cl_kernel gu0 = old_kernel(one ? " -DQT=23 -DGROWS=1" : gu8, "moe_gateup_q");
  cl_kernel dn0 = old_kernel(one ? " -DQT=12 -DGROWS=4" : dn8, "moe_down_q");
  cl_kernel dq0 = one ? old_kernel(" -DQT=12 -DGROWS=4 -DDN_QIN", "moe_down_q") : nullptr;
  cl_kernel hq0 = one ? nullptr : cl.kernel(cl.build(moe, kStd + "-DNE=256 -DNU=8 -DTM=8"), "moe_quant");
  const std::string n = kStd + (one ? "" : kBig) + "-DXCACHE -DSG=8 -DTMX=" + r + " -DNA=" + std::to_string(8 * T);
  cl_kernel gu1 = cl.kernel(cl.build(xm8, n + " -DQT=23 -DK=2048 -DN=512"), "xm8_mm");
  cl_kernel dn1 = cl.kernel(cl.build(xm8, n + " -DQT=12 -DK=512 -DN=2048"), "xm8_mm");
  // (one row's down again in other forms, to tell a fault of the source from one of the compiled code: 256 registers,
  //  the codes' sum without the matrix unit, two rows a tile)
  const std::string dn = kStd + "-DXCACHE -DSG=8 -DQT=12 -DK=512 -DN=2048 ";
  std::vector<std::pair<const char*, cl_kernel>> forms{{"as written", dn1}};
  if (one) {
    forms.push_back({"256 registers", cl.kernel(cl.build(xm8, dn + kBig + "-DTMX=1 -DNA=8"), "xm8_mm")});
    forms.push_back({"sum on the lanes", cl.kernel(cl.build(xm8, dn + "-DTMX=1 -DNA=8 -DXM8_SUM"), "xm8_mm")});
    forms.push_back({"two rows a tile", cl.kernel(cl.build(xm8, dn + "-DTMX=2 -DNA=16"), "xm8_mm")});
  }
  cl_kernel hq1 = cl.kernel(cl.build(xm8, kStd + "-DXCACHE -DSG=8 -DQT=12 -DK=512 -DN=2048 -DXM8_QUANT"), "xm8_quant");
  const std::string hq = kStd + "-DXCACHE -DSG=8 -DQT=12 -DK=512 -DN=2048 -DXM8_QUANT -DXM8_H";
  cl_kernel hq2 = cl.kernel(cl.build(xm8, hq), "xm8_quant");
  cl_kernel in1 = cl.kernel(cl.build(moe, kStd + kBig + "-DNE=256 -DNU=8 -DTM=8 -DROW_KI=2048"), "moe_row_quant");

  std::vector<cl_mem> at0, at1;
  for (int l = 0; l < kLayers; ++l)
    for (int w = 0; w < 2; ++w) {
      std::vector<uint64_t> a(NE);
      for (int e = 0; e < NE; ++e) a[e] = (uint64_t)(w ? x.turned : x.plain)->ptr + kRec * (l * NE + e);
      (w ? at1 : at0).push_back(mem(cl, a));
    }
  std::vector<Step> steps;
  double seen = 0;
  for (int i = 0; i < kSets; ++i) steps.push_back(step(cl, T, g)), seen += (double)steps.back().experts / kSets;

  const int M = 16;
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> in((size_t)8 * E), fs(8);
  for (auto& v : in) v = nd(g);
  std::vector<int8_t> aq((size_t)M * E, 0);
  for (int t = 0; t < 8; ++t) {
    float m = 0;
    for (int i = 0; i < E; ++i) m = std::max(m, std::fabs(in[t * E + i]));
    fs[t] = m / 127.0f;
    for (int i = 0; i < E; ++i) aq[t * E + i] = (int8_t)std::lrint(in[t * E + i] * (127.0f / m));
  }
  // (one scale for every block of a row: the plain form [block][16 rows], the transposed one [row][blocks])
  std::vector<float> asc((size_t)E / 32 * M, 0.0f);
  for (int b = 0; b < E / 32; ++b)
    for (int t = 0; t < 8; ++t) asc[one ? (size_t)b * M + t : (size_t)t * (E / 32) + b] = fs[t];
  cl_mem aqb = mem(cl, aq), ascb = mem(cl, asc), fsb = mem(cl, fs), inb = mem(cl, in);
  cl_mem h0 = mem(cl, nt * F * 4), h1 = mem(cl, nt * F * 8), y0 = mem(cl, nt * E * 4), y1 = mem(cl, nt * E * 4);
  cl_mem hqb = mem(cl, nt * F + 512), hsc = mem(cl, (size_t)F / 32 * kSlots * 4), sq = mem(cl, nt * F + 512);
  cl_mem ss = mem(cl, nt * 4), ia = mem(cl, (size_t)8 * E), is = mem(cl, 64);

  const int up = (int)kUp, down = (int)kDown;
  auto gate0 = [&](int i) {
    const Step& s = steps[i % kSets];
    cl_mem a = at0[i % kLayers];
    set_args(gu0, 0, a, a, F, E, tabs, aqb, ascb, M, s.tiles, s.tokens, h0, a, 0, up);
    const size_t sgs = one ? F : F / 2;
    run(cl, {gu0, {sgs * 16, nt}, {256, 1}});
  };
  auto gate1 = [&](int i) {
    const Step& s = steps[i % kSets];
    set_args(gu1, 0, at1[i % kLayers], 0, up, s.tiles, aqb, fsb, s.tokens, s.weights, h1);
    run(cl, {gu1, {2 * F / 16 * 8, nt}, {64, 1}});
  };
  auto quant0 = [&](int) {
    set_args(hq0, 0, h0, F, kSlots, hqb, hsc);
    run(cl, {hq0, {F / 256 * 16, nt}, {16, 1}});
  };
  auto quant1 = [&](int i) {
    set_args(hq1, 0, steps[i % kSets].tiles, h1, sq, ss);
    run(cl, {hq1, {64, nt}, {64, 1}});
  };
  auto quant2 = [&](int i) {
    set_args(hq2, 0, steps[i % kSets].tiles, h0, sq, ss);
    run(cl, {hq2, {64, nt}, {64, 1}});
  };
  auto down0 = [&](cl_kernel k, cl_mem hin, int i) {
    const Step& s = steps[i % kSets];
    cl_mem a = at0[i % kLayers];
    set_args(k, 0, a, E, F, tabs, hin, hsc, kSlots, s.tiles, s.weights, y0, a, down);
    run(cl, {k, {(size_t)(one ? E / 4 : E / 8) * 16, nt}, {256, 1}});
  };
  auto down1 = [&](int i) {
    const Step& s = steps[i % kSets];
    set_args(dn1, 0, at1[i % kLayers], down, up, s.tiles, sq, ss, s.tokens, s.weights, y1);
    run(cl, {dn1, {E / 16 * 8, nt}, {64, 1}});
  };
  // The down product of a step's first experts on the CPU, from the int8 rows and scales the GPU made
  auto on_cpu = [&](const Step& s, const std::vector<int8_t>& code, const std::vector<float>& scale) {
    std::vector<float> y(nt * E);
    for (int t = 0; t < s.t[0]; ++t)
      for (int j = s.t[2 + 3 * t]; j < s.t[2 + 3 * t] + s.t[3 + 3 * t]; ++j)
        for (int r = 0; r < E; ++r) {
          const float* w = &x.down[((size_t)(s.t[1 + 3 * t] % kDistinct) * E + r) * F];
          double v = 0;
          for (int c = 0; c < F; ++c) v += (double)w[c] * code[j * F + c];
          y[(size_t)j * E + r] = (float)(v * scale[j] * s.w[j]);
        }
    return y;
  };
  auto rmsd = [&](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0;
    for (size_t j = 0; j < nt; ++j) d = std::max(d, apart(&a[j * E], &b[j * E], E));
    return d;
  };
  auto input1 = [&](int) {
    set_args(in1, 0, inb, ia, is);
    run(cl, {in1, {64, (size_t)T}, {64, 1}});
  };

  // the outputs: gate / up, the hidden values' quantizing, and the down product from the new form's input
  int bad = 0;
  double dg = 0, dd = 0, dq = 0;
  for (int i = 0; i < 8; ++i) {
    gate0(i), gate1(i), quant1(i);
    const auto a = read(cl, h0, nt * F), b = read(cl, h1, nt * F * 2), sc = read(cl, ss, nt);
    std::vector<int8_t> got(nt * F);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, sq, CL_TRUE, 0, got.size(), got.data(), 0, nullptr, nullptr));
    std::vector<float> h(nt * F), all((size_t)F / 32 * kSlots, 0.0f);
    for (size_t j = 0; j < nt; ++j) {
      float m = 1e-30f;
      for (int c = 0; c < F; ++c) {
        const float ga = b[j * 2 * F + c];
        h[j * F + c] = ga / (1.0f + std::exp(-ga)) * b[(j * 2 + 1) * F + c];
        m = std::max(m, std::fabs(h[j * F + c]));
      }
      dg = std::max(dg, apart(&a[j * F], &h[j * F], F));
      dq = std::max(dq, std::fabs(sc[j] * 127.0 / m - 1.0) * 1e3);
      for (int c = 0; c < F; ++c) dq = std::max(dq, std::fabs(got[j * F + c] - h[j * F + c] * (127.0 / m)));
      for (int c = 0; c < F / 32; ++c) all[(size_t)c * kSlots + j] = sc[j];
    }
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, hsc, CL_TRUE, 0, all.size() * 4, all.data(), 0, nullptr, nullptr));
    down0(dn0, sq, i), down1(i);
    const auto c = read(cl, y0, nt * E), d = read(cl, y1, nt * E);
    dd = std::max(dd, rmsd(c, d));
    if (i) continue;
    const auto r = on_cpu(steps[0], got, sc);
    printf("%d row%s, the down against the CPU's sums: today's %.1e of a row's rms", T, one ? "" : "s", rmsd(r, c));
    for (auto& f : forms) {
      dn1 = f.second, down1(0);
      printf(", the new one %s %.1e", f.first, rmsd(r, read(cl, y1, nt * E)));
    }
    puts("");
    // (one block of 32 input values at a time: where the sums part, in which half of a strip's 16 rows)
    for (int b = 0; one && b < F / 32; ++b) {
      std::vector<int8_t> only(got.size() + 512, 0);
      for (size_t j = 0; j < nt; ++j) memcpy(&only[j * F + b * 32], &got[j * F + b * 32], 32);
      CL_CHECK(clEnqueueWriteBuffer(cl.queue, sq, CL_TRUE, 0, only.size(), only.data(), 0, nullptr, nullptr));
      const auto v = on_cpu(steps[0], only, sc);
      printf("  block %2d: today's %.0e, the new", b, (down0(dn0, sq, 0), rmsd(v, read(cl, y0, nt * E))));
      for (auto& f : forms) {
        dn1 = f.second, down1(0);
        const auto n = read(cl, y1, nt * E);
        double half[2] = {0, 0}, rms = 1e-30;
        for (float z : v) rms += (double)z * z / v.size();
        for (size_t z = 0; z < n.size(); ++z)
          half[z / 8 % 2] = std::max(half[z / 8 % 2], std::fabs((double)n[z] - v[z]) / std::sqrt(rms));
        printf(" | %s %.0e %.0e", f.first, half[0], half[1]);
      }
      puts("");
    }
    dn1 = forms[0].second;
  }
  input1(0);
  std::vector<int8_t> ai((size_t)T * E);
  CL_CHECK(clEnqueueReadBuffer(cl.queue, ia, CL_TRUE, 0, ai.size(), ai.data(), 0, nullptr, nullptr));
  int off = 0;
  for (size_t i = 0; i < ai.size(); ++i) off = std::max(off, std::abs(ai[i] - aq[i]));
  bad = dg > 1e-4 || dd > 1e-4 || dq > 0.51 || off > 1;
  printf("%d row%s, %.1f experts a step: gate/up apart %.1e, down %.1e of a row's rms; the hidden rows' codes at most "
         "%.3f from the value, the input's %d: %s\n",
         T, one ? "" : "s", seen, dg, dd, dq, off, bad ? "DIFFERENT" : "equal");

  const double mg = seen * kDown / 1e3, md = seen * (kDn * E * (F / 256)) / 1e3;  // (KB, so KB / us = GB/s)
  using Fn = std::function<void(int)>;
  auto turns4 = [&](const char* name, double kb, const Fn& a, const Fn& b) {
    std::vector<double> ta, tb;
    a(0), b(0), clFinish(cl.queue);
    for (int i = 0; i < 12; ++i) ((i + 1) / 2 % 2 ? tb : ta).push_back(us_of(cl, turns, (i + 1) / 2 % 2 ? b : a));
    const double o = median(ta), w = median(tb);
    printf("  %-24s today %7.1f us (%.1f to %.1f)%s   8 lanes XMX %7.1f us (%.1f to %.1f)%s  %+.1f %%\n", name, o,
           *std::min_element(ta.begin(), ta.end()), *std::max_element(ta.begin(), ta.end()),
           kb ? (", " + std::to_string((int)(kb / o)) + " GB/s").c_str() : "", w,
           *std::min_element(tb.begin(), tb.end()), *std::max_element(tb.begin(), tb.end()),
           kb ? (", " + std::to_string((int)(kb / w)) + " GB/s").c_str() : "", 100 * (w / o - 1));
  };
  turns4("gate / up", mg, gate0, gate1);
  if (one) {
    turns4("down, its input too", md, [&](int i) { down0(dq0, h0, i); }, [&](int i) { quant1(i), down1(i); });
    turns4("down alone", md, [&](int i) { down0(dn0, sq, i); }, down1);
    const Fn all0 = [&](int i) { gate0(i), down0(dq0, h0, i); };
    turns4("the layer's experts", mg + md, all0, [&](int i) { gate1(i), quant1(i), down1(i); });
    turns4("the same, down alone new", mg + md, all0, [&](int i) { gate0(i), quant2(i), down1(i); });
  } else {
    turns4("the down's input", 0, quant0, quant1);
    turns4("down alone", md, [&](int i) { down0(dn0, hqb, i); }, down1);
    const Fn all0 = [&](int i) { gate0(i), quant0(i), down0(dn0, hqb, i); };
    turns4("the layer's experts", mg + md, all0, [&](int i) { gate1(i), quant1(i), down1(i); });
    turns4("the same, down alone new", mg + md, all0, [&](int i) { gate0(i), quant2(i), down1(i); });
  }
  for (size_t f = 1; f < forms.size(); ++f) {
    dn1 = forms[f].second;
    printf("  down alone, %s: %.1f us\n", forms[f].first, (us_of(cl, 1, down1), us_of(cl, turns, down1)));
  }
  printf("  the input, one scale a row: %.1f us\n", us_of(cl, turns, input1));
  for (auto* v : {&at0, &at1})
    for (cl_mem m : *v) clReleaseMemObject(m);
  for (Step& s : steps)
    for (cl_mem m : {s.tiles, s.tokens, s.weights}) clReleaseMemObject(m);
  for (cl_mem m : {aqb, ascb, fsb, inb, h0, h1, y0, y1, hqb, hsc, sq, ss, ia, is}) clReleaseMemObject(m);
  return bad;
}
}  // namespace

int main(int argc, char** argv) {
  ClRt cl;
  if (!cl.init()) return 1;
  if (!cl.sg8 || !cl.xmx) return puts("needs a GPU with 8-lane XMX"), 1;
  const std::string dir = "zero/kernels/", xm8 = read_file(dir + "moe_xm8.cl"), moe = read_file(dir + "moe.cl");
  const std::string dec = read_file(dir + "decode.cl") + "\n" + read_file(dir + "decode_moe.cl");
  if (xm8.empty() || moe.empty() || dec.size() < 2) return puts("no kernel files"), 1;
  const std::vector<uint32_t> t = build_iq_tables();
  cl_mem tabs = mem(cl, t);
  const Experts x = experts(cl);
  const int turns = argc > 1 ? std::max(1, atoi(argv[1])) : 400;
  int bad = 0;
  for (int T : {1, 8}) bad += part(cl, x, dec, moe, xm8, tabs, T, turns);
  puts(bad ? "FAILED" : "ALL OK");
  return bad ? 1 : 0;
}
