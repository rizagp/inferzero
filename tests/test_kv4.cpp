// The 4-bit K / V cache (ARC_KV_FORM: -DK4P, -DV4P; zero/kernels/gemm/tile.h.cl) against the int8 one, on a GPU:
// - every reader of the cache (attn_q8 and its -DQ8_K4 form, attn_ps, attn_split, attn_decode, attn_dsplit, attn_fx and
//   attn_fxq with the DPAS emulated, or real with "xmx" given) on the same values, -7 .. 7, once in int8 blocks and
//   once in packed ones: the same output bit for bit, for K, V and both packed;
// - attn_prep: the packed rows against the int8 build's on the same input, within the two roundings, the scales 127 / 7
//   apart, the slots not written left at zero.
// usage: test_kv4 [xmx]   (from the repository's folder: it reads zero/kernels)
#include "../src/clrt.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct Case {
  int hd, sb, hpg, M, pos0, cap, win;
};

int main(int argc, char** argv) {
  const bool xmx = argc > 1 && std::string(argv[1]) == "xmx";
  auto rd = [](const char* f) { return read_file(std::string("zero/kernels/") + f); };
  const std::string tile = rd("gemm/tile.h.cl"), ops = rd("ops.cl") + tile + rd("ops_attn.cl");
  const std::string fx = tile + rd("attn_fx.cl"), fxq = tile + rd("attn_fxq.cl");
  ClRt cl;
  if (!cl.init()) return 1;
  const std::string base = "-cl-std=CL3.0 -cl-mad-enable -DNO_SG8";
  std::mt19937 rng(11);
  int fails = 0, runs = 0;
  auto num = [](const char* n, int v) { return std::string(" -D") + n + "=" + std::to_string(v); };
  auto rw = [&](size_t n, const void* p = nullptr) { return cl.buffer(CL_MEM_READ_WRITE, n, p); };
  auto read = [&](cl_mem b, size_t n) {
    std::vector<uint8_t> v(n);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, n, v.data(), 0, nullptr, nullptr));
    return v;
  };
  const char* pack[4] = {"", " -DK4P", " -DV4P", " -DK4P -DV4P"};

  // ---- the readers
  const Case cases[] = {{256, 1, 4, 8, 90, 112, 0}, {256, 4, 4, 8, 90, 112, 0}, {256, 1, 4, 8, 150, 64, 40},
                        {128, 1, 4, 8, 90, 112, 0}, {128, 1, 4, 8, 150, 64, 40}, {64, 1, 4, 8, 90, 112, 0}};
  for (const Case& c : cases) {
    const int nkv = 2, nh = nkv * c.hpg, hd = c.hd, nbc = c.cap / 16;
    std::uniform_int_distribution<int> any(-127, 127), four(-7, 7);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    std::vector<int8_t> q((size_t)c.M * nh * hd), k8((size_t)nkv * c.cap * hd), v8(k8.size());
    for (auto& x : q) x = (int8_t)any(rng);
    for (auto& x : k8) x = (int8_t)four(rng);
    for (auto& x : v8) x = (int8_t)four(rng);
    // K [word][key][4 bytes] -> two words' nibbles in one; V [dim][16 keys] -> byte b: key b low, key b + 8 high
    std::vector<uint8_t> k4(k8.size() / 2), v4(v8.size() / 2);
    auto code = [](int8_t x) { return (uint8_t)(x + 8); };
    for (int b = 0; b < nkv * nbc; ++b) {
      for (int w = 0; w < hd / 8; ++w)
        for (int key = 0; key < 16; ++key)
          for (int j = 0; j < 4; ++j) {
            const size_t at = (size_t)b * hd * 16;
            const uint8_t lo = code(k8[at + ((size_t)(2 * w) * 16 + key) * 4 + j]),
                          hi = code(k8[at + ((size_t)(2 * w + 1) * 16 + key) * 4 + j]);
            k4[at / 2 + ((size_t)w * 16 + key) * 4 + j] = (uint8_t)(lo | hi << 4);
          }
      for (int d = 0; d < hd; ++d)
        for (int j = 0; j < 8; ++j) {
          const size_t at = ((size_t)b * hd + d) * 16;
          v4[at / 2 + j] = (uint8_t)(code(v8[at + j]) | code(v8[at + j + 8]) << 4);
        }
    }
    std::vector<float> qsc((size_t)c.M * nh * c.sb), ksc((size_t)nkv * c.cap * c.sb), vsc(ksc.size());
    // (scores of a few log2 units: a sum of hd products of ~70 x ~4)
    for (auto& x : qsc) x = sc(rng) / 127.0f;
    for (auto& x : ksc) x = sc(rng) * 1.5f / std::sqrt((float)hd);
    for (auto& x : vsc) x = sc(rng);
    std::vector<uint32_t> mask((size_t)c.M * (c.cap / 128 + 2));
    for (auto& x : mask) x = rng() | rng();
    cl_mem bq = rw(q.size(), q.data()), bqs = rw(qsc.size() * 4, qsc.data()), bks = rw(ksc.size() * 4, ksc.data()),
           bvs = rw(vsc.size() * 4, vsc.data()), bmask = rw(mask.size() * 4, mask.data());
    cl_mem bk[2] = {rw(k8.size(), k8.data()), rw(k4.size(), k4.data())};
    cl_mem bv[2] = {rw(v8.size(), v8.data()), rw(v4.size(), v4.data())};
    const std::string o = base + num("HD", hd) + num("SB", c.sb) + num("HPG", c.hpg);
    const int hs = 2, nsp = c.hpg / hs, tpw = 4, lsz = 16 * nsp * tpw;
    const size_t outn = (size_t)c.M * nh * hd * 4;
    // (kind of launch; its options; whether it applies)
    struct Form { const char* name; std::string opt; int kind; bool on; };
    const int ns = 2, slen = 64, nsub = hd >= 128 ? 2 : 1;
    const bool flat = c.win == 0 && c.sb == 1;
    const std::string emu = xmx ? " -cl-intel-256-GRF-per-thread" : " -DATTN_XMX_EMU";
    const Form forms[] = {
        {"attn_q8", num("HS", hs) + num("TPW", tpw), 0, true},
        {"attn_q8", num("HS", hs) + num("TPW", tpw) + " -DDOUBLE_BUF", 0, true},
        {"attn_q8", num("HS", hs) + num("TPW", tpw) + " -DQ8_K4", 0, c.sb == 1},
        {"attn_ps", num("HS", hs) + num("TPW", tpw) + num("PNS", nsub) + num("PHG", 2) + num("PTT", 2), 1, true},
        {"attn_split", num("HS", hs) + num("TPW", tpw), 2, true},
        {"attn_decode", num("HS", hs), 3, true},
        {"attn_decode", num("HS", 1), 3, true},
        {"attn_dsplit", num("HG", 2) + num("NSUB", nsub) + num("TR", 2) + " -DROWVMT", 4, true},
        {"attn_fx", emu + num("NT", 1) + num("NH", 2), 5, flat},
        {"attn_fxq", emu + num("NT", 1) + num("NH", 2) + num("QR", 4), 6, flat}};
    for (const Form& f : forms) {
      if (!f.on) continue;
      std::vector<uint8_t> want;
      for (int p = 0; p < 4; ++p) {
        cl_kernel k = cl.kernel(cl.build(f.kind == 5 ? fx : f.kind == 6 ? fxq : ops, o + f.opt + pack[p]), f.name);
        const size_t partn = (size_t)4 * ns * nh * (hd + 2) * 4, n = f.kind >= 2 && f.kind <= 4 ? partn : outn;
        std::vector<uint8_t> z(n, 0);
        cl_mem bo = rw(n, z.data()), K = bk[p & 1], V = bv[p >> 1];
        int cap = c.cap, nn = nh, p0 = c.pos0, M = c.M, win = c.win, lo = -1, hi = -1, q0 = 0;
        // (the decode forms: the last ns splits of slen keys below the row)
        const int first = std::max(0, win ? p0 - win + 1 : 0) / slen * slen;
        int ks = std::max(first, (p0 + 3) / slen * slen - (ns - 1) * slen), sl = slen, nss = ns;
        size_t g[2] = {0, (size_t)nkv}, l[2] = {(size_t)lsz, 1};
        switch (f.kind) {
          case 0:
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, M, bo, win, lo, hi);
            g[0] = (size_t)((M + tpw - 1) / tpw) * lsz;
            break;
          case 1:
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, M, bo, win);
            l[0] = (size_t)16 * (c.hpg / 2) * (tpw / 2) * nsub;
            g[0] = (size_t)((M + tpw - 1) / tpw) * l[0];
            break;
          case 2: {
            int rows = 4;
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, rows, bo, win, ks, sl, nss, q0);
            g[0] = (size_t)ns * lsz;
            break;
          }
          case 3: {
            const int h = f.opt.find("HS=1") != std::string::npos ? 1 : hs;
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, bo, q0, win, ks, sl);
            l[0] = 16, l[1] = (size_t)c.hpg / h;
            g[0] = (size_t)16 * ns, g[1] = (size_t)nkv * l[1];
            break;
          }
          case 4: {
            int rows = 2;
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, rows, bo, win, ks, sl, nss, q0);
            l[0] = (size_t)16 * (c.hpg / 2) * nsub;
            g[0] = (size_t)ns * l[0];
            break;
          }
          case 5:
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, M, bo, win, lo, hi);
            break;
          default: {
            int qmw = c.cap / 128 + 2;
            set_args(k, 0, bq, bqs, K, bks, V, bvs, cap, nn, p0, M, bo, bmask, qmw);
          }
        }
        if (f.kind >= 5) l[0] = 32, g[0] = 32 * (size_t)((M + 7) / 8), g[1] = (size_t)nkv * c.hpg / 2;
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
        const std::vector<uint8_t> got = read(bo, n);
        if (p == 0) want = got;
        size_t diff = 0, zero = 0, bad = 0;
        for (size_t i = 0; i + 4 <= n; i += 4) {
          float x;
          memcpy(&x, &got[i], 4);
          diff += memcmp(&got[i], &want[i], 4) != 0;
          zero += x == 0.0f;
          bad += std::isnan(x);
        }
        // (all zero, or not a number: the kernel did not do its work, whatever the comparison says)
        const bool ok = diff == 0 && bad == 0 && zero < n / 4 * 9 / 10;
        ++runs;
        fails += !ok;
        if (!ok || p == 3)
          printf("%-11s HD %d SB %d win %d%s%s: %zu of %zu values differ, %zu nan %s\n", f.name, hd, c.sb, c.win,
                 f.opt.c_str(), pack[p], diff, n / 4, bad, ok ? "OK" : "FAIL");
      }
    }
  }

  // ---- attn_prep
  for (int hd : {64, 128, 256})
    for (int sb : {1, hd / 64})
      for (int form = 0; form < 4; ++form) {  // (bit 0: rotated, bit 1: a ring)
        const bool rot = form & 1, ring = form & 2;
        if ((rot && sb > 1) || (hd == 64 && form < 2 && sb != 1)) continue;
        const int nkv = 2, nh = 4, M = 20, pos0 = 100, cap = ring ? 64 : 128, ldq = (2 * nh + 2 * nkv) * hd;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> qkv((size_t)M * ldq), w(hd, 1.0f);
        for (auto& x : qkv) x = nd(rng);
        cl_mem bqkv = rw(qkv.size() * 4, qkv.data()), bw = rw(w.size() * 4, w.data());
        std::vector<uint8_t> kv[2][4];  // (int8 / packed: K, V, their scales)
        for (int p = 0; p < 2; ++p) {
          const size_t kn = (size_t)nkv * cap * hd / (p ? 2 : 1), sn = (size_t)nkv * cap * sb * 4;
          const std::vector<uint8_t> z(std::max(kn, sn), 0);
          cl_mem bk = rw(kn, z.data()), bv = rw(kn, z.data()), bks = rw(sn, z.data()), bvs = rw(sn, z.data());
          cl_mem bqi = rw((size_t)M * nh * hd), bqs = rw((size_t)M * nh * sb * 4), bx = rw(64);
          cl_kernel k = cl.kernel(cl.build(ops, base + num("PREP_HD", hd) + num("SB", sb) + " -DROPE_NORM" +
                                                    (ring ? " -DPREP_RING" : "") + (rot ? " -DV8R -DQK8R" : "") +
                                                    (p ? " -DK4P -DV4P" : "")), "attn_prep");
          struct alignas(16) Int4 { int x, y, z, w; } sect = {0, 0, 0, 0};
          int ld = ldq, nn = nh, nk = nkv, MM = M, pp = pos0, nr = hd, cp = cap, fa = 0, rs = 0, ur = 0;
          float ep = 1e-6f, ts = std::pow(10000.0f, -2.0f / hd), qs = 1.0f / std::sqrt((float)hd);
          set_args(k, 0, bqkv, ld, nn, nk, bw, bw, MM, pp, ep, ts, nr, qs, bx, bx, bx, cp, bqi, bqs, bk, bks, bv, bvs,
                   fa, rs, bqs, ur, sect);
          size_t g[2] = {(size_t)(nh + nkv) * 16, (size_t)M}, l[2] = {16, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
          kv[p][0] = read(bk, kn), kv[p][1] = read(bv, kn), kv[p][2] = read(bks, sn), kv[p][3] = read(bvs, sn);
        }
        auto f32 = [](const std::vector<uint8_t>& v, size_t i) {
          float x;
          memcpy(&x, &v[i * 4], 4);
          return x;
        };
        size_t off = 0, stray = 0;
        for (int g = 0; g < nkv; ++g)
          for (int s = 0; s < cap; ++s) {
            bool written = false;
            for (int m = 0; m < M; ++m) written |= (ring ? (pos0 + m) % cap : pos0 + m) == s;
            const size_t blk = (size_t)g * (cap / 16) + s / 16, at = blk * hd * 16;
            const int kk = s % 16;
            for (int d = 0; d < hd; ++d) {
              const size_t so = (blk * sb + d / (hd / sb)) * 16 + kk;
              const uint8_t kb = kv[1][0][at / 2 + ((size_t)(d / 8) * 16 + kk) * 4 + d % 4];
              const uint8_t vb = kv[1][1][at / 2 + (size_t)d * 8 + kk % 8];
              const int nk = d % 8 < 4 ? kb & 15 : kb >> 4, nv = kk < 8 ? vb & 15 : vb >> 4;
              if (!written) {
                stray += nk != 0 || nv != 0;
                continue;
              }
              const int8_t k8 = (int8_t)kv[0][0][at + ((size_t)(d / 4) * 16 + kk) * 4 + d % 4];
              const int8_t v8 = (int8_t)kv[0][1][at + (size_t)d * 16 + kk];
              for (int t = 0; t < 2; ++t) {
                const double s8 = f32(kv[0][2 + t], so), s4 = f32(kv[1][2 + t], so), x8 = (t ? v8 : k8) * s8;
                off += std::fabs(s4 * 7 - s8 * 127) > 1e-5 * s4 || std::fabs(((t ? nv : nk) - 8) * s4 - x8) >
                                                                       0.5 * (s4 + s8) * (1 + 1e-5);
              }
            }
          }
        const bool ok = off == 0 && stray == 0;
        ++runs;
        fails += !ok;
        printf("attn_prep PREP_HD %d SB %d%s%s: %zu values off, %zu stray %s\n", hd, sb, rot ? " rotated" : "",
               ring ? " ring" : "", off, stray, ok ? "OK" : "FAIL");
      }
  printf("test_kv4: %d runs, %d failed: %s\n", runs, fails, fails ? "FAILED" : "ALL OK");
  return fails != 0;
}
