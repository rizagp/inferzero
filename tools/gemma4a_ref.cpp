// f32 CPU reference of Gemma 4's audio encoders (AVX2 + OpenMP), written from the mmproj and llama.cpp's tools/mtmd
// (gemma4a.cpp, gemma4ua.cpp, mtmd-audio.cpp):
//   gemma4a (E2B, E4B): 30-second clips; the log-mel in double (semicausal padding, a 320-sample periodic Hann window
//   in a 512-point DFT, hop 160, magnitude, 128 HTK bins, ln(max(mel, 0.001))); two 3x3 stride-2 convolutions with a
//   LayerNorm over channels and ReLU; the input projection; conformer blocks (half-step SiLU FFN; causal attention over
//   12 keys with sinusoidal relative positions through attn_k_rel, q / sqrt(D) / ln 2 * per_dim_scale,
//   k * ln(1 + e) / ln 2, soft cap 50; a convolution module: GLU, causal depthwise conv of width 5, RMS norm, SiLU; a
//   second half-step FFN; the block's RMS norm), every matrix with the file's input / output clamps; the output
//   projection with its bias, an RMS norm without weight and the projection into the model.
//   gemma4ua (12B): 640 samples, RMS normed, and the projection.
// Compares with the GPU encoder's rows that bin/vision_testz writes (<clip>.g4a.bin); REF_VOUT=file writes its own rows
// with the same header, for vision_testz ARC_VIS_ROWS (how far the GPU's are) and ARC_VIS_EMB (the model on them).
// usage: gemma4a_ref mmproj.gguf clip
#include "../src/audio.h"
#include "ref_vit.h"

static float silu(float v) { return (float)(v / (1.0 + std::exp(-(double)v))); }

struct Block {
  Vec ff_norm, ff_post, ff_norm1, ff_post1, attn_pre, attn_post, pds, kr, conv_pre, conv_post, dw, ln2;
  Lin up, down, up1, down1, q, k, v, o, pw1, pw2;
};

// log-mel [T][128] of one clip (double)
static Vec mel(const float* x, size_t n, int n_mel, int& T) {
  const int win = 320, fft = 512, hop = 160, nb = 257, pad_left = win / 2;
  const int64_t n_left = (int64_t)n + pad_left;
  T = std::max(1, (int)((n_left - (win + 1)) / hop + 1));
  const int64_t need = (int64_t)(T - 1) * hop + fft;
  std::vector<double> p((size_t)std::max<int64_t>(need, (int64_t)n + pad_left), 0.0);
  for (size_t i = 0; i < n; ++i) p[pad_left + i] = x[i];
  auto hz2mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
  auto mel2hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
  std::vector<double> hz(n_mel + 2), filt((size_t)n_mel * nb, 0.0);
  for (int i = 0; i < n_mel + 2; ++i) hz[i] = mel2hz(hz2mel(8000.0) * i / (n_mel + 1));
  for (int m = 0; m < n_mel; ++m)
    for (int k = 0; k < nb; ++k) {
      const double f = k * 16000.0 / fft, fl = hz[m], fc = hz[m + 1], fr = hz[m + 2];
      if (f >= fl && f <= fc) filt[(size_t)m * nb + k] = (f - fl) / (fc - fl);
      else if (f > fc && f <= fr) filt[(size_t)m * nb + k] = (fr - f) / (fr - fc);
    }
  const double pi = 3.14159265358979323846;
  std::vector<double> cs((size_t)nb * win), sn((size_t)nb * win), hann(win);
  for (int i = 0; i < win; ++i) hann[i] = 0.5 - 0.5 * std::cos(2.0 * pi * i / win);
  for (int k = 0; k < nb; ++k)
    for (int i = 0; i < win; ++i) {
      cs[(size_t)k * win + i] = std::cos(2.0 * pi * ((size_t)k * i % fft) / fft);
      sn[(size_t)k * win + i] = std::sin(2.0 * pi * ((size_t)k * i % fft) / fft);
    }
  Vec out((size_t)T * n_mel);
#pragma omp parallel for
  for (int t = 0; t < T; ++t) {
    double fr[320], mag[257];
    for (int i = 0; i < win; ++i) fr[i] = hann[i] * p[(size_t)t * hop + i];
    for (int k = 0; k < nb; ++k) {
      double re = 0, im = 0;
      for (int i = 0; i < win; ++i) {
        re += fr[i] * cs[(size_t)k * win + i];
        im -= fr[i] * sn[(size_t)k * win + i];
      }
      mag[k] = std::sqrt(re * re + im * im);
    }
    for (int m = 0; m < n_mel; ++m) {
      double s = 0;
      for (int k = 0; k < nb; ++k) s += mag[k] * filt[(size_t)m * nb + k];
      out[(size_t)t * n_mel + m] = (float)std::log(std::max(s, 0.001));
    }
  }
  return out;
}
// 3x3 stride-2 conv (padding 1) over (time, freq), LayerNorm over channels (weight), ReLU; [Ci][T][F] -> [Co][T'][F']
static Vec conv(const Vec& in, int Ci, int T, int F, const Vec& w, const Vec& nw, int Co, int& To, int& Fo) {
  To = (T - 1) / 2 + 1;
  Fo = (F - 1) / 2 + 1;
  Vec out((size_t)Co * To * Fo);
#pragma omp parallel for
  for (int t = 0; t < To; ++t)
    for (int f = 0; f < Fo; ++f) {
      std::vector<double> v(Co);
      for (int co = 0; co < Co; ++co) {
        double s = 0;
        for (int ci = 0; ci < Ci; ++ci)
          for (int kt = 0; kt < 3; ++kt)
            for (int kf = 0; kf < 3; ++kf) {
              const int ti = 2 * t + kt - 1, fi = 2 * f + kf - 1;
              if (ti >= 0 && ti < T && fi >= 0 && fi < F)
                s += (double)in[((size_t)ci * T + ti) * F + fi] * w[(((size_t)co * Ci + ci) * 3 + kt) * 3 + kf];
            }
        v[co] = s;
      }
      double mean = 0, var = 0;
      for (double x : v) mean += x;
      mean /= Co;
      for (double x : v) var += (x - mean) * (x - mean);
      const double r = 1.0 / std::sqrt(var / Co + 1e-6);
      for (int co = 0; co < Co; ++co)
        out[((size_t)co * To + t) * Fo + f] = (float)std::max(0.0, (v[co] - mean) * r * nw[co]);
    }
  return out;
}

// the 12B's: no layers
static void unified(const std::string& clip, const Vec& s) {
  const Lin p = load_lin("mm.a.input_projection");
  const int K = p.in, N = (int)((s.size() + K - 1) / K);
  Vec x((size_t)N * K, 0.0f);
  std::copy(s.begin(), s.end(), x.begin());
  rms(x.data(), N, K, nullptr, 1e-6f);
  compare(clip, apply(p, x, N), N, p.out, ".g4a.bin");
}

int main(int argc, char** argv) {
  if (argc < 3) { zlog::eprintf("usage: gemma4a_ref mmproj.gguf clip\n"); return 1; }
  const auto t0 = std::chrono::steady_clock::now();
  GgufFile f(argv[1]);
  G = &f;
  const std::string clip = argv[2];
  const std::vector<float> s16 = audio::decode_16k_file(clip);
  if (f.get_str("clip.audio.projector_type") == "gemma4ua") return unified(clip, s16), 0;
  if (f.get_str("clip.audio.projector_type") != "gemma4a") { zlog::eprintf("not a Gemma 4 audio mmproj\n"); return 1; }
  const int E = (int)f.get_int("clip.audio.embedding_length", 0), L = (int)f.get_int("clip.audio.block_count", 0);
  const int nh = (int)f.get_int("clip.audio.attention.head_count", 8);
  const int n_mel = (int)f.get_int("clip.audio.num_mel_bins", 128);
  const int D = E / nh, R = 13, CTX = 12;
  const float eps = 1e-6f;
  const Vec c0w = tensor("a.conv1d.0.weight"), c0n = tensor("a.conv1d.0.norm.weight");
  const Vec c1w = tensor("a.conv1d.1.weight"), c1n = tensor("a.conv1d.1.norm.weight");
  const int C0 = (int)f.get("a.conv1d.0.weight").dims[3], C1 = (int)f.get("a.conv1d.1.weight").dims[3];
  const Lin inp = load_lin("a.input_projection"), outp = load_lin("a.pre_encode.out");
  const Lin mmp = load_lin("mm.a.input_projection");
  const Vec outb = tensor("a.pre_encode.out.bias");
  // sinusoidal relative positions 12 .. 0 (rows 0 .. 12), as llama.cpp's pos_emb
  Vec pe((size_t)R * E);
  {
    const int half = E / 2;
    const float inc = std::log(10000.0f) / std::max(half - 1, 1);
    for (int r = 0; r < R; ++r)
      for (int i = 0; i < half; ++i) {
        const float a = (float)(12 - r) * std::exp(-(float)i * inc);
        pe[(size_t)r * E + i] = std::sin(a);
        pe[(size_t)r * E + i + half] = std::cos(a);
      }
  }
  std::vector<Block> B(L);
  for (int il = 0; il < L; ++il) {
    const std::string p = "a.blk." + std::to_string(il) + ".";
    Block& b = B[il];
    b.ff_norm = tensor(p + "ffn_norm.weight");
    b.ff_post = tensor(p + "ffn_post_norm.weight");
    b.ff_norm1 = tensor(p + "ffn_norm_1.weight");
    b.ff_post1 = tensor(p + "ffn_post_norm_1.weight");
    b.attn_pre = tensor(p + "attn_pre_norm.weight");
    b.attn_post = tensor(p + "attn_post_norm.weight");
    b.pds = tensor(p + "per_dim_scale.weight");
    b.conv_pre = tensor(p + "conv_norm.weight");  // (swapped names in the GGUF, as llama.cpp loads them)
    b.conv_post = tensor(p + "norm_conv.weight");
    b.dw = tensor(p + "conv_dw.weight");
    b.ln2 = tensor(p + "ln2.weight");
    b.up = load_lin(p + "ffn_up");
    b.down = load_lin(p + "ffn_down");
    b.up1 = load_lin(p + "ffn_up_1");
    b.down1 = load_lin(p + "ffn_down_1");
    b.q = load_lin(p + "attn_q");
    b.k = load_lin(p + "attn_k");
    b.v = load_lin(p + "attn_v");
    b.o = load_lin(p + "attn_out");
    b.pw1 = load_lin(p + "conv_pw1");
    b.pw2 = load_lin(p + "conv_pw2");
    const Lin kr = load_lin(p + "attn_k_rel");  // the projected positions [13][E]
    b.kr = apply(kr, pe, R);
  }
  Vec ref;
  int n_tok = 0;
  const size_t chunk = 30 * 16000;
  for (size_t off = 0; off < s16.size(); off += chunk) {
    int T, T1, F1, T2, F2;
    const Vec m = mel(s16.data() + off, std::min(chunk, s16.size() - off), n_mel, T);
    const Vec a1 = conv(m, 1, T, n_mel, c0w, c0n, C0, T1, F1);
    const Vec a2 = conv(a1, C0, T1, F1, c1w, c1n, C1, T2, F2);
    const int N = T2, K0 = C1 * F2;
    Vec in((size_t)N * K0);
    for (int t = 0; t < N; ++t)
      for (int fq = 0; fq < F2; ++fq)
        for (int c = 0; c < C1; ++c) in[(size_t)t * K0 + fq * C1 + c] = a2[((size_t)c * T2 + t) * F2 + fq];
    Vec x = apply(inp, in, N);
    auto ffn = [&](const Vec& nw, const Lin& up, const Lin& down, const Vec& pw) {
      Vec h = x;
      rms(h.data(), N, E, nw.data(), eps);
      Vec u = apply(up, h, N);
      for (float& v : u) v = silu(v);
      Vec d = apply(down, u, N);
      rms(d.data(), N, E, pw.data(), eps);
      for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * d[i];
    };
    for (const Block& b : B) {
      ffn(b.ff_norm, b.up, b.down, b.ff_post);
      {  // attention
        Vec h = x;
        rms(h.data(), N, E, b.attn_pre.data(), eps);
        const Vec q = apply(b.q, h, N), k = apply(b.k, h, N), v = apply(b.v, h, N);
        const float qs = (1.0f / std::sqrt((float)D)) / std::log(2.0f);
        const float ks = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);
        Vec o((size_t)N * E);
#pragma omp parallel for
        for (int t = 0; t < N; ++t)
          for (int hh = 0; hh < nh; ++hh) {
            float qv[256];
            for (int d = 0; d < D; ++d) qv[d] = q[(size_t)t * E + hh * D + d] * qs * b.pds[d];
            double sc[CTX], mx = -1e300;
            int nk = 0;
            for (int w = 0; w < CTX && t - w >= 0; ++w, ++nk) {
              double s = 0;
              const float* kk = &k[(size_t)(t - w) * E + hh * D];
              const float* pr = &b.kr[(size_t)(12 - w) * E + hh * D];  // (row 12 - w: relative distance w)
              for (int d = 0; d < D; ++d) s += (double)qv[d] * (kk[d] * ks) + (double)qv[d] * pr[d];
              s = 50.0 * std::tanh(s / 50.0);
              sc[w] = s;
              mx = std::max(mx, s);
            }
            double den = 0;
            for (int w = 0; w < nk; ++w) den += sc[w] = std::exp(sc[w] - mx);
            for (int d = 0; d < D; ++d) {
              double acc = 0;
              for (int w = 0; w < nk; ++w) acc += sc[w] * v[(size_t)(t - w) * E + hh * D + d];
              o[(size_t)t * E + hh * D + d] = (float)(acc / den);
            }
          }
        Vec y = apply(b.o, o, N);
        rms(y.data(), N, E, b.attn_post.data(), eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
      }
      {  // convolution module
        Vec h = x;
        rms(h.data(), N, E, b.conv_pre.data(), eps);
        const Vec g = apply(b.pw1, h, N);  // [N][2E]
        Vec glu((size_t)N * E), c((size_t)N * E);
        for (int t = 0; t < N; ++t)
          for (int e = 0; e < E; ++e) {
            const double a = g[(size_t)t * 2 * E + e], z = g[(size_t)t * 2 * E + E + e];
            glu[(size_t)t * E + e] = (float)(a / (1.0 + std::exp(-z)));
          }
        const int K = (int)(b.dw.size() / E);
        for (int t = 0; t < N; ++t)
          for (int e = 0; e < E; ++e) {
            double s = 0;
            for (int j = 0; j < K; ++j)
              if (t - (K - 1) + j >= 0) s += (double)b.dw[(size_t)e * K + j] * glu[(size_t)(t - (K - 1) + j) * E + e];
            c[(size_t)t * E + e] = (float)s;
          }
        rms(c.data(), N, E, b.conv_post.data(), eps);
        for (float& v : c) v = silu(v);
        const Vec y = apply(b.pw2, c, N);
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
      }
      ffn(b.ff_norm1, b.up1, b.down1, b.ff_post1);
      rms(x.data(), N, E, b.ln2.data(), eps);
    }
    Vec y = apply(outp, x, N);
    for (int t = 0; t < N; ++t)
      for (int i = 0; i < outp.out; ++i) y[(size_t)t * outp.out + i] += outb[i];
    rms(y.data(), N, outp.out, nullptr, eps);
    const Vec z = apply(mmp, y, N);
    ref.insert(ref.end(), z.begin(), z.end());
    n_tok += N;
  }
  printf("f32 reference: %.1f s of audio, %d tokens in %.1f s\n", s16.size() / 16000.0, n_tok,
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  compare(clip, ref, n_tok, mmp.out, ".g4a.bin");
  return 0;
}
