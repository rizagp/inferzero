// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the image encoders'
// products in H8 wide (ARC_VIT_H8). The matrix is rotated and rounded to int8, a scale a column, on the CPU at load;
// each product rotates its f32 rows the same way (h8.cl h8r_act) and runs the text model's wide tile (gemm_xw on 16
// lanes, gemm_xw8 on 8, there with the split DPAS on Alchemist). One pass. The tile's shape, operand orders and start
// check are engine_xw.h's; where the text model does not use the tile, it is set up here at the encoder's first load.
// ARC_VIT_H8: 1 on, 0 off, unset the GPU kind's default (GpuDefaults::vit_h8) for the encoders it was measured with
// (enc); 2 its DPAS emulated, on any GPU (tests)

bool enc_h8_scope_ = false;  // (engine_xw.h's switches as this file needs them: within EncH8Scope only)
int enc_h8_tile_ = -1;       // (the tile for the encoders: -1 not asked yet, 0 no, 1 yes)
cl_mem enc_h8_aq_ = nullptr, enc_h8_asc_ = nullptr;  // (a piece's rotated rows, their scales)
size_t enc_h8_cap_ = 0;
static constexpr int kEncH8Rows = 4096;  // (rows a piece)

struct EncH8Scope {
  Engine& e;
  bool xw;
  cl_mem aq, asc;
  int role;
  explicit EncH8Scope(Engine& en) : e(en), xw(en.xw_), aq(en.h8_aq_), asc(en.h8_asc_), role(en.xw_role_) {
    e.enc_h8_scope_ = true, e.xw_ = e.enc_h8_tile_ == 1;
    e.xw_role_ = 0;  // (no role of the text model's: the tile every GEMM but gate / up takes)
    e.h8_aq_ = e.enc_h8_aq_, e.h8_asc_ = e.enc_h8_asc_;
  }
  ~EncH8Scope() { e.enc_h8_scope_ = false, e.xw_ = xw, e.h8_aq_ = aq, e.h8_asc_ = asc, e.xw_role_ = role; }
  EncH8Scope(const EncH8Scope&) = delete;
  EncH8Scope& operator=(const EncH8Scope&) = delete;
};

// whether an encoder's matrices take this form here: wanted, and the tile passed its start check
bool enc_h8_on(bool enc) {
  static const int env = getenv("ARC_VIT_H8") ? atoi(getenv("ARC_VIT_H8")) : -1;
  const int mode = gemm::encoder_xmx_mode(env, -1, gemm_defaults().vit_h8, enc, cl_.xmx);
  if (!mode || opt.dry) return false;
  if (enc_h8_tile_ < 0) {
    enc_h8_tile_ = 0;
    if (xw_ && (xw_lanes() == 16 || xw8_preset())) {  // (8 lanes: checked in the operand orders used here)
      enc_h8_tile_ = 1;
    } else if (!h8_) {  // (h8_ without xw_: the text model asked for the tile and it was refused)
      const EncH8Scope s(*this);
      xw_init();
      enc_h8_tile_ = xw_ && (!xw_emu_ || mode == 2) ? 1 : 0;
    }
    if (!enc_h8_tile_) LOG_INF("inferzero: the encoder's products in H8 wide: the tile is not used on this GPU\n");
  }
  return enc_h8_tile_ == 1;
}
// N columns of K values fit the tile (elsewhere: the f16 forms for that matrix)
bool enc_h8_takes(int N, int K) {
  const EncH8Scope s(*this);
  const XwBig& b = xw_big();
  const int Kp = (K + 255) / 256 * 256;
  return N % 16 == 0 && K % 4 == 0 && xw_takes_n(N) && Kp <= 8192 && Kp / h8_block(Kp) <= 32 &&
         (!xw_wgl_on() || N % (16 * b.nc * b.x) == 0);
}
// the weights' operand order (xw_run's pack bits): 2 packed, 8 in the big tile's blocks
int enc_h8_order() const {
  const int p = xw_pack_cfg() & 2;
  return p && xw_wgl_on() ? p | 8 | (xw_bg_on() ? 16 : 0) : p;
}
// v [N][K] into the tile's rows: each padded with zeros to whole superblocks, rotated (rot.cl's transform: Sylvester's
// matrix in blocks of h8_block) and rounded at its largest value
void enc_h8_weight(const std::vector<float>& v, int N, int K, cl_mem& w, cl_mem& c, int& Kp) {
  const EncH8Scope s(*this);
  Kp = (K + 255) / 256 * 256;
  const int kp = Kp, hb = h8_block(kp), nch = kp / 64, order = enc_h8_order();
  std::vector<uint32_t> q((size_t)N * (kp / 4));
  std::vector<float> scale(N);
#pragma omp parallel for
  for (int n = 0; n < N; ++n) {
    std::vector<float> x(kp, 0.0f);
    std::copy_n(&v[(size_t)n * K], K, x.data());
    float amax = 0.0f;
    for (int b = 0; b < kp; b += hb)
      for (int len = 1; len < hb; len *= 2)
        for (int i = 0; i < hb; ++i)
          if (!(i & len)) {
            const float a = x[b + i], d = x[b + i + len];
            x[b + i] = a + d, x[b + i + len] = a - d;
          }
    for (float f : x) amax = std::max(amax, std::fabs(f));
    scale[n] = amax / (127.0f * std::sqrt((float)hb));
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int l = n % 16;
    for (int i = 0; i < kp / 4; ++i) {
      uint32_t word = 0;
      for (int b = 0; b < 4; ++b) {
        const int code = std::clamp((int)std::lrint(x[4 * i + b] * iv), -127, 127);
        word |= (uint32_t)(uint8_t)(int8_t)code << (8 * b);
      }
      const int j = i % 16;  // (word j of its 64 values; packed: [lo0, lo1, hi0, hi1][8 words][8 lanes])
      const int o = order & 2 ? ((j / 8) * 2 + l / 8) * 64 + (j % 8) * 8 + l % 8 : j * 16 + l;
      q[((size_t)(n / 16) * nch + i / 16) * 256 + o] = word;
    }
  }
  if (order & 8) q = xw_wgl_w_host(q, N / 16, nch, xw_big().x * xw_big().nc);
  w = buf(q.size() * 4, q.data());
  c = buf(scale.size() * 4, scale.data());
}
void mm_enc_h8(const char* name, const gemm::F16In& a) {
  if (a.M % 128) throw std::logic_error(std::string(name) + ": H8 wide takes multiples of 128 rows");
  const int K = a.h8K, hb = h8_block(K), rows = std::min(kEncH8Rows, a.M);
  if ((size_t)rows * K > enc_h8_cap_) {
    if (enc_h8_aq_) clFinish(cl_.queue);  // (its last launch may still read it)
    enc_h8_cap_ = 0;
    free_buf(enc_h8_aq_);
    if (!enc_h8_asc_) enc_h8_asc_ = buf((size_t)kEncH8Rows * 4);
    enc_h8_aq_ = buf((size_t)rows * K);
    enc_h8_cap_ = (size_t)rows * K;
  }
  const EncH8Scope s(*this);
  for (int r0 = 0; r0 < a.n; r0 += kEncH8Rows) {
    int M = std::min(kEncH8Rows, a.M - r0), KK = K, a32 = 0;
    const int order = enc_h8_order(), pa = xw_pack_a(M, K) ? 1 : 0;
    cl_kernel k = kernel("h8", h8_grf() + "-DHB=" + std::to_string(hb) + " -DH8F=0 -DH8A_LD=" + std::to_string(a.lda) +
                                   " -DH8A_KV=" + std::to_string(a.K) + (pa ? " -DXW_PACKA_OUT" : "") +
                                   xw_wgla_defs(M, K), "h8r_act");
    set_args(k, 0, from(a.A, (size_t)r0 * a.lda * 4), h8_asc_, a32, h8_aq_, h8_asc_, M, KK);
    const size_t wg = 16 * (size_t)(K / hb);
    size_t g[1] = {wg * M}, l[1] = {wg};
    run(name, k, 1, g, l);
    const int pack = order | pa | (xw_wgl_a(M, K) > 1 ? 4 : 0);
    const cl_mem c = from(a.C, (size_t)r0 * a.ldc * 4);
    if (!xw_matmul(name, a.h8, a.h8c, M, a.N, K, c, a.ldc, a.c_off, a.acc ? 1 : 0, pack))
      throw std::logic_error(std::string(name) + ": the H8 wide tile does not take this product");
  }
}
