// A part of class Engine (zero/engine.h), included inside the class body: a prompt chunk's int8 activations with a
// scale for every 16 values (ARC_ACT16, 2026-12-25), where the rows have one for every 256 or every 32.
//
// Why: Nanbeige4.3 runs its 22 layers twice on int8 rows, and the rounding adds up. With a scale for every 16 values
// off H8 and one for every 256 in H8 (gate and up, ARC_H8_SB) its next-token KL is 0.0038 (code) and 0.0041 (prose) in
// one pass, 99.2 and 98.2 % the same top token (the f32 reference with these roundings, Q6_K, 2,048 positions).
// A second pass costs a whole product; finer scales cost a chunk's four sums of 16 products kept apart.
//
// The rows: ops.cl quant_store16 -DACT16 with act32 = 2, asc_ [K / 16][Mp]. The products: gemm.cl and gemm_w8x.cl
// -DACT32 -DACT16. A row's act32 says which scales it has (0 / 1 / 2: 256 / 32 / 16 values), so a caller that asks for
// 32 (the drafters, the output norm's slots) keeps them. 1-8 rows (the GEMVs) keep a scale for every 32.
//
// ARC_ACT16: 1 on, 0 off; unset, the model's mode (gemm::ModeForm::act16). Nanbeige4.3 with the int8 attention only.
bool act16_ = false;
bool act16_xmx_ok_ = true;  // (the 16-lane XMX tile gave DP4a's results on these rows: act16_check)

void act16_init() {  // (after h8_init, before build_kernels and the buffers)
  const int e = env01("ARC_ACT16");
  act16_ = e >= 0 ? e != 0 : mode_form().act16;
  if (!act16_) return;
  const char* no = hp.arch != "nanbeige"  ? "for Nanbeige4.3 only so far"
                   : hp.float_attn        ? "not with the float attention"
                   : q2mm_                ? "not with two int8 passes"
                   : npu_wanted()         ? "not with ARC_NPU"
                   : h8_ && !h8_float()   ? "not with ARC_H8_INT=1, which rotates the int8 rows"
                                          : nullptr;
  if (no) act16_ = false;
  if (opt.dry || !first_for_device("act16")) return;
  if (no) LOG_WRN("inferzero: ARC_ACT16: %s: ignored\n", no);
  else LOG_INF("inferzero: prompt chunks off H8 with a scale for every 16 activations (ARC_ACT16)\n");
}
// (the option of the kernels that quantize a prompt chunk's rows)
const char* act16_defs() const { return act16_ ? " -DACT16" : ""; }
// whether gemm.cl's product of such rows runs without XMX: 8 lanes have the wide tile for it (gemm_w8x), else DP4a
bool act16_dp4a(int act32) const { return act32 == 2 && (cl_.sg8 || !act16_xmx_ok_); }

// The 16-lane XMX tile on these rows against DP4a, bit for bit, for the model's layouts; one that differs or does not
// build leaves them all on DP4a (once per kind of GPU and set of layouts in a process, as w8x_init)
void act16_check() {
  act16_xmx_ok_ = true;
  if (!act16_ || !xmx_ || cl_.sg8 || opt.dry) return;
  const std::vector<int> layouts = tile_layouts();
  std::string key = cl_.device_id;
  for (int q : layouts) key += "|" + std::to_string(q);
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  if (const auto it = known.find(key); it != known.end()) {
    act16_xmx_ok_ = it->second;
    return;
  }
  zrt::LaunchReal real_;  // (run for real under runz --spill-dry: zero/clrt.h)
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  std::string bad;
  for (int q : layouts) {
    std::string why = "differs from DP4a";
    try {
      if (tile_same(q, 2, false)) continue;
    } catch (const zrt::GpuWaitError&) {
      throw;  // (a GPU that hangs: not a verdict on the tile)
    } catch (const std::exception& e) {
      why = e.what();
    }
    bad += " " + std::to_string(q) + " (" + why + ")";
  }
  if (!bad.empty())
    LOG_WRN("inferzero: the XMX prompt tile with a scale for every 16 activations (ARC_ACT16):%s: DP4a for these "
            "products (please report)\n", bad.c_str());
  known[key] = act16_xmx_ok_ = bad.empty();
}
