// The float attention over two key sets, its plain part: a query reads the last `window` keys, from this pass's rows
// and a ring of the rows before them, and then rows of a second set chosen for it (kernels/ops_attn_g.cl -DFA_SETS; the
// Engine side: zero/gemm/strategies/attn_float_sets.h). DeepSeek-V4.1 runs it. The forms and their sizes, as
// float_attn.h has them for one cache; the choices of one Shared launch do not change its bits.
#pragma once
#include "float_attn.h"

namespace gemm {

// a: window and cap both the ring's rows; keys: the longest list of the launch's rows, both sets together
inline FloatLaunch plan_float_attn_sets(const FloatAttn& a, int n, const FloatAttnEnv& env) {
  auto opt = [](const char* k, int v) { return " -D" + std::string(k) + "=" + std::to_string(v); };
  const int hd = a.hd, hpg = a.hpg();
  FloatLaunch l;
  // FS sub-groups a work-group; each lane holds `dims` output values of each of its q heads, at most 64 floats, so a kv
  // head with many q heads goes to several work-groups (512 values, 64 q heads: 8 sub-groups, 16 heads)
  const int fs = env.fs ? env.fs : hd >= 512 ? 8 : hd >= 256 ? 4 : 2, dims = hd / fs / 16;
  if (hd % (fs * 16) || (dims != 4 && dims != 8 && dims != 16)) return l;  // (Plain: no form for this head size)
  const int hl = env.hl > 0 && hpg % env.hl == 0 ? std::min(env.hl, hpg) : float_gq(hpg, 64 / dims);
  l.form = FloatForm::Shared;
  l.defs = "-cl-intel-256-GRF-per-thread -DFA_SETS -DFA_GH" + opt("HD", hd) + opt("HPG", hpg) + opt("FS", fs) +
           opt("GR", 1) + (hl < hpg ? opt("HL", hl) : "") + opt("KB", 1) + (a.kf16 ? " -DK_F16" : "");
  l.gws[0] = l.lws[0] = (size_t)16 * fs;
  l.gws[1] = (size_t)a.nkv * (hpg / hl), l.gws[2] = (size_t)n;
  l.lws[1] = l.lws[2] = 1;
  return l;
}

}  // namespace gemm
