// The three modes of every model (docs/design-three-modes.md): 0 fast, 1 precise, 2 balanced (the default);
// --mode, ARC_FN_PRECISE. One table, a model's kind and a mode -> the form that runs: the K/V cache, the int8
// passes and the experts' weights. The engine and its plans read the form, not the model. A mode that a model has no
// form of its own for names the one it runs instead (ModeForm::runs), and the load says so.
// The accuracy classes (accuracy.h) stay the floor under modes 1 and 2: a form asks for more passes than a model's
// class, never for fewer. Mode 0 may go below a class only by a row here with its KL in the design's ledger; none does.
// A plain header without the runtime, so tests/test_modes.cpp holds it to the rules it replaced.
#pragma once

namespace gemm {

enum class ModeKind : int {
  Qwen4,      // Qwen4-35B-A3B
  FlashNext,  // Qwen3.8 Flash Next
  NemoChonk,  // residual streams with small matrices
  NemotronH,  // one mixer a layer
  Other,      // one form for every mode so far
};
struct ModeModel {
  bool hc = false;         // Flash Next's blocks, Qwen4's too ...
  bool qwen4 = false;      // ... at Qwen4's shapes
  bool hc_lin = false;     // NemoChonk
  bool one_mixer = false;  // Nemotron-H
};
inline ModeKind mode_kind(const ModeModel& m) {
  return m.one_mixer ? ModeKind::NemotronH
         : m.hc      ? (m.qwen4 ? ModeKind::Qwen4 : ModeKind::FlashNext)
         : m.hc_lin  ? ModeKind::NemoChonk
                     : ModeKind::Other;
}

enum class KvForm : int {
  Own,         // the model's own rows: int8 with one scale a row, Gemma 4's rings, or a float attention's
  Int8Blocks,  // int8, four scale blocks a row (one where the rows are rotated, Engine::kv8r), and the last 128
               // tokens in f16 as well
  F16,         // f16 rows and float scores
};
struct ModeForm {
  int runs;        // the mode whose form this is
  KvForm kv;
  bool two_pass;   // every product twice, the second on what int8 rounded off; the small rows as the file has them
  bool one_scale;  // the prompt's experts with one weight scale a column, where the GPU kind's defaults have it
};

inline ModeForm mode_form(ModeKind k, int mode) {
  constexpr ModeForm kQwen4[3] = {
      {0, KvForm::Own, false, true}, {1, KvForm::F16, true, true}, {2, KvForm::Int8Blocks, true, true}};
  // (not one_scale: its experts are padded to 768 rows, which that tile does not take)
  constexpr ModeForm kFlashNext[3] = {
      {0, KvForm::Own, false, false}, {1, KvForm::F16, true, false}, {2, KvForm::Int8Blocks, true, false}};
  constexpr ModeForm kNemoChonk[3] = {
      {0, KvForm::Own, false, false}, {2, KvForm::F16, true, false}, {2, KvForm::F16, true, false}};
  // (Nemotron-H: one pass gave KL 0.0405 on 480 tokens of code, 92.2 % the same top token; mode 0's candidate)
  constexpr ModeForm kNemotronH = {2, KvForm::Own, true, false};
  constexpr ModeForm kOther = {2, KvForm::Own, false, false};
  const int i = mode < 0 || mode > 2 ? 2 : mode;
  switch (k) {
    case ModeKind::Qwen4: return kQwen4[i];
    case ModeKind::FlashNext: return kFlashNext[i];
    case ModeKind::NemoChonk: return kNemoChonk[i];
    case ModeKind::NemotronH: return kNemotronH;
    default: return kOther;
  }
}
// The mode a model runs when none is asked for: 2, but on Flash Next, whose int8 cache's KL has not been measured on
// the real model: 1, and 2 with ARC_FN_QWEN4=1 (qwen4_forms)
inline int mode_default(ModeKind k, bool qwen4_forms) {
  return k == ModeKind::FlashNext && !qwen4_forms ? 1 : 2;
}

// ARC_KV_FORM (KL-checked): another K/V cache in place of a mode's, to try: k<bits>v<bits> of 8 or 4, with r the rows
// rotated per head before they are rounded (q and K after RoPE, V's undone after the attention). k8v8 is one scale a
// row, or a mode's blocks; k8v8r Qwen4's balanced cache on the A- and B-series
struct KvTry {
  bool set = false;
  bool k4 = false, v4 = false, rot = false;
};
// (false: not a form's name; t is left unset)
inline bool kv_try_parse(const char* s, KvTry& t) {
  t = KvTry();
  if (!s || !*s) return true;
  const auto bits = [&](char lo, char up, bool& four) {
    if ((*s != lo && *s != up) || (s[1] != '4' && s[1] != '8')) return false;
    four = s[1] == '4';
    s += 2;
    return true;
  };
  KvTry r;
  if (!bits('k', 'K', r.k4) || !bits('v', 'V', r.v4)) return false;
  if (*s == 'r' || *s == 'R') r.rot = true, ++s;
  if (*s) return false;
  r.set = true;
  t = r;
  return true;
}
// a mode's form with such a cache: the passes and the experts stay the mode's; an f16 cache gives way to the model's
// integer one, so mode 1 with a form of ARC_KV_FORM is mode 2 with it wherever the two differ in the cache alone
inline ModeForm with_kv_try(ModeKind k, ModeForm f) {
  if (f.kv == KvForm::F16)
    f.kv = k == ModeKind::Qwen4 || k == ModeKind::FlashNext ? KvForm::Int8Blocks : KvForm::Own;
  return f;
}

}  // namespace gemm
