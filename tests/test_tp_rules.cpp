// The tensor split's rules by block kind (zero/mgpu/tp_rules.h), host only: each block kind names a tensor once, the
// lookups find Qwen's tensors where the if-chain of Engine::T split them, and nothing else is cut.
// Build: .\build.ps1 tests\test_tp_rules.cpp   Run: .\bin\test_tp_rules.exe   (prints ALL OK)
#include "../zero/mgpu/tp_rules.h"
#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  using tp_rules::Block;
  using tp_rules::Unit;
  // each block kind names a suffix at most once (find returns the first: a second would never be read)
  for (const tp_rules::Rule& a : tp_rules::kRules)
    for (const tp_rules::Rule& b : tp_rules::kRules)
      if (&a != &b) CHECK(!(a.block == b.block && std::string(a.suffix) == b.suffix));
  // Qwen's tensors as the if-chain cut them: axis and unit
  const tp_rules::Rule* r = tp_rules::find(Block::DeltaNet, "attn_qkv.weight");
  CHECK(r && !r->cols && r->unit == Unit::KQkv);
  r = tp_rules::find(Block::DeltaNet, "ssm_out.weight");
  CHECK(r && r->cols && r->unit == Unit::VHeads && r->per == tp_rules::Per::State);
  r = tp_rules::find(Block::DeltaNet, "ssm_a");
  CHECK(r && r->cols && !r->planned);
  r = tp_rules::find(Block::Attention, "attn_q.weight");
  CHECK(r && !r->cols && r->unit == Unit::QHeads);
  r = tp_rules::find(Block::Attention, "attn_output.weight");
  CHECK(r && r->cols && r->unit == Unit::QCols);
  r = tp_rules::find(Block::SharedExpert, "ffn_down_shexp.weight");
  CHECK(r && r->cols && r->unit == Unit::ShFfn);
  r = tp_rules::find(Block::DenseFfn, "ffn_gate.weight");
  CHECK(r && !r->cols && r->unit == Unit::Ffn);
  // Muse Glimmer's output gate of its own: rows by q-head, planned; not in Attention's rules (Qwen's gate is in q)
  r = tp_rules::find(Block::AttnGate, "attn_gate.weight");
  CHECK(r && !r->cols && r->unit == Unit::QHeads && r->per == tp_rules::Per::One && r->planned);
  CHECK(!tp_rules::find(Block::Attention, "attn_gate.weight"));
  // a tensor in another block kind's rules, or in none, is whole
  CHECK(!tp_rules::find(Block::Attention, "attn_qkv.weight"));
  CHECK(!tp_rules::find(Block::DeltaNet, "attn_q.weight"));
  CHECK(!tp_rules::find(Block::DenseFfn, "ffn_gate_exps.weight"));
  CHECK(!tp_rules::find(Block::Attention, "attn_norm.weight"));
  // the head blocks: every q-head once, powers of two at multiples of their length, the longest first; in a layer of
  // any kv count whole kv-heads or a part of one
  for (int nh = 1; nh <= 32; nh *= 2)
    for (int N = 1; N <= nh; ++N) {
      int at = 0, last = nh;
      for (int k = 0; k < N; ++k) {
        const tp_rules::Heads q = tp_rules::head_block(nh, N, k);
        const int len = q.end - q.begin;
        CHECK(q.begin == at && len >= 1 && !(len & (len - 1)) && q.begin % len == 0 && len <= last);
        at = q.end, last = len;
        for (int nkv = 1; nkv <= nh; nkv *= 2) {
          const tp_rules::Heads g = tp_rules::kv_block(q, nh, nkv);
          const int hpg = nh / nkv, kv = g.end - g.begin;
          CHECK(kv == (len >= hpg ? len / hpg : 1) && g.begin * hpg <= q.begin && g.end * hpg >= q.end);
        }
      }
      CHECK(at == nh);
    }
  CHECK(tp_rules::head_block(16, 3, 0).end == 8 && tp_rules::head_block(16, 3, 2).begin == 12);
  CHECK(tp_rules::head_block(12, 2, 0).end == 0 && tp_rules::head_block(4, 5, 0).end == 0);
  int n = 0;
  for (const tp_rules::Rule& x : tp_rules::kRules) n += x.block == Block::DeltaNet;
  CHECK(n == 8);
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
