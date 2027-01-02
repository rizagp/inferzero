// DeepSeek-V4.1's Engram table in a GGUF of its own beside the model (GgufFile::find_table): found by its content,
// refused with one line that names the file to download when none or several fit. CPU only, on files it writes itself.
#include "../src/gguf.h"
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
template <typename T> static void put(std::string& s, T v) { s.append((const char*)&v, sizeof v); }
static void put_str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }

struct Out {
  std::string kv, ti, data;
  uint64_t nk = 0, nt = 0;
  void u32(const char* k, uint32_t v) { ++nk, put_str(kv, k), put<uint32_t>(kv, 4), put(kv, v); }
  void str(const char* k, const std::string& v) { ++nk, put_str(kv, k), put<uint32_t>(kv, 8), put_str(kv, v); }
  void ints(const char* k, std::initializer_list<int32_t> v) {
    ++nk, put_str(kv, k), put<uint32_t>(kv, 9), put<uint32_t>(kv, 5), put<uint64_t>(kv, v.size());
    for (int32_t x : v) put(kv, x);
  }
  void tensor(const char* n, uint64_t cols, uint64_t rows, float first) {
    ++nt, put_str(ti, n), put<uint32_t>(ti, 2), put(ti, cols), put(ti, rows), put<uint32_t>(ti, 0);
    put<uint64_t>(ti, data.size());
    for (uint64_t i = 0; i < cols * rows; ++i) put<float>(data, first + (float)i);
    data.resize((data.size() + 31) / 32 * 32);
  }
  void write(const fs::path& p, size_t cut = 0) {
    std::string s = "GGUF";
    put<uint32_t>(s, 3), put(s, nt), put(s, nk);
    s += kv + ti;
    s.resize((s.size() + 31) / 32 * 32);
    s += data;
    s.resize(s.size() - cut);
    std::ofstream(p, std::ios::binary) << s;
  }
};

// (hash columns of 5 and 7 rows, 8 values a row: a table of 12 rows)
static void model(const fs::path& p, bool whole, const char* base = "M-V2", uint32_t others = 1) {
  Out o;
  o.str("general.architecture", "deepseek41"), o.str("general.basename", base);
  o.ints("deepseek41.ple.head_offsets", {0, 5}), o.ints("deepseek41.ple.head_vocab_sizes", {5, 7});
  o.u32("deepseek41.embedding_length_per_layer_input", 8), o.u32("split.tensors.count", others);
  o.tensor("output_norm.weight", 8, 1, 1.0f);
  if (whole) o.tensor(GgufFile::kTable, 8, 12, 500.0f);
  o.write(p);
}
static void table(const fs::path& p, const char* name, uint64_t cols, uint64_t rows, uint32_t all, float first,
                  size_t cut = 0, uint32_t parts = 6) {
  Out o;
  o.str("general.name", name), o.u32("split.no", parts - 1), o.u32("split.count", parts);
  o.u32("split.tensors.count", all);
  o.tensor(GgufFile::kTable, cols, rows, first);
  o.write(p, cut);
}

// (the 1017 layout: a model in 3 parts of 3 tensors, part 3 the table alone, not written here; skip: a part left out)
static std::string split_model(const fs::path& in, const char* base, int skip = 0, uint32_t all = 3) {
  const std::string stem = (in / base).string() + "-IQ2_XXS";
  Out a, b;
  a.str("general.architecture", "deepseek41"), a.str("general.basename", base);
  a.ints("deepseek41.ple.head_offsets", {0, 5}), a.ints("deepseek41.ple.head_vocab_sizes", {5, 7});
  a.u32("deepseek41.embedding_length_per_layer_input", 8);
  a.u32("split.no", 0), a.u32("split.count", 3), a.u32("split.tensors.count", all);
  a.tensor("output_norm.weight", 8, 1, 1.0f), a.write(stem + "-00001-of-00003.gguf");
  b.u32("split.no", 1), b.u32("split.count", 3), b.u32("split.tensors.count", all);
  b.tensor("token_embd.weight", 8, 2, 1.0f);
  if (skip != 2) b.write(stem + "-00002-of-00003.gguf");
  return stem + "-00001-of-00003.gguf";
}

static int g_bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("  FAILED: %s\n", what), ++g_bad;
}
static bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

static std::string refused(const std::string& p) {  // (the line a file is refused with, empty: it opens)
  try {
    const GgufFile g(p);
    return "";
  } catch (const std::exception& e) {
    return e.what();
  }
}
static float first_of(const std::string& p) { return ((const float*)GgufFile(p).get(GgufFile::kTable).data)[0]; }

// Qwen4-35B-A3B GSQ-RCO (ISTA-DASLab): part 2 of 2 is the PLE table alone, named *-ngram-Q8_0.gguf (no -00002-of-)
static void test_qwen4(const fs::path& dir) {
  const fs::path in = dir / "Qwen4";
  fs::create_directories(in);
  const std::string stem = (in / "Q-35B-A3B-GSQ-RCO-IQ3_XXS").string();
  Out a;
  a.str("general.architecture", "qwen4exp"), a.str("general.basename", "Q-35B-A3B");
  a.ints("qwen4exp.ple.head_offsets", {0, 5}), a.ints("qwen4exp.ple.head_vocab_sizes", {5, 7});
  a.u32("qwen4exp.embedding_length_per_layer_input", 8);
  a.u32("split.no", 0), a.u32("split.count", 2), a.u32("split.tensors.count", 3);
  a.tensor("output_norm.weight", 8, 1, 1.0f), a.tensor("token_embd.weight", 8, 2, 1.0f);
  a.write(stem + "-00001-of-00002.gguf");
  const std::string m = stem + "-00001-of-00002.gguf";
  const fs::path t = in / "Q-35B-A3B-ngram-Q8_0.gguf";
  {
    const GgufFile g(m);
    check(!g.find(GgufFile::kTable) && has(g.table_missing, "*-ngram-*.gguf") &&
              has(g.table_missing, "Q-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"),
          "qwen4, no table: both ways named");
  }
  {
    Out o;  // (the published ngram sidecar has no general.name key, only the split keys and the table)
    o.u32("split.no", 1), o.u32("split.count", 2), o.u32("split.tensors.count", 3);
    o.tensor(GgufFile::kTable, 8, 12, 400.0f);
    o.write(t);
  }
  {
    const GgufFile g(m);
    check(g.table_missing.empty() && g.table_doubt.empty() && fs::equivalent(g.table_path(), t), "qwen4: ngram found");
    check(g.tensors.size() == 3 && g.find(GgufFile::kTable) &&
              ((const float*)g.get(GgufFile::kTable).data)[0] == 400.0f,
          "qwen4: the table's rows");
    check(GgufFile::is_table(t.string()) && !GgufFile::is_table(m), "qwen4: the ngram file is no model");
  }
  fs::remove(t);
}

// The 1017 files: the table is the model's last part, published under a name of its own
static void test_1017(const fs::path& dir) {
  const fs::path in = dir / "V3" / "IQ2_XXS";
  fs::create_directories(in);
  const std::string m = split_model(in, "M-V3"), p3 = (in / "M-V3-IQ2_XXS-00003-of-00003.gguf").string();
  const fs::path t = in / "M-Engram-IQ4_NL.gguf", o = in / "M-V4-Engram-IQ4_NL.gguf";
  const fs::path up = in.parent_path() / t.filename();
  {
    const GgufFile g(m);
    check(!g.find(GgufFile::kTable) && has(g.table_missing, "*-Engram-*.gguf") &&
              has(g.table_missing, "M-V3-IQ2_XXS-00003-of-00003.gguf"), "1017, no table: both ways named");
  }
  table(t, "M-V3 Engram tables", 8, 12, 3, 100.0f, 0, 3);
  {
    const GgufFile g(m);
    check(g.table_missing.empty() && g.table_doubt.empty() && fs::equivalent(g.table_path(), t), "1017: found");
    check(g.part_paths().size() == 1 && g.tensors.size() == 3 && g.find("token_embd.weight"), "1017: its other parts");
  }
  table(o, "M-V4 Engram tables", 8, 12, 3, 300.0f, 0, 3);
  check(fs::equivalent(GgufFile(m).table_path(), t), "1017, both versions' tables: its own");
  fs::rename(t, up);
  check(fs::equivalent(GgufFile(m).table_path(), up), "1017: its own above, before another version's beside it");
  fs::rename(up, t.string() + ".away");
  check(has(GgufFile(m).table_missing, "calls itself \"M-V4 Engram tables\", the model is M-V3"),
        "1017: another version's table alone is not taken");
  fs::rename(t.string() + ".away", t), fs::remove(o);
  fs::create_hard_link(t, p3);  // (the way round it that users took: the table linked as the last part)
  {
    const GgufFile g(m);
    check(g.table_path().empty() && g.table_missing.empty() && g.part_paths().size() == 2 && g.tensors.size() == 3,
          "1017, linked: in the model, the file beside it not looked at");
    check(GgufFile::is_table(t.string()), "1017, linked: the file beside it is still no model");
  }
  fs::remove(t);
  check(refused(m).empty() && first_of(m) == 100.0f, "1017, linked alone");
  fs::remove(p3);
  table(t, "M-V3 Engram tables", 8, 12, 4, 0.0f, 0, 3);
  check(has(GgufFile(m).table_missing, "not part 3 of a model of 3 parts and 3 tensors"), "1017: another count");
  table(t, "M-V3 Engram tables", 8, 12, 3, 0.0f);
  check(has(GgufFile(m).table_missing, "not part 3 of a model of 3 parts and 3 tensors"), "1017: another part");
  fs::remove(t);
  // the table one folder above: only one that names the model
  table(up, "M-V4 Engram tables", 8, 12, 3, 0.0f, 0, 3);
  check(has(GgufFile(m).table_missing, "calls itself \"M-V4 Engram tables\""), "above: another version's not taken");
  table(up, "M-V3 Engram tables", 8, 12, 3, 700.0f, 0, 3);
  check(fs::equivalent(GgufFile(m).table_path(), up) && first_of(m) == 700.0f, "above: found");
  const fs::path was = fs::current_path();
  fs::current_path(in);
  check(first_of(fs::path(m).filename().string()) == 700.0f, "above: from a name without a folder");
  fs::current_path(was);
  table(t, "M-V3 Engram tables", 8, 12, 3, 100.0f, 0, 3);
  check(first_of(m) == 100.0f, "above: the model's own folder first");
  // what stays refused: a part in the middle, a last part that holds more than the table, a damaged one
  fs::remove(in / "M-V3-IQ2_XXS-00002-of-00003.gguf");
  check(has(refused(m), "part 2 of 3"), "a middle part missing: refused");
  split_model(in, "M-V3", 0, 5);
  check(has(refused(m), "part 3 of 3"), "the last part missing, more than a table in it: refused");
  split_model(in, "M-V3");
  std::ofstream(p3, std::ios::binary) << "GGUF";
  check(has(refused(m), "part 3 of 3"), "the last part damaged: refused, although the table is there");
  fs::remove(p3);
}

int main() try {
  const fs::path dir = fs::temp_directory_path() / "inferzero-engram-table";
  fs::remove_all(dir), fs::create_directories(dir);
  const std::string m = (dir / "M-V2-IQ2_XXS.gguf").string();
  const fs::path t1 = dir / "M-V2-Engram-IQ4_NL.gguf", t2 = dir / "M-V1-Engram-IQ4_NL.gguf";
  model(m, false);
  {
    const GgufFile g(m);
    check(!g.find(GgufFile::kTable) && has(g.table_missing, "M-V2-Engram-*.gguf"),
          "none: the file to download is named");
    std::string e;
    try { g.get(GgufFile::kTable); } catch (const std::exception& x) { e = x.what(); }
    check(e == g.table_missing, "none: get() gives the same line");
  }
  table(t1, "M-V2 Engram tables", 8, 12, 2, 100.0f);
  {
    const GgufFile g(m);
    const GgufTensor& t = g.get(GgufFile::kTable);
    std::string file;
    uint64_t off = 0;
    check(g.table_missing.empty() && g.table_doubt.empty() && fs::equivalent(g.table_path(), t1), "one: found");
    check(((const float*)t.data)[95] == 195.0f && t.dims[1] == 12, "one: its rows");
    check(g.maps(t.data, t.nbytes) && g.locate(t.data, t.nbytes, file, off) && fs::equivalent(file, t1),
          "one: the file and offset of its rows");
    check(g.part_paths().empty() && g.tensors.size() == 2, "one: listed once, no part of the model");
  }
  check(GgufFile::is_table(t1.string()) && !GgufFile::is_table(m), "a table is no model, a model is no table");
  {
    const std::string w = (dir / "M-V2-Engram-Q2_K.gguf").string();  // (a whole model with Engram in its name)
    model(w, true);
    {
      const GgufFile g(w), h(m);
      check(g.table_path().empty() && ((const float*)g.get(GgufFile::kTable).data)[0] == 500.0f,
            "a whole model keeps its own");
      check(!GgufFile::is_table(w) && fs::equivalent(h.table_path(), t1), "a whole model is not taken for a table");
    }
    model(w, false);  // (and one without its table, which must not look into itself for ever)
    check(!GgufFile(w).table_path().empty(), "a model with Engram in its name finds the table");
    fs::remove(w);
  }
  table(t2, "M-V1 Engram tables", 8, 12, 2, 300.0f);
  check(fs::equivalent(GgufFile(m).table_path(), t1), "two versions: the one that names the model");
  {
    const std::string o = (dir / "other.gguf").string();
    model(o, false, "N");
    const GgufFile g(o);
    check(g.table_path().empty() && has(g.table_missing, "several") && has(g.table_missing, "M-V1-Engram-IQ4_NL.gguf"),
          "several: refused, all named");
    fs::remove(t2);
    check(has(GgufFile(o).table_doubt, "M-V2 Engram tables"), "one of another name: taken, and said");
  }
  table(t1, "M-V2 Engram tables", 8, 11, 2, 0.0f);
  check(has(GgufFile(m).table_missing, "another shape"), "too few rows");
  table(t1, "M-V2 Engram tables", 8, 12, 9, 0.0f);
  check(has(GgufFile(m).table_missing, "a model of 8 tensors, this one has 1"), "another model's count");
  table(t1, "M-V2 Engram tables", 8, 12, 2, 0.0f, 64);
  check(has(GgufFile(m).table_missing, "not downloaded whole"), "a file cut short");
  // (the 1214 layout with the table one folder above)
  fs::remove(t1), fs::create_directories(dir / "IQ2_XXS");
  const std::string d = (dir / "IQ2_XXS" / "M-V2-IQ2_XXS.gguf").string();
  model(d, false), table(t1, "M-V2 Engram tables", 8, 12, 2, 100.0f);
  check(fs::equivalent(GgufFile(d).table_path(), t1), "1214, above: found");
  test_1017(dir);
  test_qwen4(dir);
  fs::remove_all(dir);
  puts(g_bad ? "test_engram_table: FAILED" : "test_engram_table: ALL OK");
  return g_bad ? 1 : 0;
} catch (const std::exception& e) {
  printf("test_engram_table: FAILED: %s\n", e.what());
  return 1;
}
