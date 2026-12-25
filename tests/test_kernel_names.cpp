// kernel_names (zero/kernel_names.h): the forms a kernel is written in, and the files in zero/kernels, where every
// "__kernel" that starts a line must give a name. A kernel it misses still runs, but is built with every part of its
// set: the logits kernels took 12 file parts for one until 2026-12-26. No GPU needed; run in the repository's folder.
//   ./build.sh test_kernel_names && bin/test_kernel_names   (ALL OK)
#include "../zero/kernel_names.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

int main() {
  int bad = 0, files = 0, kernels = 0;
  auto is = [&](const char* what, const std::string& src, const std::vector<std::string>& want) {
    if (kernel_names(src) == want) return;
    ++bad;
    printf("WRONG: %s\n", what);
  };
  is("plain", "__kernel void a(int x) {}\n__kernel void b_2(", {"a", "b_2"});
  is("an attribute, a new line", "__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\nvoid lg(", {"lg"});
  is("two attributes", "__kernel __attribute__((a(1))) __attribute__((b(16)))\n  void c(", {"c"});
  is("comments and other words", "// __kernel void no(\nint my__kernel; __kernels void no2(\n__kernel int no3(", {});
  is("a file that ends early", "__kernel __attribute__((a(1)", {});
  is("empty", "", {});
  for (const auto& e : std::filesystem::recursive_directory_iterator("zero/kernels")) {
    if (e.path().extension() != ".cl") continue;
    std::ifstream f(e.path(), std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    const std::string src = s.str();
    size_t lines = src.compare(0, 8, "__kernel") == 0 ? 1 : 0;
    for (size_t p = src.find("\n__kernel"); p != std::string::npos; p = src.find("\n__kernel", p + 1)) ++lines;
    const std::vector<std::string> names = kernel_names(src);
    ++files, kernels += (int)names.size();
    if (names.size() < lines)
      ++bad, printf("WRONG: %s: %zu of %zu kernels\n", e.path().string().c_str(), names.size(), lines);
    if (e.path().filename() == "ops.cl")
      for (const char* k : {"lg_max", "lg_hist", "lg_compact"})
        if (std::find(names.begin(), names.end(), k) == names.end()) ++bad, printf("WRONG: ops.cl: no %s\n", k);
  }
  if (!files) ++bad, printf("WRONG: no zero/kernels here\n");
  printf("%d kernels in %d files, %s\n", kernels, files, bad ? "FAILED" : "ALL OK");
  return bad ? 1 : 0;
}
