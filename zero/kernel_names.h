// The names of the kernels a kernel file defines, in order: what follows "__kernel", any __attribute__((...)) and
// "void". KernelParts (clrt.h) builds a kernel from its file part and the ones before it by this list; a kernel missing
// from it is built with every part. Text in // comments does not count. No GPU: tests/test_kernel_names.cpp.
#pragma once
#include <cctype>
#include <string>
#include <vector>

inline std::vector<std::string> kernel_names(const std::string& src) {
  std::vector<std::string> names;
  const std::string key = "__kernel", attr = "__attribute__", ret = "void";
  auto word = [&](size_t i) { return i < src.size() && (isalnum((unsigned char)src[i]) || src[i] == '_'); };
  auto skip = [&](size_t& i) {
    while (i < src.size() && isspace((unsigned char)src[i])) ++i;
  };
  for (size_t p = src.find(key); p != std::string::npos; p = src.find(key, p + 1)) {
    size_t i = p + key.size();
    const size_t line = src.rfind('\n', p) + 1;  // (npos + 1 = 0: the first line)
    if (word(i) || (p && word(p - 1)) || src.substr(line, p - line).find("//") != std::string::npos) continue;
    skip(i);
    while (src.compare(i, attr.size(), attr) == 0) {
      i += attr.size();
      skip(i);
      int depth = 0;
      do {
        if (i >= src.size()) return names;
        depth += src[i] == '(' ? 1 : src[i] == ')' ? -1 : 0;
        ++i;
      } while (depth > 0);
      skip(i);
    }
    if (src.compare(i, ret.size(), ret) != 0 || word(i + ret.size())) continue;
    i += ret.size();
    skip(i);
    size_t b = i;
    while (word(b)) ++b;
    if (b > i) names.push_back(src.substr(i, b - i));
  }
  return names;
}
