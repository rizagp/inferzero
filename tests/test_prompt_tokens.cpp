// CPU-only check of src/prompt_tokens.h: the tokens it gives equal a full encode of every prompt, over random chats
// that grow, branch, are cut and edited, with special tokens that are the start of longer ones.
//   test_prompt_tokens [model.gguf [text file]]   (the model's tokenizer too; the text: how long both ways take)
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>
#include "../src/prompt_tokens.h"

static int bad = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) ++bad, printf("FAILED: %s\n", what.c_str());
}

// chats of random turns: each request adds turns, or cuts, edits or branches an earlier one
static void run(const Tokenizer& tok, const std::vector<std::string>& marks, const char* name, int rounds) {
  std::mt19937 rnd(7);
  PromptTokens mem(tok);
  std::vector<std::string> chats(12);
  size_t kept = 0, all = 0;
  auto word = [&] {
    static const char* w[] = {"the ", "a",      " b",       "ab",           "\n", "\n\n", "  ", "x1",
                              "don't ", "\xC3\xA9", "\xE4\xB8\xAD", "<", "<|",   "|>", "ba"};
    return std::string(w[rnd() % (sizeof w / sizeof *w)]);
  };
  for (int r = 0; r < rounds; ++r) {
    std::string& c = chats[rnd() % chats.size()];
    const int act = rnd() % 10;
    if (act == 0) c = chats[rnd() % chats.size()];                           // (a branch of another chat)
    else if (act == 1 && !c.empty()) c.resize(rnd() % c.size());             // (cut anywhere, a character included)
    else if (act == 2 && !c.empty()) c[rnd() % c.size()] = "ab<|> \n"[rnd() % 7];  // (one byte edited)
    for (int t = 1 + rnd() % 4; t > 0; --t) {
      c += marks[rnd() % marks.size()];
      for (int k = rnd() % 300; k > 0; --k) c += word();
    }
    const std::vector<int> full = tok.encode(c, true);
    // (a special token's place: the tokens before it are encode()'s of the text before it)
    size_t at = 0, before = SIZE_MAX;
    for (size_t i = c.size() / 2; i < c.size() && !at; ++i)
      if (i && tok.special_len_at(c, i)) at = i;  // (inside a longer one: no count is given)
    const std::vector<int> got = mem.encode(c, at, &before);
    check(got == full, std::string(name) + ": round " + std::to_string(r) + " differs from the full encode");
    if (before != SIZE_MAX)
      check(before == tok.encode(c.substr(0, at), true).size(), std::string(name) + ": the tokens before the mark");
    kept += mem.reused(), all += full.size();
    if (c.size() > 60000) c.clear();
  }
  check(kept > all / 3, std::string(name) + ": hardly anything was taken over");
  printf("%s: %d prompts, %zu of %zu tokens taken over\n", name, rounds, kept, all);
}

int main(int argc, char** argv) {
  // every byte a token, a few merges, and special tokens of which one starts another
  std::vector<std::string> toks;
  std::vector<int64_t> types;
  auto add = [&](const std::string& s, int64_t t) { toks.push_back(s), types.push_back(t); };
  for (int b = 33; b < 127; ++b) add(std::string(1, (char)b), 1);
  for (int cp = 161; cp < 256 + 68; ++cp) {
    if (cp == 173) continue;
    std::string s;
    uni::utf8_append(s, (uint32_t)cp);
    add(s, 1);
  }
  for (const char* m : {"ab", "ba", "aba", "th", "the"}) add(m, 1);
  for (const char* s : {"<|a|>", "<|a|>b", "<|a|>ba<|", "<|end|>", "<x>"}) add(s, 3);
  const Tokenizer small(toks, types, {"a b", "b a", "ab a", "t h", "th e"}, false);
  run(small, {"<|a|>", "<|a|>b", "<|a|>ba<|", "<|end|>", "<x>"}, "small vocabulary", 3000);
  {  // several requests at once
    PromptTokens mem(small);
    std::vector<std::thread> th;
    std::atomic<int> wrong{0};
    for (int t = 0; t < 4; ++t)
      th.emplace_back([&, t] {
        std::string c = "<|a|>";
        for (int r = 0; r < 200; ++r) {
          for (int k = 0; k < 40; ++k) c += (k * 7 + r + t) % 3 ? "ab " : "the ";
          c += r % 2 ? "<|end|>" : "<x>";
          if (mem.encode(c) != small.encode(c, true)) ++wrong;
        }
      });
    for (auto& x : th) x.join();
    check(!wrong, "requests at once");
  }
  if (argc > 1) {
    const GgufFile f(argv[1]);
    const Tokenizer tok(f);
    std::vector<std::string> marks;
    for (size_t i = 0; i < tok.tokens.size() && marks.size() < 12; ++i)
      if (tok.is_special((int)i) && tok.tokens[i].size() > 3) marks.push_back(tok.tokens[i]);
    if (!marks.empty()) run(tok, marks, "the model's vocabulary", 400);
    if (!marks.empty() && argc > 2) {
      std::ifstream in(argv[2], std::ios::binary);
      // (a chat's turns: the text, the answer's opening; then the answer and one more question)
      std::string c = marks[0] + "user\n" + std::string(std::istreambuf_iterator<char>(in), {}) + marks[0] + "\n" +
                      marks[0] + "assistant\n";
      PromptTokens mem(tok);
      mem.encode(c);
      c += "It is a file." + marks[0] + "\n" + marks[0] + "user\nOne more question?" + marks[0] + "\n" + marks[0] +
           "assistant\n";
      auto ms = [](auto fn) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      };
      size_t n = 0;
      const double a = ms([&] { n = tok.encode(c, true).size(); });
      const double b = ms([&] { check(mem.encode(c).size() == n, "the timed prompt"); });
      check(mem.reused() + 60 > n, "the timed prompt: the first turn taken over");
      printf("a chat of %zu tokens and one more question: %.2f ms -> %.2f ms\n", n, a, b);
    }
  }
  printf(bad ? "%d FAILED\n" : "ALL OK\n", bad);
  return bad != 0;
}
