// The tokens of the server's last prompts, so that a chat's next request encodes only what it adds.
//
// A request carries its whole chat again, and encoding it took as long as before also when every token was in the GPU's
// cache. Tokenizer::encode treats the text between two special tokens on its own, so two texts that agree up to the end
// of a special token have the same tokens up to there. One care: the special token found at a place is the longest one
// that matches, so the texts must agree for that many bytes more, or a longer one could match in the new text.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
#include "tokenizer.h"

class PromptTokens {
 public:
  explicit PromptTokens(const Tokenizer& t) : tok_(t) {}

  // tok.encode(text)'s tokens. at: where a special token of the text starts (0: none asked), before: how many tokens
  // stand before it, untouched when no special token starts there. Any thread may call it
  std::vector<int> encode(const std::string& text, size_t at = 0, size_t* before = nullptr) {
    Entry e;
    size_t from = 0, replace = SIZE_MAX;
    {
      std::lock_guard<std::mutex> g(mu_);
      for (size_t i = 0; i < last_.size(); ++i) {
        const Entry& o = last_[i];
        const size_t common = common_bytes(o.text, text);
        size_t n = 0;  // (its special tokens kept)
        while (n < o.spans.size() && o.spans[n].end + tok_.max_special_len() <= common) ++n;
        if (!n || o.spans[n - 1].end <= from) continue;
        from = o.spans[n - 1].end;
        e.ids.assign(o.ids.begin(), o.ids.begin() + (ptrdiff_t)o.spans[n - 1].tokens);
        e.spans.assign(o.spans.begin(), o.spans.begin() + (ptrdiff_t)n);
        replace = common >= o.text.size() / 2 ? i : SIZE_MAX;  // (the same chat, not only the same system prompt)
      }
    }
    reused_ = e.ids.size();
    tok_.encode_from(text, from, e.ids, &e.spans);
    if (at && before)
      for (const auto& s : e.spans)
        if (s.begin == at) *before = s.tokens - 1;
    std::vector<int> ids = e.ids;
    if (text.size() < kMinBytes) return ids;
    e.text = text;
    std::lock_guard<std::mutex> g(mu_);
    // (another thread may have changed the list since: then only a different entry goes, never a wrong answer)
    if (replace < last_.size()) last_.erase(last_.begin() + (ptrdiff_t)replace);
    else if (last_.size() >= kEntries) last_.erase(last_.begin());
    last_.push_back(std::move(e));  // (the most recent last)
    return ids;
  }
  size_t reused() const { return reused_; }  // (the last call's tokens taken over: for the test)

 private:
  struct Entry {
    std::string text;
    std::vector<int> ids;
    std::vector<Tokenizer::SpecialSpan> spans;
  };
  static constexpr size_t kEntries = 8;       // (chats remembered: about 1 MB each at 100,000 tokens)
  static constexpr size_t kMinBytes = 2048;   // (a shorter prompt encodes in well under a millisecond)
  static size_t common_bytes(const std::string& a, const std::string& b) {
    const size_t n = std::min(a.size(), b.size());
    return (size_t)(std::mismatch(a.begin(), a.begin() + (ptrdiff_t)n, b.begin()).first - a.begin());
  }
  const Tokenizer& tok_;
  std::mutex mu_;
  std::vector<Entry> last_;
  std::atomic<size_t> reused_{0};
};
