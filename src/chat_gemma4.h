// Gemma 4's chat format, written out from the template in Google's QAT files (tokenizer.chat_template, 18,683 bytes,
// "Google Gemma 4 Canonical Chat Template" of 2026-07-09), and model output parsed back into OpenAI-style reasoning /
// content / tool calls. tests/test_gemma4_chat.cpp compares render() with the files' own templates.
//
// The format: <bos>, turns <|turn>system / user / model NEWLINE text <turn|> NEWLINE; <|think|> at the head of the
// system turn turns the reasoning on, the tools follow the system text as <|tool>declaration:..<tool|>. The model's
// turn: <|channel>thought NEWLINE reasoning <channel|>, the answer, <|tool_call>call:NAME{key:value,..}<tool_call|>;
// the results stand in the same turn, <|tool_response>response:NAME{value:..}<tool_response|>, and the model goes on.
// Strings are written between <|"|> tokens, an object's keys bare, both unescaped. All markers are single tokens; a
// user's or a tool's text cannot write one (chatinput::defuse_contents).
#pragma once
#include "chat.h"
#include "chat_inkling.h"
#include "json.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gemma4 {

inline constexpr const char* kQ = "<|\"|>";
inline constexpr const char* kTurn = "<|turn>";
inline constexpr const char* kTurnEnd = "<turn|>";
inline constexpr const char* kChannel = "<|channel>";
inline constexpr const char* kChannelEnd = "<channel|>";
inline constexpr const char* kThought = "<|channel>thought\n";
inline constexpr const char* kCall = "<|tool_call>";
inline constexpr const char* kCallEnd = "<tool_call|>";
inline constexpr const char* kResponse = "<|tool_response>";
inline constexpr const char* kImageToken = "<|image|>";
inline constexpr const char* kAudioToken = "<|audio|>";

struct Options {
  bool thinking = true;
  // the reasoning of earlier turns' tool rounds stays (the template's preserve_thinking). Without it a tool round's
  // reasoning leaves the prompt with the next user message, and everything after it, the tools' results, is
  // processed again
  bool keep_reasoning = true;
  // with thinking off the prompt closes an empty reasoning (the 12B's, 26B's and 31B's template; not the E4B's)
  bool empty_thought = true;
  std::string bos = "<bos>";
};

// ---- the prompt

inline std::string lower(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
  return s;
}
inline std::string upper(std::string s) {
  for (char& c : s)
    if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
  return s;
}
// Jinja's dictsort: by the key, upper and lower case alike (minja's, in the tests, puts capitals first)
inline std::vector<const std::pair<std::string, Json>*> sorted(const Json& o) {
  std::vector<const std::pair<std::string, Json>*> e;
  for (const auto& kv : o.entries()) e.push_back(&kv);
  std::stable_sort(e.begin(), e.end(), [](auto* a, auto* b) { return lower(a->first) < lower(b->first); });
  return e;
}
inline std::string quote(const std::string& s) { return kQ + s + kQ; }

// a value in the call syntax; keys: an object's keys between <|"|> too (a tool's declaration; not calls and results)
inline std::string value(const Json& v, bool keys) {
  if (v.is_string()) return quote(v.as_string());
  std::string out;
  if (v.is_object()) {
    for (const auto* kv : sorted(v))
      out += (out.empty() ? "" : ",") + (keys ? quote(kv->first) : kv->first) + ":" + value(kv->second, keys);
    return "{" + out + "}";
  }
  if (v.is_array()) {
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + value(v[i], keys);
    return "[" + out + "]";
  }
  return v.dump();  // (null, true, false, a number)
}
// a schema's "type" in capitals; a list of types as Python writes one
inline std::string type_name(const Json& t) {
  if (!t.is_array()) return upper(t.str());
  std::string s = "[";
  for (size_t i = 0; i < t.size(); ++i) s += (i ? ", '" : "'") + upper(t[i].str()) + "'";
  return s + "]";
}
inline std::string names(const Json& list) {
  std::string s;
  for (const Json& r : list.items()) s += (s.empty() ? "" : ",") + quote(r.str());
  return "[" + s + "]";
}

// a schema's properties: name:{description:..,enum:..,items:{..},nullable:true,properties:{..},required:[..],type:..}
inline std::string properties(const Json& props, bool skip_standard = false) {
  std::string out;
  for (const auto* kv : sorted(props)) {
    const std::string& key = kv->first;
    const Json& p = kv->second;
    if (skip_standard && (key == "description" || key == "type" || key == "properties" || key == "required" ||
                          key == "nullable"))
      continue;
    std::string b;
    const auto add = [&](const std::string& s) { b += (b.empty() ? "" : ",") + s; };
    const std::string ty = type_name(p["type"]);
    if (inkling::truthy(p["description"])) add("description:" + quote(p["description"].str()));
    if (ty == "STRING" && inkling::truthy(p["enum"])) add("enum:" + value(p["enum"], true));
    if (ty == "ARRAY" && p["items"].is_object() && p["items"].size()) {
      std::string it;
      for (const auto* ikv : sorted(p["items"])) {
        const std::string& k = ikv->first;
        const Json& v = ikv->second;
        if (v.is_null()) continue;
        it += (it.empty() ? "" : ",") + k + ":";
        if (k == "properties") it += "{" + (v.is_object() ? properties(v) : std::string()) + "}";
        else if (k == "required") it += names(v);
        else if (k == "type" && v.is_string()) it += quote(upper(v.as_string()));
        else if (k == "type") {
          Json up = Json::array();
          for (const Json& t : v.items()) up.push(Json(upper(t.str())));
          it += value(up, true);
        } else it += value(v, true);
      }
      add("items:{" + it + "}");
    }
    if (inkling::truthy(p["nullable"])) add("nullable:true");
    if (ty == "OBJECT") {
      add("properties:{" + (p["properties"].is_object() ? properties(p["properties"]) : properties(p, true)) + "}");
      if (inkling::truthy(p["required"])) add("required:" + names(p["required"]));
    }
    add("type:" + quote(ty));
    out += (out.empty() ? "" : ",") + key + ":{" + b + "}";
  }
  return out;
}

inline std::string declaration(const Json& tool) {
  const Json& f = tool["function"].is_object() ? tool["function"] : tool;
  std::string s = "declaration:" + f["name"].str() + "{description:" + quote(f["description"].str());
  const Json& p = f["parameters"];
  if (inkling::truthy(p)) {
    s += ",parameters:{";
    if (inkling::truthy(p["properties"])) s += "properties:{" + properties(p["properties"]) + "},";
    if (inkling::truthy(p["required"])) s += "required:" + names(p["required"]) + ",";
    // (the template closes the parameters' brace only beside a type: written always here, "object" when none is named)
    s += "type:" + quote(inkling::truthy(p["type"]) ? type_name(p["type"]) : "OBJECT") + "}";
  }
  return s + "}";
}

// the text without reasoning blocks (a client that sends the model's raw output back)
inline std::string strip_thinking(const std::string& s) {
  std::string out;
  for (size_t i = 0; i <= s.size();) {
    size_t e = s.find(kChannelEnd, i);
    const std::string part = s.substr(i, e == std::string::npos ? std::string::npos : e - i);
    out += part.substr(0, part.find(kChannel));
    if (e == std::string::npos) break;
    i = e + strlen(kChannelEnd);
  }
  return chat::trim(out);
}

inline std::string media_token(const Json& part) {
  const std::string t = part["type"].str();
  return t == "image" || t == "image_url" ? kImageToken : t == "audio" || t == "input_audio" ? kAudioToken : "";
}
inline std::string content(const Json& c, bool model) {
  const auto text = [&](const std::string& s) { return model ? strip_thinking(s) : chat::trim(s); };
  if (c.is_string()) return text(c.as_string());
  std::string out;
  for (const Json& p : c.items())
    out += p.is_string() ? text(p.as_string()) : p["type"].str() == "text" ? text(p["text"].str()) : media_token(p);
  return out;
}

inline std::string response(const std::string& name, const Json& body) {
  std::string s = kResponse + ("response:" + name);
  const char* end = "<tool_response|>";
  if (body.is_object()) return s + value(body, false) + end;
  if (!body.is_array()) return s + "{value:" + value(body, false) + "}" + end;
  std::string text, media;  // (parts: their texts are the value, pictures and clips follow the block)
  for (const Json& p : body.items()) {
    if (p.is_string()) text += p.as_string();
    else if (p["type"].str() == "text") text += p["text"].str();
    else media += media_token(p);
  }
  return s + "{value:" + quote(text) + "}" + end + media;
}

// The prompt for messages / tools in OpenAI form
inline std::string render(const Json& messages, const Json& tools, const Options& o) {
  const size_t n = messages.size();
  const auto role = [&](size_t i) { return messages[i]["role"].str(); };
  const auto is_tool = [&](size_t i) { return role(i) == "tool" || role(i) == "function"; };
  const bool sys = n && (role(0) == "system" || role(0) == "developer"), has_tools = tools.is_array() && tools.size();
  std::string out = o.bos;
  if (o.thinking || has_tools || sys) {
    out += std::string(kTurn) + "system\n" + (o.thinking ? "<|think|>\n" : "");
    if (sys) {
      const Json& c = messages[0]["content"];
      if (c.is_array())
        for (const Json& p : c.items()) out += chat::trim(p.is_string() ? p.as_string() : p["text"].str()) + " ";
      else out += content(c, false);
    }
    if (has_tools)
      for (const Json& t : tools.items()) out += "<|tool>" + declaration(t) + "<tool|>";
    out += std::string(kTurnEnd) + "\n";
  }
  size_t last_user = n;  // (none: every reasoning belongs to the turn that goes on)
  for (size_t i = sys; i < n; ++i)
    if (role(i) == "user") last_user = i;
  bool after_model = false;           // (the message before, tools' results apart, was the model's)
  bool calls = false, answered = false;  // of the last message: it calls tools, results followed
  for (size_t i = sys; i < n; ++i) {
    if (is_tool(i)) continue;  // (written with the calls they answer)
    const Json& m = messages[i];
    const bool model = role(i) == "assistant";
    if (!model || !after_model) out += kTurn + (model ? std::string("model") : role(i)) + "\n";
    const Json& tc = m["tool_calls"];
    calls = tc.is_array() && tc.size();
    answered = false;
    const Json& r = inkling::truthy(m["reasoning"]) ? m["reasoning"] : m["reasoning_content"];
    if (inkling::truthy(r) && (last_user == n || i > last_user || (o.keep_reasoning && calls)))
      out += kThought + chat::rstrip_nl(chat::content_text(r)) + "\n" + kChannelEnd;
    if (calls) {
      for (const Json& c : tc.items()) {
        const Json& f = c["function"].is_object() ? c["function"] : c;
        out += kCall + ("call:" + f["name"].str()) + value(chat::arguments_object(c), false) + kCallEnd;
      }
      for (size_t k = i + 1; k < n && is_tool(k); ++k) {
        const Json& t = messages[k];
        std::string name = t["name"].str("unknown");
        for (const Json& c : tc.items())
          if (c["id"].str() == t["tool_call_id"].str())
            name = (c["function"].is_object() ? c["function"] : c)["name"].str();
        out += response(name, t["content"]);
        answered = true;
      }
    }
    const std::string text = content(m["content"], model);
    out += text;
    size_t next = i + 1;
    while (next < n && is_tool(next)) ++next;
    if (calls && !answered) out += kResponse;  // (a call without its result: the model stopped for it)
    else if (!(model && next < n && role(next) == "assistant") && !(answered && text.empty() && next == n))
      out += std::string(kTurnEnd) + "\n";
    after_model = model;
  }
  if (!calls) {
    out += std::string(kTurn) + "model\n";
    if (!o.thinking && o.empty_thought) out += std::string(kThought) + kChannelEnd;
  } else if (answered && o.thinking) {
    out += kThought;  // (the turn goes on after the results, its reasoning opened)
  }
  return out;
}

// ---- model output

// A call's arguments, {key:value,..} with <|"|> strings and bare keys, turned into JSON as they are written: run()
// takes the text so far and goes on where the last call stopped, so out only grows. What cannot be told yet (a key, a
// number or a word that may go on, a marker's first signs) waits; tail() writes it as it stands, for a schema check of
// the unfinished text. Forgiving where the model is not exact: Python's None / True / False, bare words as strings, a
// comma or a bracket left out; odd says so. No recursion, so no nesting overflows a stack.
struct ArgsJson {
  std::string out;
  size_t i = 0;       // read up to here
  bool done = false;  // the first object is closed
  bool odd = false;   // not the call syntax as the template writes it

  void run(const std::string& s, bool final) {
    while (!done) {
      if (in_str_) {
        if (!string(s, final)) break;
        continue;
      }
      while (i < s.size() && strchr(" \n\t\r", s[i])) ++i;
      if (i >= s.size()) break;
      const char c = s[i];
      if (c == '{' || c == '[') {
        item();
        open_ += c;
        out += c;
        key_ = c == '{';
        ++i;
      } else if (c == '}' || c == ']') {
        close(c == '}' ? '{' : '[');
        ++i;
      } else if (c == ',') {
        end_item();
        ++i;
      } else if (c == ':' && colon_) {
        out += ':';
        colon_ = false, value_ = true;
        ++i;
      } else if (c == '<' && !final && s.size() - i < strlen(kQ) && s.compare(i, s.size() - i, kQ, s.size() - i) == 0) {
        break;
      } else if (s.compare(i, strlen(kQ), kQ) == 0) {
        item();
        out += '"';
        i += strlen(kQ);
        in_str_ = 1;
      } else if (c == '"') {
        item();
        out += '"';
        ++i;
        in_str_ = 2, odd = true;
      } else if (!word(s, final)) {
        break;
      }
    }
    if (final && !done) {
      if (in_str_) out += '"', end_str();
      while (!open_.empty()) close(open_.back());
    }
  }
  // what stands between i and the text's end, as JSON that may go on
  std::string tail(const std::string& s) const {
    if (done || in_str_) return "";
    size_t k = i;
    while (k < s.size() && strchr(" \n\t\r", s[k])) ++k;
    const std::string lead = comma_ ? "," : "";
    if (k >= s.size()) return lead;
    if (s.size() - k < strlen(kQ) && s.compare(k, s.size() - k, kQ, s.size() - k) == 0) return lead + "\"";
    return lead + (key_ ? "\"" + chat::json_str_body(s.substr(k)) : s.substr(k));
  }

 private:
  std::string open_;  // the brackets open now
  int in_str_ = 0;    // 1 a <|"|> string, 2 a "string"
  bool key_ = false, colon_ = false, value_ = false;  // what comes next: a key, its ':', its value
  bool comma_ = false;                                 // (a ',' read and not written yet)

  bool follows() const { return !out.empty() && !strchr("{[:", out.back()); }  // (an item stands before this place)
  void item() {  // a key or a value starts
    if (colon_) out += ':', colon_ = false, odd = true;
    const bool more = follows();
    if (more) out += ',';
    odd = odd || more != comma_;
    comma_ = value_ = false;
  }
  void end_str() {
    in_str_ = 0;
    if (key_) key_ = false, colon_ = true;
  }
  void end_item() {
    odd = odd || colon_ || value_ || comma_;
    if (colon_) out += ":null";
    else if (value_) out += "null";
    colon_ = value_ = false;
    comma_ = follows();
    odd = odd || !comma_;
    key_ = !open_.empty() && open_.back() == '{';
  }
  void close(char want) {
    if (open_.find(want) == std::string::npos) return void(odd = true);  // (closes nothing: left out)
    for (bool more = true; more;) {
      more = open_.back() != want;
      odd = odd || more || colon_ || value_ || comma_;
      if (colon_ || value_) out += colon_ ? ":null" : "null";
      colon_ = value_ = comma_ = key_ = false;
      out += open_.back() == '{' ? '}' : ']';
      open_.pop_back();
    }
    done = open_.empty();
  }
  // the string's text up to its end or as far as it is certain; false: more has to come
  bool string(const std::string& s, bool final) {
    size_t e, len;
    if (in_str_ == 1) {
      e = s.find(kQ, i), len = strlen(kQ);
    } else {
      for (e = i; e < s.size() && s[e] != '"'; ++e)
        if (s[e] == '\\') ++e;
      if (e >= s.size()) e = std::string::npos;
      len = 1;
    }
    size_t to = e;
    if (e == std::string::npos) to = final ? s.size() : in_str_ == 1 ? chat::hold_tags(s, i, s.size(), {kQ}) : i;
    if (e == std::string::npos && !final) to = chat::utf8_end(s, i, to);
    const std::string t = s.substr(i, to - i);
    Json j;
    // (a "string" with JSON's escapes in it: as it is written, where it is one)
    if (in_str_ == 2 && Json::try_parse("\"" + t + "\"", j)) out += chat::json_str_body(j.as_string());
    else out += chat::json_str_body(t);
    i = to;
    if (e == std::string::npos) return false;
    i += len;
    out += '"';
    end_str();
    return true;
  }
  // a bare key, or a number, true, null or a bare word up to the bracket or comma after it; false: it may go on
  bool word(const std::string& s, bool final) {
    size_t e = i;
    while (e < s.size() && s[e] != ',' && s[e] != '}' && (key_ ? s[e] != ':' : s[e] != ']')) ++e;
    if (e >= s.size() && !final) return false;
    const std::string w = chat::trim(s.substr(i, e - i));
    i = e;
    item();
    if (key_) {
      out += '"' + chat::json_str_body(w) + '"';
      end_str();
      return true;
    }
    Json j;
    if (Json::try_parse(w, j) && !j.is_object() && !j.is_array()) return out += w, true;
    odd = true;
    out += w == "None" ? "null" : w == "True" || w == "False" ? lower(w) : '"' + chat::json_str_body(w) + '"';
    return true;
  }
};

struct Call {
  std::string name, args;  // (args: JSON, as far as it is written)
  bool done = false;
};
struct Parsed {
  std::string reasoning, content;
  std::vector<Call> calls;
};

// Model output after the prompt (special tokens as their text). thought: the prompt opened the reasoning already.
// final false: more may follow, and a marker's first signs at the end wait. The model may reason more than once in a
// turn, and call a tool from inside its reasoning
inline Parsed parse(const std::string& s, bool thought = false, bool final = true) {
  Parsed r;
  bool fresh = true;  // (a part of the text starts: the blanks in front are not its own)
  for (size_t i = 0; i < s.size();) {
    size_t e = s.size();
    const char* mark = nullptr;
    for (const char* m : {kChannel, kChannelEnd, kCall}) {
      const size_t k = s.find(m, i);
      if (k < e) e = k, mark = m;
    }
    std::string& to = thought ? r.reasoning : r.content;
    size_t end = mark || final ? e : chat::hold_tags(s, i, e, {kChannel, kChannelEnd, kCall});
    while (fresh && i < end && (s[i] == '\n' || s[i] == ' ')) ++i;
    if (i < end) {
      if (fresh && !to.empty()) to += "\n\n";
      fresh = false;
      to.append(s, i, end - i);
    }
    if (!mark) break;
    i = e + strlen(mark);
    fresh = true;
    if (mark == kChannel) {  // (its name's line: "thought")
      while (i < s.size() && s[i] != '\n' && s[i] != '<') ++i;
      thought = true;
    } else if (mark == kChannelEnd) {
      thought = false;
    } else {
      thought = false;
      const size_t ce = s.find(kCallEnd, i);
      const bool closed = ce != std::string::npos || final;
      const size_t stop = ce != std::string::npos ? ce
                          : closed ? s.size() : chat::hold_tags(s, i, s.size(), {kCallEnd});
      const size_t b = s.find('{', i);
      if (b >= stop && !closed) break;  // (the name still being written)
      Call c;
      c.name = chat::trim(s.substr(i, std::min(b, stop) - i));
      if (chat::starts_with(c.name, "call:")) c.name = chat::trim(c.name.substr(5));
      if (b < stop) {
        ArgsJson a;
        a.run(s.substr(b, stop - b), closed);
        c.args = a.out;
      } else {
        c.args = "{}";
      }
      c.done = closed;
      if (!c.name.empty()) r.calls.push_back(std::move(c));
      i = ce == std::string::npos ? s.size() : ce + strlen(kCallEnd);
    }
  }
  return r;
}

// Whether the answer or a call has begun: no reasoning is open (thought: the prompt opened one). The model may open
// none, so a text that starts otherwise is the answer
inline bool past_reasoning(const std::string& s, bool thought) {
  if (s.empty()) return false;
  const auto last = [&](const char* m) { return s.rfind(m) + 1; };  // (0: none)
  const size_t o = last(kChannel), e = std::max(last(kChannelEnd), last(kCall));
  return o || e ? e > o : !thought;
}

// The server's parser (chat::OutputParserBase) over parse(): the stream sends each part's new end, a call's arguments
// as they are written
class OutputParser : public chat::OutputParserBase {
 public:
  explicit OutputParser(bool thought) : thought_(thought) {}
  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    const Parsed p = parse(text, thought_, final);
    d_reason = chat::new_end(p.reasoning, sent_r_);
    d_content = chat::new_end(p.content, sent_c_);
  }
  std::string reasoning_text(const std::string& text) const override {
    return chat::trim(parse(text, thought_).reasoning);
  }
  std::string content_text(const std::string& text) const override { return chat::trim(parse(text, thought_).content); }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override {
    std::vector<chat::ToolCall> v;
    for (const Call& c : parse(text, thought_).calls) {
      chat::ToolCall tc;
      tc.name = c.name;
      Json a;
      if (Json::try_parse(c.args, a) && a.is_object()) tc.arguments = a;
      v.push_back(std::move(tc));
    }
    return v;
  }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    std::vector<chat::PartialToolCall> v;
    for (const Call& c : parse(text, thought_, final).calls) v.push_back({c.name, c.args, c.done});
    return v;
  }

 private:
  bool thought_;
  size_t sent_r_ = 0, sent_c_ = 0;
};

}  // namespace gemma4
