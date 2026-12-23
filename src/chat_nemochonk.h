// NemoChonk (Mistral 5 Nano) chat format: Mistral v15, as mistral_common 1.13 / llama.cpp's NemoChonk template.
// Prompt: <s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
// [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]..[/INST];
// assistant: [THINK]..[/THINK]text[TOOL_CALLS]NAME[ARGS]{json}</s>; tool: [TOOL_RESULTS]..[/TOOL_RESULTS].
#pragma once
#include "chat.h"
#include "json.h"
#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace nemochonk {

// Message content text: strings as they are, parts concatenated with no separator (mistral_common's rule),
// images as [IMG].
inline std::string content_text(const Json& c) {
  if (c.is_string()) return c.as_string();
  if (!c.is_array()) return "";
  std::string out;
  for (const Json& part : c.items()) {
    if (part.is_string()) {
      out += part.as_string();
      continue;
    }
    const std::string ty = part["type"].str();
    if (ty == "text" || part.has("text")) out += part["text"].str();
    else if (ty == "image" || ty == "image_url") out += "[IMG]";
  }
  return out;
}

inline std::string reasoning_of(const Json& m) {
  if (m["reasoning_content"].is_string()) return m["reasoning_content"].as_string();
  if (m["thinking"].is_string()) return m["thinking"].as_string();
  return "";
}

// Tool-call arguments as mistral_common writes them in history: a JSON string is parsed and written with json.dumps
// separators, a non-JSON string is a JSON string, empty / null is {}; an object keeps its order.
inline std::string canonical_arguments(const Json& a) {
  if (a.is_null()) return "{}";
  if (a.is_string()) {
    const std::string s = a.as_string();
    if (s.empty()) return "{}";
    Json parsed;
    if (Json::try_parse(s, parsed)) return parsed.dump(true);
    return Json(s).dump(true);
  }
  return a.dump(true);
}

// A tool definition in the wrapped, canonical form mistral_common writes: type/function, keys name, description,
// parameters; description "" when missing, parameters {"type":"object","properties":{}} when missing; strict dropped.
inline Json canonical_tool(const Json& t) {
  const Json& fn = t["function"].is_object() ? t["function"] : t;
  Json spec = Json::object();
  spec.set("name", fn["name"].is_string() ? fn["name"].as_string() : std::string());
  spec.set("description", fn["description"].is_string() ? fn["description"].as_string() : std::string());
  if (fn["parameters"].is_object()) {
    spec.set("parameters", fn["parameters"]);
  } else {
    Json p = Json::object();
    p.set("type", "object");
    p.set("properties", Json::object());
    spec.set("parameters", p);
  }
  Json wrapped = Json::object();
  wrapped.set("type", "function");
  wrapped.set("function", spec);
  return wrapped;
}

inline std::string render(const Json& messages, const Json& tools, const ChatOptions& opt,
                          const Json& response_format = Json()) {
  if (!messages.is_array() || messages.size() == 0) throw std::runtime_error("No messages provided.");
  const size_t n = messages.size();
  auto role = [&](size_t i) { return messages[i]["role"].str(); };
  const bool has_tools = tools.is_array() && tools.size() > 0;
  std::string effort = "high";
  if (opt.enable_thinking) {
    const std::string& e = opt.reasoning_effort;
    if (e == "low" || e == "minimal") effort = "low";
    else if (e == "max" || e == "xhigh" || e == "maximum") effort = "max";
  }
  std::string out = "<s>";
  bool header_done = false;
  auto emit_header = [&]() {
    if (header_done) return;
    header_done = true;
    if (has_tools) {
      out += "[AVAILABLE_TOOLS][";
      bool first = true;
      for (const Json& t : tools.items()) {
        if (!first) out += ", ";
        out += canonical_tool(t).dump(true);
        first = false;
      }
      out += "][/AVAILABLE_TOOLS]";
    }
    Json settings = Json::object();
    const std::string fmt = response_format["type"].str();
    if (fmt == "json_schema") {
      const Json& sch = response_format["json_schema"]["schema"];
      settings.set("json_schema", sch.is_object() ? sch : Json::object());
    } else if (fmt == "json_object") {
      Json any = Json::array(), obj = Json::object(), arr = Json::object(), sch = Json::object();
      obj.set("type", "object");
      arr.set("type", "array");
      any.push(obj);
      any.push(arr);
      sch.set("anyOf", any);
      settings.set("json_schema", sch);
    }
    if (opt.enable_thinking) settings.set("reasoning_effort", effort);
    if (settings.size() > 0) out += "[MODEL_SETTINGS]" + settings.dump(true) + "[/MODEL_SETTINGS]";
  };
  for (size_t i = 0; i < n;) {
    const std::string r = role(i);
    if (r == "system") {
      size_t j = i;
      while (j < n && role(j) == "system") ++j;
      for (size_t k = i; k < j; ++k) {
        const std::string c = content_text(messages[k]["content"]);
        if (!c.empty()) out += "[SYSTEM_PROMPT]" + c + "[/SYSTEM_PROMPT]";
      }
      i = j;
      continue;
    }
    if (r == "user") {
      size_t j = i;
      while (j < n && role(j) == "user") ++j;
      if (!header_done) emit_header();
      // Consecutive user messages are one [INST] turn: texts joined by a blank line, empty ones add nothing, an
      // image ends/starts a text run so text attaches to it directly (mistral_common's merge_turns).
      std::string merged;
      bool have = false, prev_ends_image = false;
      for (size_t k = i; k < j; ++k) {
        const Json& c = messages[k]["content"];
        std::string text;
        bool starts_image = false, ends_image = false, any = false, first_part = true;
        auto add_text = [&](const std::string& s) {
          if (s.empty()) return;
          if (first_part) { starts_image = false; first_part = false; }
          ends_image = false;
          text += s;
          any = true;
        };
        auto add_image = [&]() {
          if (first_part) { starts_image = true; first_part = false; }
          ends_image = true;
          text += "[IMG]";
          any = true;
        };
        if (c.is_string()) {
          add_text(c.as_string());
        } else if (c.is_array()) {
          for (const Json& part : c.items()) {
            if (part.is_string()) {
              add_text(part.as_string());
              continue;
            }
            const std::string ty = part["type"].str();
            if (ty == "text" || part.has("text")) add_text(part["text"].str());
            else if (ty == "image" || ty == "image_url") add_image();
          }
        }
        if (!any) continue;
        if (have && !prev_ends_image && !starts_image) merged += "\n\n";
        merged += text;
        prev_ends_image = ends_image;
        have = true;
      }
      out += "[INST]" + merged + "[/INST]";
      i = j;
      continue;
    }
    if (r == "assistant") {
      size_t j = i;
      while (j < n && role(j) == "assistant") ++j;
      std::string body, calls;
      bool last_was_content = false, has_calls = false;
      auto add_text = [&](const std::string& s) {
        if (s.empty()) return;
        if (last_was_content) body += "\n\n";
        body += s;
        last_was_content = true;
      };
      for (size_t k = i; k < j; ++k) {
        const Json& m = messages[k];
        const std::string rsn = reasoning_of(m);
        if (!rsn.empty()) {
          body += "[THINK]" + rsn + "[/THINK]";
          last_was_content = false;
        } else if (!opt.enable_thinking) {
          // (no-thinking mode: the prompt ended with an empty [THINK][/THINK]; put the same block before the
          //  assistant's history turn so a following request shares the whole previous prompt with the prefix cache)
          body += "[THINK][/THINK]";
          last_was_content = false;
        }
        const Json& c = m["content"];
        if (c.is_string()) {
          add_text(c.as_string());
        } else if (c.is_array()) {
          for (const Json& part : c.items()) {
            if (part.is_string()) {
              add_text(part.as_string());
              continue;
            }
            const std::string ty = part["type"].str();
            if (ty == "thinking") {
              const std::string s = part["thinking"].str();
              if (!s.empty()) {
                body += "[THINK]" + s + "[/THINK]";
                last_was_content = false;
              }
            } else if (ty == "text" || part.has("text")) {
              add_text(part["text"].str());
            }
          }
        }
        if (m["tool_calls"].is_array()) {
          for (const Json& tc : m["tool_calls"].items()) {
            const Json& fn = tc["function"].is_object() ? tc["function"] : tc;
            calls += "[TOOL_CALLS]" + fn["name"].str() + "[ARGS]" + canonical_arguments(fn["arguments"]);
            has_calls = true;
          }
        }
      }
      out += body + calls;
      // A last assistant message that makes no tool call is a prefill (continue_final_message): no </s>.
      if (!(j == n && !has_calls)) out += "</s>";
      i = j;
      continue;
    }
    if (r == "tool") {
      size_t j = i;
      while (j < n && role(j) == "tool") ++j;
      if (!header_done) emit_header();
      for (size_t k = i; k < j; ++k) {
        const Json& c = messages[k]["content"];
        const std::string text = c.is_string() ? c.as_string() : c.is_null() ? std::string() : c.dump(true);
        out += "[TOOL_RESULTS]" + text + "[/TOOL_RESULTS]";
      }
      i = j;
      continue;
    }
    throw std::runtime_error("Unsupported role: " + r);
  }
  if (!header_done) emit_header();
  if (!opt.enable_thinking && role(n - 1) != "assistant") out += "[THINK][/THINK]";
  return out;
}

struct Split {
  std::string reason, content;
  bool tool = false;
};

// Start of the first [TOOL_CALLS] after the thinking block, or npos.
inline size_t calls_from(const std::string& text) {
  size_t pos = 0;
  if (text.compare(0, 7, "[THINK]") == 0) {
    const size_t e = text.find("[/THINK]", 7);
    if (e == std::string::npos) return std::string::npos;
    pos = e + 8;
  }
  return text.find("[TOOL_CALLS]", pos);
}

inline Split split(const std::string& text, bool final) {
  static const char* kThink = "[THINK]";
  static const char* kClose = "[/THINK]";
  static const char* kCalls = "[TOOL_CALLS]";
  const size_t n = text.size(), npos = std::string::npos;
  Split r;
  size_t pos = 0;
  if (text.compare(0, 7, kThink) == 0) {
    pos = 7;
    const size_t e = text.find(kClose, pos);
    if (e == npos) {
      const size_t lim = final ? n : chat::hold_tags(text, pos, n, {kClose});
      r.reason = text.substr(pos, lim - pos);
      return r;
    }
    r.reason = text.substr(pos, e - pos);
    pos = e + 8;
  } else if (!final && n < 7 && std::string(kThink).compare(0, n, text) == 0) {
    return r;
  } else if (!final && n < 12 && std::string(kCalls).compare(0, n, text) == 0) {
    return r;
  }
  const size_t tc = text.find(kCalls, pos);
  size_t end = tc == npos ? n : tc;
  if (tc == npos && !final) end = chat::hold_tags(text, pos, n, {kCalls});
  if (end > pos) r.content = text.substr(pos, end - pos);
  r.tool = tc != npos;
  return r;
}

// End of a balanced JSON object/array starting at s[start] (respecting strings), or npos while incomplete.
inline size_t scan_json_end(const std::string& s, size_t start) {
  int depth = 0;
  bool in_str = false, esc = false;
  for (size_t i = start; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') { in_str = true; continue; }
    if (c == '{' || c == '[') ++depth;
    else if (c == '}' || c == ']') {
      if (--depth == 0) return i + 1;
      if (depth < 0) return std::string::npos;
    }
  }
  return std::string::npos;
}

inline void skip_ws(const std::string& s, size_t& p) {
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

inline std::vector<chat::ToolCall> parse_tool_calls(const std::string& text) {
  std::vector<chat::ToolCall> out;
  const std::string open = "[TOOL_CALLS]", args = "[ARGS]";
  size_t pos = calls_from(text);
  if (pos == std::string::npos) return out;
  // Array form [TOOL_CALLS][{"name": ..., "arguments": ...}, ...] is accepted.
  size_t ws = pos + open.size();
  skip_ws(text, ws);
  if (ws < text.size() && text[ws] == '[') {
    const size_t e = scan_json_end(text, ws);
    if (e == std::string::npos) return out;
    Json arr;
    if (!Json::try_parse(text.substr(ws, e - ws), arr) || !arr.is_array()) return out;
    for (const Json& item : arr.items()) {
      if (!item.is_object() || !item["name"].is_string()) continue;
      chat::ToolCall tc;
      tc.name = item["name"].as_string();
      const Json& a = item["arguments"];
      if (a.is_object()) tc.arguments = a;
      else if (a.is_string()) {
        Json parsed;
        if (Json::try_parse(a.as_string(), parsed) && parsed.is_object()) tc.arguments = parsed;
      }
      out.push_back(std::move(tc));
    }
    return out;
  }
  while (pos != std::string::npos) {
    pos += open.size();
    const size_t ae = text.find(args, pos);
    if (ae == std::string::npos) break;
    chat::ToolCall tc;
    tc.name = chat::trim(text.substr(pos, ae - pos));
    size_t as = ae + args.size();
    skip_ws(text, as);
    std::string raw;
    size_t after = text.size();
    if (as < text.size() && (text[as] == '{' || text[as] == '[')) {
      const size_t e = scan_json_end(text, as);
      if (e != std::string::npos) {
        raw = text.substr(as, e - as);
        after = e;
      } else {
        const size_t nx = text.find(open, as);
        const size_t lim = nx == std::string::npos ? text.size() : nx;
        raw = chat::trim(text.substr(as, lim - as));
        after = lim;
      }
    } else {
      const size_t nx = text.find(open, as);
      const size_t lim = nx == std::string::npos ? text.size() : nx;
      raw = chat::trim(text.substr(as, lim - as));
      after = lim;
    }
    Json parsed;
    tc.arguments = Json::try_parse(raw, parsed) && parsed.is_object() ? parsed : Json::object();
    out.push_back(std::move(tc));
    pos = text.find(open, after);
  }
  return out;
}

inline std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) {
  std::vector<chat::PartialToolCall> out;
  const std::string open = "[TOOL_CALLS]", args = "[ARGS]";
  size_t pos = calls_from(text);
  if (pos == std::string::npos) return out;
  size_t ws = pos + open.size();
  skip_ws(text, ws);
  if (ws < text.size() && text[ws] == '[') return out;  // (array form: not streamed)
  while (pos != std::string::npos) {
    pos += open.size();
    const size_t ae = text.find(args, pos);
    if (ae == std::string::npos) break;
    chat::PartialToolCall p;
    p.name = chat::trim(text.substr(pos, ae - pos));
    size_t as = ae + args.size();
    skip_ws(text, as);
    size_t next = std::string::npos;
    if (as < text.size() && (text[as] == '{' || text[as] == '[')) {
      const size_t e = scan_json_end(text, as);
      if (e != std::string::npos) {
        p.args = text.substr(as, e - as);
        p.done = final;
        next = text.find(open, e);
      } else {
        next = text.find(open, as);
        const size_t lim = next == std::string::npos ? text.size() : next;
        p.args = chat::trim(text.substr(as, lim - as));
        p.done = final;
      }
    } else {
      next = text.find(open, as);
      const size_t lim = next == std::string::npos ? text.size() : next;
      p.args = chat::trim(text.substr(as, lim - as));
      p.done = final;
    }
    out.push_back(std::move(p));
    if (next == std::string::npos) break;
    pos = next;
  }
  return out;
}

class OutputParser : public chat::OutputParserBase {
 public:
  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    const Split sp = split(text, final);
    d_reason = chat::new_end(sp.reason, reason_sent_);
    d_content = chat::new_end(sp.content, content_sent_);
  }
  std::string reasoning_text(const std::string& text) const override { return chat::trim(split(text, true).reason); }
  std::string content_text(const std::string& text) const override { return chat::trim(split(text, true).content); }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override { return parse_tool_calls(text); }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool final) const override {
    return nemochonk::partial_tool_calls(text, final);
  }

 private:
  size_t reason_sent_ = 0, content_sent_ = 0;
};

}  // namespace nemochonk
