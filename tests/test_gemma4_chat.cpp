// Gemma 4's chat format (src/chat_gemma4.h) and its tool-call constraint (tcon::GemmaCall).
//   .\build.ps1 tests\test_gemma4_chat.cpp; bin\test_gemma4_chat.exe [model.gguf | template.jinja ...]
// With a model's GGUF, or its template in a file, every prompt below is compared with the one that template renders
// through minja. Where minja is not Jinja2 (an empty object is true, dictsort puts capitals first), chat_gemma4.h
// follows Jinja2, and no prompt below has such a place.
#include "../src/chat_gemma4.h"
#include "../src/chat_jinja.h"
#include "../src/gguf.h"
#include "../tools/tool_constraint.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int fails = 0;
static void check(bool ok, const std::string& what) {
  if (ok) return;
  std::printf("FAIL %s\n", what.c_str());
  ++fails;
}
static void same(const std::string& got, const std::string& want, const std::string& what) {
  if (got == want) return;
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  const size_t b = i > 30 ? i - 30 : 0;
  std::printf("FAIL %s: differs at %zu\n  got:  ...%s\n  want: ...%s\n", what.c_str(), i, got.substr(b, 120).c_str(),
              want.substr(b, 120).c_str());
  ++fails;
}
static Json J(const std::string& s) {
  Json j;
  if (!Json::try_parse(s, j)) check(false, "test JSON: " + s);
  return j;
}

#define Q "<|\"|>"
#define USER_A R"({"role":"user","content":"a"})"
#define CALL_F R"({"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"id":"i1",)" \
               R"("type":"function","function":{"name":"f","arguments":"{\"x\": 1, \"s\": \"q\\\"\\n\", )" \
               R"(\"l\": [true, null, 1.5]}"}}]})"
#define RES_1 R"({"role":"tool","tool_call_id":"i1","content":"R"})"
static const char* const kTools =
    R"([{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{)"
    R"("x":{"type":"integer","description":"an x"},"s":{"type":"string","enum":["q","r"]},)"
    R"("l":{"type":"array","items":{"type":"object","properties":{"b":{"type":"boolean"}},"required":["b"]}},)"
    R"("o":{"type":"object","properties":{"n":{"type":"number","nullable":true}},"required":["n"]},)"
    R"("t":{"type":"array","items":{"type":"string"}}},"required":["x"]}}},)"
    R"({"type":"function","function":{"name":"g","description":"",)"
    R"("parameters":{"type":"object","properties":{"y":{"type":"string"}}}}}])";

struct Case {
  const char *name, *messages;
  bool tools, thinking;
  const char* want;  // (null: only against the template)
};
static const Case kCases[] = {
    {"one message", "[" USER_A "]", false, false,
     "<bos><|turn>user\na<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"},
    {"thinking", "[" USER_A "]", false, true,
     "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\na<turn|>\n<|turn>model\n"},
    {"system, earlier reasoning dropped",
     R"([{"role":"system","content":" S "},)" USER_A R"(,{"role":"assistant","reasoning_content":"r","content":"b"},)"
     R"({"role":"user","content":"c"}])", false, false,
     "<bos><|turn>system\nS<turn|>\n<|turn>user\na<turn|>\n<|turn>model\nb<turn|>\n<|turn>user\nc<turn|>\n"
     "<|turn>model\n<|channel>thought\n<channel|>"},
    {"a call and its result", "[" USER_A "," CALL_F "," RES_1 "]", false, true,
     "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\na<turn|>\n<|turn>model\n<|channel>thought\nr\n<channel|>"
     "<|tool_call>call:f{l:[true,null,1.5],s:" Q "q\"\n" Q ",x:1}<tool_call|>"
     "<|tool_response>response:f{value:" Q "R" Q "}<tool_response|><|channel>thought\n"},
    {"tools declared", "[" USER_A "]", true, false, nullptr},
    {"the round after a result", "[" USER_A "," CALL_F "," RES_1 "," CALL_F "," RES_1 "]", true, true, nullptr},
    {"thinking off after a result", "[" USER_A "," CALL_F "," RES_1 "]", true, false, nullptr},
    {"an answer after the results, then a question",
     "[" USER_A "," CALL_F "," RES_1 R"(,{"role":"assistant","reasoning_content":"r2","content":"done"},)" USER_A "]",
     true, true, nullptr},
    {"a call without its result", "[" USER_A "," CALL_F "]", true, true, nullptr},
    {"parts, a picture and a clip",
     R"([{"role":"user","content":[{"type":"text","text":" x "},{"type":"image_url","image_url":{"url":"u"}},)"
     R"({"type":"text","text":"y"},{"type":"input_audio","input_audio":{"data":"d"}}]}])", false, true, nullptr},
    {"a result in parts",
     "[" USER_A "," CALL_F R"(,{"role":"tool","tool_call_id":"i1","content":[{"type":"text","text":"T"},)"
     R"({"type":"image_url","image_url":{"url":"u"}}]}])", false, true, nullptr},
    {"system in parts", R"([{"role":"system","content":[{"type":"text","text":"A "},{"type":"text",)"
     R"("text":"B"}]},)" USER_A "]", false, false, nullptr},
    {"raw reasoning sent back", "[" USER_A R"(,{"role":"assistant","content":"<|channel>thought\nz<channel|>b "},)"
     USER_A "]", false, false, nullptr},
};

static void prompts(const std::string& tpl, const std::string& from) {
  const JinjaChat jinja(tpl, "<bos>", "<eos>");
  gemma4::Options o;
  o.empty_thought = tpl.find("thought\\n<channel|>") != std::string::npos;
  o.keep_reasoning = false;  // (the template's default)
  for (const Case& c : kCases) {
    o.thinking = c.thinking;
    const Json m = J(c.messages), t = c.tools ? J(kTools) : Json();
    same(gemma4::render(m, t, o), jinja.render(m, t, true, c.thinking), from + ": " + c.name);
  }
}

// text read in one piece and as a stream, one byte more at a time: each part only grows
static void output(const char* name, const std::string& text, bool thought, const char* reason, const char* content,
                   const std::vector<std::pair<std::string, std::string>>& calls) {
  gemma4::OutputParser p(thought);
  std::string r, c, dr, dc;
  std::vector<std::string> args(calls.size());
  for (size_t n = 1; n <= text.size() + 1; ++n) {
    const bool final = n > text.size();
    const std::string s = text.substr(0, n);
    p.update(s, final, dr, dc);
    r += dr, c += dc;
    const auto v = p.partial_tool_calls(s, final);
    check(v.size() <= calls.size(), std::string(name) + ": too many calls");
    for (size_t i = 0; i < std::min(v.size(), calls.size()); ++i) {
      check(v[i].args.compare(0, args[i].size(), args[i]) == 0, std::string(name) + ": the arguments changed");
      args[i] = v[i].args;
      if (final) same(v[i].name, calls[i].first, std::string(name) + ": the call's name");
    }
    if (final) check(v.size() == calls.size(), std::string(name) + ": calls missing");
  }
  same(chat::trim(r), reason, std::string(name) + ": reasoning");
  same(chat::trim(c), content, std::string(name) + ": content");
  for (size_t i = 0; i < calls.size(); ++i) same(args[i], calls[i].second, std::string(name) + ": arguments");
  const auto whole = p.tool_calls(text);
  for (size_t i = 0; i < std::min(whole.size(), calls.size()); ++i)
    same(whole[i].arguments.dump(), J(calls[i].second).dump(), std::string(name) + ": arguments as an object");
}

static void outputs() {
  output("an answer alone", "Hello <b>", false, "", "Hello <b>", {});
  output("reasoning, an answer", "<|channel>thought\nhm\n<channel|>Yes.", false, "hm", "Yes.", {});
  output("the prompt opened it", "hm\n<channel|>Yes.", true, "hm", "Yes.", {});
  output("an empty reasoning", "<|channel>thought\n<channel|>Yes.", false, "", "Yes.", {});
  output("a stray close", "<channel|>Yes.", false, "", "Yes.", {});
  output("a call", "I look.<|tool_call>call:f{x:1,s:" Q "a \"b\"\n\xC3\xA9 {,}" Q ",l:[],o:{n:-2.5e3}}<tool_call|>",
         false, "", "I look.", {{"f", "{\"x\":1,\"s\":\"a \\\"b\\\"\\n\xC3\xA9 {,}\",\"l\":[],\"o\":{\"n\":-2.5e3}}"}});
  output("a call inside the reasoning, two calls",
         "<|channel>thought\nhm<|tool_call>call:g{}<tool_call|><|tool_call>call:f{x:2}<tool_call|>", false, "hm", "",
         {{"g", "{}"}, {"f", "{\"x\":2}"}});
  output("reasoning twice", "<|channel>thought\na<channel|>b<|channel>thought\nc<channel|>d", false,
         "a\n\nc", "b\n\nd", {});
  output("not exact", "<|tool_call>call:f{ " Q "x" Q ": 1, s:Paris, ok:True, n:None, l:[1,2}<tool_call|>", false,
         "", "",
         {{"f", "{\"x\":1,\"s\":\"Paris\",\"ok\":true,\"n\":null,\"l\":[1,2]}"}});
  output("JSON strings", "<|tool_call>call:f{\"s\":\"a\\n\\\"b\\\"\",\"x\":1}<tool_call|>", false, "", "",
         {{"f", "{\"s\":\"a\\n\\\"b\\\"\",\"x\":1}"}});
  output("cut in a string", "<|tool_call>call:f{s:" Q "abc", false, "", "", {{"f", "{\"s\":\"abc\"}"}});
  output("cut after a key", "<|tool_call>call:f{x:1,s", false, "", "", {{"f", "{\"x\":1,\"s\":null}"}});
  output("no arguments", "<|tool_call>call:g<tool_call|>", false, "", "", {{"g", "{}"}});
  std::string deep = "<|tool_call>call:f{l:";
  deep.append(100000, '[');
  check(gemma4::parse(deep).calls.size() == 1, "100,000 open brackets");
  check(!gemma4::past_reasoning("", false) && !gemma4::past_reasoning("<|channel>thought\na", false) &&
            !gemma4::past_reasoning("a", true) && gemma4::past_reasoning("a", false) &&
            gemma4::past_reasoning("a<channel|>", true) && gemma4::past_reasoning("a<|tool_call>", true),
        "past_reasoning");
}

static void constraint() {
  const Json tools = J(kTools);
  struct { const char* call; jcon::Res want; } const cases[] = {
      {"call:", jcon::PARTIAL}, {"call:f{", jcon::PARTIAL}, {"call:h", jcon::FAIL}, {"cal1", jcon::FAIL},
      {"call:f{x:1}<tool_call|>", jcon::DONE},
      {"call:f{x:1}", jcon::PARTIAL},
      {"call:f{x:1}<tool_call|>x", jcon::FAIL},
      {"call:f{}", jcon::FAIL},                              // (x is required)
      {"call:f{x:" Q, jcon::FAIL}, {"call:f{x:Pa", jcon::FAIL}, {"call:f{x:1.5", jcon::FAIL},
      {"call:f{s:" Q "q" Q ",x:3,l:[{b:true},{b:false}]}<tool_call|>", jcon::DONE},
      {"call:f{s:" Q "z", jcon::FAIL},                       // (not in the enum)
      {"call:f{s:<|", jcon::PARTIAL}, {"call:f{s:<b", jcon::FAIL}, {"call:f{x:<", jcon::FAIL},
      {"call:f{x:1 s:", jcon::FAIL}, {"call:f{x:1,}", jcon::FAIL}, {"call:f{x:1,,", jcon::FAIL},
      {"call:f{,", jcon::FAIL},
      {"call:f{l:[{b:true}}", jcon::FAIL}, {"call:f{t:[" Q "a" Q, jcon::PARTIAL}, {"call:f{t:[" Q "a" Q Q, jcon::FAIL},
      {"call:f{t:[" Q "a<tool_call|>", jcon::FAIL},          // (the call closed inside a string)
      {"call:f{x:True", jcon::FAIL}, {"call:g{}<tool_call|>", jcon::DONE},
  };
  tcon::GemmaCall g(tools);
  for (const auto& c : cases) {
    const std::string s = c.call;
    g.set_prefix("");
    check(g.check(s) == c.want, "the constraint: " + s);
    for (size_t n = 0; n < s.size(); ++n) {  // (the same verdict from any place in the call that can go on)
      if (g.check(s.substr(0, n)) == jcon::FAIL) break;
      g.set_prefix(s.substr(0, n));
      check(g.check(s) == c.want, "the constraint from " + std::to_string(n) + ": " + s);
    }
  }
}

int main(int argc, char** argv) {
  gemma4::Options o;
  for (const Case& c : kCases) {
    if (!c.want) continue;
    o.thinking = c.thinking;
    same(gemma4::render(J(c.messages), c.tools ? J(kTools) : Json(), o), c.want, c.name);
  }
  o.thinking = true;
  const std::string kept = gemma4::render(J("[" USER_A "," CALL_F "," RES_1 "," USER_A "]"), Json(), o);
  check(kept.find("thought\nr\n<channel|><|tool_call>") != std::string::npos, "a tool round's reasoning kept");
  same(gemma4::value(J(R"({"b":1,"B":2,"a":{"D":[],"c":"s"}})"), false),
       "{a:{c:" Q "s" Q ",D:[]},b:1,B:2}", "the keys' order");
  outputs();
  constraint();
  for (int i = 1; i < argc; ++i) {
    const std::string p = argv[i];
    std::string tpl;
    if (p.size() > 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
      tpl = GgufFile(p).get_str("tokenizer.chat_template");
    } else {
      std::ifstream f(p, std::ios::binary);
      std::stringstream s;
      s << f.rdbuf();
      tpl = s.str();
    }
    check(!tpl.empty(), "no template in " + p);
    if (!tpl.empty()) prompts(tpl, p);
  }
  if (fails) return std::printf("test_gemma4_chat: %d FAILED\n", fails), 1;
  std::printf("test_gemma4_chat: all passed%s\n", argc > 1 ? " (the templates' prompts compared)" : "");
  return 0;
}
