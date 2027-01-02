// CPU unit tests for Spark-X2.6: its pre-tokenizer split (src/tokenizer.h split_spark), its chat template
// (src/chat_spark.h) and its tool calls (src/call_tags.h kArgKeyTags) through the shared parsers and constraint.
// Build: .\build.ps1 tests\test_spark.cpp   Run: .\bin\test_spark.exe   (prints test_spark: all passed)
#include "../src/chat_spark.h"
#include "../src/log.h"
#include "../src/tokenizer.h"
#include "../tools/tool_constraint.h"
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, msg)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      zlog::eprintf("FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
      ++g_fail;                                                   \
    }                                                             \
  } while (0)

static void test_split() {
  typedef std::vector<std::string> V;
  auto is = [](const std::string& t, const V& want) {
    const V got = Tokenizer::split_spark(t);
    if (got == want) return true;
    for (const std::string& s : got) zlog::eprintf("[%s]", s.c_str());
    zlog::eprintf("\n");
    return false;
  };
  CHECK(is("Hello world", V{"Hello", " world"}), "words");
  CHECK(is("in 2026", V{"in", " ", "2", "0", "2", "6"}), "each digit alone");
  CHECK(is("a;\n\nb", V{"a", ";", "\n", "\n", "b"}), "line ends alone, not with the signs before them");
  CHECK(is("a  \n  b", V{"a", "  \n ", " b"}), "a run of blanks with a line end inside");
  CHECK(is("\n  b", V{"\n", " ", " b"}), "a line end first");
  CHECK(is("x.y (z)", V{"x", ".y", " (", "z", ")"}), "signs");
  CHECK(is("\xE4\xBD\xA0\xE5\xA5\xBD""a", V{"\xE4\xBD\xA0\xE5\xA5\xBD", "a"}), "CJK runs");
}

static void test_template() {
  const std::string B = spark::kBos, E = spark::kEos;
  const std::string sys = B + "<|System|>\nyou are a helpful assistant.";
  const std::string think = "\n`thinking_effort` guides on how much to think in your thinking channel (not including "
                            "the response channel), supported values include `low` and `high`.\nNow the system is "
                            "invoked with `thinking_effort=";
  ChatOptions on, off;
  off.enable_thinking = false;
  Json msgs = Json::parse(R"([{"role":"user","content":"Hello"}])");
  CHECK(spark::render(msgs, Json(), on) == sys + think + "high`." + E + B + "<|User|>Hello" + E + B + "<|Bot|><think>",
        "thinking on, high");
  on.reasoning_effort = "low";
  CHECK(spark::render(msgs, Json(), on) == sys + think + "low`." + E + B + "<|User|>Hello" + E + B + "<|Bot|><think>",
        "thinking low");
  CHECK(spark::render(Json::parse(R"([{"role":"assistant","reasoning":"R","content":"C"}])"), Json(), off) ==
            sys + E + B + "<|Bot|><think>R</think>C" + E + B + "<|Bot|></think>", "reasoning under its other name");
  CHECK(spark::render(msgs, Json(), off) == sys + E + B + "<|User|>Hello" + E + B + "<|Bot|></think>", "thinking off");
  const Json tools = Json::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}])");
  msgs = Json::parse(R"([
    {"role":"system","content":"Be brief."},
    {"role":"user","content":[{"type":"text","text":"Go"}]},
    {"role":"assistant","reasoning_content":"R","content":"C",
     "tool_calls":[{"function":{"name":"f","arguments":"{\"a\":\"x\",\"n\":[1,2]}"}}]},
    {"role":"tool","content":"one"},{"role":"tool","content":"two"},
    {"role":"system","content":"Later."},
    {"role":"assistant","content":"Done"}])");
  CHECK(spark::render(msgs, tools, off) ==
            sys + "\n\n## Tools\nYou have access to the following functions:\n<tools>\n"
                  R"({"name":"f","parameters":{"type":"object"}})" "\n</tools>\n\nBe brief." + E +
                B + "<|User|>Go" + E +
                B + "<|Bot|><think>R</think>C<tool_call>f<arg_key>a</arg_key><arg_value>x</arg_value>"
                    "<arg_key>n</arg_key><arg_value>[1, 2]</arg_value></tool_call>" + E +
                B + "<|Tool|><tool_response>one</tool_response><tool_response>two</tool_response>" + E +
                B + "<|System|>\nLater." + E + B + "<|Bot|></think>Done" + E + B + "<|Bot|></think>",
        "tools, turns and results");
}

static void test_calls() {
  const Json tools = Json::parse(R"([
    {"type":"function","function":{"name":"write","parameters":{"type":"object","required":["path","text"],"properties":
      {"path":{"type":"string"},"text":{"type":"string"},"n":{"type":"integer"},"opts":{"type":"array"}}}}},
    {"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}])");
  // (values keep their own newlines, and Qwen's tags inside a value are text)
  const std::string body = "\n</parameter>\n<parameter=x>\nline\n";
  const std::string call = "write<arg_key>path</arg_key><arg_value>a.txt</arg_value><arg_key>text</arg_key>"
                           "<arg_value>" + body + "</arg_value><arg_key>n</arg_key><arg_value>12</arg_value>"
                           "<arg_key>opts</arg_key><arg_value>[1, {\"a\": \"b\"}]</arg_value></tool_call>";
  const std::string text = "Thinking.</think>Now:<tool_call>" + call + "<tool_call>now</tool_call>";
  chat::OutputParser p(true, tools, kArgKeyTags);
  const auto calls = p.tool_calls(text);
  CHECK(calls.size() == 2 && calls[0].name == "write" && calls[1].name == "now", "two calls");
  if (calls.size() == 2) {
    CHECK(calls[0].arguments["path"].str() == "a.txt" && calls[0].arguments["text"].str() == body,
          "strings as written");
    CHECK(calls[0].arguments["n"].is_number() && calls[0].arguments["opts"].is_array(), "typed values");
    CHECK(calls[1].arguments.dump() == "{}", "a call without parameters");
  }
  // streamed a byte at a time: the reasoning and content add up, each call's arguments only grow, up to the whole
  std::string r, c;
  std::vector<std::string> args(2);
  for (size_t n = 1; n <= text.size(); ++n) {
    std::string dr, dc;
    p.update(text.substr(0, n), n == text.size(), dr, dc);
    r += dr, c += dc;
    const auto pc = p.partial_tool_calls(text.substr(0, n), n == text.size());
    CHECK(pc.size() <= 2, "no more calls than written");
    for (size_t i = 0; i < pc.size() && i < 2; ++i) {
      CHECK(pc[i].name == (i ? "now" : "write"), "a name is sent whole");
      CHECK(pc[i].args.compare(0, args[i].size(), args[i]) == 0, "the arguments only grow");
      args[i] = pc[i].args;
    }
  }
  CHECK(r == "Thinking." && c == "Now:", "reasoning and content");
  Json a;
  CHECK(Json::try_parse(args[0], a) && a["text"].str() == body && a["opts"].size() == 2, "streamed arguments");
  CHECK(args[1] == "{}", "streamed call without parameters");
  // a call that ends a reasoning never closed
  CHECK(chat::calls_at_end("Hm.<tool_call>now</tool_call>", tools, true, kArgKeyTags) == 3, "a call in the reasoning");
  CHECK(chat::calls_at_end("Hm.<tool_call>nope</tool_call>", tools, true, kArgKeyTags) == std::string::npos,
        "not a tool");

  // the constraint: every start of a good call is PARTIAL, the whole one DONE, with and without the step's memo
  tcon::QwenCall con(tools, kArgKeyTags), memo(tools, kArgKeyTags);
  for (size_t n = 0; n < call.size(); ++n) {
    CHECK(con.check(call.substr(0, n)) == tcon::PARTIAL, "a good call's start");
    memo.set_prefix(call.substr(0, n));
    CHECK(memo.check(call.substr(0, n + 1)) == (n + 1 == call.size() ? tcon::DONE : tcon::PARTIAL), "with the memo");
  }
  CHECK(con.check(call) == tcon::DONE && con.check("now</tool_call>") == tcon::DONE, "good calls");
  for (const char* bad : {"nope<", "write</tool_call>", "write<arg_key>zz<", "write<arg_key>path</arg_key>x",
                          "write<arg_key>n</arg_key><arg_value>x", "<function=write>",
                          "write<arg_key>path</arg_key><arg_value>a</arg_value></tool_call>"})
    CHECK(con.check(bad) == tcon::FAIL, bad);
  // tool_choice names "get", another tool's name goes on from it: held to the one tool (ToolCon::only)
  {
    const Json two = Json::parse(R"([{"function":{"name":"get","parameters":{"type":"object"}}},
                                     {"function":{"name":"get_all","parameters":{"type":"object"}}}])");
    tcon::QwenCall any(two, kArgKeyTags), one(two, kArgKeyTags);
    one.only("get");
    CHECK(any.check("get_all</tool_call>") == tcon::DONE && any.check("get</tool_call>") == tcon::DONE, "either tool");
    CHECK(one.check("get") == tcon::PARTIAL && one.check("get</tool_call>") == tcon::DONE, "the forced tool");
    one.set_prefix("get");  // (as the server: the forced name read, then each candidate token)
    CHECK(one.check("get_") == tcon::FAIL && one.check("get_all</tool_call>") == tcon::FAIL, "not the longer name");
    CHECK(one.check("get</tool_call>") == tcon::DONE && !one.empty(), "the forced tool, with the memo");
    // (both tools, "get" written: the candidate that ends the name must not hold it for the candidate that goes on)
    any.set_prefix("get");
    CHECK(any.check("get<") == tcon::PARTIAL && any.check("get</") == tcon::PARTIAL, "the name ended by a candidate");
    CHECK(any.check("get_all") == tcon::PARTIAL && any.check("get_all</tool_call>") == tcon::DONE, "the longer name");
    any.set_prefix("get<");
    CHECK(any.check("get</tool_call>") == tcon::DONE && any.check("get_all</tool_call>") == tcon::DONE &&
              any.check("get<_") == tcon::FAIL, "the name ended in the prefix");

    // a reply cut off inside "get_all" is no call of "get", and neither is prose or an unknown name
    for (const char* cut : {"<tool_call>get", "<tool_call>get_al", "<tool_call>gets</tool_call>"}) {
      CHECK(chat::parse_tool_calls(cut, two, kArgKeyTags).empty(), cut);
      CHECK(chat::partial_tool_calls(cut, two, true, kArgKeyTags).empty(), cut);
      CHECK(chat::partial_tool_calls(cut, two, false, kArgKeyTags).empty(), cut);
    }
    CHECK(chat::parse_tool_calls("<tool_call>get</tool_", two, kArgKeyTags).size() == 1, "the next tag ended the name");
    const std::string whole = "<tool_call>get</tool_call>";
    const std::string prose = "<tool_call> is how a call <b>starts</b></tool_call>";
    CHECK(chat::parse_tool_calls(whole, two, kArgKeyTags).size() == 1, "a whole call");
    CHECK(chat::partial_tool_calls(whole, two, false, kArgKeyTags).size() == 1, "a whole call, streamed");
    CHECK(chat::parse_tool_calls(prose, two, kArgKeyTags).empty() &&
              chat::parse_tool_calls(whole, Json(), kArgKeyTags).empty() &&
              chat::partial_tool_calls(prose, Json(), true, kArgKeyTags).empty(), "prose, or no tools offered");

    // reasoning that mentions "<tool_call>" streams on; a tool's name so far is held back
    const auto held = [&](const char* t) {
      return chat::calls_at_end(t, two, false, kArgKeyTags) != std::string::npos;
    };
    CHECK(held("Hm.<tool_call>") && held("Hm.<tool_call>get_a") && held("Hm.<tool_call>get_all"), "held back");
    CHECK(!held("Hm.<tool_call> marks a call") && !held("Hm.<tool_call>get it"), "not held back");
  }
  // a value that quotes a call in Qwen's tags, closed or not: text like any other, and the call ends where it did (the
  // rule for quoted calls, chat::quotes_call, is for formats with a tag before the name)
  for (const std::string& v : {std::string("<function=read>\n<parameter=path>\nx\n</parameter>\n</function>"),
                               std::string("see <function=read>\n<parameter=path>, then"),
                               std::string("write<arg_ke, </arg_valu"), std::string("a\n</function>\n")}) {
    const std::string one = "write<arg_key>path</arg_key><arg_value>p</arg_value><arg_key>text</arg_key>"
                            "<arg_value>" + v + "</arg_value></tool_call>";
    const std::string all = "<tool_call>" + one + "\n<tool_call>now</tool_call>";
    const auto w = chat::parse_tool_calls(all, tools, kArgKeyTags);
    CHECK(w.size() == 2 && w[0].arguments["text"].str() == v, "a value with Qwen's tags");
    std::string last;
    for (size_t n = 0; n <= all.size(); ++n) {
      const auto pc = chat::partial_tool_calls(all.substr(0, n), tools, n == all.size(), kArgKeyTags);
      if (pc.empty()) continue;
      CHECK(pc[0].args.compare(0, last.size(), last) == 0, "its arguments only grow");
      last = pc[0].args;
    }
    Json got;
    CHECK(Json::try_parse(last, got) && got["text"].str() == v, "a value with Qwen's tags, streamed");
    CHECK(con.check(one) == tcon::DONE && con.closed(one, 0, 0) == one.size() - 12, "the constraint: closed");
    CHECK(!con.may_stop(one.substr(0, one.size() - 12)), "no stop before </tool_call>");
  }
  CHECK(con.special_ok("<arg_key>") && con.special_ok("</arg_value>") && !con.special_ok("<think>"), "tag tokens");
  CHECK(!tcon::QwenCall(tools).special_ok("<parameter="), "Qwen's tags are no tokens");
}

static void test_json_tool_calls() {
  const Json tools = Json::parse(R"([
    {"type":"function","function":{"name":"write","parameters":{"type":"object","required":["path","text"],"properties":
      {"path":{"type":"string"},"text":{"type":"string"},"n":{"type":"integer"},"opts":{"type":"array"},
       "mode":{"type":"string","enum":["a","b"]}},"additionalProperties":false}}},
    {"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}])");
  chat::OutputParser qwen(true, tools);
  const std::string close = "</tool_call>";

  // Valid JSON calls (object args, JSON-string args, parameters alias, and no-arg tool)
  {
    const std::string t1 = "ok</think>\n<tool_call>\n{\"name\":\"write\",\"arguments\":{\"path\":\"a.txt\","
                           "\"text\":\"hi\",\"n\":3,\"opts\":[1,2],\"mode\":\"a\"}}\n" + close;
    const auto c1 = qwen.tool_calls(t1);
    const auto p1 = qwen.partial_tool_calls(t1, true);
    CHECK(c1.size() == 1 && c1[0].name == "write" && c1[0].arguments["path"].str() == "a.txt" &&
              c1[0].arguments["n"].as_int() == 3 && c1[0].arguments["opts"].size() == 2 && p1.size() == 1 &&
              p1[0].done, "valid JSON tool call");

    const std::string t2 = "ok</think>\n<tool_call>{\"name\":\"write\","
                           "\"arguments\":\"{\\\"path\\\":\\\"s.txt\\\",\\\"text\\\":\\\"v\\\"}\"}" + close;
    const auto c2 = qwen.tool_calls(t2);
    CHECK(c2.size() == 1 && c2[0].arguments["path"].str() == "s.txt", "JSON-string arguments");

    const std::string t3 = "ok</think>\n<tool_call>{\"name\":\"write\","
                           "\"parameters\":{\"path\":\"p.txt\",\"text\":\"ok\"}}" + close;
    const auto c3 = qwen.tool_calls(t3);
    CHECK(c3.size() == 1 && c3[0].arguments["path"].str() == "p.txt", "parameters alias");

    const std::string t4 = "ok</think>\n<tool_call>{\"name\":\"now\"}" + close;
    const auto c4 = qwen.tool_calls(t4);
    CHECK(c4.size() == 1 && c4[0].name == "now" && c4[0].arguments.dump() == "{}", "no-required tool omits args");

    const std::string unclosed_now = "Need time.\n<tool_call>{\"name\":\"now\"}" + close;
    CHECK(qwen.tool_calls(unclosed_now).size() == 1 && qwen.reasoning_text(unclosed_now) == "Need time.",
          "unclosed reasoning no-required JSON call");
  }

  // Review point 1: missing required arguments or unknown top-level arg key rejected
  for (const std::string& bad : {
           std::string("<tool_call>{\"name\":\"write\",\"args\":{\"path\":\"a\",\"text\":\"b\"}}") + close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{}}") + close,
           std::string("<tool_call>{\"name\":\"write\"}") + close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\"}}") + close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":null}") + close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"b\"},"
                       "\"parameters\":{\"path\":\"a\",\"text\":\"b\"}}") + close,
           std::string("<tool_call>{\"name\":\"nope\",\"arguments\":{}}") + close}) {
    const std::string post = "ok</think>\n" + bad;
    const std::string unclosed = "Thinking.\n" + bad;
    CHECK(qwen.tool_calls(post).empty() && qwen.partial_tool_calls(post, true).empty(), bad.c_str());
    CHECK(qwen.tool_calls(unclosed).empty() && qwen.partial_tool_calls(unclosed, true).empty(), bad.c_str());
  }

  // Review point 2: <function=...> inside a JSON string never turns into another tool call
  {
    const std::string nested1 = "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\","
                                "\"text\":\"<function=f>\"}}" + close;
    const std::string nested2 = "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\","
                                "\"text\":\"<function=now></function>\"}}" + close;
    const std::string bad_nested = "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":7,"
                                   "\"text\":\"<function=now></function>\"}}" + close;
    for (const std::string& blk : {nested1, nested2}) {
      for (const std::string& full : {std::string("ok</think>\n") + blk, std::string("Thinking.\n") + blk}) {
        const auto tc = qwen.tool_calls(full);
        const auto pc = qwen.partial_tool_calls(full, true);
        CHECK(tc.size() == 1 && tc[0].name == "write" && pc.size() == 1 && pc[0].name == "write",
              "JSON <function=...> kept as string");
      }
    }
    CHECK(qwen.tool_calls(std::string("ok</think>\n") + bad_nested).empty(), "invalid JSON hides <function=>");
    CHECK(qwen.partial_tool_calls(std::string("ok</think>\n") + bad_nested, true).empty(),
          "invalid JSON hides <function=> (partial)");
    CHECK(qwen.tool_calls(std::string("Thinking.\n") + bad_nested).empty(),
          "invalid JSON in unclosed reasoning hides <function=>");
    CHECK(qwen.tool_calls(std::string("ok</think>\n") + bad_nested +
                          "<tool_call>{\"name\":\"now\"}" + close).size() == 1,
          "skips invalid JSON block cleanly");
  }

  // Review point 3: </tool_call> inside a JSON string does not end the block early (whole and byte-streamed)
  {
    const std::string want = "before " + close + " after";
    const std::string one = "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"before " +
                            close + " after\"}}" + close;
    const std::string two = one + "\n<tool_call>{\"name\":\"now\"}" + close;
    for (const std::string& full : {std::string("ok</think>\n") + two, std::string("Thinking.\n") + two}) {
      const auto tc = qwen.tool_calls(full);
      CHECK(tc.size() == 2 && tc[0].name == "write" && tc[0].arguments["text"].str() == want && tc[1].name == "now",
            "JSON string containing </tool_call>");
    }
    const std::string bad_inner = "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":7,\"text\":\"x " + close +
                                  " <function=now></function>\"}}" + close + "<tool_call>{\"name\":\"now\"}" + close;
    const auto skipped = qwen.tool_calls("ok</think>\n" + bad_inner);
    CHECK(skipped.size() == 1 && skipped[0].name == "now", "invalid JSON with inner </tool_call> skipped whole");

    // Byte-by-byte streaming on unclosed reasoning: no <tool_call> leak into reasoning_content
    const std::string stream_src = "Thinking.\n" + two;
    chat::OutputParser sp(true, tools);
    std::string r_acc, c_acc, dr, dc;
    for (size_t n = 1; n <= stream_src.size(); ++n) {
      const std::string pref = stream_src.substr(0, n);
      sp.update(pref, n == stream_src.size(), dr, dc);
      r_acc += dr;
      c_acc += dc;
      const auto pc = sp.partial_tool_calls(pref, n == stream_src.size());
      if (n < stream_src.size()) CHECK(pc.size() <= 2, "streamed count bounded");
    }
    CHECK(chat::trim(r_acc) == "Thinking." && c_acc.empty() && r_acc.find("<tool_call>") == std::string::npos,
          "unclosed JSON with inner </tool_call> streamed cleanly");
    const auto tail_reason = "Thinking.\n" + one + " still thinking";
    CHECK(qwen.tool_calls(tail_reason).empty() && qwen.reasoning_text(tail_reason) == chat::trim(tail_reason),
          "JSON block followed by reasoning stays reasoning");
  }

  // Review point 4: schema types, enum, and additionalProperties enforced
  for (const std::string& bad : {
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":7,\"text\":\"x\"}}") + close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"x\",\"n\":\"3\"}}") +
               close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"x\",\"n\":3.5}}") +
               close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"x\",\"opts\":\"x\"}}") +
               close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"x\",\"mode\":\"c\"}}") +
               close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"x\",\"zz\":1}}") +
               close,
           std::string("<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"a\",\"text\":\"x\"},\"extra\":1}") +
               close,
           std::string("<tool_call>{\"name\":\"now\",\"arguments\":{\"x\":1}}") + close}) {
    CHECK(qwen.tool_calls("ok</think>\n" + bad).empty(), bad.c_str());
    CHECK(qwen.tool_calls("Thinking.\n" + bad).empty(), bad.c_str());
  }

  // Spark-X (no g.func): JSON fallback stays disabled
  CHECK(chat::parse_tool_calls("<tool_call>{\"name\":\"now\"}" + close, tools, kArgKeyTags).empty(),
        "no JSON fallback without g.func");
}

int main() {
  test_split();
  test_template();
  test_calls();
  test_json_tool_calls();
  if (g_fail) {
    zlog::eprintf("test_spark: %d failure(s)\n", g_fail);
    return 1;
  }
  printf("test_spark: all passed\n");
  return 0;
}
