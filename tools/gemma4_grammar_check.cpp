// gemma4_grammar_check — the structured-output and tool-call grammars on real
// token sequences, without a card: each case's text is tokenized as the model
// would write it and fed to a matcher token by token. An accepted case must
// have every token inside the mask before it and be complete at the end; a
// refused case must be refused somewhere. Prints the mask time per token.
//
//   gemma4_grammar_check <model dir> <tools.json>
//
// tools.json is an OpenAI tool list (the bot's, for the real check).

#include "foxburrow/gemma4_grammar.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace foxburrow;
using namespace foxburrow::gemma4;
using Json = nlohmann::ordered_json;

namespace {

struct Result {
    bool accepted = false;
    std::size_t at = 0;            // the first refused token, when refused
    double mask_us = 0;            // mean time to fill one mask
};

Result run(const Constraint& c, const std::vector<std::int32_t>& ids) {
    xgrammar::GrammarMatcher m(c.grammar, std::vector<int>(c.stop_tokens.begin(), c.stop_tokens.end()));
    std::vector<std::int32_t> mask(static_cast<std::size_t>(GrammarCompiler::bitmask_words()));
    std::int64_t shape[1] = {static_cast<std::int64_t>(mask.size())};
    DLTensor t{};
    t.data = mask.data();
    t.device = DLDevice{kDLCPU, 0};
    t.ndim = 1;
    t.dtype = xgrammar::GetBitmaskDLType();
    t.shape = shape;
    Result r;
    double total = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool masked = m.FillNextTokenBitmask(&t);
        total += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        const auto id = ids[i];
        const bool allowed = !masked || ((static_cast<std::uint32_t>(mask[static_cast<std::size_t>(id) / 32]) >> (id % 32)) & 1u);
        if (!allowed || !m.AcceptToken(id)) {
            r.at = i;
            r.mask_us = total / static_cast<double>(i + 1);
            return r;
        }
    }
    r.accepted = m.IsTerminated() || m.IsCompleted();
    r.at = ids.size();
    r.mask_us = ids.empty() ? 0 : total / static_cast<double>(ids.size());
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: gemma4_grammar_check <model dir> <tools.json>\n";
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    const auto tok = Gemma4Tokenizer::load(dir / "tokenizer.json");
    Json tools;
    std::ifstream(argv[2]) >> tools;
    GrammarCompiler compiler(tok);

    const std::string q = "<|\"|>";
    struct Case { std::string what; Constraint c; std::string text; bool expect; };
    std::vector<Case> cases;
    const auto t0 = std::chrono::steady_clock::now();
    const auto autoc = compiler.tool_calls(tools, ToolChoice::Auto, "");
    const auto req = compiler.tool_calls(tools, ToolChoice::Required, "");
    const auto named = compiler.tool_calls(tools, ToolChoice::Required, "GenerateImage");
    const auto none = compiler.tool_calls(tools, ToolChoice::None, "");
    std::cout << "tool grammars compiled in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s; sizes auto "
              << autoc.grammar.MemorySizeBytes() / 1024 << " KiB, required " << req.grammar.MemorySizeBytes() / 1024
              << " KiB, none " << none.grammar.MemorySizeBytes() / 1024 << " KiB\n";

    // Schemas the converter must refuse with a reason (a 400), never a crash.
    bool refusals_ok = true;
    auto must_refuse = [&](const char* what, const char* parameters) {
        const auto t = Json::parse(R"([{"type": "function", "function": {"name": "f", "parameters": )" + std::string(parameters) + "}}]");
        try {
            compiler.tool_calls(t, ToolChoice::Auto, "");
            std::cout << "FAIL refused schema accepted: " << what << "\n";
            refusals_ok = false;
        } catch (const std::invalid_argument& e) {
            std::cout << "ok   refused (" << what << "): " << e.what() << "\n";
        }
    };
    must_refuse("minItems not an integer", R"({"type":"object","properties":{"a":{"type":"array","minItems":"2"}}})");
    must_refuse("maxItems below minItems", R"({"type":"object","properties":{"a":{"type":"array","minItems":2,"maxItems":0}}})");
    must_refuse("maxLength below minLength", R"({"type":"object","properties":{"a":{"type":"string","minLength":5,"maxLength":2}}})");
    must_refuse("$ref", R"({"type":"object","properties":{"a":{"$ref":"#/$defs/x"}}})");

    const std::string gen_call = "<|tool_call>call:GenerateImage{Height:768,LORAs:[" + q + "fluffy" + q + "],Prompt:" + q
                                 + "a red fox, snow, dusk" + q + ",Width:640}<tool_call|>";
    const std::string lora_call = "<|tool_call>call:SearchLORAs{keywords:[" + q + "fox" + q + "," + q + "snow" + q
                                  + "]}<tool_call|>";
    const std::string gen = gen_call + "<|tool_response>", lora = lora_call + "<|tool_response>";
    cases.push_back({"auto: plain answer", autoc, "Sure, here is a fox for you.<turn|>", true});
    cases.push_back({"auto: text then a call", autoc, "Let me draw that." + gen, true});
    cases.push_back({"auto: two calls", autoc, lora_call + gen, true});
    cases.push_back({"auto: thinking then a call", autoc, "<|channel>thought\nThe user wants a fox.<channel|>" + lora, true});
    cases.push_back({"auto: string escaped JSON-style", autoc, "<|tool_call>call:SearchLORAs{keywords:[\"fox\"]}<tool_call|>", false});
    cases.push_back({"auto: unknown tool", autoc, "<|tool_call>call:DeleteEverything{}<tool_call|>", false});
    cases.push_back({"auto: missing required key", autoc, "<|tool_call>call:GenerateImage{Width:640}<tool_call|>", false});
    cases.push_back({"auto: key out of order", autoc,
                     "<|tool_call>call:GenerateImage{Prompt:" + q + "fox" + q + ",Height:768}<tool_call|>", false});
    cases.push_back({"auto: unknown key", autoc,
                     "<|tool_call>call:GenerateImage{Prompt:" + q + "fox" + q + ",Style:" + q + "x" + q + "}<tool_call|>", false});
    cases.push_back({"auto: string for integer", autoc,
                     "<|tool_call>call:GenerateImage{Height:" + q + "768" + q + ",Prompt:" + q + "fox" + q + "}<tool_call|>", false});
    cases.push_back({"auto: special token inside a string", autoc,
                     "<|tool_call>call:SendAdminMessage{Message:" + q + "hi <|turn> there" + q + "}<tool_call|>", false});
    cases.push_back({"required: a call", req, lora, true});
    cases.push_back({"required: thinking then a call", req, "<|channel>thought\nok<channel|>" + gen, true});
    cases.push_back({"required: plain answer refused", req, "Sure.<turn|>", false});
    cases.push_back({"named: that tool", named, gen, true});
    cases.push_back({"named: another tool refused", named, lora, false});
    cases.push_back({"named: a second call refused", named, gen_call + gen, false});
    cases.push_back({"required: two calls", req, lora_call + gen, true});
    cases.push_back({"none: plain answer", none, "No tools needed.<turn|>", true});
    cases.push_back({"none: a call refused", none, lora, false});
    cases.push_back({"none: <|tool_response> refused", none, "Sure.<|tool_response>", false});

    const auto schema = R"({"type":"object","properties":{"prompt":{"type":"string"},"negative_prompt":{"type":"string"}},
                            "required":["prompt","negative_prompt"],"additionalProperties":false})";
    const auto js = compiler.json_schema(schema, false);
    const auto jt = compiler.json_schema(schema, true);
    cases.push_back({"json_schema", js, R"({"prompt": "a fox", "negative_prompt": "blurry"})" "<turn|>", true});
    cases.push_back({"json_schema: missing key", js, R"({"prompt": "a fox"})" "<turn|>", false});
    cases.push_back({"json_schema: special token in a string", js,
                     R"({"prompt": "a <|turn> fox", "negative_prompt": ""})" "<turn|>", false});
    cases.push_back({"json_object", compiler.json_object(false), R"({"capital": "Paris"})" "<turn|>", true});
    cases.push_back({"json_object: not an object", compiler.json_object(false), R"(["Paris"])" "<turn|>", false});
    // With thinking on, the engine lets the thought channel through before the
    // grammar starts (thought_first); here the answer part alone is checked.
    cases.push_back({"json_schema, thinking (answer part)", jt, R"({"prompt": "x", "negative_prompt": "y"})" "<turn|>", true});
    cases.push_back({"json_schema: runaway whitespace refused", js,
                     "{" + std::string(100, '\n') + R"("prompt": "x", "negative_prompt": "y"})" "<turn|>", false});
    std::cout << "compiled size: json_schema " << js.grammar.MemorySizeBytes() / 1024 << " KiB\n";

    // Required keys without declared properties: those keys, any value.
    const auto loose = compiler.tool_calls(
        Json::parse(R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["x"]}}}])"),
        ToolChoice::Auto, "");
    cases.push_back({"required key, no properties", loose, "<|tool_call>call:f{x:1}<tool_call|><|tool_response>", true});
    cases.push_back({"required key, no properties: missing", loose, "<|tool_call>call:f{}<tool_call|><|tool_response>", false});

    bool ok = refusals_ok;
    for (const auto& c : cases) {
        const auto ids = tok.encode(c.text);
        const auto r = run(c.c, ids);
        const bool pass = r.accepted == c.expect;
        ok = ok && pass;
        std::cout << (pass ? "ok   " : "FAIL ") << c.what << ": " << (r.accepted ? "accepted" : "refused") << " ("
                  << ids.size() << " tokens";
        if (!r.accepted && r.at < ids.size())
            std::cout << ", refused at " << r.at << " '" << tok.piece_text(ids[r.at]) << "'";
        std::cout << ", mask " << r.mask_us << " us/token)\n";
    }
    std::cout << (ok ? "all cases pass\n" : "SOME CASES FAIL\n");
    return ok ? 0 : 1;
}
