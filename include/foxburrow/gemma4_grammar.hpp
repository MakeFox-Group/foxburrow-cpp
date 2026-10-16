#pragma once

// Structured output and tool calls for the Gemma 4 engine (LLM_DESIGN §5.6):
// response formats and tool-call syntax compiled by xgrammar into grammars
// over the model's tokens. The engine keeps one matcher per constrained
// sequence and masks every sampled token with it.

#include "foxburrow/gemma4_tokenizer.hpp"

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace foxburrow::gemma4 {

// A grammar the answer must stay inside, and the tokens that may end the
// answer once the grammar is complete.
struct Constraint {
    xgrammar::CompiledGrammar grammar;
    std::vector<std::int32_t> stop_tokens;
    // The thought channel may come first, unconstrained (a response format
    // with thinking on); the grammar applies from the first token after it.
    bool thought_first = false;
};

// tool_choice: may call (auto), must not call (none), must call (required,
// or one named function).
enum class ToolChoice { Auto, None, Required };

// Compiles grammars over one tokenizer's vocabulary. Safe to call from any
// thread. Compiled grammars are cached by their source, so the bot's fixed
// schemas and tool lists are compiled once.
//
// Two vocabularies are prepared:
// - For response formats, the special tokens (turn, channel, tool-call and
//   image markers) are empty strings, which xgrammar never allows: a JSON
//   answer cannot contain "<|turn>" as a token, only as the characters of a
//   string.
// - For tool calls, which Gemma writes with special tokens (<|tool_call>,
//   <|"|> around every string), the grammar names those tokens by id, so they
//   are given text of their own (private-use characters no grammar of ours
//   allows as text) and are otherwise ordinary tokens.
class GrammarCompiler {
public:
    explicit GrammarCompiler(const Gemma4Tokenizer& tokenizer);

    // response_format {"type": "json_object"}: any JSON object, as vLLM serves it.
    Constraint json_object(bool thinking);
    // response_format {"type": "json_schema"}: `schema` is the schema as JSON
    // text. Throws std::invalid_argument with xgrammar's reason when the
    // schema cannot be compiled.
    Constraint json_schema(const std::string& schema, bool thinking);
    // Tool calls in Gemma's syntax, each call's arguments held to its tool's
    // parameter schema. `tools` is the request's OpenAI tool list; `only`
    // names the one function a tool_choice object forces, or is empty.
    // Throws std::invalid_argument for a tool list it cannot express.
    Constraint tool_calls(const nlohmann::ordered_json& tools, ToolChoice choice, const std::string& only);

    // The EBNF tool_calls compiles: for tests and the log.
    static std::string tool_call_ebnf(const nlohmann::ordered_json& tools, ToolChoice choice, const std::string& only);

    // int32 words in one token bitmask.
    static std::int32_t bitmask_words();

private:
    std::unique_ptr<xgrammar::GrammarCompiler> text_;
    std::unique_ptr<xgrammar::GrammarCompiler> tokens_;
};

}  // namespace foxburrow::gemma4
