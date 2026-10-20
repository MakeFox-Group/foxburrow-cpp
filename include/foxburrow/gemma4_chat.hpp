#pragma once

// Gemma 4 chat prompt: the checkpoint's chat_template.jinja, ported by hand.
//
// The output must equal the reference render byte for byte (LLM_DESIGN §2B,
// §8): a prompt that is merely close degrades tool calling and reasoning with
// no error anywhere. Two layers reproduce the reference:
//
//   normalize_chat_messages()  what vLLM's chat front end hands the template:
//                              content as a list of {type:text}/{type:image}
//                              parts (the template iterates content, so vLLM
//                              uses its "openai" content format), tool
//                              results' text parts joined with '\n',
//                              tool-call `arguments` strings decoded into
//                              objects, `reasoning` kept on assistant turns.
//   render_chat_prompt()       the template itself, with Jinja/Python
//                              semantics where they show: `trim` is
//                              str.strip(), `dictsort` is case-insensitive
//                              and stable, numbers print as Python prints
//                              them.
//
// The messages are ordered JSON on purpose: the reference iterates objects in
// insertion order wherever it does not sort them.
//
// Deliberate differences from vLLM, both in normalize_chat_messages():
//   - image_embeds parts render as images (vLLM refuses them for Gemma 4);
//   - an assistant message's earlier reasoning is taken from `reasoning`,
//     `reasoning_content` or OpenRouter's `reasoning_details` (vLLM reads only
//     `reasoning`), so the bot's replayed reasoning reaches the template.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow {

class Gemma4Tokenizer;

struct Gemma4ChatOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = false;      // template default
    // The shipped template's default is true (every tool-call turn's thinking replayed); Google's Gemma 4 prompt
    // formatting strips thoughts between turns and keeps them only between the function calls of the turn
    // under way (after the last user message), which false gives. A request asks for true by
    // chat_template_kwargs.preserve_thinking (llm_http.cpp).
    bool preserve_thinking = false;
};

// OpenAI request messages -> the reference's template input. Throws
// std::invalid_argument on a shape the reference also refuses.
nlohmann::ordered_json normalize_chat_messages(const nlohmann::ordered_json& messages);

// `tools` is the request's tool list (null or empty for none). The result
// starts with "<bos>" and contains one "<|image|>" per image, to be expanded
// to that image's soft tokens after tokenisation.
std::string render_chat_prompt(const nlohmann::ordered_json& normalized_messages,
                               const nlohmann::ordered_json& tools,
                               const Gemma4ChatOptions& options);

// Python's str(x) for a JSON value: what `{{ x }}` prints.
std::string python_str(const nlohmann::ordered_json& value);
// Python's str.strip(): Unicode whitespace from both ends.
std::string python_strip(const std::string& s);

// Gemma's value syntax (§2B: strings between <|"|> markers, bare or quoted
// keys, true/false/null, nested {} and []) parsed into JSON, starting at
// `pos`, which is left after the value. Throws std::invalid_argument.
nlohmann::ordered_json parse_gemma_value(std::string_view text, std::size_t& pos);

struct Gemma4ToolCall {
    std::string name;
    nlohmann::ordered_json arguments;   // an object
};

// The model's output, split as it streams: reasoning (the thinking channel),
// content, and tool calls. It reads token ids, not text, because a literal
// "<|channel>" in the text and the special token decode to the same
// characters; only the id tells them apart. Each segment has its own decoder,
// so a character split across byte pieces never straddles a segment edge.
class Gemma4OutputParser {
public:
    explicit Gemma4OutputParser(const Gemma4Tokenizer& tokenizer);
    ~Gemma4OutputParser();

    struct Delta {
        std::string reasoning;
        std::string content;
        std::vector<Gemma4ToolCall> calls;
        bool empty() const { return reasoning.empty() && content.empty() && calls.empty(); }
    };
    Delta push(std::int32_t id);
    // End of output: flushes held bytes. A tool call left open is malformed;
    // its raw text is returned as content rather than dropped.
    Delta finish();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace foxburrow
