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

#include <string>

namespace foxburrow {

struct Gemma4ChatOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = false;      // template default
    bool preserve_thinking = true;     // template default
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

}  // namespace foxburrow
