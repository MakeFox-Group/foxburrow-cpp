// gemma4_text_check — the Gemma 4 tokenizer and chat template, one JSON line
// per case, for comparison with tools/llm/gemma4_text_reference.py.
//
//   gemma4_text_check <model dir> < cases.jsonl > ours.jsonl
//
// Each input line is one of:
//   {"text": "..."}                          -> {"ids": [...]}
//   {"decode": [ids...]}                     -> {"text": "...", "stream": "..."}
//   {"messages": [...], "tools": [...],      -> {"prompt": "...", "ids": [...]}
//    "enable_thinking": false,
//    "add_generation_prompt": true}
// A case that fails prints {"error": "..."}; the reference prints the same
// for a case it refuses, so refusals are compared too.

#include "foxburrow/gemma4_chat.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: gemma4_text_check <model dir> < cases.jsonl\n";
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    const auto tokenizer = foxburrow::Gemma4Tokenizer::load(dir / "tokenizer.json");

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        nlohmann::ordered_json out;
        try {
            const auto in = nlohmann::ordered_json::parse(line);
            if (in.contains("text")) {
                out["ids"] = tokenizer.encode(in["text"].get<std::string>());
            } else if (in.contains("decode")) {
                const auto ids = in["decode"].get<std::vector<std::int32_t>>();
                out["text"] = tokenizer.decode(ids, false);
                foxburrow::Gemma4Tokenizer::StreamDecoder stream(tokenizer, false);
                std::string streamed;
                for (const auto id : ids) streamed += stream.push(id);
                streamed += stream.finish();
                out["stream"] = streamed;
            } else {
                foxburrow::Gemma4ChatOptions options;
                options.enable_thinking = in.value("enable_thinking", false);
                options.add_generation_prompt = in.value("add_generation_prompt", true);
                // (the reference template's default, which this check compares against; the endpoint's is false)
                options.preserve_thinking = in.value("preserve_thinking", true);
                const auto messages = foxburrow::normalize_chat_messages(in.at("messages"));
                const auto tools = in.contains("tools") ? in["tools"] : nlohmann::ordered_json();
                const auto prompt = foxburrow::render_chat_prompt(messages, tools, options);
                out["prompt"] = prompt;
                out["ids"] = tokenizer.encode(prompt);
            }
        } catch (const std::exception& e) {
            out = {{"error", e.what()}};
        }
        std::cout << out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
    }
    return 0;
}
