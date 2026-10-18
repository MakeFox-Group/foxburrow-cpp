#pragma once

// The burrow's LLM: the Gemma 4 engine on the card whose GPU section pins the
// [llm] model (LLM_DESIGN §4.1). An LLM card runs nothing else, so it is kept
// out of the image scheduler entirely and owned here: its memory has one user.
//
// Loading runs in the background from startup; the /api/v1/llm routes answer
// 503 "loading" until it finishes and 503 "failed" (with the reason in the
// log) if it cannot.

#include "foxburrow/gemma4_engine.hpp"
#include "foxburrow/gemma4_grammar.hpp"
#include "foxburrow/gemma4_model.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace foxburrow {

class LlmService {
public:
    struct Settings {
        std::string name;              // the model id clients send
        std::filesystem::path dir;
        std::string api_key;
        int cuda_index = -1;
        int slots = 32;
        std::int64_t context = 65536;
        std::int64_t step_tokens = 2048;
        bool speculate = true;
    };
    enum class State { Loading, Ready, Failed };

    // Starts loading in the background. Called once, from main.
    static void start(Settings settings);
    // Null when this burrow has no LLM card.
    static LlmService* instance();
    // Stops the engine and frees the card (shutdown).
    static void stop();

    State state() const { return state_.load(std::memory_order_acquire); }
    const Settings& settings() const { return settings_; }
    // Valid only in State::Ready.
    gemma4::Engine& engine() { return *engine_; }
    const Gemma4Tokenizer& tokenizer() const { return *tokenizer_; }
    gemma4::GrammarCompiler& grammar() { return *grammar_; }
    // The vision encoder identity this card's projector accepts (§6.2).
    const std::string& encoder_identity() const { return encoder_identity_; }

private:
    explicit LlmService(Settings settings) : settings_(std::move(settings)) {}
    void load();

    Settings settings_;
    std::atomic<State> state_{State::Loading};
    std::unique_ptr<Gemma4Tokenizer> tokenizer_;
    std::unique_ptr<gemma4::GrammarCompiler> grammar_;
    std::string encoder_identity_;
    std::unique_ptr<gemma4::Weights> weights_;
    std::unique_ptr<gemma4::Engine> engine_;
    std::thread loader_;
};

}  // namespace foxburrow
