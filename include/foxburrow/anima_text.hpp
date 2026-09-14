#pragma once

#include "foxburrow/regional.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

struct GenerateParams;
struct Qwen3Tokenizer;
struct T5Tokenizer;

struct PreparedAnimaPrompt {
    std::string text;
    std::vector<std::int64_t> qwen_ids, t5_ids;
    std::vector<float> t5_weights;
    std::int64_t qwen_offset = 0, t5_offset = 0;
};

struct PreparedAnimaSchedule {
    int steps = 0;
    std::vector<std::pair<int, std::size_t>> positive, negative;
};

struct PreparedAnimaText {
    std::vector<PreparedAnimaPrompt> prompts;
    std::size_t positive = 0, negative = 0;
    std::int64_t qwen_tokens = 0, t5_tokens = 0;
    PreparedAnimaSchedule base, hires;
    bool regional = false, composable = false;
    RegionalPromptResult regions;
    std::vector<std::size_t> region_prompts;
    std::optional<std::size_t> base_prompt;
    std::vector<std::pair<float, std::size_t>> composable_prompts;
};

std::shared_ptr<const PreparedAnimaText> prepare_anima_text(
    const GenerateParams&, const Qwen3Tokenizer&, const T5Tokenizer&);

}  // namespace foxburrow
