#include "foxburrow/stage_op.hpp"

#include <stdexcept>
#include <string>

namespace foxburrow {

namespace {
constexpr std::string_view kTrainPrefix = "train_";
constexpr std::string_view kLoadSuffix  = "_load";

// The step a suffix names in a scope; RefEncode's picture number rides its suffix ("ref_encode2").
std::optional<StageOp> step_of(std::string_view suffix, StepScope scope) {
    for (const auto& row : kStageSteps) {
        if (row.scope != scope) continue;
        if (row.suffix == suffix && row.step != StageStep::RefEncode) return StageOp{.step = row.step};
        if (row.step == StageStep::RefEncode && suffix.size() == row.suffix.size() + 1
            && suffix.starts_with(row.suffix) && suffix.back() >= '0' && suffix.back() <= '9')
            return StageOp{.step = row.step, .reference = static_cast<std::uint8_t>(suffix.back() - '0')};
    }
    return std::nullopt;
}

// "<family>_<suffix>" in a scope: the family whose word and '_' begin the text, then the suffix's step. (A
// family's word may hold '_' itself, "hunyuan_video", so every family is tried.)
std::optional<StageOp> family_step_of(std::string_view text, StepScope scope) {
    for (auto f = static_cast<int>(ModelFamily::Unknown) + 1; f <= static_cast<int>(kLastModelFamily); ++f) {
        const auto family = static_cast<ModelFamily>(f);
        const auto word = family_to_string(family);
        if (text.size() <= word.size() + 1 || !text.starts_with(word) || text[word.size()] != '_') continue;
        if (auto op = step_of(text.substr(word.size() + 1), scope)) {
            op->family = family;
            return op;
        }
    }
    return std::nullopt;
}

// The operation without its modifier.
std::optional<StageOp> plain_op_of(std::string_view tag) {
    if (tag.starts_with(kTrainPrefix)) return family_step_of(tag.substr(kTrainPrefix.size()), StepScope::Training);
    if (auto op = step_of(tag, StepScope::Bare)) return op;
    return family_step_of(tag, StepScope::Family);
}
}  // namespace

std::string op_tag(const StageOp& op) {
    const auto& row = row_of(op.step);
    std::string tag;
    if (row.scope == StepScope::Training) tag = kTrainPrefix;
    if (row.scope != StepScope::Bare) {
        tag += family_to_string(op.family);
        tag += '_';
    }
    tag += row.suffix;
    if (op.step == StageStep::RefEncode) {
        // (one digit: MossPipeline's kMaxReferences is held to 10 beside reference_op)
        if (op.reference > 9)
            throw std::logic_error("op_tag: reference " + std::to_string(op.reference) + " is not a digit");
        tag += static_cast<char>('0' + op.reference);
    }
    if (op.load()) tag += kLoadSuffix;
    return tag;
}

std::optional<StageOp> stage_op_from_tag(std::string_view tag) {
    // A step's own word first ("sdxl_load" is the family's host prepare), then a storage prep's.
    if (auto op = plain_op_of(tag)) return op;
    if (tag.ends_with(kLoadSuffix)) {
        if (auto op = plain_op_of(tag.substr(0, tag.size() - kLoadSuffix.size()))) {
            op->modifier = StageModifier::Load;
            return op;
        }
    }
    return std::nullopt;
}

}  // namespace foxburrow
