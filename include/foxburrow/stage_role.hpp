#pragma once

// Roles describe operations. Every GPU role uses the same placement path.

#include <string>
#include <string_view>

namespace foxburrow {

enum class StageRole { Prep, Head, Denoise, TailDrain, Atomic };

inline StageRole classify_stage(std::string_view stage) {
    auto has = [&](std::string_view k) { return stage.find(k) != std::string_view::npos; };
    // Prep — CPU-only off-GPU work: the LoRA host-bake (op_tag "*_bake") and the cold clean-checkpoint
    // disk load (op_tag "*_load"). Runs on its bounded CPU lane, never marks a card Busy. Checked FIRST
    // so it can't fall through to a GPU role.
    if (has("bake") || has("_load")) return StageRole::Prep;
    if (has("denoise") || has("dit_sample") || has("sample")) return StageRole::Denoise;
    if (has("text_encode") || has("init_latent") || has("clip") || has("encode_prompt"))
        return StageRole::Head;
    if (has("vae_decode") || has("finalize") || has("decode") || has("vae_encode"))
        return StageRole::TailDrain;
    // upscale / bgremove / tag / caption / esrgan — single-shot atomic ops.
    return StageRole::Atomic;
}

inline std::string component_group(std::string_view model_label) {
    return std::string(model_label);
}

}  // namespace foxburrow
