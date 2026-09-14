#pragma once

// VLMModel — immutable typed payload for the captioner (JoyCaption or
// Qwen2.5-VL), carried as the DeviceCopy of a Model<VLMModel> master in the
// [cache-3] forever pool. Read-only after construction, so N caption threads
// can read the shared instance in parallel with NO locking, and `bytes()` is
// what the VRAM ledger charges for the card it is resident on.

#include "foxburrow/joycaption.hpp"
#include "foxburrow/qwen25_vl_caption.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <memory>
#include <string>

namespace foxburrow {

// The default/legacy JoyCaption model name (resolved under vlm_dir directly).
inline constexpr const char* kVlmModelName = "joycaption-beta-one-nf4";

// A cached VLM instance. Exactly one backend is set (jc XOR qwen); `caption()`
// dispatches to whichever is present. Read-only after construction so N caption
// threads share one instance without locking (see JoyCaption::caption docs).
struct VLMModel {
    std::shared_ptr<JoyCaption>        jc;      // legacy JoyCaption (NF4 Llama3)
    std::shared_ptr<Qwen25VLCaptioner> qwen;    // Qwen2.5-VL (bf16)
    std::string                model_name;
    torch::Device              device;
    std::size_t                vram_bytes = 0;

    std::size_t bytes() const noexcept { return vram_bytes; }

    std::string caption_prepared(const torch::Tensor& pixel_values,
                        const CaptionSequencePlan& sequence,
                        const JoyCaptionOptions& opts) const {
        if (qwen) return qwen->caption_prepared(pixel_values, sequence, opts);
        return jc->caption_prepared(pixel_values, sequence, opts);
    }
};

}  // namespace foxburrow
