#pragma once

// VLMModel — immutable typed payload for the JoyCaption captioner, held in a
// `Cache<VLMModel>` (one entry per device). Mirrors the `Cache<SDXLCheckpoint>`
// shape: read-only after construction so N caption threads can read the shared
// JoyCaption instance in parallel with NO locking. The cache reports its size
// via `bytes()` for byte-budgeted LRU.

#include "foxburrow/joycaption.hpp"

#include <torch/torch.h>

#include <cstddef>
#include <memory>

namespace foxburrow {

// The single JoyCaption model name (v1: one hardcoded model under vlm_dir).
inline constexpr const char* kVlmModelName = "joycaption-beta-one-nf4";

struct VLMModel {
    std::shared_ptr<JoyCaption> jc;
    torch::Device              device;
    std::size_t                vram_bytes = 0;

    std::size_t bytes() const noexcept { return vram_bytes; }
};

}  // namespace foxburrow
