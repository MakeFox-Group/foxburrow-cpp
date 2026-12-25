#pragma once

#include "foxburrow/model_family.hpp"

#include <cstdint>

namespace foxburrow {

// The loaded Qwen3Model's resident parameters outside its layers, by name: a streamed load's whole slot (its plan's
// declared layout and the load's validation name them alike).
inline constexpr const char* kQwen3EmbeddingWeight = "embed_tokens.weight";
inline constexpr const char* kQwen3NormWeight = "norm.weight";

// A Qwen3 text encoder's sizes (the diffusion families' encoders and the text embedder).
struct Qwen3Geometry {
    std::int64_t vocabulary = 151936;
    std::int64_t hidden = 2560;
    int layers = 36;
    int heads = 32;
    int kv_heads = 8;
    int head_width = 128;
    std::int64_t intermediate = 9728;
};
Qwen3Geometry diffusion_qwen3_geometry(ModelFamily family);

}  // namespace foxburrow
