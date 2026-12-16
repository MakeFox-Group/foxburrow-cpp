#pragma once

#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/model_family.hpp"
#include <torch/types.h>

namespace foxburrow {
class PreparedLoraFactors;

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

// Replays the tensor ownership of Qwen3Model's diffusion text encoders. The
// caller owns weights, streamed conversions and inputs in its stage plan. The
// batch and tokens are Dims: a template's symbols when a PlanTrace records.
ResourceLiveness::Value plan_qwen3_text_forward(
    ResourceLiveness& memory, StageResourcePlan& plan, int cuda_index,
    const Qwen3Geometry& model, const plan::Dim& batch, const plan::Dim& tokens,
    c10::ScalarType dtype, const std::vector<int>& capture_layers = {},
    bool final_norm = false, std::int64_t attention_query_tile = 0,
    const PreparedLoraFactors* factors = nullptr);

}  // namespace foxburrow
