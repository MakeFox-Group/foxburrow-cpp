#pragma once

#include "foxburrow/component_model.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/stage_resource_plan.hpp"

namespace foxburrow {
class PreparedLoraFactors;

ComponentPayloadHash diffusion_qwen3_payload(const ModelSource& source,
                                            const StageResourcePlan& plan,
                                            const PreparedLoraFactors* factors = nullptr);

ComponentStore<Qwen3Model>::Loaded load_diffusion_qwen3(
    const ModelSource& source, ModelFamily family, torch::Device device,
    c10::ScalarType dtype, const std::string& label, int copy_lane);

}  // namespace foxburrow
