#pragma once

#include "foxburrow/model_loader.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/stage_resource_plan.hpp"

namespace foxburrow {
class PreparedLoraFactors;

ComponentPayloadHash diffusion_qwen3_payload(const ModelSource& source,
                                            const StageResourcePlan& plan,
                                            const PreparedLoraFactors* factors = nullptr);

// A family's Qwen3 text encoder on `device` for this lane, through the one loader. One master per content: a
// byte-identical encoder (and adapter stack) is one copy whichever family asks; a copy is shared across lanes
// unless streamed, so an in-place mutation (Anima's at-output TE-LoRA) holds the copy's mutation guard.
ComponentLoaded<Qwen3Model> load_diffusion_qwen3(
    const ModelSource& source, ModelFamily family, torch::Device device,
    c10::ScalarType dtype, const std::string& label, int copy_lane);

// A family's Qwen3 text encoder with the geometry of the real one and no
// storage (Meta tensors): what a resource-plan replay and an adapter layout
// run on.
Qwen3Model make_diffusion_qwen3_shape(ModelFamily family, c10::ScalarType dtype);

}  // namespace foxburrow
