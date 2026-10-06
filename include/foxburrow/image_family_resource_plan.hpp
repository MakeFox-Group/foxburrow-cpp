#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include <torch/types.h>

namespace foxburrow {
class Stage;
std::vector<StageResourcePlan> image_family_resource_plans(
    const Stage& stage, const Gpu& card, const std::vector<torch::Tensor>& inputs,
    int width, int height);

// Text-encoder plans for an explicit prepared host description, i.e. for a
// prompt layout other than the request's own (training captions). Same replay
// and alternatives as a generation text-encode stage.
struct PreparedGenerateHost;
std::vector<StageResourcePlan> diffusion_text_resource_plans(
    const Stage& stage, const Gpu& card, const PreparedGenerateHost& prepared);
}
