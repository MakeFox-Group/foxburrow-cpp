#pragma once
#include "foxburrow/stage_resource_plan.hpp"
#include <torch/torch.h>
namespace foxburrow {
class Stage;
class Gpu;
std::vector<StageResourcePlan> ltx_resource_plans(const Stage& stage, const Gpu& card,
                                                const std::vector<torch::Tensor>& inputs);
}
