#pragma once
#include "foxburrow/stage_resource_plan.hpp"
#include <torch/types.h>
namespace foxburrow {
class Stage;
std::vector<StageResourcePlan> h3_resource_plans(const Stage& stage, const Gpu& card,
                                               const std::vector<torch::Tensor>& inputs);
}
