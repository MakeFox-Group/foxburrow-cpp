#pragma once
#include "foxburrow/stage_resource_plan.hpp"
#include <torch/types.h>
namespace foxburrow {
class Stage;
std::vector<StageResourcePlan> h3_resource_plans(const Stage& stage, const Gpu& card,
                                               const std::vector<torch::Tensor>& inputs);
// Build the exact downstream DiT template while the text encoder is busy.
// This changes only when the CPU metadata work happens; admission still uses
// the immutable cached plan after the real tensors become ready.
void prewarm_h3_dit_resource_plan(const Stage& stage, const Gpu& card);
}
