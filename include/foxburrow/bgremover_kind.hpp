#pragma once

#include "foxburrow/birefnet.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>

namespace foxburrow {

class ModelBase;
struct StageResourcePlan;
class Gpu;

StageResourcePlan bgremover_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card);

// THE BACKGROUND-REMOVER KIND (plan 9.1; model_loader.hpp is the loader). An empty name is the kind's default.
// CPU preparation: the Ready unit's fp16 host master, pooled by content.
std::shared_ptr<ModelBase> prepare_bgremover(const std::string& name);
// Whether prepare_bgremover(name) would read no disk.
bool bgremover_is_warm(const std::string& name);
// This stage's prepared BiRefNet on `device` (loaded when absent). Inside a GPU stage whose preparation owned it.
BiRefNet bgremover_on(torch::Device device, const std::string& name);

}  // namespace foxburrow
