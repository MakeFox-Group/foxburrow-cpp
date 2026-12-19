#pragma once

#include "foxburrow/residency.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

class ModelBase;
class Gpu;

// A card's RRDB net for one stage. All upscale forwards go through `rrdbnet_tiled_forward` against `net`, which
// is read-only on its weights (NoGradGuard, no parameter mutation), so concurrent forwards against one shared net
// are safe.
struct UpscalerSlot {
    RRDBNet net{nullptr};
    TenantId registry_token = kNoTenant;
    // The copy's arena tenant (DeviceCopy::tenant), so the tiled forward can retire a copy whose output proves it
    // corrupt (the self-heal bgremove got after the torn-slab incident; without it a degraded ESRGAN ships
    // silently at HTTP 200).
    std::string tenant;
};

// THE UPSCALER KIND (plan 9.1; model_loader.hpp is the loader). An empty name is the kind's default unit.
// CPU preparation: the Ready unit's funded host master, pooled by content.
std::shared_ptr<ModelBase> prepare_upscaler(const std::string& name);
// Whether prepare_upscaler(name) would read no disk (pooled, or a peer producing it now). Reads no tensor bytes.
bool upscaler_is_warm(const std::string& name);
// This stage's prepared upscaler, on `device` (loaded when absent). Inside a GPU stage whose preparation owned it.
UpscalerSlot upscaler_on(torch::Device device, const std::string& name);

std::vector<StageResourcePlan> upscaler_resource_plans(
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
    const std::vector<std::int64_t>& input_shape, c10::ScalarType input_dtype,
    int tile_pad, int max_tile_batch, int tile_override = 0,
    bool channels_last = true);

}  // namespace foxburrow
