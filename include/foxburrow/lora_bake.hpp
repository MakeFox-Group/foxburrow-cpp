#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/model_cache.hpp"

#include <memory>
#include <array>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

class Weights;

struct HostBakeRowPlan {
    std::string key;
    bool touched = false;
    std::size_t scratch_peak = 0;
};
struct HostBakeComponentPlan {
    std::vector<HostBakeRowPlan> rows;
    std::size_t destination_bytes = 0, scratch_bytes = 0;
    unsigned workers = 1;
};
struct SdxlHostBakePlan {
    std::array<HostBakeComponentPlan, 3> components;
    std::size_t destination_bytes = 0, peak_bytes = 0;
};
HostBakeComponentPlan plan_host_bake_component(const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack, bool clip_g);
SdxlHostBakePlan plan_sdxl_host_bake(const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack);

// Produce a NEW SDXLCheckpoint with the LoRA `stack` baked into the unet, clip_l
// and clip_g weights (A1111-style W += scale·Δ), reusing the same key-convention
// + per-module-type math as at-output `apply_lora`. The LoRAs are applied
// SEQUENTIALLY per module against the running (cloned) weight — required for
// W-dependent types (DoRA/OFT/IA3/GLora) and strictly more correct than at-output
// when stacking. Untouched tensors are SHARED with `clean` (torch refcount); only
// LoRA-touched tensors are cloned, so the clean cached checkpoint is never mutated.
// VAE + metadata are shared/copied verbatim. `stack_signature` (canonical
// "name:scale|…") is stored on the result's `baked_lora_sig`.
//
// CPU preparation traces the same reconstruction on metadata tensors, claims
// touched destination storage plus simultaneous worker temporaries, and copies
// directly into funded immutable host slabs. GPU in-place baking is separate.
SDXLCheckpoint bake_loras_into_weights(
    const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::string& stack_signature,
    ModelPool::Preparation& preparation, const SdxlHostBakePlan& plan);

// Set the per-bake INTER-op worker thread budget. The bounded CPU bake lane divides the cores across N
// concurrent bakes (floor(cores/N)) so they don't oversubscribe. 0 = auto (min(hardware_concurrency,16)).
// Set once at startup by SchedulerDriver from cpu_bake_slots.
void set_bake_thread_budget(unsigned threads);

}  // namespace foxburrow
