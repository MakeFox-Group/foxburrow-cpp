#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/model_cache.hpp"

#include <c10/core/Device.h>

#include <memory>
#include <optional>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

class Weights;

// LoRA bake backend, from `[scheduler] bake_backend` (gpu | cpu, default gpu).
// Either way the result is the same pooled HOST master in system RAM. gpu:
// each touched row is merged on the card of an admitted GPU bake stage and
// copied back into the funded host destination; cpu: rows merge on the
// bounded cpu_bake lane's worker threads.
enum class BakeBackend { Gpu, Cpu };

// Where a GPU bake keeps the LoRA stack's factors while it merges. Fp32: one
// device mirror already cast to fp32 (fastest; about twice the LoRA bytes).
// Native: a mirror in the files' own dtype, each factor cast as it is read
// (about half the resident bytes). None: every factor uploaded from host RAM
// as it is read (smallest; slowest). The stage offers them in this order and
// runs the first its card can hold, so a large stack is not confined to the
// few cards that fit an fp32 mirror.
enum class BakeMirror : std::uint8_t { Fp32 = 0, Native = 1, None = 2 };
constexpr std::size_t kBakeMirrorModes = 3;

struct HostBakeRowPlan {
    std::string key;
    bool touched = false;
    std::size_t scratch_peak = 0;
};
struct HostBakeComponentPlan {
    std::vector<HostBakeRowPlan> rows;
    std::size_t destination_bytes = 0, scratch_bytes = 0;
    unsigned workers = 1;
    // Where the rows merge. Fixed at planning, so execution can never run a
    // plan on the backend it was not funded for. The GPU workspace belongs to
    // the whole bake sequence (SdxlHostBakePlan::device_scratch_bytes).
    BakeBackend backend = BakeBackend::Cpu;
};
struct SdxlHostBakePlan {
    std::array<HostBakeComponentPlan, 3> components;
    std::size_t destination_bytes = 0, peak_bytes = 0;
    // GPU backend: one capture-mode trace across the components in bake order,
    // per BakeMirror mode (indexed by its value).
    std::array<std::size_t, kBakeMirrorModes> device_scratch_bytes{};
};
// One component of a GPU bake sequence: its clean weights, kohya prefix, the
// OpenCLIP-G mapping flag, and the row plan that says which rows it touches.
struct GpuBakeStep {
    const Weights* clean = nullptr;
    std::string prefix;
    bool clip_g = false;
    const HostBakeComponentPlan* plan = nullptr;
};
// Device workspace of a GPU bake that runs `steps` in order in one stage: the
// best-fit reuse high-water of the stage's execution pool (declared as the
// stage's workspace_reuse_bytes), traced through the executor's operations.
std::size_t plan_gpu_bake_workspace(const std::vector<GpuBakeStep>& steps,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack, BakeMirror mirror);

HostBakeComponentPlan plan_host_bake_component(const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack, bool clip_g,
    BakeBackend backend);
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

void set_bake_backend(BakeBackend backend);
BakeBackend bake_backend();
BakeBackend parse_bake_backend(const std::string& text);

// The card a GPU bake runs on, set by the admitted GPU bake stage for the
// duration of its run on that stage's thread. A GPU-backend bake with no
// scope throws: its device scratch was only ever declared by that stage.
// The mirror mode is the one the stage's admitted plan declared.
class BakeDeviceScope {
public:
    explicit BakeDeviceScope(torch::Device device, BakeMirror mirror = BakeMirror::Fp32);
    ~BakeDeviceScope();
    BakeDeviceScope(const BakeDeviceScope&) = delete;
    BakeDeviceScope& operator=(const BakeDeviceScope&) = delete;
private:
    std::optional<torch::Device> previous_;
    BakeMirror previous_mirror_;
};
std::optional<torch::Device> current_bake_device() noexcept;
BakeMirror current_bake_mirror() noexcept;

// Set the per-bake INTER-op worker thread budget. The bounded CPU bake lane divides the cores across N
// concurrent bakes (floor(cores/N)) so they don't oversubscribe. 0 = auto (min(hardware_concurrency,16)).
// Set once at startup by SchedulerDriver from cpu_bake_slots.
void set_bake_thread_budget(unsigned threads);

}  // namespace foxburrow
