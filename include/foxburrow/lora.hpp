#include "foxburrow/model_cache.hpp"
#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/model_base.hpp"

#include <torch/torch.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// Install before worker startup; metadata traces never allocate tensor payloads.
void initialize_lora_preparation_planner();

// Every module stem a LoRA file carries, from its tensor names with the known
// adapter suffixes (LoRA/LoCon, LoHa, LoKr, GLoRA, OFT/BOFT, IA3, full/diff,
// DoRA, norm) stripped. A name with no known suffix is its own stem.
std::vector<std::string> lora_module_stems(const WeightSource& lora);
// Whether `stem`'s adapter type computes its delta from the module's base
// weight (DoRA, GLoRA, OFT/BOFT, IA3, full replacement).
bool lora_stem_needs_base(const WeightSource& lora, const std::string& stem);
// Any adapter type on `stem` as a full weight delta for a module of `shape`,
// in `dtype` on `device`: rec.D (and rec.bias_delta for diff_b) with
// rec.scale. `base_fp32` is the module's TRUE weight, needed only when
// lora_stem_needs_base; pass an undefined tensor otherwise. Returns false
// when the stem carries no recognised adapter or does not fit the shape.
bool reconstruct_lora_delta(const WeightSource& lora, const std::string& stem,
                            const std::vector<int64_t>& shape, c10::ScalarType dtype,
                            torch::Device device, float scale, const torch::Tensor& base_fp32,
                            torch::Tensor& delta, torch::Tensor& bias_delta, float& delta_scale);

enum class LoraFactorKind { Linear, Conv, Norm, FusedQkv };

// A family can describe packed or renamed weights without expanding them.
// clean_weight runs only for base-dependent adapters (DoRA/OFT/GLora/IA3),
// once on Meta for peak planning and once on CPU for physical preparation.
// Its dtype/shape must be this exact logical target representation.
struct LoraPreparationTarget {
    std::string module_name;
    LoraFactorKind kind = LoraFactorKind::Linear;
    std::vector<int64_t> shape;
    std::vector<std::string> source_stems;
    std::function<torch::Tensor(torch::Device, c10::ScalarType)> clean_weight;
    std::vector<const void*> source_allocations;
    int row_offset = 0, row_size = 0;
};

// A metadata view of an already resident host tensor preserves its aliasing
// credit. Physical CPU conversion uses the same requested representation.
torch::Tensor lora_preparation_view(const torch::Tensor& source,
                                    torch::Device device, c10::ScalarType dtype);

struct PreparedLoraFactor {
    std::string module_name;
    LoraFactorKind kind = LoraFactorKind::Linear;
    torch::Tensor A, B, D, bias_delta;
    float scale = 1.0f;
    int row_offset = 0, row_size = 0;
};

// Final CPU factors and their exact physical owner. GPU attachment transfers
// these tensors without reconstructing LoHa/LoKr/DoRA/OFT or casting sources.
class PreparedLoraFactors final : public ModelBase {
public:
    PreparedLoraFactors(ContentKey key, Weights storage,
                        std::vector<PreparedLoraFactor> factors,
                        std::size_t device_bytes)
        : ModelBase(std::move(key)), records(std::move(factors)),
          device_bytes(device_bytes), storage_(std::move(storage)) {}

    const std::vector<PreparedLoraFactor> records;
    const std::size_t device_bytes;
    [[nodiscard]] std::size_t host_bytes() const noexcept override { return storage_.bytes(); }
    void for_each_host_alloc(const HostAllocationVisitor& fn) const override {
        storage_.for_each_host_alloc(fn);
    }
    DeviceCopy copy_on(Gpu&, int = 0) override { return {}; }
    void drop_from(Gpu&) override {}
    [[nodiscard]] bool resident_on(const Gpu&) const noexcept override { return false; }
    [[nodiscard]] std::size_t device_bytes_on(const Gpu&) const noexcept override { return 0; }
    [[nodiscard]] std::uint64_t device_token_on(const Gpu&) const noexcept override { return 0; }
    [[nodiscard]] std::size_t holders_on(const Gpu&) const noexcept override { return 0; }
    bool drop_copy_idx(int) override { return false; }
private:
    const Weights storage_;
};

class PreparedLoraPublication {
public:
    void publish(const std::shared_ptr<const PreparedLoraFactors>& value) {
        std::lock_guard lock(mu_);
        value_ = value;
    }
    std::shared_ptr<const PreparedLoraFactors> snapshot() const {
        std::lock_guard lock(mu_);
        return value_.lock();
    }
private:
    mutable std::mutex mu_;
    std::weak_ptr<const PreparedLoraFactors> value_;
};

struct LoraFactorPlanData;
struct LoraFactorPlan {
    ContentKey key;
    std::size_t destination_bytes = 0, peak_bytes = 0;
    std::shared_ptr<const LoraFactorPlanData> data;
};
// The plan retains identity/layout only: no physical source tensor or owner.
LoraFactorPlan plan_lora_factors(
    ComponentPayloadHash clean_identity, const std::vector<LoraPreparationTarget>& targets,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    c10::ScalarType dtype, ModelRef role);
std::shared_ptr<const PreparedLoraFactors> prepare_lora_factors(
    const LoraFactorPlan& plan, const std::vector<LoraPreparationTarget>& targets,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack);

// The modules a planned factor set changes, each once: its input width (the
// target's last extent), whether any of its records carries a bias delta, and
// its factors' size at fp32 (what a merge reads them as).
// For a family that merges the factors into its weights itself (MOSS's INT8
// bake), so the merge's storage is planned before any factor exists.
struct LoraFactorPlanModule {
    std::string module_name;
    std::int64_t in_features = 0;
    bool bias = false;
    std::size_t factor_fp32_bytes = 0;   // every factor tensor of the module, at fp32
};
std::vector<LoraFactorPlanModule> lora_factor_plan_modules(const LoraFactorPlan& plan);
// The CPU workers a host bake fans out over (the bake lane's per-bake budget).
unsigned lora_host_bake_threads();

// The fp32 change the production host bake makes to component weight `key`
// when it merges `lora` at strength 1: the bake of `zero`, an all-zero fp32
// CPU weight of the row's shape (left untouched). An undefined tensor when
// the file does not touch that row. For adapter types whose delta does not
// depend on the base weight. Used to check an exported file against the
// loader that will later serve it. `clip_g`: the row belongs to SDXL's second
// text encoder, whose keys and fused attention projection the bake maps
// itself (the prefix is then unused).
torch::Tensor baked_lora_row_delta(const std::shared_ptr<const Weights>& lora,
    const std::string& prefix, const std::string& key, const torch::Tensor& zero, bool clip_g = false);

struct HostBakeComponentPlan;
Weights bake_loras_into_component(const Weights& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::string& prefix, ModelPool::Preparation& preparation,
    const HostBakeComponentPlan& plan);

// Attach an immutable CPU-prepared stack to matching live module kinds.
// The caller holds the component's mutation guard through all subsequent uses.
int attach_prepared_lora(torch::nn::Module& module, const PreparedLoraFactors& prepared,
                         std::optional<torch::Device> target_device = {});

// Drop all at-output LoRA factors from a module (releases their GPU memory;
// the base weight is untouched). Returns the number of factors cleared.
// Call before applying a new LoRA set and from the residency eviction hook.
int clear_loras(torch::nn::Module& module);

// Bake `stack` IN-PLACE into an already-resident device module tree (W+=Δ merged straight into each
// module's live device weight), so the baked module IS the resident denoise module — no host Weights bag,
// no D2H/H2D round-trip (unlike bake_component_gpu). Numerically identical to the off-card bake (same
// per-module f32 stage + reconstruct_lora + bf16 downcast) with the same emptyCache VRAM discipline, so it
// merges any number of LoRAs in one module walk without holding them all resident. UNLIKE at-output
// apply_lora this DIRTIES the base weight, so switching LoRA sets requires reloading the clean UNet first.
// Returns modules touched. Used by the GPU-resident bake path (bake into get_unet's live UNet on the
// denoise card). `device` is the card the module already lives on.
// `staging_budget` is the f32 bake-staging flush threshold in bytes: per-module f32 copies accumulate up
// to this before the caching allocator is released, capping the bake's transient VRAM at ~budget + one
// module. Pass the GpuLedger's honest available headroom (minus a safety margin) so the bake never
// stages into VRAM a concurrent stage has reserved, and the peak scales with real free VRAM. 0 → the
// function self-derives it from cudaMemGetInfo free/2 (clamped 1..4 GiB) for callers without a ledger.
int bake_module_inplace(
    torch::nn::Module& module,
    const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device device,
    std::size_t staging_budget = 0);

}  // namespace foxburrow
