#pragma once

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/module_load.hpp"

#include <optional>
#include <unordered_set>

namespace foxburrow {

// VAEs retain mixed floating-point parameters and packed integer buffers.
// Describe the final representation without casting either to a common dtype.
inline ModuleLayout h3_vae_resident_layout(const torch::nn::Module& model) {
    std::vector<SlotTensor> tensors;
    std::unordered_set<const c10::StorageImpl*> seen;
    const auto add = [&](const std::string& name, const torch::Tensor& tensor) {
        if (!tensor.defined() || !tensor.numel()
            || !seen.insert(tensor.storage().unsafeGetStorageImpl()).second) return;
        auto shape = tensor.sizes().vec();
        if (tensor.storage().nbytes() != tensor.nbytes())
            shape = {static_cast<int64_t>(tensor.storage().nbytes() / tensor.element_size())};
        tensors.push_back({name, tensor.scalar_type(), std::move(shape), 0, 0});
    };
    for (const auto& value : model.named_parameters(true)) add(value.key(), value.value());
    for (const auto& value : model.named_buffers(true)) add(value.key(), value.value());
    return tensor_layout(tensors);
}

inline torch::Tensor upload_h3_vae_weight(const torch::Tensor& source, torch::Device device) {
    // Final storage belongs to the declared packed slot. Keep load scratch in
    // the same Meta trace as execution, without counting these weights twice.
    std::optional<MetaAllocationTracePause> pause;
    if (device.is_meta()) pause.emplace();
    return transfer_prepared_tensor(source, device);
}

class H3VaeLoadScope {
public:
    H3VaeLoadScope(torch::Device device, std::string name) : name_(std::move(name)) {
        if (!device.is_cuda()) return;
        plan_ = StageResourcePlanScope::current();
        if (!plan_) throw std::logic_error(name_ + " load requires its resource plan");
        const auto found = std::find_if(plan_->resident_load_layouts.begin(),
            plan_->resident_load_layouts.end(), [&](const auto& layout) { return layout.name == name_; });
        if (found == plan_->resident_load_layouts.end() || !found->bytes
            || found->bytes != plan_->resident_weights_bytes)
            throw std::logic_error(name_ + " load requires its exact packed layout");
        layout_ = &*found;
        const auto started = std::chrono::steady_clock::now();
        fill_ = begin_weight_fill(device, layout_->layout_hash, layout_->bytes);
        add_stage_alloc_ms(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count());
    }
    void validate(const torch::nn::Module& model) const {
        if (!layout_) return;
        const auto actual = h3_vae_resident_layout(model);
        if (actual.hash != layout_->layout_hash || actual.bytes != layout_->bytes)
            throw std::logic_error(name_ + " storage differs from its committed packed layout");
    }
private:
    std::string name_;
    std::shared_ptr<const StageResourcePlan> plan_;
    const ResidentLoadLayoutPlan* layout_ = nullptr;
    WeightFillGuard fill_;
};

} // namespace foxburrow
