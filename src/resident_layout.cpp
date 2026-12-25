#include "foxburrow/resident_layout.hpp"

#include "foxburrow/no_init_layers.hpp"  // nn::LinearImpl: its loose pre-quantisation scale and LoRA factors
#include "foxburrow/plan_access.hpp"     // weight_bytes / weight_sizes / weight_storage_bytes
#include "foxburrow/stage_bus.hpp"       // add_stage_alloc_ms

#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace foxburrow {

void ResidentTensors::add(const std::string& name, const torch::Tensor& tensor) {
    if (!tensor.defined() || fb::weight_bytes(tensor) == 0) return;
    if (tensor.is_meta() && device_type_ != torch::kMeta) {
        unbound_.push_back(name);
        return;
    }
    if (tensor.device().type() != device_type_
        || !seen_.insert(tensor.storage().unsafeGetStorageImpl()).second)
        return;
    auto shape = fb::weight_sizes(tensor);
    if (fb::weight_storage_bytes(tensor) != fb::weight_bytes(tensor))
        shape = {static_cast<int64_t>(fb::weight_storage_bytes(tensor) / tensor.element_size())};
    tensors_.push_back({name, tensor.scalar_type(), std::move(shape), 0, 0});
}

void ResidentTensors::module(const torch::nn::Module& model, const std::string& prefix) {
    for (const auto& item : model.named_parameters(true)) add(prefix + item.key(), item.value());
    for (const auto& item : model.named_buffers(true)) add(prefix + item.key(), item.value());
    for (const auto& item : model.named_modules()) {
        const auto linear = std::dynamic_pointer_cast<nn::LinearImpl>(item.value());
        if (!linear) continue;
        add(prefix + item.key() + ".pre_quant_scale", linear->pre_quant_scale);
        std::size_t index = 0;
        for (const auto& factor : linear->loras) {
            const auto key = prefix + item.key() + ".lora." + std::to_string(index++);
            add(key + ".A", factor.A); add(key + ".B", factor.B);
            add(key + ".D", factor.D); add(key + ".bias", factor.bias_delta);
        }
    }
}

ModuleLayout resident_layout(const torch::nn::Module& model, torch::Device device) {
    ResidentTensors tensors(device);
    tensors.module(model);
    return tensors.layout();
}

DeclaredWeightFill::DeclaredWeightFill(torch::Device device, std::string name, Covers covers, Key key,
                                       bool resident)
    : name_(std::move(name)), device_(device) {
    if (!device.is_cuda() || !resident) return;
    plan_ = StageResourcePlanScope::current();
    if (!plan_) throw std::logic_error(name_ + " load requires its resource plan");
    const auto found = std::find_if(plan_->resident_load_layouts.begin(), plan_->resident_load_layouts.end(),
                                    [&](const auto& layout) { return layout.name == name_; });
    if (found == plan_->resident_load_layouts.end() || !found->bytes
        || (covers == Covers::stage && found->bytes != plan_->resident_weights_bytes))
        throw std::logic_error(name_ + " load requires its exact declared layout");
    layout_ = &*found;
    const auto started = std::chrono::steady_clock::now();
    fill_ = begin_weight_fill(device,
        key == Key::layout ? layout_->layout_hash : weight_fill_key(fb::WeightTenantScope::current()),
        layout_->bytes);
    add_stage_alloc_ms(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count());
}

void DeclaredWeightFill::validate(const torch::nn::Module& model) const {
    if (!layout_) return;
    ResidentTensors actual(device_);
    actual.module(model);
    validate(actual);
}

void DeclaredWeightFill::validate(const ResidentTensors& actual) const {
    if (!layout_) return;
    if (!actual.unbound().empty())
        throw std::logic_error(name_ + " load left " + std::to_string(actual.unbound().size())
                               + " tensor(s) unbound, the first " + actual.unbound().front());
    const auto layout = actual.layout();
    if (layout.hash != layout_->layout_hash || layout.bytes != layout_->bytes)
        throw std::logic_error(fmt::format("{} storage ({} tensors, {} bytes, layout {:016x}) differs from its "
                                           "declared layout ({} bytes, layout {:016x})", name_, layout.tensor_count,
                                           layout.bytes, layout.hash, layout_->bytes, layout_->layout_hash));
}

}  // namespace foxburrow
