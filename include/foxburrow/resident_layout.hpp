#pragma once

// A load's resident storage, described and filled as ONE declared weight slot.
//
// The plan's Meta load and the run's device load walk the same module with the same rules, so the layout the plan
// declares (StageResourcePlan::resident_load_layouts, by name) is the run's to the byte: DeclaredWeightFill opens
// the weight slot at exactly those bytes and validate() proves the loaded module matches it -- never a silent spill
// to the band.

#include "foxburrow/module_load.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <torch/torch.h>

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// The tensors a load leaves on its device, in walk order, each storage once (a view is counted as its whole
// storage). Tensors on another device (a host-side table a module keeps) are not the slot's -- except a Meta
// placeholder on a device walk: a tensor the load never bound, kept by name (unbound()) for validate to refuse.
class ResidentTensors {
public:
    explicit ResidentTensors(torch::Device device) : device_type_(device.type()) {}
    void add(const std::string& name, const torch::Tensor& tensor);
    // The module's parameters and buffers, then each linear's loose tensors: its pre-quantisation scale and its
    // LoRA factors.
    void module(const torch::nn::Module& model, const std::string& prefix = {});
    [[nodiscard]] const std::vector<SlotTensor>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] ModuleLayout layout() const { return tensor_layout(tensors_); }
    [[nodiscard]] const std::vector<std::string>& unbound() const noexcept { return unbound_; }
private:
    torch::DeviceType device_type_;
    std::vector<SlotTensor> tensors_;
    std::vector<std::string> unbound_;
    std::unordered_set<const c10::StorageImpl*> seen_;
};

// ResidentTensors::module's layout of one module on `device`.
[[nodiscard]] ModuleLayout resident_layout(const torch::nn::Module& model, torch::Device device);

// The weight slot of one declared resident load, open for the guard's lifetime. Inert off CUDA (the plan's Meta
// load) and when `resident` is false (a streamed load has no fixed home).
class DeclaredWeightFill {
public:
    // Whether the declared layout is the stage's whole resident weights (a load with nothing attached after it), or
    // a part of them (factors or branches attached after the slot closes).
    enum class Covers { stage, part };
    // The slot's key: the layout (any load of an identical layout refills a vacated slot without an allocation) or
    // the load's tenant (weight_fill_key: a payload's own slot, refilled only by a reload of that tenant -- a DiT
    // whose LoRA'd variants share one base layout).
    enum class Key { layout, tenant };
    DeclaredWeightFill(torch::Device device, std::string name, Covers covers, Key key, bool resident = true);
    // Throws when the loaded storage is not the declared layout, or a tensor was left unbound. The module form
    // walks ResidentTensors::module; a family with loose tensors of its own walks them and passes the walk.
    void validate(const torch::nn::Module& model) const;
    void validate(const ResidentTensors& actual) const;
    // Whether a declared slot is open (CUDA, resident): when not, validate has nothing to check.
    [[nodiscard]] bool active() const noexcept { return layout_ != nullptr; }
private:
    std::string name_;
    torch::Device device_;
    std::shared_ptr<const StageResourcePlan> plan_;
    const ResidentLoadLayoutPlan* layout_ = nullptr;
    WeightFillGuard fill_;
};

}  // namespace foxburrow
