#pragma once

// Training adapters attached to frozen base modules for one forward.
//
// A training step installs an AdapterScope on its own thread. Base layers
// (nn::Linear, nn::Conv2d) look themselves up in it after computing their
// frozen result and add the adapter's delta out of place, so autograd sees a
// clean graph and the shared base module is never written. With no scope
// installed -- every inference path -- the lookup is one thread-local load.

#include <ATen/core/Tensor.h>

#include <unordered_map>

namespace foxburrow::train {

// One adapted module, in the compute dtype of the current step. The fp32
// masters live in the training state; the step casts them once and binds the
// casts here, so the cast is part of the step's autograd graph.
struct Adapter {
    enum class Kind { Lora, LoCon, LoHa, LoKr, Full };
    Kind kind = Kind::Lora;
    // Lora / LoCon: delta = scale * up(down(x)).
    //   Linear: down [r, in], up [out, r].
    //   Conv:   down [r, in, kh, kw], up [out, r, 1, 1].
    at::Tensor down, up;
    // LoHa: delta W = (w1a @ w1b) * (w2a @ w2b). LoKr: delta W = kron(w1, w2),
    // either factor optionally low-rank (w1a @ w1b, w2a @ w2b).
    at::Tensor w1, w1a, w1b, w2, w2a, w2b;
    // DoRA magnitude, one value per output feature; undefined when off.
    at::Tensor magnitude;
    double scale = 1.0;
};

using AdapterTable = std::unordered_map<const void*, Adapter>;

inline thread_local const AdapterTable* active_adapters = nullptr;

class AdapterScope {
public:
    explicit AdapterScope(const AdapterTable* table) noexcept
        : previous_(active_adapters) { active_adapters = table; }
    ~AdapterScope() { active_adapters = previous_; }
    AdapterScope(const AdapterScope&) = delete;
    AdapterScope& operator=(const AdapterScope&) = delete;

    static const Adapter* find(const void* module) noexcept {
        if (!active_adapters) return nullptr;
        const auto found = active_adapters->find(module);
        return found == active_adapters->end() ? nullptr : &found->second;
    }

private:
    const AdapterTable* previous_;
};

// base_out + delta(input). `weight` and `bias` are the frozen dense layer
// tensors, needed only by DoRA; they may be undefined otherwise.
at::Tensor apply_linear_adapter(const Adapter& adapter, const at::Tensor& input,
                                const at::Tensor& base_out, const at::Tensor& weight,
                                const at::Tensor& bias);

}  // namespace foxburrow::train
