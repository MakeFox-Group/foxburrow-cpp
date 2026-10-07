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
    // DoRA: the frozen weight's squared norm per output feature, fp32 [out].
    // With it the norm of the adapted weight of a low-rank pair is formed from
    // the factors ([out, r] products) instead of the dense [out, in] sum.
    // Constant; may be undefined (the dense form is used then).
    at::Tensor base_norm_sq;
    double scale = 1.0;
};

using AdapterTable = std::unordered_map<const void*, Adapter>;

// The step's flat fp32 gradient and where each bound adapter tensor sits in
// it. A backward that produces an adapter tensor's gradient long before the
// step's graph finishes (a checkpointed block) adds it here at once instead
// of handing the engine a small tensor to hold until the end of the step.
struct GradientSink {
    at::Tensor flat;                                        // fp32 [numel]
    std::unordered_map<const void*, std::int64_t> offsets;  // bound tensor -> first element
};

inline thread_local const AdapterTable* active_adapters = nullptr;
inline thread_local const GradientSink* active_gradient_sink = nullptr;

class AdapterScope {
public:
    explicit AdapterScope(const AdapterTable* table, const GradientSink* sink = nullptr) noexcept
        : previous_(active_adapters), previous_sink_(active_gradient_sink) {
        active_adapters = table;
        active_gradient_sink = sink;
    }
    ~AdapterScope() {
        active_adapters = previous_;
        active_gradient_sink = previous_sink_;
    }
    AdapterScope(const AdapterScope&) = delete;
    AdapterScope& operator=(const AdapterScope&) = delete;

    static const Adapter* find(const void* module) noexcept {
        if (!active_adapters) return nullptr;
        const auto found = active_adapters->find(module);
        return found == active_adapters->end() ? nullptr : &found->second;
    }

private:
    const AdapterTable* previous_;
    const GradientSink* previous_sink_;
};

// [training] adapter_kernel: a plain low-rank adapter's two small GEMMs as
// one owned tensor-core kernel in each direction, and its factor gradients
// written by the library straight into the flat gradient (K-8,
// train_adapter_gemm.hpp), wherever the kernel takes the layer.
void set_adapter_kernel(bool enabled);

// Whether this adapter's backward puts its gradients straight into `sink`
// (every tensor it trains has a place there) instead of returning them
// through the engine.
bool adapter_sinks_directly(const Adapter& adapter, const GradientSink* sink);

// base_out + delta(input). `weight` and `bias` are the frozen dense layer
// tensors, needed only by DoRA; they may be undefined otherwise.
at::Tensor apply_linear_adapter(const Adapter& adapter, const at::Tensor& input,
                                const at::Tensor& base_out, const at::Tensor& weight,
                                const at::Tensor& bias);

// A plain low-rank adapter together with the frozen dense layer under it, as
// one recorded operator (K-8): Y = x W^T + b + s (x A^T) B^T, and for an
// upstream gradient G: dX = G W + (s G B) A, with the factors' gradients
// written into the step's flat gradient. Taken apart, the frozen layer is a
// node of its own, the adapter another, and the engine adds their two input
// gradients: one more launch and one more node for every adapted layer.
// `adapter_owns_base` says when this form applies: a recording step whose
// sink has a place for both factors, no DoRA, and an input of rows.
bool adapter_owns_base(const Adapter& adapter, const at::Tensor& input);
at::Tensor adapted_linear_recorded(const Adapter& adapter, const at::Tensor& input,
                                   const at::Tensor& weight, const at::Tensor& bias);

// The same for a 2-D convolution with a low-rank pair (LoCon): down is the
// layer's own kernel geometry at rank r, up is 1x1. `input` is the tensor the
// base convolution read; stride, padding and dilation are the layer's.
at::Tensor apply_conv_adapter(const Adapter& adapter, const at::Tensor& input,
                              const at::Tensor& base_out, std::int64_t stride,
                              std::int64_t padding, std::int64_t dilation);

}  // namespace foxburrow::train
