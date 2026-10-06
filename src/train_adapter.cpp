#include "foxburrow/train_adapter.hpp"

#include <ATen/ATen.h>

#include <stdexcept>

namespace foxburrow::train {

namespace {

at::Tensor factor(const at::Tensor& whole, const at::Tensor& a, const at::Tensor& b) {
    if (whole.defined()) return whole;
    if (!a.defined() || !b.defined())
        throw std::logic_error("training adapter factor is incomplete");
    return at::mm(a, b);
}

// The weight delta of the forms that are not a plain low-rank pair, as a
// [out, in] matrix. These are built once per step from small factors.
at::Tensor delta_weight(const Adapter& adapter) {
    switch (adapter.kind) {
        case Adapter::Kind::LoHa:
            return factor({}, adapter.w1a, adapter.w1b) * factor({}, adapter.w2a, adapter.w2b);
        case Adapter::Kind::LoKr:
            return at::kron(factor(adapter.w1, adapter.w1a, adapter.w1b),
                            factor(adapter.w2, adapter.w2a, adapter.w2b));
        case Adapter::Kind::Full:
            return adapter.w1;
        default:
            throw std::logic_error("training adapter kind has no dense weight delta");
    }
}

}  // namespace

at::Tensor apply_linear_adapter(const Adapter& adapter, const at::Tensor& input,
                                const at::Tensor& base_out, const at::Tensor& weight,
                                const at::Tensor& bias) {
    at::Tensor delta;
    if (adapter.kind == Adapter::Kind::Lora || adapter.kind == Adapter::Kind::LoCon) {
        delta = at::linear(at::linear(input, adapter.down), adapter.up);
    } else {
        delta = at::linear(input, delta_weight(adapter));
    }
    if (adapter.magnitude.defined()) {
        // DoRA: W' = m * (W + s dW) / ||W + s dW||, norm per output feature.
        // The norm is detached, as the DoRA reference does: the gradient
        // reaches the direction through the numerator only.
        if (!weight.defined() || weight.dim() != 2)
            throw std::logic_error("DoRA requires the frozen dense weight of its layer");
        at::Tensor adapted_weight;
        if (adapter.kind == Adapter::Kind::Lora || adapter.kind == Adapter::Kind::LoCon)
            adapted_weight = at::mm(adapter.up, adapter.down);
        else
            adapted_weight = delta_weight(adapter);
        const auto norm = (weight.to(at::kFloat) + adapter.scale * adapted_weight.to(at::kFloat))
            .norm(2, std::vector<std::int64_t>{1}, false).detach();
        const auto ratio = (adapter.magnitude.to(at::kFloat) / norm).to(base_out.scalar_type());
        // The bias is outside the magnitude: only x W'^T is rescaled.
        if (bias.defined() && bias.numel())
            return (base_out - bias + adapter.scale * delta) * ratio + bias;
        return (base_out + adapter.scale * delta) * ratio;
    }
    return base_out + adapter.scale * delta;
}

}  // namespace foxburrow::train
