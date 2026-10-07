#include "foxburrow/train_adapter.hpp"

#include "foxburrow/train_autograd.hpp"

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

namespace {

// Where a bound adapter tensor sits in the step's flat gradient, or -1.
std::int64_t sink_offset(const GradientSink* sink, const at::Tensor& tensor) {
    if (!sink || !sink->flat.defined() || !tensor.defined()) return -1;
    const auto found = sink->offsets.find(tensor.unsafeGetTensorImpl());
    return found == sink->offsets.end() ? -1 : found->second;
}

}  // namespace

bool adapter_sinks_directly(const Adapter& adapter, const GradientSink* sink) {
    return (adapter.kind == Adapter::Kind::Lora || adapter.kind == Adapter::Kind::LoCon)
        && !adapter.magnitude.defined() && adapter.down.dim() == 2 && adapter.up.dim() == 2
        && sink_offset(sink, adapter.down) >= 0 && sink_offset(sink, adapter.up) >= 0;
}

namespace {

// The low-rank adapter of a linear layer as one recorded operator:
//   T = x A^T,  Y = base + s T B^T        (A = down [r, in], B = up [out, r])
// and for an upstream gradient G of Y:
//   U = G B,  dB = s G^T T,  dA = s U^T x,  dX = s U A,  dBase = G.
// dA and dB are final here (only this layer reads A and B), so they go into
// the step's flat gradient at once. Left to the engine they would be two small
// tensors per layer held until the step's graph finishes, each sitting in
// whatever pool block happened to be free -- storage a plan cannot place.
at::Tensor lora_linear_recorded(const Adapter& adapter, const GradientSink& sink,
    const at::Tensor& input, const at::Tensor& base_out) {
    struct Saved {
        at::Tensor input, projected, down, up, flat;
        std::int64_t down_offset = 0, up_offset = 0;
        double scale = 1.0;
        bool input_needs = false;
    };
    const auto saved = std::make_shared<Saved>();
    saved->input = input.detach();
    saved->down = adapter.down.detach();
    saved->up = adapter.up.detach();
    saved->flat = sink.flat;
    saved->down_offset = sink_offset(&sink, adapter.down);
    saved->up_offset = sink_offset(&sink, adapter.up);
    saved->scale = adapter.scale;
    saved->input_needs = input.requires_grad();
    return differentiable("lora_linear", {input, base_out},
        [&]() -> std::vector<at::Tensor> {
            saved->projected = at::linear(saved->input, saved->down);
            return {base_out.detach() + adapter.scale * at::linear(saved->projected, saved->up)};
        },
        [saved](const std::vector<at::Tensor>&) -> Backward {
            return [saved](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                const auto& upstream = grads.at(0);
                const auto rank = saved->down.size(0);
                const auto by_rank = at::matmul(upstream, saved->up);                    // U [..., r]
                const auto upstream_rows = upstream.reshape({-1, upstream.size(-1)});
                const auto projected_rows = saved->projected.reshape({-1, rank});
                const auto by_rank_rows = by_rank.reshape({-1, rank});
                const auto input_rows = saved->input.reshape({-1, saved->input.size(-1)});
                const auto up_gradient = at::mm(upstream_rows.t(), projected_rows);     // [out, r]
                const auto down_gradient = at::mm(by_rank_rows.t(), input_rows);        // [r, in]
                saved->flat.narrow(0, saved->up_offset, up_gradient.numel())
                    .add_(up_gradient.reshape({-1}).to(at::kFloat), saved->scale);
                saved->flat.narrow(0, saved->down_offset, down_gradient.numel())
                    .add_(down_gradient.reshape({-1}).to(at::kFloat), saved->scale);
                at::Tensor input_gradient;
                if (saved->input_needs)
                    input_gradient = at::matmul(by_rank, saved->down) * saved->scale;
                return {input_gradient, upstream};
            };
        }, /*always_record=*/true).at(0);
}

}  // namespace

at::Tensor apply_linear_adapter(const Adapter& adapter, const at::Tensor& input,
                                const at::Tensor& base_out, const at::Tensor& weight,
                                const at::Tensor& bias) {
    if (at::GradMode::is_enabled() && adapter_sinks_directly(adapter, active_gradient_sink))
        return lora_linear_recorded(adapter, *active_gradient_sink, input, base_out);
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
