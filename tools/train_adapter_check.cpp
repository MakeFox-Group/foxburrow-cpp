// train_adapter_check -- the recorded adapter operators (train_adapter.cpp)
// against autograd over the expressions they replace, on the CPU.
//
// For every adapter form, the gradient of a random linear functional of the
// layer output is computed twice: by autograd through the plain expression,
// and by the recorded operator, which writes the trained tensors' gradients
// into a flat fp32 vector and returns the input's and the base output's.
// Prints the largest relative difference per form and exits non-zero when
// one exceeds fp32 rounding.

#include "foxburrow/train_adapter.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using foxburrow::train::Adapter;
using foxburrow::train::AdapterScope;
using foxburrow::train::GradientSink;

namespace {

struct Named {
    const char* name;
    at::Tensor Adapter::* field;
};
const std::vector<Named> kFields{
    {"down", &Adapter::down}, {"up", &Adapter::up}, {"w1", &Adapter::w1}, {"w1a", &Adapter::w1a},
    {"w1b", &Adapter::w1b}, {"w2", &Adapter::w2}, {"w2a", &Adapter::w2a}, {"w2b", &Adapter::w2b},
    {"magnitude", &Adapter::magnitude}};

double relative(const at::Tensor& got, const at::Tensor& want) {
    const double scale = want.abs().max().item<double>();
    const double error = (got.to(at::kDouble) - want.to(at::kDouble)).abs().max().item<double>();
    return scale > 0.0 ? error / scale : error;
}

// `forward(adapter, input, base)` applies the adapter both ways.
bool check(const std::string& label, Adapter adapter, const at::Tensor& input_values,
           const at::Tensor& base_values,
           const std::function<at::Tensor(const Adapter&, const at::Tensor&, const at::Tensor&)>& forward) {
    at::Tensor functional;
    std::vector<at::Tensor> reference;      // per field, then input, then base
    {
        // Reference: leaves, the expression, autograd.
        Adapter leaves = adapter;
        std::vector<at::Tensor> wanted;
        for (const auto& named : kFields) {
            auto& tensor = leaves.*(named.field);
            if (!tensor.defined()) continue;
            tensor = tensor.detach().clone().requires_grad_(true);
            wanted.push_back(tensor);
        }
        const auto input = input_values.detach().clone().requires_grad_(true);
        const auto base = base_values.detach().clone().requires_grad_(true);
        wanted.push_back(input);
        wanted.push_back(base);
        const auto out = forward(leaves, input, base);
        functional = torch::randn_like(out);
        reference = torch::autograd::grad({(out * functional).sum()}, wanted);
    }
    // Recorded: the same tensors as slices of one flat vector's gradient.
    GradientSink sink;
    std::int64_t numel = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> places;
    for (const auto& named : kFields) {
        auto& tensor = adapter.*(named.field);
        if (!tensor.defined()) continue;
        tensor = tensor.detach().clone().requires_grad_(true);
        sink.offsets.emplace(tensor.unsafeGetTensorImpl(), numel);
        places.emplace_back(numel, tensor.numel());
        numel += tensor.numel();
    }
    sink.flat = torch::zeros({numel}, torch::kFloat32);
    const auto input = input_values.detach().clone().requires_grad_(true);
    const auto base = base_values.detach().clone().requires_grad_(true);
    at::Tensor out;
    {
        foxburrow::train::AdapterTable table;
        AdapterScope scope(&table, &sink);
        out = forward(adapter, input, base);
    }
    if (!foxburrow::train::adapter_sinks_directly(adapter, &sink)) {
        std::printf("%-28s FAILED: the adapter does not use the sink\n", label.c_str());
        return false;
    }
    (out * functional).sum().backward();
    double worst = 0.0;
    for (std::size_t index = 0; index < places.size(); ++index)
        worst = std::max(worst, relative(sink.flat.narrow(0, places[index].first, places[index].second),
                                         reference[index].reshape({-1})));
    worst = std::max(worst, relative(input.grad(), reference[places.size()]));
    worst = std::max(worst, relative(base.grad(), reference[places.size() + 1]));
    const bool ok = worst < 2e-4;
    std::printf("%-28s worst relative gradient difference %.2e  %s\n", label.c_str(), worst,
                ok ? "ok" : "FAILED");
    return ok;
}

}  // namespace

int main() {
    torch::manual_seed(20261006);
    const std::int64_t in = 48, out = 40, rank = 6;
    const auto weight = torch::randn({out, in}) * 0.1;
    const auto bias = torch::randn({out}) * 0.1;
    const auto x = torch::randn({3, 5, in});
    const auto base = torch::linear(x, weight, bias);
    const auto linear = [&](const Adapter& adapter, const at::Tensor& input, const at::Tensor& base_out) {
        return foxburrow::train::apply_linear_adapter(adapter, input, base_out, weight, bias);
    };
    const auto magnitude = [&] { return at::linalg_vector_norm(weight, 2, at::IntArrayRef{1}) * 1.1; };
    bool ok = true;

    {
        Adapter adapter;
        adapter.scale = 0.7;
        adapter.down = torch::randn({rank, in}) * 0.2;
        adapter.up = torch::randn({out, rank}) * 0.2;
        ok &= check("lora", adapter, x, base, linear);
        // The same adapter as one operator with the frozen layer under it
        // (what a recording step runs); the base output is only added on, so
        // the comparison still covers its gradient.
        const auto owned = [&](const Adapter& bound, const at::Tensor& input, const at::Tensor& base_out) {
            if (foxburrow::train::adapter_owns_base(bound, input))
                return foxburrow::train::adapted_linear_recorded(bound, input, weight, bias) + base_out;
            return foxburrow::train::apply_linear_adapter(bound, input, torch::linear(input, weight, bias),
                                                          weight, bias) + base_out;
        };
        ok &= check("lora with its frozen layer", adapter, x, base, owned);
        adapter.magnitude = magnitude();
        ok &= check("lora + dora (dense norm)", adapter, x, base, linear);
        adapter.base_norm_sq = weight.square().sum(std::vector<std::int64_t>{1});
        ok &= check("lora + dora (factored norm)", adapter, x, base, linear);
        // A layer without a bias: the rescaled sum is formed in the frozen
        // layer's own output.
        ok &= check("lora + dora (no bias)", adapter, x, torch::linear(x, weight),
            [&](const Adapter& bound, const at::Tensor& input, const at::Tensor& base_out) {
                return foxburrow::train::apply_linear_adapter(bound, input, base_out, weight, at::Tensor());
            });
    }
    {
        Adapter adapter;
        adapter.kind = Adapter::Kind::LoHa;
        adapter.scale = 0.5;
        adapter.w1a = torch::randn({out, rank}) * 0.3;
        adapter.w1b = torch::randn({rank, in}) * 0.3;
        adapter.w2a = torch::randn({out, rank}) * 0.3;
        adapter.w2b = torch::randn({rank, in}) * 0.3;
        ok &= check("loha", adapter, x, base, linear);
        adapter.magnitude = magnitude();
        ok &= check("loha + dora", adapter, x, base, linear);
    }
    {
        Adapter adapter;
        adapter.kind = Adapter::Kind::LoKr;
        adapter.scale = 0.9;
        adapter.w1 = torch::randn({8, 8}) * 0.3;          // out = 8 * 5, in = 8 * 6
        adapter.w2 = torch::randn({5, 6}) * 0.3;
        ok &= check("lokr (full second factor)", adapter, x, base, linear);
        adapter.w2 = at::Tensor();
        adapter.w2a = torch::randn({5, 2}) * 0.3;
        adapter.w2b = torch::randn({2, 6}) * 0.3;
        ok &= check("lokr (low-rank second)", adapter, x, base, linear);
        adapter.w1a = torch::randn({8, 3}) * 0.3;
        adapter.w1b = torch::randn({3, 8}) * 0.3;
        adapter.w1 = at::Tensor();
        ok &= check("lokr (both low-rank)", adapter, x, base, linear);
        adapter.magnitude = magnitude();
        ok &= check("lokr + dora", adapter, x, base, linear);
    }
    struct Geometry { const char* name; std::int64_t kernel, stride, padding, dilation, height, width; };
    for (const auto& geometry : {Geometry{"locon 3x3", 3, 1, 1, 1, 9, 7}, Geometry{"locon 3x3 stride 2", 3, 2, 1, 1, 10, 8},
                                 Geometry{"locon 3x3 stride 2, odd", 3, 2, 1, 1, 9, 7},
                                 Geometry{"locon 1x1", 1, 1, 0, 1, 6, 5}, Geometry{"locon 3x3 dilated", 3, 1, 2, 2, 9, 9}}) {
        const std::int64_t channels = 12, features = 10, r = 4;
        const auto kernel = torch::randn({features, channels, geometry.kernel, geometry.kernel}) * 0.1;
        const auto image = torch::randn({2, channels, geometry.height, geometry.width});
        const auto through = torch::conv2d(image, kernel, {}, {geometry.stride, geometry.stride},
            {geometry.padding, geometry.padding}, {geometry.dilation, geometry.dilation});
        Adapter adapter;
        adapter.kind = Adapter::Kind::LoCon;
        adapter.scale = 0.6;
        adapter.down = torch::randn({r, channels, geometry.kernel, geometry.kernel}) * 0.2;
        adapter.up = torch::randn({features, r, 1, 1}) * 0.2;
        ok &= check(geometry.name, adapter, image, through,
            [&](const Adapter& bound, const at::Tensor& input, const at::Tensor& base_out) {
                return foxburrow::train::apply_conv_adapter(bound, input, base_out, geometry.stride,
                                                            geometry.padding, geometry.dilation);
            });
    }
    {
        // Nothing asking for a gradient (a preview with gradient mode off; a
        // validation forward with it on): the plain low-rank adapter is
        // accumulated into the layer's own output, and gives what the
        // written-out expression gives. DoRA never writes into it.
        const auto forward = [&](c10::ScalarType dtype, bool grad_mode, bool dora) {
            Adapter adapter;
            adapter.scale = 0.7;
            adapter.down = (torch::randn({rank, in}) * 0.2).to(dtype);
            adapter.up = (torch::randn({out, rank}) * 0.2).to(dtype);
            if (dora) adapter.magnitude = magnitude();
            const auto input = x.to(dtype);
            const auto frozen = weight.to(dtype), offset = bias.to(dtype);
            at::AutoGradMode mode(grad_mode);
            auto layer_out = torch::linear(input, frozen, offset);
            const auto before = layer_out.clone();
            const auto expression = before + adapter.scale * torch::linear(torch::linear(input, adapter.down),
                                                                             adapter.up);
            const auto result = foxburrow::train::apply_linear_adapter(adapter, input, layer_out, frozen, offset);
            const bool in_place = result.is_same(layer_out) && !torch::equal(layer_out, before);
            const double difference = dora ? 0.0 : relative(result.to(at::kFloat), expression.to(at::kFloat));
            return std::pair<bool, double>{in_place, difference};
        };
        bool in_place = true;
        double worst_fp32 = 0.0, worst_bf16 = 0.0;
        for (const auto dtype : {at::kFloat, at::kBFloat16}) {
            for (const bool grad_mode : {false, true}) {
                const auto [written, difference] = forward(dtype, grad_mode, /*dora=*/false);
                in_place = in_place && written;
                (dtype == at::kFloat ? worst_fp32 : worst_bf16) = std::max(
                    dtype == at::kFloat ? worst_fp32 : worst_bf16, difference);
            }
        }
        const bool dora_apart = !forward(at::kFloat, true, /*dora=*/true).first
            && !forward(at::kFloat, false, /*dora=*/true).first;
        // (bf16 keeps eight bits: the accumulated sum is rounded once, the
        // expression's three times, so they differ by a few of its steps)
        const bool held = in_place && worst_fp32 < 2e-6 && worst_bf16 < 2e-2 && dora_apart;
        std::printf("%-28s worst relative difference from the expression: fp32 %.2e, bf16 %.2e  %s\n",
                    "lora, nothing recorded", worst_fp32, worst_bf16, held ? "ok" : "FAILED");
        ok &= held;
    }
    std::printf(ok ? "all adapter operators agree with autograd\n" : "ADAPTER CHECK FAILED\n");
    return ok ? 0 : 1;
}
