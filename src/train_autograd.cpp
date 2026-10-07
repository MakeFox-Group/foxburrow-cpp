#include "foxburrow/train_autograd.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/fused_norm.hpp"
#include "foxburrow/group_norm_nhwc.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/train_adapter.hpp"

#include <ATen/ATen.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/library.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>

namespace foxburrow::train {

namespace {
thread_local bool training_step_active = false;
}  // namespace

StageThreadAutograd::StageThreadAutograd()
    : saved_(c10::AutogradState::get_tls_state()), previous_(training_step_active) {
    auto state = saved_;
    state.set_grad_mode(true);
    state.set_inference_mode(false);
    state.set_multithreading_enabled(false);
    c10::AutogradState::set_tls_state(state);
    training_step_active = true;
}

StageThreadAutograd::~StageThreadAutograd() {
    training_step_active = previous_;
    c10::AutogradState::set_tls_state(saved_);
}

bool StageThreadAutograd::active() noexcept { return training_step_active; }

namespace {
thread_local bool deterministic_operators = false;
}  // namespace

DeterministicScope::DeterministicScope(bool enabled) noexcept : previous_(deterministic_operators) {
    deterministic_operators = enabled;
}
DeterministicScope::~DeterministicScope() { deterministic_operators = previous_; }
bool DeterministicScope::enabled() noexcept { return deterministic_operators; }

bool needs_grad(const std::vector<at::Tensor>& inputs) {
    if (!at::GradMode::is_enabled()) return false;
    for (const auto& input : inputs)
        if (input.defined() && input.requires_grad()) return true;
    return false;
}

namespace {

// A graph node whose backward is an arbitrary function of the output
// gradients. The engine hands apply() one gradient per output and expects one
// per recorded input edge.
struct OperatorBackward final : torch::autograd::Node {
    std::string label;
    Backward backward;
    std::size_t input_count = 0;

    std::string name() const override { return label; }
    void release_variables() override { backward = nullptr; }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        if (!backward)
            throw std::logic_error(label + ": backward ran after its saved state was released");
        at::AutoGradMode no_grad(false);
        auto result = backward(grads);
        if (result.size() != input_count)
            throw std::logic_error(label + ": backward returned the wrong number of gradients");
        return result;
    }
};

}  // namespace

std::vector<at::Tensor> differentiable(const char* name,
    const std::vector<at::Tensor>& inputs,
    const std::function<std::vector<at::Tensor>()>& forward,
    const std::function<Backward(const std::vector<at::Tensor>& outputs)>& make_backward,
    bool always_record) {
    const bool record = always_record ? at::GradMode::is_enabled() : needs_grad(inputs);
    std::vector<at::Tensor> outputs;
    {
        // Below the autograd and view-tracking keys, as a generated operator
        // kernel runs: nothing inside records a graph, and an output that is
        // a view of a kernel-internal tensor is not tracked as a no-grad view.
        at::AutoDispatchBelowADInplaceOrView below;
        outputs = forward();
    }
    if (!record) return outputs;
    auto node = c10::make_intrusive<OperatorBackward>();
    node->label = name;
    node->input_count = inputs.size();
    node->set_next_edges(torch::autograd::collect_next_edges(inputs));
    node->backward = make_backward(outputs);
    for (const auto& output : outputs) {
        if (output.defined() && !torch::autograd::isDifferentiableType(output.scalar_type())) {
            node->add_input_metadata(torch::autograd::Node::undefined_input());
            continue;
        }
        torch::autograd::set_history(output, node);
    }
    return outputs;
}

namespace {

thread_local bool checkpointing_enabled = false;

// The tensors of one adapter, in a fixed order.
std::vector<at::Tensor*> adapter_fields(Adapter& adapter) {
    return {&adapter.down, &adapter.up, &adapter.w1, &adapter.w1a, &adapter.w1b,
            &adapter.w2, &adapter.w2a, &adapter.w2b, &adapter.magnitude};
}

}  // namespace

namespace {
std::atomic<int> kernel_checks_remaining{0};
}  // namespace

bool take_kernel_check(const at::Tensor& sample) {
    if (sample.is_meta()) return false;
    int left = kernel_checks_remaining.load(std::memory_order_relaxed);
    while (left > 0)
        if (kernel_checks_remaining.compare_exchange_weak(left, left - 1)) return true;
    return false;
}

namespace {

// A backward kernel's result against autograd over the operator expression
// it replaces, for the same input and upstream gradient.
void report_kernel_check(const char* what, const at::Tensor& got, const at::Tensor& input,
    const at::Tensor& upstream, const std::function<at::Tensor(const at::Tensor&)>& expression) {
    at::Tensor want;
    {
        at::AutoGradMode record(true);
        const auto leaf = input.detach().requires_grad_(true);
        want = torch::autograd::grad({expression(leaf)}, {leaf}, {upstream.to(input.scalar_type())}).at(0);
    }
    at::AutoGradMode no_grad(false);
    const auto a = got.detach().to(at::kFloat), b = want.detach().to(at::kFloat);
    const auto difference = (a - b).abs();
    spdlog::info("[train-kernel-check] {} shape={} max_abs_diff={:.3e} reference_max={:.3e} "
                 "mean_abs_diff={:.3e} reference_mean_abs={:.3e}",
                 what, c10::str(got.sizes()), difference.max().item<float>(), b.abs().max().item<float>(),
                 difference.mean().item<float>(), b.abs().mean().item<float>());
}

}  // namespace

void set_kernel_checks(int count) { kernel_checks_remaining.store(std::max(0, count)); }

namespace {
std::atomic<bool> pool_probe{false};
std::atomic<int> meta_probes{0}, stage_probes{0};
}  // namespace

void set_pool_probe(bool enabled) { pool_probe.store(enabled); }

void probe_live_blocks(const char* where, const at::Tensor& sample, std::size_t bytes) {
    if (!pool_probe.load(std::memory_order_relaxed)) return;
    constexpr int kBudget = 40;
    std::size_t live = 0, tiny = 0;
    if (sample.is_meta()) {
        if (meta_probes.fetch_add(1) >= kBudget) return;
        auto in_use = current_meta_pool_slot_sizes();
        for (const auto size : current_meta_pool_state().free_slots)
            if (const auto found = std::find(in_use.begin(), in_use.end(), size); found != in_use.end())
                in_use.erase(found);
        for (const auto size : in_use) { live += size == bytes; tiny += size <= 512; }
        spdlog::info("[train-probe] side=plan where={} live_{}={} live_tiny={}", where, bytes, live, tiny);
        if (std::string_view(where) == "cross:v_proj") {
            std::map<std::size_t, int> free;
            for (const auto size : current_meta_pool_state().free_slots) ++free[size];
            std::string text;
            for (const auto& [size, count] : free) text += " " + std::to_string(size) + "x" + std::to_string(count);
            spdlog::info("[train-probe] side=plan free:{}", text);
        }
        return;
    }
    if (!sample.is_cuda() || stage_probes.fetch_add(1) >= kBudget) return;
    const auto& owner = fb::ExecutionScope::current();
    auto* arena = owner ? fb::FbCudaAllocator::instance().arena(sample.device().index()) : nullptr;
    if (!arena) return;
    for (const auto size : arena->execution_pool_block_sizes(*owner, /*live_only=*/true)) {
        live += size == bytes;
        tiny += size <= 512;
    }
    spdlog::info("[train-probe] side=stage where={} live_{}={} live_tiny={}", where, bytes, live, tiny);
    if (std::string_view(where) == "cross:v_proj") {
        std::map<std::size_t, int> free;
        for (const auto size : arena->execution_pool_block_sizes(*owner)) ++free[size];
        for (const auto size : arena->execution_pool_block_sizes(*owner, /*live_only=*/true)) --free[size];
        std::string text;
        for (const auto& [size, count] : free)
            if (count) text += " " + std::to_string(size) + "x" + std::to_string(count);
        std::string waiting;
        std::map<std::size_t, int> pending;
        for (const auto size : arena->execution_pool_waiting_sizes(*owner)) ++pending[size];
        for (const auto& [size, count] : pending)
            waiting += " " + std::to_string(size) + "x" + std::to_string(count);
        spdlog::info("[train-probe] side=stage free:{} | of which waiting on a stream:{}", text, waiting);
    }
}

at::Tensor geglu_recorded(const at::Tensor& h, std::int64_t ffn) {
    if (!needs_grad({h})) return fused::geglu_fused(h, ffn);
    // Host tensors keep the operator expression, which autograd differentiates.
    if (!h.is_cuda() && !h.is_meta())
        return h.narrow(-1, 0, ffn) * at::gelu(h.narrow(-1, ffn, ffn));
    const auto input = h.detach();
    return differentiable("geglu", {h},
        [&]() -> std::vector<at::Tensor> { return {fused::geglu_fused(input, ffn)}; },
        [input, ffn](const std::vector<at::Tensor>&) -> Backward {
            return [input, ffn](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                auto result = fused::geglu_fused_backward(input, grads.at(0), ffn);
                if (take_kernel_check(input))
                    report_kernel_check("geglu d/dh", result, input, grads.at(0), [ffn](const at::Tensor& x) {
                        return x.narrow(-1, 0, ffn) * at::gelu(x.narrow(-1, ffn, ffn));
                    });
                return {result};
            };
        }).at(0);
}

at::Tensor group_norm_nhwc_recorded(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, std::int64_t groups, double eps, bool silu) {
    if (!needs_grad({input})) return fused::group_norm_nhwc(input, weight, bias, groups, eps, silu);
    struct Saved { at::Tensor input, statistics; };
    const auto saved = std::make_shared<Saved>();
    saved->input = input.detach();
    return differentiable("group_norm_nhwc", {input},
        [&]() -> std::vector<at::Tensor> {
            return {fused::group_norm_nhwc(saved->input, weight, bias, groups, eps, silu,
                                           &saved->statistics)};
        },
        [saved, weight, bias, groups, eps, silu](const std::vector<at::Tensor>&) -> Backward {
            return [saved, weight, bias, groups, eps, silu](const std::vector<at::Tensor>& grads)
                       -> std::vector<at::Tensor> {
                auto result = fused::group_norm_nhwc_backward(saved->input, weight, bias,
                                                              saved->statistics, grads.at(0), groups, silu);
                if (take_kernel_check(saved->input))
                    report_kernel_check(silu ? "group_norm+silu d/dx" : "group_norm d/dx", result,
                        saved->input, grads.at(0), [&](const at::Tensor& x) {
                            const auto normalised = at::group_norm(x, groups, weight, bias, eps,
                                                                   /*cudnn_enabled=*/true);
                            return silu ? at::silu(normalised) : normalised;
                        });
                return {result};
            };
        }).at(0);
}

CheckpointingScope::CheckpointingScope(bool enabled) noexcept : previous_(checkpointing_enabled) {
    checkpointing_enabled = enabled;
}
CheckpointingScope::~CheckpointingScope() { checkpointing_enabled = previous_; }
bool CheckpointingScope::enabled() noexcept { return checkpointing_enabled; }

at::Tensor checkpoint_block(const char* name, torch::nn::Module& block,
    const std::vector<at::Tensor>& inputs,
    std::function<at::Tensor(const std::vector<at::Tensor>&)> forward) {
    // The adapters bound to this block's layers for the running step.
    std::vector<std::pair<const void*, Adapter>> bound;
    if (active_adapters) {
        if (const auto* own = AdapterScope::find(&block)) bound.emplace_back(&block, *own);
        for (const auto& module : block.modules(/*include_self=*/false))
            if (const auto* adapter = AdapterScope::find(module.get())) bound.emplace_back(module.get(), *adapter);
    }
    auto node_inputs = inputs;
    for (auto& [module, adapter] : bound)
        for (auto* field : adapter_fields(adapter))
            if (field->defined()) node_inputs.push_back(*field);
    if (!needs_grad(node_inputs)) return forward(inputs);

    auto outputs = differentiable(name, node_inputs,
        [&]() -> std::vector<at::Tensor> { return {forward(inputs)}; },
        [inputs, bound, forward](const std::vector<at::Tensor>&) -> Backward {
            return [inputs, bound, forward](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                at::AutoGradMode record(true);
                const auto* sink = active_gradient_sink;
                // One fresh leaf per node input; the re-run reads these.
                // `place` is where a leaf's gradient goes in the step's flat
                // gradient, or -1 when it is returned to the engine.
                // `slot` is the leaf's position among the node's inputs.
                std::vector<at::Tensor> leaves, block_inputs;
                std::vector<std::int64_t> place;
                std::vector<std::size_t> slot;
                std::size_t node_inputs = 0;
                for (const auto& input : inputs) {
                    auto leaf = input.detach();
                    if (input.requires_grad()) leaf.requires_grad_(true);
                    leaves.push_back(leaf);
                    place.push_back(-1);
                    slot.push_back(node_inputs++);
                    block_inputs.push_back(std::move(leaf));
                }
                AdapterTable table;
                for (auto [module, adapter] : bound) {
                    // An adapter whose backward writes into the flat gradient
                    // itself is re-run as it is bound; it needs no leaves.
                    const bool direct = adapter_sinks_directly(adapter, sink);
                    for (auto* field : adapter_fields(adapter)) {
                        if (!field->defined()) continue;
                        const auto position = node_inputs++;
                        if (direct) continue;
                        std::int64_t offset = -1;
                        if (sink && sink->flat.defined())
                            if (const auto found = sink->offsets.find(field->unsafeGetTensorImpl());
                                found != sink->offsets.end())
                                offset = found->second;
                        auto leaf = field->detach().requires_grad_(true);
                        *field = leaf;
                        leaves.push_back(std::move(leaf));
                        place.push_back(offset);
                        slot.push_back(position);
                    }
                    table.emplace(module, std::move(adapter));
                }
                at::Tensor output;
                {
                    AdapterScope scope(&table, sink);
                    CheckpointingScope nested(false);
                    output = forward(block_inputs);
                }
                std::vector<at::Tensor> result(node_inputs);
                if (!output.requires_grad()) return result;
                // backward(), not grad(): the adapters that write into the
                // flat gradient are not leaves here, and a block whose input
                // needs no gradient may have nothing else to ask for.
                torch::autograd::backward({output}, {grads.at(0)}, /*retain_graph=*/false,
                                          /*create_graph=*/false);
                // An adapter gradient is final here: no other node of the
                // step contributes to it. It goes into the flat gradient now,
                // so the engine is not left holding one small tensor per
                // adapter tensor, per block, until the step's graph finishes.
                at::AutoGradMode no_grad(false);
                for (std::size_t index = 0; index < leaves.size(); ++index) {
                    if (!leaves[index].requires_grad()) continue;
                    auto gradient = leaves[index].grad();
                    if (place[index] < 0 || !gradient.defined()) {
                        result[slot[index]] = std::move(gradient);
                        continue;
                    }
                    sink->flat.narrow(0, place[index], gradient.numel())
                        .add_(gradient.reshape({-1}).to(at::kFloat));
                }
                return result;
            };
        });
    return outputs.at(0);
}

namespace {

std::vector<std::int64_t> concrete(c10::SymIntArrayRef values) {
    std::vector<std::int64_t> result;
    result.reserve(values.size());
    for (const auto& value : values) result.push_back(value.expect_int());
    return result;
}

// Gradient of a frozen convolution with respect to its input is the transposed
// convolution of the output gradient with the same filter (and the reverse for
// a transposed forward). Both go through at::convolution, so on CUDA they run
// the prepared cuDNN plan declared for that geometry and on Meta they declare
// it, exactly like a forward convolution.
std::tuple<at::Tensor, at::Tensor, at::Tensor> convolution_backward_managed(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& weight,
    at::OptionalSymIntArrayRef bias_sizes, c10::SymIntArrayRef stride_sym,
    c10::SymIntArrayRef padding_sym, c10::SymIntArrayRef dilation_sym, bool transposed,
    c10::SymIntArrayRef output_padding_sym, c10::SymInt groups_sym, std::array<bool, 3> output_mask) {
    (void)output_padding_sym;
    const auto stride = concrete(stride_sym), padding = concrete(padding_sym),
               dilation = concrete(dilation_sym);
    const auto groups = groups_sym.expect_int();
    const auto spatial = input.dim() - 2;
    const auto at_axis = [](const std::vector<std::int64_t>& values, std::int64_t axis) {
        return values.size() == 1 ? values[0] : values.at(static_cast<std::size_t>(axis));
    };
    at::Tensor grad_input, grad_weight, grad_bias;
    if (output_mask[0]) {
        if (!transposed) {
            std::vector<std::int64_t> extra(static_cast<std::size_t>(spatial), 0);
            for (std::int64_t axis = 0; axis < spatial; ++axis) {
                const auto produced = (grad_output.size(axis + 2) - 1) * at_axis(stride, axis)
                    - 2 * at_axis(padding, axis)
                    + at_axis(dilation, axis) * (weight.size(axis + 2) - 1) + 1;
                extra[static_cast<std::size_t>(axis)] = input.size(axis + 2) - produced;
                if (extra[static_cast<std::size_t>(axis)] < 0)
                    throw std::logic_error("convolution backward geometry is inconsistent");
            }
            grad_input = at::convolution(grad_output, weight, {}, stride, padding, dilation,
                                         /*transposed=*/true, extra, groups);
        } else {
            const std::vector<std::int64_t> none(static_cast<std::size_t>(spatial), 0);
            grad_input = at::convolution(grad_output, weight, {}, stride, padding, dilation,
                                         /*transposed=*/false, none, groups);
        }
    }
    if (output_mask[1])
        throw std::logic_error("convolution filter gradient requested without a prepared "
                               "backward-filter plan");
    if (output_mask[2]) {
        if (!bias_sizes) throw std::logic_error("convolution bias gradient requested without a bias");
        std::vector<std::int64_t> axes{0};
        for (std::int64_t axis = 2; axis < grad_output.dim(); ++axis) axes.push_back(axis);
        grad_bias = grad_output.sum(axes);
    }
    return {std::move(grad_input), std::move(grad_weight), std::move(grad_bias)};
}

// Meta mirrors of the installed CUDA backward kernels: the same tensors in the
// same order, so a planning replay's best-fit trace matches execution.

// native CUDA layer norm backward (layer_norm_kernel.cu): the input is made
// contiguous, each requested gradient is one empty_like, and the input-gradient
// kernel uses no scratch.
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_layer_norm_backward_meta(
    const at::Tensor& grad_out, const at::Tensor& input, c10::SymIntArrayRef normalized_shape,
    const at::Tensor& mean, const at::Tensor& rstd, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, std::array<bool, 3> output_mask) {
    (void)grad_out; (void)normalized_shape; (void)mean; (void)rstd;
    const auto contiguous = input.contiguous();
    at::Tensor grad_input, grad_weight, grad_bias;
    if (output_mask[0]) grad_input = at::empty_like(contiguous, {}, at::MemoryFormat::Contiguous);
    if (output_mask[1] && weight && weight->defined()) grad_weight = at::empty_like(*weight);
    if (output_mask[2] && bias && bias->defined()) grad_bias = at::empty_like(*bias);
    return {std::move(grad_input), std::move(grad_weight), std::move(grad_bias)};
}

// native CUDA group norm backward (group_norm_kernel.cu): the gradients, then
// per-(sample, channel) sums ds/db in the accumulation type, then for the
// input gradient the fused coefficients c1 [N, G, D] (with an affine weight),
// c2 and c3 [N, G].
std::tuple<at::Tensor, at::Tensor, at::Tensor> native_group_norm_backward_meta(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const std::optional<at::Tensor>& weight, c10::SymInt batch,
    c10::SymInt channels, c10::SymInt spatial_size, std::int64_t groups,
    std::array<bool, 3> output_mask) {
    (void)grad_out; (void)mean; (void)rstd;
    const auto n = batch.expect_int(), c = channels.expect_int(), spatial = spatial_size.expect_int();
    const bool affine = weight && weight->defined();
    at::Tensor grad_input, grad_weight, grad_bias;
    if (output_mask[0]) grad_input = at::empty_like(input, {}, at::MemoryFormat::Contiguous);
    if (output_mask[1] && affine) grad_weight = at::empty_like(*weight);
    if (output_mask[2] && affine) grad_bias = at::empty_like(*weight);
    if (n != 0) {
        const bool low_precision = input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16;
        const auto accumulation = input.options().dtype(low_precision ? at::kFloat : input.scalar_type());
        const auto ds = at::empty({n, c}, accumulation);
        const auto db = at::empty({n, c}, accumulation);
        if (spatial != 1 && output_mask[0]) {
            const auto c1 = affine ? at::empty({n, groups, c / groups}, accumulation) : at::Tensor();
            const auto c2 = at::empty({n, groups}, accumulation);
            const auto c3 = at::empty({n, groups}, accumulation);
        }
    }
    return {std::move(grad_input), std::move(grad_weight), std::move(grad_bias)};
}

// Stock elementwise operators this libtorch gives no Meta kernel, which the
// engine's own backward formulas run (clamp's is where(lower & upper, grad,
// 0)). Each mirrors what the CUDA kernel allocates.

// logical_and.out: the result in the broadcast shape, written into `out`
// (which is an operand for the in-place form); no scratch.
at::Tensor& logical_and_out_meta(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    const auto shape = at::infer_size(self.sizes(), other.sizes());
    if (out.sizes() != at::IntArrayRef(shape)) out.resize_(shape);
    return out;
}

// where.self: the result in the broadcast shape and the operands' common
// dtype; an operand of another dtype is first cast to it, as the kernel does.
at::Tensor where_self_meta(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other) {
    const auto dtype = at::result_type(self, other);
    [[maybe_unused]] const auto self_cast = self.scalar_type() == dtype ? self : self.to(dtype);
    [[maybe_unused]] const auto other_cast = other.scalar_type() == dtype ? other : other.to(dtype);
    const auto shape = at::infer_size(at::infer_size(condition.sizes(), self.sizes()), other.sizes());
    return at::empty(shape, self.options().dtype(dtype));
}

}  // namespace

void install_training_operators() {
    static auto cuda = std::make_unique<torch::Library>(torch::Library::IMPL,
        "aten", c10::DispatchKey::CUDA, __FILE__, __LINE__);
    static auto meta = std::make_unique<torch::Library>(torch::Library::IMPL,
        "aten", c10::DispatchKey::Meta, __FILE__, __LINE__);
    static std::once_flag installed;
    install_meta_reduction_planning();
    std::call_once(installed, [] {
        cuda->impl("convolution_backward", TORCH_FN(convolution_backward_managed));
        meta->impl("convolution_backward", TORCH_FN(convolution_backward_managed));
        meta->impl("native_layer_norm_backward", TORCH_FN(native_layer_norm_backward_meta));
        meta->impl("native_group_norm_backward", TORCH_FN(native_group_norm_backward_meta));
        meta->impl("logical_and.out", TORCH_FN(logical_and_out_meta));
        meta->impl("where.self", TORCH_FN(where_self_meta));
    });
}

}  // namespace foxburrow::train
