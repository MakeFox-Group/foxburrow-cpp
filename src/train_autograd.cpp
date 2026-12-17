#include "foxburrow/train_autograd.hpp"

#include "foxburrow/anima_fused.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/fused_norm.hpp"
#include "foxburrow/group_norm_nhwc.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_adapter_gemm.hpp"
#include "foxburrow/train_loss.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/vmm_space.hpp"   // capture_gate_owned: no kernel check inside a graph capture

#include <ATen/ATen.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/library.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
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

// Set on a thread while a checkpointed block runs its first, unrecorded
// pass. The stock operators record nothing there (the pass runs below the
// autograd keys); without this, every operator of ours inside the block
// still attached its node and kept what it saved alive through the chain of
// such nodes, until the block's output was given the checkpoint's node. The
// block's own first pass then cost up to a recorded block's memory, which
// is what checkpointing exists to avoid.
thread_local bool unrecorded_pass = false;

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
    const bool record = !unrecorded_pass
        && (always_record ? at::GradMode::is_enabled() : needs_grad(inputs));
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
    for (auto& output : outputs) {
        if (output.defined() && !torch::autograd::isDifferentiableType(output.scalar_type())) {
            node->add_input_metadata(torch::autograd::Node::undefined_input());
            continue;
        }
        // The history goes on a new tensor of the same storage, never on the
        // one the forward made (nor on the ones make_backward was handed
        // above): a backward that saved its own output (flash attention keeps
        // `out`) held that tensor, the tensor's history held this node and
        // the node held the backward, a cycle only running the backward
        // broke. A step that failed in its forward never ran it, and every
        // activation its graph had saved stayed on the card for the life of
        // the process (2026-12-03/04: 8.5 GB of the 5080 after an Anima step
        // outgrew its plan, no training admitted there for 22 hours). (Made
        // below the view-tracking key, the alias has a version counter of its
        // own; nothing the backwards save is version-checked, and the forward
        // wrote below that key anyway.)
        if (output.defined()) {
            at::AutoDispatchBelowADInplaceOrView below;
            output = at::alias(output);
        }
        torch::autograd::set_history(output, node);
    }
    return outputs;
}

namespace {

thread_local int checkpointing_period = 0;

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
    // Not inside a graph capture: the reference reads values back to the
    // host, which a capture cannot contain (it would fail the capture, and
    // with it the job's step graphs).
    if (fb::VmmSpace::capture_gate_owned()) return false;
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

at::Tensor nearest_upsample_recorded(const at::Tensor& input, std::int64_t out_h, std::int64_t out_w) {
    const auto forward = [&](const at::Tensor& x) { return at::upsample_nearest2d(x, {out_h, out_w}); };
    // The kernel takes whole factors on a channels-last card (or Meta)
    // tensor; anything else keeps the stock operator and its backward.
    if (!needs_grad({input}) || input.dim() != 4 || !(input.is_cuda() || input.is_meta())
        || !input.is_contiguous(at::MemoryFormat::ChannelsLast)
        || out_h % input.size(2) || out_w % input.size(3))
        return forward(input);
    const auto in_h = input.size(2), in_w = input.size(3);
    const auto source = input.detach();
    return differentiable("nearest_upsample", {input},
        [&]() -> std::vector<at::Tensor> { return {forward(source)}; },
        [source, in_h, in_w, out_h, out_w](const std::vector<at::Tensor>&) -> Backward {
            return [source, in_h, in_w, out_h, out_w](const std::vector<at::Tensor>& grads)
                       -> std::vector<at::Tensor> {
                const auto upstream = grads.at(0).contiguous(at::MemoryFormat::ChannelsLast);
                auto result = nearest_upsample_backward(upstream, in_h, in_w);
                if (take_kernel_check(source))
                    report_kernel_check("nearest_upsample d/dx", result, source, grads.at(0),
                        [out_h, out_w](const at::Tensor& x) { return at::upsample_nearest2d(x, {out_h, out_w}); });
                return {result};
            };
        }).at(0);
}

std::pair<at::Tensor, at::Tensor> residual_norm_recorded(const at::Tensor& x, const at::Tensor& gate,
    const at::Tensor& update, const at::Tensor& scale, const at::Tensor& shift, double eps, bool affine) {
    struct Saved {
        at::Tensor sum, gate, update, scale, stats;
        bool by_input = false, by_update = false, by_gate = false, by_modulate = false;
    };
    const auto saved = std::make_shared<Saved>();
    saved->gate = gate.defined() ? gate.detach() : at::Tensor();
    saved->scale = scale.detach();
    saved->by_input = x.requires_grad();
    saved->by_update = update.requires_grad();
    saved->by_gate = gate.defined() && gate.requires_grad();
    saved->by_modulate = !affine && (scale.requires_grad() || shift.requires_grad());
    // The gate's gradient is the one thing that reads the update again.
    if (saved->by_gate) saved->update = update.detach();
    const auto outputs = differentiable("residual_norm", {x, gate, update, scale, shift},
        [&]() -> std::vector<at::Tensor> {
            const auto source = x.detach(), delta = update.detach(), offset = shift.detach();
            auto result = affine
                ? fused::residual_layer_norm_affine(source, delta, saved->scale, offset, eps, &saved->stats)
                : fused::residual_layer_norm_mod(source, saved->gate, delta, saved->scale, offset, eps,
                                                 &saved->stats);
            // Its own handle on the sum's storage: the output itself points
            // at this node, which holds `saved`.
            saved->sum = result.first.detach();
            return {result.first, result.second};
        },
        [saved, affine](const std::vector<at::Tensor>&) -> Backward {
            return [saved, affine](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                const auto& carry = grads.at(0);
                const auto& by_norm = grads.at(1);
                std::vector<at::Tensor> result(5);
                if (!carry.defined() && !by_norm.defined()) return result;
                at::Tensor total, gated;
                if (by_norm.defined()) {
                    std::tie(total, gated) = fused::residual_layer_norm_backward(
                        saved->sum, saved->scale, affine, saved->stats, by_norm, carry,
                        saved->by_update ? saved->gate : at::Tensor());
                } else {
                    // Nothing read the norm: the sum's gradient passes through.
                    total = carry;
                    if (saved->by_update && saved->gate.defined()) gated = carry * saved->gate;
                }
                if (saved->by_input) result[0] = total;
                if (saved->by_gate) result[1] = (total * saved->update).sum(1, /*keepdim=*/true);
                if (saved->by_update) result[2] = saved->gate.defined() ? gated : total;
                if (saved->by_modulate && by_norm.defined())
                    std::tie(result[3], result[4]) = fused::layer_norm_mod_backward_mod(
                        saved->sum, saved->stats, by_norm);
                return result;
            };
        });
    return {outputs.at(0), outputs.at(1)};
}

namespace {
std::atomic<bool> group_norm_cooperative{false};
}  // namespace

void set_group_norm_cooperative(bool enabled) { group_norm_cooperative.store(enabled); }

namespace {
std::atomic<bool> fused_residual_enabled{true};
}  // namespace

void set_fused_residual(bool enabled) { fused_residual_enabled.store(enabled); }
bool fused_residual() noexcept { return fused_residual_enabled.load(std::memory_order_relaxed); }

at::Tensor group_norm_nhwc_recorded(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, std::int64_t groups, double eps, bool silu) {
    if (!needs_grad({input})) return fused::group_norm_nhwc(input, weight, bias, groups, eps, silu);
    struct Saved { at::Tensor input, statistics; };
    const auto saved = std::make_shared<Saved>();
    saved->input = input.detach();
    // [training] group_norm_cooperative: one launch per call in a recorded
    // step, where the card is the job's own.
    const auto form = group_norm_cooperative.load(std::memory_order_relaxed)
        ? fused::GroupNormLaunch::Cooperative : fused::GroupNormLaunch::Automatic;
    return differentiable("group_norm_nhwc", {input},
        [&]() -> std::vector<at::Tensor> {
            return {fused::group_norm_nhwc(saved->input, weight, bias, groups, eps, silu,
                                           &saved->statistics, form)};
        },
        [saved, weight, bias, groups, eps, silu, form](const std::vector<at::Tensor>&) -> Backward {
            return [saved, weight, bias, groups, eps, silu, form](const std::vector<at::Tensor>& grads)
                       -> std::vector<at::Tensor> {
                auto result = fused::group_norm_nhwc_backward(saved->input, weight, bias,
                    saved->statistics, grads.at(0), groups, silu, form);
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

at::Tensor rms_norm_w_recorded(const at::Tensor& x, const at::Tensor& w, double eps) {
    if (!needs_grad({x})) return fused::rms_norm_w_fused(x, w, eps);
    const auto input = x.detach();
    return differentiable("rms_norm_w", {x},
        [&]() -> std::vector<at::Tensor> { return {fused::rms_norm_w_fused(input, w, eps)}; },
        [input, w, eps](const std::vector<at::Tensor>&) -> Backward {
            return [input, w, eps](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                return {fused::rms_norm_backward(input, w, eps, grads.at(0))};
            };
        }).at(0);
}

at::Tensor rms_norm_mod_recorded(const at::Tensor& x, const at::Tensor& w, double eps,
    const at::Tensor& scale_rows, const at::Tensor& shift_rows, const at::Tensor& row_map) {
    if (!needs_grad({x})) return fused::rms_norm_mod_fused(x, w, eps, scale_rows, shift_rows, row_map);
    const auto input = x.detach();
    return differentiable("rms_norm_mod", {x},
        [&]() -> std::vector<at::Tensor> {
            return {fused::rms_norm_mod_fused(input, w, eps, scale_rows, shift_rows, row_map)};
        },
        [input, w, eps, scale_rows, row_map](const std::vector<at::Tensor>&) -> Backward {
            return [input, w, eps, scale_rows, row_map](const std::vector<at::Tensor>& grads)
                       -> std::vector<at::Tensor> {
                return {fused::rms_norm_backward(input, w, eps, grads.at(0), scale_rows, row_map)};
            };
        }).at(0);
}

at::Tensor swiglu_recorded(const at::Tensor& h, std::int64_t ffn) {
    if (!needs_grad({h})) return fused::swiglu_fused(h, ffn);
    const auto input = h.detach();
    return differentiable("swiglu", {h},
        [&]() -> std::vector<at::Tensor> { return {fused::swiglu_fused(input, ffn)}; },
        [input, ffn](const std::vector<at::Tensor>&) -> Backward {
            return [input, ffn](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                return {fused::swiglu_fused_backward(input, grads.at(0), ffn)};
            };
        }).at(0);
}

// ---------------------------------------------------------------------------
// [training] kernel_selftest: the kernels no training path of today calls
// (they are built for the families that will), and the two forms of the
// RMSNorm forward, on small random tensors on the training card.
// ---------------------------------------------------------------------------
namespace {

struct SelfTest {
    int failed = 0;
    void line(const std::string& what, double worst, double limit) {
        const bool ok = worst <= limit;
        failed += ok ? 0 : 1;
        spdlog::info("[train-kernel-selftest] {} worst={:.3e} limit={:.1e} {}", what, worst, limit,
                     ok ? "ok" : "FAILED");
    }
};

// The largest difference over the reference's largest value.
double relative_difference(const at::Tensor& got, const at::Tensor& want) {
    const auto a = got.detach().to(at::kFloat), b = want.detach().to(at::kFloat);
    const double scale = b.abs().max().item<float>();
    const double error = (a - b).abs().max().item<float>();
    return scale > 0.0 ? error / scale : error;
}

// The gradient of sum(expression(x) * upstream) by autograd, in fp32.
at::Tensor reference_gradient(const at::Tensor& x, const at::Tensor& upstream,
                              const std::function<at::Tensor(const at::Tensor&)>& expression) {
    at::AutoGradMode record(true);
    const auto leaf = x.detach().to(at::kFloat).requires_grad_(true);
    return torch::autograd::grad({expression(leaf)}, {leaf}, {upstream.to(at::kFloat)}).at(0);
}

at::Tensor rms_chain(const at::Tensor& x, const at::Tensor& w, double eps) {
    auto normalised = x * at::rsqrt(x.pow(2).mean(std::vector<std::int64_t>{-1}, /*keepdim=*/true) + eps);
    return w.defined() ? normalised * w.to(at::kFloat) : normalised;
}

}  // namespace

bool run_kernel_selftest(const torch::Device& device) {
    at::AutoGradMode no_grad(false);
    SelfTest test;
    const auto on = [&](c10::ScalarType dtype) { return at::TensorOptions().device(device).dtype(dtype); };
    const double eps = 1e-6;

    // RMSNorm forward: the narrow form against the wide one, bit for bit,
    // for every input and weight dtype and widths on both sides of a segment.
    for (const auto dtype : {at::kBFloat16, at::kHalf, at::kFloat})
        for (const std::int64_t cols : {1, 31, 64, 96, 128, 200, 256})
            for (const std::int64_t rows : {1, 7, 1000})
                for (const int weight : {0, 1, 2}) {
                    const auto x = at::randn({rows, cols}, on(at::kFloat)).mul_(3.0).to(dtype);
                    const auto w = weight == 0 ? at::Tensor()
                        : at::randn({cols}, on(at::kFloat)).to(weight == 1 ? at::kBFloat16 : at::kFloat);
                    const auto narrow = fused::rms_norm_w_fused(x, w, eps, fused::RmsNormRows::Narrow);
                    const auto wide = fused::rms_norm_w_fused(x, w, eps, fused::RmsNormRows::Wide);
                    if (!at::equal(narrow, wide))
                        test.line(fmt::format("rms_norm narrow == wide dtype={} cols={} rows={} weight={}",
                                              c10::toString(dtype), cols, rows, weight),
                                  relative_difference(narrow, wide) + 1e-30, 0.0);
                }
    test.line("rms_norm narrow == wide (189 geometries, bit for bit)", test.failed, 0.0);

    // Forward against the operator chain, and both backwards against
    // autograd over it, in fp32 (the kernels' own arithmetic) and in bf16.
    for (const auto dtype : {at::kFloat, at::kBFloat16}) {
        const double limit = dtype == at::kFloat ? 2e-5 : 2e-2;
        const auto name = std::string(c10::toString(dtype));
        for (const std::int64_t cols : {96, 1536}) {
            const std::int64_t rows = 37;
            const auto x = at::randn({rows, cols}, on(at::kFloat)).to(dtype);
            const auto w = at::randn({cols}, on(at::kFloat)).add_(1.0).to(dtype);
            const auto upstream = at::randn({rows, cols}, on(at::kFloat)).to(dtype);
            const auto xf = x.to(at::kFloat);
            test.line(fmt::format("rms_norm_w forward {} cols={}", name, cols),
                      relative_difference(fused::rms_norm_w_fused(x, w, eps), rms_chain(xf, w, eps)), limit);
            test.line(fmt::format("rms_norm_w backward {} cols={}", name, cols),
                      relative_difference(fused::rms_norm_backward(x, w, eps, upstream),
                          reference_gradient(x, upstream, [&](const at::Tensor& leaf) {
                              return rms_chain(leaf, w, eps);
                          })), limit);
            // With the modulate: three adaLN rows, each input row using one.
            const auto scale = at::randn({3, cols}, on(at::kFloat)).mul_(0.3).to(dtype);
            const auto shift = at::randn({3, cols}, on(at::kFloat)).to(dtype);
            const auto map = at::randint(0, 3, {rows}, on(at::kInt));
            const auto modulated = [&](const at::Tensor& leaf) {
                const auto index = map.to(at::kLong);
                return rms_chain(leaf, w, eps) * (1.0 + scale.to(at::kFloat).index_select(0, index))
                    + shift.to(at::kFloat).index_select(0, index);
            };
            test.line(fmt::format("rms_norm_mod forward {} cols={}", name, cols),
                      relative_difference(fused::rms_norm_mod_fused(x, w, eps, scale, shift, map), modulated(xf)),
                      limit);
            test.line(fmt::format("rms_norm_mod backward {} cols={}", name, cols),
                      relative_difference(fused::rms_norm_backward(x, w, eps, upstream, scale, map),
                                          reference_gradient(x, upstream, modulated)), limit);
        }
        // SwiGLU.
        {
            const std::int64_t ffn = 320;
            const auto h = at::randn({11, 2 * ffn}, on(at::kFloat)).to(dtype);
            const auto upstream = at::randn({11, ffn}, on(at::kFloat)).to(dtype);
            const auto chain = [](const at::Tensor& leaf) {
                return at::silu(leaf.narrow(-1, 0, ffn)) * leaf.narrow(-1, ffn, ffn);
            };
            test.line("swiglu forward " + name, relative_difference(fused::swiglu_fused(h, ffn),
                                                                    chain(h.to(at::kFloat))), limit);
            test.line("swiglu backward " + name,
                      relative_difference(fused::swiglu_fused_backward(h, upstream, ffn),
                                          reference_gradient(h, upstream, chain)), limit);
        }
        // Nearest upsample backward, 2 x 2 and 3 x 1.
        for (const auto& [ky, kx] : {std::pair<std::int64_t, std::int64_t>{2, 2}, {3, 1}}) {
            const std::int64_t height = 5, width = 7;
            const auto x = at::randn({2, 12, height, width}, on(at::kFloat)).to(dtype)
                .contiguous(at::MemoryFormat::ChannelsLast);
            const auto upstream = at::randn({2, 12, height * ky, width * kx}, on(at::kFloat)).to(dtype)
                .contiguous(at::MemoryFormat::ChannelsLast);
            test.line(fmt::format("nearest_upsample backward {} {}x{}", name, ky, kx),
                      relative_difference(nearest_upsample_backward(upstream, height, width),
                          reference_gradient(x, upstream, [&](const at::Tensor& leaf) {
                              return at::upsample_nearest2d(leaf, {height * ky, width * kx});
                          })), limit);
        }
    }
    // GroupNorm (K-1): the one-launch forms against the three launches, bit
    // for bit, forward (output and statistics) and backward, and the forward
    // against the stock operator.
    {
        struct Shape { std::int64_t n, c, h, w; };
        const std::int64_t groups = 32;
        int cases = 0, different = 0;
        for (const auto dtype : {at::kHalf, at::kBFloat16})
            for (const auto& shape : {Shape{2, 64, 8, 8}, Shape{1, 320, 16, 16}, Shape{1, 320, 32, 32},
                                      Shape{2, 640, 24, 40}, Shape{1, 1280, 32, 32}})
                for (const bool silu : {false, true}) {
                    const auto x = at::randn({shape.n, shape.c, shape.h, shape.w}, on(at::kFloat)).to(dtype)
                        .contiguous(at::MemoryFormat::ChannelsLast);
                    const auto w = at::randn({shape.c}, on(at::kFloat)).add_(1.0).to(dtype);
                    const auto b = at::randn({shape.c}, on(at::kFloat)).to(dtype);
                    const auto upstream = at::randn(x.sizes(), on(at::kFloat)).to(dtype)
                        .contiguous(at::MemoryFormat::ChannelsLast);
                    at::Tensor statistics, other;
                    const auto tiles = fused::group_norm_nhwc(x, w, b, groups, 1e-5, silu, &statistics,
                                                              fused::GroupNormLaunch::Tiles);
                    const auto gradient = fused::group_norm_nhwc_backward(x, w, b, statistics, upstream, groups,
                                                                          silu, fused::GroupNormLaunch::Tiles);
                    const bool one_tile = shape.h * shape.w * (shape.c / groups) <= 4096;
                    for (const auto form : {fused::GroupNormLaunch::Block, fused::GroupNormLaunch::Cooperative}) {
                        if (form == fused::GroupNormLaunch::Block && !one_tile) continue;
                        ++cases;
                        const auto forward = fused::group_norm_nhwc(x, w, b, groups, 1e-5, silu, &other, form);
                        const auto backward = fused::group_norm_nhwc_backward(x, w, b, statistics, upstream,
                                                                              groups, silu, form);
                        if (!at::equal(forward, tiles) || !at::equal(other, statistics)
                            || !at::equal(backward, gradient)) {
                            ++different;
                            spdlog::info("[train-kernel-selftest] group_norm form={} dtype={} shape=[{}, {}, {}, {}] "
                                         "silu={} differs from the three launches", static_cast<int>(form),
                                         c10::toString(dtype), shape.n, shape.c, shape.h, shape.w, silu);
                        }
                    }
                    if (!silu && dtype == at::kBFloat16)
                        test.line(fmt::format("group_norm forward BFloat16 [{}, {}, {}, {}]", shape.n, shape.c,
                                              shape.h, shape.w),
                                  relative_difference(tiles, at::group_norm(x.to(at::kFloat), groups,
                                      w.to(at::kFloat), b.to(at::kFloat), 1e-5, /*cudnn_enabled=*/false)), 2e-2);
                }
        test.line(fmt::format("group_norm one-launch forms == three launches ({} cases, bit for bit)", cases),
                  different, 0.0);
    }
    // K-8: the low-rank chain kernel against the library's two GEMMs in each
    // direction (same rounding points, so they differ by the order of an
    // fp32 sum at most), and the mixed-precision product into a flat fp32
    // vector against the same product in fp32.
    {
        struct Shape { std::int64_t m, in, out, r; };
        for (const auto dtype : {at::kBFloat16, at::kHalf}) {
            double worst_forward = 0.0, worst_backward = 0.0, worst_product = 0.0;
            int cases = 0;
            for (const auto& shape : {Shape{1, 16, 16, 2}, Shape{37, 64, 48, 4}, Shape{64, 320, 640, 8},
                                      Shape{200, 1280, 1280, 16}, Shape{129, 640, 320, 24},
                                      Shape{70, 2048, 2048, 128}, Shape{513, 320, 320, 6},
                                      Shape{4096, 640, 640, 16}}) {
                const auto x = at::randn({shape.m, shape.in}, on(at::kFloat)).to(dtype);
                const auto down = at::randn({shape.r, shape.in}, on(at::kFloat)).mul_(0.1).to(dtype);
                const auto up = at::randn({shape.out, shape.r}, on(at::kFloat)).mul_(0.1).to(dtype);
                const auto y0 = at::randn({shape.m, shape.out}, on(at::kFloat)).to(dtype);
                const auto g = at::randn({shape.m, shape.out}, on(at::kFloat)).to(dtype);
                const auto dx0 = at::randn({shape.m, shape.in}, on(at::kFloat)).to(dtype);
                const double scale = 0.7;
                if (!lowrank_chain_supported(x, shape.r, shape.out) || !lowrank_chain_supported(g, shape.r, shape.in))
                    continue;
                ++cases;
                // Forward.
                auto y = y0.clone();
                const auto middle = lowrank_forward(x, down, up, y, scale);
                const auto want_middle = fb::linear(x, down);
                auto want_y = y0.clone();
                want_y.addmm_(want_middle, up.t(), 1.0, scale);
                worst_forward = std::max({worst_forward, relative_difference(middle, want_middle),
                                          relative_difference(y, want_y)});
                // Backward, adding to an input gradient and writing one.
                auto dx = dx0.clone();
                const auto by_rank = lowrank_backward(g, down, up, scale, dx, /*accumulate=*/true);
                auto want_rank = at::empty({shape.m, shape.r}, g.options());
                want_rank.addmm_(g, up, 0.0, scale);
                auto want_dx = dx0.clone();
                want_dx.addmm_(want_rank, down);
                auto written = at::empty_like(dx0);
                (void)lowrank_backward(g, down, up, scale, written, /*accumulate=*/false);
                worst_backward = std::max({worst_backward, relative_difference(by_rank, want_rank),
                                           relative_difference(dx, want_dx),
                                           relative_difference(written, at::mm(want_rank, down))});
                // The two factor gradients, straight into a flat fp32 vector.
                const std::int64_t offset = 5;
                auto flat = at::randn({offset + shape.out * shape.r + shape.r * shape.in + 3}, on(at::kFloat));
                auto want_flat = flat.clone();
                const bool taken = accumulate_product(flat, offset, g, middle, scale)
                    && accumulate_product(flat, offset + shape.out * shape.r, by_rank, x, 1.0);
                if (!taken) { worst_product = -1.0; continue; }
                want_flat.narrow(0, offset, shape.out * shape.r).view({shape.out, shape.r})
                    .add_(at::mm(g.to(at::kFloat).t(), middle.to(at::kFloat)), scale);
                want_flat.narrow(0, offset + shape.out * shape.r, shape.r * shape.in).view({shape.r, shape.in})
                    .add_(at::mm(by_rank.to(at::kFloat).t(), x.to(at::kFloat)));
                worst_product = std::max(worst_product, relative_difference(flat, want_flat));
            }
            const auto name = std::string(c10::toString(dtype));
            test.line(fmt::format("low-rank chain forward {} ({} shapes)", name, cases), worst_forward, 2e-2);
            test.line(fmt::format("low-rank chain backward {} ({} shapes)", name, cases), worst_backward, 2e-2);
            if (worst_product < 0.0)
                spdlog::info("[train-kernel-selftest] mixed-precision product {}: the library refuses the "
                             "combination (the form through a temporary is taken)", name);
            else
                test.line("mixed-precision product " + name, worst_product, 1e-4);
        }
    }
    // K-5: the fused residual + norm against the operator chain, both
    // outputs and every gradient, in the gated modulate form (Anima) and the
    // plain affine form (SDXL).
    for (const auto dtype : {at::kFloat, at::kBFloat16, at::kHalf})
        for (const bool affine : {false, true}) {
            const double limit = dtype == at::kFloat ? 2e-5 : 2e-2;
            const std::int64_t batch = 2, rows = 37, cols = 640;
            const double eps = 1e-5;
            const auto value = [&](at::IntArrayRef sizes, double offset, bool leaf) {
                auto result = at::randn(sizes, on(at::kFloat)).add_(offset).to(dtype);
                return leaf ? result.requires_grad_(true) : result;
            };
            const auto x = value({batch, rows, cols}, 0.0, true);
            const auto update = value({batch, rows, cols}, 0.0, true);
            const auto gate = affine ? at::Tensor() : value({batch, 1, cols}, 0.0, true);
            const auto scale = affine ? value({cols}, 1.0, false) : value({batch, 1, cols}, 0.0, true);
            const auto shift = affine ? value({cols}, 0.0, false) : value({batch, 1, cols}, 0.0, true);
            const auto by_sum = value({batch, rows, cols}, 0.0, false);
            const auto by_norm = value({batch, rows, cols}, 0.0, false);
            std::vector<at::Tensor> leaves{x, update};
            if (!affine) leaves.insert(leaves.end(), {gate, scale, shift});
            at::AutoGradMode record(true);
            const auto got = residual_norm_recorded(x, gate, update, scale, shift, eps, affine);
            const auto want_sum = affine ? x + update : at::addcmul(x, gate, update);
            const auto want_norm = affine
                ? at::layer_norm(want_sum, {cols}, scale, shift, eps, false)
                : at::layer_norm(want_sum, {cols}, {}, {}, eps, false) * (scale + 1.0) + shift;
            const auto got_grads = torch::autograd::grad({got.first, got.second}, leaves, {by_sum, by_norm});
            const auto want_grads = torch::autograd::grad({want_sum, want_norm}, leaves, {by_sum, by_norm});
            const auto name = fmt::format("residual_norm {} {}", affine ? "affine" : "modulate",
                                          c10::toString(dtype));
            test.line(name + " sum", relative_difference(got.first, want_sum), limit);
            test.line(name + " norm", relative_difference(got.second, want_norm), limit);
            static const char* const kLeaf[] = {"d/dx", "d/dupdate", "d/dgate", "d/dscale", "d/dshift"};
            for (std::size_t i = 0; i < leaves.size(); ++i)
                test.line(name + " " + kLeaf[i], relative_difference(got_grads[i], want_grads[i]), limit);
        }

    // What K-5 saves or costs by itself: the residual and the norm as two
    // operators against the one kernel, forward and backward, at each
    // family's geometry. Mean of sixteen launches, read back once.
    {
        struct Geometry { const char* name; c10::ScalarType dtype; std::int64_t rows, cols; bool affine; };
        for (const auto& g : {Geometry{"anima 4096x2048 bf16", at::kBFloat16, 4096, 2048, false},
                              Geometry{"sdxl 4096x640 fp16", at::kHalf, 4096, 640, true},
                              Geometry{"sdxl 1024x1280 fp16", at::kHalf, 1024, 1280, true}}) {
            const auto value = [&](at::IntArrayRef sizes, double offset) {
                return at::randn(sizes, on(at::kFloat)).add_(offset).to(g.dtype);
            };
            const auto x = value({1, g.rows, g.cols}, 0.0), update = value({1, g.rows, g.cols}, 0.0);
            const auto by_norm = value({1, g.rows, g.cols}, 0.0), carry = value({1, g.rows, g.cols}, 0.0);
            const auto gate = g.affine ? at::Tensor() : value({1, 1, g.cols}, 0.0);
            const auto scale = g.affine ? value({g.cols}, 1.0) : value({1, 1, g.cols}, 0.0);
            const auto shift = g.affine ? value({g.cols}, 0.0) : value({1, 1, g.cols}, 0.0);
            const auto settle = [](const at::Tensor& t) { (void)t.flatten()[0].to(at::kFloat).item<float>(); };
            const auto mean_ms = [&](const std::function<at::Tensor()>& launch) {
                settle(launch());
                const auto start = std::chrono::steady_clock::now();
                at::Tensor last;
                for (int pass = 0; pass < 16; ++pass) last = launch();
                settle(last);
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
                    / 16.0;
            };
            at::Tensor stats;
            const auto fused_forward = [&] {
                return g.affine ? fused::residual_layer_norm_affine(x, update, scale, shift, 1e-5, &stats).second
                                : fused::residual_layer_norm_mod(x, gate, update, scale, shift, 1e-5, &stats).second;
            };
            const auto sum = g.affine ? x + update : at::addcmul(x, gate, update);
            const double two_forward = mean_ms([&] {
                const auto added = g.affine ? x + update : at::addcmul(x, gate, update);
                return g.affine ? at::layer_norm(added, {g.cols}, scale, shift, 1e-5, false)
                                : fused::layer_norm_mod(added, scale, shift, 1e-5, &stats);
            });
            const double one_forward = mean_ms(fused_forward);
            // (The affine norm's own backward is the stock operator's, which
            // has no entry point here; both sides use the kernel for it.)
            const double two_backward = mean_ms([&] {
                auto total = fused::residual_layer_norm_backward(sum, scale, g.affine, stats, by_norm, {}, {}).first
                    + carry;
                return g.affine ? total : total * gate;
            });
            const double one_backward = mean_ms([&] {
                const auto result = fused::residual_layer_norm_backward(sum, scale, g.affine, stats, by_norm,
                                                                        carry, gate);
                return g.affine ? result.first : result.second;
            });
            spdlog::info("[train-kernel-selftest] residual_norm timing {}: forward two operators={:.3f} ms "
                         "fused={:.3f} ms; backward separate={:.3f} ms fused={:.3f} ms",
                         g.name, two_forward, one_forward, two_backward, one_backward);
        }
    }

    // What attention costs at the two families' largest geometries at 1024:
    // the ceiling of any faster attention (K-12). Each figure is the mean of
    // eight launches, read back once.
    struct Geometry { const char* name; std::int64_t heads, queries, keys, width; };
    for (const auto& g : {Geometry{"anima self", 16, 4096, 4096, 128}, Geometry{"anima cross", 16, 4096, 512, 128},
                          Geometry{"sdxl self 64x64", 10, 4096, 4096, 64},
                          Geometry{"sdxl self 32x32", 20, 1024, 1024, 64}}) {
        const auto q = at::randn({1, g.heads, g.queries, g.width}, on(at::kFloat)).to(at::kBFloat16);
        const auto k = at::randn({1, g.heads, g.keys, g.width}, on(at::kFloat)).to(at::kBFloat16);
        const auto v = at::randn({1, g.heads, g.keys, g.width}, on(at::kFloat)).to(at::kBFloat16);
        const auto upstream = at::randn({1, g.heads, g.queries, g.width}, on(at::kFloat)).to(at::kBFloat16);
        const auto settle = [](const at::Tensor& t) { (void)t.flatten()[0].to(at::kFloat).item<float>(); };
        const auto mean_ms = [&](const std::function<at::Tensor()>& launch) {
            settle(launch());
            const auto start = std::chrono::steady_clock::now();
            at::Tensor last;
            for (int pass = 0; pass < 8; ++pass) last = launch();
            settle(last);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 8.0;
        };
        const auto flash = at::_scaled_dot_product_flash_attention(q, k, v, 0.0, false, false, std::nullopt);
        const double flash_forward = mean_ms([&] {
            return std::get<0>(at::_scaled_dot_product_flash_attention(q, k, v, 0.0, false, false, std::nullopt));
        });
        const double flash_backward = mean_ms([&] {
            return std::get<0>(at::_scaled_dot_product_flash_attention_backward(
                upstream, q, k, v, std::get<0>(flash), std::get<1>(flash), std::get<2>(flash), std::get<3>(flash),
                std::get<4>(flash).expect_int(), std::get<5>(flash).expect_int(), 0.0, false,
                std::get<6>(flash), std::get<7>(flash), std::nullopt));
        });
        const auto efficient = at::_scaled_dot_product_efficient_attention(q, k, v, std::nullopt, true, 0.0, false,
                                                                           std::nullopt);
        const double efficient_forward = mean_ms([&] {
            return std::get<0>(at::_scaled_dot_product_efficient_attention(q, k, v, std::nullopt, true, 0.0, false,
                                                                           std::nullopt));
        });
        const double efficient_backward = mean_ms([&] {
            return std::get<0>(at::_scaled_dot_product_efficient_attention_backward(
                upstream, q, k, v, at::Tensor(), std::get<0>(efficient), std::get<1>(efficient),
                std::get<2>(efficient), std::get<3>(efficient), 0.0, {true, true, true, false}, false,
                std::nullopt));
        });
        spdlog::info("[train-kernel-selftest] attention {} bf16 heads={} queries={} keys={} width={}: flash "
                     "forward={:.3f} ms backward={:.3f} ms; efficient forward={:.3f} ms backward={:.3f} ms",
                     g.name, g.heads, g.queries, g.keys, g.width, flash_forward, flash_backward,
                     efficient_forward, efficient_backward);
    }
    spdlog::info("[train-kernel-selftest] {}", test.failed ? "FAILED" : "all kernels agree");
    return test.failed == 0;
}

CheckpointingScope::CheckpointingScope(int period) noexcept : previous_(checkpointing_period) {
    checkpointing_period = period == -1 ? 0 : period;
}
CheckpointingScope::~CheckpointingScope() { checkpointing_period = previous_; }
bool CheckpointingScope::enabled() noexcept { return checkpointing_period != 0; }
int CheckpointingScope::period() noexcept { return checkpointing_period; }
bool CheckpointingScope::applies(std::size_t block) noexcept {
    if (checkpointing_period == 0) return false;
    if (checkpointing_period == 1) return true;
    if (checkpointing_period > 1) return block % static_cast<std::size_t>(checkpointing_period) == 0;
    return block % static_cast<std::size_t>(-checkpointing_period) != 0;
}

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
        [&]() -> std::vector<at::Tensor> {
            const bool outer = unrecorded_pass;
            unrecorded_pass = true;
            at::Tensor output;
            try {
                output = forward(inputs);
            } catch (...) {
                unrecorded_pass = outer;
                throw;
            }
            unrecorded_pass = outer;
            return {output};
        },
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
