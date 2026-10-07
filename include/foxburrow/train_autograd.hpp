#pragma once

// Autograd support for training stages.
//
// Inference never needs any of this: the runner wraps every stage in a
// NoGradGuard and the helpers below fall straight through when gradients are
// off. A training stage enables gradients for its own thread and wraps its
// backward in StageThreadAutograd, which makes libtorch execute every node --
// CUDA nodes included -- on the calling stage thread. That is what keeps the
// stage's execution claim, committed resource plan, lifetime routing and
// adapter scope in force while backward allocates and launches.

#include <ATen/core/Tensor.h>
#include <c10/core/AutogradState.h>
#include <torch/nn/module.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow::train {

// Enables gradient recording and pins libtorch's backward to this thread.
// libtorch selects a node's ready queue from the thread-local
// multithreading flag (Engine::ready_queue); with it off, CUDA nodes run on
// the thread that called backward() instead of the engine's device threads.
class StageThreadAutograd {
public:
    StageThreadAutograd();
    ~StageThreadAutograd();
    StageThreadAutograd(const StageThreadAutograd&) = delete;
    StageThreadAutograd& operator=(const StageThreadAutograd&) = delete;
    // Whether this thread is inside a training step's forward or backward
    // (a planning replay of one included). Model code asks this where an
    // inference-only operator would otherwise be chosen by "no gradient is
    // being recorded here": a checkpointed block's first pass records nothing,
    // and must still compute exactly what its recorded re-run computes.
    static bool active() noexcept;
private:
    c10::AutogradState saved_;
    bool previous_;
};

// True when this thread records gradients and any of `inputs` needs one.
bool needs_grad(const std::vector<at::Tensor>& inputs);

// One gradient per input, in input order; an undefined tensor means "no
// gradient for this input". Receives one gradient per output.
using Backward = std::function<std::vector<at::Tensor>(const std::vector<at::Tensor>&)>;

// Runs `forward` with gradients off. When gradients are being recorded and an
// input needs one, attaches a node to the outputs whose backward is the
// function `make_backward` returns for those outputs. Works identically for
// CUDA and Meta tensors, which is what lets a planning replay trace the
// backward pass of an operator whose forward is a custom kernel.
// `always_record` attaches the node whenever gradients are being recorded,
// even when no input needs one: for an operator whose backward has an effect
// of its own (an adapter that writes its gradients into the step's flat
// gradient) and must run although nothing upstream of it does.
std::vector<at::Tensor> differentiable(const char* name,
    const std::vector<at::Tensor>& inputs,
    const std::function<std::vector<at::Tensor>()>& forward,
    const std::function<Backward(const std::vector<at::Tensor>& outputs)>& make_backward,
    bool always_record = false);

// The fused forward kernels of the frozen base with their backward kernels
// recorded. With nothing to differentiate they are the plain kernels.
//   geglu:       h[..., :ffn] * gelu(h[..., ffn:])         (fused_norm.hpp)
//   group norm:  NHWC GroupNorm, optionally with SiLU       (group_norm_nhwc.hpp)
// Diagnostic ([training] kernel_check): the next `count` backward-kernel
// calls are also computed by autograd over the operator expression and the
// difference logged as [train-kernel-check]. The reference's temporaries are
// outside the stage's plan, so a checked stage may log an overdraft.
void set_kernel_checks(int count);
// Takes one of those checks for a call on `sample` (never for a Meta tensor).
bool take_kernel_check(const at::Tensor& sample);
// Diagnostic ([training] pool_trace): logs how many blocks of exactly `bytes`
// the running stage's pool (or, for a Meta tensor, the plan's replay pool)
// holds live at this point, for the first `budget` calls from each side.
void set_pool_probe(bool enabled);
void probe_live_blocks(const char* where, const at::Tensor& sample, std::size_t bytes);
//   upsample:    nearest neighbour to [out_h, out_w]; the stock forward, and
//                for whole factors on a channels-last tensor the one-launch
//                backward of train_loss.hpp (K-13)
at::Tensor nearest_upsample_recorded(const at::Tensor& input, std::int64_t out_h, std::int64_t out_w);
//   residual + norm (K-5): {x', y} with x' = x + gate * update (x + update
//                when gate is undefined) and y = LayerNorm(x') * (1 + scale)
//                + shift -- with `affine`, LayerNorm(x') * scale + shift,
//                scale and shift a LayerNorm's weight and bias [D] -- as one
//                launch, and one launch backward for the gradients of x and
//                update (anima_fused.hpp). x [B, L, D] on a card or Meta, in
//                a dtype anima_fused_supported takes; the caller checks
std::pair<at::Tensor, at::Tensor> residual_norm_recorded(const at::Tensor& x, const at::Tensor& gate,
    const at::Tensor& update, const at::Tensor& scale, const at::Tensor& shift, double eps, bool affine);
at::Tensor geglu_recorded(const at::Tensor& h, std::int64_t ffn);
at::Tensor group_norm_nhwc_recorded(const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& bias, std::int64_t groups, double eps, bool silu);
// [training] group_norm_cooperative: recorded group norms (forward and
// backward) as one cooperative launch each instead of three launches.
void set_group_norm_cooperative(bool enabled);
// [training] fused_residual: whether SDXL's transformer block takes
// residual_norm (below) in a training step or keeps each residual as its
// own operator.
void set_fused_residual(bool enabled);
bool fused_residual() noexcept;
//   rms norm:    with a weight, and with the adaLN modulate    (fused_norm.hpp)
//   swiglu:      silu(h[..., :ffn]) * h[..., ffn:]             (fused_norm.hpp)
// (K-3: no family that trains today runs these; they are what a family whose
// denoiser does will record.)
at::Tensor rms_norm_w_recorded(const at::Tensor& x, const at::Tensor& w, double eps);
at::Tensor rms_norm_mod_recorded(const at::Tensor& x, const at::Tensor& w, double eps,
    const at::Tensor& scale_rows, const at::Tensor& shift_rows, const at::Tensor& row_map);
at::Tensor swiglu_recorded(const at::Tensor& h, std::int64_t ffn);

// Diagnostic ([training] kernel_selftest): runs the RMSNorm, SwiGLU and
// upsample kernels on small random tensors on `device` -- forwards against
// the operator chains, backwards against autograd over them, the narrow
// RMSNorm form against the wide one bit for bit -- and logs one
// [train-kernel-selftest] line per case. True when every case agrees. Its
// tensors are outside any stage's plan.
bool run_kernel_selftest(const torch::Device& device);

// Gradient checkpointing of one block of a frozen denoiser.
//
// Runs `forward(inputs)` without recording the block's internals, so only the
// block's inputs stay alive for backward. The backward re-runs the block with
// recording and backpropagates through that, one block's activations at a
// time. Gradients reach the adapters the block's layers read from the active
// AdapterScope: those tensors are inputs of the recorded node, and the re-run
// binds fresh leaves in their place. `forward` is kept for the re-run, so it
// must own everything it reads besides its argument.
at::Tensor checkpoint_block(const char* name, torch::nn::Module& block,
    const std::vector<at::Tensor>& inputs,
    std::function<at::Tensor(const std::vector<at::Tensor>&)> forward);

// Which blocks the running training step checkpoints. Set by the stage for
// the committed plan alternative; none everywhere else. The period is 0 for
// none, 1 for every block, N > 1 for every N-th block, and -N for every
// block but each N-th (WP-6c: a block kept whole costs its activations and
// saves its second forward, so the periods between are plan alternatives for
// a card that cannot hold the whole graph but can hold more than one
// block's). A denoiser numbers its checkpointable blocks from 0 in forward
// order and asks applies().
class CheckpointingScope {
public:
    explicit CheckpointingScope(int period) noexcept;
    ~CheckpointingScope();
    CheckpointingScope(const CheckpointingScope&) = delete;
    CheckpointingScope& operator=(const CheckpointingScope&) = delete;
    static bool enabled() noexcept;
    static int period() noexcept;
    static bool applies(std::size_t block) noexcept;
private:
    int previous_;
};

// A training request's `deterministic`: while set on a thread, operators that
// have a choice take the variant whose result does not depend on scheduling
// (cuDNN's deterministic convolution engines; never the memory-efficient
// attention, whose backward accumulates with atomics). The planning replay
// and the stage both run under it, so the plan declares what executes.
class DeterministicScope {
public:
    explicit DeterministicScope(bool enabled) noexcept;
    ~DeterministicScope();
    DeterministicScope(const DeterministicScope&) = delete;
    DeterministicScope& operator=(const DeterministicScope&) = delete;
    static bool enabled() noexcept;
private:
    bool previous_;
};

// Registers the managed backward operators (convolution backward on CUDA and
// Meta, and Meta mirrors of the stock backward kernels). Called once at boot,
// beside install_managed_convolutions and install_meta_operator_planning.
void install_training_operators();

}  // namespace foxburrow::train
