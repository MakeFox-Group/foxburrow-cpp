#pragma once

// MEASURED KERNEL CHOICE FOR THE SDXL UNET.
//
// cuBLAS and cuDNN pick kernels from built-in heuristics, without timing. On
// the gpu-unlock'd Ada cards (full-rate FP16/BF16 with FP32 accumulate) those
// heuristics keep choosing kernels sized for the locked half rate. Measured
// 2026-10-28 on an unlocked RTX 4070 SUPER, 1024x1024 UNet forward with CFG
// batch 2: the transformer linears ran 95 ms with ATen's choice and 79 ms with
// the fastest cuBLASLt configuration (+20%); the 2048x2048 hires shapes gained
// 14-39% each. cuBLAS's heuristic list (8 entries per shape) never contained
// the winners, and every winner needed zero workspace.
//
// So a linear inside a Scope looks its exact shape up per card model in a
// table of choices made offline (TABLE MODE below, the default way on): the
// fastest zero-workspace cuBLASLt configuration, or ATen's own path where none
// beat it. Nothing is timed during a job unless `measure` is set.
//
// Zero workspace only: the stage resource plan and the allocator need no new
// knowledge, and the output is the same single allocation at::linear makes.
// Outside a Scope, for metadata planning, autograd, unaligned or strided
// operands, or another dtype, this is at::linear exactly.
//
// Choices are per card MODEL (name, compute capability, SM count) and per
// cuBLASLt version: a library update needs a new table (tools/kernel_tuning).
// Unlocked and locked cards of one model would share one model's choices; both
// remain correct, only the speed differs.

#include <ATen/core/Tensor.h>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace foxburrow::kernel_tuning {

// TABLE MODE (owner, 2026-10-28). Measuring a shape inside a job held its first
// job seconds (glucose: 5-10 s for each new image size per card model), which
// is not acceptable. The choices are made offline instead: production's image
// sizes benchmarked on an idle card of each model, every candidate checked
// against ATen's result, the winners shipped as `table`. A shape not in it
// takes the nearest size's choice for the same layer (same N, K and bias), or
// ATen's path. `measure` (off by default) keeps the old behaviour of timing an
// unseen shape during its job and appending it to `file`; convolutions are
// tuned only then.
//
// The card MODEL a device is ("<name> sm<major><minor> x<SMs>"): every card of
// one model shares the measurements made on any of them (here, and the native
// code a stage loads: native_kernel_residency.hpp).
std::string card_model(int device);

// Once at startup, before any GPU work.
void configure(bool enabled, bool measure, const std::filesystem::path& table, std::filesystem::path file);

// Linears (and convolutions) executed by this thread while a Scope is alive
// may use measured kernel choices. Nests.
class Scope {
public:
    Scope() noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    bool previous_;
};

[[nodiscard]] bool active() noexcept;

// at::linear(input, weight, bias), with the measured kernel where one applies.
// `bias` may be undefined.
at::Tensor linear(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias);

// CONVOLUTIONS (convolution_plan.cpp). A convolution prepared inside a Scope
// keeps every cuDNN engine configuration no wider in workspace and no looser
// in numerics than the one cuDNN's instant heuristic ranks first; its first
// execution inside a Scope times them all and keeps the fastest. The choice is
// an index into that list, which is deterministic for one cuDNN version, card
// model, geometry and workspace limit, and persists with the GEMM choices.
// `geometry` is the device-independent key of a convolution.
[[nodiscard]] bool enabled() noexcept;
// Unseen shapes are timed during their job ([kernel_tuning] measure).
[[nodiscard]] bool measuring() noexcept;
[[nodiscard]] std::optional<std::size_t> convolution_choice(int device, const std::string& geometry,
                                                            std::size_t candidates);
void record_convolution_choice(int device, const std::string& geometry, std::size_t candidates, std::size_t chosen);

// Mean milliseconds of `reps` runs of `run` on `stream` after one unmeasured
// run; infinity when a run reports failure or timing is unavailable. Waits
// only on this thread's own event on `stream`.
double time_on_stream(void* stream, int reps, const std::function<bool()>& run);

}  // namespace foxburrow::kernel_tuning
