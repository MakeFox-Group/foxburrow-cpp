#pragma once

// The optimizer step as a fixed handful of kernels over the flat state
// (LORA-TRAINING-TODO.md 4.12, K-10).
//
// As stock operators an update is a few dozen launches, each a full pass over
// vectors of every trained element with temporaries of the same size, and the
// factored optimizers (Adafactor, CAME) are several operators per trained
// tensor: tens of thousands of launches a step. Here every optimizer is:
//
//   1. one reduction over the gradient (finite?, squared norm, and Prodigy's
//      inner product), as per-block partial sums in fp64;
//   2. one single-thread launch that finishes the reduction and derives what
//      the update needs from it (clip factor, the finite gate, the
//      optimizer's scalars), updates those scalars and the step's status
//      words (loss scale, loss average, counters);
//   3. the update itself, one launch over the elements. Prodigy needs its
//      second reduction between two such launches; the factored optimizers
//      add four small launches over rows, columns and tensors (CAME eight).
//
// Nothing is allocated: the partial sums, the derived values and the factored
// optimizers' per-row scratch live in the device state for the whole segment.
// No value returns to the host, and nothing is read from the host but kernel
// arguments that are the same for every step, so a captured step replays.
// Reductions are summed in a fixed order: the same state and gradient give
// the same update.
//
// The arithmetic is the operator form's (train::optimizer_step_reference),
// operation for operation in fp32, so the two differ by rounding only.
//
// This header and its kernels know nothing of jobs or requests (they build as
// C++17 for the device compiler); train_optimizer.cpp fills FusedOptimizer
// from a request's optimizer and a segment's device state.

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <vector>

namespace foxburrow::train {

// Per-step values the host writes to the device before each step
// (set_step_hyper). The update reads them there, never from host values, so a
// step captured as a CUDA graph replays with each step's own.
enum HyperWord : int {
    kHyperLr = 0,
    kHyperCorrection1,      // 1 - beta1^t
    kHyperCorrection2,      // 1 - beta2^t
    kHyperProdigy,          // Prodigy's bias correction, or 1
    kHyperFirst,            // 1 on the first optimizer step, else 0 (ADOPT)
    kHyperAdoptClip,        // ADOPT's clip, t^0.25
    kHyperFactorDecay,      // Adafactor's beta2_t = 1 - t^decay_rate
    kHyperEmaRate,          // the weight average's 1 - decay_t (0 without one)
    kHyperWords
};

// What a step leaves on the device for the host to read when it wants to:
// the loss scale and its growth counter (fp16), the loss and its running
// average, and how many steps were taken and skipped. The step updates them
// itself, so the host reads nothing back to run the next one.
enum StatusWord : int {
    kStatusLossScale = 0,
    kStatusGrowth,          // consecutive finite steps since the scale last changed
    kStatusLossEma,
    kStatusLoss,            // the last step's loss
    kStatusSkipped,         // steps whose gradient was not finite, since the upload
    kStatusTaken,
    kStatusFinite,          // 1 when the last step's gradient was finite
    kStatusWords
};

// The fused update's working storage.
constexpr std::int64_t kReduceBlocks = 256;   // partial: fp64 [kReduceBlocks * kPartialWords]
constexpr std::int64_t kPartialWords = 4;     // squared norm, non-finite count, inner product, |s| sum
constexpr std::int64_t kDerivedWords = 16;    // derived: fp64 [kDerivedWords]
// table: int64 [slots, kTableColumns], one row per trained tensor. A tensor's
// last two dimensions are its rows and columns; everything before them is
// `lead` independent matrices (FactorGeometry).
enum TableColumn : int {
    kTableOffset = 0,       // first element in the flat vectors
    kTableNumel,
    kTableLead,
    kTableRows,
    kTableCols,
    kTableRowBase,          // first row statistic of this tensor
    kTableColBase,          // first column statistic
    kTableGroupBase,        // first (tensor, lead) group
    kTableColumns
};

enum class FusedOptimizerKind : int { AdamW = 0, ScheduleFree, Prodigy, Adopt, Adafactor, Came, ProdigyScheduleFree };

// Prodigy schedule-free estimates its step size from every 11th element of
// each trained tensor (the reference's slice_p).
constexpr std::int64_t kProdigySlice = 11;

// One step's worth of arguments: the device tensors (all fp32 [numel] unless
// noted, contiguous, on one card) and the request's constants.
struct FusedOptimizer {
    FusedOptimizerKind kind = FusedOptimizerKind::AdamW;
    at::Tensor params, grads, m, v, decay;
    // Each element's learning rate as a multiple of the step's; undefined
    // when every element trains at the step's rate.
    at::Tensor rate;
    // The exponential average of the weights an inference reads, updated
    // after a taken step in one more launch; undefined when none is kept.
    at::Tensor ema;
    at::Tensor hyper;                     // fp64 [kHyperWords]
    at::Tensor status;                     // fp64 [kStatusWords]
    at::Tensor partial, derived;           // fp64 working storage
    // fp64: schedule-free {weight sum, lr max}; Prodigy {d, d max, numerator};
    // Prodigy schedule-free {d, numerator, weight sum}.
    at::Tensor scalars;
    at::Tensor table;                      // factored optimizers and Prodigy schedule-free
    // Prodigy and Prodigy schedule-free: {s, p0}. Adafactor: {row, column
    // statistics}. CAME: those and {instability row, instability column}.
    std::vector<at::Tensor> aux;
    // Factored optimizers: {mean row statistic per group, squared update per
    // row, clip per tensor}. Prodigy schedule-free: {scale per tensor}.
    std::vector<at::Tensor> scratch;
    at::Tensor loss;                       // the step's loss, a device scalar
    bool scaled = false;                   // a dynamic loss scale is in force (fp16)
    bool safeguard_warmup = false;
    double max_grad_norm = 0, beta1 = 0, beta2 = 0, beta3 = 0, eps = 0, eps2 = 0;
    double weight_decay = 0, d0 = 0, d_coef = 0, growth_rate = 0, clip_threshold = 0;
};

void fused_optimizer_step(const FusedOptimizer& step);

}  // namespace foxburrow::train
