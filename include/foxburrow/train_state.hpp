#pragma once

// Trainable state of one training attempt: layout, host masters, the device
// copy a segment steps, and the optimizer.

#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_job.hpp"
#include "foxburrow/train_optimizer.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <string>
#include <unordered_map>

namespace foxburrow::train {

// The frozen models of one family a request may adapt. The text encoders are
// given only when the request trains them (the `te` target: SDXL's two CLIP
// encoders, Anima's Qwen3).
struct TrainModules {
    torch::nn::Module* denoiser = nullptr;
    torch::nn::Module* clip_l = nullptr;
    torch::nn::Module* clip_g = nullptr;
    torch::nn::Module* qwen = nullptr;
};

// Whether the request puts adapters on the text encoders, so that they run
// inside every step instead of once into a cache.
bool trains_text_encoders(const TrainParams& params);
// Whether an Anima request's cross-attention context is computed inside every
// step instead of once into a cache: it trains the text encoder (from each
// caption's token ids) or the LLM adapter (from the cached text-encoder rows).
bool anima_text_in_step(const TrainParams& params);

// Decides which modules get an adapter and lays every trainable tensor out in
// the flat vector. Uses shapes only, so it gives the same answer for the Meta
// shape modules a plan replays and the resident modules a segment runs. Fills
// slots, adapters and numel; allocates nothing.
void layout_adapters(const TrainModules& modules, const TrainParams& params, TrainState& state);
inline void layout_adapters(torch::nn::Module& denoiser, const TrainParams& params, TrainState& state) {
    layout_adapters(TrainModules{&denoiser}, params, state);
}

// Allocates and initialises the host masters for a laid-out state (down
// factors Kaiming-uniform, up factors zero, moments zero), from `seed`.
void initialise_state(TrainState& state, const TrainOptimizerSpec& spec, std::uint64_t seed);

// The optimizer's part of that: moments, extra vectors and scalars for
// `spec`, from state.params, state.slots and state.numel.
void initialise_optimizer_state(TrainState& state, const TrainOptimizerSpec& spec);

// A trained tensor as the factored optimizers (Adafactor, CAME) see it: its
// last two dimensions are rows and columns, everything before them is `lead`
// independent matrices. The second moment is kept as one value per row and
// one per column of each matrix.
struct FactorGeometry {
    std::int64_t lead = 1, rows = 1, cols = 1;
};
FactorGeometry factor_geometry(const TrainSlot& slot);

// What an optimizer keeps beyond the two flat moment vectors, so a plan can
// lay the device state out from the request and the layout.
//   aux      committed vectors (TrainState::aux), fp32, by length
//   scratch  per-step device vectors that are never committed, fp32, by length
//   scalars  committed fp64 scalars (TrainState::scalars)
struct OptimizerLayout {
    std::vector<std::int64_t> aux, scratch;
    int scalars = 0;
    bool factored = false;                 // needs the slot table on the device
};
OptimizerLayout optimizer_layout(const TrainOptimizerSpec& spec, const TrainState& state);

// The parameters a forward outside training reads (previews, the exported
// file). They are the trained vector itself except for schedule-free, which
// trains at one point and is evaluated at another; and their average where
// the request keeps one (optimizer.ema_decay).
at::Tensor inference_params(const TrainOptimizerSpec& spec, const TrainState& state);

// The device copy a segment steps. (The words of `hyper` and `status` and the
// layout of the fused update's storage are in train_optimizer.hpp.) params, grads, m, v and decay are fp32
// [numel]; `params` is the autograd leaf whose gradient accumulates in place
// into `grads`.
struct DeviceState {
    at::Tensor params, grads, m, v;
    at::Tensor decay;                      // 1 where weight decay applies, else 0
    // Each element's learning rate as a multiple of the step's (TrainSlot::
    // lr_scale); undefined when every tensor trains at the request's rate.
    at::Tensor rate;
    // The average of the weights (TrainState::ema); undefined without one.
    at::Tensor ema;
    std::vector<at::Tensor> aux;           // fp32, OptimizerLayout::aux (TrainState::aux)
    std::vector<at::Tensor> scratch;       // fp32, OptimizerLayout::scratch
    at::Tensor scalars;                    // fp64 [n] (TrainState::scalars); undefined when n is 0
    at::Tensor hyper;                      // fp64 [kHyperWords]
    at::Tensor status;                     // fp64 [kStatusWords]
    // The fused update's own working storage: per-block partial sums of its
    // reductions and the values derived from them (fp64), and for a factored
    // optimizer the slot table (int64 [slots, kTableColumns]).
    at::Tensor partial, derived, table;
    // DoRA: fp32, the frozen weights' squared norms per output feature, one
    // run per magnitude in adapter order (prepare_dora); undefined otherwise.
    at::Tensor base_norm_sq;
    // Rank and module dropout (TrainAdapterSpec; prepare_dropout): undefined
    // when the request has neither. `dropout_keep` (fp32 [ranks]) holds 1 or
    // 0 for every rank of every low-rank adapter, in adapter order; the host
    // writes each step's draw into it (set_step_dropout), and the step's
    // adapters are bound through it: a low-rank adapter's down tensor times
    // its ranks' words by row, its up tensor by column. `dropout_scale` is
    // 1 / (1 - rank_dropout), which every low-rank adapter's scale is times
    // then.
    at::Tensor dropout_keep;
    double dropout_scale = 1.0;
    // fp16 steps run under a dynamic loss scale; bf16 and fp32 at scale 1.
    bool scaled = false;
    // The layout this state was made from (its slots; the factored
    // optimizers' operator form walks them). It must outlive the state.
    const TrainState* layout = nullptr;
};
// `scaled`: the compute dtype is fp16.
DeviceState make_device_state(const TrainState& state, const TrainOptimizerSpec& spec,
                              const torch::Device& device, bool scaled);
// Meta twin for planning: same tensors, no payload.
DeviceState make_meta_state(const TrainState& state, const TrainOptimizerSpec& spec);
// The stepped state back into the host master, with the loss scale and the
// loss average the device kept.
void commit_device_state(TrainState& state, const DeviceState& device);

// The device's status words, read back (a synchronising download).
struct StepStatus {
    double loss_scale = 1.0, loss_ema = 0.0, loss = 0.0;
    std::int64_t growth = 0, skipped = 0, taken = 0;
};
StepStatus read_status(const DeviceState& device);

// Binds this step's adapters. The flat parameters are cast once to the compute
// dtype and each adapter reads views of that cast; the recorded backward
// gathers every view's gradient back into one flat gradient. `modules` maps a
// module path to the module object the base layers look themselves up by.
// A step that will run backward passes `sink`, which receives the flat
// gradient and every bound tensor's place in it.
AdapterTable bind_adapters(const TrainState& state, const DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, c10::ScalarType dtype,
    GradientSink* sink = nullptr);

// Rank and module dropout, at the start of every segment after the state is
// made (and in its plan's replay, on a Meta state): the draw's words above. A
// request with neither leaves the state as it is. set_step_dropout then
// writes one step's draw (an upload, outside any capture): which ranks and
// which whole adapters that step leaves out, drawn from `seed`. One draw a
// step, for every sample of its batch.
void prepare_dropout(const TrainAdapterSpec& spec, const TrainState& state, DeviceState& device);
void set_step_dropout(const TrainAdapterSpec& spec, const TrainState& state, DeviceState& device,
                      std::uint64_t seed);

// SDXL input perturbation (TrainNoiseSpec::input_perturbation): the clean
// latents of a step, [B, C, h, w] on the host, plus sigma * gamma * xi with
// xi drawn from `seed`, in fp32 (the latents' own half precision would round
// most of it away at the clean levels, where sigma is a few hundredths). The
// step noises what it is given with the noise n it is asked to predict, and
// (x0 + sigma gamma xi) + sigma n is x0 + sigma (n + gamma xi): the perturbed
// input, with the target n untouched.
at::Tensor perturbed_latents(const at::Tensor& clean, const std::vector<float>& sigmas, double gamma,
                             std::uint64_t seed);

// Every adapter's lookup object (what the base layer finds itself by in the
// AdapterScope), keyed by adapter_key(entry).
std::unordered_map<std::string, const void*> adapter_modules(const TrainModules& modules,
                                                              const TrainState& state);
inline std::unordered_map<std::string, const void*> adapter_modules(torch::nn::Module& denoiser,
                                                                     const TrainState& state) {
    return adapter_modules(TrainModules{&denoiser}, state);
}
std::string adapter_key(const TrainAdapterEntry& entry);

// DoRA, at the start of every segment (and in its plan's replay): the frozen
// weights' squared norms per output feature into device.base_norm_sq, which
// the step's norm of each adapted weight is formed from. With `initialise`
// (the first segment) every magnitude also starts as its layer's weight norm,
// which makes the adapted layer exactly the base layer until training moves
// it; the frozen weights are only on the card, so this cannot happen earlier.
// No-op without DoRA.
void prepare_dora(const TrainState& state, const TrainOptimizerSpec& spec, DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, bool initialise);

// The committed state on disk: <job directory>/state.safetensors, replaced
// whole at every segment commit. It holds the three flat vectors and, as
// metadata, the step and loss-scale state, the request digest and a digest of
// the layout, so only the same training continues from it.
std::filesystem::path train_state_path(const std::string& job_id);
void write_train_state(const std::string& job_id, const TrainParams& params, const TrainState& state);
// Claim time: the committed step of the state `params.resume_job` names.
// Throws when there is none or it belongs to a different request.
std::int64_t read_train_state_step(const TrainParams& params);
// Preparation: replaces the freshly initialised vectors of a laid-out `state`
// with the committed ones. Throws when the layout differs.
void load_train_state(const TrainParams& params, TrainState& state);

// Preparation, for a request that continues a LoRA (TrainParams::init_lora):
// replaces the freshly initialised adapter weights of a laid-out `state` with
// those of the LoRA file, tensor by tensor, and starts the optimizer from
// them. Throws when the file is not this adapter (a name or shape differs).
void load_initial_adapter(const TrainParams& params, TrainState& state, const std::filesystem::path& lora);

// Learning rate of optimizer step `step` (0-based) out of `total`.
double learning_rate(const TrainOptimizerSpec& spec, std::int64_t step, std::int64_t total);

// The host values of step `step` written to the device (an upload, outside
// any capture).
void set_step_hyper(const TrainOptimizerSpec& spec, DeviceState& device, double lr, std::int64_t step);

// One update of the requested optimizer from the accumulated gradient:
// unscales by the loss scale, clips by global norm, updates the optimizer
// state and the parameters in place, zeroes the gradient, and records the
// step in device.status (`loss` is the step's loss as a device scalar). A
// non-finite gradient leaves parameters and optimizer state untouched, counts
// a skipped step and, under a loss scale, halves it. Everything stays on the
// device: no value is read back to decide anything.
//
// On a card this is the fused update (train_optimizer.hpp) unless [training]
// optimizer_kernel is off; otherwise, and on the host, the operator form
// below. A planning replay of the fused update allocates nothing, as it does.
void optimizer_step(const TrainOptimizerSpec& spec, DeviceState& device, const at::Tensor& loss);
// The same update as stock operators on any device: the reference the fused
// update is checked against, and what tools/train_optim_check runs.
void optimizer_step_reference(const TrainOptimizerSpec& spec, DeviceState& device, const at::Tensor& loss);

// Diagnostic ([training] optimizer_check): the next `count` fused updates on
// a card are also computed by the operator form on a copy of the state, and
// the largest difference of every state vector is logged as
// [train-optimizer-check]. The copy is outside the stage's plan, so a checked
// stage may log an overdraft.
void set_optimizer_checks(int count);

}  // namespace foxburrow::train
