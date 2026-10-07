#pragma once

// Trainable state of one training attempt: layout, host masters, the device
// copy a segment steps, and the optimizer.

#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_job.hpp"

#include <torch/torch.h>

#include <string>
#include <unordered_map>

namespace foxburrow::train {

// Decides which modules of `denoiser` get an adapter and lays every trainable
// tensor out in the flat vector. Uses shapes only, so it gives the same
// answer for the Meta shape module a plan replays and the resident module a
// segment runs. Fills slots, adapters and numel; allocates nothing.
void layout_adapters(torch::nn::Module& denoiser, const TrainParams& params, TrainState& state);

// Allocates and initialises the host masters for a laid-out state (down
// factors Kaiming-uniform, up factors zero, moments zero), from `seed`.
void initialise_state(TrainState& state, const TrainOptimizerSpec& spec, std::uint64_t seed);

// The optimizer's part of that: moments, extra vectors and scalars for
// `spec`, from state.params and state.numel.
void initialise_optimizer_state(TrainState& state, const TrainOptimizerSpec& spec);

// How many extra flat vectors and scalars an optimizer keeps (TrainState::aux
// and ::scalars), so a plan can lay the device state out from the request.
struct OptimizerLayout {
    int aux = 0, scalars = 0;
};
OptimizerLayout optimizer_layout(const TrainOptimizerSpec& spec);

// The parameters a forward outside training reads (previews, the exported
// file). They are the trained vector itself except for schedule-free, which
// trains at one point and is evaluated at another.
at::Tensor inference_params(const TrainOptimizerSpec& spec, const TrainState& state);

// The device copy a segment steps. All four are fp32 [numel]; `params` is the
// autograd leaf whose gradient accumulates in place into `grads`.
struct DeviceState {
    at::Tensor params, grads, m, v;
    at::Tensor decay;                      // 1 where weight decay applies, else 0
    std::vector<at::Tensor> aux;           // fp32 [numel] each (TrainState::aux)
    at::Tensor scalars;                    // fp64 [n] (TrainState::scalars); undefined when n is 0
    // fp64 [5], rewritten before every step by set_step_hyper: learning rate,
    // 1 / loss scale, the two Adam bias corrections, Prodigy's correction.
    // The update reads them from here, never from host values, so a step
    // captured as a CUDA graph replays with each step's own.
    at::Tensor hyper;
    // DoRA: fp32, the frozen weights' squared norms per output feature, one
    // run per magnitude in adapter order (prepare_dora); undefined otherwise.
    at::Tensor base_norm_sq;
};
DeviceState make_device_state(const TrainState& state, const torch::Device& device);
// Meta twin for planning: same tensors, no payload.
DeviceState make_meta_state(const TrainState& state, const TrainOptimizerSpec& spec);
void commit_device_state(TrainState& state, const DeviceState& device);

// Binds this step's adapters. The flat parameters are cast once to the compute
// dtype and each adapter reads views of that cast; the recorded backward
// gathers every view's gradient back into one flat gradient. `modules` maps a
// module path to the module object the base layers look themselves up by.
// A step that will run backward passes `sink`, which receives the flat
// gradient and every bound tensor's place in it.
AdapterTable bind_adapters(const TrainState& state, const DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, c10::ScalarType dtype,
    GradientSink* sink = nullptr);

std::unordered_map<std::string, const void*> adapter_modules(torch::nn::Module& denoiser,
                                                              const TrainState& state);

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

// Learning rate of optimizer step `step` (0-based) out of `total`.
double learning_rate(const TrainOptimizerSpec& spec, std::int64_t step, std::int64_t total);

// One update of the requested optimizer from the accumulated gradient:
// unscales by `loss_scale`, clips by global norm, updates the optimizer state
// and the parameters in place, zeroes the gradient. `finite` receives a device
// scalar that is 1 when every gradient element was finite; a non-finite
// gradient leaves parameters and optimizer state untouched. Everything stays
// on the device: no value is read back to decide anything.
void optimizer_step(const TrainOptimizerSpec& spec, DeviceState& device, double lr,
                    std::int64_t step, double loss_scale, at::Tensor& finite);
// The same in two parts: the host values of step `step` written to the device
// (an upload, outside any capture), and the update that reads them.
void set_step_hyper(const TrainOptimizerSpec& spec, DeviceState& device, double lr,
                    std::int64_t step, double loss_scale);
void optimizer_step(const TrainOptimizerSpec& spec, DeviceState& device, at::Tensor& finite);

}  // namespace foxburrow::train
