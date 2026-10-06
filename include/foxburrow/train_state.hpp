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
void initialise_state(TrainState& state, std::uint64_t seed);

// The device copy a segment steps. All four are fp32 [numel]; `params` is the
// autograd leaf whose gradient accumulates in place into `grads`.
struct DeviceState {
    at::Tensor params, grads, m, v;
    at::Tensor decay;                      // 1 where weight decay applies, else 0
};
DeviceState make_device_state(const TrainState& state, const torch::Device& device);
// Meta twin for planning: same tensors, no payload.
DeviceState make_meta_state(const TrainState& state);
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

// One AdamW update from the accumulated gradient: unscales by `loss_scale`,
// clips by global norm, updates moments and parameters in place, zeroes the
// gradient. `finite` receives a device scalar that is 1 when every gradient
// element was finite; a non-finite gradient leaves parameters and moments
// untouched.
void adamw_step(const TrainOptimizerSpec& spec, DeviceState& device, double lr,
                std::int64_t step, double loss_scale, at::Tensor& finite);

}  // namespace foxburrow::train
