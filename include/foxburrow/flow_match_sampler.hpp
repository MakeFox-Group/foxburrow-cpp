#pragma once

#include <torch/torch.h>

#include <functional>
#include <vector>

namespace foxburrow {

// FlowMatchEulerDiscreteScheduler — the scheduler used by Z-Image (Flux,
// SD3, and the wider Flow-Matching family). Implements the dynamic shift:
//
//   mu = exp((max_shift - base_shift) / (max_seq_len - base_seq_len) * seq_len
//          + base_shift)
//   sigma(t) = shift_sigmoid(t)  with t linearly spaced in [1, 0]
//
// Then the Euler step (velocity prediction):
//
//   x_{t+1} = x_t + (sigma_next - sigma_t) * v_pred
//
// `denoise` returns the model's velocity prediction at the current sigma.
// `num_steps` is the number of *forward* calls (NFEs); Z-Image-Turbo uses 8.
struct FlowMatchSchedule {
    std::vector<double> sigmas;     // length num_steps + 1, monotone descending from ~1 to 0
    std::vector<float>  timesteps;  // the integer-ish timesteps passed to the model
};

// Build a flow-match schedule for the given image sequence length (number of
// image tokens after patchification).
//
//   base_shift  = 0.5  base_seq_len = 256
//   max_shift   = 1.15 max_seq_len  = 4096
//
// For Z-Image-Turbo's 8 NFEs you pass num_steps=8.
FlowMatchSchedule make_flow_match_schedule(
    int num_steps,
    int image_seq_len,
    double base_shift = 0.5,
    double max_shift  = 1.15,
    int base_seq_len  = 256,
    int max_seq_len   = 4096);

// Sample via Euler integration of the velocity field.
//
//   x: [1, C, H, W] noisy latents (will be modified in-place mathematically).
//   schedule: from make_flow_match_schedule.
//   denoise(x_t, t) -> v_pred at this sigma. The caller wraps the DiT forward.
torch::Tensor sample_flow_match_euler(
    torch::Tensor x,
    const FlowMatchSchedule& schedule,
    const std::function<torch::Tensor(const torch::Tensor&, float t_val, double sigma)>& denoise);

}  // namespace foxburrow
