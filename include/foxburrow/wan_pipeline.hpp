#pragma once

// WanPipeline — Wan 2.2 TI2V-5B text/image-to-video.
//
// Reference semantics come from ComfyUI (comfy/model_sampling.py,
// comfy/samplers.py, comfy_extras/nodes_wan.py Wan22ImageToVideoLatent), because
// that is what the community weights and the turbo LoRA are validated against.
//
// GEOMETRY. The 5B VAE is 16x spatial and 4x temporal with 48 latent channels, and
// the DiT patchifies 2x2 on top — so pixel dims must be a multiple of 32 (NOT 8 or
// 16 as with SDXL), and frame count must be 4n+1. 1280x704 and 704x1280 are the
// only officially supported sizes; both orientations work, which is what gives us
// portrait and landscape.
//
// I2V ON THE 5B IS NOT CHANNEL-CONCAT. The A14B I2V model takes in_dim 36 (noise +
// mask + conditioning latent); the 5B has in_dim == out_dim == 48 and instead:
//   1. VAE-encodes the reference image to a single latent frame,
//   2. overwrites latent frame 0 with it and re-injects it clean EVERY step,
//   3. gives frame 0 timestep 0 while the rest get the real sigma — a PER-FRAME
//      timestep vector, which is why WanDiT::forward takes t as [B, T_latent].
// Getting (3) wrong is the classic "output is meaningless colour blocks" failure.
//
// SAMPLING is flow-match (ModelSamplingDiscreteFlow + CONST): the model predicts a
// velocity, sigma runs 1 -> 0, and sigma(t) = shift*t / (1 + (shift-1)*t). ComfyUI
// defaults shift to 8.0 for Wan; the official repo uses 5.0 for the 5B. Exposed as
// a parameter because the turbo LoRA's preferred value is a tunable, not a
// constant — see WanParams::shift.

#include "foxburrow/safetensors.hpp"
#include "foxburrow/wan_dit.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

// Per-channel latent statistics for the Wan2.2 (48-channel) VAE. ComfyUI applies
// these at the sampler boundary rather than inside the VAE, so encode() returns a
// RAW mu and decode() takes a RAW latent; process_in/out below do the conversion.
// scale_factor is 1.0 for this format.
const std::vector<float>& wan22_latents_mean();
const std::vector<float>& wan22_latents_std();

// latent -> normalised sampling space, and back.
torch::Tensor wan_process_in (const torch::Tensor& raw);   // (l - mean) / std
torch::Tensor wan_process_out(const torch::Tensor& norm);  // l * std + mean

struct WanParams {
    std::string positive_prompt;
    std::string negative_prompt;      // ignored at cfg 1.0 (the turbo LoRA bakes CFG in)

    int   width  = 1280;              // MUST be a multiple of 32
    int   height = 704;
    int   frames = 121;               // MUST be 4n+1  (121 = 5.0s @ 24fps)
    int   fps    = 24;

    int    steps = 4;                 // turbo LoRA: 4 steps
    double cfg   = 1.0;               // turbo LoRA bakes CFG in; >1 costs a 2nd forward
    double shift = 8.0;               // ComfyUI's Wan default
    std::int64_t seed = -1;

    // Optional reference image (encoded PNG/JPEG bytes). Empty => text-to-video.
    std::vector<std::uint8_t> init_image;
};

// Round a requested size to what the model can actually run: multiple of 32, and
// frames to 4n+1. Returns the adjusted values and logs when it changes anything.
void wan_snap_geometry(int& width, int& height, int& frames);

// Build the flow-match sigma ladder. sigmas[0] == 1.0, sigmas[steps] == 0.0.
std::vector<double> wan_sigmas(int steps, double shift);

// The per-frame timestep vector for one sampling step. `frame_mask` is [T] with 0
// for conditioned (clean) frames and 1 for frames being denoised; conditioned
// frames get timestep 0 so the DiT leaves them alone.
torch::Tensor wan_frame_timesteps(const torch::Tensor& frame_mask, double sigma,
                                  torch::Device dev);

}  // namespace foxburrow
