#pragma once

// Tensor operations executed on independently placed SDXL stage devices.

#include "foxburrow/sdxl_component_owner.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_pipeline.hpp"

#include <torch/torch.h>

#include <set>
#include <string>

namespace foxburrow {

// Runs the committed VAE operation on the independently placed stage device.
// Tile geometry and batch come from its selected resource plan.
torch::Tensor sdxl_vae_decode_to_image(
    SDXLPipeline& mgr, const torch::Tensor& x_latent, int tile_overlap);

// Execute pixel-space upscaling on the stage's committed device and plan.
torch::Tensor sdxl_esrgan_upscale(
    SDXLPipeline& mgr,
    const torch::Tensor& img01,
    const std::string& upscaler_name,
    int tile_batch);

// Bicubic resize an [0,1] RGB tensor (possibly on an aux GPU) to the
// final hires target. Pure-tensor op, kept as a tiny helper just so
// the caller doesn't need to drag torch::nn::functional into stage
// land. Returns the tensor on the same device as the input.
//
// `up` is assumed to already be clamped to [0,1]; output is reclamped
// since interpolate can overshoot under bicubic.
torch::Tensor sdxl_bicubic_to_target(
    const torch::Tensor& up,
    int target_h,
    int target_w);

// Pixel [0,1] to latent mean, using the stage's committed VAE geometry.
torch::Tensor sdxl_vae_encode_to_latent(
    SDXLPipeline& mgr, const torch::Tensor& img01, torch::Dtype out_dtype,
    int tile_overlap, const std::set<ComponentKind>& keep_components);

}  // namespace foxburrow
