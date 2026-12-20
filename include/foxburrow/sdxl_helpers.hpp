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

// Pixel [0,1] to latent mean, using the stage's committed VAE geometry.
torch::Tensor sdxl_vae_encode_to_latent(
    SDXLPipeline& mgr, const torch::Tensor& img01, torch::Dtype out_dtype,
    int tile_overlap, const std::set<ComponentKind>& keep_components);

}  // namespace foxburrow
