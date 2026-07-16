#pragma once

#include "foxburrow/no_init_layers.hpp"

namespace foxburrow::vae_common {

// Module factories shared by every VAE in the tree (SDXL vae.cpp, Flux1 flux_vae.cpp,
// Flux2 flux2_vae.cpp), which had each grown their own identical copies under different
// names (make_gn/gn32, make_conv3x3/conv3x3, make_conv1x1/conv1x1).
//
// These only CONSTRUCT modules — they never name them. The register_module() calls (and
// therefore the safetensors key parity every loader depends on) stay entirely at the call
// sites, so sharing the factories cannot affect weight loading.

// Every diffusers-lineage VAE uses 32 groups with eps=1e-6, affine.
inline foxburrow::nn::GroupNorm gn32(int channels) {
    return foxburrow::nn::GroupNorm(/*num_groups=*/32, channels, /*eps=*/1e-6, /*affine=*/true);
}

// 3x3 conv, padding=1 (stride defaults to 1; Flux2's downsample path passes 2).
inline foxburrow::nn::Conv2d conv3x3(int in_ch, int out_ch, int stride = 1) {
    return foxburrow::nn::Conv2d(in_ch, out_ch, /*kernel=*/3, stride, /*padding=*/1);
}

// 1x1 conv (the attention q/k/v/proj_out projections).
inline foxburrow::nn::Conv2d conv1x1(int in_ch, int out_ch) {
    return foxburrow::nn::Conv2d(in_ch, out_ch, /*kernel=*/1, /*stride=*/1, /*padding=*/0);
}

}  // namespace foxburrow::vae_common
