#pragma once

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/vae.hpp"   // reuse VAEDecoderMid, VAEUpStage etc.

#include <torch/torch.h>

namespace foxburrow {

// Flux AutoencoderKL decoder (Z-Image uses the same VAE as Flux.1).
//
// Architecture mirrors SDXL's LDM AutoencoderKL but:
//   * 16 latent channels (vs SDXL's 4)
//   * no post_quant_conv (loaded latents go straight into conv_in)
//   * scaling_factor = 0.3611, shift_factor = 0.1159
//
// Decoded image is in [-1, 1]; the pipeline maps it to [0, 1] for PNG.
//
// Topology (mirrors SDXL — same block names so load_state_dict re-uses
// the LDM-style key prefixes):
//   conv_in:     Conv2d(16 -> 512, k3, p1)
//   mid:         VAEDecoderMid(512)  (block_1, attn_1, block_2)
//   up[3]:       VAEUpStage(512 -> 512, 3 res blocks, upsample)
//   up[2]:       VAEUpStage(512 -> 512, 3 res blocks, upsample)
//   up[1]:       VAEUpStage(512 -> 256, 3 res blocks, upsample)
//   up[0]:       VAEUpStage(256 -> 128, 3 res blocks, no upsample)
//   norm_out:    GroupNorm(128)
//   conv_out:    Conv2d(128 -> 3, k3, p1)
//
// (Flux uses ch=128, ch_mult=[1,2,4,4]; identical to SDXL's. The only true
//  structural delta is the 16-channel latent input to conv_in.)
struct FluxVAEDecoderImpl : torch::nn::Module {
    FluxVAEDecoderImpl();
    torch::Tensor forward(const torch::Tensor& z);

    foxburrow::nn::Conv2d conv_in{nullptr};
    VAEDecoderMid mid{nullptr};
    torch::nn::ModuleList up{nullptr};
    foxburrow::nn::GroupNorm norm_out{nullptr};
    foxburrow::nn::Conv2d conv_out{nullptr};
};
TORCH_MODULE(FluxVAEDecoder);

struct FluxAutoencoderKLImpl : torch::nn::Module {
    FluxAutoencoderKLImpl();

    // Decode latents [B, 16, h, w] → image [B, 3, 8h, 8w] in [-1, 1].
    // Applies the scaling+shift de-normalization:
    //   z_in = (latents / scaling_factor) + shift_factor
    torch::Tensor decode(const torch::Tensor& latents);

    FluxVAEDecoder decoder{nullptr};
};
TORCH_MODULE(FluxAutoencoderKL);

// SDXL constants are in vae.hpp; Flux VAE constants:
constexpr float kFluxVAEScalingFactor = 0.3611f;
constexpr float kFluxVAEShiftFactor   = 0.1159f;

}  // namespace foxburrow
