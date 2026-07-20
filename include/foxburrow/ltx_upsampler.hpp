#pragma once

// LtxLatentUpsampler — the x2 spatial latent upscaler from the official
// LTX-2.3 image-to-video blueprint (ltx-2.3-spatial-upscaler-x2-1.1).
//
// Reference: comfy/ldm/lightricks/latent_upsampler.py (LatentUpsampler).
// Config from the checkpoint metadata:
//   in_channels 128, mid_channels 1024, num_blocks_per_stage 4, dims 3,
//   spatial_upsample true, temporal_upsample false, spatial_scale 2.0,
//   rational_resampler false
//
// This is the second half of the blueprint, and it is where the final image
// quality comes from. The workflow does NOT generate at full resolution: it
// samples at HALF (768x512), upsamples the LATENT x2, then refines with a
// short 3-step pass. Generating directly at full resolution — which is what we
// were doing — is a different and worse operation.
//
// Note the shapes: the res blocks are Conv3d with ORDINARY zero padding (not
// the VAE's causal padding) and GroupNorm(32), while the upsampler itself is a
// Conv2d applied PER FRAME, followed by a 2D pixel shuffle.

#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <string>
#include <vector>

namespace foxburrow {

// conv1 -> norm1 -> SiLU -> conv2 -> norm2 -> SiLU(x + residual).
// The second activation is applied AFTER the residual add, not before.
struct LtxUpResBlockImpl : torch::nn::Module {
    explicit LtxUpResBlockImpl(int64_t ch);
    torch::Tensor forward(const torch::Tensor& x);
    torch::nn::Conv3d    conv1{nullptr}, conv2{nullptr};
    torch::nn::GroupNorm norm1{nullptr}, norm2{nullptr};
};
TORCH_MODULE(LtxUpResBlock);

class LtxLatentUpsamplerImpl : public torch::nn::Module {
public:
    LtxLatentUpsamplerImpl(int64_t in_ch = 128, int64_t mid = 1024, int blocks = 4);

    // [B,T,C,h,w] -> [B,T,C,2h,2w], in the DiT's normalised latent space.
    torch::Tensor forward(const torch::Tensor& latent);

    void load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype);

private:
    torch::nn::Conv3d    initial_conv{nullptr}, final_conv{nullptr};
    torch::nn::GroupNorm initial_norm{nullptr};
    torch::nn::Conv2d    upsampler{nullptr};      // per-frame, then pixel shuffle
    std::vector<LtxUpResBlock> res_, post_;
    int64_t mid_;
};
TORCH_MODULE(LtxLatentUpsampler);

int ltx_upsampler_check(const std::string& ckpt, const std::string& dir, int device_index);

}  // namespace foxburrow
