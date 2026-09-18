#pragma once

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <vector>
#include <memory>
#include <shared_mutex>

namespace foxburrow {

class Weights;
class StreamedBlockSequence;

// SDXL VAE decoder (LDM AutoencoderKL). Encoder omitted from the prototype
// (added later for img2img). Forced fp32 for numerical stability per A1111.
//
// SDXL VAE config (matches the in-file weight shapes):
//   ch = 128, ch_mult = [1, 2, 4, 4], num_res_blocks = 2 (decoder uses +1)
//   z_channels = 4, in_channels = 3, out_channels = 3
//   GroupNorm: 32 groups, eps = 1e-6

struct VAEAttnBlockImpl : torch::nn::Module {
    VAEAttnBlockImpl(int channels);
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::GroupNorm norm{nullptr};
    foxburrow::nn::Conv2d q{nullptr};
    foxburrow::nn::Conv2d k{nullptr};
    foxburrow::nn::Conv2d v{nullptr};
    foxburrow::nn::Conv2d proj_out{nullptr};
};
TORCH_MODULE(VAEAttnBlock);

struct VAEResnetBlockImpl : torch::nn::Module {
    VAEResnetBlockImpl(int in_ch, int out_ch);
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::GroupNorm norm1{nullptr};
    foxburrow::nn::Conv2d conv1{nullptr};
    foxburrow::nn::GroupNorm norm2{nullptr};
    foxburrow::nn::Conv2d conv2{nullptr};
    // Only present when in_ch != out_ch.
    foxburrow::nn::Conv2d nin_shortcut{nullptr};
    bool has_shortcut_;
};
TORCH_MODULE(VAEResnetBlock);

struct VAEUpsampleImpl : torch::nn::Module {
    VAEUpsampleImpl(int channels);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d conv{nullptr};
};
TORCH_MODULE(VAEUpsample);

// Asymmetric downsample used by the encoder (LDM convention):
// pad (0,1,0,1) on H,W then 3x3 stride-2 conv.
struct VAEDownsampleImpl : torch::nn::Module {
    VAEDownsampleImpl(int channels);
    torch::Tensor forward(const torch::Tensor& x);
    foxburrow::nn::Conv2d conv{nullptr};
};
TORCH_MODULE(VAEDownsample);

// Holds one stage's resblocks + optional upsample.
// Submodule names: "block" (ModuleList of resblocks), "upsample" (optional).
struct VAEUpStageImpl : torch::nn::Module {
    VAEUpStageImpl(int in_ch, int out_ch, int num_blocks, bool has_upsample);
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList block{nullptr};
    VAEUpsample upsample{nullptr};
    bool has_upsample_;
};
TORCH_MODULE(VAEUpStage);

// Encoder counterpart of VAEUpStage.
// Submodule names: "block" (ModuleList of resblocks), "downsample" (optional).
struct VAEDownStageImpl : torch::nn::Module {
    VAEDownStageImpl(int in_ch, int out_ch, int num_blocks, bool has_downsample);
    torch::Tensor forward(const torch::Tensor& x);

    torch::nn::ModuleList block{nullptr};
    VAEDownsample downsample{nullptr};
    bool has_downsample_;
};
TORCH_MODULE(VAEDownStage);

// Container for the "mid" block (1 resblock + 1 attn + 1 resblock).
struct VAEDecoderMidImpl : torch::nn::Module {
    VAEDecoderMidImpl(int channels);
    torch::Tensor forward(const torch::Tensor& x);
    VAEResnetBlock block_1{nullptr};
    VAEAttnBlock attn_1{nullptr};
    VAEResnetBlock block_2{nullptr};
};
TORCH_MODULE(VAEDecoderMid);

struct VAEDecoderImpl : torch::nn::Module {
    VAEDecoderImpl();

    foxburrow::nn::Conv2d conv_in{nullptr};
    VAEDecoderMid mid{nullptr};
    torch::nn::ModuleList up{nullptr};  // ModuleList of VAEUpStage
    foxburrow::nn::GroupNorm norm_out{nullptr};
    foxburrow::nn::Conv2d conv_out{nullptr};
};
TORCH_MODULE(VAEDecoder);

// SDXL VAE encoder — mirror of VAEDecoder. Outputs 8 channels (2 * z_channels
// = mean ∥ logvar). For img2img we take the mean only.
struct VAEEncoderImpl : torch::nn::Module {
    VAEEncoderImpl();

    foxburrow::nn::Conv2d conv_in{nullptr};
    torch::nn::ModuleList down{nullptr};  // ModuleList of VAEDownStage
    VAEDecoderMid mid{nullptr};           // same architecture as decoder mid
    foxburrow::nn::GroupNorm norm_out{nullptr};
    foxburrow::nn::Conv2d conv_out{nullptr};
};
TORCH_MODULE(VAEEncoder);

struct AutoencoderKLImpl : torch::nn::Module {
    AutoencoderKLImpl(bool include_encoder = false);
    // Decode latents [B, 4, h, w] -> images [B, 3, 8h, 8w] in [-1, 1] range.
    torch::Tensor decode(const torch::Tensor& z);
    // Encode image [B, 3, H, W] (range [-1, 1]) -> latent mean [B, 4, H/8, W/8].
    // Caller must scale by kSDXLScalingFactor afterwards. Throws if encoder
    // wasn't included at construction.
    torch::Tensor encode_mean(const torch::Tensor& x);

    using StreamBlock = std::pair<std::string, std::shared_ptr<torch::nn::Module>>;
    std::vector<StreamBlock> stream_blocks(bool encode);
    void begin_stream_session(bool encode, torch::Device device);
    std::shared_ptr<const Weights> stream_host;
    std::shared_ptr<StreamedBlockSequence> stream_session;
    std::string stream_tenant;
    torch::Device execution_device{torch::kCPU};
    std::shared_ptr<std::shared_mutex> mutation_mu;
    std::size_t planned_forwards = 0;

    VAEDecoder decoder{nullptr};
    foxburrow::nn::Conv2d post_quant_conv{nullptr};
    // Optional encoder branch (loaded when include_encoder=true).
    VAEEncoder encoder{nullptr};
    foxburrow::nn::Conv2d quant_conv{nullptr};
    bool has_encoder_ = false;
};
TORCH_MODULE(AutoencoderKL);

// SDXL latent scaling: multiply latents by 1/0.13025 (SDXL constant) before
// post_quant_conv? No — in SDXL the scaling is applied OUTSIDE the VAE, by
// the pipeline: `image = vae.decode(latents / scaling_factor)`. The constant
// for SDXL is 0.13025.
constexpr float kSDXLScalingFactor = 0.13025f;

// Build AutoencoderKL from safetensors. Always loaded in fp32 (per A1111).
// Set include_encoder=true to also load the encoder branch (img2img / hires).
AutoencoderKL build_vae_from_safetensors(
    SafetensorsFile& weights,
    torch::Device device,
    bool include_encoder = false);

}  // namespace foxburrow
