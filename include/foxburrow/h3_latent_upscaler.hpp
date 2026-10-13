#pragma once

// MiniMax-H3 clean-latent 2x upscaler (Mamad8's architecture, checkpoint format
// "minimax_h3_clean_latent_upscaler_v3_factorized_attention"; the file in use
// is Tridae's h3_clean_latent_upscaler_film_epoch200).
//
// It doubles the height and width of a FULLY DENOISED H3 video latent
// [1, 24, T, H, W] and leaves T alone: a bilinear resize of each latent frame
// plus two learned corrections, a 3-D convolution stack and a stack of
// windowed-spatial / temporal attention blocks. It is what lets a video be
// sampled at a quarter of the tokens and finished at full size with a few
// steps (the two-pass path in minimax_h3_pipeline.cpp).
//
// The weights are fp32 and stay fp32: the correction is a small
// high-frequency residual, and the reference notes that bf16 flattens it.
//
// Written as plain functions over the file's tensors, not torch::nn modules,
// so the stage plan runs the very same forward on Meta tensors.

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct H3LatentUpscaler {
    // base_config (the convolution stack)
    int64_t in_channels = 24, hidden_channels = 0, num_blocks = 0;
    int64_t refine_channels = 0, refine_blocks = 0, temporal_kernel = 3;
    // config (the attention stack)
    int64_t width = 0, blocks = 0, heads = 0, window = 0, mlp_ratio = 0;

    std::unordered_map<std::string, torch::Tensor> weights;   // fp32, on one device

    // The file's tensors on `device` (Meta for a stage plan). One host copy per
    // file version is kept; a load pays only the copy to the card.
    static std::shared_ptr<const H3LatentUpscaler> load(const std::filesystem::path& path,
                                                        torch::Device device);

    // [1, 24, T, H, W] -> [1, 24, T, 2H, 2W], fp32 in and out.
    torch::Tensor forward(const torch::Tensor& low) const;

    std::size_t bytes() const;
};

}  // namespace foxburrow
