#pragma once

// LTX-2.3 spatial latent upsampler (Lightricks' LatentUpsampler, the file
// ltx-2.3-spatial-upscaler-x2-*.safetensors; ComfyUI
// comfy/ldm/lightricks/latent_upsampler.py).
//
// It doubles the height and width of a video latent [1, 128, T, H, W] and
// leaves T alone: a 3-D convolution stack, a per-frame convolution into four
// times the channels, a pixel shuffle, and a second 3-D stack. It works on the
// VAE's own latent, so the caller takes the per-channel statistics off before
// it and puts them back after (LTXVLatentUpsampler does the same).
//
// It is what the two-stage path stands on: the video is sampled at half the
// width and height and finished at full size in three steps.
//
// Plain functions over the file's tensors, so the stage plan runs the same
// forward on Meta tensors.

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct LtxLatentUpsampler {
    int64_t in_channels = 128, mid_channels = 0, blocks_per_stage = 0;

    std::unordered_map<std::string, torch::Tensor> weights;   // on one device, one dtype

    // The file's tensors on `device` in `dtype` (Meta for a stage plan). One
    // host copy per file version is kept; a load pays only the copy to the card.
    static std::shared_ptr<const LtxLatentUpsampler> load(const std::filesystem::path& path,
                                                          torch::Device device, c10::ScalarType dtype);

    // [1, 128, T, H, W] -> [1, 128, T, 2H, 2W], in the weights' dtype.
    torch::Tensor forward(const torch::Tensor& latent) const;

    std::size_t bytes() const;
};

}  // namespace foxburrow
