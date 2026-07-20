#pragma once

// LTXTinyAE — the TAEHV tiny video autoencoder, in the LTX-2.3 configuration.
//
// Reference: ~/dev/comfyui-ref/comfy/taesd/taehv.py (madebyollin/taehv). Verified
// against the shipped taeltx2_3.safetensors, which settles the config that
// taehv.py only reaches through an `if latent_channels == 128` branch:
//
//   encoder.0.weight  [64, 48, 3, 3]   48 = 3 * patch^2  =>  patch_size 4
//   encoder.17.weight [128, 64, 3, 3]                    =>  latent_channels 128
//   decoder.1.weight  [256, 128, 3, 3]                   =>  n_f[0] 256
//   128 tensors total, 64 encoder + 64 decoder
//
// So LTX-2 latents are 128-channel at 1/32 spatial (patch 4 x three stride-2
// convs) and 1/8 temporal (three TPool stride-2 stages). That is where the
// "width and height must be divisible by 32" requirement comes from.
//
// This is the SMALL autoencoder — 23 MB — used for fast preview/decode. The full
// LTX23_video_vae_bf16 (1.45 GB) is a separate, heavier model.
//
// Temporal handling is what makes this a VIDEO autoencoder rather than a stack of
// image convs: MemBlock concatenates each frame's activation with the PREVIOUS
// frame's (zero for t=0), so information flows forward in time. In the parallel
// formulation that is a shift along T, which is what this implements — every
// frame is processed at once and the "memory" is the same tensor shifted by one.

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <torch/torch.h>

#include <string>
#include <vector>

namespace foxburrow {

// act(conv(cat[x, past]) + skip(x)). `past` is the previous frame's activation.
struct LtxMemBlockImpl : torch::nn::Module {
    LtxMemBlockImpl(int64_t n_in, int64_t n_out);
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& past);

    // Named `conv` / `skip` to match the checkpoint's key layout exactly
    // (decoder.10.conv.0.weight, decoder.10.skip.weight).
    torch::nn::Sequential conv{nullptr};
    nn::Conv2d            skip{nullptr};   // null when n_in == n_out (Identity)
    int64_t n_in_, n_out_;
};
TORCH_MODULE(LtxMemBlock);

// Fold `stride` consecutive frames into the channel axis, then 1x1 conv back to
// n_f — a temporal downsample expressed as a channel operation.
struct LtxTPoolImpl : torch::nn::Module {
    LtxTPoolImpl(int64_t n_f, int64_t stride);
    torch::Tensor forward(const torch::Tensor& x);
    nn::Conv2d conv{nullptr};
    int64_t stride_;
};
TORCH_MODULE(LtxTPool);

// Inverse of TPool: 1x1 conv widens by `stride`, then the extra channels become
// extra frames.
struct LtxTGrowImpl : torch::nn::Module {
    LtxTGrowImpl(int64_t n_f, int64_t stride);
    torch::Tensor forward(const torch::Tensor& x);
    nn::Conv2d conv{nullptr};
    int64_t stride_;
};
TORCH_MODULE(LtxTGrow);

class LtxTinyAEImpl : public torch::nn::Module {
public:
    LtxTinyAEImpl();

    // pixels [B,T,3,H,W] in [0,1]  ->  latent [B,ceil(T/8),128,H/32,W/32]
    //
    // RANGE IS [0,1], NOT [-1,1]. The TAESD family works in unit range while most
    // latent VAEs use [-1,1], and feeding the wrong one does not fail — it returns
    // a washed-out, low-contrast reconstruction that looks like "tiny AE quality".
    // Measured round-trip |err|: 0.033 in [0,1] versus 0.091-equivalent in [-1,1].
    // T is padded up to a multiple of 8 by repeating the last frame.
    torch::Tensor encode(const torch::Tensor& x);
    // latent [B,T,128,h,w]  ->  pixels [B,8T-7,3,h*32,w*32] in [0,1]
    //
    // 8T-7, not 8T: the leading 7 frames are emitted while the temporal MemBlock
    // memory is still zero and are DISCARDED (taehv returns x[:, frames_to_trim:]).
    // They are not low-quality frames, they are not part of the clip.
    torch::Tensor decode(const torch::Tensor& z);

    void load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype);

    static constexpr int64_t kLatentChannels = 128;
    static constexpr int64_t kPatch          = 4;   // pixel (un)shuffle factor
    static constexpr int64_t kSpatialScale   = 32;  // patch * 2^3
    static constexpr int64_t kTemporalScale  = 8;   // 2^3

private:
    // Held as flat module lists so the checkpoint's integer-indexed keys
    // (encoder.<i>, decoder.<i>) map straight onto them with no name mapping.
    torch::nn::ModuleList encoder{nullptr}, decoder{nullptr};

    torch::Tensor run_stack(torch::nn::ModuleList& stack, torch::Tensor x,
                            int64_t B, bool decode_side);
};
TORCH_MODULE(LtxTinyAE);

int ltx_tae_selftest(const std::string& ckpt, const std::string& image_path,
                     int device_index, int frames, const std::string& dump_dir);

}  // namespace foxburrow
