#pragma once

// Deformable Convolution v2 (DCNv2) — C++ libtorch implementation.
//
// libtorch doesn't ship `deform_conv2d`. Rather than pull in torchvision as a
// build dep, we implement it here using `grid_sample`. The algorithm is the
// standard im2col-deform formulation:
//
//   For each kernel position (kh, kw) ∈ [0, K)²:
//     For each output pixel (oy, ox):
//       sample_y = oy + (kh - K/2) + offset_y[kh*K+kw, oy, ox]
//       sample_x = ox + (kw - K/2) + offset_x[kh*K+kw, oy, ox]
//       sampled = bilinear_sample(input, sample_y, sample_x) * modulator[kh*K+kw, oy, ox]
//   Stack all K² sampled tensors along channel dim → [B, in_ch * K², H, W]
//   1×1 conv with weight reshaped to [out_ch, in_ch*K², 1, 1].
//
// Convention (matches torchvision.ops.deform_conv2d):
//   offset shape  : [B, 2*K*K, H, W]   (interleaved (dy, dx) per kernel pos)
//   modulator     : [B,   K*K, H, W]   (raw values; caller applies sigmoid if desired)
//   weight        : [out_ch, in_ch, K, K]
//   bias          : [out_ch] or undefined
//   stride=1, padding=K/2 (per BiRefNet's usage; we hardcode that case for v1).

#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

namespace foxburrow {

// Free function — what BiRefNet's DeformableConv2d wraps around.
torch::Tensor deform_conv2d_v2(
    const torch::Tensor& input,
    const torch::Tensor& offset,
    const torch::Tensor& modulator,
    const torch::Tensor& weight,
    const torch::Tensor& bias);

// BiRefNet's DeformableConv2d (offset_conv + modulator_conv + regular_conv).
struct DeformableConv2dImpl : torch::nn::Module {
    DeformableConv2dImpl(int in_channels, int out_channels,
                         int kernel_size, int padding, bool bias = false);
    torch::Tensor forward(const torch::Tensor& x);

    foxburrow::nn::Conv2d offset_conv{nullptr};      // in → 2*K*K, k=K, p=padding, bias=True
    foxburrow::nn::Conv2d modulator_conv{nullptr};   // in → 1*K*K, k=K, p=padding, bias=True
    foxburrow::nn::Conv2d regular_conv{nullptr};     // in → out,    k=K, p=padding, bias=`bias`

    int kernel_size_;
    int padding_;
};
TORCH_MODULE(DeformableConv2d);

}  // namespace foxburrow
