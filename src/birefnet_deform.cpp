#include "foxburrow/birefnet_deform.hpp"

#include <stdexcept>

namespace foxburrow {

torch::Tensor deform_conv2d_v2(const torch::Tensor& input,
                               const torch::Tensor& offset,
                               const torch::Tensor& modulator,
                               const torch::Tensor& weight,
                               const torch::Tensor& bias)
{
    if (input.dim() != 4) throw std::invalid_argument("deform_conv2d_v2: input must be 4-D");
    if (weight.dim() != 4) throw std::invalid_argument("deform_conv2d_v2: weight must be 4-D");

    const int64_t B  = input.size(0);
    const int64_t C  = input.size(1);
    const int64_t H  = input.size(2);
    const int64_t W  = input.size(3);
    const int64_t K  = weight.size(2);
    if (weight.size(3) != K) {
        throw std::invalid_argument("deform_conv2d_v2: only square kernels supported");
    }
    const int64_t K_sq = K * K;
    if (offset.size(1) != 2 * K_sq) {
        throw std::invalid_argument("deform_conv2d_v2: offset channels != 2*K*K");
    }
    if (modulator.size(1) != K_sq) {
        throw std::invalid_argument("deform_conv2d_v2: modulator channels != K*K");
    }

    auto dev   = input.device();
    auto dtype = input.dtype();

    // Build base pixel-coordinate grid [1, H, W] in input dtype.
    auto base_y = torch::arange(H, torch::TensorOptions().dtype(dtype).device(dev))
                      .view({1, H, 1}).expand({B, H, W});
    auto base_x = torch::arange(W, torch::TensorOptions().dtype(dtype).device(dev))
                      .view({1, 1, W}).expand({B, H, W});

    // For grid_sample with align_corners=true, pixel coord p maps to normalized
    // coord (2p / (size - 1)) - 1. Match torchvision's deform_conv2d default
    // (interpolation = bilinear, no clamping).
    const double inv_h = 2.0 / std::max<int64_t>(1, H - 1);
    const double inv_w = 2.0 / std::max<int64_t>(1, W - 1);

    std::vector<torch::Tensor> samples;
    samples.reserve(static_cast<size_t>(K_sq));

    const int64_t pad = (K - 1) / 2;   // matches the BiRefNet usage padding=K/2

    for (int64_t kh = 0; kh < K; ++kh) {
        for (int64_t kw = 0; kw < K; ++kw) {
            const int64_t idx = kh * K + kw;
            // Channel ordering: (dy_0, dx_0, dy_1, dx_1, ...) per torchvision.
            auto off_y = offset.select(1, 2 * idx + 0);   // [B, H, W]
            auto off_x = offset.select(1, 2 * idx + 1);

            auto sy = base_y + off_y + static_cast<double>(kh - pad);
            auto sx = base_x + off_x + static_cast<double>(kw - pad);

            auto ny = sy * inv_h - 1.0;   // normalize to [-1, 1] for grid_sample
            auto nx = sx * inv_w - 1.0;

            // grid_sample expects [B, H, W, 2] with (x, y) order.
            auto grid = torch::stack({nx, ny}, /*dim=*/-1);

            const auto sample_input = input.contiguous();
            const auto sample_grid = grid.contiguous();
            auto sampled = input.is_meta()
                ? at::empty({B, C, H, W}, input.options())
                : torch::nn::functional::grid_sample(
                sample_input, sample_grid,
                torch::nn::functional::GridSampleFuncOptions()
                    .mode(torch::kBilinear)
                    .padding_mode(torch::kZeros)
                    .align_corners(true)
            );   // [B, C, H, W]

            auto mod = modulator.select(1, idx).unsqueeze(1);  // [B, 1, H, W]
            samples.push_back(sampled * mod);
        }
    }

    // `samples` is K² entries, each [B, C, H, W]. Cat along channel gives
    // [B, K²*C, H, W] laid out as (k, c) — i.e. channel index = k*C + c.
    auto stacked = torch::cat(samples, /*dim=*/1);
    // Match that layout to the weight: weight is [out_ch, C, K, K] which
    // flattens to (in_ch, kh, kw) order. Permute to (kh, kw, in_ch) so the
    // flat index lines up with (k, c) used in `stacked` above.
    auto w = weight.permute({0, 2, 3, 1})
                   .contiguous()
                   .view({weight.size(0), K_sq * C, 1, 1});

    if (bias.defined()) {
        return torch::conv2d(stacked, w, bias);
    }
    return torch::conv2d(stacked, w);
}

// ---------- DeformableConv2d module ----------

DeformableConv2dImpl::DeformableConv2dImpl(int in_channels, int out_channels,
                                            int kernel_size, int padding, bool bias)
    : kernel_size_(kernel_size), padding_(padding)
{
    offset_conv = register_module("offset_conv",
        foxburrow::nn::Conv2d(in_channels, 2 * kernel_size * kernel_size,
                              kernel_size, /*stride=*/1, padding,
                              /*dilation=*/1, /*groups=*/1, /*bias=*/true));
    modulator_conv = register_module("modulator_conv",
        foxburrow::nn::Conv2d(in_channels, 1 * kernel_size * kernel_size,
                              kernel_size, /*stride=*/1, padding,
                              /*dilation=*/1, /*groups=*/1, /*bias=*/true));
    regular_conv = register_module("regular_conv",
        foxburrow::nn::Conv2d(in_channels, out_channels,
                              kernel_size, /*stride=*/1, padding,
                              /*dilation=*/1, /*groups=*/1, /*bias=*/bias));
}

torch::Tensor DeformableConv2dImpl::forward(const torch::Tensor& x) {
    auto offset = offset_conv->forward(x);
    // BiRefNet's modulator is 2 * sigmoid (see DeformableConv2d.forward in
    // birefnet.py L1284). torchvision's deform_conv2d expects a raw mask
    // tensor and multiplies it in, so we apply the 2*sigmoid here.
    auto modulator = torch::sigmoid(modulator_conv->forward(x)).mul_(2.0f);
    return deform_conv2d_v2(x, offset, modulator,
                            regular_conv->weight, regular_conv->bias);
}

}  // namespace foxburrow
