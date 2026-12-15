#pragma once

// Row-strip ("streamed") execution of convolutional VAE layers.
//
// A tiled VAE runs each tile through the whole network on its own, so every
// GroupNorm normalises with that tile's statistics and the middle block's
// attention sees only the tile: each tile comes out in a slightly different
// tone, and the blend between tiles shows as lines and boxes (MOSS enhance,
// 2026-12-15). Streaming runs the network LAYER BY LAYER over the whole
// picture instead, each convolution in horizontal strips that read a halo of
// rows above and below, and each GroupNorm with the statistics of the whole
// tensor. The result is the untiled network's, up to rounding, while only the
// layer's own inputs and outputs are alive: two full activations in a plain
// resnet, three where a shortcut changes the channels (no normalised copy, no
// activation copy, no im2col of the full tensor). A layer's input can also be
// produced strip by strip and never held (the FLUX.2 decoder's upsample feeding
// a resnet that changes the channels): at 2048 x 2048 in fp32 its decoder then
// peaks near 6 GiB, its encoder near 5 GiB.
//
// The helpers work on fp32 [B, C, H, W] tensors on CUDA or Meta (a metadata
// replay prices them like any other operator sequence).

#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <stdexcept>
#include <cstdint>
#include <utility>

namespace foxburrow::row_streaming {

// Rows per strip for a tensor `rows` tall: a sixteenth of it (at least 8 rows,
// never more than all of it), so a strip's temporaries stay a small fraction
// of the full activations whatever the picture's size.
inline int64_t strip_rows(int64_t rows) {
    return std::clamp<int64_t>((rows + 15) / 16, std::min<int64_t>(8, rows), std::max<int64_t>(rows, 1));
}

// Per-(sample, group) mean and reciprocal standard deviation of `x` over the
// WHOLE tensor, as GroupNorm computes them (biased variance).
struct GroupStats {
    torch::Tensor mean;   // [B, G, 1, 1, 1]
    torch::Tensor rstd;   // [B, G, 1, 1, 1]
};

// For each strip [r0, r1) of `rows` rows, `body(r0, r1)`.
template <typename Body>
void for_strips(int64_t rows, Body&& body);

// GroupNorm's statistics of a [B, C, H, W] fp32 tensor that `rows(a, b)`
// hands over strip by strip (rows [a, b)), so the tensor need never be held
// whole. One pass, through operators with Meta kernels (at::var_mean has
// none): each strip's deviations from a per-group shift (the first strip's
// mean, near the true one, so the subtraction below cancels nothing) are
// summed, and squared and summed, in fp64. Only strip-sized temporaries.
template <typename Rows>
GroupStats group_stats(int64_t B, int64_t C, int64_t H, int64_t W, const nn::GroupNormImpl& norm, Rows&& rows) {
    const auto G = norm.num_groups_;
    torch::Tensor shift, sum, squares;
    for_strips(H, [&](int64_t r0, int64_t r1) {
        const torch::Tensor strip = rows(r0, r1);
        if (strip.scalar_type() != at::kFloat)
            throw std::logic_error("row_streaming::group_stats: fp32 activations only");
        // (a view: it only splits the channels, so a strip of a held tensor is not copied)
        auto grouped = strip.reshape({B, G, C / G, r1 - r0, W});
        if (!shift.defined()) {
            shift = grouped.mean({2, 3, 4}, /*keepdim=*/true);
            sum = torch::zeros({B, G}, strip.options().dtype(at::kDouble));
            squares = torch::zeros({B, G}, strip.options().dtype(at::kDouble));
        }
        auto deviation = grouped.sub(shift);
        sum.add_(deviation.sum({2, 3, 4}, /*keepdim=*/false, at::kDouble));
        squares.add_(deviation.square_().sum({2, 3, 4}, /*keepdim=*/false, at::kDouble));
    });
    const double count = static_cast<double>(C / G) * static_cast<double>(H) * static_cast<double>(W);
    auto offset = sum.div_(count);                        // E[x - shift]
    auto variance = squares.div_(count).sub_(offset.square()).clamp_min_(0.0);
    auto mean = offset.to(at::kFloat).view({B, G, 1, 1, 1}).add_(shift.view({B, G, 1, 1, 1}));
    return {mean, variance.add_(norm.eps_).rsqrt_().to(at::kFloat).view({B, G, 1, 1, 1})};
}

// The same of a tensor held whole.
inline GroupStats group_stats(const torch::Tensor& x, const nn::GroupNormImpl& norm) {
    return group_stats(x.size(0), x.size(1), x.size(2), x.size(3), norm,
                       [&](int64_t a, int64_t b) { return x.narrow(2, a, b - a); });
}

// `rows` (a strip of the tensor `stats` were taken from) normalised with those
// statistics, with the norm's affine, then SiLU when `silu`. A new tensor of
// the strip's size and dtype.
inline torch::Tensor group_norm_rows(const torch::Tensor& rows, const nn::GroupNormImpl& norm,
                                     const GroupStats& stats, bool silu) {
    // (an at-output norm LoRA changes the affine: none exists on a VAE, and a
    // streamed norm that ignored one would be silently wrong)
    if (!norm.loras.empty()) throw std::logic_error("row_streaming::group_norm_rows: norm LoRAs are not streamed");
    const auto B = rows.size(0), C = rows.size(1), h = rows.size(2), w = rows.size(3);
    const auto G = norm.num_groups_;
    auto y = rows.reshape({B, G, C / G, h, w}).sub(stats.mean).mul_(stats.rstd).view({B, C, h, w});
    if (norm.affine_) y.mul_(norm.weight.view({1, C, 1, 1})).add_(norm.bias.view({1, C, 1, 1}));
    if (silu) at::silu_(y);
    return y;
}

// Output rows [r0, r1) of a stride-1 convolution padded by `halo` on each side
// (3x3 → 1, 1x1 → 0), whose input rows [a, b) `input(a, b)` returns: the
// convolution runs on rows [r0-halo, r1+halo) clamped to the tensor, and its
// own zero padding stands in for the rows past the picture's edge only.
template <typename Input>
torch::Tensor conv_rows(nn::Conv2dImpl& conv, int64_t rows, int64_t r0, int64_t r1, int64_t halo,
                        Input&& input) {
    const auto a = std::max<int64_t>(0, r0 - halo);
    const auto b = std::min<int64_t>(rows, r1 + halo);
    return conv.forward(input(a, b)).narrow(2, r0 - a, r1 - r0);
}

template <typename Body>
void for_strips(int64_t rows, Body&& body) {
    const auto step = strip_rows(rows);
    for (int64_t r0 = 0; r0 < rows; r0 += step) body(r0, std::min(rows, r0 + step));
}

}  // namespace foxburrow::row_streaming
