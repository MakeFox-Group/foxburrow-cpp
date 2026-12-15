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
// tensor. The result is the untiled network's, up to rounding, while only
// about two full activations of the current level are alive at once (no
// layer's whole-picture temporaries: no normalised copy, no activation copy,
// no im2col of the full tensor).
//
// The helpers work on [B, C, H, W] tensors on CUDA, the CPU or Meta (a
// metadata replay prices them like any other operator sequence).

#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <algorithm>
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
// WHOLE tensor, as GroupNorm computes them (biased variance, in fp32).
struct GroupStats {
    torch::Tensor mean;   // [B, G, 1, 1, 1]
    torch::Tensor rstd;   // [B, G, 1, 1, 1]
};

inline GroupStats group_stats(const torch::Tensor& x, const nn::GroupNormImpl& norm) {
    const auto B = x.size(0);
    const auto G = norm.num_groups_;
    const auto grouped = x.reshape({B, G, -1});
    const auto computed = grouped.scalar_type() == at::kFloat || grouped.scalar_type() == at::kDouble
        ? grouped : grouped.to(at::kFloat);
    auto [var, mean] = at::var_mean(computed, {2}, /*correction=*/0, /*keepdim=*/false);
    return {mean.view({B, G, 1, 1, 1}), var.add_(norm.eps_).rsqrt_().view({B, G, 1, 1, 1})};
}

// `rows` (a strip of the tensor `stats` were taken from) normalised with those
// statistics, with the norm's affine, then SiLU when `silu`. A new tensor of
// the strip's size and dtype.
inline torch::Tensor group_norm_rows(const torch::Tensor& rows, const nn::GroupNormImpl& norm,
                                     const GroupStats& stats, bool silu) {
    const auto B = rows.size(0), C = rows.size(1), h = rows.size(2), w = rows.size(3);
    const auto G = norm.num_groups_;
    auto y = rows.reshape({B, G, C / G, h, w}).sub(stats.mean.to(rows.scalar_type()))
                 .mul_(stats.rstd.to(rows.scalar_type())).view({B, C, h, w});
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

// For each strip [r0, r1) of `rows` rows, `body(r0, r1)`.
template <typename Body>
void for_strips(int64_t rows, Body&& body) {
    const auto step = strip_rows(rows);
    for (int64_t r0 = 0; r0 < rows; r0 += step) body(r0, std::min(rows, r0 + step));
}

}  // namespace foxburrow::row_streaming
