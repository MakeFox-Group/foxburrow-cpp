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
#include "foxburrow/plan_access.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace foxburrow::row_streaming {

using plan::Dim;

// Rows per strip for a tensor `rows` tall: a sixteenth of it (at least 8 rows),
// rounded up to an even count. Even strips keep every strip of a 2x upsample's
// output on whole source rows, so a plan's middle strips are one formula; a strip
// longer than the tensor is the whole tensor (plan_chunks' last piece).
inline Dim strip_rows(const Dim& rows) {
    return plan::align_up(plan::max(plan::max(plan::ceildiv(rows, Dim(16)), plan::min(Dim(8), rows)), Dim(1)), 2);
}

// One strip: rows [r0, r1), and whether it is the tensor's first or last (a
// read of rows: whether r0 is the tensor's top row and r1 its bottom edge).
struct Strip {
    Dim r0, r1;
    bool first = true, last = true;
};

// For each strip of `rows` rows, `body(strip)`: a plan repeat named `name`
// (fb::plan_chunks), whose body writes only into tensors made before it (or
// by its first strip).
template <typename Body>
void for_strips(const std::string& name, const Dim& rows, Body&& body) {
    fb::plan_chunks(name, rows, strip_rows(rows), [&](const fb::Chunk& piece) {
        body(Strip{piece.start, piece.start + piece.length, piece.first, piece.last});
    }, fb::RepeatPasses::InPlace);
}

// Per-(sample, group) mean and reciprocal standard deviation of `x` over the
// WHOLE tensor, as GroupNorm computes them (biased variance).
struct GroupStats {
    torch::Tensor mean;   // [B, G, 1, 1, 1]
    torch::Tensor rstd;   // [B, G, 1, 1, 1]
};

// GroupNorm's statistics of a [B, C, H, W] fp32 tensor that `rows(strip)`
// hands over strip by strip (rows [r0, r1)), so the tensor need never be held
// whole. One pass, through operators with Meta kernels (at::var_mean has
// none): each strip, made fp64 once, gives its deviations from a per-group
// shift (the first strip's mean, near the true one, so the subtraction below
// cancels nothing), summed, and squared and summed -- all in fp64, every op on
// one dtype (an op asked to mix or change dtypes copies inside its kernel,
// where the plan's Meta trace never sees it: 9.6 (c5)). Only strip-sized
// temporaries.
template <typename Rows>
GroupStats group_stats(const Dim& B, const Dim& C, const Dim& H, const Dim& W, const nn::GroupNormImpl& norm,
                       Rows&& rows) {
    const Dim G = norm.num_groups_;
    const auto per_group = plan::floordiv(C, G);
    torch::Tensor shift, sum, squares;
    for_strips("row_stats", H, [&](const Strip& s) {
        const torch::Tensor strip = rows(s);
        if (strip.scalar_type() != at::kFloat)
            throw std::logic_error("row_streaming::group_stats: fp32 activations only");
        // (a view: it only splits the channels, so a strip of a held tensor is not copied)
        auto grouped = fb::reshape(strip, {B, G, per_group, s.r1 - s.r0, W});
        // (fp64 from the start, made here: a reduction asked for another dtype than its input's copies the whole
        //  input inside its kernel -- ATen make_reduction's self.to(in_dtype), an allocation the Meta trace never
        //  makes, twice a strip before, which put the plan's walk out of step (9.6 (c5)) -- one copy here, the
        //  deviations taken in fp64; a new tensor, so the in-place ops below never touch the caller's strip)
        auto deviation = grouped.to(at::kDouble);
        if (!shift.defined()) {
            shift = deviation.mean({2, 3, 4}, /*keepdim=*/true);
            sum = fb::zeros({B, G}, deviation.options());
            squares = fb::zeros({B, G}, deviation.options());
        }
        deviation.sub_(shift);
        sum.add_(deviation.sum({2, 3, 4}, /*keepdim=*/false));
        squares.add_(deviation.square_().sum({2, 3, 4}, /*keepdim=*/false));
    });
    // (a value, not a size: no guard)
    const double count = (per_group * H * W).scalar().as_double();
    auto offset = sum.div_(count);                        // E[x - shift]
    auto variance = squares.div_(count).sub_(offset.square()).clamp_min_(0.0);
    auto mean = fb::view(offset.add_(fb::view(shift, {B, G})).to(at::kFloat), {B, G, 1, 1, 1});
    return {mean, fb::view(variance.add_(norm.eps_).rsqrt_().to(at::kFloat), {B, G, 1, 1, 1})};
}

// The same of a tensor held whole.
inline GroupStats group_stats(const torch::Tensor& x, const nn::GroupNormImpl& norm) {
    return group_stats(fb::dim(x, 0), fb::dim(x, 1), fb::dim(x, 2), fb::dim(x, 3), norm,
                       [&](const Strip& s) { return fb::narrow(x, 2, s.r0, s.r1 - s.r0); });
}

// `rows` (a strip of the tensor `stats` were taken from) normalised with those
// statistics, with the norm's affine, then SiLU when `silu`. A new tensor of
// the strip's size and dtype.
inline torch::Tensor group_norm_rows(const torch::Tensor& rows, const nn::GroupNormImpl& norm,
                                     const GroupStats& stats, bool silu) {
    // (an at-output norm LoRA changes the affine: none exists on a VAE, and a
    // streamed norm that ignored one would be silently wrong)
    if (!norm.loras.empty()) throw std::logic_error("row_streaming::group_norm_rows: norm LoRAs are not streamed");
    const auto shape = fb::shape(rows);
    const Dim G = norm.num_groups_;
    auto y = fb::view(fb::reshape(rows, {shape[0], G, plan::floordiv(shape[1], G), shape[2], shape[3]})
                          .sub(stats.mean).mul_(stats.rstd), shape);
    if (norm.affine_) y.mul_(norm.weight.view({1, -1, 1, 1})).add_(norm.bias.view({1, -1, 1, 1}));
    if (silu) at::silu_(y);
    return y;
}

// Output rows [s.r0, s.r1) of a stride-1 convolution padded by `halo` on each
// side (3x3 -> 1, 1x1 -> 0) over a tensor `rows` tall, whose input rows
// `input(read)` returns (a Strip: its first and last are the strip's, the
// tensor's edges): the convolution runs on the strip's rows and `halo` more on
// each side that is not the tensor's own edge (a strip that is not the first
// starts a whole piece, at least two rows, in; one that is not the last ends
// at least a row before the bottom), and its zero padding stands in for the
// rows past the picture's edge only.
template <typename Input>
torch::Tensor conv_rows(nn::Conv2dImpl& conv, const Dim& rows, const Strip& s, std::int64_t halo, Input&& input) {
    if (halo < 0 || halo > 1) throw std::logic_error("row_streaming::conv_rows: a halo of 0 or 1 rows");
    const auto a = s.first ? Dim(0) : s.r0 - Dim(halo);
    const auto b = s.last ? rows : s.r1 + Dim(halo);
    return fb::narrow(conv.forward(input(Strip{a, b, s.first, s.last})), 2, s.r0 - a, s.r1 - s.r0);
}

}  // namespace foxburrow::row_streaming
