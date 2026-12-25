#pragma once

// Decoded video frames cut to the size the request asked for.
//
// A video is sampled on the model's grid (multiples of 32 or 64) and a size
// off it -- 854x480, 1280x720, 1920x1080 -- is the next grid size up with the
// surplus cut away about the centre. The decoded clip is the largest tensor of
// its stage (2.9 GiB for ten seconds at 1920x1088), so the cut is made IN
// PLACE: each frame's kept region is moved to the front of the same storage
// and the result is a view of it. A plain narrow().contiguous() would hold a
// second clip for the length of the copy, and at 1920x1080 that second clip
// is what no longer fit a 32 GiB card.

#include "foxburrow/plan_access.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <stdexcept>

namespace foxburrow {

// frames: [T, 3, H, W], contiguous. Returns [T, 3, out_height, out_width] over
// the same storage (frames itself when either target is 0). The caller must not
// read `frames` afterwards. The sizes are Dims (a plan's trace: the decode's; T
// is its key's constant), the frames one repeat (each frame's piece is made and
// freed alike). A size already on the grid is moved too, each frame onto
// itself: whether the asked size equals the grid's is a guard between two
// symbols, and a cut that only removes the grid's surplus never decides (§5.2a,
// E20's rule for pads; E60: the early return split the decode's variants).
// For the same reason a frame's kept region is GATHERED (index_select of its
// rows, then its columns) from the whole frame, never read through a cropped
// view: a view's layout flags (contiguous, dense) follow whether the cut
// removes columns, and S9 guards every operator input's flags (E60's second
// reading: the guard "at rule aten::clone" that a narrowed piece made). The
// whole frame [C, h, w] of a contiguous clip has every flag provable at every
// size (h and w are symbols, never 1: S3), so S9 records no guard for it.
inline torch::Tensor crop_frames_in_place(const torch::Tensor& frames, const plan::Dim& out_height,
                                          const plan::Dim& out_width) {
    if (fb::rank(frames) != 4) throw std::logic_error("crop_frames_in_place: expected [T, C, H, W]");
    const auto count = fb::raw_size(frames, 0);
    const auto channels = fb::dim(frames, 1), h = fb::dim(frames, 2), w = fb::dim(frames, 3);
    if (out_height <= 0 || out_width <= 0) return frames;
    if (out_height > h || out_width > w)
        throw std::logic_error("crop_frames_in_place: the target is larger than the frames");
    if (!fb::is_contiguous(frames)) throw std::logic_error("crop_frames_in_place: frames must be contiguous");
    const auto top = plan::floordiv(h - out_height, 2), left = plan::floordiv(w - out_width, 2);
    const auto kept = channels * out_height * out_width;
    auto flat = fb::view(frames, {fb::numel(frames)});
    const auto index = frames.options().dtype(at::kLong);
    const auto rows = fb::arange(top, top + out_height, index), columns = fb::arange(left, left + out_width, index);
    // Front to back: frame t lands in [t*kept, (t+1)*kept), which ends at or
    // before frame t+1's own data begins, and frame t's kept region is copied
    // out before its place is written (index_select always allocates, so the
    // piece never shares the clip's storage).
    fb::plan_repeat("crop_frames", count, [&](std::int64_t t) {
        const auto piece = frames.select(0, t).index_select(1, rows).index_select(2, columns);
        fb::narrow(flat, 0, kept * t, kept).copy_(fb::view(piece, {kept}));
    }, fb::RepeatPasses::InPlace);
    return fb::view(fb::narrow(flat, 0, 0, kept * count), {count, channels, out_height, out_width});
}

}  // namespace foxburrow
