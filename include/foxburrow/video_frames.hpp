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

#include <torch/torch.h>

#include <cstdint>
#include <stdexcept>

namespace foxburrow {

// frames: [T, 3, H, W], contiguous. Returns [T, 3, out_height, out_width] over
// the same storage (frames itself when the size is already that, or when
// either target is 0). The caller must not read `frames` afterwards.
inline torch::Tensor crop_frames_in_place(const torch::Tensor& frames, int64_t out_height, int64_t out_width) {
    if (frames.dim() != 4) throw std::logic_error("crop_frames_in_place: expected [T, C, H, W]");
    const auto count = frames.size(0), channels = frames.size(1), h = frames.size(2), w = frames.size(3);
    if (out_height <= 0 || out_width <= 0 || (out_height == h && out_width == w)) return frames;
    if (out_height > h || out_width > w)
        throw std::logic_error("crop_frames_in_place: the target is larger than the frames");
    if (!frames.is_contiguous()) throw std::logic_error("crop_frames_in_place: frames must be contiguous");
    const auto top = (h - out_height) / 2, left = (w - out_width) / 2;
    const auto kept = channels * out_height * out_width;
    auto flat = frames.view({-1});
    // Front to back: frame t lands in [t*kept, (t+1)*kept), which ends at or
    // before frame t+1's own data begins, and frame t's kept region is copied
    // out before its place is written.
    for (int64_t t = 0; t < count; ++t) {
        const auto piece = frames[t].narrow(1, top, out_height).narrow(2, left, out_width).clone();
        flat.narrow(0, t * kept, kept).copy_(piece.view({-1}));
    }
    return flat.narrow(0, 0, count * kept).view({count, channels, out_height, out_width});
}

}  // namespace foxburrow
