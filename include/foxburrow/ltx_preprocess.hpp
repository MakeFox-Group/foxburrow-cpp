#pragma once

// LTXVPreprocess — the H.264 round-trip LTX-2.3 applies to a guide image.
//
// Reference: comfy_extras/nodes_lt.py, preprocess()/encode_single_frame(). The
// official single-stage distilled workflow runs the init image through
// LTXVPreprocess at crf 18 before it reaches LTXVImgToVideo*, so the frame the
// model is conditioned on has been compressed and decompressed.
//
// This is real conditioning, not a formality: LTX is trained on frames that came
// out of a video codec, so a pristine PNG is out of distribution. The model then
// has to reconcile a perfectly clean first frame with the codec-like statistics
// of everything it generates after it.
//
// The encoder must be libx264 (encoder output is not standardised, so only
// libx264 reproduces the reference's exact compressed frame) at crf 18, preset
// veryfast. The decoder can be anything conformant -- H.264 decoding IS
// normative, so openh264 returns the same pixels ffmpeg's decoder would.
//
// Built only when x264 and openh264 are both present; otherwise this is a no-op
// that warns once, so the tree still builds on a box without them.

#include <torch/torch.h>

namespace foxburrow {

// True when the codec libraries were available at build time.
bool ltx_preprocess_available();

// [H,W,3] u8 -> [H,W,3] u8, round-tripped through H.264 at `crf`.
// crf <= 0 returns the input untouched (the reference's `if crf == 0` path).
torch::Tensor ltx_preprocess(const torch::Tensor& hwc_u8, int crf = 18);

}  // namespace foxburrow
