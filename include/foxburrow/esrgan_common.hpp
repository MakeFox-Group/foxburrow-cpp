#pragma once

#include "foxburrow/plan_dim.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/upscaler_kind.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <utility>

namespace foxburrow {

class Gpu;

// How a picture enters and leaves an upscale stage. In: HostRgb (a host uint8 HWC picture: SDXL hires), Unit
// ([1,3,H,W] float32 in [0,1] on the card: the standalone upscale), Signed ([1,3,H,W] in [-1,1] on the card: Anima
// and MOSS hires). Out: Bytes ([1,3,H,W] uint8 on the card: SDXL hires, the standalone upscale) or Signed, both
// NCHW-contiguous whatever layout the net ran in (E47: one layout at the handoff, one plan key per consumer shape).
enum class PictureEncoding : std::uint8_t { HostRgb = 0, Unit = 1, Signed = 2, Bytes = 3 };

struct UpscaleIo {
    PictureEncoding input = PictureEncoding::Unit;
    PictureEncoding output = PictureEncoding::Bytes;
    // The RRDB's dtype: HostRgb is converted to it; Unit and Signed are float32.
    c10::ScalarType compute_dtype = c10::kFloat;
    // (height, width) the net's output is resized to (bicubic, clamped), or none: settle_upscale_target.
    std::optional<std::pair<plan::Dim, plan::Dim>> target;
    int tile_pad = 10;
    bool channels_last = false;
};

// The upscales' settings, one definition each for the run and its plan: a host picture in and bytes out in the
// pipeline's dtype, channels-last (SDXL hires); a [-1,1] picture in and out in float32 (Anima and MOSS hires); a
// [0,1] float32 picture in and bytes out (the standalone upscale). `target_*`: the picture's final size.
UpscaleIo host_picture_upscale_io(c10::ScalarType dtype, int target_width, int target_height);
UpscaleIo signed_picture_upscale_io(int target_width, int target_height);
UpscaleIo unit_picture_upscale_io(int tile_pad, bool channels_last);

// Drops io's target when the net's output (scale x the picture) is that size already: one rule for the run and
// its plan's key (the plan resizes, and keys the resize, only when the run will).
void settle_upscale_target(UpscaleIo& io, std::int64_t height, std::int64_t width, int scale);

// The run's card copy, for the non-finite check: a corrupt copy is retired (under the caller's own pin, released
// first: CardResidency::forget declines while pins > 0) so the retry reloads it. Absent in a plan's trace.
struct UpscaleRunCopy {
    const UpscalerSlot& slot;
    Gpu& card;
    TenancyPins* self_pin = nullptr;
};

// THE upscale body of every upscale stage, and its plan's trace (meta tensors, `run` absent): the input
// conversion (pixel_encoding.hpp), the tiled RRDB forward clamped to [0,1], its non-finite check (a JobFailure
// OutputNonFinite), the resize to io.target, the output conversion. `tiling`: the run's planned_tiling, or the
// plan's candidate.
torch::Tensor upscale_picture(RRDBNet& net, const torch::Tensor& picture, torch::Device device,
                              const UpscaleIo& io, const RrdbnetTiledOptions& tiling,
                              const std::optional<UpscaleRunCopy>& run);

// The standalone upscale's picture ([0,1] float32 on its execution device): checked by its run before the upscaler
// is loaded and by upscale_picture, one rule.
void require_unit_picture(const torch::Tensor& picture, torch::Device device);

// The run: upscale_picture on the stage's card copy, its target settled against the picture and the net, its
// tiling the committed stage plan's (an upscale runs only under its plan). `self_pin`: the caller's own pin on
// the copy, if it holds one.
torch::Tensor run_upscale_picture(const UpscalerSlot& slot, const torch::Tensor& picture, torch::Device device,
                                  UpscaleIo io, TenancyPins* self_pin = nullptr);

}  // namespace foxburrow
