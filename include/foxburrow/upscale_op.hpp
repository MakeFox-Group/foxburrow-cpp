#pragma once

// run_upscale — pure helper that performs a single image upscale on the
// given device, returning the encoded PNG plus per-stage timing + engine
// metadata. Used by:
//   - POST /upscale         (legacy sync endpoint)
//   - POST /jobs/upscale    (async job runner)
//   - The hires-fix path in the SDXL pipeline calls into rrdbnet_tiled_forward
//     directly with its already-on-device tensor, so it does NOT route through
//     here. This helper owns the byte → tensor → byte boundary.

#include "foxburrow/config.hpp"
#include "foxburrow/job.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct UpscaleResult {
    std::vector<std::uint8_t> png;
    long forward_ms     = 0;
    long decode_ms      = 0;
    long encode_ms      = 0;
    int  input_w        = 0;
    int  input_h        = 0;
    int  output_w       = 0;
    int  output_h       = 0;
    int  model_scale    = 0;
    int  tile_size      = 0;
    int  tile_batch     = 0;
    bool channels_last  = false;
    bool used_trt       = false;
    std::string engine_kind = "libtorch";
    std::string resolved_upscaler;  // empty input → resolved to actual name
};

// Run a complete upscale on `device`. `gpu` and `defaults` provide the per-card
// tile_batch + capability gates. Throws std::runtime_error on bad input
// (empty body, no RGB channels) or model-not-found.
UpscaleResult run_upscale(const UpscaleParams& params,
                          torch::Device device,
                          const GpuConfig& gpu,
                          const DefaultsConfig& defaults);

}  // namespace foxburrow
