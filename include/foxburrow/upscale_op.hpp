#pragma once

// run_upscale: the standalone upscale's run (the async /jobs/upscale runner's UpscaleStage): upscale_picture
// (esrgan_common.hpp) on the prepared [1,3,H,W] float32 [0,1] picture, then the PNG. UpscaleStage's plan traces the
// same body with unit_picture_upscale_io's settings.

#include "foxburrow/config.hpp"
#include "foxburrow/job.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

// Execute the committed GPU alternative on a prepared [1,3,H,W] float32 picture in [0,1]: the PNG of the result.
std::vector<std::uint8_t> run_upscale(const UpscaleParams& params, torch::Device device, const torch::Tensor& image01);

}  // namespace foxburrow
