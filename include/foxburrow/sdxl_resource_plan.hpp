#pragma once

#include "foxburrow/stage_resource_plan.hpp"

namespace foxburrow {
struct PreparedSdxlWeights;
enum class SdxlConvolutionOperation { Denoise, Decode, Encode };

// Queries every convolution geometry in the selected SDXL operation from the
// prepared weight shapes. A tiled plan passes its actual tile dimensions and
// batch, rather than the full output canvas. Retains the selected native plans.
void plan_sdxl_convolutions(StageResourcePlan& plan, const PreparedSdxlWeights& weights,
                           const Gpu& card, SdxlConvolutionOperation operation,
                           int image_width, int image_height, int batch);
}
