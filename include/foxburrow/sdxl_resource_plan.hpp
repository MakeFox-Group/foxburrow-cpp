#pragma once

#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/sdxl_pipeline.hpp"

namespace foxburrow {
struct PreparedSdxlWeights;
struct PreparedSdxlPrompts;
struct GenerateParams;
enum class SdxlConvolutionOperation { Denoise, Decode, Encode };

// Queries every convolution geometry in the selected SDXL operation from the
// prepared weight shapes. A tiled plan passes its actual tile dimensions and
// batch, rather than the full output canvas. Retains the selected native plans.
void plan_sdxl_convolutions(StageResourcePlan& plan, const PreparedSdxlWeights& weights,
                           const Gpu& card, SdxlConvolutionOperation operation,
                           int image_width, int image_height, int batch);
}

namespace foxburrow {
// Simulates the same VAE forward and tile ownership using shape-only values.
// Weight storage, operator outputs, retained residuals, normalization scratch,
// blend canvases and selected library algorithms all have explicit owners.
std::vector<StageResourcePlan> sdxl_vae_resource_plans(
    const PreparedSdxlWeights& prepared, const Gpu& card,
    const std::vector<ContentKey>& components, int width, int height,
    bool encode, int overlap, int max_tile_batch, int requested_tile,
    const GenerateParams& request, bool source_prepared_pixels = false);
std::vector<StageResourcePlan> sdxl_text_resource_plans(const PreparedSdxlWeights& prepared,
    const PreparedSdxlPrompts& prompts, const Gpu& card, const std::vector<ContentKey>& components);

torch::Tensor sdxl_denoise_metadata_forward(const PreparedSdxlWeights& prepared,
    GenerateParams request, const SDXLPipeline::EncodedPrompts& conditioning,
    SDXLUNet& unet, bool hires, int width, int height, const torch::Tensor& input, const ClipBPE& tokenizer);
std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer);

}
