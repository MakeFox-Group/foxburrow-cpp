#pragma once

#include "foxburrow/plan_dim.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/unet.hpp"   // (SDXLUNet, held by value below)

namespace foxburrow {
struct PreparedSdxlWeights;
struct PreparedSdxlPrompts;
struct GenerateParams;
// The UNet's Meta model for a plan (denoise and training alike): its layout's hash, its resident bytes and first
// upload set in `plan` (the resident loader's channels-last repack is in sdxl_unet_plan_card_weights' load measure).
struct SdxlUnetPlanModel {
    SDXLUNet model;
    std::uint64_t layout_hash = 0;
};
SDXLUNet sdxl_unet_shape(const PreparedSdxlWeights& prepared);
SdxlUnetPlanModel sdxl_unet_plan_model(const PreparedSdxlWeights& prepared, StageResourcePlan& plan);
// The weights made as the loader leaves them on `card`, outside the stage's trace: fp8 expanded to dense on a card
// without fp8 tensor cores (resident and transient bytes declared in `plan`) and, `resident`, every convolution
// packed channels-last as the resident loader's finish packs it.
void sdxl_unet_plan_card_weights(SDXLUNet& model, const PreparedSdxlWeights& prepared, const Gpu& card,
                                 StageResourcePlan& plan, bool resident);
struct SdxlVaeTransferBytes {
    std::size_t resident_upload = 0;
    std::size_t streamed_forward = 0;
};
// Describe transfers from the same normalized module topology used by the
// executable VAE plan. Source files may carry tensors that the runtime module
// does not load, so their raw storage size is not an execution declaration.
SdxlVaeTransferBytes sdxl_vae_transfer_bytes(
    const PreparedSdxlWeights& prepared, bool encode);
// Replays the actual VAE and its tiled wrapper on metadata tensors, retaining
// the selected native algorithms and exact workspace-pool allocation sequence.
// `repeat`: an encode the caller runs once per pass of a loop of that name (fb::plan_repeat: the training latent
// cache's images) -- traced, its input with it, as that loop's one pass, which every run pass walks (the run's loop
// fb::RepeatPasses::Independent: nothing carried from pass to pass).
std::vector<StageResourcePlan> sdxl_vae_resource_plans(
    const PreparedSdxlWeights& prepared, const Gpu& card,
    const std::vector<ContentKey>& components, int width, int height,
    bool encode, int overlap, int max_tile_batch, int requested_tile,
    const GenerateParams& request, bool source_prepared_pixels = false,
    const torch::Tensor& latent = {}, int published_slot = -1, const std::string& repeat = {});
std::vector<StageResourcePlan> sdxl_text_resource_plans(const PreparedSdxlWeights& prepared,
    const PreparedSdxlPrompts& prompts, const Gpu& card, const std::vector<ContentKey>& components);

torch::Tensor sdxl_denoise_metadata_forward(const PreparedSdxlWeights& prepared,
    GenerateParams request, const SDXLPipeline::EncodedPrompts& conditioning,
    SDXLUNet& unet, bool hires, int width, int height, const torch::Tensor& input,
    const ClipBPE& tokenizer, const plan::Shape& latent_hw);
// The lightest denoise requests (no source, mask, variation, regional, scheduled or composable prompt): the
// ones a card's picture ceiling is measured from (sdxl_request_pixel_ceiling). Every request is templated.
bool sdxl_denoise_is_plain(const GenerateParams& request);
std::vector<StageResourcePlan> sdxl_denoise_resource_plans(
    const PreparedSdxlWeights& prepared, const SDXLPipeline::EncodedPrompts& conditioning,
    const GenerateParams& request, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer);
// An SDXL denoise cohort's plans (SdxlDenoiseComposite): its own key, the cohort's structure only (the UNet, the
// resolved prediction and zSNR, the pass's schedule, its width and padded chunk count, the canvas as symbols;
// never a member's prompt, seed or guidance), its trace the fused run itself on Meta
// (SDXLPipeline::generate_batch_no_decode). Resident only; none under the INI's always-stream.
struct SdxlCohortMember {
    const GenerateParams* request = nullptr;
    const SDXLPipeline::EncodedPrompts* conditioning = nullptr;
};
std::vector<StageResourcePlan> sdxl_cohort_resource_plans(const PreparedSdxlWeights& prepared,
    const std::vector<SdxlCohortMember>& members, const Gpu& card, bool hires, int width, int height,
    const std::vector<torch::Tensor>& inputs, const ClipBPE& tokenizer);

// Asks for the card's exact SDXL picture ceiling (pixel_ceiling.hpp) with the
// weights and prompts a denoise stage's plan build has in hand. Taken up only
// for the lightest denoise: one text chunk a prompt, no regions, no LoRA at
// the output, no source image.
void sdxl_request_pixel_ceiling(std::shared_ptr<const PreparedSdxlWeights> prepared,
    const SDXLPipeline::EncodedPrompts& conditioning, const GenerateParams& request,
    const Gpu& card, const std::string& commitment, const ClipBPE& tokenizer);

}
