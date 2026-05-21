#pragma once

// SDXL stage builder — fine-grained per-operator DAG.
//
// Every leaf op gets its own Stage. The scheduler places each
// independently based on per-card gates (allow_ops/allow_models), fit,
// and cost. Inter-stage data flows through the StageBus as torch::Tensor
// publications; scalars (seed, dims, schedule) live in the shared
// per-job context captured by each stage's closure.
//
// DAG shape (non-hires):
//   text_encode → unet_sample_base → vae_decode_final → finalize
// DAG shape (hires):
//   text_encode → unet_sample_base → vae_decode_base → esrgan →
//   vae_encode_hires → unet_sample_hires → vae_decode_final → finalize
//
// Stage outputs (slot index → published tensor):
//   text_encode:
//     0  context_batch  [2, S, 2048]
//     1  added_cond_base [2, 2816]
//     2  pooled_pos     [1, 1280]   (only consumed by hires path)
//     3  pooled_neg     [1, 1280]   (only consumed by hires path)
//     4  sigmas         [N+1]
//   unet_sample_base:
//     0  x_final        [1, 4, H, W]
//   vae_decode_base:
//     0  base_image_uint8 [H, W, 3]
//   esrgan:
//     0  upscaled_image_uint8 [Hu, Wu, 3]   (already bicubic-resized
//                                            to hr target)
//   vae_encode_hires:
//     0  x_hr_latent_unnoised [1, 4, H_hr, W_hr]
//   unet_sample_hires:
//     0  x_final_hires  [1, 4, H_hr, W_hr]
//   vae_decode_final:
//     0  final_image_uint8 [H_out, W_out, 3]

#include "foxburrow/pipeline.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/sdxl_pipeline.hpp"
#include "foxburrow/stage.hpp"

#include <memory>
#include <string>
#include <vector>

namespace foxburrow {

class Dispatcher;

// Per-job context shared across every stage of a single SDXL request.
// Captured by-shared_ptr in each stage's `run` closure so all stages
// see a consistent snapshot of resolved parameters (seed, sampler,
// bundle, LoRAs, ...).
struct SDXLOpJobCtx {
    GenerateRequest    req;
    std::string        job_id;
    std::string        checkpoint_label;
    Dispatcher*        dispatcher = nullptr;
    // Pre-resolved seed (the request's seed if >=0, else a fresh one).
    int64_t            seed = 0;

    // ──────────────────────────────────────────────────────────────
    // Regional prompting state — populated by the text_encode stage
    // and consumed by unet_sample_base / unet_sample_hires.
    //
    // Regional state can't ride the StageBus (which only carries
    // tensors keyed by slot index) without bloating slot count past
    // what's reasonable; jctx is a natural place since it's already
    // captured by every stage's run closure. The DAG happens-before
    // ordering (text_encode completes before unet_sample starts)
    // makes the mutation safe.
    //
    // Tensors are produced on the text_encode worker's device.
    // unet_sample stages must .to(device, dtype) them on consumption
    // (they may be on a sibling card).
    //
    // Mutually exclusive: at most one of `attn` / `latent` is true.
    // ──────────────────────────────────────────────────────────────
    bool regional_attn_active   = false;
    bool regional_latent_active = false;
    RegionalPromptResult rp_parsed;

    // Per-region CLIP-L+G concatenated [1, 77*chunks, 2048] cond
    // sequences, chunk-aligned to a common count across all entries.
    std::vector<torch::Tensor> region_seq_pos;

    // Per-region negative sequences when has_per_region_neg is true.
    // Empty when negatives are shared (use shared_neg_seq instead).
    std::vector<torch::Tensor> region_seq_neg;

    // Shared negative sequence [1, 77*chunks, 2048] — populated when
    // !has_per_region_neg. Already padded to the common chunk count.
    torch::Tensor shared_neg_seq;

    // Per-region pooled embeddings [1, 1280]. Re-used at base AND
    // hires to rebuild added_cond at the target resolution. Cond side.
    std::vector<torch::Tensor> region_pooled_pos;

    // Per-region pooled embeddings for the negative side, when
    // per-region neg is active. Empty when negatives are shared.
    std::vector<torch::Tensor> region_pooled_neg;

    // Shared negative pooled [1, 1280] — populated when
    // !has_per_region_neg. Used as the uncond pooled in all regions.
    torch::Tensor shared_pooled_neg;

    // ADDBASE state. Populated when rp_parsed.base_prompt is non-empty
    // (i.e. the user's prompt contained the ADDBASE keyword). The base
    // prompt is encoded once and runs as ONE extra UNet pass per step;
    // its denoised output gets blended into every region's composite
    // at `regional_base_ratio` (default 0.2, sourced from req).
    //
    // Defined() check on base_seq is the "is there a base prompt"
    // gate. Empty means no ADDBASE → skip the extra UNet pass.
    torch::Tensor base_seq;       // [1, 77*chunks, 2048] in dtype
    torch::Tensor base_pooled;    // [1, 1280] in dtype (CLIP-G last-chunk)

    // ──────────────────────────────────────────────────────────────
    // Inpainting state — populated by unet_sample_base when req has
    // a non-empty init_mask, consumed by vae_decode_final for the
    // paste-back step. All in fp32 on CPU for the paste-back side
    // (small images, simple ops); the device tensors live only inside
    // unet_sample_base.
    // ──────────────────────────────────────────────────────────────
    bool inpaint_active = false;
    // Original full-resolution image (HWC uint8 RGB on CPU) — preserved
    // before any inpaint crop. Used to composite the decoded crop back
    // into. Empty when !inpaint_active.
    torch::Tensor inpaint_original_hwc_u8;
    // Crop region in original-image coordinates, when inpaint_full_res
    // is active and the mask is non-empty. (x1, y1, x2, y2). When
    // inpaint_full_res is off (or the mask was empty), this stays
    // (0, 0, 0, 0) and we don't crop.
    int inpaint_crop_x1 = 0, inpaint_crop_y1 = 0;
    int inpaint_crop_x2 = 0, inpaint_crop_y2 = 0;
    bool inpaint_did_crop = false;
    // Mask-for-overlay at the ORIGINAL image's resolution, single
    // channel uint8. White = repaint (where we'll paste the decoded
    // result), black = keep original. Forge uses clip(mask*2, 0, 255)
    // for this so the transition is slightly sharper than the latent
    // mask. Empty when !inpaint_active.
    torch::Tensor inpaint_mask_for_overlay_u8;

    // ──────────────────────────────────────────────────────────────
    // Soft inpainting state — populated when req.soft_inpainting is
    // true. The ADAPTIVE paste-back mask (Forge apply_adaptive_masks)
    // needs latent_orig, latent_processed, and the latent-resolution
    // nmask. latent_processed = the post-sample latent (= x_final
    // already passed to do_vae_decode_final). The other two we stash
    // here from do_unet_sample_base.
    //
    // Cached float settings duplicate the request's so the decode
    // stage doesn't need to re-resolve them (req is also captured but
    // this keeps the access path local).
    // ──────────────────────────────────────────────────────────────
    bool          soft_inpaint_enabled                = false;
    torch::Tensor soft_inpaint_latent_orig;           // [1, 4, H_lat, W_lat] fp32 CPU
    torch::Tensor soft_inpaint_nmask_latent_u8;       // [H_lat, W_lat] uint8 CPU (255 = repaint)
    float         soft_mask_blend_scale               = 0.5f;
    float         soft_composite_mask_influence       = 0.0f;
    float         soft_composite_difference_threshold = 0.5f;
    float         soft_composite_difference_contrast  = 2.0f;
};

// Build the per-op DAG for an SDXL Generate request. The ctx is heap-
// allocated and shared across every stage's run closure.
StageGraph build_sdxl_op_stage_graph(std::shared_ptr<SDXLOpJobCtx> ctx);

}  // namespace foxburrow
