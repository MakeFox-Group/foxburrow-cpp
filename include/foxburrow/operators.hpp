#pragma once

// Operator catalog — the leaf functions the stage scheduler routes.
//
// Each operator is a free function with explicit (model, input, output)
// signature. NO reliance on a specific ComponentManager or
// SDXLPipeline — operators take model handles + tensors directly so
// the scheduler can run them on any card whose VRAMRegistry resolved
// the needed handle.
//
// The DAG builder in phase 6 composes these into job graphs; the
// placement engine in phase 5 picks the card per op based on residency
// + fit + cost.
//
// The operator tag (config.hpp `known_op_tags()`) is what users name
// in foxburrow.ini's allow_ops/deny_ops — keep these two lists in
// lockstep when adding ops.

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vram_registry.hpp"

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <functional>
#include <optional>
#include <string>

namespace foxburrow {

// ===========================================================================
// Text encode ops
// ===========================================================================

// op_clip_l_encode — CLIP-L text → sequence embedding.
// Returns concatenated chunk encodings: [1, 77*num_chunks, 768] in fp16/bf16
// (matches clip_l module dtype). The companion clip_g_encode returns
// (sequence [1, 77*N, 1280], pooled [1, 1280]).
struct EncodedSideL {
    torch::Tensor sequence;    // [1, S, 768]
    int           num_chunks = 0;
};

EncodedSideL op_clip_l_encode(
    CLIPLEncoder& clip_l,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype);

struct EncodedSideG {
    torch::Tensor sequence;    // [1, S, 1280]
    torch::Tensor pooled;      // [1, 1280]
    int           num_chunks = 0;
};

EncodedSideG op_clip_g_encode(
    CLIPGEncoder& clip_g,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype);

// Concatenate CLIP-L + CLIP-G chunk-aligned sequences into the SDXL
// 2048-d combined embedding. Caller is responsible for chunk-count
// alignment (pad shorter side with empty-chunk encodes via the per-
// side encode operators above). Returns [1, S, 2048].
torch::Tensor op_concat_sdxl_conds(const EncodedSideL& l,
                                    const EncodedSideG& g,
                                    torch::Dtype out_dtype);

// ===========================================================================
// UNet sample op
// ===========================================================================

// op_unet_sample — the heaviest operator. Runs a denoising loop given:
//   • An initial latent (txt2img: scaled noise at sigma_max; img2img:
//     init_latent + scaled noise at sigma_start; hires: vae_encode of
//     upscaled image + scaled noise at sigma_start)
//   • A sigma schedule
//   • Combined [uncond, cond] context + added_cond batches for CFG
//   • A model handle (UNet*) and its VRAMRegistry token (for OOM recovery)
//
// Mutates the provided UNetCache* in place across steps (caller passes
// a fresh cache for each sample call; DeepCache state from a base
// sample isn't valid for a follow-up hires sample at different latent
// resolution).
//
// Regional state is optional — pass nullptr for the simple path. Both
// regional_latent and attn_state are mutually exclusive; populate at
// most one.
struct RegionalLatentParams {
    std::vector<torch::Tensor> context_batches;     // per-region [uncond, cond]
    std::vector<torch::Tensor> added_cond_batches;
    torch::Tensor              masks_lazy;           // [N, 1, H, W] — built on first call
    // The regions are needed for mask construction.
    const RegionalPromptResult* rp_parsed = nullptr;

    // ADDBASE: when base_context is defined, the denoise loop runs ONE
    // extra UNet pass per step using the base prompt's conditioning,
    // and blends its x_denoised into every region's composite at
    // `base_ratio`. Skipped (no extra cost) when base_context is empty.
    //
    // Math:
    //   composite_total = (1 - base_ratio) * Σ x_den_region_i × mask_i
    //                   + base_ratio       * x_den_base
    // (Σ mask_i = 1 everywhere thanks to build_region_masks
    // normalization, so the base term doesn't need re-masking.)
    torch::Tensor base_context;        // [2, S, 2048] (uncond, base) — empty when no ADDBASE
    torch::Tensor base_added_cond;     // [2, 2816]    (uncond, base)
    float         base_ratio = 0.0f;   // [0, 1]; 0 = base disabled even if defined()
};

// Inpaint mask-blend hook applied AFTER each step's x_0 prediction (the
// CFG denoiser output), matching Forge's `sd_samplers_cfg_denoiser.py`
// per-step blend. With this set, the denoiser returns a blended
// prediction so the next sampler step moves toward `init_latent` in the
// unmasked region.
//
// Both `init_latent` and `nmask` MUST be on the same device/dtype as the
// sampler's x and broadcastable to [N, 4, H, W]. nmask = 1 means
// "repaint" (use the model's prediction), 0 means "keep" (use init).
// When `soft` is true, the binary blend is replaced by the
// magnitude-preserving latent_blend formula from the Forge
// soft-inpainting extension; the per-step modified mask is
//   pow(nmask, sigma^power * scale).
struct MaskBlendCtx {
    torch::Tensor init_latent;            // [1, 4, H, W] in sampler dtype/device
    torch::Tensor nmask;                  // [1, 4, H, W] — same dtype/device; mask=1-nmask
    // Soft inpainting
    bool          soft                  = false;
    float         power                 = 1.0f;   // mask_blend_power
    float         scale                 = 0.5f;   // mask_blend_scale
    float         detail_preservation   = 4.0f;   // inpaint_detail_preservation
};

torch::Tensor op_unet_sample(
    SDXLUNet& unet,
    VRAMRegistry& registry,
    VRAMRegistry::Token unet_token,
    const DDPMSchedule& schedule,
    const torch::Tensor& x_init,            // [1, 4, H, W] in inference dtype
    const torch::Tensor& sigmas,            // [N+1] in fp32
    const torch::Tensor& context_batch,     // [2, S, 2048] in dtype
    torch::Tensor&       added_cond_batch_mutable,   // [2, 2816] — captured by closure
    Sampler sampler,
    bool   v_pred,
    float  cfg_scale,
    UNetCache* deepcache,
    // Regional (optional)
    RegionalLatentParams* regional_latent = nullptr,
    RegionalAttnState*    attn_state      = nullptr,
    // Inpaint per-step mask blend (optional)
    const MaskBlendCtx*   mask_blend      = nullptr,
    // Progress
    std::function<void(int step, int total)> progress_cb = {},
    // Per-job CUDA generator for stochastic samplers (euler_a, dpmpp_*_sde,
    // dpmpp_2s_a, etc.). nullptr = use global default generator. Pass a
    // per-call generator when multiple jobs may run concurrently on
    // different devices, since torch::manual_seed reseeds ALL devices'
    // generators globally and concurrent jobs would clobber each other.
    at::Generator* generator = nullptr);

// ===========================================================================
// VAE ops — facades around the existing leaf helpers in sdxl_helpers.
//
// op_vae_encode / op_vae_decode here are the standalone, model-handle
// versions (no ComponentManager). The legacy mgr-based versions stay
// for back-compat with code that hasn't migrated.
// ===========================================================================

// Decode a single SDXL latent → image. Tiled VAE decode; the caller
// computes tile params upstream and predicts activation bytes for
// placement. Output is [1, 3, H_pix, W_pix] float in [-1, 1] on the
// VAE's device.
torch::Tensor op_vae_decode(
    AutoencoderKL& vae,
    const torch::Tensor& x_latent_scaled,   // already × kSDXLScalingFactor (will be divided here)
    int tile_size,
    int tile_overlap,
    int tile_batch);

// Encode an image (in [-1, 1], any dims) → latent (× kSDXLScalingFactor,
// in out_dtype). Tiled. Output is [1, 4, H/8, W/8] on the VAE's device.
torch::Tensor op_vae_encode(
    AutoencoderKL& vae,
    const torch::Tensor& img_pm1,
    torch::Dtype out_dtype,
    int tile_size,
    int tile_overlap,
    int tile_batch);

// ===========================================================================
// Pixel-space ops
// ===========================================================================

// op_esrgan — RealESRGAN tile-batched upscale. The slot holds the
// upscaler model + per-slot mutex (multiple jobs can't share the same
// loaded net — RRDBNet has internal scratch).
torch::Tensor op_esrgan(
    UpscalerSlot& slot,
    const torch::Tensor& img01,
    int tile_batch,
    std::size_t budget_bytes);

// op_bicubic — pure resize, no model dependency. Stays a thin wrapper
// around F::interpolate so the scheduler can route it anywhere.
torch::Tensor op_bicubic(const torch::Tensor& img01,
                          int target_h, int target_w);

// Single-shot job ops (tag / bgremove / vlm_caption) dispatch through
// their own paths today — TaggerCache + tagger-dispatch loop owns the
// tag flow, and BG/VLM paths run as their own single-stage jobs.
// There was a forward-declared op_tag stub here that nothing called;
// removed to avoid dead code. If/when the tag flow gets folded into
// the SDXL stage-DAG it can be added back as a real implementation.

}  // namespace foxburrow
