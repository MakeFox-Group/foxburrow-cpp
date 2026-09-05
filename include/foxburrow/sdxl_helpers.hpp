#pragma once

// SDXL pipeline helpers — callable building blocks extracted from
// sdxl_generate_impl. Each one is a self-contained unit that the
// stage-DAG builders compose into a job graph. Also used directly by
// the legacy worker_loop path so we don't fork the implementation.
//
// Migration order from monolithic sdxl_generate_impl into stages:
//   1. sdxl_vae_decode_to_image   ← DONE
//   2. sdxl_esrgan_upscale         ← DONE (pixel-space, takes RGB returns RGB)
//   2b. sdxl_bicubic_to_target     ← DONE (post-esrgan resize)
//   3. sdxl_vae_encode_to_latent   ← DONE (inverse of decode)
//   4. text-encode                 ← SKIPPED (see NOTE near declaration —
//                                    cheap + regional-tangled, lives inline)
//   5. init-latent                 ← skipped same reason: it's one randn
//                                    call + img2img encode (which reuses
//                                    sdxl_vae_encode_to_latent)
//   6. sdxl_run_base_sample        ← NEXT (UNet base sampling loop, the
//                                    heavy stage that benefits most from
//                                    cross-GPU placement)
//   7. sdxl_run_hires_sample       ← UNet hires-resolution sampling loop
//
// After all are extracted, sdxl_generate_impl shrinks to a thin
// composition that the legacy path uses for batching support; the
// stage builder composes them differently for cross-GPU parallelism.

#include "foxburrow/sdxl_component_owner.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/sdxl_pipeline.hpp"

#include <torch/torch.h>

#include <optional>
#include <set>
#include <string>

namespace foxburrow {

// Decode an SDXL latent into a pixel image. Handles the full
// cross-GPU handoff path (VAEAuxFinder consulted to potentially run
// metering. Returns the decoded image as a [1, 3, H_pix, W_pix] float
// tensor on `mgr.device()` in the [-1, 1] range (caller does
// 2σ+1 → [0,1] → uint8 conversion).
//
// Inputs:
//   mgr            — owns the device, VAE component, and registry
//   x_latent       — [1, 4, H_lat, W_lat] in mgr.inference_dtype()
//                    BEFORE scaling factor division (caller may have
//                    divided already; we re-divide to fp32 internally)
//   tile_size      — latent-side tile width/height (typical 64).
//                    0 reuses the historical 64 default.
//   tile_overlap   — pixel-side overlap for seam-free reconstruction.
//   tile_batch     — number of tiles to fuse per VAE forward. Higher =
//                    faster but bigger activation peak.
//   vae_aux_finder — optional placement callback. nullptr → always local.
torch::Tensor sdxl_vae_decode_to_image(
    SDXLPipeline& mgr,
    const torch::Tensor& x_latent,
    int tile_size,
    int tile_overlap,
    int tile_batch,
    const VAEAuxFinder& vae_aux_finder);

// ESRGAN pixel-space upscale. Picks the best card for the work
// (x2plus-pinned aux if available, else local), transfers the image
// if needed, runs RealESRGAN tiled, returns the upscaled tensor on
// the device that ran it. Caller uses `device` to choose where to
// run the subsequent VAE encode (coordinated placement keeps the
// big image off PCIe).
//
// Inputs:
//   mgr           — owns the originating device + activation budget
//   img01         — [1, 3, H, W] float in [0, 1] on mgr.device()
//   upscaler_name — stem (e.g. "RealESRGAN_x2plus"); empty/"latent"
//                   is rejected (caller filters that case)
//   tile_batch    — number of tiles per RRDBNet forward; ≤0 → 1
//   aux_dev       — placement hint from the upscaler_aux_finder, or
//                   nullopt to keep local. Caller is expected to
//                   have called the finder already so the keep-UNet
//                   eviction decision can use the same answer.
//   keep_components — components that must NOT be evicted during the
//                     local-path budget calculation (typically UNet+VAE)
struct EsrganResult {
    torch::Tensor img_upscaled;     // [1, 3, H_up, W_up] float [0,1]
    torch::Device device;           // where img_upscaled lives
    bool          ran_remote;       // true iff device != mgr.device()
};
EsrganResult sdxl_esrgan_upscale(
    SDXLPipeline& mgr,
    const torch::Tensor& img01,
    const std::string& upscaler_name,
    int tile_batch,
    std::optional<torch::Device> aux_dev,
    const std::set<ComponentKind>& keep_components);

// Bicubic resize an [0,1] RGB tensor (possibly on an aux GPU) to the
// final hires target. Pure-tensor op, kept as a tiny helper just so
// the caller doesn't need to drag torch::nn::functional into stage
// land. Returns the tensor on the same device as the input.
//
// `up` is assumed to already be clamped to [0,1]; output is reclamped
// since interpolate can overshoot under bicubic.
torch::Tensor sdxl_bicubic_to_target(
    const torch::Tensor& up,
    int target_h,
    int target_w);

// SDXL VAE encode (pixel → latent mean × kSDXLScalingFactor). Handles
// the dual local/aux path used by hires-fix:
//   • If encode_dev == mgr.device(): use registered VAE (mgr.get_vae())
//     with full eviction support (ensure_vram_for_stage on the
//     activation bytes, with keep_components preserved).
//   • Else: load the VAE on encode_dev via global_vae_cache().get()
//     (so cross-checkpoint reuse works the same way decode does), run
//     the encode there, then leave the latent on encode_dev. Caller
//     decides whether to transfer it back (latents are tiny).
//
// Inputs:
//   mgr             — owns the originating device, VAE token, registry
//   img01           — [1, 3, H, W] in [0, 1] on encode_dev (already
//                     transferred by caller after esrgan/resize). The
//                     [-1, 1] conversion happens inside this helper.
//   encode_dev      — where to actually run the encode. Caller picks
//                     based on ESRGAN placement (coordinated to keep
//                     the big image off PCIe).
//   tile_size       — pixel-side tile dimension; 0 → no tiling.
//   tile_overlap    — overlap in pixels for seam-free reconstruction.
//   tile_batch      — number of tiles per VAE forward; ≤0 → 1.
//   keep_components — components NOT to evict on the local path.
//                     Ignored when encode_dev != mgr.device().
//
// Returns:
//   z_scaled — [1, 4, H/8, W/8] in inference dtype, multiplied by
//              kSDXLScalingFactor (caller's contract). Lives on
//              `encode_dev` so caller can transfer back if needed.
torch::Tensor sdxl_vae_encode_to_latent(
    SDXLPipeline& mgr,
    const torch::Tensor& img01,
    torch::Device encode_dev,
    torch::Dtype out_dtype,
    int tile_size,
    int tile_overlap,
    int tile_batch,
    const std::set<ComponentKind>& keep_components);

// Cross-card tensor move through PINNED HOST — the 29bb366 shape. ATen's
// direct cross-device copy needs peer access; the VMM arena maps granules
// for the OWNING device only and the fleet has zero P2P between every pair,
// so a direct D2D of arena-backed memory fails (the 257-failure maltose
// class). Both hops BLOCKING: a D2D rides the SOURCE's stream, so a
// destination-side sync orders nothing. Degrades to a pageable hop when
// pinned host memory is transiently exhausted. Non-CUDA endpoints take a
// plain blocking to(). Shared by the VAE aux decode, the ESRGAN aux upscale
// and the hires latent's return trip (round-6 audit: the latter two were
// still direct D2D).
torch::Tensor hop_via_pinned_host(const torch::Tensor& src, torch::Device dst);

// NOTE on text-encode: deliberately NOT extracted as a helper. Text
// encoding is ~100 ms total (pos+neg) and is deeply entangled with
// regional-prompter state, so a clean cut would require restructuring
// the regional control flow. For the stage-DAG decomposition,
// text-encode lives inside the "prep" / "base_sample" stage's setup
// — it's cheap enough that running it on the same card as the heavy
// UNet sample doesn't cost us anything measurable. If a future
// refactor of regional state makes a clean extraction practical, we
// can split it out then.

}  // namespace foxburrow
