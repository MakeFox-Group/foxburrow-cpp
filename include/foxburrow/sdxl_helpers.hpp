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

// Runs the committed VAE operation on the independently placed stage device.
// Tile geometry and batch come from its selected resource plan.
torch::Tensor sdxl_vae_decode_to_image(
    SDXLPipeline& mgr, const torch::Tensor& x_latent, int tile_overlap);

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

// Pixel [0,1] to latent mean, using the stage's committed VAE geometry.
torch::Tensor sdxl_vae_encode_to_latent(
    SDXLPipeline& mgr, const torch::Tensor& img01, torch::Dtype out_dtype,
    int tile_overlap, const std::set<ComponentKind>& keep_components);

}  // namespace foxburrow
