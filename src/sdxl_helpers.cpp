#include "foxburrow/sdxl_vae_execution.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header

#include <cmath>   // std::isnan in the uniform-output tripwire
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/sdxl_helpers.hpp"

#include "foxburrow/esrgan_common.hpp"
#include "foxburrow/fp8_quant.hpp"

#include "foxburrow/cost_model.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/stage_bus.hpp"        // set_stage_kind — the VAE decode reports VAE_DECODE_TILED at runtime
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/vae_tile_selector.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <limits>

namespace foxburrow {

// ---------------------------------------------------------------------------
// sdxl_vae_decode_to_image
//
// Carved verbatim out of sdxl_generate_impl's Stage 3 (former lines
// 1059–1213 of pipeline.cpp). Pure-tensor I/O — caller provides the
// latent + tile parameters + optional vae_aux_finder; we return the
// decoded image (still on mgr.device(), still in [-1, 1] float).
//
// Behaviors preserved from the inline version:
//   • Predict activation bytes BEFORE eviction so the cross-GPU
//     decision sees the actual free state on each candidate card.
//   • vae_aux_finder consulted with the operator-configured VAE file
//     pointer + prefix so VAECache residency checks match across
//     checkpoints (operator override = one file shared by all SDXL
//     checkpoints, so a sibling with that file loaded for ANOTHER
//     checkpoint still counts as a cache hit).
//   • Local path uses mgr.get_vae() (registered VAE token) so the
//     OOM-recovery loop's "active" set protects the VAE from
//     self-eviction.
//   • Aux path goes through global_vae_cache().get() with the same
//     file pointer so cross-checkpoint reuse works. Tile_batch is
//     forced to 1 for the aux path so the worst-case activation peak
//     stays well under the would-have-been-OOM-on-local case.
//     estimate converges per-tile-shape.
//   • Final transfer back to mgr.device() so callers see the image
//     locally regardless of where it was decoded.
// ---------------------------------------------------------------------------
torch::Tensor hop_via_pinned_host(const torch::Tensor& src, torch::Device dst) {
    if (!src.device().is_cuda() || !dst.is_cuda())
        return src.to(dst, /*non_blocking=*/false);
    if (src.device() == dst) return src;
    // Pinned host memory can be transiently exhausted (the staging ring +
    // big clip handoffs share it). That must degrade to the slower pageable
    // hop, not fail the stage.
    try {
        auto host = at::empty_strided(
            src.sizes(), src.strides(),
            src.options().device(torch::kCPU).pinned_memory(true));
        host.copy_(src, /*non_blocking=*/false);
        return host.to(dst, /*non_blocking=*/false);
    } catch (const std::exception& e) {
        spdlog::warn("cross-card hop: pinned staging alloc failed ({}) — "
                     "pageable host hop", e.what());
        auto host = src.to(torch::kCPU);
        return host.to(dst, /*non_blocking=*/false);
    }
}

torch::Tensor sdxl_vae_decode_tensor(AutoencoderKL& vae, const torch::Tensor& latent,
    int tile, int overlap, int batch) {
    auto z = latent.to(torch::kFloat32) / kSDXLScalingFactor;
    auto image = tiled_vae_decode(vae, z, tile, overlap, batch);
    auto nonfinite = torch::full({1}, std::numeric_limits<int>::max(), image.options().dtype(torch::kInt32));
    if (image.is_meta()) {
        // nan_flag_first normalizes its input and writes only the one flag.
        auto contiguous = image.contiguous();
    } else {
        fp8::nan_flag_first(image, 0, nonfinite);
        if (nonfinite.item<int>() != std::numeric_limits<int>::max())
            throw std::runtime_error("VAE decode produced nonfinite image values");
    }
    return image;
}

torch::Tensor sdxl_vae_encode_tensor(AutoencoderKL& vae, const torch::Tensor& image01,
    c10::ScalarType output_dtype, int tile, int overlap, int batch) {
    auto image = image01.mul(2.0f).sub(1.0f);
    auto mean = tiled_vae_encode_mean(vae, image, tile, overlap, batch);
    return (mean * kSDXLScalingFactor).to(output_dtype);
}

torch::Tensor sdxl_vae_decode_to_image(
    SDXLPipeline& mgr, const torch::Tensor& x_latent, int tile_overlap)
{
    const auto choice = selected_vae_tiles();
    const auto plan = StageResourcePlanScope::current();
    auto hold = mgr.ensure_vram_for_stage(plan->workspace_bytes(), {ComponentKind::VAE});
    auto vae = mgr.get_vae();
    report_active_stage(mgr.device(), PipelineStage::Decoding);
    const auto begin = std::chrono::steady_clock::now();
    auto image = sdxl_vae_decode_tensor(vae, x_latent, choice.tile_size, tile_overlap, choice.tile_batch);
    spdlog::info("VAE decode: {:.1f} ms tile={} batch={}",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(),
        choice.tile_size, choice.tile_batch);
    const bool tiled = choice.tile_size > 0 &&
        (choice.tile_size < x_latent.size(2) || choice.tile_size < x_latent.size(3));
    set_stage_kind(tiled ? StageKind::VAE_DECODE_TILED : StageKind::VAE_DECODE);
    return image;
}

// ---------------------------------------------------------------------------
// sdxl_esrgan_upscale
//
// Pixel-space RealESRGAN tile-batched upscale. Carved out of the
// hires-fix ESRGAN block (former lines 793–865 of pipeline.cpp).
// Responsibilities:
//   • Cross-device transfer of the RGB image to whatever card the
//     caller's UpscalerAuxFinder picked (aux_dev may be {} = local).
//   • Per-card activation budget from the managed physical ledger.
//   • Upscaler resolution via global_upscaler_cache().get_slot — slot
//     ownership keeps the RRDBNet weights warm across calls; tiling
//     rules come from the model's own properties.
//   • Returns the upscaled tensor on whichever device ran it. Caller
//     decides whether to transfer back or run the next stage (VAE
//     encode) on the same device (coordinated placement).
//
// What this helper deliberately does NOT do:
//   • Bicubic resize to the requested hires target (hr_height, hr_width)
//     — that lives with the caller because it depends on caller-level
//     parameters not visible here.
//   • The keep-UNet decision — the caller has the budget context.
//     Caller passes aux_dev already resolved so we don't risk picking
//     a different device than the one used in the eviction calc.
// ---------------------------------------------------------------------------
EsrganResult sdxl_esrgan_upscale(
    SDXLPipeline& mgr,
    const torch::Tensor& img01,
    const std::string& upscaler_name,
    int tile_batch,
    std::optional<torch::Device> aux_dev,
    [[maybe_unused]] const std::set<ComponentKind>& keep_components)
{
    // keep_components is part of the symmetric encode/decode helper API
    // contract; the upscale path doesn't currently need to consult it
    // because ESRGAN runs on its own card and the local components
    // aren't touched. Kept in the signature for callers that walk both
    // helpers via the same surface.
    const torch::Device device = mgr.device();
    const torch::Device esrgan_dev = aux_dev.value_or(device);
    const bool ran_remote = (esrgan_dev != device);

    torch::Tensor img01_for_esrgan = img01;
    if (ran_remote) {
        auto t_xfer = std::chrono::steady_clock::now();
        // Through pinned host, blocking (round-6 audit): this was the direct
        // arena-backed D2D the VAE aux path replaced after the fleet-wide
        // no-peer-access failure class, and its destination-stream sync
        // ordered nothing (ATen issues the copy on the SOURCE stream).
        img01_for_esrgan = hop_via_pinned_host(img01, esrgan_dev);
        auto ms_xfer = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_xfer).count();
        spdlog::info("hires-fix ESRGAN: handing off to {} (aux) — "
                     "image xfer {:.1f} ms ({:.1f} MiB)",
                     esrgan_dev.str(), ms_xfer,
                     (img01.numel() * img01.element_size()) / (1024.0 * 1024.0));
    }
    report_active_stage(esrgan_dev, PipelineStage::Upscaling);

    auto slot = global_upscaler_cache().get_slot(upscaler_name, esrgan_dev);
    auto& net = slot.net;

    // CONSERVATIVE budget — this in-pipeline ESRGAN forward runs with the
    // generation components (UNet/CLIP/VAE) still resident for the hires denoise
    // that follows, so the FIRST attempt is sized to avoid eviction (the forward
    // IS now backstopped by with_oom_recovery below, keeping the SDXL components).
    // The tile selector must size against what is
    // ACTUALLY free RIGHT NOW — the ledger's available_bytes (budget −
    // resident − reserved) — NOT the optimistic "if everything were evicted"
    // available_for_activations, and NOT a cudaMemGetInfo poll. Over-promising
    // here is what picked tile=1024 on a card with 11.7 GiB resident and
    // hard-OOM'd on a 534 MiB alloc.
    Gpu& esrgan_card = Gpus::instance().card(esrgan_dev.index());
    if (!esrgan_card.has_residency())
        throw std::logic_error("SDXL upscaling requires a managed GPU memory ledger");
    const std::size_t esrgan_budget = esrgan_card.available_bytes();
    const int up_tile_batch = std::max(1, tile_batch);
    // keep = the resident SDXL components on THIS card, so a backstop OOM evicts only
    // OTHER (stale) models and never the gen components this hires denoise still needs.
    // (esrgan_tiled_upscale adds the upscaler's own token.) SDXL reads its budget
    // directly and does NOT evict — that policy stays here, per-caller.
    std::unordered_set<TenantId> keep;
    if (esrgan_dev.is_cuda())
        for (const auto& e : esrgan_card.residency_snapshot())
            if (e.family == "sdxl") keep.insert(e.token);
    auto up_res = esrgan_tiled_upscale(
        esrgan_dev, (esrgan_dev.is_cuda() ? &esrgan_card : nullptr), slot, net,
        img01_for_esrgan, keep, esrgan_budget,
        /*tile_batch=*/up_tile_batch, /*tile_pad=*/10, /*channels_last=*/true);
    torch::Tensor up = up_res.img01;
    spdlog::info("hires-fix ESRGAN: dev={} engine=libtorch tile_size={} (scale={} budget={:.1f} MiB)",
                 esrgan_dev.str(), up_res.tile_size, net->scale_,
                 esrgan_budget / (1024.0 * 1024.0));
    spdlog::info("hires-fix ESRGAN: '{}' upscaled to [{}, {}] on {}",
                 upscaler_name, up.size(2), up.size(3), esrgan_dev.str());

    return EsrganResult{std::move(up), esrgan_dev, ran_remote};
}

// ---------------------------------------------------------------------------
// sdxl_bicubic_to_target
// ---------------------------------------------------------------------------
torch::Tensor sdxl_bicubic_to_target(
    const torch::Tensor& up,
    int target_h,
    int target_w)
{
    if (up.size(2) == target_h && up.size(3) == target_w) return up;
    namespace F = torch::nn::functional;
    return F::interpolate(up,
        F::InterpolateFuncOptions()
            .size(std::vector<int64_t>{int64_t(target_h), int64_t(target_w)})
            .mode(torch::kBicubic)
            .align_corners(false))
        .clamp(0.0f, 1.0f);
}

// ---------------------------------------------------------------------------
// sdxl_vae_encode_to_latent
//
// Carved out of the hires-fix encode step (former lines 909–965 of
// pipeline.cpp). The caller has already done the [0,1] → bicubic
// resize to the hires target; we do the [0,1] → [-1,1] flip + the
// tiled encode + the kSDXLScalingFactor scale.
// ---------------------------------------------------------------------------
torch::Tensor sdxl_vae_encode_to_latent(
    SDXLPipeline& mgr, const torch::Tensor& img01, torch::Dtype out_dtype,
    int tile_overlap, const std::set<ComponentKind>& keep_components)
{
    if (img01.device() != mgr.device())
        throw std::logic_error("VAE encode input has not reached its placed device");
    const auto choice = selected_vae_tiles();
    const auto plan = StageResourcePlanScope::current();
    auto hold = mgr.ensure_vram_for_stage(plan->workspace_bytes(), keep_components);
    auto vae = mgr.get_vae();
    report_active_stage(mgr.device(), PipelineStage::Encoding);
    return sdxl_vae_encode_tensor(vae, img01, out_dtype,
        choice.tile_size, tile_overlap, choice.tile_batch);
}

}  // namespace foxburrow
