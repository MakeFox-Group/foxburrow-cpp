#include "foxburrow/plan_access.hpp"
#include "foxburrow/sdxl_vae_execution.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header

#include <cmath>   // std::isnan in the uniform-output tripwire
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/sdxl_helpers.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/block_prefetcher.hpp"
#include <c10/util/ScopeExit.h>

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

torch::Tensor sdxl_vae_decode_tensor(AutoencoderKL& vae, const torch::Tensor& latent,
    int tile, int overlap, int batch) {
    const auto device = vae->stream_host ? vae->execution_device : latent.device();
    SharedModuleGuard guard(vae->mutation_mu, device, vae->stream_host
        ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    const auto cleanup = c10::make_scope_exit([&] {
        if (vae->stream_host) vae->stream_session.reset();
        else if (device.is_cuda()) record_module_stream(*vae, device);
    });
    if (vae->stream_host) vae->begin_stream_session(false, device);
    auto z = latent.to(torch::kFloat32) / kSDXLScalingFactor;
    auto image = tiled_vae_decode(vae, z, tile, overlap, batch);
    auto nonfinite = torch::full({1}, std::numeric_limits<int>::max(), image.options().dtype(torch::kInt32));
    if (image.is_meta()) {
        // nan_flag_first normalizes its input and writes only the one flag.
        auto contiguous = image.contiguous();
    } else {
        fp8::nan_flag_first(image, 0, nonfinite);
        if (transfer_prepared_scalar<int>(nonfinite) != std::numeric_limits<int>::max())
            throw std::runtime_error("VAE decode produced nonfinite image values");
    }
    return image;
}

torch::Tensor sdxl_vae_encode_tensor(AutoencoderKL& vae, const torch::Tensor& image01,
    c10::ScalarType output_dtype, int tile, int overlap, int batch) {
    const auto device = vae->stream_host ? vae->execution_device : image01.device();
    SharedModuleGuard guard(vae->mutation_mu, device, vae->stream_host
        ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    const auto cleanup = c10::make_scope_exit([&] {
        if (vae->stream_host) vae->stream_session.reset();
        else if (device.is_cuda()) record_module_stream(*vae, device);
    });
    if (vae->stream_host) vae->begin_stream_session(true, device);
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
        (choice.tile_size < fb::raw_size(x_latent, 2) || choice.tile_size < fb::raw_size(x_latent, 3));
    set_stage_kind(tiled ? StageKind::VAE_DECODE_TILED : StageKind::VAE_DECODE);
    return image;
}

torch::Tensor sdxl_esrgan_upscale(
    SDXLPipeline& mgr,
    const torch::Tensor& img01,
    const std::string& upscaler_name,
    int tile_batch)
{
    const auto esrgan_dev = mgr.device();
    if (img01.device() != esrgan_dev)
        throw std::logic_error("SDXL upscale input was not transferred to its placed stage device");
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
        img01, keep, esrgan_budget,
        /*tile_batch=*/up_tile_batch, /*tile_pad=*/10, /*channels_last=*/true);
    torch::Tensor up = up_res.img01;
    spdlog::info("hires-fix ESRGAN: dev={} engine=libtorch tile_size={} (scale={} budget={:.1f} MiB)",
                 esrgan_dev.str(), up_res.tile_size, net->scale_,
                 esrgan_budget / (1024.0 * 1024.0));
    spdlog::info("hires-fix ESRGAN: '{}' upscaled to [{}, {}] on {}",
                 upscaler_name, fb::raw_size(up, 2), fb::raw_size(up, 3), esrgan_dev.str());

    return up;
}

// ---------------------------------------------------------------------------
// sdxl_bicubic_to_target
// ---------------------------------------------------------------------------
torch::Tensor sdxl_bicubic_to_target(
    const torch::Tensor& up,
    int target_h,
    int target_w)
{
    if (fb::dim(up, 2) == target_h && fb::dim(up, 3) == target_w) return up;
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
