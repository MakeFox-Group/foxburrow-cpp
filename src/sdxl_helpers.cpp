#include "foxburrow/model.hpp"   // ModelSubkind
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

#include "foxburrow/fp8_quant.hpp"

#include "foxburrow/cost_model.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/stage_bus.hpp"        // set_stage_kind — the VAE decode reports VAE_DECODE_TILED at runtime
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/upscaler_kind.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vae_kind.hpp"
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
    // (on Meta too: the check makes there what it makes on the card -- a copy only of a picture not dense in any
    //  order -- and the flag is read on the card only)
    fp8::nan_flag_first(image, 0, nonfinite);
    if (!image.is_meta() && transfer_prepared_scalar<int>(nonfinite) != std::numeric_limits<int>::max())
        throw std::runtime_error("VAE decode produced nonfinite image values");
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
