#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/residency.hpp"
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header
#include "foxburrow/upscale_op.hpp"

#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/http_server.hpp"    // max_output_edge_limit_value()
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <unordered_set>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <span>
#include <stdexcept>

namespace foxburrow {

UpscaleResult run_upscale(const UpscaleParams& params, torch::Device device,
                          const torch::Tensor& img01) {
    if (!img01.defined() || img01.dim() != 4 || img01.size(0) != 1 ||
        img01.size(1) != 3 || img01.device() != device || img01.scalar_type() != torch::kFloat32)
        throw std::invalid_argument("upscale requires its prepared RGB float image on the execution device");
    UpscaleResult out;
    out.channels_last = params.channels_last;
    out.resolved_upscaler = params.upscaler_name;
    out.input_h = static_cast<int>(img01.size(2));
    out.input_w = static_cast<int>(img01.size(3));
    int eff_tile_batch = 1;

    // ---- Pick model + engine ---------------------------------------------
    auto slot = global_upscaler_cache().get_slot(out.resolved_upscaler, device);
    auto& net = slot.net;
    out.model_scale = net->scale_;

    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("upscale execution requires a committed stage plan");
    TenancyPins aux_resv;
    if (slot.registry_token != kNoTenant) {
        aux_resv.adopt(device.index(), slot.registry_token);
        if (!aux_resv.holds(slot.registry_token))
            throw std::runtime_error("upscaler copy lost before execution ownership");
    }
    const int tile_size = plan->tile_width;
    eff_tile_batch = plan->tile_batch;
    out.tile_size = tile_size;
    out.tile_batch = eff_tile_batch;

    // ---- Forward ----------------------------------------------------------
    const auto t2 = std::chrono::steady_clock::now();
    // NO in-op OOM recovery (esrgan_common.cpp has no catch; an earlier comment here
    // claimed a drain/evict/retry wrapper): an OOM propagates to the runner's ladder.
    // tile_size is already resolved above, so pass it as the override rather than
    // re-picking.
    auto up_res = esrgan_tiled_upscale(
        device, (device.is_cuda() ? &Gpus::instance().card(device.index()) : nullptr), slot, net,
        img01, /*keep=*/{}, /*budget=*/0,
        eff_tile_batch, params.tile_pad, params.channels_last,
        /*tile_size_override=*/tile_size, /*self_pin=*/&aux_resv);
    torch::Tensor up = up_res.img01;
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard guard(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    const auto t3 = std::chrono::steady_clock::now();
    out.forward_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();

    out.output_h = static_cast<int>(up.size(2));
    out.output_w = static_cast<int>(up.size(3));

    // ---- Encode -----------------------------------------------------------
    auto scaled = up * 255.0f;
    scaled.round_().clamp_(0.0f, 255.0f);
    auto out_u8 = scaled.to(torch::kUInt8).cpu()
                      .squeeze(0).permute({1, 2, 0}).contiguous();
    const auto t4 = std::chrono::steady_clock::now();
    std::span<const std::uint8_t> rgb_span(
        out_u8.data_ptr<std::uint8_t>(),
        static_cast<std::size_t>(out.output_w) * out.output_h * 3);
    out.png = encode_png_rgb(out.output_w, out.output_h, rgb_span);
    const auto t5 = std::chrono::steady_clock::now();
    out.encode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t5 - t4).count();

    spdlog::info("upscale: gpu={} model={} {}x{}→{}x{} "
                 "decode={}ms forward={}ms encode={}ms",
                 device.is_cuda() ? device.index() : -1,
                 out.resolved_upscaler,
                 out.input_w, out.input_h, out.output_w, out.output_h,
                 out.decode_ms, out.forward_ms, out.encode_ms);

    return out;
}

}  // namespace foxburrow
