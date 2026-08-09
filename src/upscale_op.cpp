#include "foxburrow/residency.hpp"
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header
#include "foxburrow/upscale_op.hpp"

#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/http_server.hpp"    // max_output_edge_limit_value()
#include "foxburrow/image_io.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/upscaler_cache.hpp"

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

namespace {

std::string resolve_upscaler_name(const std::string& requested) {
    if (!requested.empty()) return requested;
    auto names = global_upscaler_cache().available_names();
    if (names.empty()) {
        throw std::runtime_error("no upscaler models found in --upscalers-dir");
    }
    auto pick = std::find(names.begin(), names.end(),
                          std::string("RealESRGAN_x2plus"));
    return (pick != names.end()) ? *pick : names.front();
}

}  // namespace

UpscaleResult run_upscale(const UpscaleParams& params,
                          torch::Device device,
                          const GpuConfig& gpu,
                          const DefaultsConfig& defaults) {
    if (params.input.empty()) {
        throw std::runtime_error("empty body (expected image bytes)");
    }

    UpscaleResult out;
    out.channels_last = params.channels_last;
    out.resolved_upscaler = resolve_upscaler_name(params.upscaler_name);

    // Effective tile_batch — explicit override wins; fall back to per-card
    // default; floor at 1.
    int eff_tile_batch = params.tile_batch_override;
    if (eff_tile_batch <= 0) {
        eff_tile_batch = std::max(1, eff_upscale_tile_batch(gpu, defaults));
    }
    out.tile_batch = eff_tile_batch;

    // ---- Decode -----------------------------------------------------------
    const auto t0 = std::chrono::steady_clock::now();
    auto img_hwc = decode_image_bytes(params.input, /*prefer_rgba=*/false);
    out.input_h = static_cast<int>(img_hwc.size(0));
    out.input_w = static_cast<int>(img_hwc.size(1));
    const int Ci = static_cast<int>(img_hwc.size(2));
    if (Ci < 3) throw std::runtime_error("upscale needs RGB input");
    auto rgb = (Ci == 4) ? img_hwc.slice(2, 0, 3).contiguous() : img_hwc;
    auto img01 = rgb.to(torch::kFloat32).div_(255.0f)
                     .permute({2, 0, 1}).unsqueeze(0)
                     .contiguous().to(device);
    const auto t1 = std::chrono::steady_clock::now();
    out.decode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    // ---- Pick model + engine ---------------------------------------------
    auto slot = global_upscaler_cache().get_slot(out.resolved_upscaler, device);
    auto& net = slot.net;
    out.model_scale = net->scale_;

    // Bound the OUTPUT before anything allocates against it. The upscale path has
    // no submit-time size validation — max_output_edge is checked only inside
    // parse_generate_query, and the output edge here is input_edge * model_scale,
    // a product no request-shaped validator can see because the scale belongs to
    // the chosen upscaler. Unbounded, a large input drives the whole-image canvas
    // (input_area * scale^2, now modelled in pick_rrdbnet_tile_size) past any
    // budget, and no tile size can bring it back. Reject with a clear message
    // instead of grinding through the OOM ladder to the same refusal.
    {
        const int lim = max_output_edge_limit_value();
        const long long out_edge =
            static_cast<long long>(std::max(out.input_h, out.input_w)) * out.model_scale;
        if (lim > 0 && out_edge > lim)
            throw std::runtime_error(
                "upscale output edge " + std::to_string(out_edge) + " px (" +
                std::to_string(std::max(out.input_h, out.input_w)) + " x" +
                std::to_string(out.model_scale) + ") exceeds max_output_edge " +
                std::to_string(lim));
    }

    // aux_resv must outlive the tile-sizing block — it holds the evicted room
    // THROUGH the ESRGAN forward below. (Bug fix: it was declared inside the
    // if-block, so its destructor released the room before the forward, reopening
    // the re-fill window the evict-before-size was meant to close.)
    TenancyPins aux_resv;
    int tile_size = params.tile_size_override;
    if (tile_size == 0) {
        std::size_t budget = SIZE_MAX;
        Gpu& card = Gpus::instance().card(device.index());
        const bool reg = device.is_cuda() && card.has_residency();
        // EVICT-BEFORE-SIZE (Blocker 2): the old budget = (avail+evictable)*0.90
        // sized the first tile for a near-empty card, then allocated it on a FULL
        // card → first tile malloc failed → the pre-throw OOM observer fired
        // (these were the /upscale-x4 throws). Instead free + HOLD the room up
        // front via reserve_aux (pinned-safe — never evicts JTP-3 / the upscaler),
        // then size the first tile against the room we now own.
        if (reg) {
            std::size_t evictable = 0;
            for (const auto& e : card.residency_snapshot()) {
                if (e.pinned) continue;
                if (e.token == slot.registry_token) continue;
                evictable += e.bytes;
            }
            const std::size_t avail0 = card.available_bytes();
            if (avail0 == SIZE_MAX) {
                budget = SIZE_MAX;   // ledger unconfigured → no tiling cap
            } else {
                budget = static_cast<std::size_t>(double(avail0 + evictable) * 0.90);
                std::unordered_set<TenantId> keep;
                if (slot.registry_token != kNoTenant)
                    keep.insert(slot.registry_token);
                aux_resv = card.reserve_aux(budget, keep);   // evicts now + holds the room
            }
        } else if (device.is_cuda()) {
            // No registry (shouldn't happen on a configured worker) — last
            // resort: a conservative live read so we still pick *some* tiling.
            c10::cuda::CUDAGuard guard(device);
            std::size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            budget = static_cast<std::size_t>(double(free_b) * 0.85);
        }
        tile_size = pick_rrdbnet_tile_size(
            out.model_scale, out.input_h, out.input_w,
            eff_tile_batch, budget, params.tile_pad, net->num_feat_,
            /*img_batch=*/1, /*img_channels=*/3);
    }
    out.tile_size = tile_size;



    // ---- Forward ----------------------------------------------------------
    const auto t2 = std::chrono::steady_clock::now();
    // Same OOM handling as generation/tagger: on a full GPU the tiled ESRGAN forward can
    // still OOM (cuDNN workspace / a tile that won't fit), so it runs under OOM recovery,
    // which drains the cache + evicts NON-pinned residents and retries. Keeps nothing but
    // the upscaler (esrgan_tiled_upscale adds its token). tile_size is already resolved
    // above, so pass it as the override rather than re-picking.
    auto up_res = esrgan_tiled_upscale(
        device, (device.is_cuda() ? &Gpus::instance().card(device.index()) : nullptr), slot, net,
        img01, /*keep=*/{}, /*budget=*/0,
        eff_tile_batch, params.tile_pad, params.channels_last,
        /*tile_size_override=*/tile_size);
    torch::Tensor up = up_res.img01;
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard guard(device);
        torch::cuda::synchronize(device.index());
    }
    const auto t3 = std::chrono::steady_clock::now();
    out.forward_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();

    out.output_h = static_cast<int>(up.size(2));
    out.output_w = static_cast<int>(up.size(3));

    // ---- Encode -----------------------------------------------------------
    auto out_u8 = (up * 255.0f).round().clamp(0.0f, 255.0f)
                      .to(torch::kUInt8).cpu()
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

    // Drop ALL GPU-side intermediates BEFORE draining the caching
    // allocator. The output `up` tensor at e.g. 5120×6144×3×fp32 is
    // 377 MiB by itself; the `out_u8 * 255 / .round / .clamp / .to` chain
    // creates several more transient buffers of similar size. Without
    // explicit reset() each handle outlives this scope only long enough
    // to chain into the next op, but their underlying caching-allocator
    // blocks STAY in the pool indefinitely. Across 4-5 escalating /upscale
    // calls (which is exactly the pattern the bot hits with /upscale ×N
    // on the same image) the caching pool grows past 5 GiB of unused
    // blocks and the next /generate OOMs even though `nvidia-smi` shows
    // free VRAM. emptyCache() forces the unused blocks back to the driver.
    up.reset();
    img01.reset();
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard guard(device);
        torch::cuda::synchronize(device.index());
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    return out;
}

}  // namespace foxburrow
