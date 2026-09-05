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
#include "foxburrow/cuda_allocator.hpp"   // FbCudaAllocator::make_room — evict BEFORE running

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

    // The pin must outlive the tile-sizing block — it protects the upscaler
    // THROUGH the ESRGAN forward below. (It was once declared inside the
    // if-block, so it lapsed before the forward, reopening the very window it
    // existed to close.)
    TenancyPins aux_resv;
    std::size_t budget = SIZE_MAX;
    int tile_size = params.tile_size_override;
    if (device.is_cuda()) {
        Gpu& card = Gpus::instance().card(device.index());   // only for a CUDA device: card(-1) throws
        const bool reg = card.has_residency();
        // SIZE AGAINST THE CEILING, DON'T EVICT AHEAD OF IT.
        //
        // The old shape summed the evictable tenants by hand, then called
        // reserve_aux to free them up front and HOLD the room, because tiles
        // allocated later would otherwise land on a card that had refilled --
        // the first tile malloc failed and threw (the /upscale-x4 crashes).
        //
        // Both halves are now the allocator's job. max_available_bytes() IS that
        // hand-rolled sum, computed from slot truth instead of a snapshot walk,
        // and the arena displaces on demand at allocation time, so freeing early
        // buys nothing except a window for someone else to take the room. What
        // still needs saying out loud is that the upscaler must survive its own
        // forward: pinning it makes its slot refuse refill, which the byte
        // reservation only ever approximated.
        if (reg) {
            if (slot.registry_token != kNoTenant) {
                aux_resv.adopt(card.cuda_index(), slot.registry_token);
                if (!aux_resv.holds(slot.registry_token))   // the slot was displaced between get_slot and here
                    throw std::runtime_error("CUDA out of memory: upscaler slot displaced before it could be pinned — retry [fb-class=byte-gate]");
            }
            const std::size_t ceiling = card.max_available_bytes();
            budget = ceiling == SIZE_MAX
                ? SIZE_MAX                                    // unconfigured → no tiling cap
                : static_cast<std::size_t>(double(ceiling) * 0.90);
        } else {   // (CUDA is implied by the enclosing block)
            // No registry (shouldn't happen on a configured worker) — last
            // resort: a conservative live read so we still pick *some* tiling.
            c10::cuda::CUDAGuard guard(device);
            std::size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            budget = static_cast<std::size_t>(double(free_b) * 0.85);
        }
        // THE UPSCALER TILES, SO THE OUTPUT EDGE IS NOT THE CONSTRAINT.
        //
        // This used to refuse anything whose output edge exceeded
        // max_output_edge -- a fixed 4096 on the generation burrows -- checked
        // before any memory was even looked at. That gate is wrong for this
        // path: esrgan_tiled_upscale processes in tiles sized against the real
        // VRAM budget, so a large input costs bounded working set, not an
        // unbounded one. The refusal fired on ordinary work (a 2560px image at
        // x2 = 5120 out) and, because "exceeds max_output_edge" classifies as
        // oom_hard, the job re-queued and bounced instead of simply being done
        // -- on a 32 GiB card, for an output whose canvas is 314 MiB.
        //
        // What tiling genuinely CANNOT shrink is the output canvas: one
        // contiguous float32 RGB image at the upscaled size, allocated whole.
        // So test THAT, against the same budget the tile sizer uses, plus the
        // input that stays resident beside it. If the canvas fits, tiling
        // handles everything else and the job runs.
        //
        // A burrow should never accept work it cannot serve, and with this the
        // answer is memory rather than an edge count -- which is what makes
        // "they should all fit" true instead of aspirational.
        const long long oh = static_cast<long long>(out.input_h) * out.model_scale;
        const long long ow = static_cast<long long>(out.input_w) * out.model_scale;
        const std::size_t canvas_b =
            static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow) * 3u * sizeof(float);
        const std::size_t input_b =
            static_cast<std::size_t>(out.input_h) * out.input_w * 3u * sizeof(float);
        if (budget != SIZE_MAX && canvas_b + input_b > budget)
            throw std::runtime_error(
                "upscale output canvas " + std::to_string(oh) + "x" + std::to_string(ow) +
                " needs " + std::to_string((canvas_b + input_b) >> 20) +
                " MiB but this card can seat " + std::to_string(budget >> 20) +
                " MiB — card could not seat this stage now");
        // EVICT NOW, NOT AT ALLOCATION TIME.
        //
        // The canvas is ONE contiguous float32 image and it is the largest
        // single allocation this stage makes. max_available_bytes() counts
        // evictable tenants, so the check above says "it fits once room is
        // made" -- but nothing had actually made that room, and the canvas was
        // allocated deep inside the forward, after tiles had already carved up
        // the arena. Deciding it fits and then discovering mid-forward that it
        // does not is exactly the OOM this stage must never take.
        //
        // make_room is the same pre-emptive reclaim the generate path runs
        // before pinning (gpu.cpp: "make_room runs BEFORE card.pin so the
        // eviction planner is free"). Ask for the canvas plus the resident
        // input up front, so by the time the forward starts the room is real.
        (void)fb::FbCudaAllocator::make_room(device.index(), canvas_b + input_b);
    }
    // Tile sizing for EVERY device (a CPU upscale needs it too; it lived inside
    // the CUDA block for one revision and CPU got the raw override).
    tile_size = pick_rrdbnet_tile_size(
        out.model_scale, out.input_h, out.input_w,
        eff_tile_batch, budget, params.tile_pad, net->num_feat_,
        /*img_batch=*/1, /*img_channels=*/3);
    out.tile_size = tile_size;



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
    up_res.img01.reset();   // the output canvas: still held here, so the drain below never released it
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard guard(device);
        at::cuda::getCurrentCUDAStream(device.index()).synchronize();
        // STOCK cache only — see image_ops.cpp: the full emptyCache nuked
        // every arena's idle granules fleet-wide per /upscale.
        fb::FbCudaAllocator::instance().emptyStockCache();
    }
    return out;
}

}  // namespace foxburrow
