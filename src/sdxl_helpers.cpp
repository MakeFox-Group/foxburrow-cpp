#include "foxburrow/residency.hpp"
#include "foxburrow/gpus.hpp"   // was reached transitively via the ledger header

#include <cmath>   // std::isnan in the uniform-output tripwire
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/sdxl_helpers.hpp"

#include "foxburrow/esrgan_common.hpp"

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
torch::Tensor sdxl_vae_decode_to_image(
    SDXLPipeline& mgr,
    const torch::Tensor& x_latent,
    int tile_size,
    int tile_overlap,
    int tile_batch,
    const VAEAuxFinder& vae_aux_finder)
{
    int sdxl_tile_size  = tile_size > 0 ? tile_size : 64;
    int sdxl_tile_batch = std::max(1, tile_batch);

    // Output image dims from latent dims (x_latent is [B, 4, H/8, W/8]).
    const int out_h = static_cast<int>(x_latent.size(2)) * 8;
    const int out_w = static_cast<int>(x_latent.size(3)) * 8;

    // ── VRAM-aware tile selection ─────────────────────────────────
    // The tile selector compares (a) shrinking tile_size/batch (slower
    // but always fits) vs (b) evicting other resident components to
    // make a bigger tile fit (faster decode but pays reload-on-next).
    // It picks the lowest total-cost option. Both the user-passed
    // tile_size (≠0) AND the heuristic default (=0 → would pick 64)
    // are treated as a STARTING point that the selector may revise
    // upward (bigger if room) or downward (smaller to avoid eviction).
    //
    // Skip the selector when the caller passed an explicit non-zero
    // tile_size — they know what they want, don't override.
    std::vector<TenantId> pre_evict_tokens;
    std::size_t selector_peak_bytes = 0;
    if (tile_size <= 0 && mgr.device().is_cuda()) {
        auto choice = pick_vae_tile_decode(
            mgr.card(),
            // LARGEST CONTIGUOUS, not free bytes.
            //
            // cudaMemGetInfo was once right here for a reason worth keeping: a
            // fragmented pool over-credits, and what a fresh cudaMalloc could
            // CONTIGUOUSLY get was the only honest number. Replacing it with the
            // arena's free figure lost exactly that property -- the comment this
            // replaces claimed "the arena coalesces, so its free figure IS what
            // a request can have", which is false. Coalescing merges ADJACENT
            // free blocks; it cannot merge two holes with a live block between
            // them, and admissible_bytes() is a SUM across two bands besides.
            //
            // MEASURED: middle[6738/8138MiB live, virgin 0MiB] -- 1400 MiB free
            // -- and this selector chose a 1153 MiB tile against it, which then
            // missed the arena 32 times in one second and fell through to stock
            // on a card with 323 MiB of driver memory left.
            mgr.card().arena_max_contiguous(),
            out_h, out_w,
            sdxl_tile_batch,
            /*active_tokens=*/{mgr.token_vae()});
        sdxl_tile_size  = choice.tile_size;
        sdxl_tile_batch = choice.tile_batch;
        pre_evict_tokens = std::move(choice.components_to_evict);
        selector_peak_bytes = choice.predicted_peak_bytes;
    }

    // The selector's own peak when it ran (most shape-accurate), else the
    // formula. The max(measured, seed) ratchet that used to wrap this is gone
    // with the peak meter -- and it was one-way by construction, so a single
    // over-observation became permanent: the 2048 decode that committed
    // 13,163 MiB against a 1,795 MiB live set could never walk back down.
    const std::size_t predicted_vae_activations = selector_peak_bytes > 0
        ? selector_peak_bytes
        : cost_formulas::sdxl_vae_decode_activation_bytes(
              out_h / 8, out_w / 8, sdxl_tile_size, sdxl_tile_batch, c10::kHalf);
    // Placement footprint must count the SAME cuDNN workspace the reservation
    // will hold. ensure_vram_for_stage() adds the CM's cudnn_workspace_bytes()
    // on top of the activation peak internally, so we mirror that exact value
    // here (NOT a hardcoded 256 MiB). Before, placement hard-coded 256 while
    // the reservation used the config-driven cudnn_workspace_bytes(), so any
    // host that tuned cudnn_workspace_mib made the aux-finder placement and the
    // actual ledger hold disagree. Reservation hold = activations + workspace;
    // placement footprint = that + weights (weights must be resident on the
    // decode card).
    // EXACT VAE weight bytes (header-derived, cached) — never a guess.
    const std::size_t exact_vae_weights   = mgr.real_size_for(ComponentKind::VAE);
    const std::size_t vae_cudnn_workspace = mgr.cudnn_workspace_bytes();
    const std::size_t predicted_vae_bytes =
        predicted_vae_activations + vae_cudnn_workspace + exact_vae_weights;

    torch::Device decode_device = mgr.device();
    if (vae_aux_finder) {
        std::string vae_identity;
        std::string vae_qualifier;
        if (mgr.current_vae_override()) {
            vae_identity  = VAECache::identity_of(mgr.current_vae_override());
            vae_qualifier = "";
        } else if (auto ck = mgr.current_sdxl_checkpoint(); ck && ck->vae) {
            vae_identity  = VAECache::identity_of(ck->vae.get());
            vae_qualifier = "embedded";
        }
        if (!vae_identity.empty()) {
            if (auto aux = vae_aux_finder(predicted_vae_bytes, vae_identity, vae_qualifier); aux) {
                decode_device = *aux;
            }
        }
    }

    // Local decode: actually evict the components the selector said
    // we should drop, BEFORE starting the decode. Pre-evicting (vs
    // reacting to OOM mid-decode) is the whole point — in-flight conv
    // activations can't be freed once started.
    // Held across the decode below (which runs outside this if-block).
    TenancyPins vram_hold;
    if (decode_device == mgr.device()) {
        for (auto tok : pre_evict_tokens) {
            mgr.card().unload_model(tok);
        }
        // Pass the activation peak ONLY — ensure_vram_for_stage adds the
        // CM's cuDNN workspace itself (don't double-count it here).
        vram_hold = mgr.ensure_vram_for_stage(predicted_vae_activations,
                                  {ComponentKind::VAE});
    }

    // Bracket the VAE decode in cuda syncs so the wall-clock timer
    // reflects actual GPU completion. Use torch::cuda::synchronize(idx)
    // with an explicit CUDAGuard rather than bare cudaDeviceSynchronize()
    // — the bare call targets the calling thread's current device, which
    // in a multi-GPU process is not guaranteed to match the device the
    // VAE work was queued on. The old logging measured "kernel launch
    // returned" instead of "kernel finished" and read 16 ms for a 650 ms
    // job. The cross-device branch below already does this correctly;
    // the local branch was sloppy.
    auto vae_t0 = std::chrono::steady_clock::now();
    if (mgr.device().is_cuda()) {
        c10::cuda::CUDAGuard g(mgr.device());
        at::cuda::getCurrentCUDAStream(mgr.device().index()).synchronize();
    }
    report_active_stage(decode_device, PipelineStage::Decoding);

    torch::Tensor img;
    // Local (same-device) VAE decode. Runs on mgr's own runner thread, so its
    // OOM recovery (which may evict this device's registry entries) is safe.
    // Used both for the direct local path AND as the fallback when a cross-GPU
    // aux decode OOMs — cross-GPU recovery must NOT evict the sibling's
    // in-flight modules from a foreign thread (data race / UAF), so it degrades
    // to this local path instead.
    // WAS THE LATENT ALREADY NaN?
    //
    // The tripwire below inspects the decoded IMAGE, so it cannot tell a
    // degenerate latent from a decode that read foreign bytes -- and its own
    // message has to name both. That ambiguity is why the NaN class has never
    // been pinned down: every report is compatible with either cause.
    //
    // Recording it costs nothing here. `isnan().any()` builds a DEVICE tensor
    // and is never synced; the value is only pulled across on the failure path,
    // where one sync is free because the stage is about to throw. The existing
    // four-way stats log stays debug-gated for exactly the reason its comment
    // gives.
    at::Tensor latent_had_nan;
    auto do_local_decode = [&]() {
        auto vae_ref = mgr.get_vae();
        auto z_for_vae = (x_latent.to(torch::kFloat32) / kSDXLScalingFactor);
        latent_had_nan = z_for_vae.isnan().any();   // device-side, not synced
        // Latent stats are diagnostic only. Each .item() is a blocking D2H sync, and
        // the args are evaluated even when the log level would drop the line — so gate
        // the whole thing behind a debug-level check to keep 4 syncs off the hot path.
        if (spdlog::should_log(spdlog::level::debug))
            spdlog::debug("z_for_vae: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                          z_for_vae.mean().item<float>(), z_for_vae.std().item<float>(),
                          z_for_vae.min().item<float>(), z_for_vae.max().item<float>());

        // Tile-fallback OOM recovery. with_oom_recovery handles
        // "evict and retry SAME config" — but for high-tile-size
        // failures (cuDNN's workspace exceeds the freed budget) the
        // SAME config will OOM again no matter how aggressively we
        // evict. The outer fallback halves the tile config and tries
        // again, walking down to (tile=32, batch=1) before giving
        // up. Combined with the selector's pre-flight eviction this
        // should be unreachable in practice, but it makes the
        // recovery actually robust against shape/algorithm combos
        // we didn't predict.
        int cur_T = sdxl_tile_size;
        int cur_B = sdxl_tile_batch;
        auto attempt = [&] {
            auto result = ([&]{
                    return tiled_vae_decode(vae_ref, z_for_vae,
                                            cur_T, tile_overlap, cur_B);
                })();
            if (mgr.device().is_cuda()) {
                c10::cuda::CUDAGuard g(mgr.device());
                at::cuda::getCurrentCUDAStream(mgr.device().index()).synchronize();
            }
            return result;
        };
        // Reduce (T, B) on OOM. Returns false when nothing left to try.
        //
        // NOT blind halving any more (run207: each churn-race event cost
        // 2-4 full OOM throws walking B/2 steps whose dominant tensor
        // scales with T, not B). After stepping, keep stepping until the
        // formula peak fits the arena's CURRENT largest run — the same
        // contiguity figure the selector consulted, refreshed at the
        // moment of failure. One throw per event, and the retry lands a
        // config that fits NOW.
        auto reduce_config = [&]() -> bool {
            const auto step = [&]() -> bool {
                if (cur_B > 1) { cur_B = std::max(1, cur_B / 2); return true; }
                if (cur_T == 0) { cur_T = 64; return true; }   // no-tile → tile
                if (cur_T > 32) { cur_T /= 2; return true; }
                return false;
            };
            if (!step()) return false;
            if (mgr.device().is_cuda()) {
                const std::size_t contig = mgr.card().arena_max_contiguous();
                while (cost_formulas::sdxl_vae_decode_activation_bytes(
                           out_h / 8, out_w / 8, cur_T, cur_B, c10::kHalf) +
                           cost_formulas::sdxl_vae_decode_activation_bytes(
                               out_h / 8, out_w / 8, cur_T, cur_B, c10::kHalf) /
                               10 >
                       contig) {
                    if (!step()) break;   // smallest config: try it anyway
                }
            }
            return true;
        };
        bool done = false;
        while (!done) {
            try {
                img = attempt();
                done = true;
            } catch (const c10::OutOfMemoryError& e) {
                if (!reduce_config()) throw;
                spdlog::warn("[{}] VAE decode OOM after recovery — fallback to tile={} batch={}",
                             mgr.device().str(), cur_T, cur_B);
                c10::cuda::CUDAGuard g(mgr.device());
                c10::cuda::CUDACachingAllocator::emptyCache();
            } catch (const c10::Error& e) {
                // Not every c10::Error is an OOM, and shrinking the tile for an
                // unrelated fault would mask it as a memory problem.
                const std::string what = e.what();
                const bool oom = what.find("out of memory") != std::string::npos;
                if (!oom || !reduce_config()) throw;
                spdlog::warn("[{}] VAE decode OOM (c10::Error) — fallback to tile={} batch={}",
                             mgr.device().str(), cur_T, cur_B);
                c10::cuda::CUDAGuard g(mgr.device());
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
        }
        sdxl_tile_size = cur_T;       // for the "VAE decode: ..." log below
        sdxl_tile_batch = cur_B;
    };

    if (decode_device == mgr.device()) {
        do_local_decode();
    } else {
        const auto t_xfer_start = std::chrono::steady_clock::now();
        // GPU->GPU GOES THROUGH PINNED HOST — the 29bb366 shape (StageBus::
        // take). ATen's direct cross-device copy needs peer access; the VMM
        // arena maps granules for the OWNING device only and the fleet has
        // zero P2P between every pair, so a direct D2D of arena-backed
        // memory fails (the 257-failure maltose class). Both hops BLOCKING
        // for the same reason the old direct copy was: the D2D rode the
        // SOURCE's stream, so a destination-side sync ordered nothing.
        auto hop_via_pinned_host = [](const torch::Tensor& src,
                                      torch::Device dst) {
            if (!src.device().is_cuda() || !dst.is_cuda())
                return src.to(dst, /*non_blocking=*/false);
            // Pinned host memory can be transiently exhausted (the staging
            // ring + big clip handoffs share it). That must degrade to the
            // slower pageable hop, not fail the decode.
            try {
                auto host = at::empty_strided(
                    src.sizes(), src.strides(),
                    src.options().device(torch::kCPU).pinned_memory(true));
                host.copy_(src, /*non_blocking=*/false);
                return host.to(dst, /*non_blocking=*/false);
            } catch (const std::exception& e) {
                spdlog::warn("vae-aux: pinned staging alloc failed ({}) — "
                             "pageable host hop", e.what());
                auto host = src.to(torch::kCPU);
                return host.to(dst, /*non_blocking=*/false);
            }
        };
        auto x_latent_aux = hop_via_pinned_host(x_latent, decode_device);
        const auto ms_xfer = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_xfer_start).count();
        spdlog::info("vae-aux: latent {:.1f} KiB transferred {} → {} in {:.1f} ms",
                     (x_latent.numel() * x_latent.element_size()) / 1024.0,
                     mgr.device().str(), decode_device.str(), ms_xfer);

        // No card resolution needed here any more. This used to pick the card
        // the DECODE runs on -- which differs from the manager's under a
        // cross-GPU VAE -- so the reservation could be taken against the right
        // arena. The cache::get below already loads onto decode_device, and the
        // arena that serves those allocations is decode_device's by
        // construction, so naming the card separately only created a second
        // thing that could name the wrong one.
        LoadedVAE handle;
        if (mgr.current_vae_override()) {
            handle = global_vae_cache().get(
                mgr.current_vae_override(), "", decode_device, mgr.label(),
                mgr.vae_dtype_override());
        } else {
            handle = global_vae_cache().get_embedded(
                mgr.current_sdxl_checkpoint(), decode_device, mgr.label(),
                mgr.vae_dtype_override());
        }
        auto z_for_vae = (x_latent_aux.to(torch::kFloat32) / kSDXLScalingFactor);
        latent_had_nan = z_for_vae.isnan().any();   // device-side, not synced

        // Cross-GPU we'd rather clamp tile_batch to 1 — the target was
        // chosen because it has more free VRAM, not because it's gigantic.
        const int aux_tile_batch = 1;

        bool aux_ok = false;
        try {
            // This runs on mgr's runner thread but decodes on the SIBLING
            // device. That asymmetry used to need an allow_eviction=false flag
            // on the recovery wrapper: evicting the sibling's in-flight
            // UNet/CLIP/VAE from a foreign thread is a data race and a UAF on
            // that runner's live modules, so aux recovery was allowed to drain
            // the caching allocator and nothing more.
            //
            // The flag has nothing to attach to now -- there is no recovery
            // wrapper -- but the hazard is unchanged, and the arena honours it
            // structurally instead: a slot pinned by the sibling's running stage
            // refuses refill, so this thread cannot displace it however hard it
            // asks. On a genuine shortfall the decode throws and we fall back to
            // a LOCAL decode, where eviction runs under the owning thread.
            img = tiled_vae_decode(handle.model, z_for_vae, sdxl_tile_size,
                                   tile_overlap, aux_tile_batch);
            if (decode_device.is_cuda()) {
                c10::cuda::CUDAGuard g(decode_device);
                at::cuda::getCurrentCUDAStream(decode_device.index()).synchronize();
            }
            // The cross-GPU aux path hard-codes batch 1, but only do_local_decode
            // wrote sdxl_tile_batch back — so the summary below named the
            // SELECTOR's batch for a decode that ran at 1, misleading anyone
            // tuning vae_tile_batch from wall-time correlations. (sdxl_tile_size
            // needs no fixup: the aux path does honour it.)
            sdxl_tile_batch = aux_tile_batch;
            aux_ok = true;
        } catch (const std::exception& e) {
            // Not every failure here is a shortfall, and falling back to a local
            // decode on an unrelated fault would report it as a memory problem.
            const std::string what = e.what();
            if (what.find("out of memory") == std::string::npos) throw;
            spdlog::warn("vae-aux: decode OOM on sibling {} — falling back to "
                         "LOCAL decode on {} (cross-GPU recovery must not evict "
                         "the sibling's in-flight modules)",
                         decode_device.str(), mgr.device().str());
            if (decode_device.is_cuda()) {
                c10::cuda::CUDAGuard g(decode_device);
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
        }

        if (aux_ok) {
            // Transfer image back to the original device. Sync via the
            // explicit device index — bare cudaDeviceSynchronize() targets
            // the calling thread's current device which may not be the
            // intended one in a multi-GPU process.
            const auto t_back_start = std::chrono::steady_clock::now();
            // Same pinned-host hop as the latent transfer above.
            img = hop_via_pinned_host(img, mgr.device());
            const auto ms_back = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_back_start).count();
            spdlog::info("vae-aux: image {:.1f} MiB transferred {} → {} in {:.1f} ms",
                         (img.numel() * img.element_size()) / (1024.0 * 1024.0),
                         decode_device.str(), mgr.device().str(), ms_back);
        } else {
            // Local fallback: pre-evict this device's components and reserve
            // VRAM for the VAE activations on mgr's own thread (safe), then
            // run the local decode which produces `img` already on mgr.device().
            decode_device = mgr.device();
            for (auto tok : pre_evict_tokens) {
                mgr.card().unload_model(tok);
            }
            vram_hold = mgr.ensure_vram_for_stage(predicted_vae_activations,
                                                  {ComponentKind::VAE});
            do_local_decode();
        }
    }
    auto vae_t1 = std::chrono::steady_clock::now();
    spdlog::info("VAE decode: {} ms (tile={}lat={}px, overlap={}, tile_batch={})",
                 std::chrono::duration_cast<std::chrono::milliseconds>(vae_t1 - vae_t0).count(),
                 sdxl_tile_size, sdxl_tile_size * 8, tile_overlap, sdxl_tile_batch);
    {
        // A DIAGNOSTIC MUST NOT KILL THE JOB IT WATCHES (deep-audit H2):
        // the 05:58 incident's nine user-fatal cancels all died HERE — the
        // decode itself succeeded (65 ms) and then four separate reductions
        // (four device syncs) hit a transient launch failure under driver
        // pressure and terminated the stage. Fused to two reduction
        // kernels (still four D2H .item() syncs — r-w1 GP-5 correction),
        // and a device probe failure retries on the host; the delivered
        // image decides the job, not its statistics.
        float i_mean = 0.f, i_std = 0.f, i_min = 0.f, i_max = 0.f;
        bool probed = false;
        try {
            const auto mm2 = img.aminmax();
            const auto sm  = at::std_mean(img);
            i_min  = std::get<0>(mm2).item<float>();
            i_max  = std::get<1>(mm2).item<float>();
            i_std  = std::get<0>(sm).item<float>();
            i_mean = std::get<1>(sm).item<float>();
            probed = true;
        } catch (const std::exception& pe) {
            // THE TRIPWIRE STAYS ARMED (r-w1 GP-1): a device-side probe
            // failure falls back to a CPU-side probe on a host copy — the
            // black-render class must never ship unverified. Only if the
            // host probe ALSO fails does the exception propagate: e11f9a1
            // classifies it Capacity, a silent re-route, never a user-
            // fatal cancel.
            spdlog::warn("vae img: device stats probe failed ({}) — "
                         "probing on host", pe.what());
            // The HOST probe must not be able to kill the job either
            // (r-w1b B2): the double-failure population is selected for
            // PERSISTENT faults — illegal access / launch failure — which
            // classify ParamInvalid + sticky, terminalizing the job and
            // offlining the card: the exact failure mode this block exists
            // to prevent. A double failure delivers the image with the
            // tripwire skipped, loudly.
            try {
                const auto host = img.to(at::kCPU, /*non_blocking=*/false)
                                      .to(at::kFloat);
                const auto mm2 = host.aminmax();
                const auto sm  = at::std_mean(host);
                i_min  = std::get<0>(mm2).item<float>();
                i_max  = std::get<1>(mm2).item<float>();
                i_std  = std::get<0>(sm).item<float>();
                i_mean = std::get<1>(sm).item<float>();
                probed = true;
            } catch (const std::exception& he) {
                spdlog::error("vae img: HOST stats probe ALSO failed ({}) — "
                              "image delivered unverified; corruption "
                              "tripwire skipped this frame", he.what());
            }
        }
        if (probed)
        spdlog::info("vae img: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                     i_mean, i_std, i_min, i_max);
        if (probed)
        // CORRUPTION TRIPWIRE (owner doctrine): a uniform or NaN output is the
        // black-render class shipping as HTTP 200. Every historical instance
        // was only found by inspecting delivered files after the fact; this
        // names the job, device and stats AT THE DECODE, where the log context
        // (refills, evictions, OOM recoveries just above) is still hot.
        if (std::isnan(i_mean) || i_std < 0.005f) {
            // ONE sync, on a path that is already failing: which side was bad.
            const char* side = "latent state UNKNOWN";
            if (latent_had_nan.defined()) {
                try {
                    side = latent_had_nan.item<bool>()
                         ? "the LATENT was already NaN before the decode "
                           "(sampler/denoise side)"
                         : "the latent was CLEAN — the decode itself produced "
                           "NaN (VAE weights or decode scratch)";
                } catch (...) { /* keep UNKNOWN */ }
            }
            spdlog::error("[tripwire] NaN SIDE: {}", side);
            spdlog::error("[tripwire] UNIFORM/NaN DECODE OUTPUT on {} — "
                          "mean={:.4f} std={:.6f} min={:.4f} max={:.4f}. The "
                          "sampler upstream produced a degenerate latent or the "
                          "decode read foreign bytes; see the refill/eviction/"
                          "OOM lines immediately above on this device.",
                          mgr.device().str(), i_mean, i_std, i_min, i_max);
            // NaN ENFORCES (run204: a NaN frame completed its pipeline and
            // shipped at HTTP 200 — the exact harm this tripwire exists to
            // name). A NaN image is never a legitimate render; failing the
            // stage re-runs the job fresh, and every observed instance of
            // this class was a transient co-residency artifact that a
            // re-run clears. The uniform case stays log-only: a flat image
            // is conceivably a real (if strange) render.
            if (std::isnan(i_mean))
                throw std::runtime_error(
                    "NaN decode output — degenerate latent or foreign bytes; "
                    "failing the stage so the job re-runs instead of shipping "
                    "a black frame");
        }
    }

    // Report what the decode ACTUALLY did: VAE_DECODE_TILED iff the final tile (after the selector +
    // any OOM-recovery shrink) was smaller than the latent on either axis (i.e. it ran in >1 tile).
    // Tiling is VRAM-driven, not base-vs-hires, so this is the only honest place to label the row.
    //
    // tile_size == 0 is the "whole frame, no tiling" SENTINEL, not a 0-pixel
    // tile — and comparing it numerically against the latent extents made every
    // untiled decode satisfy `0 < H`, so a whole-frame decode reported as
    // VAE_DECODE_TILED. That is the majority of decodes on a roomy card.
    const bool tiled = sdxl_tile_size > 0
                    && (sdxl_tile_size < static_cast<int>(x_latent.size(2)) ||
                        sdxl_tile_size < static_cast<int>(x_latent.size(3)));
    set_stage_kind(tiled ? StageKind::VAE_DECODE_TILED : StageKind::VAE_DECODE);

    return img;
}

// ---------------------------------------------------------------------------
// sdxl_esrgan_upscale
//
// Pixel-space RealESRGAN tile-batched upscale. Carved out of the
// hires-fix ESRGAN block (former lines 793–865 of pipeline.cpp).
// Responsibilities:
//   • Cross-device transfer of the RGB image to whatever card the
//     caller's UpscalerAuxFinder picked (aux_dev may be {} = local).
//   • Per-card activation budget (local: mgr.available_for_activations,
//     aux: cudaMemGetInfo × 0.85 — we don't manage the aux card's
//     SDXLPipeline from here).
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
        img01_for_esrgan = img01.to(esrgan_dev, /*non_blocking=*/true);
        if (esrgan_dev.is_cuda()) {
            c10::cuda::CUDAGuard g(esrgan_dev);
            at::cuda::getCurrentCUDAStream(esrgan_dev.index()).synchronize();
        }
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
    const bool esrgan_ledger = esrgan_card.has_residency();
    std::size_t esrgan_budget;
    if (esrgan_ledger && esrgan_card.available_bytes() != SIZE_MAX) {
        esrgan_budget = esrgan_card.available_bytes();
    } else {
        c10::cuda::CUDAGuard g(esrgan_dev);
        std::size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        esrgan_budget = static_cast<std::size_t>(double(free_b) * 0.85);
    }
    const int up_tile_batch = std::max(1, tile_batch);
    // keep = the resident SDXL components on THIS card, so a backstop OOM evicts only
    // OTHER (stale) models and never the gen components this hires denoise still needs.
    // (esrgan_tiled_upscale adds the upscaler's own token.) SDXL reads its budget
    // directly and does NOT evict — that policy stays here, per-caller.
    std::unordered_set<TenantId> keep;
    if (esrgan_ledger && esrgan_dev.is_cuda())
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
    SDXLPipeline& mgr,
    const torch::Tensor& img01,
    torch::Device encode_dev,
    torch::Dtype out_dtype,
    int tile_size,
    int tile_overlap,
    int tile_batch,
    const std::set<ComponentKind>& keep_components)
{
    int sdxl_tile_size  = tile_size;
    int enc_tile_batch  = std::max(1, tile_batch);

    // ── VRAM-aware tile selection (encode) ────────────────────────
    // Mirror of the decode path. When the caller passes tile_size <= 0
    // (== "auto"), invoke the selector to pick (tile_size, tile_batch)
    // that minimizes total cost = decode_time + reload_cost_for_evicted.
    // The hires-fix encode path explicitly passes tile_size=64 (latent units,
    // == 512 px tiles) to keep peak memory bounded; the txt2img-img2img path
    // passes 0 → selector. tile_size is LATENT throughout (matches decode).
    std::vector<TenantId> pre_evict_tokens;
    std::size_t selector_peak_bytes = 0;
    if (sdxl_tile_size <= 0 && encode_dev.is_cuda() && encode_dev == mgr.device()) {
        const int in_h = static_cast<int>(img01.size(2));
        const int in_w = static_cast<int>(img01.size(3));
        auto choice = pick_vae_tile_encode(
            Gpus::instance().card(mgr.device().index()),
            // The comment that used to sit here described exactly the right
            // property -- "what a fresh cudaMalloc can actually get
            // contiguously, so a fragmented pool can't over-credit" -- attached
            // to a call that had stopped providing it. arena_free_vram() is a
            // sum over scattered free lists. This is the contiguous figure the
            // comment was always talking about.
            Gpus::instance().card(mgr.device().index()).arena_max_contiguous(),
            in_h, in_w,
            enc_tile_batch,
            /*active_tokens=*/{mgr.token_vae()});
        sdxl_tile_size  = choice.tile_size;
        enc_tile_batch  = choice.tile_batch;
        pre_evict_tokens = std::move(choice.components_to_evict);
        selector_peak_bytes = choice.predicted_peak_bytes;
    }

    // Selector's own (transient-only) peak when it ran, else the DECODE formula
    // — which is ≥ the lighter encode peak, so it's a safe upper bound. Same
    // shape as the decode path above, and for the same reason: the
    // max(measured, seed) ratchet died with the peak meter, and good riddance —
    // being one-way by construction, a single over-observation was permanent.
    const std::size_t encode_act_bytes = selector_peak_bytes > 0
        ? selector_peak_bytes
        : cost_formulas::sdxl_vae_decode_activation_bytes(
              static_cast<int>(img01.size(2)) / 8, static_cast<int>(img01.size(3)) / 8,
              sdxl_tile_size, enc_tile_batch, c10::kHalf);

    auto img_pm1 = img01.mul(2.0f).sub(1.0f);

    // Held across the encode below (which runs outside this if-block).
    TenancyPins vram_hold;
    if (encode_dev == mgr.device()) {
        // Pre-evict before ensure_vram so the selector's plan actually
        // takes effect (ensure_vram only frees up to a threshold).
        for (auto tok : pre_evict_tokens) {
            mgr.card().unload_model(tok);
        }
        vram_hold = mgr.ensure_vram_for_stage(encode_act_bytes, keep_components);
    }
    report_active_stage(encode_dev, PipelineStage::Encoding);

    auto enc_t0 = std::chrono::steady_clock::now();
    torch::Tensor z_mean;
    if (encode_dev == mgr.device()) {
        auto vae_ref = mgr.get_vae();
        // Device-specific syncs so the timer reflects actual GPU
        // completion on the right card. See the VAE decode comment
        // above; same multi-GPU sync-target hazard with bare
        // cudaDeviceSynchronize().
        if (mgr.device().is_cuda()) {
            c10::cuda::CUDAGuard g(mgr.device());
            at::cuda::getCurrentCUDAStream(mgr.device().index()).synchronize();
        }
        // Tile-fallback OOM recovery — same pattern as decode above.
        int cur_T = sdxl_tile_size;
        int cur_B = enc_tile_batch;
        auto reduce_config = [&]() -> bool {
            if (cur_B > 1) { cur_B = std::max(1, cur_B / 2); return true; }
            if (cur_T == 0) { cur_T = 64; return true; }
            if (cur_T > 32) { cur_T /= 2; return true; }
            return false;
        };
        bool done = false;
        while (!done) {
            try {
                z_mean = tiled_vae_encode_mean(vae_ref, img_pm1,
                                                /*tile=*/cur_T,
                                                /*overlap=*/tile_overlap,
                                                /*tile_batch=*/cur_B);
                if (mgr.device().is_cuda()) {
                    c10::cuda::CUDAGuard g(mgr.device());
                    at::cuda::getCurrentCUDAStream(mgr.device().index()).synchronize();
                }
                done = true;
            } catch (const c10::OutOfMemoryError& e) {
                if (!reduce_config()) throw;
                spdlog::warn("[{}] VAE encode OOM — fallback to tile={} batch={}",
                             mgr.device().str(), cur_T, cur_B);
                c10::cuda::CUDAGuard g(mgr.device());
                c10::cuda::CUDACachingAllocator::emptyCache();
            } catch (const c10::Error& e) {
                // Not every c10::Error is an OOM, and shrinking the tile for an
                // unrelated fault would mask it as a memory problem.
                const std::string what = e.what();
                const bool oom = what.find("out of memory") != std::string::npos;
                if (!oom || !reduce_config()) throw;
                spdlog::warn("[{}] VAE encode OOM (c10::Error) — fallback to tile={} batch={}",
                             mgr.device().str(), cur_T, cur_B);
                c10::cuda::CUDAGuard g(mgr.device());
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
        }
        sdxl_tile_size = cur_T;
        enc_tile_batch = cur_B;
        if (mgr.device().is_cuda()) {
            c10::cuda::CUDAGuard g(mgr.device());
            at::cuda::getCurrentCUDAStream(mgr.device().index()).synchronize();
        }
    } else {
        LoadedVAE handle;
        if (mgr.current_vae_override()) {
            handle = global_vae_cache().get(
                mgr.current_vae_override(), "", encode_dev, mgr.label(),
                mgr.vae_dtype_override());
        } else {
            handle = global_vae_cache().get_embedded(
                mgr.current_sdxl_checkpoint(), encode_dev, mgr.label(),
                mgr.vae_dtype_override());
        }
        c10::cuda::CUDAGuard g(encode_dev);
        z_mean = tiled_vae_encode_mean(handle.model, img_pm1,
                                        /*tile=*/sdxl_tile_size,
                                        /*overlap=*/tile_overlap,
                                        /*tile_batch=*/enc_tile_batch);
        at::cuda::getCurrentCUDAStream(encode_dev.index()).synchronize();
    }
    auto enc_t1 = std::chrono::steady_clock::now();
    spdlog::info("hires-fix VAE.encode: {} ms on {}",
                 std::chrono::duration_cast<std::chrono::milliseconds>(enc_t1 - enc_t0).count(),
                 encode_dev.str());

    return (z_mean * kSDXLScalingFactor).to(out_dtype);
}

}  // namespace foxburrow
