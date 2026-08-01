#include "foxburrow/sdxl_helpers.hpp"

#include "foxburrow/esrgan_common.hpp"

#include "foxburrow/cost_model.hpp"
#include "foxburrow/oom_recovery.hpp"
#include "foxburrow/progress.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/stage_bus.hpp"        // set_stage_kind — the VAE decode reports VAE_DECODE_TILED at runtime
#include "foxburrow/stage_peak_meter.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscale_op.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vae_cache.hpp"
#include "foxburrow/vae_tile_selector.hpp"
#include "foxburrow/vram_ledger.hpp"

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
//   • StagePeakMeter probes both paths so the learned activation
//     estimate converges per-tile-shape.
//   • Final transfer back to mgr.device() so callers see the image
//     locally regardless of where it was decoded.
// ---------------------------------------------------------------------------
torch::Tensor sdxl_vae_decode_to_image(
    ComponentManager& mgr,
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
    std::vector<ledger::Token> pre_evict_tokens;
    std::size_t selector_peak_bytes = 0;
    if (tile_size <= 0 && mgr.device().is_cuda()) {
        auto choice = pick_vae_tile_decode(
            Gpus::instance().card(mgr.device().index()),
            Gpus::instance().card(mgr.device().index()).ledger_free_vram(),
                                                 // DRIVER truth (cudaMemGetInfo): what a fresh
                                                 // cudaMalloc can actually get contiguously, so a
                                                 // fragmented reserved-but-free pool can't over-credit
            out_h, out_w,
            sdxl_tile_batch,
            /*active_tokens=*/{mgr.token_vae()});
        sdxl_tile_size  = choice.tile_size;
        sdxl_tile_batch = choice.tile_batch;
        pre_evict_tokens = std::move(choice.components_to_evict);
        selector_peak_bytes = choice.predicted_peak_bytes;
    }

    // ONE authority for the transient activation reservation:
    //   transient = max(measured_max, formula_seed).
    // The selector's peak (transient-only now — it no longer folds in weights)
    // is the most shape-accurate first-run seed; when the selector didn't run
    // (explicit tile), the cost_formulas seed is used. The StagePeakMeter
    // measured MAX ratchets the reservation above either if a real peak ever
    // exceeds the seed. No 400 MiB re-derivation, no 1400 MiB heuristic.
    const StagePeakMeter::Key vae_key{
        "sdxl:vae_decode", hash_shape({sdxl_tile_size, sdxl_tile_batch})};
    const std::size_t vae_formula_seed = selector_peak_bytes > 0
        ? selector_peak_bytes
        : cost_formulas::sdxl_vae_decode_activation_bytes(
              out_h / 8, out_w / 8, sdxl_tile_size, sdxl_tile_batch, c10::kHalf);
    // EXACT VAE weight bytes (header-derived, cached) — replaces the 320 MiB guess.
    const std::size_t exact_vae_weights = mgr.real_size_for(ComponentKind::VAE);
    const auto vae_cost = vram_cost::resolve(
        *mgr.card().peaks(), vae_key, vae_formula_seed, exact_vae_weights);
    const std::size_t predicted_vae_activations = vae_cost.transient_bytes;
    // Placement footprint must count the SAME cuDNN workspace the reservation
    // will hold. ensure_vram_for_stage() adds the CM's cudnn_workspace_bytes()
    // on top of the activation peak internally, so we mirror that exact value
    // here (NOT a hardcoded 256 MiB). Before, placement hard-coded 256 while
    // the reservation used the config-driven cudnn_workspace_bytes(), so any
    // host that tuned cudnn_workspace_mib made the aux-finder placement and the
    // actual ledger hold disagree. Reservation hold = activations + workspace;
    // placement footprint = that + weights (weights must be resident on the
    // decode card).
    const std::size_t vae_cudnn_workspace = mgr.cudnn_workspace_bytes();
    const std::size_t predicted_vae_bytes =
        predicted_vae_activations + vae_cudnn_workspace + exact_vae_weights;

    torch::Device decode_device = mgr.device();
    if (vae_aux_finder) {
        const void* vae_identity = nullptr;
        std::string vae_qualifier;
        if (mgr.current_vae_override()) {
            vae_identity  = mgr.current_vae_override().get();
            vae_qualifier = "";
        } else if (auto ck = mgr.current_sdxl_checkpoint(); ck && ck->vae.has_value()) {
            vae_identity  = &ck->vae.value();
            vae_qualifier = "embedded";
        }
        if (vae_identity) {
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
    VRAMReservation vram_hold;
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
        torch::cuda::synchronize(mgr.device().index());
    }
    report_active_stage(decode_device, PipelineStage::Decoding);

    torch::Tensor img;
    // Local (same-device) VAE decode. Runs on mgr's own runner thread, so its
    // OOM recovery (which may evict this device's registry entries) is safe.
    // Used both for the direct local path AND as the fallback when a cross-GPU
    // aux decode OOMs — cross-GPU recovery must NOT evict the sibling's
    // in-flight modules from a foreign thread (data race / UAF), so it degrades
    // to this local path instead.
    auto do_local_decode = [&]() {
        auto vae_ref = mgr.get_vae();
        auto z_for_vae = (x_latent.to(torch::kFloat32) / kSDXLScalingFactor);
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
            StagePeakMeter::Probe probe(
                *mgr.card().peaks(),
                StagePeakMeter::Key{"sdxl:vae_decode",
                                    hash_shape({cur_T, cur_B})});
            auto result = with_oom_recovery(
                mgr.device(), mgr.card(),
                std::unordered_set<ledger::Token>{mgr.token_vae()},
                [&]{
                    return tiled_vae_decode(vae_ref, z_for_vae,
                                            cur_T, tile_overlap, cur_B);
                });
            if (mgr.device().is_cuda()) {
                c10::cuda::CUDAGuard g(mgr.device());
                torch::cuda::synchronize(mgr.device().index());
            }
            probe.sample();
            return result;
        };
        // Reduce (T, B) on OOM. Returns false when nothing left to try.
        auto reduce_config = [&]() -> bool {
            if (cur_B > 1) { cur_B = std::max(1, cur_B / 2); return true; }
            if (cur_T == 0) { cur_T = 64; return true; }   // no-tile → tile
            if (cur_T > 32) { cur_T /= 2; return true; }
            return false;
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
                if (!is_cuda_oom(e) || !reduce_config()) throw;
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
        auto x_latent_aux = x_latent.to(decode_device, /*non_blocking=*/true);
        if (decode_device.is_cuda()) {
            c10::cuda::CUDAGuard g(decode_device);
            torch::cuda::synchronize(decode_device.index());
        }
        const auto ms_xfer = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_xfer_start).count();
        spdlog::info("vae-aux: latent {:.1f} KiB transferred {} → {} in {:.1f} ms",
                     (x_latent.numel() * x_latent.element_size()) / 1024.0,
                     mgr.device().str(), decode_device.str(), ms_xfer);

        // The card the DECODE runs on -- may differ from the manager's card
        // (cross-GPU VAE). Falls back to the manager's own card when the decode
        // device has no ledger, exactly as before.
        Gpu& aux_card = Gpus::instance().card(decode_device.index()).has_ledger()
                            ? Gpus::instance().card(decode_device.index())
                            : mgr.card();
        // Peak meter of the card the DECODE runs on -- may differ from the
        // manager's (cross-GPU VAE). Falls back to the manager's own card when
        // the decode device has no ledger, exactly as the registry form did.
        auto* aux_peaks = aux_card.peaks();
        if (!aux_peaks) aux_peaks = mgr.card().peaks();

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

        // Cross-GPU we'd rather clamp tile_batch to 1 — the target was
        // chosen because it has more free VRAM, not because it's gigantic.
        const int aux_tile_batch = 1;

        StagePeakMeter::Probe probe(
            *aux_peaks,
            StagePeakMeter::Key{"sdxl:vae_decode",
                                hash_shape({sdxl_tile_size, aux_tile_batch})});
        bool aux_ok = false;
        try {
            // allow_eviction=false: this runs on mgr's runner thread but
            // targets the SIBLING device's registry. Evicting that device's
            // in-flight UNet/CLIP/VAE from this foreign thread is a data race /
            // UAF on the sibling runner's live modules. So aux recovery only
            // drains the caching allocator; on a real OOM it propagates and we
            // fall back to a LOCAL decode (eviction under the owning thread is
            // safe).
            img = with_oom_recovery(
                decode_device, aux_card,
                std::unordered_set<ledger::Token>{handle.token},
                [&]{
                    return tiled_vae_decode(handle.model, z_for_vae,
                                             sdxl_tile_size,
                                             tile_overlap, aux_tile_batch);
                },
                /*allow_eviction=*/false);
            if (decode_device.is_cuda()) {
                c10::cuda::CUDAGuard g(decode_device);
                torch::cuda::synchronize(decode_device.index());
            }
            probe.sample();
            // The cross-GPU aux path hard-codes batch 1, but only do_local_decode
            // wrote sdxl_tile_batch back — so the summary below named the
            // SELECTOR's batch for a decode that ran at 1, misleading anyone
            // tuning vae_tile_batch from wall-time correlations. (sdxl_tile_size
            // needs no fixup: the aux path does honour it.)
            sdxl_tile_batch = aux_tile_batch;
            aux_ok = true;
        } catch (const std::exception& e) {
            if (!is_cuda_oom(e)) throw;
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
            img = img.to(mgr.device(), /*non_blocking=*/true);
            if (mgr.device().is_cuda()) {
                c10::cuda::CUDAGuard g(mgr.device());
                torch::cuda::synchronize(mgr.device().index());
            }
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
    spdlog::info("vae img: mean={:.4f} std={:.4f} min={:.4f} max={:.4f}",
                 img.mean().item<float>(), img.std().item<float>(),
                 img.min().item<float>(), img.max().item<float>());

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
//     ComponentManager from here).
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
    ComponentManager& mgr,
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
            torch::cuda::synchronize(esrgan_dev.index());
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
    const bool esrgan_ledger = esrgan_card.has_ledger();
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
    std::unordered_set<ledger::Token> keep;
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
    ComponentManager& mgr,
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
    std::vector<ledger::Token> pre_evict_tokens;
    std::size_t selector_peak_bytes = 0;
    if (sdxl_tile_size <= 0 && encode_dev.is_cuda() && encode_dev == mgr.device()) {
        const int in_h = static_cast<int>(img01.size(2));
        const int in_w = static_cast<int>(img01.size(3));
        auto choice = pick_vae_tile_encode(
            Gpus::instance().card(mgr.device().index()),
            Gpus::instance().card(mgr.device().index()).ledger_free_vram(),
                                                 // DRIVER truth (cudaMemGetInfo): what a fresh
                                                 // cudaMalloc can actually get contiguously, so a
                                                 // fragmented reserved-but-free pool can't over-credit
            in_h, in_w,
            enc_tile_batch,
            /*active_tokens=*/{mgr.token_vae()});
        sdxl_tile_size  = choice.tile_size;
        enc_tile_batch  = choice.tile_batch;
        pre_evict_tokens = std::move(choice.components_to_evict);
        selector_peak_bytes = choice.predicted_peak_bytes;
    }

    // ONE authority: transient = max(measured_max, formula_seed). Selector's
    // (transient-only) peak is the seed when it ran; otherwise the decode
    // formula, which is ≥ the lighter encode peak so it's a safe upper bound.
    // measured MAX ratchets. No 400 MiB re-derivation, no 1400 MiB heuristic.
    const StagePeakMeter::Key enc_key{
        "sdxl:vae_encode", hash_shape({sdxl_tile_size, enc_tile_batch})};
    const std::size_t enc_formula_seed = selector_peak_bytes > 0
        ? selector_peak_bytes
        : cost_formulas::sdxl_vae_decode_activation_bytes(
              static_cast<int>(img01.size(2)) / 8, static_cast<int>(img01.size(3)) / 8,
              sdxl_tile_size, enc_tile_batch, c10::kHalf);
    const std::size_t exact_vae_weights_enc = mgr.real_size_for(ComponentKind::VAE);
    const auto enc_cost = vram_cost::resolve(
        *mgr.card().peaks(), enc_key, enc_formula_seed, exact_vae_weights_enc);
    const std::size_t encode_act_bytes = enc_cost.transient_bytes;

    auto img_pm1 = img01.mul(2.0f).sub(1.0f);

    // Held across the encode below (which runs outside this if-block).
    VRAMReservation vram_hold;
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
            torch::cuda::synchronize(mgr.device().index());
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
                // Probe the real peak so vram_cost::resolve ratchets future
                // encode reservations to measured reality (key matches the
                // predict key built above on the no-reduction path).
                StagePeakMeter::Probe probe(
                    *mgr.card().peaks(),
                    StagePeakMeter::Key{"sdxl:vae_encode",
                                        hash_shape({cur_T, cur_B})});
                z_mean = tiled_vae_encode_mean(vae_ref, img_pm1,
                                                /*tile=*/cur_T,
                                                /*overlap=*/tile_overlap,
                                                /*tile_batch=*/cur_B);
                if (mgr.device().is_cuda()) {
                    c10::cuda::CUDAGuard g(mgr.device());
                    torch::cuda::synchronize(mgr.device().index());
                }
                probe.sample();
                done = true;
            } catch (const c10::OutOfMemoryError& e) {
                if (!reduce_config()) throw;
                spdlog::warn("[{}] VAE encode OOM — fallback to tile={} batch={}",
                             mgr.device().str(), cur_T, cur_B);
                c10::cuda::CUDAGuard g(mgr.device());
                c10::cuda::CUDACachingAllocator::emptyCache();
            } catch (const c10::Error& e) {
                if (!is_cuda_oom(e) || !reduce_config()) throw;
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
            torch::cuda::synchronize(mgr.device().index());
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
        torch::cuda::synchronize(encode_dev.index());
    }
    auto enc_t1 = std::chrono::steady_clock::now();
    spdlog::info("hires-fix VAE.encode: {} ms on {}",
                 std::chrono::duration_cast<std::chrono::milliseconds>(enc_t1 - enc_t0).count(),
                 encode_dev.str());

    return (z_mean * kSDXLScalingFactor).to(out_dtype);
}

}  // namespace foxburrow
