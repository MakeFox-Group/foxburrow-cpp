#pragma once

// with_oom_recovery — wraps a GPU forward in an escalating recovery loop
// that MUST either succeed or throw a clean error; never hangs.
//
// Escalation order on CUDA OOM (each step retries `body()` after):
//   0. (no recovery; first attempt)
//   1. emptyCache  — drain PyTorch's caching allocator. Fixes the
//                    fragmentation pattern where freed blocks aren't
//                    released to the driver (e.g. /upscale residue).
//   2. recover_one_oom + emptyCache, looped — evict registry entries
//                    one at a time (LRU non-active non-pinned) until
//                    nothing remains evictable.
//   3. hard_teardown — drop EVERY non-pinned non-active entry on this
//                    device, then emptyCache. Used as a last-resort
//                    defrag: forces any cache that's been hoarding
//                    persistent allocator scratch to release. Next
//                    request reloads from pinned host memory in
//                    ~450 ms per model — cheap insurance.
//   4. Final retry fails → re-throw so the worker marks the job FAILED.
//
// At every step the retry count is bounded; the function returns or
// throws within a fixed number of body() invocations. There is no
// infinite-loop path.
//
// `active` is the set of tokens the caller currently NEEDS resident
// (e.g. the UNet during a denoise step). Recovery will never unload
// these. Pass an empty set if all resident entries are evictable.
//
// Usage:
//
//   const auto active = std::unordered_set<ledger::Token>{unet_token};
//   auto result = with_oom_recovery(device, registry, active, [&]{
//       return unet->forward(x, t, ctx);
//   });

#include "foxburrow/gpus.hpp"
#include "foxburrow/vram_ledger.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/util/Exception.h>
#include <spdlog/spdlog.h>

#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace foxburrow {

// Detect whether an exception is a CUDA-OOM. libtorch raises
// c10::OutOfMemoryError but in practice many places throw c10::Error
// with the OOM string in the .what(). Match on both.
inline bool is_cuda_oom(const std::exception& e) {
    const std::string what = e.what();
    return what.find("CUDA out of memory") != std::string::npos ||
           what.find("cudaErrorMemoryAllocation") != std::string::npos ||
           what.find("CUDACachingAllocator") != std::string::npos ||
           // cuBLAS / cuDNN can't allocate their handle/workspace when the card
           // is out of free VRAM — same root cause as a plain OOM, so route it
           // through the same evict-and-retry ladder instead of hard-failing the
           // job. The prod cublasCreate flood was exactly this class (the message
           // reads "CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)").
           what.find("CUBLAS_STATUS_ALLOC_FAILED") != std::string::npos ||
           what.find("CUDNN_STATUS_ALLOC_FAILED") != std::string::npos ||
           what.find("cublasCreate") != std::string::npos;
}

namespace detail {

// Single-step empty_cache. Cheap and idempotent.
inline void drain_cache(torch::Device device) {
    if (!device.is_cuda()) return;
    c10::cuda::CUDAGuard g(device);
    c10::cuda::CUDACachingAllocator::emptyCache();
}

// TERMINAL OOM hook — set once by the Dispatcher at startup. Given a CUDA device, it frees ALL model
// VRAM the daemon holds there: invalidate_loaded() on every pipeline (UNet/CLIP/VAE/LoRA unloaded +
// their cache entries dropped + emptyCache), returning bytes freed. This is exactly the memory phases
// 1-3 deliberately PROTECT (the active model), owned by the worker's cached pipeline OUTSIDE the
// registry's teardown reach — so it must be dropped at the terminal step or the card wedges forever.
// MUST run on the device's own runner thread (the only thread allowed to touch the worker's pipeline
// maps); phase-4 and the runner backstop both run there. Set-once before any OOM → no lock needed.
// `logical_lane` identifies WHICH lane is calling (GPU-split: several logical lanes
// share one cuda device, each with its own runner thread). The hook drops the calling
// lane's pipelines inline — safe, we are on its thread — and hands peer lanes a marker
// they honour on their OWN thread, since touching a peer's pipeline maps from here
// would race its in-flight forward. -1 = caller unknown → no lane is touched inline.
inline std::function<std::size_t(torch::Device, int)>& drop_all_pipelines_hook() {
    static std::function<std::size_t(torch::Device, int)> hook;
    return hook;
}
inline std::size_t drop_all_pipelines(torch::Device device, int logical_lane = -1) {
    auto& h = drop_all_pipelines_hook();
    return h ? h(device, logical_lane) : 0;
}

}  // namespace detail

// `allow_eviction` (default true) controls whether phases 2/3 may evict
// registry entries. Pass false when running recovery against a FOREIGN
// device's registry from a thread that does not own that device's runner
// (e.g. cross-GPU aux VAE decode / ESRGAN upscale): evicting that device's
// in-flight UNet/CLIP/VAE from another thread is a data race / UAF on the
// owning runner's live modules. With allow_eviction=false, on OOM the body
// only drains the caching allocator (phase 1) and then propagates the OOM —
// the caller is expected to fall back to a local (same-device) path where
// eviction under the owning thread is safe.
template <typename F>
auto with_oom_recovery(torch::Device device,
                       Gpu& card,
                       const std::unordered_set<ledger::Token>& active,
                       F&& body,
                       bool allow_eviction = true) -> decltype(body())
{
    // Bound on individual recovery loops. The OUTER loop walks through
    // the escalation phases; the INNER loop bounds the per-entry
    // recover_one_oom phase to entries_count + slack so we can't spin.
    constexpr int kPerEntryEvictionCap = 64;

    // Phase tracker for log clarity and progression. The phases are:
    //   0 → first attempt, no recovery yet
    //   1 → drained cache once
    //   2 → in per-entry eviction loop
    //   3 → did hard_teardown
    //   4 → exhausted; propagate
    int phase = 0;
    int per_entry_attempts = 0;
    bool drained_once = false;
    bool teardown_once = false;

    auto on_oom = [&](const std::exception& e, int attempt) -> void {
        // Decide the next escalation step. Logged at warn so a single
        // grep gives the full recovery trace.
        if (!drained_once) {
            drained_once = true;
            phase = 1;
            spdlog::warn("[{}] OOM caught (attempt {}, phase 1: empty_cache) — {}",
                         device.str(), attempt, e.what());
            detail::drain_cache(device);
            return;
        }
        if (allow_eviction
            && card.has_evictable(active)
            && per_entry_attempts < kPerEntryEvictionCap)
        {
            ++per_entry_attempts;
            phase = 2;
            const auto freed = card.recover_one_oom(active);
            if (freed == 0) {
                spdlog::warn("[{}] OOM phase-2: recover_one_oom freed 0 — "
                             "escalating to hard_teardown",
                             device.str());
            } else {
                spdlog::warn("[{}] OOM phase-2 (attempt {}, evict #{}) freed "
                             "{:.1f} MiB; retrying",
                             device.str(), attempt, per_entry_attempts,
                             freed / (1024.0 * 1024.0));
                detail::drain_cache(device);
                return;
            }
        }
        if (allow_eviction && !teardown_once) {
            teardown_once = true;
            phase = 3;
            spdlog::error("[{}] OOM phase-3: HARD TEARDOWN — dropping all "
                          "non-active non-pinned components and draining "
                          "caching allocator",
                          device.str());
            card.hard_teardown(active);
            return;
        }
        // Phases exhausted — spec §8 demands "any error on a GPU advertises
        // the GPU offline → makefoxsrv re-queues → self-corrects → advertises
        // online when probe passes". Wire that here BEFORE rethrowing so
        // GpuOffline fires once per unrecoverable OOM (Gpu::go_offline is
        // idempotent on same state — subsequent OOMs don't republish).
        phase = 4;
        // TERMINAL: phases 1-3 deliberately protected the ACTIVE model — but it's owned by the
        // worker's cached pipeline, OUTSIDE the registry's teardown reach, and it's the exact VRAM
        // we're stuck on (the OOMing job's UNet). Drop ALL pipelines on this card now
        // (invalidate_loaded frees UNet/CLIP/VAE/LoRA + drops their cache entries + emptyCache) so the
        // card ACTUALLY frees. Without this the recovery probe can never reclaim live tensors and the
        // card wedges forever (the original incident). The hook runs on this runner thread → safe.
        // No lane id to give: this helper takes a Gpu&, not a Lane&, and several
        // of its callers (the cross-GPU ESRGAN/VAE and caption paths) genuinely
        // run off no lane at all. With ONE lane per card the hook infers the
        // caller and frees inline; under GPU-split it cannot, so it MARKS every
        // lane and frees nothing here — each lane then honours its marker on its
        // own runner thread at the next ensure_pipeline, and the runner's own
        // catch does the lane-correct drop immediately after phase 4 rethrows.
        //
        // The log says which of those happened. It used to claim "dropped ALL
        // pipelines (freed 0.0 MiB)" unconditionally, which under split reported
        // work it had not done.
        const std::size_t term_freed = detail::drop_all_pipelines(device);
        detail::drain_cache(device);
        spdlog::error("[{}] OOM unrecoverable (drained={}, evicts={}, teardown=done) — {}, "
                      "marking GPU offline + starting recovery probe "
                      "(which can now reclaim and bring it back)",
                      device.str(), drained_once, per_entry_attempts,
                      term_freed > 0
                          ? fmt::format("dropped ALL pipelines inline (freed {:.1f} MiB)",
                                        term_freed / (1024.0 * 1024.0))
                          : std::string("every lane on this card MARKED to drop its "
                                        "pipelines on its own runner thread (nothing "
                                        "freed inline from here)"));
        if (device.is_cuda() && Gpus::initialised()) {
            try {
                // Resolve by PHYSICAL cuda_index, not by subscripting Gpus with it:
                // Gpus is indexed by LOGICAL lane, and with GPU-split several lanes share
                // one cuda ordinal — so Gpus[device.index()] could offline a DIFFERENT
                // card's lane while leaving the OOMing one in rotation. Every lane on the
                // faulting physical card is affected (they share its VRAM), so offline
                // them all; identical to the old behaviour when the card is not split.
                std::vector<Gpu*> lanes;
                for (auto* cand : Gpus::instance().all())
                    if (cand && cand->cuda_index() == device.index()) lanes.push_back(cand);
                for (auto* lp : lanes) {
                auto& g = *lp;
                // announce=FALSE. An exhausted OOM is a SOFTWARE condition on ONE card, not a
                // hardware fault on the burrow. Announcing publishes GpuOffline, which the bot
                // turns into MarkBurrowDown (FoxBurrowWorker.OnGpuOffline) — dropping the WS and
                // SetError-requeueing every job on every HEALTHY card too. On a 9-GPU burrow that
                // is a 1-bad-card → 9-cards-down amplification, and because the card re-OOMs as
                // soon as it takes work again it becomes a flap loop: prod saw 51 burrow-downs and
                // 128 WS disconnects in 3 hours, with 8 idle GPUs and a 65-job backlog.
                // gpu_runner.cpp already draws this exact line (announce=hardware) and its comment
                // says OOM must never take this path at all. Local-only offline: the scheduler
                // skips non-Online cards, the recovery probe re-onlines this one when the
                // allocator settles, and the bot just sees reduced capacity on the next
                // status_update. The in-flight stage is re-pooled by the runner, not failed.
                g.go_offline("OOM exhausted (drain + per-entry evict + "
                             "hard_teardown all failed)",
                             /*announce=*/false);
                // Start the probe so the card auto-recovers when the
                // driver/allocator state settles. No-op if already running.
                g.start_recovery_probe();
                }   // per-lane loop
            } catch (...) {
                // Best effort — singleton race during shutdown shouldn't
                // suppress the original OOM throw.
            }
        }
        throw;  // re-throws the currently-handled exception
    };

    // Outer attempt loop. Hard cap on total attempts so even pathological
    // inputs (e.g. activation budget > total VRAM) can't loop forever.
    constexpr int kMaxAttempts = kPerEntryEvictionCap + 8;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        try {
            return body();
        } catch (const c10::OutOfMemoryError& e) {
            on_oom(e, attempt + 1);
        } catch (const c10::Error& e) {
            if (!is_cuda_oom(e)) throw;
            on_oom(e, attempt + 1);
        } catch (const std::runtime_error& e) {
            if (!is_cuda_oom(e)) throw;
            on_oom(e, attempt + 1);
        }
    }
    // Bounded escape: surface the OOM cleanly to the caller. The next
    // body() call will OOM one more time and propagate. NEVER reached
    // unless something is genuinely unfittable.
    spdlog::error("[{}] OOM recovery: max attempts ({}) hit; final body() "
                  "call will throw",
                  device.str(), kMaxAttempts);
    return body();
}

}  // namespace foxburrow
