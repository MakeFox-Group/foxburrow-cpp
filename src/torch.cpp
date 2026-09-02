#include "foxburrow/torch.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/scheduler.hpp"        // gpu_op_allowed
#include "foxburrow/video_preemption.hpp"
#include "foxburrow/work_queue.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <limits>
#include <set>
#include <mutex>
#include <unordered_map>
#include <chrono>

namespace foxburrow {

std::size_t capable_online_cards(const std::string& op_tag) {
    if (!Gpus::initialised() || op_tag.empty())
        return std::numeric_limits<std::size_t>::max();  // small ops: anywhere
    std::size_t n = 0;
    std::set<int> counted;   // physical cards, not lanes
    auto& g = Gpus::instance();
    for (std::size_t i = 0; i < g.lane_count(); ++i) {
        auto& card = g.lane(static_cast<int>(i)).card();
        if (card.power_status() != Gpu::Power::Online) continue;
        if (!counted.insert(card.cuda_index()).second) continue;
        if (gpu_op_allowed(static_cast<int>(i), op_tag)) ++n;
    }
    return n;
}

// The job's scarcity = the MIN capable-card count over ALL its non-terminal
// stages' ops (audit C9: the instantaneous Running stage alone made a video
// job between stages read as infinitely-capable and killable — its scarcest
// PENDING stage is what actually cannot re-route). SIZE_MAX only when the
// job genuinely has no tagged non-terminal stages.
static std::size_t job_scarcity_of(WorkQueue& wq, const JobId& job) {
    std::size_t scarcest = std::numeric_limits<std::size_t>::max();
    for (const auto& s : wq.stages_of(job)) {
        if (!s) continue;
        const auto st = s->state();
        if (st == StageState::Done || st == StageState::Failed
            || st == StageState::Cancelled) continue;
        scarcest = std::min(scarcest, capable_online_cards(s->op_tag()));
    }
    return scarcest;
}

std::size_t torch_card(int dev, const JobId& own_job,
                       const std::string& own_op, bool* denied) {
    if (denied) *denied = false;
    // STORM BRAKE (canary 2026-09-01): 20 torches in 3 minutes fratricided
    // every job on the split 5090 and ended in a dead CUDA context. The
    // TorchLedger's futility proof cannot see ACROSS jobs — each newly
    // arriving refused job carries a fresh (job,stage) stamp, so a cascade
    // is one fresh grant per victim wave. A torch is a card-wide reset; two
    // inside one minute means the first one's premise was wrong, and the
    // honest move is the reassign the callers already fall back to. R2 is
    // delayed by at most the window, never denied.
    {
        static std::mutex mu;
        static std::unordered_map<int, std::chrono::steady_clock::time_point> last;
        constexpr auto kTorchCooldown = std::chrono::seconds(60);
        std::lock_guard lk(mu);
        const auto now = std::chrono::steady_clock::now();
        auto it = last.find(dev);
        if (it != last.end() && now - it->second < kTorchCooldown) {
            // ERROR, not warn (owner ruling 2026-09-01): this brake exists as
            // a dead-man's backstop and must NEVER fire in real life — a hit
            // means eviction failed to make room twice inside one minute,
            // which is itself the defect to root-cause. Loud so every watch
            // catches it.
            spdlog::error("[torch] dev={} TORCH COOLDOWN HIT — last torch {}s "
                         "ago (cooldown {}s): a second torch this soon is a "
                         "cascade, not a rescue; caller reassigns instead. "
                         "THIS LINE FIRING IS A BUG — find why eviction could "
                         "not make room",
                         dev,
                         std::chrono::duration_cast<std::chrono::seconds>(
                             now - it->second).count(),
                         std::chrono::duration_cast<std::chrono::seconds>(
                             kTorchCooldown).count());
            if (denied) *denied = true;
            return 0;
        }
        last[dev] = now;
    }
    auto& wq = WorkQueue::instance();
    VideoPreemption::instance().arm(dev, /*grace_ms=*/0);   // fence the bot out
    const std::size_t own_cards = capable_online_cards(own_op);
    std::size_t killed = 0;
    for (const auto& j : wq.list_jobs()) {
        if (!j || j->id() == own_job) continue;
        // home_gpu() is a LANE index; dev is a CUDA ORDINAL. Comparing them
        // raw killed jobs on the WRONG CARD on any split/multi-card host
        // (audit F3, critical). Map through the lane table, always.
        const int h = j->home_gpu();
        if (h < 0
            || h >= static_cast<int>(Gpus::instance().lane_count())
            || Gpus::instance().lane(h).card().cuda_index() != dev) continue;
        const auto st = j->state();
        if (st == JobState::Done || st == JobState::Failed
            || st == JobState::Cancelled) continue;
        // STALE-CHARGE PROTECTION (gate #3): a peer whose RUNNING stage
        // executes on a DIFFERENT card is only a book entry here — killing
        // it destroys progress elsewhere and frees nothing physical the
        // residency strip below does not already take.
        if (const int el = wq.job_running_exec_gpu(j->id());
            el >= 0 && el < static_cast<int>(Gpus::instance().lane_count())
            && Gpus::instance().lane(el).card().cuda_index() != dev) {
            spdlog::info("[torch] dev={} sparing peer job {} — its running "
                         "stage executes on cuda:{} (book charge only here)",
                         dev, j->id(),
                         Gpus::instance().lane(el).card().cuda_index());
            continue;
        }
        // Scarcity protection, MEASURED: a peer strictly SCARCER than us
        // (fewer online cards can run its op) survives — killing it does
        // not re-queue, it destroys. Ties and everything else are killable:
        // they re-route in seconds (the R2 accepted cost).
        if (job_scarcity_of(wq, j->id()) < own_cards)
            continue;
        spdlog::warn("[torch] dev={} DESTROYING peer job {} — accepted work "
                     "outranks it here; it re-queues as capacity",
                     dev, j->id());
        try {
            // OOM-worded so the bot's capacity route re-queues cap-exempt —
            // the proven reassign path, now actually effective because
            // on_job_failed marks running stages Failed (the kill unwinds).
            wq.on_job_failed(j->id(),
                "won't fit on cuda:" + std::to_string(dev)
                + " (torched so accepted work could run; this work "
                  "re-routes) — reassign");
        } catch (const std::exception& x) {
            spdlog::error("[torch] dev={} kill of {} threw: {}",
                          dev, j->id(), x.what());
        }
        ++killed;
    }
    // QUIESCE BEFORE THE STRIP (glucose 2026-09-02 05:58 context death):
    // the kills above unwound the victims' C++ handles, so holders_on
    // reads 0 — but their kernels are still QUEUED on the device, and
    // stripping residency now vacates weight spans a mid-flight DiT is
    // reading; the reap re-serves them under the live kernel and the
    // context dies sticky (cudaErrorUnknown on every later op until
    // restart — 4 user-fatal jobs). One bounded device sync makes the
    // strip's CPU-side liveness verdict true on the GPU as well. This is a
    // correctness wait on in-flight kernels, not a policy sleep (R1); it
    // is bounded by one kernel queue. A sync error means the context is
    // ALREADY dying — proceed, the runner's sticky-fault offline handles
    // that card.
    {
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess) { prev = -1; cudaGetLastError(); }
        if (prev != dev && cudaSetDevice(dev) != cudaSuccess) cudaGetLastError();
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaGetLastError();
            spdlog::error("[torch] dev={} post-kill device sync failed — "
                          "context already unhealthy; stripping anyway", dev);
        }
        if (prev >= 0 && prev != dev && cudaSetDevice(prev) != cudaSuccess)
            cudaGetLastError();
    }
    // Strip residency, POLICY PINS INCLUDED (R2: "evict every resident incl.
    // policy pins"). Stage pins of just-killed peers lift as their stages
    // unwind; the caller's retry ladder sweeps those the moment they free —
    // nothing here sleeps waiting for them (R1).
    auto& card = Gpus::instance().card(dev);
    std::size_t freed = 0;
    std::size_t rows_gone = 0, rows_declined = 0;
    if (card.has_residency()) {
        for (const auto& s : card.residency_snapshot()) {
            // Strip POLICY pins with the policy flag so the slot's
            // policy_pins_ count round-trips (audit C4: the non-policy unpin
            // left policy_pins_ > 0 forever, poisoning the ceiling). Stage
            // pins of SURVIVING jobs are left alone — unload_model declines
            // them, killed peers' pins lift at their P1 boundary, and the
            // caller's retry sweep reclaims those bytes the moment they free.
            if (s.policy_pinned) card.pin_model(s.token, false, /*policy=*/true);
            bool fg = false;
            freed += card.unload_model(s.token, &fg);
            // Tri-state, not bytes (audit M3): a zero-byte row that was
            // GRANTED is gone, not declined — the whole point of this split
            // is that the line be trustworthy.
            if (fg) ++rows_gone; else ++rows_declined;
        }
    }
    // REAP THE SLOTS THE STRIP JUST EMPTIED (root-cause D6). unload_model /
    // evict_tenant release a slot's TENANT; the span stays until a reap
    // vacates it, so without this the bytes the torch just freed were
    // invisible to admissible_bytes() and to idle_bytes() below — the flush
    // that follows then reported nothing to yield. make_room reaps after
    // every eviction for exactly this reason; the torch was the one reclaim
    // site that did not.
    if (auto* ar = fb::FbCudaAllocator::instance().arena(dev))
        (void)ar->reap_free_slots();
    // Stock/caches to the driver — the flush half of "reset". Full software
    // teardown, NEVER cudaDeviceReset (daemon-fatal under libtorch).
    //
    // NO BLANKET YIELD (D6): yield_to_driver stays the demand-driven rescue
    // for out-of-arena consumers (NVENC, cuBLAS/cuDNN, cubin loads) on the
    // path that measures a foreign shortfall. Firing it here decommitted the
    // granules this torch just recovered and handed them to the driver, so
    // the accepted work the torch exists to seat had to RE-COMMIT them —
    // 81,388 MiB donated across 18 torch-timestamped yields on a 32 GiB
    // card during the 2026-09-01 canary, while 3-25 MiB asks were refused.
    try {
        fb::FbCudaAllocator::instance().emptyStockCache();
    } catch (const std::exception& e) {
        spdlog::error("[torch] dev={} flush failed: {}", dev, e.what());
    }
    // Self-reporting (fix 8c): "0 MiB residency dropped" was the single most
    // misleading line of the canary incident — it reads as "the table was
    // empty" when it meant "every row refused". Name the split.
    spdlog::warn("[torch] dev={} TORCHED: {} peer(s) killed, {:.0f} MiB "
                 "residency dropped ({} row(s) gone, {} DECLINED) — the "
                 "accepted work runs next",
                 dev, killed, freed / (1024.0 * 1024.0),
                 rows_gone, rows_declined);
    return freed;
}

}  // namespace foxburrow
