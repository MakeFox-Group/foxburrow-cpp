#include "foxburrow/torch.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/scheduler.hpp"        // gpu_op_allowed
#include "foxburrow/video_preemption.hpp"
#include "foxburrow/work_queue.hpp"

#include <spdlog/spdlog.h>

#include <limits>
#include <set>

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

// The Running stage's op tag for a job, "" if none — the measurement input
// for the scarcity comparison below. Derived, never stored on the job.
static std::string running_op_tag_of(WorkQueue& wq, const JobId& job) {
    for (const auto& s : wq.stages_of(job)) {
        if (!s) continue;
        if (s->state() == StageState::Running) return s->op_tag();
    }
    return {};
}

std::size_t torch_card(int dev, const JobId& own_job,
                       const std::string& own_op) {
    auto& wq = WorkQueue::instance();
    VideoPreemption::instance().arm(dev, /*grace_ms=*/0);   // fence the bot out
    const std::size_t own_cards = capable_online_cards(own_op);
    std::size_t killed = 0;
    for (const auto& j : wq.list_jobs()) {
        if (!j || j->id() == own_job || j->home_gpu() != dev) continue;
        const auto st = j->state();
        if (st == JobState::Done || st == JobState::Failed
            || st == JobState::Cancelled) continue;
        // Scarcity protection, MEASURED: a peer strictly SCARCER than us
        // (fewer online cards can run its op) survives — killing it does
        // not re-queue, it destroys. Ties and everything else are killable:
        // they re-route in seconds (the R2 accepted cost).
        if (capable_online_cards(running_op_tag_of(wq, j->id())) < own_cards)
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
    // Strip residency, POLICY PINS INCLUDED (R2: "evict every resident incl.
    // policy pins"). Stage pins of just-killed peers lift as their stages
    // unwind; the caller's retry ladder sweeps those the moment they free —
    // nothing here sleeps waiting for them (R1).
    auto& card = Gpus::instance().card(dev);
    std::size_t freed = 0;
    if (card.has_residency()) {
        for (const auto& s : card.residency_snapshot()) {
            if (s.pinned) card.pin_model(s.token, false);
            freed += card.unload_model(s.token);
        }
    }
    // Pools/stock/caches to the driver — the flush half of "reset". Full
    // software teardown, NEVER cudaDeviceReset (daemon-fatal under libtorch).
    try {
        fb::FbCudaAllocator::instance().emptyStockCache();
        if (auto* ar = fb::FbCudaAllocator::instance().arena(dev))
            (void)ar->yield_to_driver(ar->idle_bytes());   // ALL idle, computed
    } catch (const std::exception& e) {
        spdlog::error("[torch] dev={} flush failed: {}", dev, e.what());
    }
    spdlog::warn("[torch] dev={} TORCHED: {} peer(s) killed, {:.0f} MiB "
                 "residency dropped — the accepted work runs next",
                 dev, killed, freed / (1024.0 * 1024.0));
    return freed;
}

}  // namespace foxburrow
