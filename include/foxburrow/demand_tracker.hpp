// DemandTracker — decay-weighted per-model demand counter.
//
// Mirrors the bot-side FoxModelDemand: each record_request() bumps a
// per-model timestamp queue; demand() returns the sum of
// exp(-age_min / half_life_min) across the window. Drives:
//   - Eviction scoring frequency_factor (consult on every reserve_for)
//   - PinnedHostCache bilateral-mirror trigger (crosses threshold →
//     mirror to other NUMA node; drops below threshold/2 → drop mirror)
//   - Reused-likelihood signal for the cross-NUMA + cross-GPU placer
//
// Inputs: local job submissions (every WorkQueue::submit fires
// record_request via the EventBus) AND optional bot-side hints
// (DemandHint events from BurrowWorker).

#pragma once

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/model.hpp"

#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class DemandTracker {
public:
    // Singleton. Lazy init.
    static DemandTracker& instance();
    static void           reset_for_tests();

    // Wire to an EventBus so any subsystem that publishes
    // DemandUpdated automatically lands here. Idempotent; second call
    // replaces the subscription.
    void                  attach(EventBus& bus);
    void                  detach();

    // Record a request for `label`. The label is opaque to the
    // tracker — typically a model file stem. The tracker keys on
    // string equality.
    //
    // `weight` records N requests AT THE SAME INSTANT as a single entry, which
    // is what a bot-side "N more of these are coming" hint actually means. It
    // must not be a loop trip count: the hint's weight is raw wire data, and N
    // identical time_points decay identically, so the deque entries were pure
    // duplication — one peer integer became N mutex acquisitions and N deque
    // pushes on the single EventBus dispatcher thread, blocking every other
    // subscriber including the JobDone handlers that release lane slots.
    void                  record_request(const std::string& label,
                                         double weight = 1.0);

    // Decay-weighted demand. exp(-age_min / half_life_min); half-life
    // is 5 minutes by default; window is 15 minutes (older records
    // pruned).
    double                demand(const std::string& label) const;

    // Top-N labels by demand (descending). Useful for the
    // PinnedHostCache mirror policy and for /api/v1/status surfaces.
    std::vector<std::pair<std::string, double>> top(std::size_t n) const;

    // Drop every label whose entire timestamp window has expired. Bounds
    // q_ for labels that were recorded but never re-queried via demand()
    // (the only other prune path). Cheap; driven periodically by the
    // SchedulerDriver maintenance tick.
    void                  prune_all();

    // Test introspection.
    std::size_t           tracked_label_count() const;

private:
    DemandTracker() = default;

    static constexpr std::chrono::minutes  kDemandWindow{15};
    static constexpr double                kHalfLifeMinutes = 5.0;
    // Ceiling on a single recorded weight. Demand is a RANKING signal — it
    // orders eviction candidates and triggers the NUMA mirror — so a hint far
    // beyond any real queue depth cannot make the ordering more correct, it can
    // only let one wire value dominate every other label for the whole window.
    static constexpr double                kMaxRecordWeight = 1024.0;

    // One recording instant and how many requests it stands for. Carrying the
    // count here is what lets a weighted hint be O(1) instead of O(weight):
    // entries at the same instant have the same decay factor, so summing
    // `count * 2^(-age/half_life)` is exactly what N separate entries gave.
    struct Entry {
        std::chrono::steady_clock::time_point at;
        double                                count = 1.0;
    };

    void prune_locked(const std::string& label, std::deque<Entry>& q);

    mutable std::mutex mu_;
    std::unordered_map<std::string, std::deque<Entry>> q_;

    EventBus*    bus_ = nullptr;
    SubscriberId sub_ = 0;
};

}  // namespace foxburrow
