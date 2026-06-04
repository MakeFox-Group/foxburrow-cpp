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
    void                  record_request(const std::string& label);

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

    void prune_locked(const std::string& label,
                      std::deque<std::chrono::steady_clock::time_point>& q);

    mutable std::mutex mu_;
    std::unordered_map<std::string,
                       std::deque<std::chrono::steady_clock::time_point>> q_;

    EventBus*    bus_ = nullptr;
    SubscriberId sub_ = 0;
};

}  // namespace foxburrow
