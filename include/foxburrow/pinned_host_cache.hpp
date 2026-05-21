// PinnedHostCache — the bilateral-mirror policy controller.
//
// Per ARCHITECTURE.md §2.6 + COMPONENTS.md §G. Sits above the
// per-NUMA-node pinned slot pool (pinned_slot_pool.hpp + numa.hpp) and
// makes the policy decision:
//   - When a model's demand crosses mirror_demand_threshold AND the
//     other NUMA node has spare capacity, mirror it (add a second
//     pinned copy).
//   - When pressure on a node crosses its cap (PinnedHostPressure
//     event), drop the lowest-demand mirror copy on that node. The
//     last remaining copy is never dropped this way.
//
// Step 1.G.b status: controller class + policy hooks. The actual
// per-model "is it currently single-pinned vs both-pinned" state is
// tracked here based on observed PinnedMirrorAdded / Evicted events.
// The real mirror operation (H→H copy on the model-loader pool) is
// performed by code in pinned_slot_pool when a future loader calls
// `acquire(bytes, preferred_node)` for the other node — this
// controller is the *policy* brain that decides WHEN to do it.

#pragma once

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/model.hpp"

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace foxburrow {

class DemandTracker;

struct PinnedHostCacheConfig {
    // Per-node cap in bytes. 0 = auto (half the legacy
    // checkpoint+lora+vae budget per node, derived at startup).
    std::size_t cap_n0_bytes = 0;
    std::size_t cap_n1_bytes = 0;

    // Demand threshold above which a model is mirrored to the second
    // NUMA node. Hysteresis: drop the mirror when demand drops below
    // threshold * drop_ratio.
    double mirror_demand_threshold = 3.0;
    double drop_ratio              = 0.5;
};

class PinnedHostCache {
public:
    static PinnedHostCache& instance();
    static void             reset_for_tests();

    void configure(PinnedHostCacheConfig cfg);
    PinnedHostCacheConfig config() const;

    // Wire to an EventBus + DemandTracker. The controller subscribes
    // to PinnedMirrorAdded / Evicted (to track per-label residency)
    // and to PinnedHostPressure (to drive drop decisions). It calls
    // into DemandTracker on demand to make the mirror/drop decision.
    void attach(EventBus& bus, DemandTracker* tracker);
    void detach();

    // Decision API — called by loaders before acquiring a pinned
    // slot. Returns "should I also mirror this to node `other_node`?"
    // True iff demand exceeds threshold AND other_node has headroom.
    // The loader is responsible for actually doing the mirror copy
    // (acquire(other_node) + H→H copy + emit PinnedMirrorAdded).
    bool should_mirror(const std::string& label, int current_node,
                       int other_node, std::size_t bytes) const;

    // Inverse: under pressure, returns the label of the
    // lowest-demand mirror copy on `node` that can be dropped. The
    // caller drops the slot and emits PinnedMirrorEvicted.
    // Returns empty string if nothing droppable.
    std::string pick_mirror_to_drop(int node) const;

    // Test introspection.
    enum class Pin : std::uint8_t { None, N0, N1, Both };
    Pin         pin_state(const std::string& label) const;
    std::size_t bytes_on(int node) const;

private:
    PinnedHostCache() = default;

    void on_mirror_added_locked(const std::string& label, int node,
                                std::size_t bytes);
    void on_mirror_evicted_locked(const std::string& label, int node);

    mutable std::mutex mu_;
    PinnedHostCacheConfig cfg_{};

    // Per-label state: which nodes hold a copy, and the byte size of
    // each copy.
    struct Entry {
        std::unordered_set<int>                     nodes;
        std::size_t                                 bytes = 0;
    };
    std::unordered_map<std::string, Entry> by_label_;
    std::unordered_map<int, std::size_t>   bytes_per_node_;

    EventBus*       bus_     = nullptr;
    DemandTracker*  tracker_ = nullptr;
    SubscriberId    sub_added_   = 0;
    SubscriberId    sub_evicted_ = 0;
    SubscriberId    sub_pressure_= 0;
};

}  // namespace foxburrow
