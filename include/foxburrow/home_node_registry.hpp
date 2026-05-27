#pragma once

// HomeNodeRegistry — process-wide map of model label → the NUMA node its
// host-side cache (FileCache resident buffer + post-math tensors) lives on.
//
// Fed by HostModelHomed / HostModelDropped events that the FileCache publishes
// when it builds / evicts a model. Read by the scheduler's placement scorer to
// prefer routing a model's jobs to GPUs on its home node ("1 model → 1 node"):
// in steady state the model's staging stays node-local; the rare off-home
// placement reads the single host copy cross-socket (UPI ≫ PCIe), so it's never
// the bottleneck. One copy, soft affinity — no per-node duplication.
//
// Lookups happen at placement time (per candidate GPU per job — not the hot H2D
// path), so a brief mutex is fine.

#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

class EventBus;

class HomeNodeRegistry {
public:
    static HomeNodeRegistry& instance();

    // Subscribe to HostModelHomed / HostModelDropped on `bus`.
    void attach(EventBus& bus);

    void on_homed(const std::string& label, int node);
    void on_dropped(const std::string& label);

    // The home node of `label`, or nullopt if not currently host-resident
    // (→ scorer applies no affinity; placement is pure load-balance and the
    // first load homes the model wherever it lands).
    std::optional<int> home_of(const std::string& label) const;

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, int> map_;
};

}  // namespace foxburrow
