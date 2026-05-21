#include "foxburrow/pinned_host_cache.hpp"

#include "foxburrow/demand_tracker.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <limits>

namespace foxburrow {

namespace {
std::unique_ptr<PinnedHostCache>& holder() {
    static std::unique_ptr<PinnedHostCache> p;
    return p;
}
}  // namespace

PinnedHostCache& PinnedHostCache::instance() {
    auto& h = holder();
    if (!h) h.reset(new PinnedHostCache());
    return *h;
}

void PinnedHostCache::reset_for_tests() {
    holder().reset();
}

void PinnedHostCache::configure(PinnedHostCacheConfig cfg) {
    std::lock_guard lk(mu_);
    cfg_ = cfg;
}

PinnedHostCacheConfig PinnedHostCache::config() const {
    std::lock_guard lk(mu_);
    return cfg_;
}

void PinnedHostCache::attach(EventBus& bus, DemandTracker* tracker) {
    detach();
    bus_     = &bus;
    tracker_ = tracker;
    sub_added_ = bus.subscribe<PinnedMirrorAdded>(
        [this](const PinnedMirrorAdded& e) {
            std::lock_guard lk(mu_);
            // bytes unknown from event — track residency only.
            on_mirror_added_locked(e.model_label, e.numa_node, 0);
        });
    sub_evicted_ = bus.subscribe<PinnedMirrorEvicted>(
        [this](const PinnedMirrorEvicted& e) {
            std::lock_guard lk(mu_);
            on_mirror_evicted_locked(e.model_label, e.numa_node);
        });
    sub_pressure_ = bus.subscribe<PinnedHostPressure>(
        [this](const PinnedHostPressure& e) {
            const std::string victim = pick_mirror_to_drop(e.numa_node);
            if (!victim.empty()) {
                spdlog::info("PinnedHostCache: pressure on node {} ({:.1f}GiB / "
                             "{:.1f}GiB) → dropping mirror '{}'",
                             e.numa_node,
                             e.current_bytes / (1024.0 * 1024.0 * 1024.0),
                             e.cap_bytes     / (1024.0 * 1024.0 * 1024.0),
                             victim);
                // Caller publishes PinnedMirrorEvicted after the actual
                // slot drop. The controller just identified the victim.
            }
        });
}

void PinnedHostCache::detach() {
    if (bus_) {
        if (sub_added_)    bus_->unsubscribe(sub_added_);
        if (sub_evicted_)  bus_->unsubscribe(sub_evicted_);
        if (sub_pressure_) bus_->unsubscribe(sub_pressure_);
    }
    sub_added_ = sub_evicted_ = sub_pressure_ = 0;
    bus_     = nullptr;
    tracker_ = nullptr;
}

void PinnedHostCache::on_mirror_added_locked(const std::string& label,
                                             int node, std::size_t bytes)
{
    auto& e = by_label_[label];
    auto [_, inserted] = e.nodes.insert(node);
    if (inserted && bytes > 0) {
        e.bytes = bytes;
        bytes_per_node_[node] += bytes;
    }
}

void PinnedHostCache::on_mirror_evicted_locked(const std::string& label, int node)
{
    auto it = by_label_.find(label);
    if (it == by_label_.end()) return;
    if (it->second.nodes.erase(node) == 0) return;
    if (it->second.bytes > 0) {
        auto bit = bytes_per_node_.find(node);
        if (bit != bytes_per_node_.end()) {
            bit->second = bit->second > it->second.bytes
                ? bit->second - it->second.bytes : 0;
        }
    }
    if (it->second.nodes.empty()) by_label_.erase(it);
}

bool PinnedHostCache::should_mirror(const std::string& label,
                                    int current_node, int other_node,
                                    std::size_t bytes) const
{
    std::lock_guard lk(mu_);
    if (current_node == other_node) return false;
    // Already mirrored?
    auto it = by_label_.find(label);
    if (it != by_label_.end() && it->second.nodes.count(other_node)) {
        return false;
    }
    // Demand high enough?
    const double d = tracker_ ? tracker_->demand(label) : 0.0;
    if (d < cfg_.mirror_demand_threshold) return false;
    // Headroom on other node?
    const std::size_t cap =
        (other_node == 0) ? cfg_.cap_n0_bytes : cfg_.cap_n1_bytes;
    if (cap == 0) return true;     // unconfigured cap → allow
    auto bit = bytes_per_node_.find(other_node);
    const std::size_t in_use = bit == bytes_per_node_.end() ? 0 : bit->second;
    return (in_use + bytes) <= cap;
}

std::string PinnedHostCache::pick_mirror_to_drop(int node) const
{
    std::lock_guard lk(mu_);
    const double drop_threshold =
        cfg_.mirror_demand_threshold * cfg_.drop_ratio;
    const std::string* victim = nullptr;
    double             victim_d = std::numeric_limits<double>::infinity();
    for (const auto& [label, entry] : by_label_) {
        if (!entry.nodes.count(node)) continue;
        if (entry.nodes.size() < 2) continue;   // never drop the only copy
        const double d = tracker_ ? tracker_->demand(label) : 0.0;
        if (d >= drop_threshold) continue;       // hysteresis
        if (d < victim_d) {
            victim   = &label;
            victim_d = d;
        }
    }
    return victim ? *victim : std::string{};
}

PinnedHostCache::Pin PinnedHostCache::pin_state(const std::string& label) const {
    std::lock_guard lk(mu_);
    auto it = by_label_.find(label);
    if (it == by_label_.end() || it->second.nodes.empty()) return Pin::None;
    const bool n0 = it->second.nodes.count(0) > 0;
    const bool n1 = it->second.nodes.count(1) > 0;
    if (n0 && n1) return Pin::Both;
    return n0 ? Pin::N0 : Pin::N1;
}

std::size_t PinnedHostCache::bytes_on(int node) const {
    std::lock_guard lk(mu_);
    auto it = bytes_per_node_.find(node);
    return it == bytes_per_node_.end() ? 0 : it->second;
}

}  // namespace foxburrow
