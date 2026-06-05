#include "foxburrow/pinned_host_cache.hpp"

#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/numa.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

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
    // Demand-driven mirror trigger: each DemandUpdated may push a
    // label above mirror_demand_threshold. Re-check every registered
    // primary's mirror eligibility on the dispatcher thread. The
    // tracker has already absorbed `e` by the time we run (its own
    // subscriber fires earlier in the snapshot order — both
    // subscribers see the same DemandUpdated, but DemandTracker's
    // record_request is what changes demand(label)). To make the
    // ordering robust we re-fetch demand inside should_mirror via
    // the tracker pointer, so the value is whatever's current at
    // dispatch time.
    sub_demand_ = bus.subscribe<DemandUpdated>(
        [this](const DemandUpdated&) {
            std::lock_guard lk(mu_);
            // Snapshot the source_ids of unmirrored primaries FIRST, then
            // process them by key. maybe_install_mirror_locked releases mu_
            // mid-call (should_mirror takes mu_ itself), during which a
            // concurrent register_primary (insert → rehash) or
            // unregister_primary (erase) on a loader/destructor thread can
            // invalidate any live primaries_ iterator/reference. A snapshot
            // of keys + an O(1) re-find inside the callee avoids holding an
            // iterator or reference across the unlock window.
            std::vector<const void*> ids;
            ids.reserve(primaries_.size());
            for (const auto& [id, p] : primaries_) {
                if (p.mirror.ptr) continue;     // already mirrored
                ids.push_back(id);
            }
            for (const void* id : ids) {
                maybe_install_mirror_locked(id);
            }
        });
    sub_added_ = bus.subscribe<PinnedMirrorAdded>(
        [this](const PinnedMirrorAdded& e) {
            std::lock_guard lk(mu_);
            on_mirror_added_locked(e.model_label, e.numa_node, e.bytes);
        });
    sub_evicted_ = bus.subscribe<PinnedMirrorEvicted>(
        [this](const PinnedMirrorEvicted& e) {
            std::lock_guard lk(mu_);
            on_mirror_evicted_locked(e.model_label, e.numa_node);
        });
    sub_pressure_ = bus.subscribe<PinnedHostPressure>(
        [this](const PinnedHostPressure& e) {
            const std::string victim = pick_mirror_to_drop(e.numa_node);
            if (victim.empty()) return;
            spdlog::info("PinnedHostCache: pressure on node {} ({:.1f}GiB / "
                         "{:.1f}GiB) → dropping mirror '{}'",
                         e.numa_node,
                         e.current_bytes / (1024.0 * 1024.0 * 1024.0),
                         e.cap_bytes     / (1024.0 * 1024.0 * 1024.0),
                         victim);
            // Find the registered primary whose label matches AND whose
            // mirror lives on `e.numa_node`. Release the mirror slot
            // back to its pool and publish PinnedMirrorEvicted. The
            // primary remains registered so demand spikes can re-mirror
            // later.
            PinnedSlotPool*       pool   = nullptr;
            PinnedSlotPool::Slot  slot{};
            {
                std::lock_guard lk(mu_);
                for (auto& [_id, p] : primaries_) {
                    if (p.label != victim) continue;
                    if (!p.mirror.ptr) continue;
                    if (p.mirror.numa_node != e.numa_node) continue;
                    pool = p.pool;
                    slot = p.mirror;
                    p.mirror = PinnedSlotPool::Slot{};
                    on_mirror_evicted_locked(p.label, e.numa_node);
                    break;
                }
            }
            if (slot.ptr && pool) {
                pool->release(slot);
                if (bus_) {
                    bus_->publish(PinnedMirrorEvicted{
                        victim, e.numa_node, slot.bytes});
                }
            }
        });
}

void PinnedHostCache::detach() {
    if (bus_) {
        if (sub_added_)    bus_->unsubscribe(sub_added_);
        if (sub_evicted_)  bus_->unsubscribe(sub_evicted_);
        if (sub_pressure_) bus_->unsubscribe(sub_pressure_);
        if (sub_demand_)   bus_->unsubscribe(sub_demand_);
        // Drain any dispatch already queued with our [this] callbacks so none
        // can run after detach (queued lambdas snapshot the callback before
        // unsubscribe and run regardless of later detach).
        bus_->flush();
    }
    sub_added_ = sub_evicted_ = sub_pressure_ = sub_demand_ = 0;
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
        // Pressure check — if the per-node footprint crossed its cap,
        // publish PinnedHostPressure so the controller's subscriber
        // picks a victim mirror to drop. Skip when cap is 0 (auto /
        // unconfigured) — no policy to enforce.
        const std::size_t cap =
            (node == 0) ? cfg_.cap_n0_bytes : cfg_.cap_n1_bytes;
        if (cap > 0 && bytes_per_node_[node] > cap && bus_) {
            const std::size_t current = bytes_per_node_[node];
            // Publish outside the locked section to avoid subscriber
            // call-backs while the cache mu_ is held. Snapshot first,
            // then defer-publish via the bus's own dispatcher.
            bus_->publish(PinnedHostPressure{node, current, cap});
        }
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

PinnedSlotPool::Slot
PinnedHostCache::try_mirror(const std::string& label,
                            const void*        primary_ptr,
                            std::size_t        bytes,
                            int                current_node,
                            PinnedSlotPool*    pool)
{
    PinnedSlotPool::Slot empty{};
    if (!pool || !primary_ptr || bytes == 0 || label.empty()) return empty;
    // Pick a target node: any active node that is NOT current.
    int other_node = -1;
    for (int n : numa::active_nodes()) {
        if (n != current_node) { other_node = n; break; }
    }
    if (other_node < 0) return empty;   // single-NUMA box

    if (!should_mirror(label, current_node, other_node, bytes)) return empty;

    auto slot = pool->acquire(bytes, other_node);
    if (!slot.ptr) return empty;
    // Confirm the pool gave us the requested node (it may fall back).
    if (slot.numa_node != other_node) {
        // Pool fell back to a node we didn't want — release and bail.
        pool->release(slot);
        return empty;
    }
    std::memcpy(slot.ptr, primary_ptr, bytes);

    // Record + publish.
    {
        std::lock_guard lk(mu_);
        on_mirror_added_locked(label, other_node, bytes);
    }
    if (bus_) {
        bus_->publish(PinnedMirrorAdded{label, other_node, bytes});
    }
    spdlog::info("PinnedHostCache: mirrored '{}' ({:.1f} MiB) node {} → node {}",
                 label, bytes / (1024.0 * 1024.0), current_node, other_node);
    return slot;
}

void PinnedHostCache::release_mirror(const std::string& label,
                                     PinnedSlotPool::Slot slot)
{
    if (!slot.ptr) return;
    const int   node  = slot.numa_node;
    const std::size_t b = slot.bytes;
    // Find the pool that owns this slot. The Slot carries no pool back-
    // pointer, but try_mirror returned a Slot from `pool` parameter and
    // caller must use the same pool. We require callers to release via
    // the same pool; here we just bookkeep + publish.
    {
        std::lock_guard lk(mu_);
        on_mirror_evicted_locked(label, node);
    }
    if (bus_) {
        bus_->publish(PinnedMirrorEvicted{label, node, b});
    }
    spdlog::info("PinnedHostCache: dropped mirror '{}' ({:.1f} MiB) node {}",
                 label, b / (1024.0 * 1024.0), node);
}

bool PinnedHostCache::maybe_install_mirror_locked(const void* source_id) {
    // mu_ already held. Returns true if a mirror was installed.
    //
    // Keyed by source_id (the primaries_ map key) so that NO reference or
    // iterator into primaries_ is held across the mu_.unlock() window
    // below. The element is re-found by key (O(1), unaffected by rehash)
    // after the lock is reacquired; if a concurrent unregister_primary
    // erased it in the meantime, the re-find simply misses and we bail.
    auto it0 = primaries_.find(source_id);
    if (it0 == primaries_.end()) return false;
    const Primary& p0 = it0->second;
    if (!p0.pool || !p0.primary_ptr || p0.bytes == 0 || p0.label.empty()) {
        return false;
    }
    if (p0.mirror.ptr) return false;

    int other_node = -1;
    for (int n : numa::active_nodes()) {
        if (n != p0.current_node) { other_node = n; break; }
    }
    if (other_node < 0) return false;

    // Demand threshold check — release mu_ briefly because
    // should_mirror takes mu_ itself. Snapshot the relevant fields by
    // value first (it0/p0 will be dangling after the unlock) and
    // reacquire. Nothing below this point may touch it0/p0.
    const std::string label_copy   = p0.label;
    const int         current_copy = p0.current_node;
    const std::size_t bytes_copy   = p0.bytes;
    mu_.unlock();
    bool ok;
    try {
        ok = should_mirror(label_copy, current_copy, other_node, bytes_copy);
    } catch (...) { mu_.lock(); throw; }
    mu_.lock();
    if (!ok) return false;

    // The element may have been invalidated/erased under the released
    // lock. Re-find by the stable map key (NOT by a stale reference).
    auto fresh = primaries_.find(source_id);
    if (fresh == primaries_.end()) return false;
    if (fresh->second.mirror.ptr) return false;   // raced

    auto slot = fresh->second.pool->acquire(fresh->second.bytes, other_node);
    if (!slot.ptr || slot.numa_node != other_node) {
        if (slot.ptr) fresh->second.pool->release(slot);
        return false;
    }
    std::memcpy(slot.ptr, fresh->second.primary_ptr, fresh->second.bytes);
    fresh->second.mirror = slot;

    on_mirror_added_locked(fresh->second.label, other_node, fresh->second.bytes);
    if (bus_) {
        bus_->publish(PinnedMirrorAdded{
            fresh->second.label, other_node, fresh->second.bytes});
    }
    spdlog::info("PinnedHostCache: demand-driven mirror '{}' ({:.1f} MiB) "
                 "node {} → node {}",
                 fresh->second.label,
                 fresh->second.bytes / (1024.0 * 1024.0),
                 fresh->second.current_node, other_node);
    return true;
}

void PinnedHostCache::register_primary(const std::string& label,
                                       const void*        primary_ptr,
                                       std::size_t        bytes,
                                       int                current_node,
                                       PinnedSlotPool*    pool,
                                       const void*        source_id)
{
    if (!source_id || !primary_ptr) return;
    std::lock_guard lk(mu_);
    Primary p;
    p.label        = label;
    p.primary_ptr  = primary_ptr;
    p.bytes        = bytes;
    p.current_node = current_node;
    p.pool         = pool;   // may be nullptr → mirror install will skip
    primaries_[source_id] = p;
    // Immediate-mirror path: if demand is already high AND pool present,
    // install now. maybe_install_mirror_locked guards on pool itself and
    // re-finds by source_id after its internal unlock window (so it is
    // safe even if another thread mutates primaries_ meanwhile).
    maybe_install_mirror_locked(source_id);
}

void PinnedHostCache::unregister_primary(const std::string& label,
                                         const void* source_id)
{
    PinnedSlotPool*       pool     = nullptr;
    PinnedSlotPool::Slot  mirror{};
    int                   node     = -1;
    {
        std::lock_guard lk(mu_);
        auto it = primaries_.find(source_id);
        if (it == primaries_.end()) return;
        if (it->second.mirror.ptr) {
            pool   = it->second.pool;
            mirror = it->second.mirror;
            node   = mirror.numa_node;
            on_mirror_evicted_locked(it->second.label, node);
        }
        primaries_.erase(it);
    }
    // Release outside mu_ to avoid blocking other subscribers.
    if (mirror.ptr && pool) {
        pool->release(mirror);
        if (bus_) {
            bus_->publish(PinnedMirrorEvicted{label, node, mirror.bytes});
        }
        spdlog::info("PinnedHostCache: released demand-driven mirror '{}' "
                     "({:.1f} MiB) node {}",
                     label, mirror.bytes / (1024.0 * 1024.0), node);
    }
}

std::size_t PinnedHostCache::registered_primary_count() const {
    std::lock_guard lk(mu_);
    return primaries_.size();
}

}  // namespace foxburrow
