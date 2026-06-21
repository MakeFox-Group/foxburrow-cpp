#include "foxburrow/pinned_slot_pool.hpp"

#include "foxburrow/numa.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <memory>

namespace foxburrow {

namespace {

// Distribute N slots across the available NUMA nodes as evenly as
// possible, returning a per-slot node assignment. Earlier nodes get the
// extras when N doesn't divide evenly. Returns a vector of length N.
std::vector<int> distribute_slots(std::size_t num_slots) {
    auto nodes = foxburrow::numa::active_nodes();
    if (nodes.empty()) nodes.push_back(0);  // single-node fallback
    std::vector<int> out;
    out.reserve(num_slots);
    const std::size_t per_node = num_slots / nodes.size();
    const std::size_t extra    = num_slots % nodes.size();
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        std::size_t n = per_node + (i < extra ? 1 : 0);
        for (std::size_t j = 0; j < n; ++j) out.push_back(nodes[i]);
    }
    return out;
}

}  // namespace

PinnedSlotPool::PinnedSlotPool(std::size_t slot_bytes, std::size_t warm_slots,
                               std::size_t max_slots, const char* name,
                               std::size_t free_watermark)
    : slots_(max_slots), slot_bytes_(slot_bytes),
      warm_slots_(std::min(warm_slots, max_slots)),
      free_watermark_(free_watermark), name_(name)
{
    // Pre-size to max_slots with NUMA assignments, but leave them unallocated;
    // warm_fn_ allocates the first warm_slots_, the rest fill lazily in acquire.
    auto assignment = distribute_slots(max_slots);
    for (std::size_t i = 0; i < max_slots; ++i) {
        slots_[i].numa_node = assignment[i];
    }
    nodes_ = foxburrow::numa::active_nodes();
    if (nodes_.empty()) nodes_.push_back(0);
}

PinnedSlotPool::~PinnedSlotPool() {
    // Process-lifetime singleton: we'd only get here at process exit. Signal stop, then
    // JOIN — a detached thread mid-cudaHostAlloc returns and writes destroyed members
    // (slots_[idx].ptr, cv_, name_) → UAF. Both loops wait on cv_ / poll stopping_ and the
    // cudaHostAlloc windows are bounded, so the join completes quickly (audit).
    stopping_.store(true, std::memory_order_release);
    cv_.notify_all();
    if (warm_thread_.joinable())     warm_thread_.join();
    if (maintain_thread_.joinable()) maintain_thread_.join();
}

void PinnedSlotPool::start_warm() {
    {
        std::lock_guard lg(mu_);
        if (warm_started_) return;
        warm_started_ = true;
    }
    warm_thread_ = std::thread(&PinnedSlotPool::warm_fn_, this);
    // Background grower: keeps `free_watermark_` free, page-locked slots ready
    // per NUMA node so acquire() never pays a cudaHostAlloc on the hot path.
    if (free_watermark_ > 0) {
        maintain_thread_ = std::thread(&PinnedSlotPool::maintain_fn_, this);
    }
}

// Page-lock the reserved slot `idx`. Caller MUST have set slots_[idx].allocating
// = true under mu_ (so no other thread races the same slot) and MUST NOT hold
// mu_ here (cudaHostAlloc is slow — seconds for multi-GiB). On success the slot
// is left allocated + NOT in_use (a ready free slot); on failure the claim is
// rolled back. Returns true iff the slot is now backed.
bool PinnedSlotPool::back_reserved_slot_(std::size_t idx) {
    int node;
    {
        std::lock_guard lg(mu_);
        node = slots_[idx].numa_node;
    }
    if (node >= 0) foxburrow::numa::bind_thread_to_node(node);
    void* p = nullptr;
    const auto ti = std::chrono::steady_clock::now();
    auto err = cudaHostAlloc(&p, slot_bytes_, cudaHostAllocPortable);
    if (node >= 0) foxburrow::numa::unbind_thread();

    std::lock_guard lg(mu_);
    auto& s = slots_[idx];
    s.allocating = false;
    if (err != cudaSuccess) {
        spdlog::error("pinned_pool[{}]: background grow cudaHostAlloc({:.2f} GiB) "
                      "failed on node {}: {}",
                      name_, slot_bytes_ / (1024.0 * 1024.0 * 1024.0), node,
                      cudaGetErrorString(err));
        return false;
    }
    s.ptr = p;
    s.allocated = true;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - ti).count();
    std::size_t allocated = 0;
    for (const auto& e : slots_) if (e.allocated) ++allocated;
    spdlog::info("pinned_pool[{}]: pre-warmed slot {} (node {}) ready in {} ms "
                 "({} of {} slots page-locked)",
                 name_, idx, node, ms, allocated, slots_.size());
    cv_.notify_all();
    return true;
}

void PinnedSlotPool::maintain_fn_() {
    using namespace std::chrono_literals;
    // Wait until the initial warm pass is done so we don't fight it for the
    // mm_struct lock (cudaHostAlloc serializes there anyway).
    while (!warm_complete_.load(std::memory_order_acquire)
           && !stopping_.load(std::memory_order_acquire)) {
        std::unique_lock lk(mu_);
        cv_.wait_for(lk, 200ms);
    }

    while (!stopping_.load(std::memory_order_acquire)) {
        // Find one node that's below its free-slot watermark and has a
        // reserved (unallocated, unclaimed) slot to back. Claim it under lock.
        int claim_idx = -1;
        {
            std::unique_lock lk(mu_);
            // free[node] = slots already page-locked and not in use / not claimed.
            std::unordered_map<int, std::size_t> free_by_node;
            for (const auto& s : slots_) {
                if (s.allocated && !s.in_use) free_by_node[s.numa_node]++;
            }
            for (int node : nodes_) {
                if (free_by_node[node] >= free_watermark_) continue;
                for (std::size_t i = 0; i < slots_.size(); ++i) {
                    if (!slots_[i].allocated && !slots_[i].allocating
                        && slots_[i].numa_node == node) {
                        slots_[i].allocating = true;   // claim
                        claim_idx = static_cast<int>(i);
                        break;
                    }
                }
                if (claim_idx >= 0) break;
            }
            if (claim_idx < 0) {
                // All nodes satisfied (or no reserved slots left). Sleep until a
                // slot is consumed/released (cv_) or a fallback tick.
                cv_.wait_for(lk, 1000ms);
                continue;
            }
        }
        back_reserved_slot_(static_cast<std::size_t>(claim_idx));
        // Loop immediately to satisfy any remaining nodes.
    }
}

void PinnedSlotPool::warm_fn_() {
    const double gib_per_slot = slot_bytes_ / (1024.0 * 1024.0 * 1024.0);
    const auto t0 = std::chrono::steady_clock::now();
    // Warm only warm_slots_ at startup — the rest of the (max) slots stay
    // reserved-but-unallocated and are cudaHostAlloc'd lazily by acquire() as
    // demand grows. This keeps startup fast and pinned host RAM proportional
    // to what's actually loaded, instead of pre-pinning the whole cache budget.
    const std::size_t warm_n = warm_slots_;
    spdlog::info("pinned_pool[{}]: warming {} × {:.2f} GiB ({:.2f} GiB initial; "
                 "grows on demand to {} slots / {:.2f} GiB max) across {} NUMA node(s)",
                 name_, warm_n, gib_per_slot, warm_n * gib_per_slot,
                 slots_.size(), slots_.size() * gib_per_slot, nodes_.size());

    // Pre-snapshot the per-slot node assignment so we don't hold mu_
    // across the slow cudaHostAlloc call.
    std::vector<int> node_for(warm_n);
    {
        std::lock_guard lg(mu_);
        for (std::size_t i = 0; i < warm_n; ++i) {
            node_for[i] = slots_[i].numa_node;
        }
    }

    int current_node = -1;
    for (std::size_t i = 0; i < warm_n; ++i) {
        const int target_node = node_for[i];
        // CLAIM the slot (allocating=true) under mu_ BEFORE the slow
        // cudaHostAlloc, mirroring the grow path (acquire) and the
        // maintainer. Without this, a concurrent acquire() grow scan
        // (which tests !allocated && !allocating) could pick this same
        // reserved slot during the multi-second alloc window, alloc a
        // SECOND buffer for it, and then warm would clobber the pool
        // entry's ptr — orphaning (permanently leaking) one pinned-host
        // buffer. Skip if acquire() already backed/claimed this index in
        // a reverse interleave so we never double-alloc or clobber it.
        {
            std::lock_guard lg(mu_);
            if (slots_[i].allocated || slots_[i].allocating) continue;
            slots_[i].allocating = true;
        }

        if (target_node != current_node) {
            // Rebind thread to the target NUMA node so first-touch lands
            // the cudaHostAlloc pages on that node's memory controller.
            if (!foxburrow::numa::bind_thread_to_node(target_node)) {
                spdlog::warn("pinned_pool[{}]: failed to bind warm thread to node {} — "
                             "pages may land on a non-local node",
                             name_, target_node);
            }
            current_node = target_node;
        }

        void* p = nullptr;
        const auto ti = std::chrono::steady_clock::now();
        auto err = cudaHostAlloc(&p, slot_bytes_, cudaHostAllocPortable);
        {
            std::lock_guard lg(mu_);
            slots_[i].allocating = false;
            if (err != cudaSuccess) {
                spdlog::warn("pinned_pool[{}]: cudaHostAlloc slot {} (node {}) failed: {} — "
                             "stopping initial warm with {} of {} initial slots done "
                             "(acquire will grow lazily / fall back to ad-hoc)",
                             name_, i, target_node, cudaGetErrorString(err),
                             i, warm_n);
                warm_complete_.store(true, std::memory_order_release);
                cv_.notify_all();
                foxburrow::numa::unbind_thread();
                return;
            }
            slots_[i].ptr = p;
            slots_[i].allocated = true;
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - ti).count();
        cv_.notify_all();
        spdlog::info("pinned_pool[{}]: slot {} (node {}) ready ({:.2f} GiB in {} ms)",
                     name_, i, target_node, gib_per_slot, ms);
    }

    foxburrow::numa::unbind_thread();
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    warm_complete_.store(true, std::memory_order_release);
    cv_.notify_all();
    spdlog::info("pinned_pool[{}]: warm complete in {} ms", name_, total_ms);
}

PinnedSlotPool::Slot PinnedSlotPool::acquire(std::size_t bytes, int preferred_node) {
    // Bigger than any slot in this pool → ad-hoc.
    if (bytes > slot_bytes_) {
        void* p = nullptr;
        // For ad-hoc, also try to land on the preferred node if specified.
        if (preferred_node >= 0) {
            foxburrow::numa::bind_thread_to_node(preferred_node);
        }
        auto err = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
        if (preferred_node >= 0) {
            foxburrow::numa::unbind_thread();
        }
        if (err != cudaSuccess) {
            spdlog::error("pinned_pool[{}]: ad-hoc cudaHostAlloc({:.2f} GiB) failed: {}",
                          name_,
                          bytes / (1024.0 * 1024.0 * 1024.0),
                          cudaGetErrorString(err));
            return Slot{};
        }
        {
            std::lock_guard lg(mu_);
            ++ad_hoc_outstanding_;
        }
        spdlog::info("pinned_pool[{}]: ad-hoc alloc {:.2f} GiB (exceeds slot {:.2f} GiB){}",
                     name_,
                     bytes / (1024.0 * 1024.0 * 1024.0),
                     slot_bytes_ / (1024.0 * 1024.0 * 1024.0),
                     preferred_node >= 0
                        ? (" node-hint=" + std::to_string(preferred_node)).c_str()
                        : "");
        return Slot{p, bytes, -1, preferred_node};
    }

    // Scan ONCE for a free allocated slot — no time-based waiting. Two
    // passes: (1) preferred node, (2) any free slot. If none is free we grow
    // the pool immediately (below) rather than stalling on a condvar; a
    // generation must never block for seconds waiting on a host buffer.
    {
        std::unique_lock lk(mu_);
        auto take = [&](std::size_t i) {
            slots_[i].in_use = true;
            // A free slot just got consumed — nudge the maintainer to refill
            // the per-node watermark in the background (no-op if disabled).
            cv_.notify_one();
            return Slot{slots_[i].ptr, slot_bytes_, static_cast<int>(i),
                        slots_[i].numa_node};
        };
        if (preferred_node >= 0) {
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].allocated && !slots_[i].in_use
                    && slots_[i].numa_node == preferred_node)
                    return take(i);
            }
        }
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].allocated && !slots_[i].in_use) return take(i);
        }
    }

    // No free slot → GROW into a RESERVED-but-unallocated slot (within the
    // max_slots ceiling) by cudaHostAlloc'ing it now. We CLAIM the slot
    // (allocating=true) under the lock before releasing it for the slow alloc,
    // so a concurrent acquire() OR the background maintainer can't pick the
    // same reserved slot. With the maintainer enabled this hot-path grow should
    // be rare (the watermark keeps a free slot ready); it remains as a fallback.
    int grow_idx = -1;
    int grow_node = -1;   // audit: numa_node snapshotted under mu_ (was read unlocked below)
    {
        std::unique_lock lk(mu_);
        if (preferred_node >= 0) {
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (!slots_[i].allocated && !slots_[i].allocating
                    && slots_[i].numa_node == preferred_node) {
                    grow_idx = static_cast<int>(i); break;
                }
            }
        }
        if (grow_idx < 0) {
            for (std::size_t i = 0; i < slots_.size(); ++i) {
                if (!slots_[i].allocated && !slots_[i].allocating) {
                    grow_idx = static_cast<int>(i); break;
                }
            }
        }
        if (grow_idx >= 0) { slots_[grow_idx].allocating = true; grow_node = slots_[grow_idx].numa_node; }  // claim + snapshot node under mu_
    }

    if (grow_idx >= 0) {
        const int node = grow_node;   // audit: snapshotted under mu_ at claim time (was an unlocked read)
        void* p = nullptr;
        if (node >= 0) foxburrow::numa::bind_thread_to_node(node);
        auto err = cudaHostAlloc(&p, slot_bytes_, cudaHostAllocPortable);
        if (node >= 0) foxburrow::numa::unbind_thread();
        std::lock_guard lg(mu_);
        auto& ns = slots_[grow_idx];
        ns.allocating = false;
        if (err != cudaSuccess) {
            cv_.notify_all();
            spdlog::error("pinned_pool[{}]: grow cudaHostAlloc({:.2f} GiB) failed: {}",
                          name_, slot_bytes_ / (1024.0 * 1024.0 * 1024.0),
                          cudaGetErrorString(err));
            return Slot{};
        }
        ns.ptr = p; ns.allocated = true; ns.in_use = true; ns.numa_node = node;
        std::size_t allocated = 0;
        for (const auto& s : slots_) if (s.allocated) ++allocated;
        spdlog::info("pinned_pool[{}]: grew on demand → slot {} now backed "
                     "({} of {} slots allocated, {:.2f} GiB pinned) on node {}",
                     name_, grow_idx, allocated, slots_.size(),
                     allocated * slot_bytes_ / (1024.0 * 1024.0 * 1024.0), node);
        return Slot{p, slot_bytes_, grow_idx, node};
    }

    // At max_slots and all in use → temporary ad-hoc alloc so we NEVER block a
    // load. FileCache pre-evicts before each open, so in steady state a slot is
    // free here; this is the rare burst safety valve (freed on release()).
    const int node = preferred_node >= 0
                     ? preferred_node
                     : (nodes_.empty() ? 0 : nodes_.front());
    void* p = nullptr;
    if (node >= 0) foxburrow::numa::bind_thread_to_node(node);
    auto err = cudaHostAlloc(&p, slot_bytes_, cudaHostAllocPortable);
    if (node >= 0) foxburrow::numa::unbind_thread();
    if (err != cudaSuccess) {
        spdlog::error("pinned_pool[{}]: at-max ad-hoc cudaHostAlloc({:.2f} GiB) failed: {}",
                      name_, slot_bytes_ / (1024.0 * 1024.0 * 1024.0),
                      cudaGetErrorString(err));
        return Slot{};
    }
    {
        std::lock_guard lg(mu_);
        ++ad_hoc_outstanding_;
    }
    spdlog::info("pinned_pool[{}]: at max {} slots, all in use — temporary ad-hoc "
                 "{:.2f} GiB alloc (node {})",
                 name_, slots_.size(), slot_bytes_ / (1024.0 * 1024.0 * 1024.0), node);
    return Slot{p, slot_bytes_, -1, node};
}

void PinnedSlotPool::release(Slot s) {
    if (!s.ptr) return;
    ReleaseHook hook;
    {
        std::lock_guard lg(mu_);
        hook = release_hook_;
    }
    if (s.id < 0) {
        cudaFreeHost(s.ptr);
        std::lock_guard lg(mu_);
        if (ad_hoc_outstanding_ > 0) --ad_hoc_outstanding_;
        return;
    }
    {
        std::lock_guard lg(mu_);
        if (s.id < static_cast<int>(slots_.size())) {
            slots_[s.id].in_use = false;
        }
    }
    cv_.notify_one();
    if (hook) hook(s.numa_node, s.bytes);
}

void PinnedSlotPool::set_release_hook(ReleaseHook hook) {
    std::lock_guard lg(mu_);
    release_hook_ = std::move(hook);
}

PinnedSlotPool::Stats PinnedSlotPool::stats() const {
    std::lock_guard lg(mu_);
    Stats st{};
    st.num_slots  = slots_.size();
    st.slot_bytes = slot_bytes_;
    for (const auto& s : slots_) {
        if (s.in_use) {
            ++st.in_use;
            ++st.in_use_by_node[s.numa_node];
        }
        if (s.allocated) {
            ++st.allocated;
            ++st.allocated_by_node[s.numa_node];
        }
    }
    st.ad_hoc_outstanding = ad_hoc_outstanding_;
    return st;
}

namespace {
std::mutex g_pool_mu;
std::unique_ptr<PinnedSlotPool> g_large;
std::unique_ptr<PinnedSlotPool> g_medium;
}  // namespace

PinnedSlotPool* global_large_pinned_pool() {
    std::lock_guard lg(g_pool_mu);
    return g_large.get();
}

PinnedSlotPool* global_medium_pinned_pool() {
    std::lock_guard lg(g_pool_mu);
    return g_medium.get();
}

void init_global_pinned_pools(std::size_t large_slot_bytes,
                              std::size_t large_warm_slots, std::size_t large_max_slots,
                              std::size_t medium_slot_bytes,
                              std::size_t medium_warm_slots, std::size_t medium_max_slots,
                              std::size_t free_watermark)
{
    std::lock_guard lg(g_pool_mu);
    if (!g_large && large_max_slots > 0) {
        g_large = std::make_unique<PinnedSlotPool>(
            large_slot_bytes, large_warm_slots, large_max_slots, "large",
            free_watermark);
        g_large->start_warm();
    }
    if (!g_medium && medium_max_slots > 0) {
        g_medium = std::make_unique<PinnedSlotPool>(
            medium_slot_bytes, medium_warm_slots, medium_max_slots, "medium",
            free_watermark);
        g_medium->start_warm();
    }
}

PinnedSlotPool* pick_pinned_pool_for(std::size_t bytes) {
    // Threshold: any file ≤ medium slot fits the medium pool; bigger goes large.
    // If the medium pool isn't initialized we still try the large pool.
    auto* med = global_medium_pinned_pool();
    auto* big = global_large_pinned_pool();
    if (med && bytes <= med->stats().slot_bytes) return med;
    if (big) return big;
    if (med) return med;
    return nullptr;
}

}  // namespace foxburrow
