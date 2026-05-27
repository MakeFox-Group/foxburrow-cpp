#pragma once

// PinnedSlotPool — process-wide pool of pre-pinned host memory slots,
// distributed across NUMA nodes.
//
// cudaHostAlloc on a multi-GiB region is slow (~500 ms/GiB on this box)
// because the kernel must page-lock every page for DMA. When that cost
// lands on the hot path of a cold model load it adds 3+ seconds per
// SDXL checkpoint. The pool front-loads the cost into daemon startup
// (in a background thread) and recycles slots after FileCache eviction.
//
// NUMA awareness (per ARCHITECTURE.md §2.6): each slot is pinned on a
// specific NUMA node so the H→D copy can be sourced from local memory.
// Linux first-touch policy means binding the warm thread to a node
// before cudaHostAlloc lands the pages on that node (no libnuma needed —
// sched_setaffinity is sufficient). Slots split evenly across active
// nodes by default; acquire() takes a preferred_node hint and falls
// back to any node if the preferred one is full.
//
// Sizing strategy: two size classes (large for SDXL/Z-Image checkpoints,
// medium for taggers/VAEs/big LoRAs). Files outside either class get an
// ad-hoc cudaHostAlloc on the calling thread (slow path, but rare).
//
// Lifecycle: the pool is process-lifetime. SafetensorsFile destruction
// returns slots; the pool itself never deallocates them.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class PinnedSlotPool {
public:
    // slot_bytes : size of each slot. warm_slots : how many to pre-allocate at
    // startup (the rest are reserved but lazily cudaHostAlloc'd on first demand
    // in acquire()) — keeps startup fast and host-RAM use proportional to
    // actual demand. max_slots : hard ceiling on permanent pool slots; beyond
    // it acquire() falls back to temporary ad-hoc allocs (never blocks). The
    // FileCache budget (which pre-evicts before each load) keeps live demand
    // at/under max_slots in steady state, so the pool grows from warm_slots up
    // to ~max_slots and then recycles.
    // free_watermark : if > 0, a background maintainer thread keeps at least
    // this many free, already-page-locked slots available PER NUMA node by
    // pre-allocating reserved slots ahead of demand (up to max_slots). This
    // moves the slow cudaHostAlloc entirely off acquire()'s hot path without
    // raising the memory ceiling — it only pre-pays the page-lock for slots
    // that are already within the max_slots budget.
    PinnedSlotPool(std::size_t slot_bytes, std::size_t warm_slots,
                   std::size_t max_slots, const char* name,
                   std::size_t free_watermark = 0);
    ~PinnedSlotPool();

    PinnedSlotPool(const PinnedSlotPool&) = delete;
    PinnedSlotPool& operator=(const PinnedSlotPool&) = delete;

    struct Slot {
        void*       ptr        = nullptr;
        std::size_t bytes      = 0;     // capacity, not requested-bytes
        int         id         = -1;    // pool index; -1 == ad-hoc (cudaHostAlloc fallback)
        int         numa_node  = -1;    // which node this slot's pages live on
    };

    // Start pre-allocating slots in a background thread. Idempotent.
    // Allocation is serial: cudaHostAlloc serializes on the kernel
    // mm_struct lock anyway, so parallel calls don't help. The warm
    // thread rebinds its CPU affinity to each NUMA node in turn before
    // allocating that node's slots.
    void start_warm();

    // True once every pool slot has been backed by real memory (or warming
    // gave up on a CUDA error). Used by stats / log lines.
    bool warm_complete() const { return warm_complete_.load(std::memory_order_acquire); }

    // Acquire a slot whose capacity is ≥ bytes.
    //   • If bytes > slot_bytes_, returns an ad-hoc cudaHostAlloc (slot.id = -1).
    //   • If preferred_node >= 0, prefers a free slot on that node.
    //     Falls back to any free slot if none are available on the preferred
    //     node (with a debug log).
    //   • If no pool slot is free, waits up to wait_ms_ for one — if still
    //     none, falls back to ad-hoc alloc rather than block the load.
    //   • If a slot is allocated AND free, returns it (slot.id ≥ 0).
    Slot acquire(std::size_t bytes, int preferred_node = -1);

    void release(Slot s);

    // Producer hook for PinnedSlotReturned + PinnedHostPressure catalog
    // events. The pool calls this on every release(); main.cpp wires
    // a publisher that consults stats() and emits the appropriate event.
    using ReleaseHook = std::function<void(int numa_node,
                                           std::size_t slot_bytes)>;
    void set_release_hook(ReleaseHook hook);

    struct Stats {
        std::size_t num_slots          = 0;
        std::size_t slot_bytes         = 0;
        std::size_t in_use             = 0;
        std::size_t allocated          = 0;  // pool slots backed by real memory
        std::size_t ad_hoc_outstanding = 0;
        // Per-NUMA-node breakdown. Key = node index. Map omits nodes
        // with zero slots so single-node systems stay clean.
        std::unordered_map<int, std::size_t> in_use_by_node;
        std::unordered_map<int, std::size_t> allocated_by_node;
    };
    Stats stats() const;
    const char* name() const { return name_; }

private:
    void warm_fn_();
    void maintain_fn_();
    // Allocate (page-lock) the reserved slot at `idx` on its node. Caller must
    // have claimed it (allocating=true) under mu_ first. Runs the slow
    // cudaHostAlloc WITHOUT holding mu_. Returns true on success.
    bool back_reserved_slot_(std::size_t idx);

    struct PoolEntry {
        void* ptr        = nullptr;
        bool  in_use     = false;
        bool  allocated  = false;  // backed by real page-locked memory
        bool  allocating = false;  // a thread is mid-cudaHostAlloc on this slot
        int   numa_node  = -1;
    };

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::vector<PoolEntry>  slots_;       // sized to max_slots; lazily allocated
    std::size_t             slot_bytes_;
    std::size_t             warm_slots_   = 0;   // pre-allocated at startup
    std::size_t             free_watermark_ = 0; // min free slots/node the maintainer keeps
    std::size_t             ad_hoc_outstanding_ = 0;
    bool                    warm_started_       = false;
    std::atomic<bool>       warm_complete_{false};
    std::atomic<bool>       stopping_{false};
    std::thread             warm_thread_;
    std::thread             maintain_thread_;
    const char*             name_ = "pool";
    std::vector<int>        nodes_;  // active NUMA nodes the pool spans
    ReleaseHook             release_hook_;

    // How long acquire() waits for a free slot before falling back.
    static constexpr int kWaitMs = 5000;
};

// Process-wide accessors. Sizes are picked by the dispatcher at startup
// from the file-cache budgets in config; the pools are warmed
// asynchronously so daemon startup doesn't block.
PinnedSlotPool* global_large_pinned_pool();   // SDXL / Z-Image checkpoints
PinnedSlotPool* global_medium_pinned_pool();  // taggers, VAEs, big LoRAs

void init_global_pinned_pools(std::size_t large_slot_bytes,
                              std::size_t large_warm_slots, std::size_t large_max_slots,
                              std::size_t medium_slot_bytes,
                              std::size_t medium_warm_slots, std::size_t medium_max_slots,
                              std::size_t free_watermark = 0);

// Pick the best pool for `bytes`. Returns nullptr if neither pool is
// initialized or the request is too big for both — caller does
// ad-hoc cudaHostAlloc in that case.
PinnedSlotPool* pick_pinned_pool_for(std::size_t bytes);

}  // namespace foxburrow
