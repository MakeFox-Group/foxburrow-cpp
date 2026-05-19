#include "foxburrow/pinned_slot_pool.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <memory>

namespace foxburrow {

PinnedSlotPool::PinnedSlotPool(std::size_t slot_bytes, std::size_t num_slots,
                               const char* name)
    : slots_(num_slots), slot_bytes_(slot_bytes), name_(name)
{}

PinnedSlotPool::~PinnedSlotPool() {
    // Process-lifetime singleton: we'd only get here at process exit.
    // Don't bother joining the warm thread cleanly — let the OS reap.
    if (warm_thread_.joinable()) warm_thread_.detach();
}

void PinnedSlotPool::start_warm() {
    {
        std::lock_guard lg(mu_);
        if (warm_started_) return;
        warm_started_ = true;
    }
    warm_thread_ = std::thread(&PinnedSlotPool::warm_fn_, this);
}

void PinnedSlotPool::warm_fn_() {
    const double gib_per_slot = slot_bytes_ / (1024.0 * 1024.0 * 1024.0);
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("pinned_pool[{}]: warming {} × {:.2f} GiB ({:.2f} GiB total)",
                 name_, slots_.size(), gib_per_slot,
                 slots_.size() * gib_per_slot);
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        void* p = nullptr;
        const auto ti = std::chrono::steady_clock::now();
        if (auto err = cudaHostAlloc(&p, slot_bytes_, cudaHostAllocPortable);
            err != cudaSuccess)
        {
            spdlog::warn("pinned_pool[{}]: cudaHostAlloc slot {} failed: {} — leaving "
                         "remaining {} slots unallocated (acquire will fall back to ad-hoc)",
                         name_, i, cudaGetErrorString(err), slots_.size() - i);
            warm_complete_.store(true, std::memory_order_release);
            cv_.notify_all();
            return;
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - ti).count();
        {
            std::lock_guard lg(mu_);
            slots_[i].ptr = p;
            slots_[i].allocated = true;
        }
        cv_.notify_all();
        spdlog::info("pinned_pool[{}]: slot {} ready ({:.2f} GiB in {} ms)",
                     name_, i, gib_per_slot, ms);
    }
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    warm_complete_.store(true, std::memory_order_release);
    cv_.notify_all();
    spdlog::info("pinned_pool[{}]: warm complete in {} ms", name_, total_ms);
}

PinnedSlotPool::Slot PinnedSlotPool::acquire(std::size_t bytes) {
    // Bigger than any slot in this pool → ad-hoc.
    if (bytes > slot_bytes_) {
        void* p = nullptr;
        if (auto err = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
            err != cudaSuccess)
        {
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
        spdlog::info("pinned_pool[{}]: ad-hoc alloc {:.2f} GiB (exceeds slot {:.2f} GiB)",
                     name_,
                     bytes / (1024.0 * 1024.0 * 1024.0),
                     slot_bytes_ / (1024.0 * 1024.0 * 1024.0));
        return Slot{p, bytes, -1};
    }

    // Wait for a free, allocated slot.
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(kWaitMs);
    std::unique_lock lk(mu_);
    while (true) {
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].allocated && !slots_[i].in_use) {
                slots_[i].in_use = true;
                return Slot{slots_[i].ptr, slot_bytes_, static_cast<int>(i)};
            }
        }
        // Are there allocated slots at all, and is the warm thread done?
        // If warming is over and still nothing free, no point waiting longer.
        const bool any_alloc = [&]{
            for (auto& s : slots_) if (s.allocated) return true;
            return false;
        }();
        if (warm_complete_.load(std::memory_order_acquire) && !any_alloc) {
            // Warming totally failed — go straight to ad-hoc.
            break;
        }
        if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) break;
    }
    lk.unlock();

    spdlog::warn("pinned_pool[{}]: no free slot after {} ms — falling back to ad-hoc alloc",
                 name_, kWaitMs);
    void* p = nullptr;
    if (auto err = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
        err != cudaSuccess)
    {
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
    return Slot{p, bytes, -1};
}

void PinnedSlotPool::release(Slot s) {
    if (!s.ptr) return;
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
}

PinnedSlotPool::Stats PinnedSlotPool::stats() const {
    std::lock_guard lg(mu_);
    Stats st{};
    st.num_slots  = slots_.size();
    st.slot_bytes = slot_bytes_;
    for (const auto& s : slots_) {
        if (s.in_use)    ++st.in_use;
        if (s.allocated) ++st.allocated;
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

void init_global_pinned_pools(std::size_t large_slot_bytes, std::size_t large_num_slots,
                              std::size_t medium_slot_bytes, std::size_t medium_num_slots)
{
    std::lock_guard lg(g_pool_mu);
    if (!g_large && large_num_slots > 0) {
        g_large = std::make_unique<PinnedSlotPool>(large_slot_bytes, large_num_slots, "large");
        g_large->start_warm();
    }
    if (!g_medium && medium_num_slots > 0) {
        g_medium = std::make_unique<PinnedSlotPool>(medium_slot_bytes, medium_num_slots, "medium");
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
