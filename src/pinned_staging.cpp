#include "foxburrow/pinned_staging.hpp"

#include <chrono>

#include "foxburrow/numa.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>

namespace foxburrow {

PinnedStagingRing& PinnedStagingRing::instance() {
    static PinnedStagingRing ring;
    return ring;
}

void PinnedStagingRing::configure(std::size_t count_per_device, std::size_t buffer_bytes) {
    count_per_device_ = std::max<std::size_t>(2, count_per_device);
    buf_bytes_        = std::max<std::size_t>(std::size_t{1} << 20, buffer_bytes);
    spdlog::info("PinnedStagingRing: configured {} × {:.0f} MiB pinned staging buffers "
                 "per device ({:.2f} GiB/device)",
                 count_per_device_, buf_bytes_ / (1024.0 * 1024.0),
                 count_per_device_ * buf_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void PinnedStagingRing::preallocate(const std::vector<int>& device_nodes) {
    if (!rings_.empty()) return;  // idempotent
    rings_.resize(device_nodes.size());
    for (std::size_t dev = 0; dev < device_nodes.size(); ++dev) {
        const int node = device_nodes[dev];
        // device_nodes is indexed by PHYSICAL cuda_index; a slot of -1 means "no such
        // enabled device at this ordinal" (e.g. a partially-enabled box). Skip it —
        // CUDAGuard on a non-existent ordinal throws and would kill startup. Its ring
        // stays null and ring_for() returns nullptr -> pageable-copy fallback.
        if (node < 0) continue;
        auto dr = std::make_unique<DeviceRing>();
        dr->numa_node = node;

        // Bind the allocating thread to the GPU's NUMA node so the pinned pages
        // land locally (first-touch), then allocate under a CUDAGuard so the
        // device-bound events are created on the right device. Unbind before the
        // next device — its node may differ.
        const bool bound = (node >= 0) && numa::bind_thread_to_node(node);
        {
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
            dr->bufs.resize(count_per_device_);
            for (std::size_t i = 0; i < count_per_device_; ++i) {
                if (auto err = cudaHostAlloc(&dr->bufs[i].ptr, buf_bytes_, cudaHostAllocPortable);
                    err != cudaSuccess) {
                    spdlog::error("PinnedStagingRing[dev {}]: cudaHostAlloc({:.0f} MiB) buffer {} "
                                  "failed: {} — H2D on this device falls back to pageable copies",
                                  dev, buf_bytes_ / (1024.0 * 1024.0), i, cudaGetErrorString(err));
                    // Free BOTH resources of every already-initialized buffer:
                    // each prior buffer also created an event at line below, so
                    // freeing only ptr would leak count_per_device_-1 events.
                    for (std::size_t j = 0; j < i; ++j) {
                        if (dr->bufs[j].ev)  cudaEventDestroy(dr->bufs[j].ev);
                        if (dr->bufs[j].ptr) cudaFreeHost(dr->bufs[j].ptr);
                    }
                    dr->bufs.clear();
                    dr->alloc_failed = true;
                    break;
                }
                cudaEventCreateWithFlags(&dr->bufs[i].ev, cudaEventDisableTiming);
                dr->free.push_back(i);
            }
        }
        if (bound) numa::unbind_thread();

        if (!dr->alloc_failed) {
            spdlog::info("PinnedStagingRing[dev {}]: {} × {:.0f} MiB pinned staging buffers "
                         "ready on NUMA node {} ({:.2f} GiB)",
                         dev, count_per_device_, buf_bytes_ / (1024.0 * 1024.0), node,
                         count_per_device_ * buf_bytes_ / (1024.0 * 1024.0 * 1024.0));
        }
        rings_[dev] = std::move(dr);
    }
}

PinnedStagingRing::DeviceRing* PinnedStagingRing::ring_for(int device_index) {
    // Lock-free: the vector is sized once in preallocate() and never resized.
    if (device_index < 0 || static_cast<std::size_t>(device_index) >= rings_.size())
        return nullptr;
    return rings_[device_index].get();
}

void PinnedStagingRing::copy_h2d(void* dst, const void* src, std::size_t bytes,
                                 cudaStream_t stream, int device_index) {
    if (bytes == 0) return;

    DeviceRing* drp = ring_for(device_index);
    if (!drp || drp->alloc_failed || drp->bufs.empty()) {
        // No staging buffers for this device: direct (pageable, slow) copy.
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
        return;
    }
    DeviceRing& dr = *drp;

    // cudaEventRecord requires the CURRENT device to match the event's device,
    // and callers (e.g. the SDXL load path) don't always have the right device
    // current when they invoke us. Make the ring self-sufficient: pin the
    // current device to `device_index` for all the CUDA calls below.
    c10::cuda::CUDAGuard dev_guard(static_cast<c10::DeviceIndex>(device_index));

    auto* d = static_cast<std::byte*>(dst);
    const auto* s = static_cast<const std::byte*>(src);
    std::size_t off = 0;
    while (off < bytes) {
        const std::size_t n = std::min(buf_bytes_, bytes - off);

        std::size_t idx;
        {
            std::unique_lock<std::mutex> lk(dr.mu);
            if (dr.free.empty()) dr.freelist_waits.fetch_add(1, std::memory_order_relaxed);
            dr.cv.wait(lk, [&] { return !dr.free.empty(); });
            idx = dr.free.front();   // FIFO: oldest buffer, DMA most likely done
            dr.free.pop_front();
        }
        Buf& b = dr.bufs[idx];
        if (b.ev_pending) {
            // Reuse caught up with an in-flight DMA. Time it: this is the ring's
            // real backpressure signal and the only thing that tells us whether
            // the depth is right (see DeviceRing's counters).
            const auto t0 = std::chrono::steady_clock::now();
            if (auto e = cudaEventSynchronize(b.ev); e != cudaSuccess)
                spdlog::error("PinnedStagingRing[dev {}]: cudaEventSynchronize: {}",
                              device_index, cudaGetErrorString(e));
            const auto dt = std::chrono::steady_clock::now() - t0;
            dr.ev_syncs.fetch_add(1, std::memory_order_relaxed);
            dr.ev_block_ns.fetch_add(
                static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count()),
                std::memory_order_relaxed);
            b.ev_pending = false;
        }
        dr.chunks.fetch_add(1, std::memory_order_relaxed);
        dr.bytes_staged.fetch_add(n, std::memory_order_relaxed);

        std::memcpy(b.ptr, s + off, n);                                      // pageable -> pinned
        if (auto e = cudaMemcpyAsync(d + off, b.ptr, n, cudaMemcpyHostToDevice, stream);
            e != cudaSuccess)
            spdlog::error("PinnedStagingRing[dev {}]: cudaMemcpyAsync({} bytes): {}",
                          device_index, n, cudaGetErrorString(e));
        if (auto e = cudaEventRecord(b.ev, stream); e != cudaSuccess)
            spdlog::error("PinnedStagingRing[dev {}]: cudaEventRecord: {}",
                          device_index, cudaGetErrorString(e));
        b.ev_pending = true;

        {
            std::lock_guard<std::mutex> lk(dr.mu);
            dr.free.push_back(idx);
        }
        dr.cv.notify_one();
        off += n;
    }
}


std::vector<PinnedStagingRing::RingStats> PinnedStagingRing::stats() const {
    std::vector<RingStats> out;
    out.reserve(rings_.size());
    for (std::size_t d = 0; d < rings_.size(); ++d) {
        const DeviceRing* dr = rings_[d].get();
        if (!dr) continue;
        RingStats s;
        s.device         = static_cast<int>(d);
        s.numa_node      = dr->numa_node;
        s.buffers        = dr->bufs.size();
        s.buffer_bytes   = buf_bytes_;
        s.chunks         = dr->chunks.load(std::memory_order_relaxed);
        s.bytes_staged   = dr->bytes_staged.load(std::memory_order_relaxed);
        s.ev_syncs      = dr->ev_syncs.load(std::memory_order_relaxed);
        s.ev_block_ms    = dr->ev_block_ns.load(std::memory_order_relaxed) / 1000000ull;
        s.freelist_waits = dr->freelist_waits.load(std::memory_order_relaxed);
        out.push_back(s);
    }
    return out;
}

}  // namespace foxburrow
