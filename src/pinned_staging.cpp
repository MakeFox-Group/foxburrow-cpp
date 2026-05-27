#include "foxburrow/pinned_staging.hpp"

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
    std::lock_guard<std::mutex> lk(map_mu_);
    count_per_device_ = std::max<std::size_t>(2, count_per_device);
    buf_bytes_        = std::max<std::size_t>(std::size_t{1} << 20, buffer_bytes);
    spdlog::info("PinnedStagingRing: configured {} × {:.0f} MiB pinned staging buffers "
                 "per device ({:.2f} GiB/device, allocated lazily on first use)",
                 count_per_device_, buf_bytes_ / (1024.0 * 1024.0),
                 count_per_device_ * buf_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

PinnedStagingRing::DeviceRing& PinnedStagingRing::ring_for(int device_index) {
    // One lock for the whole first-touch: a found ring returns immediately; a
    // missing one is allocated under the lock so two threads can't both build
    // (and leak) a sub-ring for the same device. After warmup this is a cheap
    // hash lookup per upload; allocation happens once per device.
    std::lock_guard<std::mutex> lk(map_mu_);
    auto it = rings_.find(device_index);
    if (it != rings_.end()) return *it->second;

    // Allocate this device's buffers under its guard (cudaHostAlloc'd once;
    // events are device-bound so they must be created with this device current).
    auto dr = std::make_unique<DeviceRing>();
    {
        c10::cuda::CUDAGuard g(device_index);
        int cur = -1;
        cudaGetDevice(&cur);
        if (cur != device_index)
            spdlog::error("PinnedStagingRing: ring_for({}) but current device is {} — "
                          "events would be created on the wrong device", device_index, cur);
        dr->bufs.resize(count_per_device_);
        for (std::size_t i = 0; i < count_per_device_; ++i) {
            if (auto err = cudaHostAlloc(&dr->bufs[i].ptr, buf_bytes_, cudaHostAllocPortable);
                err != cudaSuccess) {
                spdlog::error("PinnedStagingRing[dev {}]: cudaHostAlloc({:.0f} MiB) buffer {} "
                              "failed: {} — H2D on this device falls back to pageable copies",
                              device_index, buf_bytes_ / (1024.0 * 1024.0), i,
                              cudaGetErrorString(err));
                for (std::size_t j = 0; j < i; ++j) cudaFreeHost(dr->bufs[j].ptr);
                dr->bufs.clear();
                dr->alloc_failed = true;
                break;
            }
            cudaEventCreateWithFlags(&dr->bufs[i].ev, cudaEventDisableTiming);
            dr->free.push_back(i);
        }
    }
    if (!dr->alloc_failed) {
        spdlog::info("PinnedStagingRing[dev {}]: {} × {:.0f} MiB pinned staging buffers ready",
                     device_index, count_per_device_, buf_bytes_ / (1024.0 * 1024.0));
    }
    auto [iter, _] = rings_.emplace(device_index, std::move(dr));
    return *iter->second;
}

void PinnedStagingRing::copy_h2d(void* dst, const void* src, std::size_t bytes,
                                 cudaStream_t stream, int device_index) {
    if (bytes == 0) return;

    DeviceRing& dr = ring_for(device_index);
    if (dr.alloc_failed || dr.bufs.empty()) {
        // No staging buffers for this device: direct (pageable, slow) copy.
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
        return;
    }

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
            dr.cv.wait(lk, [&] { return !dr.free.empty(); });
            idx = dr.free.front();   // FIFO: oldest buffer, DMA most likely done
            dr.free.pop_front();
        }
        Buf& b = dr.bufs[idx];
        if (b.ev_pending) {
            if (auto e = cudaEventSynchronize(b.ev); e != cudaSuccess)
                spdlog::error("PinnedStagingRing[dev {}]: cudaEventSynchronize: {}",
                              device_index, cudaGetErrorString(e));
            b.ev_pending = false;
        }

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

}  // namespace foxburrow
