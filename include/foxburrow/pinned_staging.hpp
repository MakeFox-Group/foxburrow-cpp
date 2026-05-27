#pragma once

// PinnedStagingRing — small, fixed pools of page-locked host buffers used to
// stream PAGEABLE host data to the GPUs at DMA speed, without pinning the data
// itself.
//
// The model RAM cache holds ready-to-upload tensors in ordinary PAGEABLE
// memory (reclaimable, never page-locked, no per-model cudaHostAlloc). A GPU's
// DMA engine can only move pinned memory, so to copy a cached tensor to a card
// we stream it in chunks: memcpy(pageable -> pinned staging) then
// cudaMemcpyAsync(pinned staging -> device), pipelined so the next chunk's
// memcpy overlaps the current chunk's DMA.
//
// These rings are the ONLY pinned host memory in the process: a handful of
// fixed buffers PER DEVICE, cudaHostAlloc'd ONCE (lazily on first use of a
// device) and reused forever. There is no runtime cudaHostAlloc on any hot
// path — which is what was serializing every GPU's cudaMalloc on the driver
// allocation lock and freezing the burrow.
//
// One sub-ring PER DEVICE: CUDA events are device-bound (cudaEventRecord
// requires the event and stream share a device), and buffer reuse is gated on
// the prior DMA's event, so each device owns its own buffers + events with no
// cross-device coordination.

#include <condition_variable>
#include <cstddef>
#include <cuda_runtime.h>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class PinnedStagingRing {
public:
    // Process-wide instance.
    static PinnedStagingRing& instance();

    // Record the per-device ring geometry. Buffers are allocated lazily the
    // first time a given device is used (under that device's guard), so this
    // just stores the shape; it does not allocate. Safe to call once at start.
    void configure(std::size_t count_per_device, std::size_t buffer_bytes);

    // Stream `bytes` from PAGEABLE host `src` to `dst` on device `device_index`,
    // chunked through that device's ring on `stream` (async w.r.t. the host;
    // ordered on `stream`). The per-chunk host memcpy is synchronous, but each
    // DMA is enqueued and overlapped with the next chunk's memcpy. Returns once
    // all chunks are enqueued on `stream`; the caller syncs `stream` as usual.
    void copy_h2d(void* dst, const void* src, std::size_t bytes,
                  cudaStream_t stream, int device_index);

    std::size_t buffer_bytes() const { return buf_bytes_; }

private:
    PinnedStagingRing() = default;

    struct Buf {
        void*       ptr = nullptr;
        cudaEvent_t ev  = nullptr;   // records the buffer's last DMA on this device's stream
        bool        ev_pending = false;
    };

    // Per-device sub-ring: its own pinned buffers, device-bound events, and a
    // free list guarded by `mu`.
    struct DeviceRing {
        std::mutex                mu;
        std::condition_variable   cv;
        std::vector<Buf>          bufs;
        // FIFO free list: hand out the OLDEST returned buffer so its in-flight
        // DMA has had the most time to finish before we reuse (memcpy over) it.
        // A LIFO/stack would hand back the just-issued buffer and force an
        // immediate cudaEventSynchronize, serializing memcpy against DMA.
        std::deque<std::size_t>   free;
        bool                      alloc_failed = false;
    };

    DeviceRing& ring_for(int device_index);

    std::mutex                                            map_mu_;
    std::unordered_map<int, std::unique_ptr<DeviceRing>>  rings_;
    std::size_t  count_per_device_ = 8;
    std::size_t  buf_bytes_        = 256ULL * 1024 * 1024;
};

}  // namespace foxburrow
