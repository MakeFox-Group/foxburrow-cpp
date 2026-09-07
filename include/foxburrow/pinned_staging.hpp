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
// fixed buffers PER DEVICE, cudaHostAlloc'd ONCE at startup (preallocate()) and
// reused forever. There is no runtime cudaHostAlloc on any hot path — which is
// what was serializing every GPU's cudaMalloc on the driver allocation lock and
// freezing the burrow.
//
// One sub-ring PER DEVICE, and each device's buffers are physically allocated
// on that GPU's NUMA node (the allocating thread is bound to the node before
// cudaHostAlloc, so Linux first-touch lands the pages locally). Reasons:
//   - CUDA events are device-bound (cudaEventRecord requires the event and
//     stream share a device), so each device owns its own events.
//   - Each device's ring is touched by exactly ONE thread — that GPU's single
//     GpuRunner — so the free-list mutex is uncontended and the hot path never
//     blocks. (The only other caller, the startup eager-load loop, runs before
//     the runners start, so it is temporally disjoint.)
//   - The pinned staging dest is node-local to the GPU, so the H2D DMA never
//     crosses the inter-socket link.
//
// Rings are preallocated for the full device set at startup; the per-call
// lookup is a bare vector index — no map, no lock.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace foxburrow {

class PinnedStagingRing {
public:
    // Process-wide instance.
    static PinnedStagingRing& instance();

    // Record the per-device ring geometry (count of buffers and bytes each).
    // Does not allocate; call before preallocate(). Safe to call once at start.
    void configure(std::size_t count_per_device, std::size_t buffer_bytes);

    // Allocate every device's ring up front. `device_nodes[d]` is the NUMA node
    // of CUDA device d (from Gpu::cpu_numa_node(); <0 means unknown → not bound).
    // For each device the allocating thread is bound to that node, the buffers
    // are cudaHostAlloc'd under a CUDAGuard(d) (events device-bound), then the
    // thread is unbound before moving to the next device (whose node may
    // differ). Idempotent. Must run after Gpus are initialised and before the
    // GpuRunners start consuming work.
    void preallocate(const std::vector<int>& device_nodes);

    // Stream `bytes` from PAGEABLE host `src` to `dst` on device `device_index`,
    // chunked through that device's ring on `stream` (async w.r.t. the host;
    // ordered on `stream`). The per-chunk host memcpy is synchronous, but each
    // DMA is enqueued and overlapped with the next chunk's memcpy. Returns once
    // all chunks are enqueued on `stream`; the caller syncs `stream` as usual.
    // A staging CUDA failure throws and quarantines the device's staging
    // buffers. Their pinned storage is retained without reuse for the process
    // lifetime, because a failed completion event cannot prove DMA is finished.
    void copy_h2d(void* dst, const void* src, std::size_t bytes,
                  cudaStream_t stream, int device_index);

    std::size_t buffer_bytes() const { return buf_bytes_; }

    // Per-device utilisation, for /api/v1/status. Read this before changing
    // [caches] staging_ring_count / staging_buffer_mib — the depth was never
    // measured, so any resize without it is a guess. Interpretation:
    //   freelist_waits > 0   should never happen by design (one runner thread
    //                        per device, buffer returned before the next take)
    //   ev_syncs ~ 0        ring is DEEPER than needed — it is locking host RAM
    //                        that the page cache / ZFS ARC could be using
    //   blocked_ms a large   ring is too shallow to keep the DMA engine fed
    //   share of wall time   continuously
    // Some blocking is correct: memcpy (~15 GB/s) must be paced by PCIe (~5.7).
    struct RingStats {
        int           device        = -1;
        int           numa_node     = -1;
        std::size_t   buffers       = 0;
        std::size_t   buffer_bytes  = 0;
        std::uint64_t chunks        = 0;
        std::uint64_t bytes_staged  = 0;
        // See the DeviceRing counters: pinned-source bytes went straight to the
        // card, pageable ones were memcpy'd through this ring first.
        std::uint64_t bytes_direct   = 0;
        std::uint64_t bytes_pageable = 0;
        std::uint64_t direct_xfers   = 0;
        std::uint64_t pageable_xfers = 0;
        std::uint64_t ev_syncs     = 0;
        std::uint64_t ev_block_ms   = 0;
        std::uint64_t freelist_waits = 0;
    };
    std::vector<RingStats> stats() const;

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
        std::atomic<bool>         transfer_failed{false};
        int                       numa_node    = -1;

        // ---- utilisation counters (lock-free, monotonic) --------------------
        // Sizing this ring has been guesswork because nothing measured it. What
        // actually matters is NOT "did we wait for a free buffer" — with one
        // runner thread per device and the buffer returned to the free list
        // immediately after cudaEventRecord, at most ONE buffer is ever
        // outstanding and the free list never empties. Ring depth instead sets
        // the REUSE DISTANCE: how many chunks of DMA may be in flight before we
        // come back around to a buffer whose transfer has not finished and have
        // to cudaEventSynchronize on it.
        //
        // NOTE ON READING THESE: ev_syncs is NOT a wait count. Once every buffer
        // has been used once, ev_pending is set on all of them, so ev_syncs
        // tracks `chunks` almost exactly — the sync usually returns immediately
        // because the DMA already finished. `ev_block_ns` is the only real
        // signal: it is the time actually spent waiting on the DMA engine.
        //
        // Some waiting is CORRECT — on a slow link a ~15 GB/s host memcpy must be
        // paced by PCIe. But if ev_block_ns stays near zero across tens of GiB
        // staged, the ring is deeper than it needs to be and is locking host RAM
        // the page cache / ZFS ARC could use.
        std::atomic<std::uint64_t> chunks{0};        // chunks staged
        std::atomic<std::uint64_t> bytes_staged{0};
        // WHICH ROUTE THE BYTES TOOK -- the fleet-wide check that every engine
        // really is uploading out of the page-locked cache pool.
        //
        // A pinned source DMAs straight to the card; a pageable one is memcpy'd
        // through this ring first, which costs a full extra pass over every byte
        // and caps the transfer at roughly a third of link rate. Both are
        // legitimate (the ring exists for the pageable case), but a WEIGHT load
        // going pageable means some component is not being served from the
        // pinned host master -- and that is invisible in a per-component log
        // when the component in question has no instrumentation of its own
        // (H3's DiT has no builder, so it never emits a restore line at all).
        //
        // These route counters cover this transport, including the streaming
        // block prefetcher. Direct tensor weight uploads use H2DTransferScope
        // for component/process totals and are outside the ring route census.
        std::atomic<std::uint64_t> bytes_direct{0};    // pinned source, straight DMA
        std::atomic<std::uint64_t> bytes_pageable{0};  // staged through this ring
        std::atomic<std::uint64_t> direct_xfers{0};
        std::atomic<std::uint64_t> pageable_xfers{0};
        std::atomic<std::uint64_t> ev_syncs{0};     // reuse hit an unfinished DMA
        std::atomic<std::uint64_t> ev_block_ns{0};   // ns spent in cudaEventSynchronize
        std::atomic<std::uint64_t> freelist_waits{0};// should stay 0 by design
    };

    // Bare index into the preallocated ring vector — no lock (the vector is
    // sized once at preallocate() and never resized). Returns nullptr if the
    // device has no ring (out of range or allocation failed) → caller falls
    // back to a direct pageable copy.
    DeviceRing* ring_for(int device_index);

    // Sized once by preallocate(); read-only afterward, so reads need no lock.
    std::vector<std::unique_ptr<DeviceRing>> rings_;
    std::size_t  count_per_device_ = 8;
    std::size_t  buf_bytes_        = 256ULL * 1024 * 1024;
};

}  // namespace foxburrow
