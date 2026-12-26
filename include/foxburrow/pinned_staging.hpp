#pragma once

// Pageable host masters upload through boot-allocated, NUMA-local pinned buffers.
// Each device has a concurrent FIFO pool. A borrower owns a buffer until its
// host memcpy and DMA enqueue finish; its event protects the previous DMA
// before the next borrower overwrites it. No per-model host registration or
// runtime pinned allocation is needed.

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
    void configure(std::size_t count_per_device, std::size_t buffer_bytes,
                   std::size_t copy_threads, std::size_t copy_chunk_bytes);

    // Allocate every device's ring up front. `device_nodes[d]` is the NUMA node
    // of CUDA device d; a negative entry denotes a disabled device.
    // For each device the allocating thread is bound to that node, the buffers
    // are cudaHostAlloc'd under a CUDAGuard(d) (events device-bound), then the
    // thread is unbound before moving to the next device (whose node may
    // differ). Idempotent. Must run after Gpus are initialised and before the
    // GpuRunners start consuming work. `device_buffers[d]`, where given and
    // positive, is device d's own buffer count (the configured one else).
    void preallocate(const std::vector<int>& device_nodes, const std::vector<std::size_t>& device_buffers = {});

    // Touch every retained buffer through DMA and record its event before the
    // final boot measurement, including lazy transfer/mapping resources.
    void initialize_transfers();

    // Stream `bytes` from PAGEABLE host `src` to `dst` on device `device_index`,
    // chunked through that device's ring on `stream` (async w.r.t. the host;
    // ordered on `stream`). A bounded group of pageable snapshots fills distinct
    // retained buffers concurrently; their DMAs are then enqueued in offset
    // order and overlap the following group. Returns once all chunks are
    // enqueued on `stream`; the caller syncs `stream` as usual.
    // A staging CUDA failure throws and quarantines the device's staging
    // buffers. Their pinned storage is retained without reuse for the process
    // lifetime, because a failed completion event cannot prove DMA is finished.
    // (E53) A copy whose destination lies in the weight slot this thread is filling (Arena::fill_stream_holding) runs
    // on that fill's stream, never behind the lane's in-flight kernels; `stream` then waits on it (an event, enqueue
    // only), so whatever the caller enqueues after this call reads the copied bytes.
    void copy_h2d(void* dst, const void* src, std::size_t bytes,
                  cudaStream_t stream, int device_index);
    // (E53) The fill stream of the lane whose stream is `lane`: one per lane stream, made on first use (non-blocking,
    // the device's highest priority -- never PyTorch's stream pool, whose round-robin can hand out a lane's own
    // stream), so a refill's wait on the card's readers delays only its own lane's fills. Throws if it cannot be made.
    cudaStream_t fill_stream(int device_index, cudaStream_t lane);
    // (the vacate fence's lister) every fill stream made on the card; false: one could not be listed (host memory)
    bool fill_streams(int device_index, std::vector<cudaStream_t>& out) noexcept;

    // Copy device storage into PAGEABLE host memory through the same retained
    // buffers. This operation is synchronous because `dst` is owned by the
    // caller and cannot be filled until the DMA into staging has completed.
    // No CUDA host allocation or registration occurs after boot.
    void copy_d2h(void* dst, const void* src, std::size_t bytes,
                  cudaStream_t stream, int device_index);

    std::size_t buffer_bytes() const { return buf_bytes_; }

    // Per-device utilisation for status and transfer cost telemetry. Event
    // blocking time measures DMA backpressure; freelist waits measure concurrent
    // borrower contention. Event reuse count alone is not a blocking count.
    struct RingStats {
        int           device        = -1;
        int           numa_node     = -1;
        std::size_t   buffers       = 0;
        std::size_t   buffer_bytes  = 0;
        std::uint64_t chunks        = 0;
        std::uint64_t bytes_staged  = 0;
        std::uint64_t fill_transfers = 0;   // (E53) transfers that copied on a fill stream
        std::uint64_t transfers = 0;
        std::uint64_t ev_syncs     = 0;
        std::uint64_t ready_picks  = 0;   // (E66) borrows that passed a not-ready buffer for a completed one
        std::uint64_t ev_block_ms   = 0;
        std::uint64_t freelist_waits = 0;
        std::uint64_t h2d_cpu_copy_ms = 0;
        std::uint64_t d2h_cpu_copy_ms = 0;   // wall time copy_d2h spent copying out of the ring
        std::uint64_t h2d_worker_cpu_us = 0;
        std::uint64_t h2d_worker_minor_faults = 0;
        std::uint64_t h2d_worker_major_faults = 0;
        std::uint64_t h2d_copy_queue_us = 0;
        std::uint64_t h2d_rusage_failures = 0;
        std::uint64_t h2d_submit_ms = 0;
    };
    std::vector<RingStats> stats() const;

private:
    PinnedStagingRing() = default;
    class CopyPool;

    struct Buf {
        void*       ptr = nullptr;
        cudaEvent_t ev  = nullptr;   // records the buffer's last DMA on this device's stream
        bool        ev_pending = false;
    };

    // Per-device sub-ring: its own pinned buffers, device-bound events, and a
    // free list guarded by `mu`.
    struct DeviceRing {
        DeviceRing();
        ~DeviceRing();
        std::unique_ptr<CopyPool> copy_pool;
        std::mutex                mu;
        std::condition_variable   cv;
        std::vector<Buf>          bufs;
        // Free list, in return order: a borrower takes the first buffer whose last DMA has completed
        // (take_free_locked_, E66), else the OLDEST -- its in-flight DMA has had the most time to finish before we
        // memcpy over it. A LIFO/stack would hand back the just-issued buffer and force an immediate
        // cudaEventSynchronize, serializing memcpy against DMA.
        std::deque<std::size_t>   free;
        std::atomic<bool>         transfer_failed{false};
        // (E53) the fill streams, by lane stream (under `mu`; never destroyed: the ring lives the process)
        std::vector<std::pair<cudaStream_t, cudaStream_t>> fills;
        std::atomic<std::uint64_t> fill_transfers{0};   // copy_h2d calls that took a fill stream
        std::vector<cudaEvent_t> handoffs;   // (E53, under `mu`) free events for a fill's hand-off to its caller
        int                       numa_node    = -1;

        std::atomic<std::uint64_t> chunks{0};
        std::atomic<std::uint64_t> bytes_staged{0};
        std::atomic<std::uint64_t> transfers{0};
        std::atomic<std::uint64_t> ev_syncs{0};     // reuse hit an unfinished DMA
        std::atomic<std::uint64_t> ready_picks{0};  // (E66) a borrow that passed a not-ready buffer
        std::atomic<std::uint64_t> ev_block_ns{0};   // ns spent in cudaEventSynchronize
        std::atomic<std::uint64_t> freelist_waits{0}; // concurrent borrower contention
        // Sum of caller wall time per wave, not CPU time across copy workers.
        std::atomic<std::uint64_t> h2d_cpu_copy_ns{0};
        std::atomic<std::uint64_t> d2h_cpu_copy_ns{0};
        std::atomic<std::uint64_t> h2d_worker_cpu_us{0};
        std::atomic<std::uint64_t> h2d_worker_minor_faults{0};
        std::atomic<std::uint64_t> h2d_worker_major_faults{0};
        std::atomic<std::uint64_t> h2d_copy_queue_ns{0};
        std::atomic<std::uint64_t> h2d_rusage_failures{0};
        std::atomic<std::uint64_t> h2d_submit_ns{0};
    };

    // Bare index into the preallocated ring vector — no lock (the vector is
    // sized once at preallocate() and never resized). Returns nullptr if the
    // device has no configured ring; copies then fail explicitly.
    DeviceRing* ring_for(int device_index);
    // (E66) One borrow for every copy, H2D and D2H. Under `dr.mu`, the free list not empty: the first free buffer
    // whose last DMA has completed (its event cleared; a non-blocking query), else the oldest, its event still
    // pending -- a buffer returns to the list when its DMA is ENQUEUED on the copying stream, a lane's behind that
    // lane's kernels, so taking the oldest made any copy on the card wait for another lane's work.
    static std::size_t take_free_locked_(DeviceRing& dr, int device_index);
    // A borrowed buffer whose last DMA may still run, waited out outside the lock and counted (ev_syncs,
    // ev_block_ns); the ns waited.
    static std::uint64_t settle_borrowed_(DeviceRing& dr, Buf& buffer, int device_index);

    // Sized once by preallocate(); read-only afterward, so reads need no lock.
    std::vector<std::unique_ptr<DeviceRing>> rings_;
    std::size_t  count_per_device_ = 8;
    std::size_t  buf_bytes_        = 256ULL * 1024 * 1024;
    std::size_t  copy_threads_     = 4;
    std::size_t  copy_chunk_bytes_ = 32ULL * 1024 * 1024;
    bool transfers_initialized_ = false;
};

}  // namespace foxburrow
