#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/h2d_transfer_scope.hpp"
#include "foxburrow/io_meter.hpp"
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/cuda_arena.hpp"

#include <chrono>
#include <sys/resource.h>

#include "foxburrow/numa.hpp"
#include "foxburrow/shared_module_guard.hpp"   // poison_device on a sticky H2D fault
#include "foxburrow/gpus.hpp"      // local sticky-fault exclusion

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <ATen/ops/empty.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

namespace foxburrow {

namespace {

struct CopyUsage {
    std::uint64_t cpu_us = 0, minor_faults = 0, major_faults = 0, failures = 0;
};

// Two thread-local snapshots per executed slice, with no shared sampling lock.
// Summed CPU time distinguishes memory work/page faults from worker descheduling.
CopyUsage measured_copy(void* destination, const void* source, std::size_t bytes) {
    rusage before{}, after{};
    const bool begin_ok = getrusage(RUSAGE_THREAD, &before) == 0;
    std::memcpy(destination, source, bytes);
    const bool end_ok = getrusage(RUSAGE_THREAD, &after) == 0;
    if (!begin_ok || !end_ok) return {0, 0, 0, 1};
    const auto cpu = [](const rusage& value) {
        return static_cast<std::uint64_t>(value.ru_utime.tv_sec + value.ru_stime.tv_sec) * 1000000ull
            + value.ru_utime.tv_usec + value.ru_stime.tv_usec;
    };
    return {cpu(after) - cpu(before),
        static_cast<std::uint64_t>(std::max(0L, after.ru_minflt - before.ru_minflt)),
        static_cast<std::uint64_t>(std::max(0L, after.ru_majflt - before.ru_majflt)), 0};
}

// Completion failures quarantine staging storage. Sticky device faults also
// remove the card from local placement; unrelated cards remain available.
void note_staging_cuda_error(int device_index, const char* what, cudaError_t e) {
    const char* msg = cudaGetErrorString(e);
    if (card_effect(cuda_error_reason(e)) != CardEffect::OfflineSticky) {
        spdlog::error("PinnedStagingRing[dev {}]: {}: {}", device_index, what, msg);
        return;
    }
    static std::mutex mu;
    static std::set<int> poisoned;
    bool first = false;
    {
        std::lock_guard<std::mutex> lk(mu);
        first = poisoned.insert(device_index).second;
    }
    if (!first) return;   // already excluded — do not spam
    // A sticky fault surfacing in an H2D copy during a load unwinds through
    // no fence (publish_writer_fence runs only after a successful load), so
    // the guard's event quarantine would never learn of this death; latch
    // it here like the other two detectors (round-9 audit).
    foxburrow::poison_device(device_index);
    spdlog::error("PinnedStagingRing[dev {}]: {}: {} — STICKY CUDA FAULT: this device's "
                  "context is poisoned and every later operation on it will fail. Taking "
                  "cuda:{} OUT OF ROTATION locally (the burrow keeps serving its other "
                  "cards). A DAEMON RESTART is required to clear the context; the silicon "
                  "is usually fine.",
                  device_index, what, msg, device_index);
    try {
        if (Gpus::initialised()) {
            for (auto* g : Gpus::instance().all()) {
                if (!g || g->cuda_index() != device_index) continue;
                // announce=false → LOCAL exclusion (audit B3): the scheduler skips the
                // card and capacity shrinks, but the whole burrow is NOT marked down.
                g->go_offline(std::string("sticky CUDA fault in staging ring: ") + msg,
                              /*announce=*/false, /*restart=*/true);
            }
        }
    } catch (...) { /* never let health bookkeeping throw out of the copy path */ }
}

[[noreturn]] void throw_staging_cuda_error(int device_index, const char* what,
                                          cudaError_t error) {
    note_staging_cuda_error(device_index, what, error);
    throw_cuda_error(error, std::string("pinned_staging: ") + what);
}

}  // namespace

// Copies must not depend on the inference library's optional OpenMP build or
// process-wide intraop pool. Keep a bounded set of NUMA-local workers per card;
// concurrent uploaders share it without multiplying their CPU parallelism.
// Immutable multi-GiB source slabs carry an explicit non-migrating memory
// policy before publication, so binding these workers no longer pulls source
// mappings toward the GPU node. It does keep writes into the pinned destination
// buffers local to the PCIe root complex.
class PinnedStagingRing::CopyPool {
public:
    struct Slice { void* destination; const void* source; std::size_t bytes; };
    struct Batch {
        std::vector<Slice> slices;
        std::size_t next = 0;
        std::mutex mutex;
        std::condition_variable done;
        std::size_t remaining = 0;
        CopyUsage usage;
        std::chrono::steady_clock::time_point queued_at;
        std::uint64_t queue_ns = 0;
    };

    // (its workers: the ring's own count, at most its buffers)
    std::size_t threads() const { return workers_.size(); }

    CopyPool(std::size_t count, int node) {
        try {
            for (std::size_t i = 0; i < count; ++i)
                workers_.emplace_back([this, node] {
                    try { if (node >= 0) numa::bind_thread_to_node(node); }
                    catch (...) {
                        try { spdlog::warn("PinnedStagingRing: copy worker NUMA binding failed for node {}", node); }
                        catch (...) {}
                    }
                    for (;;) {
                        std::shared_ptr<Batch> batch;
                        Slice slice;
                        {
                            std::unique_lock lock(mutex_);
                            ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                            if (queue_.empty()) return;
                            batch = queue_.front();
                            if (batch->next == 0)
                                batch->queue_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - batch->queued_at).count();
                            slice = batch->slices[batch->next++];
                            if (batch->next == batch->slices.size()) queue_.pop_front();
                        }
                        const auto usage = measured_copy(slice.destination, slice.source, slice.bytes);
                        {
                            std::lock_guard lock(batch->mutex);
                            batch->usage.cpu_us += usage.cpu_us;
                            batch->usage.minor_faults += usage.minor_faults;
                            batch->usage.major_faults += usage.major_faults;
                            batch->usage.failures += usage.failures;
                            if (--batch->remaining == 0) batch->done.notify_one();
                        }
                    }
                });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~CopyPool() { stop(); }

    void copy(std::shared_ptr<Batch> batch) {
        if (batch->slices.empty()) return;
        if (batch->slices.size() == 1) {
            const auto& slice = batch->slices.front();
            batch->usage = measured_copy(slice.destination, slice.source, slice.bytes);
            return;
        }
        batch->remaining = batch->slices.size();
        {
            std::lock_guard lock(mutex_);
            batch->queued_at = std::chrono::steady_clock::now();
            queue_.push_back(batch);
        }
        ready_.notify_all();
        std::unique_lock lock(batch->mutex);
        batch->done.wait(lock, [&] { return batch->remaining == 0; });
    }
private:
    void stop() noexcept {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::shared_ptr<Batch>> queue_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

PinnedStagingRing::DeviceRing::DeviceRing() = default;
PinnedStagingRing::DeviceRing::~DeviceRing() = default;

PinnedStagingRing& PinnedStagingRing::instance() {
    static PinnedStagingRing ring;
    return ring;
}

void PinnedStagingRing::configure(std::size_t count_per_device, std::size_t buffer_bytes,
                                  std::size_t copy_threads,
                                  std::size_t copy_chunk_bytes) {
    count_per_device_ = std::max<std::size_t>(2, count_per_device);
    buf_bytes_        = std::max<std::size_t>(std::size_t{1} << 20, buffer_bytes);
    copy_threads_     = std::clamp<std::size_t>(copy_threads, 1, count_per_device_);
    copy_chunk_bytes_ = std::clamp<std::size_t>(copy_chunk_bytes,
                                                std::size_t{1} << 20, buf_bytes_);
    spdlog::info("PinnedStagingRing: configured {} × {:.0f} MiB pinned staging buffers "
                 "per device ({:.2f} GiB/device), {} pageable-copy workers, "
                 "{:.0f} MiB logical chunks",
                 count_per_device_, buf_bytes_ / (1024.0 * 1024.0),
                 count_per_device_ * buf_bytes_ / (1024.0 * 1024.0 * 1024.0),
                 copy_threads_, copy_chunk_bytes_ / (1024.0 * 1024.0));
}

void PinnedStagingRing::preallocate(const std::vector<int>& device_nodes, const std::vector<std::size_t>& device_buffers) {
    if (!rings_.empty()) return;  // idempotent
    rings_.resize(device_nodes.size());
    bool complete = false;
    const auto rollback = c10::make_scope_exit([&] {
        if (complete) return;
        // Preallocation submits no DMA. Roll back every completed device as
        // well as the partial one if allocation or worker creation throws.
        // Runtime destruction deliberately retains potentially pending DMA
        // storage, so it cannot perform this startup-only cleanup for us.
        int previous = -1;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess;
        for (std::size_t dev = 0; dev < rings_.size(); ++dev) {
            auto& ring = rings_[dev];
            if (!ring) continue;
            ring->copy_pool.reset();
            (void)cudaSetDevice(static_cast<int>(dev));
            for (auto& buffer : ring->bufs) {
                if (buffer.ev) (void)cudaEventDestroy(buffer.ev);
                if (buffer.ptr) (void)cudaFreeHost(buffer.ptr);
            }
        }
        rings_.clear();
        if (restore) (void)cudaSetDevice(previous);
    });
    for (std::size_t dev = 0; dev < device_nodes.size(); ++dev) {
        const int node = device_nodes[dev];
        // Disabled device ordinals have no pool and cannot submit transfers.
        if (node < 0) continue;
        // (a device's own count where one is given, else the configured one)
        const std::size_t count = dev < device_buffers.size() && device_buffers[dev] > 0 ? device_buffers[dev]
                                                                                         : count_per_device_;
        rings_[dev] = std::make_unique<DeviceRing>();
        auto* dr = rings_[dev].get();
        dr->numa_node = node;

        // Bind the allocating thread to the GPU's NUMA node so the pinned pages
        // land locally (first-touch), then allocate under a CUDAGuard so the
        // device-bound events are created on the right device. Unbind before the
        // next device — its node may differ.
        cudaError_t allocation_error = cudaSuccess;
        {
            const bool bound = numa::bind_thread_to_node(node);
            const auto unbind = c10::make_scope_exit([&] {
                if (bound) { try { numa::unbind_thread(); } catch (...) {} }
            });
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
            dr->bufs.resize(count);
            for (std::size_t i = 0; i < count; ++i) {
                if (auto err = cudaHostAlloc(&dr->bufs[i].ptr, buf_bytes_, cudaHostAllocPortable);
                    err != cudaSuccess) {
                    allocation_error = err;
                    break;
                }
                std::memset(dr->bufs[i].ptr, 0, buf_bytes_);
                if (auto error = cudaEventCreateWithFlags(&dr->bufs[i].ev, cudaEventDisableTiming);
                    error != cudaSuccess) {
                    allocation_error = error;
                    break;
                }
                dr->free.push_back(i);
            }
        }
        if (allocation_error != cudaSuccess)
            throw_staging_cuda_error(static_cast<int>(dev), "boot staging allocation", allocation_error);
        dr->copy_pool = std::make_unique<CopyPool>(std::min(copy_threads_, count), node);
        spdlog::info("PinnedStagingRing[dev {}]: {} × {:.0f} MiB pinned staging buffers "
                     "ready on NUMA node {} ({:.2f} GiB)",
                     dev, count, buf_bytes_ / (1024.0 * 1024.0), node,
                     static_cast<double>(count * buf_bytes_) / (1024.0 * 1024.0 * 1024.0));
    }
    complete = true;
}

void PinnedStagingRing::initialize_transfers() {
    if (transfers_initialized_) return;
    fb::AllocOwnerScope owner("boot staging transfer initialization");
    fb::LifetimeScope lifetime(fb::Lifetime::Workspace);
    for (std::size_t device = 0; device < rings_.size(); ++device) {
        auto* ring = rings_[device].get();
        if (!ring) continue;
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        const auto start = std::chrono::steady_clock::now();
        const auto stream = c10::cuda::getCurrentCUDAStream(device);
        auto destination = at::empty({static_cast<int64_t>(buf_bytes_)},
            at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device));
        const auto checked = [&](cudaError_t error, const char* operation) {
            if (error == cudaSuccess) return;
            ring->transfer_failed.store(true, std::memory_order_release);
            throw_staging_cuda_error(static_cast<int>(device), operation, error);
        };
        // One scratch destination is reused sequentially. Full buffer ranges
        // establish their actual DMA mappings; events remain owned by the ring.
        for (auto& buffer : ring->bufs) {
            checked(cudaMemcpyAsync(destination.data_ptr(), buffer.ptr, buf_bytes_,
                cudaMemcpyHostToDevice, stream.stream()), "boot staging DMA");
            checked(cudaEventRecord(buffer.ev, stream.stream()), "boot staging event record");
            buffer.ev_pending = true;
        }
        for (auto& buffer : ring->bufs) {
            checked(cudaEventSynchronize(buffer.ev), "boot staging event completion");
            buffer.ev_pending = false;
        }
        spdlog::info("PinnedStagingRing[dev {}]: initialized {} buffers / {} MiB of DMA and event state in {:.3f}s",
            device, ring->bufs.size(), ring->bufs.size() * buf_bytes_ / (1024 * 1024),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    transfers_initialized_ = true;
}

PinnedStagingRing::DeviceRing* PinnedStagingRing::ring_for(int device_index) {
    // Lock-free: the vector is sized once in preallocate() and never resized.
    if (device_index < 0 || static_cast<std::size_t>(device_index) >= rings_.size())
        return nullptr;
    return rings_[device_index].get();
}

cudaStream_t PinnedStagingRing::fill_stream(int device_index, cudaStream_t lane) {
    DeviceRing* drp = ring_for(device_index);
    if (!drp) throw std::runtime_error("pinned_staging: device has no staging ring for a fill stream");
    DeviceRing& dr = *drp;
    std::lock_guard<std::mutex> lk(dr.mu);
    for (const auto& [of, fill] : dr.fills)
        if (of == lane) return fill;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    int least = 0, greatest = 0;
    if (auto e = cudaDeviceGetStreamPriorityRange(&least, &greatest); e != cudaSuccess)
        throw_staging_cuda_error(device_index, "cudaDeviceGetStreamPriorityRange", e);
    cudaStream_t made = nullptr;
    if (auto e = cudaStreamCreateWithPriority(&made, cudaStreamNonBlocking, greatest); e != cudaSuccess)
        throw_staging_cuda_error(device_index, "cudaStreamCreateWithPriority", e);
    try {
        dr.fills.emplace_back(lane, made);
    } catch (...) {
        (void)cudaStreamDestroy(made);
        throw;
    }
    return made;
}

bool PinnedStagingRing::fill_streams(int device_index, std::vector<cudaStream_t>& out) noexcept {
    DeviceRing* drp = ring_for(device_index);
    if (!drp) return true;
    std::lock_guard<std::mutex> lk(drp->mu);
    try {
        for (const auto& fill : drp->fills) out.push_back(fill.second);
    } catch (...) {
        return false;   // (no room: the vacate fence is degraded -- quarantined -- never partial)
    }
    return true;
}

void PinnedStagingRing::copy_h2d(void* dst, const void* src, std::size_t bytes,
                                 cudaStream_t stream, int device_index) {
    if (bytes == 0) return;

    if (fb::VmmSpace::capture_gate_up()) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (auto error = cudaStreamIsCapturing(stream, &capture); error != cudaSuccess)
            throw_staging_cuda_error(device_index, "cudaStreamIsCapturing", error);
        // A captured memcpy would retain this reusable host address across
        // replays. Graph inputs must be uploaded before capture/replay begins.
        if (capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("pinned_staging: host uploads must precede graph capture");
    }

    H2DTransferScope transfer(bytes);
    DeviceRing* drp = ring_for(device_index);
    if (!drp || drp->bufs.empty())
        throw std::runtime_error("pinned_staging: device has no boot-allocated staging buffers");
    if (drp->transfer_failed.load(std::memory_order_acquire))
        throw std::runtime_error("pinned_staging: device staging buffers are quarantined");
    DeviceRing& dr = *drp;
    dr.transfers.fetch_add(1, std::memory_order_relaxed);
    // (E53: a slot fill's copy on its fill's stream -- the slot's prior users fenced onto it at commit_fill -- every
    //  other copy on the caller's stream, its destination's users ordered there)
    const cudaStream_t fill = fb::Arena::fill_stream_holding(dst, bytes);
    const cudaStream_t copying = fill != nullptr ? fill : stream;
    if (fill != nullptr) dr.fill_transfers.fetch_add(1, std::memory_order_relaxed);
    // (E53: this copy's facts for the component load's line -- its buffer waits, summed below)
    std::uint64_t event_wait_ns = 0, freelist_wait_ns = 0;
    const auto tally = c10::make_scope_exit([&] {
        add_component_h2d_copy(fill != nullptr, event_wait_ns, freelist_wait_ns);
    });

    // cudaEventRecord requires the CURRENT device to match the event's device,
    // and callers (e.g. the SDXL load path) don't always have the right device
    // current when they invoke us. Make the ring self-sufficient: pin the
    // current device to `device_index` for all the CUDA calls below.
    c10::cuda::CUDAGuard dev_guard(static_cast<c10::DeviceIndex>(device_index));

    auto* d = static_cast<std::byte*>(dst);
    const auto* s = static_cast<const std::byte*>(src);
    std::size_t off = 0;
    struct FailureGuard {
        DeviceRing& ring;
        bool complete = false;
        ~FailureGuard() {
            if (complete) return;
            // Missing completion proof forbids both reuse and freeing. Wake
            // other borrowers so exhausting the ring cannot strand waiters.
            {
                std::lock_guard<std::mutex> lk(ring.mu);
                ring.transfer_failed.store(true, std::memory_order_release);
            }
            ring.cv.notify_all();
        }
    } failure{dr};
    struct Chunk { std::size_t index, offset, bytes; };
    // Preserve a second buffer bank for the following wave. With one wave as
    // large as the whole ring, each cycle copied 2 GiB on CPU, submitted it,
    // then waited for every buffer before doing more CPU work: pageable copy
    // and PCIe DMA alternated. Half-ring waves let the next bank fill while the
    // previous bank is in flight, without adding storage or changing ordering.
    // (this ring's own copy workers: a ring of fewer buffers has fewer)
    const auto threads = dr.copy_pool->threads();
    const auto wave_buffers = std::max<std::size_t>(1,
        std::min(threads, dr.bufs.size() / 2));
    while (off < bytes) {
        std::vector<Chunk> wave;
        wave.reserve(wave_buffers);
        while (wave.size() < wave_buffers && off < bytes) {
            std::size_t idx;
            {
                std::unique_lock<std::mutex> lk(dr.mu);
                // Never hold a partial wave while waiting for another buffer:
                // concurrent callers could otherwise each retain part of the
                // pool and wait forever for the remaining part.
                if (dr.free.empty() && !wave.empty()) break;
                const bool lent_out = dr.free.empty();
                if (lent_out) dr.freelist_waits.fetch_add(1, std::memory_order_relaxed);
                const auto waiting_since = std::chrono::steady_clock::now();
                dr.cv.wait(lk, [&] {
                    return dr.transfer_failed.load(std::memory_order_acquire) || !dr.free.empty();
                });
                // (E53: every buffer lent to other copies -- the component load's free-list wait)
                if (lent_out)
                    freelist_wait_ns += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - waiting_since).count());
                if (dr.transfer_failed.load(std::memory_order_acquire))
                    throw std::runtime_error("pinned_staging: device staging buffers are quarantined");
                // (E66) A free buffer whose last DMA is done first, the oldest only when none is: a buffer goes back
                // on the list as soon as its DMA is enqueued, on the copying stream -- a lane's, behind every kernel
                // the lane has queued -- so taking the oldest made any copy on the card wait for another lane's
                // kernels (a gemma4-vision fill on lane 2 spent 27.3 s of 27.5 in this wait while two
                // moss_dit_sample_hires stages ran on lanes 0 and 1). A non-blocking query per free buffer, under the
                // ring's lock (the list's buffers are no copy's while on it).
                auto pick = dr.free.begin();
                for (auto it = dr.free.begin(); it != dr.free.end(); ++it) {
                    Buf& candidate = dr.bufs[*it];
                    if (candidate.ev_pending) {
                        const auto ready = cudaEventQuery(candidate.ev);
                        if (ready == cudaErrorNotReady) {
                            (void)cudaGetLastError();   // (not an error: cleared, as c10's CUDAEvent::query does)
                            continue;
                        }
                        if (ready != cudaSuccess) throw_staging_cuda_error(device_index, "cudaEventQuery", ready);
                        candidate.ev_pending = false;
                    }
                    pick = it;
                    break;
                }
                idx = *pick;
                dr.free.erase(pick);
            }
            Buf& b = dr.bufs[idx];
            if (b.ev_pending) {
                const auto t0 = std::chrono::steady_clock::now();
                if (auto e = cudaEventSynchronize(b.ev); e != cudaSuccess)
                    throw_staging_cuda_error(device_index, "cudaEventSynchronize", e);
                dr.ev_syncs.fetch_add(1, std::memory_order_relaxed);
                const auto waited = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                dr.ev_block_ns.fetch_add(waited, std::memory_order_relaxed);
                event_wait_ns += waited;
                b.ev_pending = false;
            }
            const auto n = std::min(copy_chunk_bytes_, bytes - off);
            wave.push_back({idx, off, n});
            off += n;
        }

        const auto copy_started = std::chrono::steady_clock::now();
        CopyUsage usage;
        std::uint64_t queue_ns = 0;
        if (wave.size() == 1 && (wave.front().bytes < (std::size_t{1} << 20) || threads == 1)) {
            const auto& chunk = wave.front();
            usage = measured_copy(dr.bufs[chunk.index].ptr, s + chunk.offset, chunk.bytes);
        } else {
            auto batch = std::make_shared<CopyPool::Batch>();
            batch->slices.reserve(wave.size() * threads);
            for (const auto& chunk : wave) {
                // Model tensors smaller than one DMA chunk still benefit from
                // CPU parallelism. Align partition boundaries to cache lines.
                const auto part = ((chunk.bytes + threads - 1) / threads + 63) & ~std::size_t{63};
                for (std::size_t at = 0; at < chunk.bytes; at += part)
                    batch->slices.push_back({
                        static_cast<std::byte*>(dr.bufs[chunk.index].ptr) + at,
                        s + chunk.offset + at, std::min(part, chunk.bytes - at)});
            }
            dr.copy_pool->copy(batch);
            usage = batch->usage;
            queue_ns = batch->queue_ns;
        }
        dr.h2d_worker_cpu_us.fetch_add(usage.cpu_us, std::memory_order_relaxed);
        dr.h2d_worker_minor_faults.fetch_add(usage.minor_faults, std::memory_order_relaxed);
        dr.h2d_worker_major_faults.fetch_add(usage.major_faults, std::memory_order_relaxed);
        dr.h2d_copy_queue_ns.fetch_add(queue_ns, std::memory_order_relaxed);
        dr.h2d_rusage_failures.fetch_add(usage.failures, std::memory_order_relaxed);

        const auto submit_started = std::chrono::steady_clock::now();
        dr.h2d_cpu_copy_ns.fetch_add(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                submit_started - copy_started).count()), std::memory_order_relaxed);

        // Preserve the copying stream's order (the caller's, or a fill's stream the caller waits on below). Any
        // consumer submitted after this call sees every DMA ahead of it, exactly as on the former serial path.
        for (const auto chunk : wave) {
            Buf& b = dr.bufs[chunk.index];
            dr.chunks.fetch_add(1, std::memory_order_relaxed);
            dr.bytes_staged.fetch_add(chunk.bytes, std::memory_order_relaxed);
            if (auto e = cudaMemcpyAsync(d + chunk.offset, b.ptr, chunk.bytes,
                                         cudaMemcpyHostToDevice, copying);
                e != cudaSuccess)
                throw_staging_cuda_error(device_index, "cudaMemcpyAsync", e);
            if (auto e = cudaEventRecord(b.ev, copying); e != cudaSuccess)
                throw_staging_cuda_error(device_index, "cudaEventRecord", e);
            b.ev_pending = true;
            {
                std::lock_guard<std::mutex> lk(dr.mu);
                dr.free.push_back(chunk.index);
            }
            dr.cv.notify_one();
        }
        dr.h2d_submit_ns.fetch_add(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - submit_started).count()),
            std::memory_order_relaxed);
    }
    if (fill != nullptr && fill != stream) {
        // (E53: the caller's stream waits for the fill's copy -- enqueue only; the event is free again once the wait
        //  is enqueued (a wait captures the event's state), so the ring keeps a few and reuses them)
        cudaEvent_t copied = nullptr;
        {
            std::lock_guard<std::mutex> lk(dr.mu);
            if (!dr.handoffs.empty()) {
                copied = dr.handoffs.back();
                dr.handoffs.pop_back();
            }
        }
        if (copied == nullptr)
            if (auto e = cudaEventCreateWithFlags(&copied, cudaEventDisableTiming); e != cudaSuccess)
                throw_staging_cuda_error(device_index, "cudaEventCreateWithFlags", e);
        const auto give_back = c10::make_scope_exit([&dr, copied] {
            try {
                std::lock_guard<std::mutex> lk(dr.mu);
                dr.handoffs.push_back(copied);
            } catch (...) {
                (void)cudaEventDestroy(copied);   // (no room to keep it: destroyed, CUDA keeping it for the wait)
            }
        });
        if (auto e = cudaEventRecord(copied, copying); e != cudaSuccess)
            throw_staging_cuda_error(device_index, "cudaEventRecord", e);
        if (auto e = cudaStreamWaitEvent(stream, copied, 0); e != cudaSuccess)
            throw_staging_cuda_error(device_index, "cudaStreamWaitEvent", e);
    }
    failure.complete = true;
}

void PinnedStagingRing::copy_d2h(void* dst, const void* src, std::size_t bytes,
                                 cudaStream_t stream, int device_index) {
    if (bytes == 0) return;
    IoScope transfer(IoPhase::D2H, bytes);
    DeviceRing* drp = ring_for(device_index);
    if (!drp || drp->bufs.empty())
        throw std::runtime_error("pinned_staging: device has no boot-allocated staging buffers");
    if (drp->transfer_failed.load(std::memory_order_acquire))
        throw std::runtime_error("pinned_staging: device staging buffers are quarantined");
    DeviceRing& dr = *drp;
    dr.transfers.fetch_add(1, std::memory_order_relaxed);
    c10::cuda::CUDAGuard dev_guard(static_cast<c10::DeviceIndex>(device_index));

    auto* destination = static_cast<std::byte*>(dst);
    const auto* source = static_cast<const std::byte*>(src);
    // Missing completion proof forbids both reuse and freeing, as on the way up.
    struct FailureGuard {
        DeviceRing& ring;
        bool complete = false;
        ~FailureGuard() {
            if (complete) return;
            {
                std::lock_guard<std::mutex> lk(ring.mu);
                ring.transfer_failed.store(true, std::memory_order_release);
            }
            ring.cv.notify_all();
        }
    } failure{dr};
    struct Chunk { std::size_t index, offset, bytes; };
    // THE SAME WAVES AS copy_h2d, the other way round. This was one buffer at a
    // time -- DMA, wait, one thread's memcpy, next -- so the card and the CPU
    // took turns and a 4.4 GiB pull ran at about 1 GB/s. Up to a wave of DMAs is
    // kept in flight: the oldest chunk is copied out by the ring's copy workers
    // as its DMA completes, and its place is refilled before the next one is
    // copied, so the card is never idle while the CPU copies. Half the ring at
    // most, and never chunks held in flight while waiting for a buffer (see
    // copy_h2d).
    const auto threads = dr.copy_pool->threads();
    const auto wave_buffers = std::max<std::size_t>(1, std::min(threads, dr.bufs.size() / 2));
    std::size_t offset = 0;
    std::deque<Chunk> wave;
    while (offset < bytes || !wave.empty()) {
        while (wave.size() < wave_buffers && offset < bytes) {
            std::size_t index;
            {
                std::unique_lock lock(dr.mu);
                if (dr.free.empty() && !wave.empty()) break;
                if (dr.free.empty()) dr.freelist_waits.fetch_add(1, std::memory_order_relaxed);
                dr.cv.wait(lock, [&] {
                    return dr.transfer_failed.load(std::memory_order_acquire) || !dr.free.empty();
                });
                if (dr.transfer_failed.load(std::memory_order_acquire))
                    throw std::runtime_error("pinned_staging: device staging buffers are quarantined");
                index = dr.free.front();
                dr.free.pop_front();
            }
            Buf& buffer = dr.bufs[index];
            if (buffer.ev_pending) {
                const auto started = std::chrono::steady_clock::now();
                if (auto error = cudaEventSynchronize(buffer.ev); error != cudaSuccess)
                    throw_staging_cuda_error(device_index, "cudaEventSynchronize", error);
                dr.ev_syncs.fetch_add(1, std::memory_order_relaxed);
                dr.ev_block_ns.fetch_add(static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - started).count()), std::memory_order_relaxed);
                buffer.ev_pending = false;
            }
            const auto count = std::min(copy_chunk_bytes_, bytes - offset);
            dr.chunks.fetch_add(1, std::memory_order_relaxed);
            dr.bytes_staged.fetch_add(count, std::memory_order_relaxed);
            if (auto error = cudaMemcpyAsync(buffer.ptr, source + offset, count, cudaMemcpyDeviceToHost, stream);
                error != cudaSuccess)
                throw_staging_cuda_error(device_index, "cudaMemcpyAsync D2H", error);
            if (auto error = cudaEventRecord(buffer.ev, stream); error != cudaSuccess)
                throw_staging_cuda_error(device_index, "cudaEventRecord D2H", error);
            buffer.ev_pending = true;
            wave.push_back({index, offset, count});
            offset += count;
        }
        {
            const auto chunk = wave.front();
            wave.pop_front();
            Buf& buffer = dr.bufs[chunk.index];
            if (auto error = cudaEventSynchronize(buffer.ev); error != cudaSuccess)
                throw_staging_cuda_error(device_index, "cudaEventSynchronize D2H", error);
            buffer.ev_pending = false;
            const auto copy_started = std::chrono::steady_clock::now();
            if (chunk.bytes < (std::size_t{1} << 20) || threads == 1) {
                std::memcpy(destination + chunk.offset, buffer.ptr, chunk.bytes);
            } else {
                auto batch = std::make_shared<CopyPool::Batch>();
                const auto part = ((chunk.bytes + threads - 1) / threads + 63) & ~std::size_t{63};
                for (std::size_t at = 0; at < chunk.bytes; at += part)
                    batch->slices.push_back({destination + chunk.offset + at,
                        static_cast<const std::byte*>(buffer.ptr) + at, std::min(part, chunk.bytes - at)});
                dr.copy_pool->copy(batch);
            }
            dr.d2h_cpu_copy_ns.fetch_add(static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - copy_started).count()), std::memory_order_relaxed);
            {
                std::lock_guard lock(dr.mu);
                dr.free.push_back(chunk.index);
            }
            dr.cv.notify_one();
        }
    }
    failure.complete = true;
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
        s.transfers      = dr->transfers.load(std::memory_order_relaxed);
        s.fill_transfers = dr->fill_transfers.load(std::memory_order_relaxed);
        s.ev_syncs      = dr->ev_syncs.load(std::memory_order_relaxed);
        s.ev_block_ms    = dr->ev_block_ns.load(std::memory_order_relaxed) / 1000000ull;
        s.freelist_waits = dr->freelist_waits.load(std::memory_order_relaxed);
        s.h2d_cpu_copy_ms = dr->h2d_cpu_copy_ns.load(std::memory_order_relaxed) / 1000000ull;
        s.d2h_cpu_copy_ms = dr->d2h_cpu_copy_ns.load(std::memory_order_relaxed) / 1000000ull;
        s.h2d_worker_cpu_us = dr->h2d_worker_cpu_us.load(std::memory_order_relaxed);
        s.h2d_worker_minor_faults = dr->h2d_worker_minor_faults.load(std::memory_order_relaxed);
        s.h2d_worker_major_faults = dr->h2d_worker_major_faults.load(std::memory_order_relaxed);
        s.h2d_copy_queue_us = dr->h2d_copy_queue_ns.load(std::memory_order_relaxed) / 1000ull;
        s.h2d_rusage_failures = dr->h2d_rusage_failures.load(std::memory_order_relaxed);
        s.h2d_submit_ms = dr->h2d_submit_ns.load(std::memory_order_relaxed) / 1000000ull;
        out.push_back(s);
    }
    return out;
}

}  // namespace foxburrow
