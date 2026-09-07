#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/h2d_transfer_scope.hpp"

#include <chrono>

#include "foxburrow/numa.hpp"
#include "foxburrow/events.hpp"    // is_sticky_gpu_fault
#include "foxburrow/shared_module_guard.hpp"   // poison_device on a sticky H2D fault
#include "foxburrow/gpus.hpp"      // local sticky-fault exclusion

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

namespace foxburrow {

namespace {

// A CUDA error in the staging ring used to be logged and silently degraded to a
// pageable copy. That is right for a transient/allocation failure, but WRONG for a
// STICKY context fault ("unspecified launch failure", illegal memory access,
// device-side assert, misaligned address): a poisoned context fails EVERY later
// operation on that device, so degrading just keeps feeding a dead card. Observed in
// prod: one 4070-Ti threw 8110 identical errors while the scheduler happily kept
// placing work on it, and nothing in the fleet's health surface reflected that the
// card was gone.
//
// A sticky fault is per-PROCESS (the context is poisoned, the silicon is usually
// fine), so it cannot be recovered in-process — the card must leave rotation. Offline
// it LOCALLY (announce=false: the scheduler stops placing, capacity drops, the bot
// routes elsewhere, and the burrow stays up serving its healthy cards) and say so ONCE
// per device instead of thousands of times.
void note_staging_cuda_error(int device_index, const char* what, cudaError_t e) {
    const char* msg = cudaGetErrorString(e);
    if (!is_sticky_gpu_fault(msg ? msg : "")) {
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
                              /*announce=*/false);
            }
        }
    } catch (...) { /* never let health bookkeeping throw out of the copy path */ }
}

[[noreturn]] void throw_staging_cuda_error(int device_index, const char* what,
                                          cudaError_t error) {
    note_staging_cuda_error(device_index, what, error);
    throw std::runtime_error(std::string("pinned_staging: ") + what + ": " +
                             cudaGetErrorString(error));
}

}  // namespace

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
                    dr->free.clear();
                    dr->alloc_failed = true;
                    break;
                }
                if (auto error = cudaEventCreateWithFlags(&dr->bufs[i].ev, cudaEventDisableTiming);
                    error != cudaSuccess) {
                    // Startup has not submitted any DMA, so these resources
                    // have no asynchronous owner and may be released now.
                    for (auto& b : dr->bufs) {
                        if (b.ev) cudaEventDestroy(b.ev);
                        if (b.ptr) cudaFreeHost(b.ptr);
                    }
                    dr->bufs.clear();
                    dr->free.clear();
                    dr->alloc_failed = true;
                    note_staging_cuda_error(static_cast<int>(dev), "cudaEventCreateWithFlags", error);
                    break;
                }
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

    // Per-component tally: every route out of this function (direct-pinned, ring-staged, and the
    // no-ring pageable fallback) is host->device traffic, so the calling thread's open
    // ComponentLoadScope diffs this counter to report ITS component's H2D bytes at fill end.
    H2DTransferScope transfer(bytes);
    DeviceRing* drp = ring_for(device_index);
    if (drp && drp->transfer_failed.load(std::memory_order_acquire))
        throw std::runtime_error("pinned_staging: device staging buffers are quarantined");

    // ALREADY PAGE-LOCKED? THEN THE RING IS PURE OVERHEAD -- DMA STRAIGHT FROM IT.
    //
    // This ring exists to stream from PAGEABLE host memory: it memcpys each
    // chunk into a pinned buffer and DMAs that, so the copy is paced by
    // "memcpy (~15 GB/s) ... by PCIe (~5.7)" as its own comment says. When the
    // source is ALREADY pinned that memcpy buys nothing and costs everything --
    // a full pinned->pinned pass over every byte, plus ring serialisation and
    // event waits, before a single byte reaches the card.
    //
    // That was invisible while every host master was pageable. The masters are
    // page-locked now (capture_file_to_host and the fp8 pool both pin), so the
    // common case flipped and the ring became the bottleneck it was built to
    // remove. A direct cudaMemcpyAsync from pinned host memory is a single
    // uninterrupted DMA at link rate with no host-side copy at all.
    //
    // Detected, not assumed: cudaPointerGetAttributes reports the registration,
    // so a pageable caller still gets the ring and nothing regresses.
    // H2D phase (io_meter). Direct tensor weight uploads use the same accounting
    // scope; the per-ring route counters below cover this transport alone.
    // Note this times the ENQUEUE plus whatever staging/synchronisation the
    // chosen path does, not the DMA's completion on the device — the ring
    // path blocks on its buffers, the direct path does not.
    {
        cudaPointerAttributes pa{};
        if (cudaPointerGetAttributes(&pa, src) == cudaSuccess
            && pa.type == cudaMemoryTypeHost) {
            c10::cuda::CUDAGuard dev_guard(static_cast<c10::DeviceIndex>(device_index));
            // rc CHECKED like the ring path (round-6): a synchronous enqueue
            // failure (invalid dst — arena backing unmapped) must fail the
            // load at the failing copy, not report success.
            if (auto e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
                e != cudaSuccess) {
                note_staging_cuda_error(device_index, "cudaMemcpyAsync(direct)", e);
                throw std::runtime_error(std::string("pinned_staging: cudaMemcpyAsync failed: ") +
                                         cudaGetErrorString(e));
            }
            if (auto* r = ring_for(device_index)) {
                r->chunks.fetch_add(1, std::memory_order_relaxed);
                r->bytes_staged.fetch_add(bytes, std::memory_order_relaxed);
                r->bytes_direct.fetch_add(bytes, std::memory_order_relaxed);
                r->direct_xfers.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        cudaGetLastError();   // a pageable pointer sets an error here; clear it
    }

    if (!drp || drp->alloc_failed || drp->bufs.empty()) {
        // No staging buffers for this device: direct (pageable, slow) copy.
        if (auto e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
            e != cudaSuccess) {
            note_staging_cuda_error(device_index, "cudaMemcpyAsync(pageable)", e);
            throw std::runtime_error(std::string("pinned_staging: cudaMemcpyAsync failed: ") +
                                     cudaGetErrorString(e));
        }
        return;
    }
    DeviceRing& dr = *drp;
    dr.bytes_pageable.fetch_add(bytes, std::memory_order_relaxed);
    dr.pageable_xfers.fetch_add(1, std::memory_order_relaxed);

    // NAME THE COMPONENT WHOSE SOURCE IS PAGEABLE.
    //
    // The per-minute [h2d] census says HOW MANY pageable bytes there were; it
    // cannot say whose, and attributing them by subtracting byte totals against
    // a list of component sizes is guesswork.
    //
    // THIS IS NOT AUTOMATICALLY A FAULT, and an earlier version of this message
    // wrongly said it was ("give it a host master"). Staging is the CORRECT
    // route for a first-touch load: the file's data section is ordinary malloc'd
    // memory, and page-locking it costs ~1-2 GB/s against the ~5 GB/s of the
    // ring's memcpy into buffers that are already pinned. Measured by doing it
    // both ways on the standalone SDXL VAE -- cold LOAD_VAE went 1280 ms
    // (ring-staged) to 1747 ms (pinned per tensor), a 37% REGRESSION.
    //
    // What the line is for is spotting a component that keeps appearing after
    // its master should exist -- i.e. a WARM path still paying for staging.
    // Once per tenant per process; a cold first touch is expected and says so.
    if (bytes >= (1u << 20)) {   // ignore incidental small copies
        static std::mutex seen_mu;
        static std::set<std::string> seen;
        const std::string& tenant = fb::WeightTenantScope::current();
        const std::string who = tenant.empty() ? std::string("<unnamed>") : tenant;
        bool first = false;
        {
            std::lock_guard<std::mutex> lk(seen_mu);
            first = seen.insert(who).second;
        }
        if (first) {
            spdlog::info("[h2d] staged (pageable source) for '{}' ({:.1f} MiB) on dev {} — "
                         "first touch of this component: its bytes come from the file's "
                         "own data section, so the ring is the right route. Only a repeat "
                         "for the same tenant, once a host master exists, is a defect.",
                         who, bytes / (1024.0 * 1024.0), device_index);
        }
    }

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
    while (off < bytes) {
        const std::size_t n = std::min(buf_bytes_, bytes - off);

        std::size_t idx;
        {
            std::unique_lock<std::mutex> lk(dr.mu);
            if (dr.free.empty()) dr.freelist_waits.fetch_add(1, std::memory_order_relaxed);
            dr.cv.wait(lk, [&] {
                return dr.transfer_failed.load(std::memory_order_acquire) || !dr.free.empty();
            });
            if (dr.transfer_failed.load(std::memory_order_acquire))
                throw std::runtime_error("pinned_staging: device staging buffers are quarantined");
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
                throw_staging_cuda_error(device_index, "cudaEventSynchronize", e);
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
            throw_staging_cuda_error(device_index, "cudaMemcpyAsync", e);
        if (auto e = cudaEventRecord(b.ev, stream); e != cudaSuccess)
            throw_staging_cuda_error(device_index, "cudaEventRecord", e);
        b.ev_pending = true;

        {
            std::lock_guard<std::mutex> lk(dr.mu);
            dr.free.push_back(idx);
        }
        dr.cv.notify_one();
        off += n;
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
        s.bytes_direct   = dr->bytes_direct.load(std::memory_order_relaxed);
        s.bytes_pageable = dr->bytes_pageable.load(std::memory_order_relaxed);
        s.direct_xfers   = dr->direct_xfers.load(std::memory_order_relaxed);
        s.pageable_xfers = dr->pageable_xfers.load(std::memory_order_relaxed);
        s.ev_syncs      = dr->ev_syncs.load(std::memory_order_relaxed);
        s.ev_block_ms    = dr->ev_block_ns.load(std::memory_order_relaxed) / 1000000ull;
        s.freelist_waits = dr->freelist_waits.load(std::memory_order_relaxed);
        out.push_back(s);
    }
    return out;
}

}  // namespace foxburrow
