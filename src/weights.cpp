#include "foxburrow/weights.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/vmm_space.hpp"

#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/io_meter.hpp"   // pin/D2H phase accounting

#include <ATen/cuda/CUDAContext.h>
#include <ATen/core/CachingHostAllocator.h>   // host-allocator census + empty_cache (recovery)
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace foxburrow {

namespace {

bool shapes_equal(c10::IntArrayRef a, c10::IntArrayRef b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

std::string shape_string(c10::IntArrayRef sz) {
    std::string out = "[";
    for (std::size_t i = 0; i < sz.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(sz[i]);
    }
    out += "]";
    return out;
}

// Copy one CPU source tensor into a target nn::Module tensor on a device.
// Mirrors state_dict_loader::copy_one's default-path behaviour — staging
// ring + cudaMemcpyAsync — but the source is one of our cached params_
// tensors instead of a SafetensorsFile's ready_ entry.
void copy_one(torch::Tensor& dst,
              const torch::Tensor& src_cpu,
              std::optional<c10::ScalarType> target_dtype,
              const std::string& key,
              LoadStats& stats)
{
    if (!shapes_equal(src_cpu.sizes(), dst.sizes())) {
        stats.shape_mismatches.push_back(
            key + " expected shape " + shape_string(src_cpu.sizes()) +
            " vs module shape " + shape_string(dst.sizes()));
        return;
    }

    if (!dst.device().is_cuda()) {
        // CPU target (rare): plain libtorch copy with on-the-fly conversion.
        dst.data().copy_(src_cpu, /*non_blocking=*/false);
        stats.bytes_copied += static_cast<std::size_t>(src_cpu.nbytes());
        return;
    }

    auto stream = at::cuda::getCurrentCUDAStream(dst.device().index());

    // The dtype the GPU param wants. If target_dtype is supplied it MUST
    // agree with the module's tensor dtype (caller's responsibility); the
    // effective destination dtype is the module tensor's.
    const c10::ScalarType want = dst.scalar_type();

    const torch::Tensor* upload_src = &src_cpu;
    torch::Tensor convert_buf;
    if (src_cpu.scalar_type() != want) {
        // Slow path: this hits only when the Weights bag was built at a
        // dtype that differs from the module's. The steady state is
        // matched dtype (Weights built at config.inference_dtype, module
        // also built at config.inference_dtype) and this branch is never
        // taken. When it IS taken, the per-tensor clone+cast is correct
        // but pays the convert cost on every load_into call rather than
        // once at cache-fill time.
        convert_buf = src_cpu.to(want).contiguous();
        upload_src = &convert_buf;
        ++stats.converted;
        stats.converted_bytes += static_cast<std::size_t>(convert_buf.nbytes());
    }
    (void)target_dtype;   // contract signal only; effective dtype = dst.scalar_type()

    // ONE cudaMemcpyAsync PER TENSOR, and cudaMemcpyBatchAsync does NOT beat it
    // here. Tried, measured, reverted -- recorded so it is not tried again.
    //
    // A standalone benchmark said batching was worth +10% to +40%, the gain
    // rising with tensor count (2310 chunks: 9.79 -> 13.69 GB/s). It was
    // measuring the wrong thing: that harness sliced ONE contiguous pinned
    // allocation and ONE contiguous device allocation into N pieces, so the
    // batch API could merge adjacent pieces back into a few large DMAs. The gain
    // was coalescing, not reduced submission cost.
    //
    // Real weights have neither property -- every master tensor is its own
    // pinned allocation and every destination its own arena offset -- so there
    // is nothing adjacent to merge and the batch call is pure bookkeeping on top
    // of the same N transfers. Controlled A/B in the daemon, uncontended, same
    // models back to back:
    //
    //                    per-tensor      batched
    //     UNet(fp8)     13.44-13.45   13.24-13.30 GB/s
    //     CLIP-G        13.74-13.77   13.58-13.67
    //     CLIP-L        13.50-13.53   12.37-13.17
    //
    // Batching lost on every component. The per-tensor path already reaches
    // 96-99% of the achievable link with scattered sources, which is BETTER than
    // the contiguous-slice benchmark predicted for the same chunk counts.
    PinnedStagingRing::instance().copy_h2d(
        dst.data_ptr(),
        upload_src->data_ptr(),
        upload_src->nbytes(),
        stream.stream(),
        dst.device().index());
    stats.bytes_copied += static_cast<std::size_t>(upload_src->nbytes());
}

// §5.4 D25 — coalesced super-block uploads. A checkpoint's load is
// thousands of small tensors; one DMA each pays per-transfer setup that
// dwarfs the bytes. Small same-device tensors pack into a 32 MiB host
// slab, ride ONE copy_h2d into a device scratch, then scatter with
// device-side async copies (cheap launches, no PCIe setup). Large
// tensors keep the direct pipelined path. Scratches stay alive in the
// caller until the copy stream syncs — the D2Ds are ordered on it.
struct SlabPacker {
    static constexpr std::size_t kSmall = std::size_t(4) << 20;
    static constexpr std::size_t kSlab  = std::size_t(32) << 20;
    struct Ent { void* dst; std::size_t off, n; };

    // PINNED SLAB, not a std::vector.
    //
    // This was `std::vector<std::uint8_t> host` -- pageable. Every small tensor
    // was memcpy'd into it and the slab was then handed to copy_h2d, which had
    // to stage it AGAIN through the pinned ring. So the fast path for the
    // commonest case in a checkpoint went: pinned master -> pageable vector ->
    // pinned ring -> GPU. Two host copies before a byte moved.
    //
    // And it IS the commonest case: an fp8 SDXL UNet is 3204 MiB across 2310
    // tensors, ~1.4 MiB average, so nearly everything is under the 4 MiB
    // kSmall threshold and took this path. Measured single-lane at 4.5-5.0
    // GB/s while H3 -- which bypasses the slab entirely, one big tensor per
    // copy -- reached 13.4 GB/s on the same link.
    //
    // A page-locked slab lets copy_h2d's direct-DMA path fire, so the sequence
    // becomes: pinned master -> pinned slab -> GPU. One host copy, which is
    // what the coalescing is FOR (2310 small DMAs would cost far more in
    // per-transfer setup than one memcpy does in bandwidth).
    struct PinnedSlab {
        std::uint8_t* p   = nullptr;
        std::size_t   cap = 0;
        std::size_t   len = 0;
        bool          pinned = false;
        void ensure(std::size_t want) {
            if (cap >= want) return;
            release();
            if (cudaHostAlloc(reinterpret_cast<void**>(&p), want,
                              cudaHostAllocDefault) == cudaSuccess) {
                cap = want; pinned = true; return;
            }
            cudaGetLastError();
            // Pinned memory is finite. Fall back to ordinary memory rather than
            // failing the load; copy_h2d still stages it through the ring.
            p = static_cast<std::uint8_t*>(std::malloc(want));
            cap = p ? want : 0; pinned = false;
        }
        void release() {
            if (!p) return;
            if (pinned) cudaFreeHost(p); else std::free(p);
            p = nullptr; cap = 0; len = 0; pinned = false;
        }
        ~PinnedSlab() { release(); }
        std::uint8_t* data() { return p; }
        std::size_t   size() const { return len; }
        // PRE-SIZED TO THE FULL SLAB, always. Growing in place would have to
        // preserve what is already packed, and ensure() frees the old buffer --
        // so a grow mid-slab would silently drop every tensor packed so far.
        // flush() runs before kSlab is exceeded, so one allocation covers the
        // life of the packer and no grow ever happens.
        void resize(std::size_t n) { ensure(n > kSlab ? n : kSlab); len = n; }
        void clear() { len = 0; }
    };
    PinnedSlab                host;
    std::vector<Ent>          ents;
    int                       device = -1;
    cudaStream_t              stream{};
    std::vector<torch::Tensor>& keep_alive;
    std::uint64_t             slabs = 0, packed = 0;
    // THE SLAB IS READ ASYNCHRONOUSLY. Since f686c09 pinned it, copy_h2d's
    // pinned fast path enqueues ONE async DMA that reads host.p directly and
    // returns — and the next add()'s memcpy overwrote the slab while that DMA
    // was still in flight: torn fp16 weights, NaN forwards. The blast radius
    // was exactly the models with PAGEABLE masters (pinned sources bypass the
    // slab) — the bgremover and upscaler — whose corrupt resident copies then
    // served 100%-blank alpha for every job (prod 2026-08-25/26). One event
    // per slab, awaited before any reuse of the buffer AND before the
    // destructor frees pinned memory the DMA may still be reading.
    cudaEvent_t               slab_done{};
    bool                      slab_pending = false;

    void await_slab_() {
        if (!slab_pending) return;
        (void)cudaEventSynchronize(slab_done);
        slab_pending = false;
    }

    explicit SlabPacker(std::vector<torch::Tensor>& keep) : keep_alive(keep) {}
    ~SlabPacker() {
        await_slab_();
        if (slab_done) (void)cudaEventDestroy(slab_done);
    }

    bool add(torch::Tensor& dst, const torch::Tensor& src, LoadStats& stats) {
        const std::size_t n = static_cast<std::size_t>(src.nbytes());
        if (n > kSmall || !dst.is_contiguous() || !src.is_contiguous())
            return false;
        // AN ALREADY-PINNED SOURCE IS NOT PACKED, and this was MEASURED both
        // ways rather than reasoned about -- an earlier version of this comment
        // justified the bypass with a "~5 us per launch" estimate and a
        // CLIP-G-vs-H3 comparison that confounded packing with tensor size.
        //
        // Controlled A/B on the same three LTX components, same build, same
        // link, warm restores only:
        //
        //                       pinned+direct (this)   pinned+packed
        //   LTX-Connector        13.83 GB/s  (88%)     12.86 GB/s  (82%)
        //   LTX-AudioConnector   13.64 GB/s  (87%)     10.63 GB/s  (67%)
        //   LTX-VAE               6.43 GB/s  (41%)      5.89 GB/s  (37%)
        //
        // Packing lost on EVERY component, so the memcpy into the slab costs
        // more than the launches it saves once the source is already page-locked
        // -- which is exactly what the slab's second purpose (getting bytes into
        // pinned memory) existed to buy, and that purpose is gone.
        //
        // A pageable source still packs, which is the case the slab was built
        // for and the one where its memcpy earns its keep.
        if (src.is_pinned()) return false;
        const int dev = dst.device().index();
        if (device >= 0 && dev != device) flush();
        device = dev;
        stream = at::cuda::getCurrentCUDAStream(dev).stream();
        if (host.size() + n > kSlab) flush();
        // The previous slab's DMA must land before this write reuses the
        // buffer (see slab_done above).
        await_slab_();
        const std::size_t off = host.size();
        host.resize(off + n);
        if (host.data() == nullptr) {   // ensure() failed (pinned AND malloc): take the direct path, don't memcpy into null
            host.clear();
            ents.clear();   // nothing packed can be in a slab that has no buffer
            return false;
        }
        std::memcpy(host.data() + off, src.data_ptr(), n);
        ents.push_back({dst.data_ptr(), off, n});
        stats.bytes_copied += n;
        ++packed;
        return true;
    }

    void flush() {
        if (ents.empty()) { host.clear(); return; }
        auto scratch = torch::empty(
            {static_cast<long>(host.size())},
            torch::TensorOptions()
                .dtype(torch::kUInt8)
                .device(torch::Device(torch::kCUDA,
                                      static_cast<c10::DeviceIndex>(device))));
        PinnedStagingRing::instance().copy_h2d(
            scratch.data_ptr(), host.data(), host.size(), stream, device);
        // Hold the scratch NOW: the H2D above is in flight into it, and the
        // scatter below can throw -- unwinding before the push freed the block
        // under the DMA.
        keep_alive.push_back(scratch);
        auto* base = static_cast<std::uint8_t*>(scratch.data_ptr());
        for (const auto& e : ents) {
            const auto rc = cudaMemcpyAsync(e.dst, base + e.off, e.n,
                                            cudaMemcpyDeviceToDevice, stream);
            if (rc != cudaSuccess)   // a failed upload must fail the load, not report success
                throw std::runtime_error(std::string("weights: slab scatter failed: ") + cudaGetErrorString(rc));
        }
        // Mark when this slab's reads are over so the next reuse can wait for
        // exactly that, instead of racing the DMA (see slab_done above).
        if (!slab_done)
            (void)cudaEventCreateWithFlags(&slab_done, cudaEventDisableTiming);
        if (slab_done) {
            (void)cudaEventRecord(slab_done, stream);
            slab_pending = true;
        }
        ++slabs;
        host.clear();
        ents.clear();
    }
};

}  // namespace

struct Weights::DigestCache {
    std::once_flag once;
    std::atomic<bool> read_started{false};
    ComponentPayloadHash payload;
};

Weights::Weights(std::string label,
                 std::string prefix,
                 c10::ScalarType dtype,
                 int home_node)
    : digest_cache_(std::make_shared<DigestCache>()),
      label_(std::move(label)),
      prefix_(std::move(prefix)),
      dtype_(dtype),
      home_node_(home_node)
{}

// ---------------------------------------------------------------------------
// HostWeightSlab — one page-lock per master. See the header for why the
// per-tensor pin_memory() this replaces cost maltose 54,488 mappings.
// ---------------------------------------------------------------------------
namespace {
std::atomic<std::size_t> g_slab_count{0};
std::atomic<std::size_t> g_slab_bytes{0};
std::atomic<std::size_t> g_slab_refusals{0};
std::atomic<std::int64_t> g_slab_alloc_us{0};
std::atomic<std::int64_t> g_slab_free_us{0};
constexpr std::size_t kSlabAlign = 256;
}  // namespace

PinnedHostCensus pinned_host_census() noexcept {
    PinnedHostCensus c;
    try {
        auto* ha = at::getHostAllocator(at::kCUDA);
        if (!ha) return c;
        const at::HostStats st = ha->get_stats();
        const auto nn = [](std::int64_t v) {
            return v > 0 ? static_cast<std::size_t>(v) : std::size_t{0};
        };
        c.blocks = nn(st.allocations.current);
        c.bytes  = nn(st.allocated_bytes.current);
        // "Idle" = held but not handed out: exactly what empty_cache can return.
        c.idle_blocks = c.blocks - std::min(c.blocks, nn(st.active_requests.current));
        c.idle_bytes  = c.bytes  - std::min(c.bytes,  nn(st.active_bytes.current));
        c.alloc_us     = st.host_alloc_time.total;
        c.alloc_calls  = st.host_alloc_time.count;
        c.alloc_max_us = st.host_alloc_time.max;
        c.free_us      = st.host_free_time.total;
        c.free_calls   = st.host_free_time.count;
    } catch (...) {
        // Stats are a diagnostic; never let them fail a caller.
    }
    return c;
}

std::size_t reclaim_pinned_host(const char* why, bool force) noexcept try {
    fb::VmmSpace::CaptureSensitiveClaim capture_claim;
    if (!capture_claim) return 0;
    // RATE LIMIT. empty_cache walks the free lists and issues one cudaHostFree
    // per cached block; with a blown-up cache that is tens of thousands of
    // driver calls, so a periodic guard must not run it every tick. An
    // allocation that has ALREADY failed passes force=true and is never
    // throttled — that is the point-of-pain recovery and it must not be
    // skipped because a monitor happened to run a moment ago.
    static std::mutex mu;
    static std::chrono::steady_clock::time_point last{};
    static std::atomic<std::uint64_t> generation{0};

    const std::uint64_t seen = generation.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> lk(mu, std::defer_lock);
    if (force) {
        // A FORCED reclaim must never be skipped. It is called by an
        // allocation that has ALREADY failed, and returning 0 here would make
        // the caller skip its retry and record a hard refusal — while the
        // thread holding this lock is at that very moment freeing the memory
        // that would have satisfied it. So block, and if someone else
        // reclaimed while we waited, take their result as ours (non-zero, so
        // the caller retries) rather than doing the work twice.
        lk.lock();
        if (generation.load(std::memory_order_acquire) != seen) return 1;
    } else {
        // try_lock() is [[nodiscard]]; owns_lock() below is the real test,
        // so the result is discarded deliberately and said so.
        (void)lk.try_lock();
        if (!lk.owns_lock()) return 0;      // another thread is already reclaiming
        const auto now = std::chrono::steady_clock::now();
        if (last.time_since_epoch().count() != 0 &&
            now - last < std::chrono::seconds(60))
            return 0;
    }

    const PinnedHostCensus before = pinned_host_census();
    // Nothing cached means nothing to give back; do NOT burn the throttle
    // window on a no-op, or the next reclaim that could have helped is
    // blocked for a minute.
    if (before.idle_blocks == 0 && before.idle_bytes == 0) return 0;
    last = std::chrono::steady_clock::now();
    // TIMED: empty_cache issues one cudaHostFree per cached block while
    // holding the allocator's own locks, so with a blown-up cache this is
    // thousands of driver calls and it BLOCKS every other pinned allocation
    // in the process for the duration. If it ever runs long, that has to be
    // visible rather than inferred.
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (auto* ha = at::getHostAllocator(at::kCUDA)) ha->empty_cache();
    } catch (const std::exception& e) {
        spdlog::warn("[pinned-host] empty_cache threw ({}) — nothing reclaimed", e.what());
        return 0;
    } catch (...) {
        return 0;
    }
    cudaGetLastError();   // a refused free must not poison an unrelated caller
    const auto reclaim_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    const PinnedHostCensus after = pinned_host_census();
    const std::size_t freed_bytes =
        before.bytes > after.bytes ? before.bytes - after.bytes : 0;
    const std::size_t freed_blocks =
        before.blocks > after.blocks ? before.blocks - after.blocks : 0;
    generation.fetch_add(1, std::memory_order_release);
    if (freed_blocks || freed_bytes)
        spdlog::log(reclaim_ms > 100.0 ? spdlog::level::warn : spdlog::level::info,
                    "[pinned-host] reclaimed {} cached page-locked block(s) / "
                    "{:.1f} GiB back to the machine in {:.0f} ms ({}); torch host "
                    "allocator now holds {} block(s) / {:.1f} GiB",
                    freed_blocks, freed_bytes / (1024.0 * 1024.0 * 1024.0),
                    reclaim_ms, why ? why : "unspecified",
                    after.blocks, after.bytes / (1024.0 * 1024.0 * 1024.0));
    return freed_bytes;
} catch (...) {
    // noexcept: a logging or allocation failure in a recovery path must never
    // take the daemon down.
    return 0;
}

std::size_t HostWeightSlab::aligned_bytes(std::size_t bytes) {
    if (bytes > SIZE_MAX - (kSlabAlign - 1))
        throw std::overflow_error("host slab alignment overflow");
    return (bytes + kSlabAlign - 1) & ~(kSlabAlign - 1);
}

std::shared_ptr<HostWeightSlab> HostWeightSlab::make(
    std::size_t bytes, std::shared_ptr<HostStorageClaim> lifetime) noexcept try {
    if (bytes == 0) return {};
    bytes = aligned_bytes(bytes);
    // Install the owner and its control block before allocating driver storage.
    auto slab = std::shared_ptr<HostWeightSlab>(new HostWeightSlab(),
        [](HostWeightSlab* owned) { owned->dispose(); });
    slab->lifetime_ = std::move(lifetime);
    if (slab->lifetime_) slab->lifetime_->bind(slab.get());
    void* pointer = nullptr;
    const auto start = std::chrono::steady_clock::now();
    fb::VmmSpace::CaptureSensitiveClaim capture_claim;
    auto status = cudaErrorNotReady;
    if (capture_claim) status = cudaHostAlloc(&pointer, bytes, cudaHostAllocDefault);
    if (capture_claim && status != cudaSuccess) {
        cudaGetLastError();
        if (reclaim_pinned_host("host slab pin refused", true) > 0) {
            pointer = nullptr;
            status = cudaHostAlloc(&pointer, bytes, cudaHostAllocDefault);
        }
    }
    if (status == cudaSuccess && pointer) {
        slab->pinned_ = true;
        slab->p_ = static_cast<std::uint8_t*>(pointer);
        slab->cap_ = bytes;
        g_slab_count.fetch_add(1, std::memory_order_relaxed);
        g_slab_bytes.fetch_add(bytes, std::memory_order_relaxed);
    } else {
        if (capture_claim) {
            cudaGetLastError();
            g_slab_refusals.fetch_add(1, std::memory_order_relaxed);
        }
        // Capture excludes pinning, but does not prevent CPU preparation.
        // The pageable representation uses exactly the same declared layout.
        slab->p_ = static_cast<std::uint8_t*>(std::aligned_alloc(kSlabAlign, bytes));
        if (!slab->p_) return {};
        slab->cap_ = bytes;
    }
    if (capture_claim) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        g_slab_alloc_us.fetch_add(elapsed, std::memory_order_relaxed);
        io_meter_add(IoPhase::Pin, elapsed, slab->pinned_ ? bytes : 0);
    }
    return slab;
} catch (...) {
    return {};
}

HostWeightSlab::~HostWeightSlab() {
    assert(p_ == nullptr);
}

std::atomic<HostWeightSlab*> HostWeightSlab::deferred_{nullptr};

bool HostWeightSlab::has_deferred_releases() noexcept {
    return deferred_.load(std::memory_order_acquire) != nullptr;
}

void HostWeightSlab::settle_deferred_releases(std::size_t limit) noexcept {
    fb::VmmSpace::CaptureSensitiveClaim capture_claim;
    if (!capture_claim) return;
    // One owned reaper task consumes this queue; producers only push nodes.
    while (limit-- != 0) {
        auto* owner = deferred_.load(std::memory_order_acquire);
        if (!owner) return;
        while (!deferred_.compare_exchange_weak(owner, owner->quarantine_next_,
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (!owner) return;
        }
        owner->quarantine_next_ = nullptr;
        owner->dispose();
    }
}

void HostWeightSlab::dispose() noexcept {
    if (pinned_ && p_) {
        fb::VmmSpace::CaptureSensitiveClaim capture_claim;
        if (!capture_claim) {
            auto* head = deferred_.load(std::memory_order_relaxed);
            do { quarantine_next_ = head; }
            while (!deferred_.compare_exchange_weak(head, this,
                std::memory_order_release, std::memory_order_relaxed));
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        const auto status = cudaFreeHost(p_);
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        g_slab_free_us.fetch_add(elapsed, std::memory_order_relaxed);
        io_meter_add(IoPhase::Pin, elapsed, 0);
        if (status != cudaSuccess) {
            // Keep both the address and its physical census charge. This node
            // was allocated before the driver call; quarantine cannot allocate.
            static std::atomic<HostWeightSlab*> quarantined{nullptr};
            auto* head = quarantined.load(std::memory_order_relaxed);
            do { quarantine_next_ = head; }
            while (!quarantined.compare_exchange_weak(head, this,
                std::memory_order_release, std::memory_order_relaxed));
            try { spdlog::error("host slab release failed ({}); retaining {} bytes", static_cast<int>(status), cap_); }
            catch (...) {}
            return;
        }
        g_slab_count.fetch_sub(1, std::memory_order_relaxed);
        g_slab_bytes.fetch_sub(cap_, std::memory_order_relaxed);
    } else {
        std::free(p_);
    }
    p_ = nullptr;
    delete this;
}

bool HostWeightSlab::contains(const void* pointer) const noexcept {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    const auto begin = reinterpret_cast<std::uintptr_t>(p_);
    return p_ && address >= begin && address - begin < cap_;
}

std::uint8_t* HostWeightSlab::take(std::size_t n) noexcept {
    if (!p_ || n == 0) return nullptr;
    // Lock-free bump: the SDXL loader places tensors from several threads.
    std::size_t cur = used_.load(std::memory_order_relaxed);
    for (;;) {
        if (cur > SIZE_MAX - (kSlabAlign - 1)) return nullptr;
        const std::size_t off = (cur + kSlabAlign - 1) & ~(kSlabAlign - 1);
        if (off > cap_ || n > cap_ - off) return nullptr;   // declaration exhausted
        if (used_.compare_exchange_weak(cur, off + n,
                                        std::memory_order_relaxed,
                                        std::memory_order_relaxed))
            return p_ + off;
    }
}

std::size_t HostWeightSlab::live_slabs() noexcept {
    return g_slab_count.load(std::memory_order_relaxed);
}
std::size_t HostWeightSlab::live_bytes() noexcept {
    return g_slab_bytes.load(std::memory_order_relaxed);
}
std::size_t HostWeightSlab::refusals() noexcept {
    return g_slab_refusals.load(std::memory_order_relaxed);
}
std::int64_t HostWeightSlab::alloc_us() noexcept {
    return g_slab_alloc_us.load(std::memory_order_relaxed);
}
std::int64_t HostWeightSlab::free_us() noexcept {
    return g_slab_free_us.load(std::memory_order_relaxed);
}

void Weights::retain_preparation(std::shared_ptr<HostStorageClaim> lifetime) {
    if (!slabs_.empty() || !params_.empty())
        throw std::logic_error("install host preparation ownership before allocation");
    preparation_lifetime_ = std::move(lifetime);
}

void Weights::retain_storage(std::shared_ptr<HostWeightSlab> storage) {
    if (!storage) return;
    if (std::find(slabs_.begin(), slabs_.end(), storage) == slabs_.end())
        slabs_.push_back(std::move(storage));
}

bool Weights::reserve_storage(std::size_t bytes) {
    if (bytes == 0) return true;
    slabs_.reserve(slabs_.size() + 1);
    const auto aligned = HostWeightSlab::aligned_bytes(bytes);
    auto lifetime = slabs_.empty() ? preparation_lifetime_ : nullptr;
    if (!lifetime && storage_allocator_) lifetime = storage_allocator_(aligned);
    if (!lifetime)
        throw std::logic_error("host component allocation has no funding: " + label_);
    auto slab = HostWeightSlab::make(aligned, std::move(lifetime));
    if (!slab) return false;
    slabs_.push_back(std::move(slab));
    return true;
}

void Weights::for_each_host_alloc(
    const HostAllocationVisitor& visit) const {
    std::unordered_set<const void*> seen;
    for (const auto& slab : slabs_)
        if (slab && seen.insert(slab.get()).second) visit(slab.get(), slab->capacity(), slab->accounting_owner());
    for (const auto& [key, tensor] : params_) {
        if (!tensor.defined() || !tensor.has_storage()) continue;
        const auto& storage = tensor.storage();
        const auto* pointer = storage.data();
        if (std::any_of(slabs_.begin(), slabs_.end(), [&](const auto& slab) {
                return slab && slab->contains(pointer);
            })) continue;
        const auto* identity = storage.unsafeGetStorageImpl();
        if (seen.insert(identity).second) visit(identity, storage.nbytes(), nullptr);
    }
}

std::size_t Weights::pinned_slabs() const noexcept {
    return std::count_if(slabs_.begin(), slabs_.end(), [](const auto& slab) {
        return slab && slab->pinned();
    });
}

std::size_t Weights::pinned_bytes() const noexcept {
    std::size_t n = 0;
    for (const auto& sp : slabs_) if (sp && sp->pinned()) n += sp->capacity();
    return n;
}

torch::Tensor Weights::stage_host(const torch::Tensor& cpu_tensor,
                                   std::optional<c10::ScalarType> requested_dtype) {
    if (!cpu_tensor.defined())
        throw std::invalid_argument("Weights::stage_host requires a defined tensor");
    const auto dtype = requested_dtype && at::isFloatingType(cpu_tensor.scalar_type())
        ? *requested_dtype : cpu_tensor.scalar_type();
    const auto element_size = static_cast<std::size_t>(c10::elementSize(dtype));
    const auto numel = static_cast<std::size_t>(cpu_tensor.numel());
    if (numel > SIZE_MAX / element_size)
        throw std::overflow_error("host weight storage size overflow");
    const auto bytes = numel * element_size;
    std::uint8_t* destination = nullptr;
    std::shared_ptr<HostWeightSlab> keep;
    for (const auto& slab : slabs_) {
        if (slab && (destination = slab->take(bytes)) != nullptr) { keep = slab; break; }
    }
    if (bytes != 0 && !destination)
        throw std::runtime_error("host tensor exceeds its declared component storage: " + label_);
    const auto options = cpu_tensor.options().device(torch::kCPU).dtype(dtype);
    auto output = bytes != 0
        ? at::from_blob(destination, cpu_tensor.sizes(), [keep](void*) {}, options)
        : at::empty(cpu_tensor.sizes(), options);
    // Convert directly into final storage. No memoized conversion tensor or
    // contiguous clone remains alive beside the source and destination slabs.
    output.copy_(cpu_tensor);
    return output;
}

void Weights::insert_host(std::string stripped_key, const torch::Tensor& cpu_tensor) {
    insert(std::move(stripped_key), stage_host(cpu_tensor));
}

void Weights::insert(std::string stripped_key, torch::Tensor cpu_tensor) {
    if (!cpu_tensor.defined()) {
        throw std::invalid_argument(
            "Weights::insert(" + stripped_key + "): undefined tensor");
    }
    if (cpu_tensor.device().is_cuda()) {
        throw std::invalid_argument(
            "Weights::insert(" + stripped_key + "): tensor must be on CPU");
    }
    invalidate_digest();
    params_.emplace(std::move(stripped_key), std::move(cpu_tensor));
}

void Weights::retype_if(const std::function<bool(const std::string&)>& pred,
                        c10::ScalarType to) {
    invalidate_digest();
    std::size_t n = 0, before = 0, after = 0;
    std::size_t refused = 0;
    // SIZE THE CONVERSIONS AND TAKE ONE MORE SLAB FOR THEM. The retyped
    // tensors cannot reuse the space their originals occupy (the slab is a
    // bump allocator and the originals are still live views at this point),
    // so the master takes one additional big pin rather than ~102 small ones.
    // Same predicate and same refusal rule as the loop below, or the sizing
    // would not match what is actually staged.
    {
        std::size_t want = 0;
        for (const auto& [k, t] : params_) {
            if (!t.defined() || t.scalar_type() == to || !pred(k)) continue;
            if (!at::isFloatingType(t.scalar_type())
                || t.scalar_type() == at::kFloat8_e4m3fn
                || t.scalar_type() == at::kFloat8_e5m2
                || t.scalar_type() == at::kFloat8_e4m3fnuz
                || t.scalar_type() == at::kFloat8_e5m2fnuz) continue;
            const auto elements = static_cast<std::size_t>(t.numel());
            const auto element_bytes = static_cast<std::size_t>(c10::elementSize(to));
            if (elements > SIZE_MAX / element_bytes)
                throw std::overflow_error("retyped host tensor size overflow");
            const auto bytes = HostWeightSlab::aligned_bytes(elements * element_bytes);
            if (want > SIZE_MAX - bytes) throw std::overflow_error("retyped host storage size overflow");
            want += bytes;
        }
        if (want > 0 && !reserve_storage(want))
            throw std::runtime_error("retyped host storage allocation failed: " + label_);
    }
    for (auto& [k, t] : params_) {
        if (!t.defined() || t.scalar_type() == to || !pred(k)) continue;
        // NEVER WIDEN A QUANTISED TENSOR. `.to(kFloat32)` on a packed NVFP4
        // weight (U8 nibble pairs), an int8 payload or an E4M3 blob is a
        // NUMERIC conversion, not a reinterpret: each byte becomes its own
        // integer value as a float, and the result has the same shape and the
        // same element count as the real thing.
        //
        // That is the dangerous part. Loaders dispatch on the dtype they
        // observe -- MinimaxH3DiTImpl::put_lin picks its NVFP4 / int8-ConvRot /
        // W4A8 / fp8 branch from `we->dtype` and the presence of sibling scale
        // keys -- so a widened weight reports "F32", every quantised branch
        // declines it, and it falls through to the plain dense path. No missing
        // tensor, no shape mismatch, no warning: just wrong numbers.
        //
        // Callers select keys by NAME (a substring, in H3's case), and names
        // outlive formats. This checkpoint family already mixes NVFP4, int8,
        // fp8 and bf16 per layer, so a future export quantising a layer whose
        // name a predicate happens to match is an ordinary revision, not a
        // contrived one. Refuse loudly instead of corrupting silently.
        if (!at::isFloatingType(t.scalar_type())
            || t.scalar_type() == at::kFloat8_e4m3fn
            || t.scalar_type() == at::kFloat8_e5m2
            || t.scalar_type() == at::kFloat8_e4m3fnuz
            || t.scalar_type() == at::kFloat8_e5m2fnuz) {
            if (refused++ == 0) {
                spdlog::warn("weights[{}]: retype_if REFUSED '{}' ({} -> {}): a "
                             "quantised tensor cannot be widened numerically. The "
                             "predicate is matching a key whose stored format has "
                             "changed — narrow it, or the loader will silently take "
                             "its dense path on packed bytes.",
                             label_, k, c10::toString(t.scalar_type()),
                             c10::toString(to));
            }
            continue;
        }
        before += static_cast<std::size_t>(t.nbytes());
        auto conv = stage_host(t, to);
        // PAGE-LOCK THE RESULT — through the MASTER'S SLAB, never a per-tensor
        // pin_memory(). This used to call pin_memory() on every converted
        // entry (~102 per H3 DiT master), i.e. one driver mapping each through
        // PyTorch's caching host allocator: the exact granularity defect the
        // rest of this file exists to remove, and it would trip the host
        // monitor's own tripwire. The extra slab is reserved once, above.
        // A converted entry that stayed pageable would trade a per-load
        // conversion for a per-load ring staging, so stage_host's pageable
        // fallback is still strictly better than converting on every load.
        after += static_cast<std::size_t>(conv.nbytes());
        t = std::move(conv);
        ++n;
    }
    finalize();
    if (n > 0 || refused > 0) {
        spdlog::info("weights[{}]: retyped {} tensor(s) to {} at capture "
                     "({:.1f} -> {:.1f} MiB){} — later loads skip the conversion",
                     label_, n, c10::toString(to),
                     before / (1024.0 * 1024.0), after / (1024.0 * 1024.0),
                     refused ? fmt::format(", {} REFUSED as quantised", refused)
                             : std::string{});
    }
}

void Weights::finalize() {
    invalidate_digest();
    std::size_t total = 0;
    for (const auto& [_, t] : params_) total += static_cast<std::size_t>(t.nbytes());
    bytes_ = total;
}

void Weights::invalidate_digest() {
    // Mutators run only before publication. A copied bag shares immutable
    // tensors and may share its digest until either copy is changed.
    if (!digest_cache_ || !digest_cache_.unique() ||
        digest_cache_->read_started.load(std::memory_order_relaxed))
        digest_cache_ = std::make_shared<DigestCache>();
}

ComponentPayloadHash Weights::content_payload() const {
    const auto cache = digest_cache_;
    if (!cache) throw std::logic_error("cannot hash moved-from weights");
    cache->read_started.store(true, std::memory_order_relaxed);
    std::call_once(cache->once, [&] {
        ContentDigest digest;
        digest.field("foxburrow-weights-v1");
        auto names = keys();
        std::sort(names.begin(), names.end());
        digest.integer(names.size());
        for (const auto& name : names) {
            const auto& tensor = params_.at(name);
            if (!tensor.defined() || !tensor.device().is_cpu())
                throw std::runtime_error("cannot hash non-CPU weights: " + name);
            digest.field(name);
            digest.integer(static_cast<std::uint64_t>(tensor.scalar_type()));
            digest.integer(static_cast<std::uint64_t>(tensor.dim()));
            for (const auto dimension : tensor.sizes())
                digest.integer(static_cast<std::uint64_t>(dimension));
            const auto contiguous = tensor.contiguous();
            const auto size = static_cast<std::size_t>(contiguous.nbytes());
            digest.integer(size);
            digest.bytes(contiguous.data_ptr(), size);
        }
        cache->payload = payload_from_hex(digest.finish().substr(32));
    });
    return cache->payload;
}

std::size_t Weights::bytes_as(c10::ScalarType target_dtype) const {
    std::size_t total = 0;
    for (const auto& [name, tensor] : params_) {
        (void)name;
        const auto count = static_cast<std::size_t>(tensor.numel());
        const auto size = tensor.is_floating_point()
            ? c10::elementSize(target_dtype) : tensor.element_size();
        if (count > (SIZE_MAX - total) / size)
            throw std::overflow_error("weight representation byte overflow");
        total += count * size;
    }
    return total;
}

const torch::Tensor* Weights::get(std::string_view stripped_key) const {
    auto it = params_.find(std::string(stripped_key));
    if (it == params_.end()) return nullptr;
    return &it->second;
}

std::vector<std::string> Weights::keys() const {
    std::vector<std::string> out;
    out.reserve(params_.size());
    for (const auto& [k, _] : params_) out.push_back(k);
    return out;
}

LoadStats Weights::load_into(torch::nn::Module& module,
                             torch::Device device,
                             std::optional<c10::ScalarType> target_dtype) const
{
    LoadStats stats;
    std::unordered_set<std::string> consumed;

    // §5.4 / D24: the copies run on a POOL COPY STREAM, not the lane's
    // compute stream — a resident load now overlaps its own lane's compute
    // (the block prefetcher proved this exact pattern). The host-side
    // synchronize at the end preserves today's visibility contract: by the
    // time load_into returns, every copy has retired, so any stream the
    // caller uses next observes the weights.
    std::optional<c10::cuda::CUDAStreamGuard> copy_guard;
    std::optional<at::cuda::CUDAStream> copy_stream;
    if (device.is_cuda()) {
        copy_stream = at::cuda::getStreamFromPool(/*isHighPriority=*/false,
                                                  device.index());
        copy_guard.emplace(*copy_stream);
    }

    std::vector<torch::Tensor> slab_scratches;
    SlabPacker packer(slab_scratches);
    const auto load_one = [&](torch::Tensor& t, const torch::Tensor& src,
                              const std::string& name) {
        // Packable: CUDA target, matching shape+dtype, small, contiguous.
        if (t.device().is_cuda() && shapes_equal(src.sizes(), t.sizes()) &&
            src.scalar_type() == t.scalar_type() &&
            packer.add(t, src, stats))
            return;
        ++stats.direct_tensors;
        copy_one(t, src, target_dtype, name, stats);
    };

    for (const auto& kv : module.named_parameters(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        // A DELIBERATELY EMPTY parameter is not a missing one.
        //
        // allocate_storage_on already skips numel()==0, so nothing was allocated for it
        // and nothing can be copied into it. The case that matters is an fp8-shelled
        // Linear: quantize_to_fp8 / prepare_fp8_shell empty `weight` because the GEMM
        // reads weight_fp8 instead, and an SDXL UNet has 630 of them. Reporting those as
        // missing buried the one signal this list exists to give -- a weight that really
        // did fail to load -- under 630 lines of expected noise.
        if (t.defined() && t.numel() == 0) continue;
        const torch::Tensor* src = get(name);
        if (!src) {
            stats.missing.push_back(name);
            continue;
        }
        load_one(t, *src, name);
        consumed.insert(name);
        ++stats.params_loaded;
    }

    for (const auto& kv : module.named_buffers(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        const torch::Tensor* src = get(name);
        if (!src) {
            stats.missing.push_back(name);
            continue;
        }
        load_one(t, *src, name);
        consumed.insert(name);
        ++stats.buffers_loaded;
    }
    packer.flush();
    stats.packed_tensors = packer.packed;
    stats.slabs_flushed  = packer.slabs;

    if (copy_stream.has_value()) {
        // CHECKED (round-6 audit): this is the one point that declares the
        // load good, and it used to discard the rc — a failed upload then
        // reported full bytes_copied and the module forwarded on unwritten
        // weights (the checksum stamps AFTER the load, so it would have
        // blessed them). flush() already throws from here, so every caller
        // handles a throw; the packer awaits its slab before scratch frees.
        if (const auto e = cudaStreamSynchronize(copy_stream->stream()); e != cudaSuccess)
            throw std::runtime_error(std::string("Weights::load_into: copy stream failed: ") +
                                     cudaGetErrorString(e));
    }

    // Informational: tensors we hold that the module didn't ask for.
    for (const auto& [k, _] : params_) {
        if (consumed.find(k) == consumed.end()) stats.unused.push_back(k);
    }
    return stats;
}

struct WeightPreparation::State {
    std::string domain;
    std::string source_key;
    ComponentPayloadHash expected;
    std::promise<Result> promise;
    std::shared_future<Result> future = promise.get_future().share();
    struct Entry {
        std::weak_ptr<Weights> ready;
        ComponentPayloadHash payload;
        std::weak_ptr<State> producing;
    };
    struct Index { std::mutex mutex; std::unordered_map<std::string, Entry> entries; };
    static Index& index() { static Index value; return value; }
};

WeightPreparation WeightPreparation::claim(std::string domain, std::string source_identity,
                                            ComponentPayloadHash known_payload) {
    if (domain.empty() || source_identity.empty())
        throw std::invalid_argument("shared weight preparation requires an exact source identity");
    const auto source_key = domain + "/source/" + source_identity;
    const auto content_key = known_payload.valid()
        ? domain + "/payload/" + known_payload.digest.hex() : std::string{};
    auto& index = State::index();
    std::lock_guard lock(index.mutex);
    auto find = [&](const std::string& key) -> std::shared_ptr<State> {
        const auto it = index.entries.find(key);
        if (it == index.entries.end()) return {};
        if (auto weights = it->second.ready.lock()) {
            if (known_payload.valid() && it->second.payload != known_payload)
                throw std::runtime_error("resolved source and component payload disagree");
            auto ready = std::make_shared<State>();
            ready->promise.set_value({std::move(weights), it->second.payload});
            return ready;
        }
        if (auto active = it->second.producing.lock()) return active;
        index.entries.erase(it);
        return {};
    };
    if (!content_key.empty())
        if (auto found = find(content_key)) return WeightPreparation(std::move(found), false);
    if (auto found = find(source_key)) return WeightPreparation(std::move(found), false);
    auto state = std::make_shared<State>();
    state->domain = std::move(domain);
    state->source_key = source_key;
    state->expected = known_payload;
    index.entries[source_key].producing = state;
    if (!content_key.empty()) index.entries[content_key].producing = state;
    return WeightPreparation(std::move(state), true);
}

WeightPreparation::~WeightPreparation() {
    if (!producer_ || !state_) return;
    try {
        auto& index = State::index();
        {
            std::lock_guard lock(index.mutex);
            auto erase_owned = [&](const std::string& key) {
                const auto it = index.entries.find(key);
                if (it != index.entries.end() && it->second.producing.lock() == state_)
                    index.entries.erase(it);
            };
            erase_owned(state_->source_key);
            if (state_->expected.valid())
                erase_owned(state_->domain + "/payload/" + state_->expected.digest.hex());
        }
        state_->promise.set_exception(std::make_exception_ptr(
            std::runtime_error("shared weight preparation failed before publication")));
    } catch (...) {
        try { state_->promise.set_exception(std::current_exception()); } catch (...) {}
    }
}

WeightPreparation::Result WeightPreparation::get() const {
    if (producer_) throw std::logic_error("weight producer must publish before waiting");
    return state_->future.get();
}

std::optional<WeightPreparation::Result> WeightPreparation::ready() const {
    if (producer_ || !state_ ||
        state_->future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return std::nullopt;
    return state_->future.get();
}

void WeightPreparation::publish(std::shared_ptr<Weights> weights, ComponentPayloadHash payload) {
    if (!producer_ || !state_ || !weights || !payload.valid())
        throw std::logic_error("invalid shared weight publication");
    if (state_->expected.valid() && state_->expected != payload)
        throw std::runtime_error("prepared weight payload differs from resolved content");
    auto& index = State::index();
    std::lock_guard lock(index.mutex);
    auto& canonical = index.entries[state_->domain + "/payload/" + payload.digest.hex()];
    // An uncached source can discover identical contents only after hashing.
    // Canonicalize at publication so surviving masters still share one slice.
    if (auto existing = canonical.ready.lock()) weights = std::move(existing);
    auto& source = index.entries[state_->source_key];
    canonical.ready = source.ready = weights;
    canonical.payload = source.payload = payload;
    canonical.producing.reset();
    source.producing.reset();
    state_->promise.set_value({std::move(weights), payload});
    producer_ = false;
}

}  // namespace foxburrow
