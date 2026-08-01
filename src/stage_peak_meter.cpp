#include "foxburrow/stage_peak_meter.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>

namespace foxburrow {

namespace {

// Framework-tracked allocated_bytes.current on `device`. This is the EXACT
// count of bytes the caching allocator has handed to live tensors / workspaces
// — cuBLAS workspace, cuDNN workspace, every at::empty — for OUR process.
// No race against other processes; no contamination from caching-pool growth
// (reserved_bytes ≠ allocated_bytes); no syscall (it's a struct read).
std::size_t allocated_on(torch::Device device) {
    if (!device.is_cuda()) return 0;
    c10::cuda::CUDAGuard guard(device);
    auto s = c10::cuda::CUDACachingAllocator::getDeviceStats(device.index());
    return s.allocated_bytes[0].current;
}

// Peak allocated_bytes since last resetPeakStats — the high-water mark of
// framework-tracked allocations in the window.
std::size_t peak_on(torch::Device device) {
    if (!device.is_cuda()) return 0;
    c10::cuda::CUDAGuard guard(device);
    auto s = c10::cuda::CUDACachingAllocator::getDeviceStats(device.index());
    return s.allocated_bytes[0].peak;
}

void reset_peak_on(torch::Device device) {
    if (!device.is_cuda()) return;
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDACachingAllocator::resetPeakStats(device.index());
}

}  // namespace

// ---------------------------------------------------------------------------
// StagePeakMeter
// ---------------------------------------------------------------------------

StagePeakMeter::StagePeakMeter(torch::Device device) : device_(device) {}

std::size_t StagePeakMeter::predicted(const Key& key) const {
    std::shared_lock lk(mu_);
    auto it = samples_.find(key);
    if (it == samples_.end()) return 0;
    // The predictor returns the EWMA *floor* below which we'd be guessing
    // optimistically. We add 10% headroom over the EWMA to absorb routine
    // variance; for the worst-case max, callers can read snapshot().
    // DIAGNOSTIC ONLY — reservations must use predicted_max (never the EWMA
    // average, which by definition sits below ~half the observed peaks).
    return static_cast<std::size_t>(it->second.ewma_peak_bytes * 1.10);
}

std::size_t StagePeakMeter::predicted_max(const Key& key) const {
    // Worst-case observed peak for this (stage, shape). This — not the EWMA —
    // is the authority for VRAM reservations: it is the largest real demand
    // ever measured for this exact shape, so reserving it can never sit below
    // a peak we've already seen. The Probe reads the allocator's exact
    // allocated_bytes.peak — only OUR process, only framework-tracked
    // allocations — so the value is precise (no other-process contamination,
    // no caching-pool noise).
    std::shared_lock lk(mu_);
    auto it = samples_.find(key);
    if (it == samples_.end()) return 0;
    return it->second.max_peak_bytes;
}

void StagePeakMeter::commit(const Key& key, std::size_t observed_peak_bytes) {
    if (observed_peak_bytes == 0) return;
    std::unique_lock lk(mu_);
    auto& s = samples_[key];
    if (s.observations == 0) {
        s.ewma_peak_bytes = observed_peak_bytes;
    } else {
        s.ewma_peak_bytes = static_cast<std::size_t>(
            kEwmaAlpha * observed_peak_bytes +
            (1.0 - kEwmaAlpha) * s.ewma_peak_bytes);
    }
    s.max_peak_bytes = std::max(s.max_peak_bytes, observed_peak_bytes);
    ++s.observations;
}

std::vector<StagePeakMeter::SampleSnapshot> StagePeakMeter::snapshot() const {
    std::shared_lock lk(mu_);
    std::vector<SampleSnapshot> out;
    out.reserve(samples_.size());
    for (const auto& [k, s] : samples_) {
        out.push_back({k.stage_id, k.shape_hash,
                       s.ewma_peak_bytes, s.max_peak_bytes, s.observations});
    }
    return out;
}

// ---------------------------------------------------------------------------
// Probe — measures peak VRAM consumption around a stage.
// ---------------------------------------------------------------------------

StagePeakMeter::Probe::Probe(StagePeakMeter& meter, Key key)
    : meter_(meter), key_(std::move(key))
{
    // Baseline = framework-tracked allocated bytes RIGHT NOW. Includes any
    // tensors still resident from prior stages (which is fine — they don't
    // count toward THIS stage's peak as long as we reset the peak counter).
    baseline_allocated_ = allocated_on(meter_.device_);
    // Rebase the allocator's peak tracker. From here on, peak = max(current).
    // We read peak in the destructor; (peak − baseline) is the worst-case
    // transient growth during this stage.
    reset_peak_on(meter_.device_);
}

void StagePeakMeter::Probe::sample() {
    // No-op. The allocator's peak counter is continuous and exact; manual
    // sampling adds nothing. Kept as a callsite hook for compatibility.
}

std::size_t StagePeakMeter::Probe::consumed_since_start() const {
    // Worst-case framework-tracked bytes added to OUR process between probe
    // start and now. Includes activations, cuBLAS/cuDNN workspaces, every
    // op temporary — anything that flowed through the caching allocator.
    const std::size_t peak = peak_on(meter_.device_);
    return peak > baseline_allocated_ ? peak - baseline_allocated_ : 0;
}

StagePeakMeter::Probe::~Probe() {
    if (!active_) return;
    // NOTHING may escape this destructor.
    //
    // consumed_since_start() calls into the CUDA caching allocator, which throws
    // c10::Error once the device is in a sticky error state (an async Xid / ECC /
    // IMA from an earlier kernel surfaces at the next checked call), and
    // commit() does an allocating map insert. This destructor's whole reason to
    // exist is running at scope exit — including while an exception is already
    // propagating out of a failed stage, which is exactly when the device is
    // most likely to be in that state. A throw during unwinding is an
    // unconditional std::terminate for the entire daemon, with a peak
    // MEASUREMENT as the cause.
    active_ = false;
    try {
        const std::size_t consumed = consumed_since_start();
        if (consumed > 0) meter_.commit(key_, consumed);
    } catch (const std::exception& e) {
        spdlog::debug("stage-peak: probe commit skipped ({})", e.what());
    } catch (...) {
        spdlog::debug("stage-peak: probe commit skipped (non-std exception)");
    }
}

// ---------------------------------------------------------------------------
// Shape-hash helper.
// ---------------------------------------------------------------------------

std::uint64_t hash_shape(std::initializer_list<std::int64_t> dims) {
    // FNV-1a 64. Cheap, well-mixed, deterministic across runs (so prior
    // observations match across daemon restarts even though we don't persist
    // the table — we'd at least be in the same hash buckets if we ever did).
    std::uint64_t h = 0xCBF29CE484222325ULL;
    for (auto d : dims) {
        std::uint64_t v = static_cast<std::uint64_t>(d);
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFu);
            h *= 0x100000001B3ULL;
            v >>= 8;
        }
    }
    return h;
}

}  // namespace foxburrow
