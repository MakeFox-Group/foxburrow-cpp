#include "foxburrow/stage_peak_meter.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>

namespace foxburrow {

namespace {

// Sample cudaMemGetInfo on `device`, return free bytes (or SIZE_MAX if not CUDA).
std::size_t free_on(torch::Device device) {
    if (!device.is_cuda()) return SIZE_MAX;
    c10::cuda::CUDAGuard guard(device);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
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
    // a peak we've already seen. The cudaMemGetInfo free-delta the Probe
    // measures is, if anything, an OVER-estimate (a concurrent stage's alloc
    // only lowers free → raises the measured peak), so this is conservative.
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
    baseline_free_ = free_on(meter_.device_);
    min_free_seen_ = baseline_free_;
}

void StagePeakMeter::Probe::sample() {
    if (!active_) return;
    const auto cur = free_on(meter_.device_);
    if (cur < min_free_seen_) min_free_seen_ = cur;
}

std::size_t StagePeakMeter::Probe::consumed_since_start() const {
    // baseline_free_ minus the lowest-free reading is the worst-case bytes
    // taken between probe start and now. Avoid negative subtraction if the
    // baseline was already smaller (other processes allocated externally).
    return baseline_free_ > min_free_seen_ ? (baseline_free_ - min_free_seen_) : 0;
}

StagePeakMeter::Probe::~Probe() {
    if (!active_) return;
    // Final sample so the destructor captures any allocation that happened
    // between the last manual sample() and stage end.
    sample();
    const std::size_t consumed = consumed_since_start();
    if (consumed > 0) {
        meter_.commit(key_, consumed);
    }
    active_ = false;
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
