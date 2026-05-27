#pragma once

// StagePeakMeter — measures real cudaMemGetInfo deltas around each pipeline
// stage and keeps an EWMA per (stage_id, shape_hash, device) of the observed
// peak VRAM demand. Replaces hardcoded activation estimates with measured
// reality; hardcoded constants exist only as cold-start seeds for unseen
// (stage, shape) pairs.
//
// Usage:
//
//   {
//     auto probe = mgr.peaks().probe("sdxl:vae_decode", shape_hash);
//     run_vae_decode(...);   // probe.sample() optional mid-stage
//   } // dtor commits the delta to the table.
//
//   // Predictor:
//   const std::size_t want_bytes = mgr.peaks().predicted("sdxl:vae_decode", shape_hash);
//   ...
//
// The meter is per-device because cudaMemGetInfo returns per-device totals;
// each VRAMRegistry owns one. Probe objects pin to the meter's device for
// the duration so the syscalls land on the right card from any thread.

#include <torch/torch.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace foxburrow {

class StagePeakMeter {
public:
    explicit StagePeakMeter(torch::Device device);

    // Identity key composed of stage_id + shape_hash. The shape_hash is the
    // caller's responsibility (FNV-1a over the shape tuple, etc.).
    struct Key {
        std::string stage_id;
        std::uint64_t shape_hash = 0;
        bool operator==(const Key& o) const {
            return shape_hash == o.shape_hash && stage_id == o.stage_id;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::string>{}(k.stage_id) ^
                   (k.shape_hash * 0x9E3779B97F4A7C15ULL);
        }
    };

    // EWMA of observed peak bytes per (stage_id, shape_hash). We weight new
    // samples ~30% so transient spikes converge but a one-off outlier doesn't
    // dominate the prediction.
    struct Sample {
        std::size_t   ewma_peak_bytes = 0;
        std::size_t   max_peak_bytes  = 0;   // worst-case observed
        std::uint64_t observations    = 0;
    };

    // RAII probe — samples cudaMemGetInfo at construction (baseline) and at
    // destruction (final), and computes the peak delta. Call sample() in the
    // middle of the stage if you suspect the peak is transient; the highest
    // mid-stage reading is what gets committed.
    class Probe {
    public:
        Probe(StagePeakMeter& meter, Key key);
        ~Probe();

        Probe(const Probe&) = delete;
        Probe& operator=(const Probe&) = delete;
        Probe(Probe&&) = delete;
        Probe& operator=(Probe&&) = delete;

        // Sample mid-stage. Cheap (one cudaMemGetInfo) — call before/after
        // any allocation expected to bump the high-water mark.
        void sample();

        // Bytes consumed since probe creation, based on the latest sample.
        std::size_t consumed_since_start() const;

    private:
        StagePeakMeter& meter_;
        Key             key_;
        std::size_t     baseline_free_ = 0;
        std::size_t     min_free_seen_ = 0;
        bool            active_ = true;
    };

    // Predicted peak for a stage. Returns 0 if no observation yet — caller
    // falls back to its own hardcoded seed. EWMA-based — DIAGNOSTIC ONLY.
    std::size_t predicted(const Key& key) const;

    // Worst-case observed peak (max, not average). THE authority for sizing a
    // VRAM reservation — reserving this can never be below a peak already
    // seen for this exact shape. Returns 0 if never observed (caller uses the
    // conservative formula seed instead). See vram_cost::resolve.
    std::size_t predicted_max(const Key& key) const;

    // Convenience overload — uses the string overload for ad-hoc shapes
    // (e.g. when the caller wants the SAME prediction across small shape
    // variations, hash to a single bucket).
    std::size_t predicted(std::string_view stage_id, std::uint64_t shape_hash) const {
        return predicted(Key{std::string(stage_id), shape_hash});
    }

    // Mostly internal — Probe::~Probe() calls this. Public so tests can
    // inject synthetic samples.
    void commit(const Key& key, std::size_t observed_peak_bytes);

    // Snapshot for /vram diagnostics.
    struct SampleSnapshot {
        std::string   stage_id;
        std::uint64_t shape_hash;
        std::size_t   ewma_peak_bytes;
        std::size_t   max_peak_bytes;
        std::uint64_t observations;
    };
    std::vector<SampleSnapshot> snapshot() const;

    torch::Device device() const { return device_; }

private:
    // EWMA weight on new sample (0..1). 0.30 means "30% new, 70% history" —
    // enough to converge fast, slow enough to ignore one-off spikes.
    static constexpr double kEwmaAlpha = 0.30;

    torch::Device device_;
    mutable std::shared_mutex mu_;
    std::unordered_map<Key, Sample, KeyHash> samples_;
};

// Convenience helper: hash a vector of ints into a single 64-bit shape_hash
// (used by callers like sdxl_generate_impl to fingerprint resolution).
std::uint64_t hash_shape(std::initializer_list<std::int64_t> dims);

}  // namespace foxburrow
