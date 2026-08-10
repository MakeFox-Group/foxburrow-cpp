// profile_store.hpp — measured StageProfiles, aggregated for the Planner.
//
// Reads the JSONL journal the StageProfiler persists (data/profiles/) and
// answers the Planner's cost question: for THIS stage at THIS geometry, what
// working set has reality measured? The static-constant cost tables this
// replaces are defect D14 — measured live_peak existed and was discarded.
//
// Geometry bucketing: pixels quantized to quarter-megapixel steps. Finer
// buckets starve (few samples each), coarser ones blur the 1024² / 2048²
// distinction that actually moves the working set. Family+stage+bucket is
// the key; model label is deliberately NOT — profiles must transfer across
// checkpoints of one family or cold-start never ends.
//
// The percentile the Planner reserves against is its policy (p95 plus a
// conservatism margin decaying with sample count — plan §11.4); the store
// just keeps the samples. Bounded per key (ring of the newest kMaxSamples)
// so a long-lived daemon neither grows without bound nor fossilizes early
// measurements.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow::planner {

struct ProfileStats {
    std::size_t   count = 0;
    std::uint64_t live_peak_p50 = 0;
    std::uint64_t live_peak_p95 = 0;
    std::uint64_t live_peak_max = 0;
    std::uint64_t dur_ms_p50    = 0;
};

class ProfileStore {
public:
    static constexpr std::size_t kMaxSamples = 1024;

    // Ingest one journal line. Unparseable or non-stage rows (host telemetry,
    // fleet rows without live_peak) are skipped; returns whether a sample
    // landed. Tolerant by design: the journal is append-only across versions
    // and a torn last line must never poison the store.
    bool ingest_line(const std::string& line);

    // Ingest every stage_profiles-*.jsonl under dir. Returns samples landed.
    std::size_t load_directory(const std::string& dir);

    [[nodiscard]] std::optional<ProfileStats>
    lookup(const std::string& stage, const std::string& family,
           std::size_t pixels) const;

    [[nodiscard]] std::size_t keys() const noexcept { return by_key_.size(); }
    [[nodiscard]] std::size_t samples() const noexcept { return total_; }

    // The bucketing, exposed so tests and diagnostics agree with lookups.
    static std::uint32_t bucket_of(std::size_t pixels) noexcept;

private:
    struct Series {
        std::vector<std::uint64_t> live_peak;   // ring, newest overwrite
        std::vector<std::uint64_t> dur_ms;
        std::size_t next = 0;
        std::size_t count = 0;
    };
    std::unordered_map<std::string, Series> by_key_;
    std::size_t total_ = 0;
};

}  // namespace foxburrow::planner
