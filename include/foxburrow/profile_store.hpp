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

    // Worst measured live-peak p95 across EVERY geometry bucket for this
    // (family, stage) — the conservative answer when the caller has no
    // geometry to bucket on (the reserve sites that never plumbed pixels).
    // Consults the fleet keyspace as a fallback, same as lookup().
    [[nodiscard]] std::optional<ProfileStats>
    lookup_any(const std::string& stage, const std::string& family) const;

    // Worst measured live-peak p95 across EVERY stage AND geometry of a
    // family — the co-residency reservation floor for a stage whose exact
    // identity the caller could not name (the SDXL reserve site pins on
    // component sets, not op_tags). A family's peak is dominated by its
    // denoise, which is exactly the working set co-residency must budget for.
    [[nodiscard]] std::optional<ProfileStats>
    worst_for_family(const std::string& family) const;

    // The advertisement's measured term (plan §5.2, D14): the largest pixel
    // bucket for this family where reality has COMPLETED work whose worst
    // per-stage p95 fits `budget` — and so has every measured bucket below
    // it (monotone-safe: a smaller geometry that does NOT fit vetoes the
    // larger, because advertising N pixels admits every job under N).
    // Native samples win per (stage, bucket); fleet fills only the gaps.
    // Bucket 0 (geometry-free stages) never binds. 0 = nothing measured fits.
    [[nodiscard]] std::size_t
    max_feasible_pixels(const std::string& family, std::uint64_t budget) const;

    [[nodiscard]] std::size_t keys() const noexcept { return by_key_.size(); }
    // Each series changed since the last seal summarised (its percentiles: one sort), so the lookups of a
    // published snapshot read them instead of copying and sorting every series on every call (2.2% of a
    // burrow's CPU, glucose 12-17). A series not sealed is summarised on the spot: the same figures.
    void seal();
    [[nodiscard]] std::size_t samples() const noexcept { return total_; }

    // The bucketing, exposed so tests and diagnostics agree with lookups.
    static std::uint32_t bucket_of(std::size_t pixels) noexcept;

private:
    struct Summary {
        std::uint64_t live_peak_p50 = 0, live_peak_p95 = 0, live_peak_max = 0, dur_ms_p50 = 0;
    };
    struct Series {
        std::vector<std::uint64_t> live_peak;   // ring, newest overwrite
        std::vector<std::uint64_t> dur_ms;
        std::size_t next = 0;
        std::size_t count = 0;
        bool sealed = false;                    // `summary` holds the samples' figures
        Summary summary;
    };
    static Summary summarise(const Series& s);
    static Summary summary_of(const Series& s) { return s.sealed ? s.summary : summarise(s); }
    std::unordered_map<std::string, Series> by_key_;
    std::size_t total_ = 0;
};

}  // namespace foxburrow::planner
