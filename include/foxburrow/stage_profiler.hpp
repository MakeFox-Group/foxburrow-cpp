// stage_profiler.hpp — persisted StageProfiles (redesign P1, plan §5.2/§9).
//
// Every stage execution becomes one JSONL row in data/profiles/: what ran
// (stage, model, geometry), where (device, lane), what it measured (decomposed
// live peak, extent, residual, duration). The Planner's cost model reads these
// rows instead of static constants — the "measured live_peak discarded" defect
// class (D14) ends where this file begins.
//
// Journal, not aggregate: aggregation policy (percentile choice, conservatism
// margin, cold-start seeding) is Planner business and will change; raw rows
// never have to. The same row shape is emitted by the allocator-independent
// fleet backport (01135eb
// + torch hooks), so sucrose/maltose profiles land in
// the same files with fewer fields populated.
//
// Threading: begin_stage/record are called from lane runner threads; one mutex
// guards the pending map and the file. Stage boundaries are milliseconds apart
// per lane — this is nowhere near a hot path.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace foxburrow {

struct StageProfileMeta {
    std::string stage;           // op_tag
    std::string model;           // ModelRef label
    std::string family;          // model family name
    std::size_t pixels = 0;      // Stage::footprint_pixels()
    std::size_t edge   = 0;      // Stage::footprint_edge()
};

// Measured numbers, decomposed by lifetime class. Sums are bytes at stage end
// (residual decomposition) except live_peak/extent/trapped which are peaks.
struct StageProfileMeasured {
    std::size_t live_peak      = 0;
    // The shadow Ledger's CARVE-DOMAIN peak for the same boundary (Tracer→
    // Ledger step c): equals live_peak minus the constant stock term (~8 MiB
    // measured), which is the RIGHT measure for reservations (they are
    // against the carve). 0 = shadow not armed. Stashed by the runner's
    // bracket via stash_carve_peak just before the trace layer records.
    std::size_t live_peak_carve = 0;
    std::size_t extent         = 0;
    std::size_t trapped_peak   = 0;
    std::size_t residual_bytes = 0;
    std::uint32_t residual_blocks = 0;
    std::uint64_t allocs = 0, frees = 0;
    // Residual by lifetime, indexed by fb::Lifetime (kLifetimeCount entries
    // supplied; extras ignored).
    std::size_t by_lifetime[8]{};
    int         lifetime_count = 0;
};

class StageProfiler {
public:
    static StageProfiler& instance();

    // Where the journal lives; call once at startup. Empty disables recording
    // (rows are dropped, begin/record stay cheap no-ops).
    void set_directory(std::string dir);

    // Lane runner announces the stage before it runs; the trace layer closes
    // the bracket with the measured numbers. Keyed by (device, lane).
    void begin_stage(int device, std::uint32_t lane, StageProfileMeta meta);
    // Step c plumbing: the runner stashes the shadow's carve peak for
    // (device, lane) just before the trace layer calls record(), which
    // consumes it into the row's live_peak_carve. Layering is why: the
    // arena (where record() is called from) cannot see the allocator.
    void stash_carve_peak(int device, std::uint32_t lane, std::size_t bytes);
    void record(int device, std::uint32_t lane, const StageProfileMeasured& m,
                bool oom_failed = false);

    // Host-domain telemetry row (host_monitor.cpp): budget and pressure for
    // the machine, deltas per sample interval for the counters. Same journal,
    // "stage":"host" — the Planner reads both domains from one place.
    // `consumers_json` is an optional pre-rendered JSON object fragment
    // (e.g. {"checkpoints":123,...}) naming the tagged host consumers —
    // HostLedger §5.7's "every consumer tagged", in measured form.
    void record_host(std::uint64_t mem_total, std::uint64_t mem_available,
                     std::uint64_t swap_free, std::uint64_t vm_rss,
                     std::uint64_t vm_hwm, std::uint64_t refaults_delta,
                     std::uint64_t swapin_delta, std::uint64_t swapout_delta,
                     const std::string& consumers_json = std::string());

private:
    StageProfiler() = default;
    struct Impl;
    Impl& impl();
};

}  // namespace foxburrow
