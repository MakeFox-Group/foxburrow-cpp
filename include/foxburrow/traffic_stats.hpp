#pragma once

// TrafficStats — per-(kind, model, gpu) rolling runtime statistics + per-kind
// in-flight/queued/throughput counters.
//
// Read by:
//   - RequestRouter           → predicted_runtime_ms() to forecast a worker's
//                               free-by time for a candidate job.
//   - CapacityAdvertiser      → snapshot() folded into /capacity JSON.
//   - (reserved for scheduler-side reads)
//
// Written by:
//   - JobStore submit path    → on_submit()        (Queued)
//   - Scheduler placement     → on_assigned()      (Queued → Assigned)
//   - Worker on completion    → on_complete(...)   (Running → Done/Failed)
//
// Storage model:
//   Per (kind, model, gpu) — a ring of the last N runtime samples.
//   Per kind                — a wider ring of all recent runtimes (catch-all
//                              fallback when a specific (model, gpu) hasn't
//                              been seen yet on this worker).
//   Per kind                — a deque of completion timestamps for the rolling
//                              "completed in last hour" counter on /capacity.
//   Per kind                — atomic in_flight, queued, completed_lifetime.
//
// Thread safety:
//   Hot counters are atomics — on_submit/on_assigned/on_complete are lock-free
//   on the counter side. Series mutation (push to ring) takes mu_ in unique
//   mode; snapshot/predict take it in shared mode. With ~few-hundred-Hz peak
//   request rate, contention is irrelevant.

#include <array>
#include <functional>
#include <utility>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// Local kind tag for the counter array indices. Distinct from
// foxburrow::TrafficKind (job.hpp) which has wider semantic values; this
// is purely the column index into the per-kind atomic counters
// snapshot returned by `TrafficStats::snapshot()`.
enum class TrafficKind : int {
    Generate = 0,
    Upscale  = 1,
    Tag      = 2,
    Bgremove = 3,
    Embed    = 4,
};
inline constexpr std::size_t kTrafficKindCount = 5;

// Each TrafficKind's word, by its index: the keys of `endpoints` in /status,
// status_update and /capacity. One list, so that a kind added above cannot be
// left out of one of them (/capacity had four words for five kinds and read a
// null pointer for the fifth).
inline constexpr auto kTrafficKindWords =
    std::to_array<const char*>({"generate", "upscale", "tag", "bgremove", "embed"});
static_assert(kTrafficKindWords.size() == kTrafficKindCount);

// Install the LIVE occupancy source for snapshot()'s in_flight/queued columns:
// returns {queued, in_flight} per TrafficKind index. main() wires this to
// WorkQueue::live_kind_counts().
//
// snapshot() used to report the incremental queued_/in_flight_ counters below,
// whose on_submit/on_assigned/on_cancelled hooks have no callers anywhere in
// the tree — so /capacity, /status and every status_update advertised a
// permanent in_flight 0 / queue_depth 0. Counting the WorkQueue's authoritative
// job map cannot drift, whereas wiring those hooks across the three separate
// Running transitions risks leaking a counter upward forever, which reads as a
// wedged burrow — strictly worse than an honest zero.
void install_live_occupancy_provider(
    std::function<std::array<std::pair<std::size_t, std::size_t>, kTrafficKindCount>()> fn);

class TrafficStats {
public:
    explicit TrafficStats(std::size_t samples_per_series = 100,
                          std::size_t samples_per_kind   = 400);

    // ---- Lifecycle hooks ------------------------------------------------

    // Increment queued count. Called from JobStore::insert path.
    void on_submit(TrafficKind k);

    // Move job from queued to in-flight. Called by Scheduler immediately
    // before pushing to a worker queue. (We treat "assigned" as the start
    // of in-flight wall-clock from the dispatcher's POV — the brief gap
    // until the worker actually wakes is negligible vs runtime.)
    void on_assigned(TrafficKind k);

    // Record a completed (Done or Failed) job. runtime_ms is the
    // worker-measured run time (started→completed). Failed jobs are also
    // recorded so the histogram includes failure-mode latency.
    void on_complete(TrafficKind k, const std::string& model,
                     int worker_index, double runtime_ms);

    // Decrement queued count without promotion (cancelled while Queued).
    void on_cancelled(TrafficKind k);

    // ---- Reads ----------------------------------------------------------

    // Predicted runtime in ms for a future (kind, model, gpu) job.
    // Fallback ladder:
    //   1. p50 of the specific (kind, model, gpu) series, if ≥ 5 samples.
    //   2. p50 of the per-kind catch-all series, if ≥ 5 samples.
    //   3. Hard-coded conservative default for the kind.
    double predicted_runtime_ms(TrafficKind k, const std::string& model,
                                int worker_index) const;

    // Snapshot of per-kind aggregate state for /capacity.
    struct EndpointStats {
        std::size_t in_flight           = 0;
        std::size_t queued              = 0;
        double      p50_ms              = 0.0;
        double      p95_ms              = 0.0;
        double      p99_ms              = 0.0;   // Step 2.L
        std::size_t completed_last_hour = 0;
        std::size_t completed_lifetime  = 0;
    };
    std::array<EndpointStats, kTrafficKindCount> snapshot() const;

    // Per-stage (op-level) percentiles. Each Stage subclass's op_tag
    // becomes a series key independent of the per-kind aggregate. The
    // scheduler reads predicted_op_runtime_ms for cost scoring; the
    // /api/v1/status surface folds it into a per-op breakdown.
    void on_stage_complete(const std::string& op_tag, double runtime_ms);
    // SCHEDULER PRICING. Returns 0.0 below 5 samples so a thin series cannot
    // distort placement — "no data" means "don't price on it". Do NOT reuse this
    // where 0.0 must mean LENIENT; see observed_op_runtime_ms.
    double predicted_op_runtime_ms(const std::string& op_tag) const;

    // WATCHDOG / DIAGNOSTIC view of the same series, with the caller choosing
    // its own confidence. Split from predicted_op_runtime_ms because the two
    // want OPPOSITE polarity on missing data: the scheduler wants 0.0 = "ignore
    // me", while a watchdog that widens its deadline by this value gets STRICTER
    // when the answer is 0 — which is exactly backwards, and is what made the
    // stall watchdog reap healthy long stages for the first five runs of every
    // op after a restart.
    //
    // `quantile` matters as much as the sample floor: one op_tag spans very
    // different work (sdxl_denoise covers a 4-step 512² and a 50-step 2048²
    // hires alike), so a p50 under-describes the legitimate tail no matter how
    // many samples exist. A watchdog should ask for p95.
    double observed_op_runtime_ms(const std::string& op_tag,
                                  std::size_t min_samples = 1,
                                  double quantile = 0.95) const;

    struct OpStats {
        std::string op_tag;
        std::size_t samples = 0;
        double      p50_ms = 0.0;
        double      p95_ms = 0.0;
        double      p99_ms = 0.0;
    };
    std::vector<OpStats> op_snapshot() const;

    // Cheap individual accessors (used by the Router).
    std::size_t in_flight(TrafficKind k) const;
    std::size_t queued(TrafficKind k) const;

    // ---- Admission occupancy (slot accounting) --------------------------
    // Authoritative per-lane "busy" used by the WS slot snapshot. A lane key
    // is "main_lane" (one slot per worker — the async thread serialises all
    // non-tag work) or a capability ("sdxl", "sdxl_hires", "bgremove", "tag",
    // "upscale", …). A job consumes a slot the instant it is ADMITTED and
    // releases it at its terminal — so snapshot busy = lane_occupancy(key) and
    // free = Dispatcher::total_*(key) − busy reflects admit immediately (not the
    // deferred GPU busy-flip). Counters never go negative. The caller passes the
    // SAME key set to admit + release (store it on the job) so it can't drift.
    void        lane_admit(const std::vector<std::string>& lane_keys);
    void        lane_release(const std::vector<std::string>& lane_keys);
    std::size_t lane_occupancy(const std::string& lane_key) const;

    // Atomic check-and-admit: under one lane_mu_ hold, verify every key's
    // occupancy is below its paired total, and increment ALL only if ALL have
    // headroom. Returns the first full key (admit NOT performed) or empty
    // string on success. keys[i] is gated by totals[i]; sizes must match.
    std::string try_lane_admit(const std::vector<std::string>& keys,
                               const std::vector<std::size_t>& totals);

private:
    static constexpr std::size_t kKindCount = kTrafficKindCount;
    static std::size_t kind_index(TrafficKind k) { return static_cast<std::size_t>(k); }

    static std::string make_key(TrafficKind k, const std::string& model, int gpu);

    // Compute percentile of a sample buffer. Returns 0.0 for empty.
    static double percentile(const std::deque<double>& samples, double p);

    std::array<std::atomic<std::size_t>, kKindCount> in_flight_{};
    std::array<std::atomic<std::size_t>, kKindCount> queued_{};
    std::array<std::atomic<std::size_t>, kKindCount> completed_lifetime_{};

    // Per-lane admission occupancy (slot accounting). Keyed by lane string
    // ("main_lane" or a capability). Low write rate; a plain mutex is fine.
    mutable std::mutex                           lane_mu_;
    std::unordered_map<std::string, std::size_t> lane_occ_;

    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::deque<double>> series_;
    std::array<std::deque<double>,                                          kKindCount> kind_series_;
    std::array<std::deque<std::chrono::steady_clock::time_point>,           kKindCount> completions_;
    // Per-op (Step 2.L)
    std::unordered_map<std::string, std::deque<double>> op_series_;

    const std::size_t samples_per_series_;
    const std::size_t samples_per_kind_;
};

TrafficStats& global_traffic_stats();

}  // namespace foxburrow
