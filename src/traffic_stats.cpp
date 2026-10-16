#include "foxburrow/traffic_stats.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace foxburrow {

// Local replacement for the old job.hpp helper.
inline const char* job_kind_str(TrafficKind k) {
    switch (k) {
        case TrafficKind::Generate: return "generate";
        case TrafficKind::Upscale:  return "upscale";
        case TrafficKind::Tag:      return "tag";
        case TrafficKind::Bgremove: return "bgremove";
        case TrafficKind::Embed:    return "embed";
    }
    return "?";
}

namespace {

// Conservative fallback predictions used when we have no history yet.
// Sized so a cold worker doesn't look infinitely cheap to the Router —
// pessimism here is fine, the moment a real sample arrives it takes over.
constexpr double kDefaultMs[kTrafficKindCount] = {
    /*Generate*/ 12000.0,
    /*Upscale*/   1500.0,
    /*Tag*/        200.0,
    /*Bgremove*/   600.0,
    /*Embed*/      600.0,   // measured: about 0.53 s an image on an RTX 5070
};

}  // namespace

TrafficStats::TrafficStats(std::size_t samples_per_series,
                           std::size_t samples_per_kind)
    : samples_per_series_(samples_per_series),
      samples_per_kind_(samples_per_kind) {}

std::string TrafficStats::make_key(TrafficKind k, const std::string& model, int gpu) {
    std::string out;
    out.reserve(model.size() + 16);
    out.append(job_kind_str(k));
    out.push_back(':');
    out.append(model.empty() ? "*" : model);
    out.push_back(':');
    out.append(std::to_string(gpu));
    return out;
}

double TrafficStats::percentile(const std::deque<double>& samples, double p) {
    if (samples.empty()) return 0.0;
    std::vector<double> sorted(samples.begin(), samples.end());
    std::sort(sorted.begin(), sorted.end());
    const double idx_f = p * (sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx_f));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(idx_f));
    if (lo == hi) return sorted[lo];
    const double frac = idx_f - lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// ---------------------------------------------------------------------------
// Lifecycle.
// ---------------------------------------------------------------------------

void TrafficStats::on_submit(TrafficKind k) {
    queued_[kind_index(k)].fetch_add(1, std::memory_order_relaxed);
}

void TrafficStats::on_assigned(TrafficKind k) {
    queued_[kind_index(k)].fetch_sub(1, std::memory_order_relaxed);
    in_flight_[kind_index(k)].fetch_add(1, std::memory_order_relaxed);
}

void TrafficStats::on_cancelled(TrafficKind k) {
    queued_[kind_index(k)].fetch_sub(1, std::memory_order_relaxed);
}

void TrafficStats::on_complete(TrafficKind k, const std::string& model,
                               int worker_index, double runtime_ms) {
    // Saturating decrement of in_flight_: only the terminal completion path is
    // currently wired (on_assigned, which increments in_flight_, is not), so a
    // bare fetch_sub on a zero counter would wrap to SIZE_MAX and surface a
    // garbage "in_flight" in /status. Compare-exchange down to 0 floor keeps it
    // honest until/unless the assign path is wired symmetrically.
    auto& inflight = in_flight_[kind_index(k)];
    std::size_t cur = inflight.load(std::memory_order_relaxed);
    while (cur > 0 &&
           !inflight.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) {
        // cur reloaded by compare_exchange_weak on failure; retry.
    }
    completed_lifetime_[kind_index(k)].fetch_add(1, std::memory_order_relaxed);

    const auto now = std::chrono::steady_clock::now();
    const std::string key = make_key(k, model, worker_index);

    std::unique_lock lk(mu_);

    // Specific series.
    auto& s = series_[key];
    s.push_back(runtime_ms);
    while (s.size() > samples_per_series_) s.pop_front();

    // Per-kind catch-all.
    auto& ks = kind_series_[kind_index(k)];
    ks.push_back(runtime_ms);
    while (ks.size() > samples_per_kind_) ks.pop_front();

    // Completion timestamps for "completed_last_hour".
    auto& cs = completions_[kind_index(k)];
    cs.push_back(now);
    const auto cutoff = now - std::chrono::hours(1);
    while (!cs.empty() && cs.front() < cutoff) cs.pop_front();
}

// ---------------------------------------------------------------------------
// Reads.
// ---------------------------------------------------------------------------

double TrafficStats::predicted_runtime_ms(TrafficKind k, const std::string& model,
                                          int worker_index) const {
    constexpr std::size_t kMinSamples = 5;
    const std::string key = make_key(k, model, worker_index);

    {
        std::shared_lock lk(mu_);
        auto it = series_.find(key);
        if (it != series_.end() && it->second.size() >= kMinSamples) {
            return percentile(it->second, 0.5);
        }
        const auto& ks = kind_series_[kind_index(k)];
        if (ks.size() >= kMinSamples) {
            return percentile(ks, 0.5);
        }
    }
    return kDefaultMs[kind_index(k)];
}

namespace {
// Live occupancy provider, installed at startup (see
// install_live_occupancy_provider). Empty until then, which keeps the counters
// at their previous behaviour rather than reporting garbage during boot.
std::function<std::array<std::pair<std::size_t, std::size_t>, kTrafficKindCount>()> g_live_occupancy;
}  // namespace

void install_live_occupancy_provider(
    std::function<std::array<std::pair<std::size_t, std::size_t>, kTrafficKindCount>()> fn) {
    g_live_occupancy = std::move(fn);
}

std::array<TrafficStats::EndpointStats, kTrafficKindCount> TrafficStats::snapshot() const {
    std::array<EndpointStats, kTrafficKindCount> out{};
    const auto now = std::chrono::steady_clock::now();
    const auto cutoff = now - std::chrono::hours(1);

    // in_flight/queued come from the WorkQueue's own job map, not from the
    // incremental counters below — on_submit/on_assigned/on_cancelled have no
    // callers anywhere in the tree, so those counters were a permanent 0 on
    // /capacity, /status and every status_update. Counting authoritative state
    // cannot drift; wiring the hooks across three separate Running transitions
    // could leak a counter upward forever, which reads as a wedged burrow.
    std::array<std::pair<std::size_t, std::size_t>, kTrafficKindCount> live{};
    const bool have_live = static_cast<bool>(g_live_occupancy);
    if (have_live) live = g_live_occupancy();

    std::shared_lock lk(mu_);
    for (std::size_t i = 0; i < kKindCount; ++i) {
        auto& e = out[i];
        e.in_flight          = have_live ? live[i].second
                                         : in_flight_[i].load(std::memory_order_relaxed);
        e.queued             = have_live ? live[i].first
                                         : queued_[i].load(std::memory_order_relaxed);
        e.completed_lifetime = completed_lifetime_[i].load(std::memory_order_relaxed);

        const auto& ks = kind_series_[i];
        e.p50_ms = percentile(ks, 0.5);
        e.p95_ms = percentile(ks, 0.95);
        e.p99_ms = percentile(ks, 0.99);

        // completions_ is mutated only in on_complete (write lock), so under
        // shared_lock here we walk it without popping. Count entries newer
        // than cutoff.
        const auto& cs = completions_[i];
        auto it = std::lower_bound(cs.begin(), cs.end(), cutoff);
        e.completed_last_hour = static_cast<std::size_t>(cs.end() - it);
    }
    return out;
}

void TrafficStats::on_stage_complete(const std::string& op_tag, double runtime_ms) {
    if (op_tag.empty() || runtime_ms < 0.0) return;
    std::unique_lock lk(mu_);
    auto& s = op_series_[op_tag];
    s.push_back(runtime_ms);
    if (s.size() > samples_per_series_) s.pop_front();
}

double TrafficStats::predicted_op_runtime_ms(const std::string& op_tag) const {
    std::shared_lock lk(mu_);
    auto it = op_series_.find(op_tag);
    if (it == op_series_.end() || it->second.size() < 5) return 0.0;
    return percentile(it->second, 0.5);
}

double TrafficStats::observed_op_runtime_ms(const std::string& op_tag,
                                            std::size_t min_samples,
                                            double quantile) const {
    std::shared_lock lk(mu_);
    auto it = op_series_.find(op_tag);
    if (it == op_series_.end() || it->second.size() < min_samples) return 0.0;
    return percentile(it->second, quantile);
}

std::vector<TrafficStats::OpStats> TrafficStats::op_snapshot() const {
    std::vector<OpStats> out;
    std::shared_lock lk(mu_);
    out.reserve(op_series_.size());
    for (const auto& [op, s] : op_series_) {
        OpStats st;
        st.op_tag  = op;
        st.samples = s.size();
        st.p50_ms  = percentile(s, 0.5);
        st.p95_ms  = percentile(s, 0.95);
        st.p99_ms  = percentile(s, 0.99);
        out.push_back(std::move(st));
    }
    return out;
}

std::size_t TrafficStats::in_flight(TrafficKind k) const {
    return in_flight_[kind_index(k)].load(std::memory_order_relaxed);
}

std::size_t TrafficStats::queued(TrafficKind k) const {
    return queued_[kind_index(k)].load(std::memory_order_relaxed);
}

void TrafficStats::lane_admit(const std::vector<std::string>& lane_keys) {
    std::lock_guard<std::mutex> lk(lane_mu_);
    for (const auto& key : lane_keys) ++lane_occ_[key];
}

std::string TrafficStats::try_lane_admit(const std::vector<std::string>& keys,
                                         const std::vector<std::size_t>& totals) {
    std::lock_guard<std::mutex> lk(lane_mu_);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        std::size_t busy = 0;
        auto it = lane_occ_.find(keys[i]);
        if (it != lane_occ_.end()) busy = it->second;
        if (busy >= totals[i]) return keys[i];   // full -> reject, no mutation
    }
    for (const auto& key : keys) ++lane_occ_[key];
    return {};
}

void TrafficStats::lane_release(const std::vector<std::string>& lane_keys) {
    std::lock_guard<std::mutex> lk(lane_mu_);
    for (const auto& key : lane_keys) {
        auto it = lane_occ_.find(key);
        if (it != lane_occ_.end() && it->second > 0) --it->second;
    }
}

std::size_t TrafficStats::lane_occupancy(const std::string& lane_key) const {
    std::lock_guard<std::mutex> lk(lane_mu_);
    auto it = lane_occ_.find(lane_key);
    return it == lane_occ_.end() ? 0 : it->second;
}

TrafficStats& global_traffic_stats() {
    static TrafficStats inst;
    return inst;
}

}  // namespace foxburrow
