#pragma once

// LayoutPlanner — adaptive role/pin recommendations.
//
// Phase 9 (observe-only):
//   Every 60 s, score a static library of LayoutTemplates against the recent
//   traffic mix (TrafficStats::snapshot completion counts) and log whichever
//   template would maximise throughput. Does NOT actually migrate.
//
// Phase 10 (LayoutTransitioner, opt-in):
//   When `auto_apply=true` and the best template's score exceeds the current
//   layout's score × hysteresis_ratio AND last transition was ≥ cooldown
//   minutes ago, call Dispatcher::apply_layout to perform the migration.
//
// The scoring model:
//   For each template:
//     1. Compute worker counts per role from fleet size + ratios.
//     2. For each endpoint kind, expected_capacity =
//          generate:           primary_count + mixed_count
//          upscale/tag/bgremove: aux_count + mixed_count
//     3. expected_throughput[kind] =
//          expected_capacity[kind] / predicted_runtime_ms[kind]  (jobs/ms)
//     4. demand[kind] = completed_last_hour[kind] / 3600s
//     5. score = sum over kinds of min(throughput[kind], demand[kind])
//
//   The min() is what gives the template its shape: throughput beyond demand
//   is wasted; demand beyond throughput drives picks that add capacity where
//   it's needed. The current layout's score is computed the same way against
//   actual worker roles, so the recommendation is always comparable.

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/traffic_stats.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace foxburrow {

struct LayoutTemplate {
    std::string name;
    double primary_ratio = 0.0;
    double aux_ratio     = 0.0;
    // Models that should be pinned on aux cards when this template applies.
    // Generate doesn't get pinned models (the main UNet doesn't fit on the
    // EvictableCache surface and is loaded on-demand by the legacy path).
    std::set<std::string> aux_pinned_models;
};

class LayoutPlanner {
public:
    LayoutPlanner(Dispatcher& dispatcher, TrafficStats& stats,
                  bool auto_apply = false,
                  std::chrono::seconds tick = std::chrono::seconds(60),
                  std::chrono::seconds cooldown = std::chrono::minutes(5),
                  double hysteresis_ratio = 1.15);
    ~LayoutPlanner();

    LayoutPlanner(const LayoutPlanner&) = delete;
    LayoutPlanner& operator=(const LayoutPlanner&) = delete;

    void start();
    void stop();

    // Library of templates considered. Defaults set in the constructor;
    // callers may replace via set_templates() before start().
    const std::vector<LayoutTemplate>& templates() const { return templates_; }
    void set_templates(std::vector<LayoutTemplate> v) { templates_ = std::move(v); }

    // Score the given template against the supplied per-kind throughput
    // (jobs/sec). Public for testing.
    static double score_template(const LayoutTemplate& tpl,
                                 std::size_t fleet_size,
                                 const std::array<double, 4>& demand_per_sec,
                                 const std::array<double, 4>& predicted_runtime_ms);

    // Last-emitted recommendation, for /capacity-adjacent introspection.
    struct Recommendation {
        std::string best_name;       // template name (or "current")
        double      best_score    = 0.0;
        double      current_score = 0.0;
        bool        actionable    = false;   // crosses hysteresis_ratio
        std::chrono::system_clock::time_point at;
    };
    Recommendation last_recommendation() const;

private:
    void loop();
    Recommendation tick_once();

    // Phase 10 entry — called from loop() when actionable + cooldown clear.
    void apply(const LayoutTemplate& tpl);

    Dispatcher&   dispatcher_;
    TrafficStats& stats_;
    const bool    auto_apply_;
    const std::chrono::seconds tick_;
    const std::chrono::seconds cooldown_;
    const double  hysteresis_ratio_;

    std::vector<LayoutTemplate> templates_;
    std::thread thread_;
    std::atomic<bool>       stopping_{false};
    std::mutex              mu_;
    std::condition_variable cv_;

    mutable std::mutex                   reco_mu_;
    Recommendation                       last_;
    std::chrono::steady_clock::time_point last_apply_;
};

}  // namespace foxburrow
