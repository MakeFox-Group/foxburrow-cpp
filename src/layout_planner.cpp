#include "foxburrow/layout_planner.hpp"

#include "foxburrow/config.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace foxburrow {

namespace {

// Default template library — matches SCHEDULER.md.
std::vector<LayoutTemplate> default_templates() {
    return {
        {"heavy_generate", 1.0, 0.0, {}},
        {"mixed",          0.8, 0.2, {"RealESRGAN_x2plus", "JTP_PILOT2"}},
        {"aux_burst",      0.5, 0.5, {"RealESRGAN_x2plus", "RMBG-2.0", "JTP_PILOT2"}},
    };
}

struct WorkerCounts { int primary = 0; int aux = 0; int mixed = 0; };

WorkerCounts counts_for(const LayoutTemplate& tpl, std::size_t fleet_size) {
    WorkerCounts c;
    if (fleet_size == 0) return c;
    // Round ratios; ensure at least one worker per non-zero role; mixed
    // picks up the remainder so totals always equal fleet_size.
    c.primary = static_cast<int>(std::round(tpl.primary_ratio * fleet_size));
    c.aux     = static_cast<int>(std::round(tpl.aux_ratio     * fleet_size));
    if (tpl.primary_ratio > 0 && c.primary == 0) c.primary = 1;
    if (tpl.aux_ratio     > 0 && c.aux     == 0) c.aux     = 1;
    if (c.primary + c.aux > static_cast<int>(fleet_size)) {
        // Trim aux first (Generate-heavy is the more common bias).
        c.aux = std::max(0, static_cast<int>(fleet_size) - c.primary);
    }
    c.mixed = static_cast<int>(fleet_size) - c.primary - c.aux;
    return c;
}

// Per-endpoint capacity given a layout. Generate runs on primary + mixed;
// the rest run on aux + mixed. (Mixed counts for both — that's its purpose.)
std::array<int, 4> capacity_per_kind(const WorkerCounts& c) {
    std::array<int, 4> cap{};
    cap[static_cast<int>(JobKind::Generate)] = c.primary + c.mixed;
    cap[static_cast<int>(JobKind::Upscale)]  = c.aux     + c.mixed;
    cap[static_cast<int>(JobKind::Tag)]      = c.aux     + c.mixed;
    cap[static_cast<int>(JobKind::Bgremove)] = c.aux     + c.mixed;
    return cap;
}

}  // namespace

LayoutPlanner::LayoutPlanner(Dispatcher& dispatcher, TrafficStats& stats,
                             bool auto_apply,
                             std::chrono::seconds tick,
                             std::chrono::seconds cooldown,
                             double hysteresis_ratio)
    : dispatcher_(dispatcher),
      stats_(stats),
      auto_apply_(auto_apply),
      tick_(tick),
      cooldown_(cooldown),
      hysteresis_ratio_(hysteresis_ratio),
      templates_(default_templates()),
      last_apply_(std::chrono::steady_clock::time_point::min()) {}

LayoutPlanner::~LayoutPlanner() { stop(); }

void LayoutPlanner::start() {
    if (thread_.joinable()) return;
    stopping_ = false;
    thread_ = std::thread(&LayoutPlanner::loop, this);
    spdlog::info("layout-planner: started (tick={}s, auto_apply={}, hysteresis={:.2f})",
                 tick_.count(), auto_apply_, hysteresis_ratio_);
}

void LayoutPlanner::stop() {
    stopping_ = true;
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void LayoutPlanner::loop() {
    while (!stopping_.load()) {
        {
            std::unique_lock lk(mu_);
            cv_.wait_for(lk, tick_, [&]{ return stopping_.load(); });
        }
        if (stopping_.load()) break;
        try {
            auto reco = tick_once();
            if (auto_apply_ && reco.actionable) {
                // Find the template by name and apply.
                auto it = std::find_if(templates_.begin(), templates_.end(),
                    [&](const LayoutTemplate& t){ return t.name == reco.best_name; });
                if (it != templates_.end()) {
                    const auto since_last = std::chrono::steady_clock::now() - last_apply_;
                    if (since_last >= cooldown_) {
                        apply(*it);
                        last_apply_ = std::chrono::steady_clock::now();
                    } else {
                        spdlog::info("layout-planner: '{}' actionable but cooldown active "
                                     "({}s left)",
                                     reco.best_name,
                                     std::chrono::duration_cast<std::chrono::seconds>(
                                         cooldown_ - since_last).count());
                    }
                }
            }
        } catch (const std::exception& e) {
            spdlog::warn("layout-planner: tick failed: {}", e.what());
        }
    }
    spdlog::info("layout-planner: stopped");
}

double LayoutPlanner::score_template(const LayoutTemplate& tpl,
                                     std::size_t fleet_size,
                                     const std::array<double, 4>& demand_per_sec,
                                     const std::array<double, 4>& predicted_runtime_ms)
{
    const auto counts = counts_for(tpl, fleet_size);
    const auto cap    = capacity_per_kind(counts);
    double score = 0.0;
    for (std::size_t k = 0; k < 4; ++k) {
        if (predicted_runtime_ms[k] <= 0.0) continue;
        const double per_worker_sec = 1000.0 / predicted_runtime_ms[k];
        const double throughput     = static_cast<double>(cap[k]) * per_worker_sec;
        // Capped utility — capacity beyond demand has no marginal value.
        score += std::min(throughput, demand_per_sec[k]);
    }
    return score;
}

LayoutPlanner::Recommendation LayoutPlanner::tick_once() {
    const std::size_t fleet = dispatcher_.worker_count();

    // Demand per second from the per-kind completed-last-hour counter.
    auto snap = stats_.snapshot();
    std::array<double, 4> demand{}, predicted{};
    for (std::size_t i = 0; i < 4; ++i) {
        demand[i]    = static_cast<double>(snap[i].completed_last_hour) / 3600.0;
        // p50 is a robust proxy for "typical runtime"; fall back to a
        // conservative default when we haven't seen samples yet.
        predicted[i] = snap[i].p50_ms > 0.0 ? snap[i].p50_ms : 5000.0;
    }

    // Score current layout (read actual per-worker roles).
    LayoutTemplate current_tpl;
    current_tpl.name = "current";
    {
        // Reverse-engineer ratios from actual counts so scoring is comparable.
        WorkerCounts cur{};
        for (std::size_t i = 0; i < fleet; ++i) {
            switch (dispatcher_.gpu_config(static_cast<int>(i)).role) {
                case GpuRole::Primary: ++cur.primary; break;
                case GpuRole::Aux:     ++cur.aux;     break;
                case GpuRole::Mixed:   ++cur.mixed;   break;
            }
        }
        current_tpl.primary_ratio = fleet ? double(cur.primary) / fleet : 0.0;
        current_tpl.aux_ratio     = fleet ? double(cur.aux)     / fleet : 0.0;
    }
    const double cur_score = score_template(current_tpl, fleet, demand, predicted);

    // Score each template.
    Recommendation best;
    best.current_score = cur_score;
    best.best_name     = "current";
    best.best_score    = cur_score;
    best.at            = std::chrono::system_clock::now();
    for (const auto& tpl : templates_) {
        const double s = score_template(tpl, fleet, demand, predicted);
        if (s > best.best_score) {
            best.best_score = s;
            best.best_name  = tpl.name;
        }
    }
    best.actionable = (cur_score > 0
                       ? (best.best_score > cur_score * hysteresis_ratio_)
                       : (best.best_score > 0.0)) &&
                      best.best_name != "current";

    spdlog::info("layout-planner: current={} score={:.4f} → best={} score={:.4f} "
                 "(actionable={}) demand[gen,ups,tag,bgr]/s=[{:.3f},{:.3f},{:.3f},{:.3f}]",
                 "current", cur_score, best.best_name, best.best_score,
                 best.actionable,
                 demand[0], demand[1], demand[2], demand[3]);

    {
        std::lock_guard lk(reco_mu_);
        last_ = best;
    }
    return best;
}

void LayoutPlanner::apply(const LayoutTemplate& tpl) {
    spdlog::info("layout-planner: applying template '{}'", tpl.name);
    try {
        dispatcher_.apply_layout(tpl.name, tpl.primary_ratio, tpl.aux_ratio,
                                 tpl.aux_pinned_models);
    } catch (const std::exception& e) {
        spdlog::error("layout-planner: apply '{}' failed: {}", tpl.name, e.what());
    }
}

LayoutPlanner::Recommendation LayoutPlanner::last_recommendation() const {
    std::lock_guard lk(reco_mu_);
    return last_;
}

}  // namespace foxburrow
