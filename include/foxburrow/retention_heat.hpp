#pragma once

// retention_heat.hpp — per-model retention heat (spec §7.12.6 / §7.10.3). Heat is
// a warmth signal (recent + frequent reuse) that BIASES the UNFORCED value()
// argmax toward keeping hot models resident, and selects the top-N hot models the
// keeper-lease (§7.9.1) protects. Heat is NEVER a feasibility predicate; the
// FORCED path uses heat = 0 (§7.8.7 / §7.10.3) — forced placement never earns
// warmth bias.

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class RetentionHeat {
public:
    // half_life_ms: heat decays by 1/2 over this window of wall time.
    // heat_to_ms: scale converting the dimensionless heat into a value() ms bias.
    explicit RetentionHeat(double half_life_ms = 60'000.0, double heat_to_ms = 2'000.0)
        : half_life_ms_(half_life_ms), heat_to_ms_(heat_to_ms) {}

    // Record a real use of model M at wall time now_ms (a TOUCH / demand load).
    void on_use(const std::string& logical_id, double now_ms) {
        auto& s = state_[logical_id];
        decay_to(s, now_ms);
        s.heat += 1.0;             // each use adds a unit of heat, then decays
        s.last_ms = now_ms;
        ++s.uses;
    }

    // Drop M's record (heat and reuse statistics) entirely.
    void forget(const std::string& logical_id) { state_.erase(logical_id); }

    // Current decayed heat for M (dimensionless).
    [[nodiscard]] double heat(const std::string& logical_id, double now_ms) const {
        auto it = state_.find(logical_id);
        if (it == state_.end()) return 0.0;
        State s = it->second;
        const_cast<RetentionHeat*>(this)->decay_to(s, now_ms);
        return s.heat;
    }

    // §7.10.3 UNFORCED argmax bias (ms). Forced path passes forced=true ⇒ 0.
    [[nodiscard]] double heat_bias_ms(const std::string& logical_id, double now_ms, bool forced) const {
        if (forced) return 0.0;     // §7.8.7 forced placement earns no warmth
        return heat(logical_id, now_ms) * heat_to_ms_;
    }

    // §7.9.1 top-N hot models the keeper-lease should protect fleet-wide.
    [[nodiscard]] std::vector<std::string> top_n(int n, double now_ms) const {
        std::vector<std::pair<double, std::string>> v;
        v.reserve(state_.size());
        for (auto& kv : state_) v.emplace_back(heat(kv.first, now_ms), kv.first);
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::vector<std::string> out;
        for (int i = 0; i < n && i < static_cast<int>(v.size()); ++i) out.push_back(v[i].second);
        return out;
    }

    // Reuse-interarrival estimate (ms) for the keeper-hold payoff accounting
    // (§7.10.7) — NOT the ε floor (§7.10.6 keeps those decoupled).
    [[nodiscard]] double mean_interarrival_ms(const std::string& logical_id) const {
        auto it = state_.find(logical_id);
        if (it == state_.end() || it->second.uses < 2) return 0.0;
        return it->second.span_ms / static_cast<double>(it->second.uses - 1);
    }

private:
    struct State {
        double heat = 0.0;
        double last_ms = 0.0;
        double first_ms = -1.0;
        double span_ms = 0.0;
        std::uint64_t uses = 0;
    };

    void decay_to(State& s, double now_ms) {
        if (s.last_ms > 0.0 && now_ms > s.last_ms) {
            const double dt = now_ms - s.last_ms;
            s.heat *= std::exp2(-dt / half_life_ms_);
        }
        if (s.first_ms < 0.0) s.first_ms = now_ms;
        s.span_ms = now_ms - s.first_ms;
        s.last_ms = std::max(s.last_ms, now_ms);
    }

    double half_life_ms_;
    double heat_to_ms_;
    std::unordered_map<std::string, State> state_;
};

}  // namespace foxburrow
