#pragma once

// keeper_lease.hpp — the fleet-global at-most-one keeper-lease per logical M
// (spec §7.9). Holds the anti-affinity guarantee: ≥1 warm copy of each top-N hot
// model is retained fleet-wide, evict-LAST, NEVER ε-gated (kind-weight 1, §7.9.1).
// Custody can MOVE between GPUs only via a hand-over-hand CAS (§7.9.3): the
// sibling's reservation is taken BEFORE the incumbent's is released, so the warm
// count is never zero and no other admitter ever observes a double-pin.

#include "foxburrow/component_id.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct KeeperLease {
    LogicalId model;
    int custody_gpu = -1;        // mutable: the GPU currently bearing the warm copy
    std::uint64_t bytes_M = 0;
    bool keeper_intent = false;  // replicated intent — survives bot failover (§SA.9.4)
};

enum class FleeResult { Fled, TooLate_ColdRewarm, NotElected };

class KeeperLeaseTable {
public:
    // §7.9.1 at-most-one: elect M on `gpu` only if no lease yet exists.
    bool elect(const LogicalId& m, int gpu, std::uint64_t bytes_M) {
        auto& l = leases_[m.value];
        if (l.custody_gpu >= 0) return false;            // already elected
        l.model = m; l.custody_gpu = gpu; l.bytes_M = bytes_M; l.keeper_intent = true;
        return true;
    }

    // Replicated keeper_intent before concrete custody (§SA.9.4): during the
    // post-failover pre-HELLO window a model with intent is treated evict-LAST
    // even before custody re-confirms (no vacancy window).
    void set_intent(const LogicalId& m, std::uint64_t bytes_M) {
        auto& l = leases_[m.value];
        l.model = m; l.bytes_M = bytes_M; l.keeper_intent = true;
    }

    [[nodiscard]] int custody_gpu(const LogicalId& m) const {
        auto it = leases_.find(m.value);
        return it == leases_.end() ? -1 : it->second.custody_gpu;
    }

    // evict-LAST protection: M is protected on `gpu` if it bears custody OR a
    // live keeper_intent names it (§SA.9.4 no-vacancy-window).
    [[nodiscard]] bool is_protected(const LogicalId& m, int gpu) const {
        auto it = leases_.find(m.value);
        if (it == leases_.end()) return false;
        if (it->second.custody_gpu == gpu) return true;
        return it->second.keeper_intent && it->second.custody_gpu < 0;  // intent, custody unconfirmed
    }

    [[nodiscard]] bool elected(const LogicalId& m) const { return custody_gpu(m) >= 0; }

    // §7.9.5 derivations.
    static double custody_handoff_cost_ms(double cas_rtt_ms,
                                          double sibling_reserve_latency_ms,
                                          double one_probe_tick_ms) {
        return cas_rtt_ms + sibling_reserve_latency_ms + one_probe_tick_ms;
    }
    // flee_is_safe := incumbent.evict_eta ≥ custody_handoff_cost (handoff can
    // COMPLETE before the incumbent evicts).
    static bool flee_is_safe(double incumbent_evict_eta_ms, double custody_handoff_cost_ms) {
        return incumbent_evict_eta_ms >= custody_handoff_cost_ms;
    }

    // §7.9.3 hand-over-hand custody-flee. `reserve_sibling` is invoked BEFORE
    // `release_incumbent`, so the warm count never dips to zero. If the flee is
    // not safe (§7.9.5) the lease does NOT move and the caller must trigger a
    // bounded cold re-warm of M on the best horizon-feasible GPU.
    template <class ReserveFn, class ReleaseFn>
    FleeResult flee(const LogicalId& m, int sibling_gpu,
                    double incumbent_evict_eta_ms, double handoff_cost_ms,
                    ReserveFn reserve_sibling, ReleaseFn release_incumbent) {
        auto it = leases_.find(m.value);
        if (it == leases_.end() || it->second.custody_gpu < 0) return FleeResult::NotElected;
        if (!flee_is_safe(incumbent_evict_eta_ms, handoff_cost_ms))
            return FleeResult::TooLate_ColdRewarm;
        const int incumbent = it->second.custody_gpu;
        reserve_sibling(sibling_gpu, it->second.bytes_M);   // TAKE sibling first
        it->second.custody_gpu = sibling_gpu;               // CAS incumbent → sibling
        release_incumbent(incumbent, it->second.bytes_M);   // THEN release incumbent
        return FleeResult::Fled;
    }

    void release(const LogicalId& m) { leases_.erase(m.value); }
    void clear() { leases_.clear(); }
    [[nodiscard]] std::size_t size() const noexcept { return leases_.size(); }

private:
    std::unordered_map<std::string, KeeperLease> leases_;
};

}  // namespace foxburrow
