#pragma once

// progress_bond.hpp — the bonded one-shot keeper-hold (§7.9.6) + the liveness
// progress watermark (§7.11.1).
//   • A PRE_START PREMIUM job horizon-starved on a sole_host converts its urgency
//     into a keeper_hold that pins M long enough to seat exactly ONE formation.
//     The pre-debit is WORST-CASE, the bond is ONE-SHOT, and it SELF-DISABLES on
//     realized payoff. Free-tier jobs get NO keeper-hold.
//   • Liveness is a typed progress watermark (attempt_epoch leading) judged in a
//     flat grace window [8,15]s; a byte-floor criterion applies ONLY during cold
//     load, otherwise SILENCE beyond grace triggers reclaim. An explicit
//     progress_regression (§7.9.7) is NOT silence and is acted on at emission.

#include "foxburrow/epochs.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace foxburrow {

// §7.9.6 bonded one-shot keeper-hold.
class KeeperHoldBond {   // (renamed from ProgressBond; the spec ProgressBond below is the DAG-position bond)
public:
    // Arm the bond for a horizon-starved PREMIUM job. Free-tier ⇒ no hold.
    // Returns true if armed (and pre-debits the worst-case hold cost).
    bool arm(bool is_premium, double worst_case_predebit_ms) {
        if (!is_premium || active_ || consumed_) return false;
        active_ = true;
        predebit_ms_ = worst_case_predebit_ms;
        return true;
    }

    // Realized payoff: the held formation seated. Self-disable (one-shot).
    void on_payoff() { active_ = false; consumed_ = true; realized_ = true; }

    // The held formation never seated (e.g. job cancelled): release the bond; the
    // worst-case pre-debit stands (it was bonded).
    void abandon() { active_ = false; consumed_ = true; }

    [[nodiscard]] bool active() const { return active_; }
    [[nodiscard]] bool realized() const { return realized_; }
    [[nodiscard]] double predebit_ms() const { return predebit_ms_; }

private:
    bool active_ = false, consumed_ = false, realized_ = false;
    double predebit_ms_ = 0.0;
};

// §7.11.1 liveness grace window (flat 8–15s; §7.12.14).
struct LivenessParams {
    double grace_ms = 12'000.0;             // within [8,15]s
    double cold_byte_floor_bytes = 0.0;     // min bytes that count as cold-load progress
};

struct LivenessSample {
    Epoch attempt_epoch{};
    double last_progress_ms = 0.0;
    bool in_cold_load = false;
    double observed_load_bytes = 0.0;       // bytes streamed so far (cold-load only)
};

// True ⇒ reclaim J (silence beyond grace, or sub-byte-floor during cold load).
inline bool liveness_reclaim(const LivenessSample& s, double now_ms, const LivenessParams& p) {
    const bool silent = (now_ms - s.last_progress_ms) > p.grace_ms;
    if (s.in_cold_load)
        return silent && s.observed_load_bytes < p.cold_byte_floor_bytes;  // byte-floor while cold-loading
    return silent;                                                          // otherwise pure silence
}


// ===========================================================================
// §S.2.6 / §7.8.2 DAG-position one-shot PROGRESS BOND. A re-floated/reclaimed job
// carries exactly ONE bond permitting exactly ONE forced model switch on rehome,
// forced for the NEXT-UNRUN stage's component group (NOT unconditionally denoise).
// Consumed ONLY on an ACTUAL switch (content-hash component delta -> load/evict); a
// no-op rehome (same model / already-warm GPU) does NOT consume it (bond-leak is a
// DEFECT). Keyed per arm-gen so a pre-switch reclaim rolls the un-consumed bond back.
// (JobId / ComponentGroupKey are std::string aliases; kept as std::string here to
//  avoid pulling the heavy job.hpp into this small header.)
// ===========================================================================
struct ProgressBond {
    std::string   job;             // JobId
    std::uint64_t arm_gen = 0;
    std::string   bonded_group;    // ComponentGroupKey of the next-unrun stage
    bool          consumed = false;
};

class BondLedger {
public:
    // Mint a one-shot bond on re-float, bonded to the next-unrun stage's component group.
    ProgressBond& mint_on_refloat(const std::string& job, const std::string& next_unrun_group,
                                  std::uint64_t arm_gen) {
        ProgressBond& b = bonds_[job];
        b.job = job; b.arm_gen = arm_gen; b.bonded_group = next_unrun_group; b.consumed = false;
        return b;
    }

    // Authorize exactly ONE forced switch on rehome. true iff a LIVE bond for THIS component
    // group exists. Consumes ONLY when actually_switches (a no-op same-model/warm rehome does
    // NOT consume — §S.2.6 bond-leak defect). A bond bonded to a different group is not honored.
    bool authorize_forced_switch(const std::string& job, const std::string& cg, int /*gpu*/,
                                 bool actually_switches) {
        auto it = bonds_.find(job);
        if (it == bonds_.end()) return false;
        ProgressBond& b = it->second;
        if (b.consumed || b.bonded_group != cg) return false;
        if (actually_switches) b.consumed = true;
        return true;
    }

    // Pre-switch reclaim: un-consume the bond iff the arm_gen still matches (roll back).
    void rollback(const std::string& job, std::uint64_t arm_gen) {
        auto it = bonds_.find(job);
        if (it != bonds_.end() && it->second.arm_gen == arm_gen) it->second.consumed = false;
    }

    void drop(const std::string& job) { bonds_.erase(job); }   // terminal
    [[nodiscard]] const ProgressBond* peek(const std::string& job) const {
        auto it = bonds_.find(job);
        return it == bonds_.end() ? nullptr : &it->second;
    }

private:
    std::unordered_map<std::string, ProgressBond> bonds_;
};

}  // namespace foxburrow
