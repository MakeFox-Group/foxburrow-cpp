#pragma once

// broker.hpp — the daemon-side BROKER: the single composition that owns the
// per-switch bandwidth ledgers + the fleet keeper-lease + retention heat + the
// per-model speculation governors + the ACCEPT/CLAIM gate, and exposes the
// scheduler decision surface built from the spec modules:
//   • admit()    — feasibility lattice (§7.8) + AOC three-caps (§7.7)
//   • place()    — value() argmax over feasible candidates (§7.10.3)
//   • prewarm()  — ε-floor speculation governor (§7.10)
//   • keeper     — at-most-one warm-copy custody (§7.9)
// The broker takes already-extracted plain inputs (GPU residency / free VRAM /
// topology are read by the integration layer in scheduler/http_server and fed
// in), so the decision logic stays decoupled + unit-testable.

#include "foxburrow/aoc.hpp"
#include "foxburrow/bandwidth_ledger.hpp"
#include "foxburrow/feasibility.hpp"
#include "foxburrow/keeper_lease.hpp"
#include "foxburrow/micro_batch.hpp"
#include "foxburrow/retention_heat.hpp"
#include "foxburrow/speculation.hpp"
#include <optional>
#include "foxburrow/urgency.hpp"
#include "foxburrow/value_scorer.hpp"

#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

struct BrokerConfig {
    UrgencyParams urgency;
    ValueCoeffs   value_coeffs;          // §7.2.2/§7.13 code_design value() coefficients (operator-tunable)
    UrgencyClassConsts urgency_premium = UrgencyClassConsts::premium();   // §U.7 coupled quad
    UrgencyClassConsts urgency_free    = UrgencyClassConsts::free();
    double seed_bpms = 5'700.0 / 1000.0 * 1e6;  // ~5.7 GB/s Gen3 ceiling in bytes/ms (placeholder seed)
    double eps_min = 0.001;
    bool speculation_enabled = true;    // §7.13.4 default ON
    bool keeper_enabled = true;
    int keeper_top_n = 4;
    int prewarm_top_n = 8;   // pre-warm considers a BROADER warm band than the keeper
                             // (the keeper top-N are already resident; pre-warm
                             // bridges the next-hottest not-resident models on idle).
};

// The result of an admission decision: feasible+admissible or the reason it failed.
struct AdmitDecision {
    bool admit = false;
    FeasLevel feas = FeasLevel::Feasible;
    AocVerdict aoc{};
    bool spill = false;
};

class Broker {
public:
    explicit Broker(BrokerConfig cfg = {}) : cfg_(cfg) {}

    // §7.8 + §7.7: the full admission gate — feasibility lattice THEN AOC caps.
    AdmitDecision admit(const FeasInputs& feas, const AocInputs& aoc) {
        std::lock_guard<std::mutex> lk(mu_);
        AdmitDecision d;
        d.feas = feasibility_lattice(feas);
        if (d.feas != FeasLevel::Feasible) { d.admit = false; return d; }
        d.aoc = aoc_admit(aoc);
        d.spill = d.aoc.spill;
        d.admit = d.aoc.admissible;
        return d;
    }

    // §7.10.3: value() argmax over the feasible candidate GPUs.
    ValuePick place(const std::vector<ValueCandidate>& candidates, bool forced) {
        return argmax_value(candidates, forced);
    }

    // §U code_design UrgencyModel: per-tier coupled-quad two-phase urgency from the job's
    // wait. tier defaults to Premium until the bot threads it on the claim frame (in-memory,
    // no DB). Behaviour matches the old compat path (premium forces at the 30s start budget).
    // The forcing budget in effect for a job of `tier`: the bot's own figure when it sent one, else this
    // daemon's budget for the tier. The one selection urgency() makes, for every reader of the figure.
    double budget_ms(ServiceTier tier, std::optional<double> budget_override_ms = std::nullopt) const {
        if (budget_override_ms && *budget_override_ms > 0.0) return *budget_override_ms;
        return (tier == ServiceTier::Free ? cfg_.urgency_free : cfg_.urgency_premium).budget;
    }
    Urgency urgency(double wait_ms, ServiceTier tier = ServiceTier::Premium,
                    std::optional<double> budget_override_ms = std::nullopt) const {
        // A per-job budget (bot-supplied urgency_budget_ms) overrides this daemon's INI budget for
        // that tier only, re-deriving k_age so the ramp still lands exactly on the new deadline.
        // Absent -> the configured per-tier consts, i.e. unchanged legacy behaviour.
        UrgencyClassConsts prem = cfg_.urgency_premium, freec = cfg_.urgency_free;
        if (budget_override_ms && *budget_override_ms > 0.0) {
            if (tier == ServiceTier::Free) { freec.budget = *budget_override_ms; freec = UrgencyClassConsts::derive(freec); }
            else                           { prem.budget  = *budget_override_ms; prem  = UrgencyClassConsts::derive(prem); }
        }
        const UrgencyModel m(prem, freec);          // code_design premium/free coupled-quad consts
        UrgencyInput in;
        in.t_admit_ms = 0.0;
        in.t_tick_ms = wait_ms;               // wait_ms = age (t_tick − t_admit)
        in.tier = tier;
        in.phase = Lifecycle::PreStart;
        in.cutover_warmup_ms = 0.0;           // steady-state placement: no cutover ramp
        Urgency u;
        u.force = m.forced(in);
        u.bonus_ms = m.urgency_ms(in);
        u.phase = u.force ? UrgencyPhase::Forcing
                : (wait_ms > 0.0 ? UrgencyPhase::Rising : UrgencyPhase::Slop);
        return u;
    }

    // Record a real model use (drives heat + keeper top-N).
    void on_model_use(const std::string& logical_id, double now_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        heat_.on_use(logical_id, now_ms);
        // §7.6.5 promote-on-touch: a real use of a recently-prewarmed model credits
        // its governor (the prewarm saved a cold load) — the ski-rental payoff.
        if (prewarmed_.erase(logical_id) > 0) gov_[logical_id].on_touch(2000.0);
    }
    // Record a real use of a LoRA-baked model under its baked label ("stem#bake=..."), once per
    // job: a job's base and hires passes are one use. The claim records only the bare checkpoint
    // (the bake's label exists once its LoRAs resolve), so without this every baked UNet read as
    // heat 0 to placement and eviction (maltose 2026-10-28: one bake evicted 149 times at ~0.07).
    // True when this is the job's first use of the label.
    bool on_bake_use(const std::string& job_id, const std::string& baked_label, double now_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        auto key = job_id + '\n' + baked_label;
        if (!bake_uses_.insert(key).second) return false;
        bake_use_order_.push_back(std::move(key));
        // Bounded: a job's passes are placed within seconds of each other, so only recent jobs matter.
        while (bake_use_order_.size() > kBakeUsesKept) {
            bake_uses_.erase(bake_use_order_.front());
            bake_use_order_.pop_front();
        }
        heat_.on_use(baked_label, now_ms);
        if (prewarmed_.erase(baked_label) > 0) gov_[baked_label].on_touch(2000.0);
        // Every LoRA stack is its own label, so unlike the bounded set of checkpoints they would
        // accumulate in the heat table forever, and keepers sort that whole table on every
        // placement. A bake whose heat has decayed away is forgotten.
        bake_labels_.insert(baked_label);
        for (auto it = bake_labels_.begin(); it != bake_labels_.end();) {
            // (A live prewarm keeps its record: forgetting it would clear its speculative flag
            // and its governor's history while it may still be loaded.)
            if (heat_.heat(*it, now_ms) >= kBakeHeatForgotten || prewarmed_.count(*it)) { ++it; continue; }
            heat_.forget(*it);
            gov_.erase(*it);
            it = bake_labels_.erase(it);
        }
        return true;
    }
    double heat_bias_ms(const std::string& logical_id, double now_ms, bool forced) {
        std::lock_guard<std::mutex> lk(mu_);
        return heat_.heat_bias_ms(logical_id, now_ms, forced);
    }

    // Debug: the current heat top-N as a comma-joined string.
    std::string heat_top_debug(double now_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string s;
        for (const auto& m : heat_.top_n(cfg_.prewarm_top_n, now_ms)) {
            if (!s.empty()) s += ",";
            s += m;
        }
        return s;
    }

    // §7.10: should we speculatively prewarm M now?
    bool should_prewarm(const std::string& logical_id, std::uint64_t bytes_M,
                        double raw_low_bpms, double idle_bridge_horizon_ms,
                        double predicted_payoff_ms, double worst_case_abort_ms) {
        if (!cfg_.speculation_enabled) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const auto adm = spec_epsilon(bytes_M, raw_low_bpms, idle_bridge_horizon_ms, cfg_.eps_min);
        return gov_[logical_id].should_prewarm(adm, predicted_payoff_ms, worst_case_abort_ms);
    }

    // §7.10 pre-warm decision: pick the hottest hot model NOT already resident on
    // an idle GPU and decide whether to speculatively pre-warm it (ε-floor +
    // ski-rental governor, under the lock). Returns the model id to pre-warm, or
    // "" if none qualifies. The caller drives the actual speculative load.
    std::string prewarm_decision(double now_ms,
                                 const std::unordered_set<std::string>& resident_here,
                                 std::uint64_t bytes_estimate,
                                 double raw_low_bpms,
                                 double idle_horizon_ms) {
        if (!cfg_.speculation_enabled) return {};
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& m : heat_.top_n(cfg_.prewarm_top_n, now_ms)) {
            if (resident_here.count(m)) continue;          // already warm here
            const auto adm = spec_epsilon(bytes_estimate, raw_low_bpms, idle_horizon_ms, cfg_.eps_min);
            if (gov_[m].should_prewarm(adm, /*predicted_payoff*/idle_horizon_ms,
                                       /*worst_case_abort*/idle_horizon_ms * 0.5))
                return m;
        }
        return {};
    }

    // §7.10.2: a speculative pre-warm actually launched — PRE-DEBIT the worst-case
    // abort on the model's governor. A later real use (on_model_use) credits the
    // realized payoff via on_touch; sustained un-touched prewarms self-disable.
    void on_prewarm_started(const std::string& logical_id, double worst_case_abort_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        gov_[logical_id].on_prewarm_start(worst_case_abort_ms);
        prewarmed_.insert(logical_id);
    }

    // §7.9: keep the top-N hot models' keeper-lease elected on their custody GPU.
    void reconcile_keepers(double now_ms, const std::unordered_map<std::string, std::pair<int, std::uint64_t>>& warm_copies) {
        if (!cfg_.keeper_enabled) return;
        std::lock_guard<std::mutex> lk(mu_);
        // Clear + re-elect the top-N hot models that still have a warm copy, so
        // custody follows current residency and a model that cooled off or lost
        // its warm copy stops being protected. (Single-threaded under mu_, so the
        // brief clear→elect is never observed mid-reconcile.)
        keeper_.clear();
        for (const auto& m : heat_.top_n(cfg_.keeper_top_n, now_ms)) {
            auto it = warm_copies.find(m);
            if (it != warm_copies.end()) keeper_.elect(LogicalId{m}, it->second.first, it->second.second);
        }
    }
    bool keeper_protected(const std::string& logical_id, int gpu) {
        std::lock_guard<std::mutex> lk(mu_);
        return keeper_.is_protected(LogicalId{logical_id}, gpu);
    }

    // §S.1.13: is this resident a still-untouched speculative pre-warm? Such
    // residents are the FIRST reclaimed (pre-exposure spec tier). A real use
    // (on_model_use) clears the flag, promoting it to a real resident.
    bool is_speculative(const std::string& logical_id) {
        std::lock_guard<std::mutex> lk(mu_);
        return prewarmed_.count(logical_id) > 0;
    }

    // Accessors for the integration layer (under the broker's own locking via the
    // public methods above; raw refs for the per-switch ledgers it must mutate).
    SwitchBandwidthLedger& switch_ledger(int switch_id) {
        std::lock_guard<std::mutex> lk(mu_);
        return ledgers_[switch_id];
    }
    // §7.6.3 the conservative CALIBRATED upstream throughput (bytes/ms) of a switch,
    // read UNDER the broker lock (the ledger is concurrently fed by H2D loads on
    // other threads — never hand its ref out and read raw_low() unsynchronised).
    // Seeded from cfg_.seed_bpms until the switch has enough clean samples.
    double switch_raw_low(int switch_id) {
        std::lock_guard<std::mutex> lk(mu_);
        return ledgers_[switch_id].raw_low(cfg_.seed_bpms);
    }
    // §7.6.4 feed one realized-throughput sample UNDER the lock, so concurrent feeds
    // (UNet/CLIP/VAE loads on different runner threads) + the locked switch_raw_low
    // reader never race on the sample window.
    void add_switch_sample(int switch_id, double bytes_per_ms, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        ledgers_[switch_id].add_sample(bytes_per_ms, dirty);
    }
    KeeperLeaseTable& keepers() { return keeper_; }
    RetentionHeat& heat() { return heat_; }
    const BrokerConfig& config() const { return cfg_; }

    // SLA force budgets: the accrued-wait (ms) at which a premium/free job forces placement (overriding
    // the burrow's load-optimisation). INI-tunable (scheduler.urgency_*_budget_ms), applied once at
    // startup. derive() re-solves k_age = (forcing_floor − urgency0)/budget so the ramp stays consistent.
    void set_urgency_budgets(double premium_budget_ms, double free_budget_ms) {
        if (premium_budget_ms > 0.0) {
            cfg_.urgency_premium.budget = premium_budget_ms;
            cfg_.urgency_premium = UrgencyClassConsts::derive(cfg_.urgency_premium);
        }
        if (free_budget_ms > 0.0) {
            cfg_.urgency_free.budget = free_budget_ms;
            cfg_.urgency_free = UrgencyClassConsts::derive(cfg_.urgency_free);
        }
    }

private:
    BrokerConfig cfg_;
    std::mutex mu_;
    std::unordered_map<int, SwitchBandwidthLedger> ledgers_;   // per PCIe switch
    KeeperLeaseTable keeper_;
    RetentionHeat heat_;
    std::unordered_map<std::string, SpecGovernor> gov_;        // per logical model
    std::unordered_set<std::string> prewarmed_;                // models with a live un-touched prewarm
    // on_bake_use's once-per-job record ("job\nlabel"), oldest first.
    static constexpr std::size_t kBakeUsesKept = 4096;
    std::unordered_set<std::string> bake_uses_;
    std::deque<std::string> bake_use_order_;
    // Bake labels in heat_, and the heat below which one is forgotten: one use decayed by 2^-20
    // (twenty half-lives, 20 minutes at the default 60 s), far under any warmth that ranks a card.
    static constexpr double kBakeHeatForgotten = 1.0 / (1 << 20);
    std::unordered_set<std::string> bake_labels_;
};

// Process-lifetime daemon broker singleton — the one place the live scheduler,
// claim handler, eviction planner, and idle/pre-warm loop read the spec decision
// surface from.
inline Broker& broker_instance() {
    static Broker b;
    return b;
}

}  // namespace foxburrow
