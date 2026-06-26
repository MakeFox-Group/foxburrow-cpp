#pragma once

// accept_gate.hpp — the ACCEPT/CLAIM split (spec §7.2.2). A claim_ok answers the
// cheap ACCEPT (provisional pin + first-progress through the Head stages); the
// EXPENSIVE denoise is committed by a SEPARATE per-stage CLAIM CAS later. This
// prevents committing the denoise on a job whose provisional pin loses a race —
// the bot treats claim_ok as phase=ACCEPTED, and the denoise CLAIM is its own
// CAS that can still decline without having wasted the denoise.

#include "foxburrow/epochs.hpp"

#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// fwd-decl: DagAcceptGate uses Stage only by ref/ptr, so we avoid pulling
// stage.hpp -> stage_bus.hpp -> torch into broker.hpp (every broker.hpp includer).
class Stage;

enum class GatePhase { Unaccepted, Accepted, Claimed, Done };

class AcceptGate {
public:
    // §7.2.2 ACCEPT: cheap provisional pin. A strictly-greater attempt_epoch
    // supersedes; a stale/equal one on an already-accepted job is refused.
    // Keyed on the FULL job_id string — NOT a hash<string> of it — so two
    // distinct job_ids that hash-collide can never be conflated into one gate
    // entry (a collision would wrongly dedupe/fence the other job).
    bool accept(const std::string& job, Epoch attempt_epoch) {
        std::lock_guard<std::mutex> lk(mu_);
        auto& s = states_[job];
        if (s.phase != GatePhase::Unaccepted && !(attempt_epoch > s.attempt_epoch))
            return false;
        s.attempt_epoch = attempt_epoch;
        s.phase = GatePhase::Accepted;
        return true;
    }

    // §7.2.2 CLAIM: the per-stage CAS gating the expensive denoise. The job MUST
    // be Accepted; the claim_epoch must not be stale relative to the accept.
    bool claim_denoise(const std::string& job, Epoch claim_epoch) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = states_.find(job);
        if (it == states_.end()) return false;
        if (it->second.phase == GatePhase::Claimed) return true;    // already ours (idempotent)
        if (it->second.phase != GatePhase::Accepted) return false;
        if (claim_epoch < it->second.attempt_epoch) return false;   // stale CLAIM
        it->second.phase = GatePhase::Claimed;
        it->second.claim_epoch = claim_epoch;
        return true;
    }

    // §7.2.2 CLAIM (single-burrow self-epoch): claim an ACCEPTED pull job's denoise
    // with the epoch it was accepted under. Idempotent across a job's multiple
    // denoise stages (base + hires both CLAIM the one job). A job NOT in the gate
    // is an INTERNAL job (pre-warm, REST submit) not subject to the pull ACCEPT/
    // CLAIM protocol → passes. Declines only a pull job that is Done (already
    // finished) — i.e. a superseded/stale denoise that must not re-run.
    bool claim_denoise(const std::string& job) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = states_.find(job);
        if (it == states_.end()) return true;                       // internal job — not gated
        if (it->second.phase == GatePhase::Claimed) return true;    // already ours (idempotent)
        if (it->second.phase == GatePhase::Done) return false;      // finished — never re-run
        it->second.phase = GatePhase::Claimed;                      // ACCEPTED → CLAIMED
        it->second.claim_epoch = it->second.attempt_epoch;
        return true;
    }

    [[nodiscard]] GatePhase phase(const std::string& job) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = states_.find(job);
        return it == states_.end() ? GatePhase::Unaccepted : it->second.phase;
    }
    [[nodiscard]] bool is_accepted(const std::string& job) const { return phase(job) == GatePhase::Accepted; }
    [[nodiscard]] bool is_claimed(const std::string& job) const { return phase(job) == GatePhase::Claimed; }

    void finish(const std::string& job) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = states_.find(job);
        if (it != states_.end()) it->second.phase = GatePhase::Done;
    }
    void release(const std::string& job) {
        std::lock_guard<std::mutex> lk(mu_);
        states_.erase(job);
    }
    [[nodiscard]] std::size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return states_.size();
    }

private:
    struct St { Epoch attempt_epoch{}; GatePhase phase = GatePhase::Unaccepted; Epoch claim_epoch{}; };
    mutable std::mutex mu_;
    std::unordered_map<std::string, St> states_;
};


// ===========================================================================
// §S.2.2 / §7.2.2 / §7.7.2 stage-pool-exec ACCEPT — the WHOLE-DAG feasibility gate
// (DISTINCT from the broker's epoch-CAS AcceptGate above). Runs the feasibility
// predicate at demotion level D over ALL stages of a job and, on pass, pins the
// whole DAG to ONE home GPU (§S.2.1 latent-locality) + installs a soft (revocable)
// reservation; the driver then local-staples + launches the head stage so first-
// visible progress exists BEFORE the job is reported ACCEPTED. Feasibility is a hard
// PREDICATE here, never a value() term. The FeasibilityPredicate is the sibling
// extraction (card_fits + gpu_op_allowed + fit-after-eviction-at-D from scheduler.cpp),
// INJECTED so this compiles against a stub until that sibling lands.
// ===========================================================================
struct FeasibilityPredicate {
    virtual ~FeasibilityPredicate() = default;
    // capability + quarantine + lease + byte-fit-after-eviction at demotion level D.
    virtual bool stage_feasible_at_D(const Stage& s, int gpu_index, int demotion_D) const = 0;
};

struct AcceptDecision {
    bool             accepted = false;
    int              home_gpu = -1;
    std::vector<int> per_stage_gpu;
    std::string      reject_cause;   // cold_infeasible / fleet_infeasible / no_stages
};

// §S.2.1 latent-locality provisional pin: the whole DAG -> one home GPU; soft (revocable)
// at ACCEPT, firmed to HARD at CLAIM (§7.2.2/§7.6.3 soft tenants are evict-eligible, firmed
// CLAIMed denoise is hard-excluded). VRAMReservation handles are filled by the sibling
// VRAMRegistry soft-mode integration; held here so firm/release are honored.
struct ProvisionalPin {
    std::string job;
    int   home_gpu = -1;
    bool  firmed   = false;
    void firm_for_claim() { firmed = true; }
    void release()        { home_gpu = -1; }
    [[nodiscard]] bool valid() const { return home_gpu >= 0; }
};

class DagAcceptGate {
public:
    DagAcceptGate(const FeasibilityPredicate& pred, int num_gpus,
                  std::function<std::vector<std::shared_ptr<Stage>>(const std::string&)> stages_of,
                  std::function<std::size_t(int)> gpu_load = [](int){ return std::size_t{0}; })
        : pred_(&pred), num_gpus_(num_gpus),
          stages_of_(std::move(stages_of)), gpu_load_(std::move(gpu_load)) {}

    // ACCEPT: whole-DAG feasibility at level D over ALL stages on ONE home GPU.
    AcceptDecision try_accept(const std::string& job, int demotion_D) {
        AcceptDecision d;
        int home = -1; std::vector<int> per; std::string cause;
        if (whole_dag_feasible_at_D(job, demotion_D, home, per, cause)) {
            d.accepted = true; d.home_gpu = home; d.per_stage_gpu = std::move(per);
        } else {
            d.reject_cause = std::move(cause);
        }
        return d;
    }

    ProvisionalPin install_pin(const std::string& job, int home_gpu) {
        ProvisionalPin pin; pin.job = job; pin.home_gpu = home_gpu; pin.firmed = false;
        return pin;   // soft VRAM reservation wired via the VRAMRegistry soft-mode sibling
    }

private:
    // §S.2.2: ONE home GPU on which EVERY stage of the DAG is feasible-at-D (latent-locality:
    // no cross-host/cross-GPU DAG split). cold_infeasible below the forcing band, fleet_infeasible at D>=3.
    bool whole_dag_feasible_at_D(const std::string& job, int D, int& home_out,
                                 std::vector<int>& per_out, std::string& cause) {
        auto stages = stages_of_(job);
        if (stages.empty()) { cause = "no_stages"; return false; }
        int best = -1; std::size_t best_load = static_cast<std::size_t>(-1);
        for (int g = 0; g < num_gpus_; ++g) {
            bool all = true;
            for (const auto& s : stages)
                if (!s || !pred_->stage_feasible_at_D(*s, g, D)) { all = false; break; }
            if (!all) continue;
            const std::size_t load = gpu_load_(g);   // §S.2.1 among feasible homes, pick least-loaded
            if (load < best_load) { best_load = load; best = g; }
        }
        if (best >= 0) { home_out = best; per_out.assign(stages.size(), best); return true; }
        cause = (D >= 3) ? "fleet_infeasible" : "cold_infeasible";
        return false;
    }

    const FeasibilityPredicate* pred_;
    int num_gpus_;
    std::function<std::vector<std::shared_ptr<Stage>>(const std::string&)> stages_of_;
    std::function<std::size_t(int)> gpu_load_;
};

}  // namespace foxburrow
