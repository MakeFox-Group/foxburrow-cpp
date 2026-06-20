#pragma once

// ws_frames.hpp — the ONE normative WS wire schema for the pull/credit
// scheduler (spec §7.15 / §7.2 / §SA). Pure-data structs + nlohmann JSON
// (de)serialize. The bot mirror is makefoxsrv/cs/BurrowWire.Frames.cs; field
// names MUST match across the two exactly (round-trip parity test gates it).
//
// Doctrine: `protocol_version` rides hello/welcome and mechanically forbids
// coexistence with the old push protocol — a peer on the wrong version is
// refused, never silently downgraded.
//
// Frame directions:
//   burrow -> bot : credit_grant, credit_revoke, priority_credit,
//                   claim_ok | already_claimed | affinity_stale (ClaimResult)
//   bot -> burrow : claim (phase = ACCEPT | CLAIM)
// (Keeper / cutover / progress_regression frames are defined alongside as they
//  are wired; this header is extended additively, never forked.)

#include "foxburrow/epochs.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow {

// Bumped on ANY incompatible wire change. The cutover ships exactly one value;
// a mismatch on hello/welcome is a hard refuse (no coexistence).
inline constexpr int kWireProtocolVersion = 1;

// ---- Epoch JSON glue (ADL) -------------------------------------------------
inline void to_json(nlohmann::json& j, const Epoch& e) {
    j = nlohmann::json{{"gen", e.gen}, {"seq", e.seq}};
}
inline void from_json(const nlohmann::json& j, Epoch& e) {
    j.at("gen").get_to(e.gen);
    j.at("seq").get_to(e.seq);
}

// ---- Sub-structs embedded in grants/claims --------------------------------

// A coarse, advisory hint the bot uses ONLY for routing order (which burrow to
// offer a job to first). `topology_epoch` rides EVERY grant so the bot re-runs
// disjointness when it bumps, not just at welcome.
struct TopologyHint {
    std::uint32_t topology_epoch = 0;
    // Per-capability resident-component coarse fingerprint (logical ids), for
    // affinity ordering. Authoritative residency lives on the burrow.
    std::vector<std::string> resident_logical_ids;
};
inline void to_json(nlohmann::json& j, const TopologyHint& t) {
    j = nlohmann::json{{"topology_epoch", t.topology_epoch},
                       {"resident_logical_ids", t.resident_logical_ids}};
}
inline void from_json(const nlohmann::json& j, TopologyHint& t) {
    j.at("topology_epoch").get_to(t.topology_epoch);
    if (auto it = j.find("resident_logical_ids"); it != j.end())
        it->get_to(t.resident_logical_ids);
}

// What the bot believes is resident when it claims (for the R-AL affinity_stale
// check). `residency_epoch` is the burrow's per-component version the bot
// assumed; if the burrow has since evicted (its version moved on) the claim
// returns affinity_stale, NOT already_claimed.
struct ResidentRef {
    std::string burrow_id;
    std::uint32_t residency_epoch = 0;
};
inline void to_json(nlohmann::json& j, const ResidentRef& r) {
    j = nlohmann::json{{"burrow_id", r.burrow_id},
                       {"residency_epoch", r.residency_epoch}};
}
inline void from_json(const nlohmann::json& j, ResidentRef& r) {
    j.at("burrow_id").get_to(r.burrow_id);
    j.at("residency_epoch").get_to(r.residency_epoch);
}

// ---- burrow -> bot : credit frames ----------------------------------------

// One credit grant: "I can take ~headroom_ms of `capability` work right now."
// outstanding = granted − max(cumulative_revoked_ms) (spec §7.6.3), so revokes
// are idempotent and monotone.
struct CreditGrant {
    std::string burrow_id;
    std::uint64_t grant_epoch = 0;   // restart-monotone, re-seeded above max-seen (§7.1.6)
    std::string capability;          // capability bucket key (e.g. "sdxl", "flux2_hires")
    double headroom_ms = 0.0;        // honest-floor-derived budget for this capability
    TopologyHint topology;
    std::optional<ResidentRef> resident;
};
inline void to_json(nlohmann::json& j, const CreditGrant& g) {
    j = nlohmann::json{{"type", "credit_grant"},
                       {"burrow_id", g.burrow_id},
                       {"grant_epoch", g.grant_epoch},
                       {"capability", g.capability},
                       {"headroom_ms", g.headroom_ms},
                       {"topology", g.topology}};
    if (g.resident) j["resident"] = *g.resident;
}
inline void from_json(const nlohmann::json& j, CreditGrant& g) {
    j.at("burrow_id").get_to(g.burrow_id);
    j.at("grant_epoch").get_to(g.grant_epoch);
    j.at("capability").get_to(g.capability);
    j.at("headroom_ms").get_to(g.headroom_ms);
    if (auto it = j.find("topology"); it != j.end()) it->get_to(g.topology);
    if (auto it = j.find("resident"); it != j.end() && !it->is_null())
        g.resident = it->get<ResidentRef>();
}

// Monotone claw-back of headroom. `cumulative_revoked_ms` is MAX-keyed at the
// bot so a stale retransmit is a no-op and a higher value claws further.
struct CreditRevoke {
    std::string burrow_id;
    std::uint64_t grant_epoch = 0;
    std::string capability;
    double cumulative_revoked_ms = 0.0;
};
inline void to_json(nlohmann::json& j, const CreditRevoke& r) {
    j = nlohmann::json{{"type", "credit_revoke"},
                       {"burrow_id", r.burrow_id},
                       {"grant_epoch", r.grant_epoch},
                       {"capability", r.capability},
                       {"cumulative_revoked_ms", r.cumulative_revoked_ms}};
}
inline void from_json(const nlohmann::json& j, CreditRevoke& r) {
    j.at("burrow_id").get_to(r.burrow_id);
    j.at("grant_epoch").get_to(r.grant_epoch);
    j.at("capability").get_to(r.capability);
    j.at("cumulative_revoked_ms").get_to(r.cumulative_revoked_ms);
}

// A freeze-latch premium grant keyed to ONE job (spec §7.11.2). It BYPASSES the
// Outstanding gate entirely (a premium that cannot start otherwise must not be
// starved by credit==0), so it carries job_id, not a capability budget.
struct PriorityCredit {
    std::string burrow_id;
    std::uint64_t grant_epoch = 0;
    std::uint64_t job_id = 0;
};
inline void to_json(nlohmann::json& j, const PriorityCredit& p) {
    j = nlohmann::json{{"type", "priority_credit"},
                       {"burrow_id", p.burrow_id},
                       {"grant_epoch", p.grant_epoch},
                       {"job_id", p.job_id}};
}
inline void from_json(const nlohmann::json& j, PriorityCredit& p) {
    j.at("burrow_id").get_to(p.burrow_id);
    j.at("grant_epoch").get_to(p.grant_epoch);
    j.at("job_id").get_to(p.job_id);
}

// ---- bot -> burrow : the claim frame --------------------------------------

// ACCEPT = the cheap provisional pin + first-progress; CLAIM = the per-stage
// epoch-CAS for the expensive denoise. They MUST NOT be conflated (spec §7.2.2).
enum class ClaimPhase : std::uint8_t { Accept = 0, Claim = 1 };
inline void to_json(nlohmann::json& j, const ClaimPhase& p) {
    j = (p == ClaimPhase::Accept) ? "accept" : "claim";
}
inline void from_json(const nlohmann::json& j, ClaimPhase& p) {
    p = (j.get<std::string>() == "claim") ? ClaimPhase::Claim : ClaimPhase::Accept;
}

struct ClaimFrame {
    std::uint64_t job_id = 0;
    ClaimPhase phase = ClaimPhase::Accept;
    Epoch attempt_epoch{};   // minted once, immortal across reclaims (§L)
    Epoch lease_epoch{};     // the epoch the CAS guards
    std::uint64_t grant_epoch = 0;  // the credit being consumed
    std::optional<ResidentRef> assumed_resident;  // for the R-AL affinity_stale check
    std::string capability;
};
inline void to_json(nlohmann::json& j, const ClaimFrame& c) {
    j = nlohmann::json{{"type", "claim"},
                       {"job_id", c.job_id},
                       {"phase", c.phase},
                       {"attempt_epoch", c.attempt_epoch},
                       {"lease_epoch", c.lease_epoch},
                       {"grant_epoch", c.grant_epoch},
                       {"capability", c.capability}};
    if (c.assumed_resident) j["assumed_resident"] = *c.assumed_resident;
}
inline void from_json(const nlohmann::json& j, ClaimFrame& c) {
    j.at("job_id").get_to(c.job_id);
    j.at("phase").get_to(c.phase);
    j.at("attempt_epoch").get_to(c.attempt_epoch);
    j.at("lease_epoch").get_to(c.lease_epoch);
    j.at("grant_epoch").get_to(c.grant_epoch);
    j.at("capability").get_to(c.capability);
    if (auto it = j.find("assumed_resident"); it != j.end() && !it->is_null())
        c.assumed_resident = it->get<ResidentRef>();
}

// ---- burrow -> bot : the 3-way claim result (NOT a bool) ------------------
//   Won            : CAS won; ACCEPT issued (phase=ACCEPTED), job moves Accepted.
//   AlreadyClaimed : lost the epoch-CAS (a bot-vs-bot race) -> retry next-best.
//   AffinityStale  : the ONLY burrow->bot decline (R-AL) — assumed-warm copy is
//                    gone; bot re-routes coarse (<=1 reroute), proceeds cold if
//                    nowhere warmer. Rehome-neutral; never blocks.
enum class ClaimOutcome : std::uint8_t { Won = 0, AlreadyClaimed = 1, AffinityStale = 2 };
inline void to_json(nlohmann::json& j, const ClaimOutcome& o) {
    switch (o) {
        case ClaimOutcome::Won:            j = "claim_ok"; break;
        case ClaimOutcome::AlreadyClaimed: j = "already_claimed"; break;
        case ClaimOutcome::AffinityStale:  j = "affinity_stale"; break;
    }
}
inline void from_json(const nlohmann::json& j, ClaimOutcome& o) {
    const auto s = j.get<std::string>();
    if (s == "already_claimed")     o = ClaimOutcome::AlreadyClaimed;
    else if (s == "affinity_stale") o = ClaimOutcome::AffinityStale;
    else                            o = ClaimOutcome::Won;
}

struct ClaimResult {
    std::uint64_t job_id = 0;
    ClaimOutcome outcome = ClaimOutcome::Won;
    Epoch attempt_epoch{};                 // echoed on Won
    std::optional<ResidentRef> fresh_resident;  // present on AffinityStale (where it really is now)
};
inline void to_json(nlohmann::json& j, const ClaimResult& r) {
    j = nlohmann::json{{"type", r.outcome == ClaimOutcome::Won ? "claim_ok"
                               : r.outcome == ClaimOutcome::AlreadyClaimed ? "already_claimed"
                               : "affinity_stale"},
                       {"job_id", r.job_id},
                       {"outcome", r.outcome},
                       {"attempt_epoch", r.attempt_epoch}};
    if (r.fresh_resident) j["fresh_resident"] = *r.fresh_resident;
}
inline void from_json(const nlohmann::json& j, ClaimResult& r) {
    j.at("job_id").get_to(r.job_id);
    j.at("outcome").get_to(r.outcome);
    if (auto it = j.find("attempt_epoch"); it != j.end()) it->get_to(r.attempt_epoch);
    if (auto it = j.find("fresh_resident"); it != j.end() && !it->is_null())
        r.fresh_resident = it->get<ResidentRef>();
}

}  // namespace foxburrow
