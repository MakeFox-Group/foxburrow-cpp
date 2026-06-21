#pragma once
// frozen_card.hpp — design [cutover-automaton] the ONE frozen(card) word + daemon-side mirror (§L.16).
//
// One per-card word frozen(card) ∈ {none, until(witness,deadline)}. The BOT (FrozenCardLedger.cs) is the
// sole DURABLE writer; this is the daemon-side MIRROR + witness emitter that enforces local placement-
// suppression: a card in until(·,·) MUST NOT be seized by a NEW competing admission, but the bound_claim
// the card is frozen FOR is allowed to start on it (L.16.1.2). Three disjoint sequential segments per card
// (L.16.4): Latched -> GraceSuspendedCutoverGenesis -> FlatGrace -> None. Per-GPU release is MANDATORY
// (TP-23): a multi-card burrow releases EACH card the instant ITS OWN witness fires, never per-burrow.
//
// This module is ADDITIVE + dormant until the cutover-automaton wiring lands; it never gates the live
// pull path on its own.

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

enum class FrozenWitness : std::uint8_t { BatchStepSetBoundary, PreWarmEventsComplete, ReClaimingWatermark };
enum class FrozenSegment : std::uint8_t { None, Latched, GraceSuspendedCutoverGenesis, FlatGrace };
enum class FrozenTrigger : std::uint8_t { PremiumCannotStart, GenesisPreWarmPending };

struct FrozenCard {
    std::string                           gpu_uuid;
    FrozenSegment                         seg     = FrozenSegment::None;
    FrozenWitness                         witness = FrozenWitness::BatchStepSetBoundary;
    std::chrono::steady_clock::time_point deadline{};
    std::optional<std::uint64_t>          bound_claim;          // the JobId this card is frozen FOR
    std::optional<std::uint64_t>          bound_attempt_epoch;
};

// Daemon mirror; the bot pushes segment transitions, the daemon emits witnesses + enforces suppression.
// INVARIANT: at most one until(·,·) per card; advance is strictly forward (L.16.4.6 disjointness).
class FrozenCardTable {
public:
    void enter(const std::string& gpu_uuid, FrozenTrigger /*trigger*/, std::uint64_t claim,
               std::uint64_t attempt_epoch, FrozenWitness w,
               std::chrono::steady_clock::time_point deadline) {
        std::unique_lock lk(mu_);
        FrozenCard& c = by_uuid_[gpu_uuid];
        // audit: don't rewind a card already frozen mid-segment for a DIFFERENT claim
        // (forward-only invariant). Re-enter is allowed only as a refresh of the same claim.
        if (c.seg != FrozenSegment::None && c.bound_claim.has_value() && c.bound_claim.value() != claim)
            return;
        c.gpu_uuid            = gpu_uuid;
        c.seg                 = FrozenSegment::Latched;          // segment 1 (L.16.4)
        c.witness             = w;
        c.deadline            = deadline;
        c.bound_claim         = claim;
        c.bound_attempt_epoch = attempt_epoch;
    }

    void advance(const std::string& gpu_uuid, FrozenSegment to, FrozenWitness w,
                 std::chrono::steady_clock::time_point deadline) {
        std::unique_lock lk(mu_);
        auto it = by_uuid_.find(gpu_uuid);
        if (it == by_uuid_.end()) return;
        if (static_cast<std::uint8_t>(to) <= static_cast<std::uint8_t>(it->second.seg)
            && to != FrozenSegment::None) return;               // strictly forward only
        it->second.seg      = to;
        it->second.witness  = w;
        it->second.deadline = deadline;
        if (to == FrozenSegment::None) by_uuid_.erase(it);
    }

    void release(const std::string& gpu_uuid) {
        std::unique_lock lk(mu_);
        by_uuid_.erase(gpu_uuid);
    }

    // Placement-suppression query: a frozen card is excluded from NEW competing admission (L.16.1.2).
    bool is_frozen(const std::string& gpu_uuid) const {
        std::shared_lock lk(mu_);
        auto it = by_uuid_.find(gpu_uuid);
        return it != by_uuid_.end() && it->second.seg != FrozenSegment::None;
    }

    // The bound_claim the card is frozen FOR is still allowed to start on it.
    bool allows_claim(const std::string& gpu_uuid, std::uint64_t claim) const {
        std::shared_lock lk(mu_);
        auto it = by_uuid_.find(gpu_uuid);
        if (it == by_uuid_.end() || it->second.seg == FrozenSegment::None) return true;
        return it->second.bound_claim.has_value() && it->second.bound_claim.value() == claim;
    }

    std::optional<FrozenCard> get(const std::string& gpu_uuid) const {
        std::shared_lock lk(mu_);
        auto it = by_uuid_.find(gpu_uuid);
        if (it == by_uuid_.end()) return std::nullopt;
        return it->second;
    }

    // TP-23 per-GPU release: a witness fires for ONE card; that card releases to real work the instant
    // ITS OWN witness fires (never waits on sibling cards). Returns the cards released.
    std::vector<std::string> on_witness(FrozenWitness w, const std::string& gpu_uuid,
                                        std::uint64_t /*claim*/, std::uint64_t /*attempt_epoch*/) {
        std::unique_lock lk(mu_);
        std::vector<std::string> released;
        auto it = by_uuid_.find(gpu_uuid);
        if (it != by_uuid_.end() && it->second.seg != FrozenSegment::None && it->second.witness == w) {
            by_uuid_.erase(it);
            released.push_back(gpu_uuid);
        }
        return released;
    }

    // Deadline sweep (driven off the surviving tick): cards whose until(·,deadline) elapsed release.
    std::vector<std::string> sweep_deadlines(std::chrono::steady_clock::time_point now) {
        std::unique_lock lk(mu_);
        std::vector<std::string> released;
        for (auto it = by_uuid_.begin(); it != by_uuid_.end();) {
            if (it->second.seg != FrozenSegment::None && now >= it->second.deadline) {
                released.push_back(it->first);
                it = by_uuid_.erase(it);
            } else {
                ++it;
            }
        }
        return released;
    }

private:
    mutable std::shared_mutex                    mu_;
    std::unordered_map<std::string, FrozenCard>  by_uuid_;
};

}  // namespace foxburrow
