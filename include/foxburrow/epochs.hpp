#pragma once

// Epoch — the {gen, seq} ordering primitive for the pull/credit scheduler.
//
// `gen` bumps on every bot boot AND every lost-write recovery; `seq` advances
// per claim / reclaim within a gen. Epochs compare LEXICOGRAPHICALLY (gen
// dominates, then seq), and a CAS that guards an epoch guards the WHOLE pair
// (spec §SA.1.2).
//
// AUTHORITY: the bot (makefoxsrv) is the sole authoritative epoch minter and
// terminal authority. This daemon-side copy mirrors ONLY the two reserved
// sentinels (GENESIS_EPOCH, CommittedEpochFloor) for the burrow-local epoch
// fence that prevents the same denoise running twice across a reclaim. It must
// NEVER hold the rehome cap or any other bot-only terminal-authority state.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <compare>

namespace foxburrow {

struct Epoch {
    std::uint32_t gen = 0;
    std::uint32_t seq = 0;

    // Lexicographic order: gen first, then seq (defaulted three-way compares
    // members in declaration order, which is exactly this).
    friend constexpr std::strong_ordering operator<=>(const Epoch&,
                                                       const Epoch&) = default;
    friend constexpr bool operator==(const Epoch&, const Epoch&) = default;

    // The immediate successor within the same gen — what a reclaim mints so the
    // re-floated attempt is strictly greater than the one it supersedes.
    [[nodiscard]] constexpr Epoch succ() const noexcept {
        return Epoch{gen, seq + 1};
    }
};

// An epoch as every frame names it: {"gen", "seq"} (attempt_epoch).
inline void to_json(nlohmann::json& j, const Epoch& e) { j = nlohmann::json{{"gen", e.gen}, {"seq", e.seq}}; }

// Reserved monotone floor stamped on every push-era job at the big-bang cutover
// (genesis). Chosen as the smallest *real* epoch so the first post-genesis
// reclaim (succ()) yields a strictly greater epoch.
inline constexpr Epoch GENESIS_EPOCH{1u, 0u};

// Initial value of a job's committed/durable epoch: strictly below
// GENESIS_EPOCH so the first real commit strictly advances it. No real epoch is
// ever this low (real epochs are >= GENESIS_EPOCH), so a default-constructed /
// never-committed slot is unambiguously "below everything".
inline constexpr Epoch CommittedEpochFloor{0u, 0u};

static_assert(CommittedEpochFloor < GENESIS_EPOCH,
              "committed-epoch floor must be strictly below genesis");
static_assert(GENESIS_EPOCH < GENESIS_EPOCH.succ(),
              "a reclaim of a genesis job must yield a strictly greater epoch");

}  // namespace foxburrow
