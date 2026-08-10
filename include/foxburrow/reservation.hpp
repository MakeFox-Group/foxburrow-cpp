// reservation.hpp — the Reservation book (redesign §4.7, §5.2).
//
// A Reservation is the Planner's promise: this stage may allocate up to
// `bytes` (with `contiguous` as its largest single need) on this domain, and
// the sum of all granted promises never exceeds what the domain can actually
// deliver. Invariant I2: no stage runs without a grant, so an admitted stage
// cannot discover mid-run that the room it was promised does not exist —
// which is the entire mid-run OOM class.
//
// The book is deliberately CUDA-free and Ledger-agnostic: the caller feeds it
// a budget (total achievable bytes + largest achievable contiguous run, both
// answered by the Ledger) and the book does admission arithmetic over it.
// That keeps it host-testable (tools/ledger_check.cpp) and lets P2 run it in
// SHADOW against the existing admission stack before it takes authority.
//
// Grant policy: strict priority classes, FIFO within a class, no overtaking
// within a class (a starving grant would re-create the reap-gap disease), but
// a SMALL request may NOT jump a large queued peer of higher priority — the
// large job would starve exactly when the card is busiest. Queued requests
// get grants as releases free budget.
//
// Locking: externally synchronized, same rule as ledger::Ledger.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow::planner {

using Bytes         = std::uint64_t;
using ReservationId = std::uint64_t;   // 0 = invalid

enum class Priority : std::uint8_t {
    Video  = 0,   // atomic multi-stage jobs; scarcest lanes
    Normal = 1,
    Batch  = 2,
};

enum class ResState : std::uint8_t { Queued, Granted, Active };

struct Reservation {
    ReservationId id       = 0;
    std::string   stage;              // op_tag, for diagnostics
    Bytes         bytes    = 0;       // working-set promise
    Bytes         contiguous = 0;     // largest single allocation inside it
    Priority      prio     = Priority::Normal;
    ResState      state    = ResState::Queued;
    std::uint64_t seq      = 0;       // arrival order within the book
};

struct Budget {
    Bytes total      = 0;   // achievable bytes (Ledger: free + evictable-unpinned)
    Bytes contiguous = 0;   // largest achievable single run
};

// The answer to a request.
struct Admission {
    enum class Kind : std::uint8_t {
        Granted,      // reservation is live; the stage may run
        Queued,       // feasible but not now; `ahead` peers hold or precede it
        Infeasible,   // structurally impossible on this domain — reroute
    } kind;
    ReservationId id    = 0;
    std::size_t   ahead = 0;          // queued only: grants + queue positions ahead
    std::string   reason;             // infeasible only: the human answer
};

class ReservationBook {
public:
    // The budget is refreshed by the caller whenever the Ledger's answers
    // change materially (stage end, eviction, load). Grants already made are
    // never revoked by a budget shrink — the bytes are promised — but new
    // grants are checked against the new figures.
    void set_budget(const Budget& b);
    [[nodiscard]] Budget budget() const noexcept { return budget_; }

    // Ask. Structural check first (could this EVER fit an empty domain?),
    // then grant-or-queue against what remains unpromised.
    Admission request(std::string stage, Bytes bytes, Bytes contiguous,
                      Priority prio);

    // The stage started running under its grant.
    bool activate(ReservationId id);
    // The stage finished (or was cancelled); the promise returns to the pool
    // and queued requests are re-examined in order. Returns the ids newly
    // granted by this release so the caller can wake their waiters.
    std::vector<ReservationId> release(ReservationId id);

    [[nodiscard]] Bytes granted_bytes() const noexcept { return granted_; }
    [[nodiscard]] std::size_t queued_depth() const;
    // B6 obligation: a GPU with any outstanding grant must NOT advertise
    // idle — the bot's dispatch clock is `slots.idle`.
    [[nodiscard]] bool any_grant_outstanding() const;
    [[nodiscard]] std::optional<Reservation> find(ReservationId id) const;
    [[nodiscard]] std::vector<Reservation> snapshot() const;

private:
    // Grant every queued reservation that now fits, in class/arrival order,
    // stopping at the first blocked one PER CLASS (no overtaking within a
    // class). Returns newly granted ids.
    std::vector<ReservationId> pump();
    bool fits_now(const Reservation& r) const;

    Budget                    budget_{};
    Bytes                     granted_ = 0;
    std::vector<Reservation>  rows_;      // all live reservations, any state
    ReservationId             next_id_ = 1;
    std::uint64_t             next_seq_ = 1;
};

}  // namespace foxburrow::planner
