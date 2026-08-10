// reservation.cpp — ReservationBook. See the header for the contract.

#include "foxburrow/reservation.hpp"

#include <algorithm>

namespace foxburrow::planner {

void ReservationBook::set_budget(const Budget& b) { budget_ = b; }

bool ReservationBook::fits_now(const Reservation& r) const {
    if (granted_ + r.bytes > budget_.total) return false;
    // Contiguity is checked against the budget's largest run, not against a
    // per-grant subdivision: the Ledger answers the real question at alloc
    // time, and the book's job is to never promise past the ceiling.
    return r.contiguous <= budget_.contiguous;
}

Admission ReservationBook::request(std::string stage, Bytes bytes,
                                   Bytes contiguous, Priority prio) {
    Admission out{};
    // STRUCTURAL first: a request beyond the whole budget can never be
    // served here regardless of what releases — that is the reroute answer
    // (wont_fit_forever), and it must never sit in the queue aging.
    if (bytes > budget_.total || contiguous > budget_.contiguous) {
        out.kind   = Admission::Kind::Infeasible;
        out.reason = "needs " + std::to_string(bytes >> 20) + " MiB ("
                     + std::to_string(contiguous >> 20) + " MiB contiguous) but "
                     "this domain tops out at " + std::to_string(budget_.total >> 20)
                     + " MiB (" + std::to_string(budget_.contiguous >> 20)
                     + " MiB contiguous)";
        return out;
    }

    Reservation r;
    r.id         = next_id_++;
    r.stage      = std::move(stage);
    r.bytes      = bytes;
    r.contiguous = contiguous;
    r.prio       = prio;
    r.seq        = next_seq_++;

    // No overtaking within a class: if a same-or-higher-priority peer is
    // already queued, this request queues behind it even when it would fit —
    // granting around it starves the big job exactly when the card is
    // busiest (the baseline's defer→fail→re-admit death, job 31124112).
    bool blocked_by_peer = false;
    for (const auto& q : rows_) {
        if (q.state == ResState::Queued &&
            static_cast<int>(q.prio) <= static_cast<int>(r.prio)) {
            blocked_by_peer = true;
            break;
        }
    }

    if (!blocked_by_peer && fits_now(r)) {
        r.state = ResState::Granted;
        granted_ += r.bytes;
        out.kind = Admission::Kind::Granted;
    } else {
        r.state = ResState::Queued;
        out.kind = Admission::Kind::Queued;
        for (const auto& q : rows_) {
            if (q.state == ResState::Queued &&
                static_cast<int>(q.prio) <= static_cast<int>(r.prio)) ++out.ahead;
            if (q.state != ResState::Queued) ++out.ahead;   // grants ahead too
        }
    }
    out.id = r.id;
    rows_.push_back(std::move(r));
    return out;
}

bool ReservationBook::activate(ReservationId id) {
    for (auto& r : rows_) {
        if (r.id != id) continue;
        if (r.state != ResState::Granted) return false;
        r.state = ResState::Active;
        return true;
    }
    return false;
}

std::vector<ReservationId> ReservationBook::release(ReservationId id) {
    bool released = false;
    for (std::size_t i = 0; i < rows_.size(); ++i) {
        if (rows_[i].id != id) continue;
        if (rows_[i].state != ResState::Queued) {
            granted_ -= std::min(granted_, rows_[i].bytes);
        }
        rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(i));
        released = true;
        break;
    }
    if (!released) return {};
    return pump();
}

std::vector<ReservationId> ReservationBook::pump() {
    std::vector<ReservationId> woke;
    // Class by class, arrival order within, stop at the first blocked entry
    // of each class — later same-class entries must not overtake it.
    for (int p = 0; p <= static_cast<int>(Priority::Batch); ++p) {
        // Arrival-ordered queued entries of this class. rows_ preserves
        // insertion order, so a single pass suffices.
        for (auto& r : rows_) {
            if (r.state != ResState::Queued ||
                static_cast<int>(r.prio) != p) continue;
            if (!fits_now(r)) break;   // head of THIS class blocks its class
            r.state = ResState::Granted;
            granted_ += r.bytes;
            woke.push_back(r.id);
        }
    }
    return woke;
}

std::size_t ReservationBook::queued_depth() const {
    std::size_t n = 0;
    for (const auto& r : rows_) if (r.state == ResState::Queued) ++n;
    return n;
}

bool ReservationBook::any_grant_outstanding() const {
    for (const auto& r : rows_) if (r.state != ResState::Queued) return true;
    return false;
}

std::optional<Reservation> ReservationBook::find(ReservationId id) const {
    for (const auto& r : rows_) if (r.id == id) return r;
    return std::nullopt;
}

std::vector<Reservation> ReservationBook::snapshot() const { return rows_; }

}  // namespace foxburrow::planner
