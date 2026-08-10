// planner_shadow.cpp — P2 shadow admission. The ReservationBook runs the I2
// arithmetic against every live stage reserve and says what it WOULD have
// done; the live path proceeds regardless. Divergences — the book queueing or
// refusing what today's stack admitted — are the measurement that justifies
// (and tunes) the authority switch, exactly as the P1 shadow ledger did for
// allocation arithmetic.
//
// v1 scope: admission verdicts only. Grant lifetimes (hold across the stage,
// release at stage end) land with the lane plumbing; profiles join once the
// reserve site carries geometry. Budget: achievable bytes from the residency
// view; contiguity is approximated by the same figure until the Ledger is
// authoritative (its free_contiguous() is the real answer, shadow-only today).

#include "foxburrow/planner_shadow.hpp"

#include "foxburrow/gpu.hpp"
#include "foxburrow/reservation.hpp"

#include <spdlog/spdlog.h>

#include <atomic>
#include <mutex>

namespace foxburrow {

namespace {

struct DomainShadow {
    std::mutex mu;
    planner::ReservationBook book;
    std::uint64_t observed = 0, would_queue = 0, would_refuse = 0;
};

DomainShadow& shadow_of(int device) {
    static DomainShadow doms[16];
    if (device < 0 || device >= 16) device = 0;
    return doms[device];
}

}  // namespace

std::uint64_t planner_shadow_observe(int device, const char* family,
                                     const char* stage, std::size_t need_bytes,
                                     Gpu& card) {
    DomainShadow& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.observed;

    const std::size_t achievable = card.max_available_bytes();
    s.book.set_budget({achievable, achievable});

    const std::string tag = std::string(family ? family : "?") + "/" +
                            (stage ? stage : "?");
    auto adm = s.book.request(tag, need_bytes, need_bytes,
                              planner::Priority::Normal);
    // The grant (or queue position) is HELD until the stage's TenancyPins
    // release it — real lifetimes are what make the would-queue divergence
    // meaningful when lanes actually contend. Structural refusals mint no
    // reservation, so there is nothing to hold.

    using K = planner::Admission::Kind;
    if (adm.kind == K::Queued) {
        ++s.would_queue;
        if (s.would_queue <= 20 || (s.would_queue & 0xFFu) == 0) {
            spdlog::info("[plan-shadow] dev={} {} need={} MiB: book would QUEUE "
                         "(achievable {} MiB) — live path admitted it "
                         "[{} observed, {} queue, {} refuse]",
                         device, tag, need_bytes >> 20, achievable >> 20,
                         s.observed, s.would_queue, s.would_refuse);
        }
    } else if (adm.kind == K::Infeasible) {
        ++s.would_refuse;
        if (s.would_refuse <= 20 || (s.would_refuse & 0xFFu) == 0) {
            spdlog::warn("[plan-shadow] dev={} {} need={} MiB: book would REFUSE "
                         "structurally ({}) — live path admitted it "
                         "[{} observed, {} queue, {} refuse]",
                         device, tag, need_bytes >> 20, adm.reason,
                         s.observed, s.would_queue, s.would_refuse);
        }
    }
    return adm.id;
}

void planner_shadow_release(int device, std::uint64_t id) {
    if (id == 0) return;
    DomainShadow& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    (void)s.book.release(id);
}

}  // namespace foxburrow
