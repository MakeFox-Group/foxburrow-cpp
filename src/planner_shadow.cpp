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
#include "foxburrow/profile_store.hpp"
#include "foxburrow/reservation.hpp"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <algorithm>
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

// The profile store, reloaded from the journal on a slow cadence so the
// shadow reserves against the newest measurements without re-reading the
// directory on every stage. Guarded by its own mutex.
struct ProfileCache {
    std::mutex mu;
    planner::ProfileStore store;
    std::chrono::steady_clock::time_point loaded{};
    bool ever = false;
};
ProfileCache& profiles() {
    static ProfileCache pc;
    return pc;
}

// Measured working set for (family, stage): the p95 live-peak the profiler
// has actually recorded, worst geometry. 0 when nothing is known yet — the
// caller then falls back to the declared figure.
std::size_t profiled_working_set(const char* family, const char* stage,
                                 std::size_t pixels) {
    ProfileCache& pc = profiles();
    std::lock_guard<std::mutex> lk(pc.mu);
    const auto now = std::chrono::steady_clock::now();
    if (!pc.ever || now - pc.loaded > std::chrono::seconds(60)) {
        pc.store = planner::ProfileStore{};
        pc.store.load_directory("data/profiles");
        pc.loaded = now;
        pc.ever   = true;
    }
    if (family == nullptr) return 0;
    if (stage != nullptr) {
        // Geometry-specific bucket first — a 1024² decode (~6 GiB p95) and a
        // 2048² decode (~22 GiB) are different jobs, and charging every decode
        // the worst geometry is exactly the over-reservation the soak exposed.
        if (pixels > 0) {
            if (auto st = pc.store.lookup(stage, family, pixels))
                return st->live_peak_p95;
        }
        // No sample at this geometry yet: the worst bucket for this stage is a
        // safe conservative floor, better than the family's worst stage.
        if (auto st = pc.store.lookup_any(stage, family)) return st->live_peak_p95;
    }
    auto fam = pc.store.worst_for_family(family);
    return fam ? fam->live_peak_p95 : 0;
}

}  // namespace

std::uint64_t planner_shadow_observe(int device, const char* family,
                                     const char* stage, std::size_t need_bytes,
                                     Gpu& card, std::size_t pixels) {
    DomainShadow& s = shadow_of(device);
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.observed;

    // The budget is the card's TOTAL manageable VRAM, held stable — NOT
    // max_available_bytes(). available already subtracts other lanes' pinned
    // reservations, and the book's own granted_ sum tracks exactly that
    // co-residency; feeding it `available` would double-count the peers and
    // the sum-of-reservations check could never fire. The whole point is to
    // let granted_ (measured peaks) accumulate against a fixed ceiling and
    // catch the over-commit the per-instant `available` view hides.
    const std::size_t ceiling = card.arena_total_vram();
    s.book.set_budget({ceiling, ceiling});

    // Reserve against the MEASURED peak, not the declared figure. The live
    // path's `need` is the optimistic room estimate (~6.4 GiB for an SDXL
    // stage); the profiler has recorded the true co-resident peak (~9.3 GiB).
    // Using the larger is the whole point of the profile-fed reservation —
    // it is what lets the book see a 4-lane over-commit the declared figure
    // hides. Falls back to `need` until the profiler has data.
    std::size_t measured = profiled_working_set(family, stage, pixels);
    // A "measured peak" larger than the whole card is not a measurement of a
    // completable stage — it is the residue of a failed/livelocked run (the
    // LTX broken-decode era journaled 37 GiB peaks on a 30 GiB card). Charging
    // it would make every future instance of the stage structurally refused
    // forever. Treat it as no-data and fall back to the declared figure; real
    // completable-run samples will displace the residue as they accumulate.
    if (measured > ceiling) measured = 0;
    const std::size_t ws = std::max(need_bytes, measured);

    const std::string tag = std::string(family ? family : "?") + "/" +
                            (stage ? stage : "?");
    auto adm = s.book.request(tag, ws, ws, planner::Priority::Normal);
    // The grant (or queue position) is HELD until the stage's TenancyPins
    // release it — real lifetimes are what make the would-queue divergence
    // meaningful when lanes actually contend. Structural refusals mint no
    // reservation, so there is nothing to hold.

    using K = planner::Admission::Kind;
    if (adm.kind == K::Queued) {
        ++s.would_queue;
        if (s.would_queue <= 40 || (s.would_queue & 0xFFu) == 0) {
            spdlog::info("[plan-shadow] dev={} {} ws={} MiB (declared {}): book "
                         "would QUEUE — {} MiB already granted of {} MiB card; "
                         "live path admitted it [{} obs, {} queue, {} refuse]",
                         device, tag, ws >> 20, need_bytes >> 20,
                         s.book.granted_bytes() >> 20, ceiling >> 20,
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
