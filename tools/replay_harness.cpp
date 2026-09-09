// replay_harness — §10's replay verification core (MUST item 7).
//
// HOST-ONLY, like ledger_check: no CUDA, no daemon. Job traces (real
// queue_stages exports or the built-in synthetic prod-shaped mixes) replay
// against the REAL admission and accounting logic — ReservationBook +
// Ledger, the same objects the daemon runs — under a simulated clock, so a
// 2.7-hour prod tail replays in milliseconds and every §6/§7 incident is a
// named regression that cannot rot.
//
// Trace format (one stage per line, '#' comments):
//   <t_start_ms> <device> <family> <stage> <ws_mib> <dur_ms> [prio]
// With no file, the built-in suites run: the synthetic mix plus the named
// regressions below.
//
//   replay_harness [trace.txt]

#include "foxburrow/ledger.hpp"
#include "foxburrow/reservation.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

using namespace foxburrow;
using ledger::Ledger;
using planner::Admission;
using planner::Priority;
using planner::ReservationBook;

namespace {

int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) { ++g_pass; return; }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr std::uint64_t MiB = 1ull << 20;

struct StageEv {
    std::uint64_t t_start = 0;   // ms, simulated
    int           device  = 0;
    std::string   family, stage;
    std::uint64_t ws      = 0;   // bytes
    std::uint64_t dur     = 0;   // ms
    Priority      prio    = Priority::Normal;
};

// One simulated card: the book admits, the ledger accounts the working set
// as one extent for the stage's lifetime. This is the daemon's admission
// arithmetic with the GPU replaced by a clock.
struct SimCard {
    ReservationBook book;
    Ledger          led;
    std::uint64_t   capacity;
    // running stages: end-time -> (reservation id, the stage's extents).
    // A working set is MANY allocations, not one — modeling it as a single
    // contiguous extent demands contiguity no real stage needs and
    // reproduces D3 in the sim (measured here: the first draft did exactly
    // that and fragmented the domain to death). 256 MiB chunks mirror the
    // real transient size distribution's upper tail.
    std::multimap<std::uint64_t,
                  std::pair<std::uint64_t, std::vector<ledger::Extent>>>
        running;
    std::uint64_t granted_peak = 0, queued_total = 0, refused_total = 0,
                  completed = 0, deadline_misses = 0, frag_drops = 0;

    explicit SimCard(std::uint64_t cap_bytes)
        : led(cap_bytes), capacity(cap_bytes) {
        book.set_budget({cap_bytes, cap_bytes});
    }

    void retire_until(std::uint64_t now) {
        while (!running.empty() && running.begin()->first <= now) {
            auto [id, exts] = running.begin()->second;
            running.erase(running.begin());
            for (const auto& ext : exts)
                check(led.free(ext), "sim: free of a live stage extent succeeds");
            (void)book.release(id);
            ++completed;
        }
    }

    // Returns false if the stage could not run (refused structurally, or
    // still queued past the bounded wait — the daemon's 120 s gate).
    bool run_stage(const StageEv& e, std::uint64_t& now) {
        retire_until(now);
        auto adm = book.request(e.family + "/" + e.stage, e.ws, e.ws, e.prio);
        if (adm.kind == Admission::Kind::Infeasible) { ++refused_total; return false; }
        if (adm.kind == Admission::Kind::Queued) {
            ++queued_total;
            // Bounded wait: retire finishing peers until granted or deadline.
            const std::uint64_t deadline = now + 120000;
            bool granted = false;
            while (!running.empty() && running.begin()->first <= deadline) {
                now = std::max(now, running.begin()->first);
                retire_until(now);
                if (auto r = book.find(adm.id);
                    r && r->state != planner::ResState::Queued) {
                    granted = true;
                    break;
                }
            }
            if (!granted) {
                ++deadline_misses;
                (void)book.release(adm.id);
                return false;
            }
        }
        (void)book.activate(adm.id);
        std::vector<ledger::Extent> exts;
        constexpr std::uint64_t kChunk = 256 * MiB;
        bool fit = true;
        for (std::uint64_t left = e.ws; left > 0;) {
            const std::uint64_t take = std::min(left, kChunk);
            auto ext = led.alloc(take, {ledger::kNoTenant, 0, 0,
                                        ledger::Lifetime::Stage});
            if (!ext) { fit = false; break; }
            exts.push_back(*ext);
            left -= take;
        }
        // A contiguity miss on a sum-feasible grant is an OUTCOME (the
        // daemon evicts/retries; the sim drops) — reported per replay as
        // frag_drops. The INVARIANT is sum-consistency: the book granted,
        // so the ledger's free_total must have covered the ask.
        if (!fit) {
            std::uint64_t granted_here = 0;
            for (const auto& x : exts) granted_here += x.len;
            const bool sum_ok = led.free_total() + granted_here >= e.ws;
            if (!sum_ok && g_fail < 3)
                std::fprintf(stderr,
                    "  [debug] %s/%s ws=%llu MiB free_total=%llu MiB "
                    "granted=%llu MiB running=%zu\n",
                    e.family.c_str(), e.stage.c_str(),
                    (unsigned long long)(e.ws / MiB),
                    (unsigned long long)(led.free_total() / MiB),
                    (unsigned long long)(book.granted_bytes() / MiB),
                    running.size());
            check(sum_ok,
                  "sim: sum-consistency — book grant implies ledger "
                  "free_total covers the ask (" + e.family + "/" + e.stage +
                  ")");
            ++frag_drops;
            for (const auto& ext : exts) (void)led.free(ext);
            (void)book.release(adm.id);
            return false;
        }
        granted_peak = std::max(granted_peak, book.granted_bytes());
        running.emplace(now + e.dur, std::make_pair(adm.id, std::move(exts)));
        return true;
    }

    void drain(std::uint64_t& now) {
        while (!running.empty()) {
            now = std::max(now, running.begin()->first);
            retire_until(now);
        }
    }
};

// ---- named regressions (the session's incidents, frozen) -----------------

// GRANT-LEAK (runs 167-168): a throw between observe and adopt leaked the
// reservation; the pool ratcheted to the ceiling and every later stage
// waited 120 s. Frozen as: release() on an un-adopted grant must return the
// bytes — the book's granted sum must come back down.
void regression_grant_leak() {
    SimCard c(30720 * MiB);
    auto adm = c.book.request("ltx/dit_sample", 22000 * MiB, 22000 * MiB,
                              Priority::Video);
    check(adm.kind == Admission::Kind::Granted, "grant-leak: video grant lands");
    check(c.book.granted_bytes() == 22000 * MiB, "grant-leak: bytes promised");
    (void)c.book.release(adm.id);   // the unwind guard's job
    check(c.book.granted_bytes() == 0,
          "grant-leak: unwind release returns every byte");
    auto adm2 = c.book.request("sdxl/denoise_base", 9300 * MiB, 9300 * MiB,
                               Priority::Normal);
    check(adm2.kind == Admission::Kind::Granted,
          "grant-leak: the pool is usable again after the unwind");
}

// OVER-ADMISSION (runs 168-170): admission trusted a contiguity figure that
// ran gigabytes ahead of servable truth. Frozen as: the book must refuse
// (queue) the co-residency its budget cannot hold — Σ grants stays under
// the ceiling no matter the arrival pattern.
void regression_over_admission() {
    SimCard c(30720 * MiB);
    std::uint64_t now = 0;
    std::vector<StageEv> evs = {
        {0,    1, "ltx",   "dit_sample",   22000 * MiB, 120000, Priority::Video},
        {10,   1, "sdxl",  "denoise_base",  9300 * MiB, 20000,  Priority::Normal},
        {20,   1, "sdxl",  "denoise_base",  9300 * MiB, 20000,  Priority::Normal},
        {30,   1, "anima", "dit_sample",    9900 * MiB, 30000,  Priority::Video},
    };
    for (auto& e : evs) { now = std::max(now, e.t_start); (void)c.run_stage(e, now); }
    c.drain(now);
    check(c.granted_peak <= c.capacity,
          "over-admission: granted never exceeds the card");
    check(c.book.granted_bytes() == 0, "over-admission: everything released");
    check(c.completed >= 2, "over-admission: waiting beats dying");
}

// PRIORITY-INVERSION (runs 167-170's fix, 780b49e): an admitted video job's
// later stages must grant ahead of newly-arriving image work.
void regression_priority_classes() {
    SimCard c(30720 * MiB);
    // Fill the card with image work, then queue one video and one image ask.
    auto a1 = c.book.request("sdxl/denoise", 15000 * MiB, 15000 * MiB, Priority::Normal);
    auto a2 = c.book.request("sdxl/denoise", 15000 * MiB, 15000 * MiB, Priority::Normal);
    check(a1.kind == Admission::Kind::Granted && a2.kind == Admission::Kind::Granted,
          "prio: baseline image pair admitted");
    auto v  = c.book.request("ltx/vae_decode", 12000 * MiB, 12000 * MiB, Priority::Video);
    auto i  = c.book.request("sdxl/denoise",   12000 * MiB, 12000 * MiB, Priority::Normal);
    check(v.kind == Admission::Kind::Queued && i.kind == Admission::Kind::Queued,
          "prio: both asks queue behind the full card");
    auto woke = c.book.release(a1.id);
    check(!woke.empty() && woke.front() == v.id,
          "prio: the release grants the VIDEO ask first, arrival be damned");
}

// 0-SETTLED LOOP (§7): a reclaim that frees nothing must terminate, not spin.
// Frozen at the book level: releasing an id twice is a no-op, and a queued
// entry released before grant leaks nothing.
void regression_zero_settled() {
    SimCard c(1024 * MiB);
    auto a = c.book.request("sdxl/denoise", 900 * MiB, 900 * MiB, Priority::Normal);
    auto q = c.book.request("sdxl/denoise", 900 * MiB, 900 * MiB, Priority::Normal);
    check(q.kind == Admission::Kind::Queued, "0-settled: second ask queues");
    (void)c.book.release(q.id);              // abandoned before grant
    (void)c.book.release(q.id);              // double release: no-op
    (void)c.book.release(a.id);
    check(c.book.granted_bytes() == 0 && c.book.queued_depth() == 0,
          "0-settled: abandoned queue entries leak nothing");
}

// ---- trace replay --------------------------------------------------------

std::vector<StageEv> load_trace(const char* path) {
    std::vector<StageEv> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        StageEv e;
        std::uint64_t ws_mib = 0;
        int prio = 1;
        if (!(is >> e.t_start >> e.device >> e.family >> e.stage >> ws_mib >>
              e.dur))
            continue;
        is >> prio;
        e.ws   = ws_mib * MiB;
        e.prio = static_cast<Priority>(prio);
        out.push_back(std::move(e));
    }
    return out;
}

// Prod-shaped synthetic mix: 88% SDXL images, 12% video, the measured
// working sets, two card classes — the shape runs 167-180 soaked against.
std::vector<StageEv> synthetic_mix(std::size_t jobs) {
    std::vector<StageEv> out;
    std::uint64_t t = 0, seed = 0x5eed;
    auto rnd = [&]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                       return static_cast<std::uint32_t>(seed >> 33); };
    for (std::size_t j = 0; j < jobs; ++j) {
        const int dev = static_cast<int>(rnd() % 2);
        if (rnd() % 100 < 12) {
            out.push_back({t, dev, "ltx", "text_encode", 9000 * MiB, 8000, Priority::Video});
            out.push_back({t + 8000, dev, "ltx", "dit_sample", 22000 * MiB,
                           90000 + rnd() % 60000, Priority::Video});
            out.push_back({t + 100000, dev, "ltx", "vae_decode", 2200 * MiB, 9000,
                           Priority::Video});
        } else {
            out.push_back({t, dev, "sdxl", "text_encode", 800 * MiB, 400, Priority::Normal});
            out.push_back({t + 400, dev, "sdxl", "denoise_base",
                           (8000 + rnd() % 1500) * MiB, 8000 + rnd() % 20000,
                           Priority::Normal});
            out.push_back({t + 25000, dev, "sdxl", "vae_decode_final", 1200 * MiB,
                           2000, Priority::Normal});
        }
        t += 1500 + rnd() % 12000;
    }
    std::sort(out.begin(), out.end(),
              [](const StageEv& a, const StageEv& b) { return a.t_start < b.t_start; });
    return out;
}

void replay(const std::vector<StageEv>& evs, const char* label) {
    std::map<int, SimCard> cards;
    std::uint64_t now = 0, ran = 0, dropped = 0;
    for (const auto& e : evs) {
        auto it = cards.try_emplace(e.device, 30720 * MiB).first;
        now = std::max(now, e.t_start);
        if (it->second.run_stage(e, now)) ++ran; else ++dropped;
    }
    for (auto& [d, c] : cards) c.drain(now);
    std::uint64_t peak = 0, misses = 0, completed = 0, frags = 0;
    for (auto& [d, c] : cards) {
        peak = std::max(peak, c.granted_peak);
        misses += c.deadline_misses;
        completed += c.completed;
        frags += c.frag_drops;
        check(c.book.granted_bytes() == 0,
              std::string(label) + ": no grant survives the replay");
        check(c.led.free_total() == c.capacity,
              std::string(label) + ": every ledger byte comes back");
    }
    std::printf("  %-14s stages=%zu ran=%llu dropped=%llu completed=%llu "
                "peak=%llu MiB deadline_misses=%llu frag_drops=%llu "
                "(sim end %llu ms)\n",
                label, evs.size(), (unsigned long long)ran,
                (unsigned long long)dropped, (unsigned long long)completed,
                (unsigned long long)(peak / MiB), (unsigned long long)misses,
                (unsigned long long)frags, (unsigned long long)now);
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("replay_harness: §10 admission/accounting replay\n");
    if (argc > 1) {
        auto evs = load_trace(argv[1]);
        check(!evs.empty(), "trace loads and parses");
        replay(evs, argv[1]);
    } else {
        regression_grant_leak();
        regression_over_admission();
        regression_priority_classes();
        regression_zero_settled();
        replay(synthetic_mix(400), "synthetic-400");
        replay(synthetic_mix(4000), "synthetic-4000");
    }
    std::printf("replay_harness: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
