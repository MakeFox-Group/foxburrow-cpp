#pragma once

// HostWarmer — the burrow half of the bot-authored HOST cache map and of the
// bot's readiness hints.
//
// The bot decides (owner directive 1): it sends a RANKED `cache_map` of SDXL
// checkpoint stems it wants host-warm here, leased with a ttl, and per-job
// `hint` frames ("get a GPU ready for this job"). This class turns both into
// background disk reads on the cpu_load lane through the same single-flight,
// gated producer every job uses (load_checkpoint_pooled_master), and into a
// retention PREFERENCE on the pool's eviction order (ModelPool::set_wanted_lookup).
//
// Modelled on the slot-drain path (owner addendum 2026-09-03): a live hint for a
// family counts as demand for that family in Dispatcher::demand_for, so a card
// that cannot advertise the family drains toward it exactly as the bot's
// `demand` frame makes it; readiness is then advertised per (card, model) in
// status_update.readiness and the bot dispatches when it sees an opening.
//
// What this is NOT: a VRAM pin, a host pin, or a reservation. Everything here
// is a preference with a lease — past the lease wanted_rank() answers 0 for
// everything, unstarted map reads are dropped, and the pool is plain
// priority x LRU again. Two classes of read (SchedulerDriver::try_begin_warm):
// a MAP read is a forecast — it never takes the last cpu_load permit and never
// evicts an in-use master or one the bot ranks ABOVE the one it prefetches (a
// re-ranked map re-shapes a full pool least-wanted-first, it never evicts
// upward); a CLAIM/HINT read serves a job the bot is holding — it may take the
// last cpu_load permit and protects only in-use masters (the map orders its
// victims, it does not veto). NEITHER class ever takes the loader gate's last
// permit: that one is for accepted work, which never waits behind a read for
// a job this burrow has not accepted — and a warm the driver has GRANTED
// counts as holding one already (its read thread takes the permit inside the
// producer, after reserve_host), so two back-to-back grants cannot both land
// on a two-permit gate.

#include "foxburrow/content_key.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/model_registry.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class Dispatcher;
class ModelBase;
class SchedulerDriver;

// One sample per REAL cold checkpoint read on this host: (file bytes, wall ms).
// Fed by the clean-checkpoint producer in load_checkpoint_pooled_master, whoever
// triggered the read. The ETA the burrow quotes on a cold refusal is derived
// from this ring — measured on this host, never a fleet constant.
void note_cold_checkpoint_read(std::size_t file_bytes, double wall_ms);

class HostWarmer {
public:
    explicit HostWarmer(Dispatcher& d);

    // ---- cache map (bot -> burrow, leased) ----------------------------------
    struct MapEntry { std::string stem; int weight = 0; };
    struct MapAck   { int accepted = 0; int ignored = 0; };
    // Replaces the previous map wholesale. Entries that are not a Ready checkpoint in
    // this registry are counted `ignored`. A Ready entry of ANY family is accepted as an
    // EVICTION RANK (wanted_rank, installed on every pool); only an SDXL entry joins the
    // PREFETCH list, because no other family has a host-only load path to warm through.
    // Kicks pump().
    MapAck set_cache_map(std::uint64_t seq, int ttl_ms, const std::vector<MapEntry>& ranked);
    // 0 = not wanted (or the lease lapsed); else the rank, 1 = most wanted.
    // Installed on EVERY pool (Dispatcher installs it over ModelCache::system().pools()),
    // not just the SDXL one — that is what makes the video head a retention rank in the
    // video pool. Takes only mu_ — never the pool's.
    int  wanted_rank(const ContentKey& k) const;
    bool map_fresh() const;

    // ---- hints (bot -> burrow, per job) -------------------------------------
    struct HintAck { std::string state; int eta_ms = 0; };
    // The lease a REFUSED CLAIM registers its read under (hint_id = the job
    // id). The bot refreshes it with its own hints while it keeps holding the
    // job (lease/3 cadence); unrefreshed — the job placed elsewhere, or a bot
    // that lost its cancel — it lapses on its own, so a lost cancel costs at
    // most this much drain demand.
    static constexpr int kClaimHintTtlMs = 20000;
    // "Get a GPU ready for <stem>": host-warm it (claim-origin priority) and
    // count it as demand for its family until cancelled or expired.
    // Idempotent: a repeat refreshes the ttl. state: warm | loading | queued |
    // host_full | not_ready | failed | unknown_model | unsupported.
    HintAck set_hint(const std::string& hint_id, const std::string& stem, int ttl_ms);
    bool    cancel_hint(const std::string& hint_id);
    // Live hints for `family` — the drain rule's demand term.
    int     hinted_demand(std::string_view family) const;
    // Live hints naming `stem` (readiness advert: which models the bot is waiting on).
    bool    hinted(std::string_view stem) const;

    // ---- claim-time probe ----------------------------------------------------
    enum class ProbeKind { Warm, Loading, Cold, FailedRecently, HostFull, Unsupported };
    struct Probe {
        ProbeKind kind = ProbeKind::Unsupported;
        int eta_ms = 0;                        // Loading/Cold: measured ETA, 0 = unknown
        std::shared_ptr<ModelBase> master;     // Warm: the pool handle to hold
    };
    // O(1) pool lookup + two stats; never parks on the produce latch. `kick`:
    // on Cold, queue a read at the front of the FIFO under `reason` ("claim"
    // for a refused claim, "hint" for a readiness hint — a cancelled hint drops
    // only its own unstarted read) and pump. Admission protects only in-use
    // masters (never the wanted set — see the class comment).
    Probe probe_sdxl(const ModelEntry& entry, bool kick, std::string_view reason = "claim");

    // Start background reads while the driver grants warm permits. Safe from
    // any thread; re-entrant-safe (never holds mu_ across a pool or registry
    // call). Called on every map/hint, on every pool insert, and once per
    // scheduler tick — a finished warm wakes the driver, whose tick chains the
    // next read (the warm thread itself touches nothing after releasing its
    // permit, so shutdown's drain cannot pass it mid-call).
    // ONE PUMP RUNS AT A TIME: a caller that finds one in progress marks it
    // for a re-run and returns at once (never blocks a WS or producer thread).
    // Without that, two pumps could snapshot the same stem before either had
    // marked it in flight and start it TWICE — two warm permits, two host
    // reservations (2x eviction for one file), one thread parked on the
    // single-flight latch for the whole read.
    void pump();
    void on_pool_insert(const ContentKey& k);
    // `incoming` = the key whose admission evicted `k` (nullptr for an
    // emergency release). A wanted bag evicted to admit one of the warmer's
    // OWN forecast reads is recorded as displaced for this map SET -- see
    // map_displaced_.
    void on_pool_evict(const ContentKey& k, const ContentKey* incoming);

    // status_update.host_cache
    nlohmann::json snapshot_json() const;

private:
    struct Inflight {
        std::size_t bytes = 0;
        std::chrono::steady_clock::time_point started{};
        std::string reason;    // "map" | "claim" | "hint"
        int eta_ms = 0;
    };
    struct Hint {
        std::string stem;
        std::string family;
        std::chrono::steady_clock::time_point deadline{};
    };
    struct Pending { std::string stem; std::string reason; };

    int  eta_ms_locked_(std::size_t bytes, std::size_t ahead) const;
    // Remaining ms of a read in flight: its quoted total (else the ring's
    // estimate for `bytes`) less the time already spent, floored at 500 ms
    // once past its estimate; 0 = unknown. One definition for the probe, the
    // hint ack and the status advert, so no two of them can quote differently.
    int  remaining_eta_locked_(const Inflight& inf, std::size_t bytes) const;
    bool failed_recently_locked_(const std::string& stem) const;
    bool map_fresh_locked_() const;
    void prune_hints_locked_();
    void pump_once_(SchedulerDriver* drv);
    void run_warm_(ModelEntry entry, std::string reason, SchedulerDriver& driver);
    void queue_front_(const std::string& stem, const std::string& reason);

    Dispatcher& disp_;
    mutable std::mutex mu_;

    std::uint64_t map_seq_ = 0;
    int           map_ttl_ms_ = 0;
    std::chrono::steady_clock::time_point map_at_{};
    std::vector<std::string>              map_order_;   // canonical stems, best first (ALL families)
    std::vector<std::string>              prefetch_;    // the SDXL subset of map_order_, same order
    std::unordered_map<std::string, int>  rank_of_;     // stem -> rank (1 = best)
    std::unordered_map<std::string, int>  weight_of_;

    std::deque<Pending>                                  pending_;    // claim/hint-origin FIFO
    std::unordered_map<std::string, Inflight>            inflight_;
    std::unordered_map<std::string,
                       std::chrono::steady_clock::time_point> failed_;
    std::unordered_map<std::string, Hint>                hints_;
    // Map stems the registry does not know (renamed/removed since the bot's
    // last inventory): skipped by the map walk until the next set_cache_map,
    // instead of one registry lookup per stem on every scheduler tick.
    std::unordered_set<std::string>                      map_unknown_;
    // NO ROTATION. A forecast read for rank r may evict a wanted bag of a
    // worse rank; that bag is still in the map, so the next pump wanted it
    // back, and the bot's rates re-order the ranks every tick -- so it fit
    // again beside a re-shuffled set and evicted another wanted bag, which
    // then wanted back in... glucose read one 6.6 GiB checkpoint every ~10 s
    // for 13 minutes (79 reads, 26 distinct stems) while H3 sampled on the
    // same box at a third of sucrose's speed. A stem a forecast displaced is
    // not re-warmed by a forecast again: the mark outlives every re-order
    // and re-draw of the map (lactose flipped its K=5 boundary ~200x/hour)
    // and is lifted only when the stem lands in the pool again or a JOB
    // evicts it. Forecast reads are therefore bounded by the number of
    // distinct stems the bot ever names, and a saturated map converges on
    // the best-ranked subset that fits and then reads nothing.
    std::unordered_set<std::string>                      map_displaced_;
    std::vector<std::string>                             map_set_;   // sorted lower-cased SDXL stems of the current map
    std::size_t reads_done_ = 0;
    double      reads_ms_   = 0.0;
    // pump() serialisation (under mu_): one runner, and a flag the runner
    // re-checks after each round so a pump that arrived meanwhile is not lost.
    bool pumping_ = false;
    bool repump_  = false;
};

}  // namespace foxburrow
