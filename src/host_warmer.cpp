#include "foxburrow/host_warmer.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/gpus.hpp"   // video_state: forecasts defer while a card samples video
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/model_type.hpp"
#include "foxburrow/scheduler_driver.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/traffic_stats.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <thread>
#include <unordered_set>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Cold-read ETA ring: the last 16 real reads on this host. Median bytes/ms.
// ---------------------------------------------------------------------------
namespace {
std::mutex g_ring_mu;
std::deque<std::pair<std::size_t, double>> g_ring;   // (file bytes, wall ms)
constexpr std::size_t kRingMax = 16;

// Stem identity is CASE-INSENSITIVE everywhere else it is joined (ModelRegistry
// lowercases in find_checkpoint; the bot compares OrdinalIgnoreCase). rank_of_ is
// the one join that was not, and video is the one family whose pool label is the
// raw claim string rather than the on-disk stem, so a settings row that differs in
// case only made the whole map inert behind a successful ack.
std::string lower_stem(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// A read that failed recently is not re-kicked for this long; the next CLAIM
// for it is accepted instead, so the job fails through its prep with the real
// error class rather than looping on an ETA forever.
constexpr auto kFailedHold = std::chrono::seconds(60);

// A successful grant must survive every allocation/spawn failure on the pump
// and must return to the same driver after a background read completes.
struct WarmPermitGuard {
    SchedulerDriver* driver;
    ~WarmPermitGuard() { if (driver) driver->end_warm(); }
};

double ring_bytes_per_ms() {
    std::lock_guard lk(g_ring_mu);
    std::vector<double> rates;
    rates.reserve(g_ring.size());
    for (const auto& [b, ms] : g_ring)
        if (b > 0 && ms > 0.0) rates.push_back(static_cast<double>(b) / ms);
    if (rates.empty()) return 0.0;
    std::sort(rates.begin(), rates.end());
    return rates[rates.size() / 2];
}
}  // namespace

void note_cold_checkpoint_read(std::size_t file_bytes, double wall_ms) {
    if (file_bytes == 0 || wall_ms <= 0.0) return;
    std::lock_guard lk(g_ring_mu);
    g_ring.emplace_back(file_bytes, wall_ms);
    while (g_ring.size() > kRingMax) g_ring.pop_front();
}

// ---------------------------------------------------------------------------
// HostWarmer
// ---------------------------------------------------------------------------

HostWarmer::HostWarmer(Dispatcher& d) : disp_(d) {}

bool HostWarmer::map_fresh_locked_() const {
    if (map_ttl_ms_ <= 0 || map_order_.empty()) return false;
    return std::chrono::steady_clock::now() - map_at_ <= std::chrono::milliseconds(map_ttl_ms_);
}

bool HostWarmer::map_fresh() const {
    std::lock_guard lk(mu_);
    return map_fresh_locked_();
}

bool HostWarmer::failed_recently_locked_(const std::string& stem) const {
    auto it = failed_.find(stem);
    return it != failed_.end()
        && std::chrono::steady_clock::now() - it->second < kFailedHold;
}

void HostWarmer::prune_hints_locked_() {
    const auto now = std::chrono::steady_clock::now();
    for (auto it = hints_.begin(); it != hints_.end(); )
        it = (it->second.deadline <= now) ? hints_.erase(it) : std::next(it);
    // A LAPSED HINT TAKES ITS UNSTARTED READ WITH IT. Every pending_ entry is
    // job-origin (a claim or hint kicked it; map reads are never queued here),
    // so past its hint it is a read for a job nobody is holding any more: it
    // would still start at prep-class priority, count in every quoted ETA
    // (`ahead`), and sit in host_cache.pending as a phantom the bot skips this
    // burrow for. A lost cancel — WS hiccup, bot restart while jobs were held —
    // is exactly when this runs; cancel_hint does the same for a delivered one.
    for (auto pit = pending_.begin(); pit != pending_.end(); ) {
        bool live = false;
        for (const auto& [id, h] : hints_)
            if (h.stem == pit->stem) { live = true; break; }
        pit = live ? std::next(pit) : pending_.erase(pit);
    }
}

// ETA for a read of `bytes` with `ahead` reads queued/in flight before it.
// Measured ring median first; the sdxl_load op's p90 as the cold-start fallback
// (p90 sidesteps the warm-hit pollution of that series); 0 = unknown, and the
// caller then omits retry_after_ms so the bot uses its own default backoff.
int HostWarmer::eta_ms_locked_(std::size_t bytes, std::size_t ahead) const {
    double base_ms = 0.0;
    if (const double rate = ring_bytes_per_ms(); rate > 0.0 && bytes > 0)
        base_ms = static_cast<double>(bytes) / rate;
    if (base_ms <= 0.0)
        base_ms = global_traffic_stats().observed_op_runtime_ms("sdxl_load", 5, 0.9);
    if (base_ms <= 0.0) return 0;
    const int permits = std::max(1, model_loader_gate().permits());
    const double waves = 1.0 + static_cast<double>(ahead) / static_cast<double>(permits);
    return static_cast<int>(std::ceil(base_ms * waves));
}

int HostWarmer::remaining_eta_locked_(const Inflight& inf, std::size_t bytes) const {
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - inf.started).count();
    const int total = inf.eta_ms > 0 ? inf.eta_ms : eta_ms_locked_(bytes, 0);
    return total > 0 ? std::max(500, static_cast<int>(total - elapsed)) : 0;
}

void HostWarmer::queue_front_(const std::string& stem, const std::string& reason) {
    // Claim/hint-origin reads go ahead of map reads: a real job is waiting on
    // them. Deduped: one entry per stem, the earliest reason wins.
    for (const auto& p : pending_) if (p.stem == stem) return;
    pending_.push_front(Pending{stem, reason});
}

HostWarmer::MapAck HostWarmer::set_cache_map(std::uint64_t seq, int ttl_ms,
                                            const std::vector<MapEntry>& ranked) {
    MapAck ack;
    {
        std::lock_guard lk(mu_);
        // Frames can cross during reconnect or concurrent policy ticks. A
        // delayed older map must not replace the newer rank order or renew an
        // obsolete lease. Sequence zero is not a valid authored map.
        if (seq == 0 || seq <= map_seq_) {
            ack.ignored = static_cast<int>(ranked.size());
            return ack;
        }
    }
    std::vector<std::string> order, prefetch;
    std::unordered_map<std::string, int> rank, weight;
    // RANK IS A BUCKET, NOT A POSITION. See the assignment below.
    int cur_rank = 0, last_weight = 0;
    order.reserve(ranked.size());
    prefetch.reserve(ranked.size());
    // Resolve outside mu_: the registry has its own lock and must never be
    // taken under ours (pool mu_ -> warmer mu_ is the only order this class
    // participates in, and the registry is taken under neither).
    for (const auto& e : ranked) {
        auto entry = disp_.registry().find_checkpoint(e.stem);
        if (!entry || entry->status != HashStatus::Ready) {
            // Not hashed yet is not "ignored forever": ask the hasher to get
            // to it, and the bot's next map (lease/3 later) finds it Ready.
            if (entry && (entry->status == HashStatus::Pending
                          || entry->status == HashStatus::Hashing))
                disp_.registry().prioritize(entry->path);
            ++ack.ignored;
            continue;
        }
        const std::string key = lower_stem(entry->name);
        if (rank.count(key)) { ++ack.ignored; continue; }           // duplicate stem
        // RANK IS A BUCKET, NOT A POSITION. Consecutive entries the bot gave the SAME
        // weight are EQUALLY wanted and share a rank, so evict_to_fit_'s pass 2 falls
        // back to its own score (recency x priority x restore bytes) between them —
        // i.e. LRU, which is the right answer when the bot expressed no preference.
        // Position alone turned the ORDER the bot happened to emit into eviction
        // authority: the video head is four entries all at weight 0, and ranking them
        // 1..4 pinned the idle variant and evicted the hot 13.5 GiB DiT on every insert
        // (FoxVideoEngine.Allowed x {FAST,HIGH} is a MENU order, not a demand order).
        // It also replaced recency with the bot's alphabetical tiebreak among image
        // checkpoints that scored the same rate.
        if (order.empty() || e.weight != last_weight) ++cur_rank;
        last_weight = e.weight;
        rank[key]   = cur_rank;
        weight[key] = e.weight;
        order.push_back(entry->name);
        // PREFETCH IS SDXL-ONLY. Every other family's masters are built in-lane
        // (set_hint answers "unsupported" for exactly this reason), so a non-SDXL
        // stem here is a retention RANK and nothing else: queued for a warm it
        // would take the pump's not-SDXL arm, stamp failed_ and churn every tick.
        if (family_of(entry->kind) == ModelFamily::SDXL) prefetch.push_back(entry->name);
        ++ack.accepted;
    }
    // The SET the bot wants, order-blind. Compared below against the previous
    // map's: only a change of membership releases the forecast-displaced
    // stems (see map_displaced_). The bot re-sends on every re-ORDER, and a
    // re-order of the same set is exactly the input that rotated the pool.
    std::vector<std::string> set;
    set.reserve(prefetch.size());
    for (const auto& s : prefetch) set.push_back(lower_stem(s));
    std::sort(set.begin(), set.end());
    {
        std::lock_guard lk(mu_);
        // Another handler may have committed a newer frame while registry
        // resolution ran above. Revalidate at the mutation point.
        if (seq <= map_seq_) {
            ack.ignored = static_cast<int>(ranked.size());
            ack.accepted = 0;
            return ack;
        }
        map_seq_    = seq;
        map_ttl_ms_ = ttl_ms;
        map_at_     = std::chrono::steady_clock::now();
        map_order_  = std::move(order);
        prefetch_   = std::move(prefetch);
        rank_of_    = std::move(rank);
        weight_of_  = std::move(weight);
        map_unknown_.clear();   // a fresh map may name stems the registry has since learned
        if (set != map_set_) {
            // Membership changed: say by how much. The displaced marks are
            // NOT cleared here. The first cut cleared them on any set change,
            // and lactose showed why that is wrong: with K=5 the bot's fifth
            // slot flips between two near-equal models ~200 times an hour
            // (+1 -1 every send), every flip cleared the marks, and the pool
            // rotated exactly as before -- 2,117 forecast evictions and
            // 2,268 checkpoint reads in a day for 1,554 SDXL jobs. A mark
            // now outlives the map: it is lifted only when the stem lands in
            // the pool again (on_pool_insert) or a JOB evicts it
            // (on_pool_evict), so forecast reads are bounded by the number of
            // distinct stems the bot ever names, however often it re-orders
            // or re-draws the boundary. Marks are never pruned by set
            // membership: a stem that leaves and re-enters at the boundary
            // is the flapping case itself.
            std::size_t added = 0, gone = 0;
            for (const auto& s : set)      if (!std::binary_search(map_set_.begin(), map_set_.end(), s)) ++added;
            for (const auto& s : map_set_) if (!std::binary_search(set.begin(), set.end(), s)) ++gone;
            spdlog::info("[host-warm] map set changed: {} stem(s) (+{} -{}) — {} forecast-displaced mark(s) kept",
                         set.size(), added, gone, map_displaced_.size());
            map_set_ = std::move(set);
        }
    }
    pump();
    return ack;
}

int HostWarmer::wanted_rank(const ContentKey& k) const {
    std::lock_guard lk(mu_);
    if (!map_fresh_locked_()) return 0;
    // Baked variants keep their own (0.10) evict priority: the map names clean
    // checkpoints, and a bake of a wanted base is still the first thing out.
    if (k.ref.subkind == ModelSubkind::Bake) return 0;
    auto it = rank_of_.find(lower_stem(k.ref.label));
    return it == rank_of_.end() ? 0 : it->second;
}

HostWarmer::HintAck HostWarmer::set_hint(const std::string& hint_id, const std::string& stem,
                                        int ttl_ms) {
    HintAck ack;
    auto entry = disp_.registry().find_checkpoint(stem);
    if (!entry) { ack.state = "unknown_model"; return ack; }
    if (entry->status == HashStatus::Pending || entry->status == HashStatus::Hashing) {
        disp_.registry().prioritize(entry->path);
        ack.state = "not_ready";
        return ack;
    }
    if (entry->status != HashStatus::Ready) { ack.state = "failed"; return ack; }
    if (family_of(entry->kind) != ModelFamily::SDXL) {
        // Non-SDXL families have no host-only load path today (their masters
        // are built in-lane), so there is nothing here to get ready — and an
        // "unsupported" hint must not linger as drain demand for a family the
        // bot's own `demand` frame already describes. Not registered.
        ack.state = "unsupported";
        return ack;
    }
    const std::string fam(family_to_string(family_of(entry->kind)));
    {
        std::lock_guard lk(mu_);
        prune_hints_locked_();
        hints_[hint_id] = Hint{entry->name, fam,
            std::chrono::steady_clock::now()
                + std::chrono::milliseconds(std::clamp(ttl_ms, 1000, 600000))};
    }
    const auto pr = probe_sdxl(*entry, /*kick=*/true, "hint");
    bool will_get_ready = true;
    switch (pr.kind) {
        case ProbeKind::Warm:           ack.state = "warm";      break;
        case ProbeKind::Loading:        ack.state = "loading";   ack.eta_ms = pr.eta_ms; break;
        case ProbeKind::Cold: {
            // The probe answered Cold BEFORE its own kick pumped, and that pump
            // usually starts the read on the spot. "queued" for a read already
            // moving bytes told the bot's idle-burrow rule that nobody was
            // reading, and it asked a second, idle burrow for the same file;
            // the frame pump_once_ fires corrected that, but only after the
            // bot's next pass. Answer what is true now: loading, with the
            // running read's own remaining ETA.
            std::lock_guard lk(mu_);
            if (auto it = inflight_.find(entry->name); it != inflight_.end()) {
                ack.state  = "loading";
                ack.eta_ms = remaining_eta_locked_(it->second,
                                                   static_cast<std::size_t>(entry->size_bytes));
            } else {
                ack.state  = "queued";
                ack.eta_ms = pr.eta_ms;
            }
            break;
        }
        case ProbeKind::FailedRecently: ack.state = "failed";    will_get_ready = false; break;
        case ProbeKind::HostFull:       ack.state = "host_full"; will_get_ready = false; break;
        default:                        ack.state = "unsupported"; will_get_ready = false; break;
    }
    if (!will_get_ready) {
        // The ack tells the bot this burrow will NOT get ready for the job on
        // its own (it drops us from its asked set and asks elsewhere at once).
        // A hint left registered anyway is drain demand for a read that cannot
        // start here: an Image card would drain toward the family for nothing
        // for the whole ttl. Withdraw it; the bot re-hints if it comes back.
        std::lock_guard lk(mu_);
        if (auto it = hints_.find(hint_id); it != hints_.end() && it->second.stem == entry->name)
            hints_.erase(it);
    }
    return ack;
}

bool HostWarmer::cancel_hint(const std::string& hint_id) {
    std::string stem;
    {
        std::lock_guard lk(mu_);
        auto it = hints_.find(hint_id);
        if (it == hints_.end()) return false;
        stem = it->second.stem;
        hints_.erase(it);
        // Drop an UNSTARTED hint-origin read when no other hint or claim wants
        // it; a read already in flight finishes (bounded, one file) and lands
        // as an ordinary warm entry the pool's LRU governs.
        bool still_wanted = false;
        for (const auto& [id, h] : hints_) if (h.stem == stem) { still_wanted = true; break; }
        if (!still_wanted)
            for (auto pit = pending_.begin(); pit != pending_.end(); ++pit)
                if (pit->stem == stem && pit->reason == "hint") { pending_.erase(pit); break; }
    }
    return true;
}

int HostWarmer::hinted_demand(std::string_view family) const {
    std::lock_guard lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    int n = 0;
    for (const auto& [id, h] : hints_)
        if (h.deadline > now && h.family == family) ++n;
    return n;
}

bool HostWarmer::hinted(std::string_view stem) const {
    std::lock_guard lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    for (const auto& [id, h] : hints_)
        if (h.deadline > now && h.stem == stem) return true;
    return false;
}

HostWarmer::Probe HostWarmer::probe_sdxl(const ModelEntry& entry, bool kick,
                                         std::string_view reason) {
    Probe pr;
    if (entry.status != HashStatus::Ready || family_of(entry.kind) != ModelFamily::SDXL) {
        pr.kind = ProbeKind::Unsupported;
        return pr;
    }
    if (!ModelCache::initialised()) { pr.kind = ProbeKind::Unsupported; return pr; }
    const ContentKey key = disp_.warm_sdxl_checkpoint_key(entry);
    auto& pool = ModelCache::system().pool_for(key.type());
    if (auto m = pool.get(key)) {
        pr.kind   = ProbeKind::Warm;
        pr.master = std::move(m);
        return pr;
    }
    const std::size_t bytes = static_cast<std::size_t>(entry.size_bytes);
    {
        std::lock_guard lk(mu_);
        if (auto it = inflight_.find(entry.name); it != inflight_.end()) {
            pr.kind   = ProbeKind::Loading;
            pr.eta_ms = remaining_eta_locked_(it->second, bytes);
            return pr;
        }
        if (failed_recently_locked_(entry.name)) { pr.kind = ProbeKind::FailedRecently; return pr; }
    }
    // A produce another thread owns (a job's prep) is "loading" too — the
    // pool's single-flight latch is the source of truth for that.
    if (pool.producing(key)) {
        std::lock_guard lk(mu_);
        pr.kind   = ProbeKind::Loading;
        pr.eta_ms = eta_ms_locked_(bytes, 0);
        return pr;
    }
    // ADMISSION for a claim/hint read protects ONLY the masters live jobs hold
    // (can_admit's own use_count test) — never the bot's wanted set. This
    // probe answers for a REAL job (a claim, or a job the bot is holding for
    // this burrow), and the map is a preference: it orders the pool's victims
    // (evict_to_fit_ takes unwanted entries first, then least-wanted), it does
    // not veto work. Protecting the wanted set here turned a pool full of idle
    // wanted masters into a spurious HostFull for every unmapped model. Only
    // the MAP prefetch in pump() protects the wanted set (a forecast must not
    // evict what the bot values more than the thing it prefetches). A pool
    // that cannot hold this beside live jobs' masters answers HostFull, which
    // means only "no read can START here". The claim gate ACCEPTS anyway
    // (owner ruling 2026-09-03) and the job's own prep makes room for its bag;
    // the hint ack still reports host_full as INFORMATION for the bot's policy.
    const bool fits = pool.can_admit(bytes, {});
    if (!fits) { pr.kind = ProbeKind::HostFull; return pr; }
    {
        std::lock_guard lk(mu_);
        // RE-CHECK UNDER THIS HOLD. The in-flight test above and this queue
        // are two acquisitions with a pool probe and a can_admit between them,
        // and a concurrent pump can move the stem to inflight_ in that gap.
        // Queuing it again left a duplicate pending entry behind a read already
        // running; the entry survived the read, and when that read FAILED it
        // started one immediate retry past failed_ (the pending FIFO is never
        // checked against it). The honest answer now is Loading, with the
        // running read's own ETA.
        if (auto it = inflight_.find(entry.name); it != inflight_.end()) {
            pr.kind   = ProbeKind::Loading;
            pr.eta_ms = remaining_eta_locked_(it->second, bytes);
            return pr;
        }
        pr.kind   = ProbeKind::Cold;
        pr.eta_ms = eta_ms_locked_(bytes, pending_.size() + inflight_.size());
        if (kick) queue_front_(entry.name, std::string(reason));
    }
    if (kick) pump();
    return pr;
}

void HostWarmer::pump() {
    auto* drv = scheduler_driver_instance();
    if (!drv || !ModelCache::initialised()) return;
    {
        std::lock_guard lk(mu_);
        // IDLE FAST PATH: this runs once per scheduler tick (~20 ms). With
        // nothing queued and no live PREFETCH list there is nothing to start,
        // so do not take the pool mutex for the entry snapshot below every
        // tick. A fresh map whose entries are all video stems (a video-only
        // host) is a rank list, not a prefetch list: it starts nothing here.
        if (pending_.empty() && (prefetch_.empty() || !map_fresh_locked_())) return;
        // ONE RUNNER. Four thread classes call this (scheduler tick, the WS
        // thread's map/hint frames, producer threads via the insert hook, a
        // refused claim's kick) and mu_ is released between the candidate
        // snapshot and the inflight_ insert — a window holding a registry
        // lookup, two stats, a pool probe and can_admit. Two pumps in that
        // window both pick the same stem, both take a warm permit and both
        // spawn run_warm_: two reserve_host pre-commits drive evict_to_fit_ for
        // 2x one file (a spurious bag eviction under exactly the pressure this
        // stack fights), the loser parks on the single-flight latch holding a
        // permit for the whole read, and reads_done_ double-counts. A caller
        // that finds a pump running flags a re-run and returns at once.
        if (pumping_) { repump_ = true; return; }
        pumping_ = true;
        repump_  = false;
    }
    struct Runner {   // clears the flag if a round THROWS; the normal exit clears it itself
        HostWarmer& w;
        bool armed = true;
        ~Runner() { if (armed) { std::lock_guard lk(w.mu_); w.pumping_ = false; } }
    } runner{*this};
    for (;;) {
        pump_once_(drv);
        std::lock_guard lk(mu_);
        if (repump_) { repump_ = false; continue; }
        // EXIT AND RELEASE UNDER ONE HOLD OF mu_. Releasing from the guard's
        // destructor re-acquired mu_ after this check, and a pump that arrived
        // in that gap flagged repump_ against a runner that was already leaving:
        // the flag was cleared unread by the next entry and the work it stood
        // for (a hint's read, a fresh map) waited for the next trigger — the
        // scheduler tick, up to 5 s on an idle burrow, exactly where a held
        // job's read should start at once.
        pumping_     = false;
        runner.armed = false;
        break;
    }
}

void HostWarmer::pump_once_(SchedulerDriver* drv) {
    // CLEAN BAGS the SDXL checkpoint pool already holds, by stem — one
    // O(entries) snapshot per pump so a fully-warm map costs no per-stem stat()
    // on every scheduler tick (the key probe below needs content_tag = two
    // stats). CLEAN BAGS ONLY — subkind Unknown, what sdxl_checkpoint_pool_key
    // mints for a clean read. The same pool holds the UNet/CLIP masters carved
    // out of a bag and the fp8 UNet master kept in RAM by design, every one
    // labelled with the checkpoint's stem, and every one OUTLIVES the bag.
    // Counting those as warm made the map skip each stem that had ever run
    // here — the models the bot ranks highest — so their next job met the
    // claim probe's exact-key Cold and the reactive path this map exists to
    // pre-empt. Same rule as warm_models (http_server, rule 3); the exact-key
    // pool probe per candidate below stays the authority.
    std::unordered_set<std::string> warm_labels;
    {
        auto& pool = ModelCache::system().pool_for(ModelType{ModelFamily::SDXL, ModelRole::Checkpoint});
        for (const auto& ei : pool.entries())
            if (ei.bytes > 0 && ei.key.ref.family == ModelFamily::SDXL
                && ei.key.ref.subkind == ModelSubkind::Unknown)
                warm_labels.insert(ei.key.ref.label);
    }
    // VIDEO FIRST. A forecast read is a 6-7 GiB pinned host read (a
    // cudaHostAlloc of the whole file, then the disk) and it is nobody's job.
    // With a card on this host sampling video, that read is pure interference
    // with accepted work the owner ranks first: measured on glucose, an H3
    // sample with the warmer reading beside it ran at 4.5 s per step; the
    // same recipe with the warmer quiet, 1.6 s. Forecasts wait for the card
    // to leave video state (the scheduler tick re-pumps within 5 s of that);
    // a claim/hint read is on behalf of a real job and is never deferred.
    bool video_busy = false;
    if (Gpus::initialised()) {
        for (Gpu* g : Gpus::instance().all())
            if (g && g->video_stages_active()) { video_busy = true; break; }
    }
    // Bounded: each iteration either starts one read or returns.
    for (int guard = 0; guard < 64; ++guard) {
        std::vector<Pending> cands;
        {
            std::lock_guard lk(mu_);
            prune_hints_locked_();
            for (const auto& p : pending_)
                if (!inflight_.count(p.stem)) cands.push_back(p);
            if (map_fresh_locked_() && !video_busy) {
                for (const auto& s : prefetch_) {
                    if (warm_labels.count(s) || inflight_.count(s) || failed_recently_locked_(s)
                        || map_unknown_.count(s) || map_displaced_.count(lower_stem(s))) continue;
                    bool queued = false;
                    for (const auto& p : pending_) if (p.stem == s) { queued = true; break; }
                    if (queued) continue;
                    cands.push_back(Pending{s, "map"});
                }
            }
        }
        if (cands.empty()) return;

        bool started = false;
        for (const auto& c : cands) {
            auto entry = disp_.registry().find_checkpoint(c.stem);
            auto drop_pending = [&] {
                std::lock_guard lk(mu_);
                for (auto it = pending_.begin(); it != pending_.end(); ++it)
                    if (it->stem == c.stem) { pending_.erase(it); break; }
            };
            if (!entry) {
                // A map stem the registry does not know is skipped until the
                // next map (set_cache_map clears the set); a pending (job-origin)
                // entry for an unknown stem is dropped as before.
                if (c.reason == "map") { std::lock_guard lk(mu_); map_unknown_.insert(c.stem); }
                drop_pending();
                continue;
            }
            if (entry->status == HashStatus::Pending || entry->status == HashStatus::Hashing) {
                disp_.registry().prioritize(entry->path);
                continue;   // stays queued; the hasher will get to it
            }
            if (entry->status != HashStatus::Ready || family_of(entry->kind) != ModelFamily::SDXL) {
                { std::lock_guard lk(mu_); failed_[entry->name] = std::chrono::steady_clock::now(); }
                drop_pending();
                continue;
            }
            const ContentKey key = disp_.warm_sdxl_checkpoint_key(*entry);
            auto& pool = ModelCache::system().pool_for(key.type());
            if (pool.get(key) || pool.producing(key)) { drop_pending(); continue; }   // already there
            // ADMISSION. A MAP read (forecast) protects what the bot ranks
            // ABOVE it: it must never evict something the bot values more than
            // the thing it prefetches — and nothing else. Protecting the WHOLE
            // wanted set turned every full pool of wanted bags into a wall: a
            // model promoted to rank 1 never fit beside ranks 2..N, `break`
            // below stopped the walk, and the map could only ever ORDER victims
            // — never re-shape the pool before work arrived, which is directive
            // 1. The protect set is exactly evict_to_fit_'s pass-2 order read
            // from this candidate's rank: unwanted first, then least-wanted,
            // stopping short of anything ranked above it.
            // A CLAIM/HINT read is on behalf of a real job and protects only the
            // masters live jobs hold (can_admit's own test) — the map still
            // ORDERS its victims, so a held job's read evicts a forecast, never
            // the reverse. Protecting the wanted set for job-origin reads
            // deferred them for as long as the pool stayed full of idle wanted
            // masters — i.e. forever under a saturated map, which is exactly
            // when the bot is holding jobs.
            const bool job_origin = c.reason != "map";
            int my_rank = 0;
            if (!job_origin) {
                std::lock_guard lk(mu_);
                if (auto rit = rank_of_.find(lower_stem(c.stem)); rit != rank_of_.end()) my_rank = rit->second;
                // The map was replaced (or lapsed) under this round and no
                // longer names the stem: a forecast for it would protect nothing
                // of the NEW map. The re-pump the replacement flagged re-walks.
                if (my_rank <= 0 || !map_fresh_locked_()) continue;
            }
            const bool fits = job_origin
                ? pool.can_admit(static_cast<std::size_t>(entry->size_bytes), {})
                : pool.can_admit(static_cast<std::size_t>(entry->size_bytes),
                                 [this, my_rank](const ContentKey& k) {
                                     const int r = wanted_rank(k);
                                     // AT or above me: keep. Ranks tie now (equal weight =
                                     // equally wanted), and a strict `<` would let a forecast
                                     // read evict its own-bucket peer, which the next tick
                                     // would then warm back over it — an oscillation the
                                     // "never warm out of rank order" break was written to
                                     // prevent. Identical behaviour under distinct ranks:
                                     // the candidate itself is not resident.
                                     return r > 0 && r <= my_rank;
                                 });
            if (!fits) {
                // Never warm out of rank order: the map stops at the first
                // entry that does not fit beside the ones ranked above it. A
                // claim/hint-origin read waits for an eviction/insert to re-pump.
                if (!job_origin) break;
                continue;
            }
            // Permit class by origin — see SchedulerDriver::try_begin_warm: a
            // forecast never takes the last lane/gate permit; a held job's read
            // competes like an accepted prep.
            // No permit of this class right now: stop. `cands` lists every
            // job-origin read (the pending FIFO) BEFORE the map entries, so a
            // declined forecast never has a held job's read queued behind it,
            // and walking the rest of the map would only repeat the same
            // decline at two stats per entry, every tick.
            if (!drv->try_begin_warm(job_origin)) return;
            WarmPermitGuard permit{drv};
            bool retired = false;
            {
                std::lock_guard lk(mu_);
                // A JOB-ORIGIN READ NOBODY WANTS ANY MORE IS NOT STARTED. Its
                // pending entry was snapshotted into `cands` above and mu_ was
                // released for the registry lookup, the pool probes and
                // can_admit; in that window cancel_hint (the job placed
                // elsewhere — the bot's first-hot-wins cancel), a lapsed hint's
                // prune, or on_pool_insert (the bag landed) can have retired
                // it. Starting it anyway read one file and evicted an idle bag
                // for a job that was gone, and listed the stem in
                // host_cache.loading as reason=hint after the daemon had
                // acknowledged the cancel. Map candidates are never queued here,
                // so there is nothing to re-check for them.
                if (job_origin) {
                    retired = true;
                    for (const auto& p : pending_)
                        if (p.stem == c.stem) { retired = false; break; }
                }
                if (!retired) {
                    Inflight inf;
                    inf.bytes   = static_cast<std::size_t>(entry->size_bytes);
                    inf.started = std::chrono::steady_clock::now();
                    inf.reason  = c.reason;
                    inf.eta_ms  = eta_ms_locked_(inf.bytes, 0);
                    inflight_[entry->name] = inf;
                    for (auto it = pending_.begin(); it != pending_.end(); ++it)
                        if (it->stem == c.stem) { pending_.erase(it); break; }
                }
            }
            if (retired) {
                // The permit guard returns it outside mu_.
                continue;
            }
            try {
                ModelEntry e = *entry;
                std::string reason = c.reason;
                std::thread([this, drv, e = std::move(e), reason = std::move(reason)]() mutable {
                    run_warm_(std::move(e), std::move(reason), *drv);
                }).detach();
                permit.driver = nullptr;   // the worker owns the granted permit
            } catch (const std::exception& ex) {
                // No thread, no read: the permit and the in-flight mark must not
                // outlive this failure. A leaked mark answers Loading to every
                // probe of this stem for the life of the process (the bot never
                // offers here again for it) and a leaked permit shrinks the
                // cpu_load lane by one. Mark it failed so the map skips it for
                // kFailedHold and a claim for it is accepted (prep-class read).
                {
                    std::lock_guard lk(mu_);
                    inflight_.erase(entry->name);
                    failed_[entry->name] = std::chrono::steady_clock::now();
                }
                spdlog::error("[host-warm] {} ({}): cannot start a read thread: {}",
                              entry->name, c.reason, ex.what());
                return;
            }
            warm_labels.insert(c.stem);   // do not re-consider it in the next iteration
            // The read is now in host_cache.loading with its ETA: advertise it
            // within one frame. The bot's hold logic skips a claim round-trip
            // to a burrow that is reading (it would only be refused) and sizes
            // its fan-out on the quoted ETA — both need the start, not just the
            // landing (which the insert hook already advertises).
            disp_.fire_status_dirty();
            started = true;
            break;
        }
        if (!started) return;
    }
}

void HostWarmer::run_warm_(ModelEntry entry, std::string reason, SchedulerDriver& driver) {
    WarmPermitGuard permit{&driver};
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    try {
        const int rank = reason == "map" ? wanted_rank(disp_.warm_sdxl_checkpoint_key(entry)) : 0;
        HostPreparationScope preparation({}, reason == "map", [this, rank](const ContentKey& key) {
            const int current = wanted_rank(key);
            return rank <= 0 || (current > 0 && current <= rank);
        });
        // No stage load context on this thread, so the producer's
        // ComponentLoadScope is inert: no queue_stages row is billed to any
        // job. The read still feeds the ETA ring (note_cold_checkpoint_read).
        (void)disp_.warm_sdxl_checkpoint_host(entry);
        ok = true;
    } catch (const std::exception& ex) {
        spdlog::warn("[host-warm] {} ({}) FAILED: {}", entry.name, reason, ex.what());
    } catch (...) {
        spdlog::warn("[host-warm] {} ({}) FAILED: unknown exception", entry.name, reason);
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard lk(mu_);
        inflight_.erase(entry.name);
        if (ok) {
            failed_.erase(entry.name);
            ++reads_done_;
            reads_ms_ += ms;
        } else {
            failed_[entry.name] = std::chrono::steady_clock::now();
        }
    }
    if (ok)
        spdlog::info("[host-warm] {} {} MiB in {:.0f} ms ({:.0f} MiB/s) reason={}",
                     entry.name, entry.size_bytes >> 20, ms,
                     ms > 0 ? (static_cast<double>(entry.size_bytes) / (1024.0 * 1024.0)) / (ms / 1000.0) : 0.0,
                     reason);
    // Release the original granting driver's permit even if HTTP teardown
    // cleared its global lookup. NOTHING after end_warm() touches this object, the
    // registry or the pool: once the counter drops, stop() may return and
    // teardown proceed while this detached thread is still running. The next
    // read is chained by the driver itself — end_warm()'s wake() re-ticks the
    // scheduler loop, and that tick pumps (SchedulerDriver::loop).
}

void HostWarmer::on_pool_insert(const ContentKey& k) {
    // CLEAN BAGS ONLY — the same rule as the warm set and the claim probe. The
    // SDXL pool fires this hook for every insert that carries the stem as its
    // label: a BAKED variant, a UNet/CLIP master carved from a bag. None of
    // those makes the stem host-warm for a claim, so none may retire a queued
    // clean read: a job's CPU bake landing while another job's hint had the
    // clean read queued behind a permit dropped that read on the floor, and
    // the held job waited for the bot's next lease refresh to re-queue it.
    if (k.ref.family != ModelFamily::SDXL || k.ref.subkind != ModelSubkind::Unknown) return;
    {
        std::lock_guard lk(mu_);
        failed_.erase(k.ref.label);
        for (auto it = pending_.begin(); it != pending_.end(); ++it)
            if (it->stem == k.ref.label) { pending_.erase(it); break; }
        // A CLEAN BAG that has landed is no longer "loading" — from THIS
        // moment, which precedes the status wake the insert hook fires next,
        // not from run_warm_'s unwind. In between, one frame listed the stem in
        // warm_models AND in host_cache.loading (eta clamped >= 500 ms), and
        // the bot skips a burrow that is reading a model whatever its warm
        // advert says — so the burrow the job had waited for was passed over
        // until the next frame. run_warm_'s own erase is then a no-op; its
        // bookkeeping (reads_done_, failed_) is untouched.
        inflight_.erase(k.ref.label);
        // Resident again, by whatever route: a later forecast displacement
        // re-marks it; nothing older than this insert should.
        map_displaced_.erase(lower_stem(k.ref.label));
    }
    pump();
}

void HostWarmer::on_pool_evict(const ContentKey& k, const ContentKey* incoming) {
    // Called UNDER THE POOL MUTEX (from evict_to_fit_'s on_evict_). pump()
    // re-enters the pool (get / producing / can_admit), so it must NOT run
    // here — the next scheduler tick (<= 5 s, usually 20 ms) re-pumps, and a
    // read that could not fit is re-checked then. The pending FIFO already
    // holds what is wanted. Taking mu_ here is the one permitted order
    // (pool mu_ -> warmer mu_).
    //
    // Record a wanted clean bag that one of OUR forecast reads displaced. The
    // attribution is exact: `incoming` is the key being admitted, and it is
    // a forecast of ours iff its stem is in flight here with reason "map". A
    // job load (claim/hint/in-lane) displacing a wanted bag is the ordinary
    // case and records nothing -- the warmer is meant to put that one back.
    if (k.ref.family != ModelFamily::SDXL || k.ref.subkind != ModelSubkind::Unknown) return;
    std::lock_guard lk(mu_);
    const std::string victim = lower_stem(k.ref.label);
    const auto vr = rank_of_.find(victim);
    const auto inf = incoming ? inflight_.find(incoming->ref.label) : inflight_.end();
    // Every clean-bag eviction is named, with its displacer: one line per
    // 6+ GiB event, and the only way to tell a rotation from honest churn
    // (a job's own checkpoint pushing a forecast out) after the fact.
    spdlog::info("[host-pool] clean bag '{}' (wanted rank {}) evicted to admit '{}' ({})",
                 k.ref.label, vr == rank_of_.end() ? 0 : vr->second,
                 incoming ? incoming->ref.label : "-",
                 inf != inflight_.end() ? inf->second.reason : "job");
    if (incoming == nullptr) return;
    if (inf == inflight_.end() || inf->second.reason != "map") {
        // A JOB pushed it out. Restoring a wanted bag behind a job's own
        // checkpoint is the honest churn the warmer exists for, bounded by
        // job arrivals -- so a job eviction lifts any forecast mark.
        map_displaced_.erase(victim);
        return;
    }
    // WANTED OR NOT. A victim outside the current map is the flapping case,
    // not the harmless one: lactose's fifth slot alternated between two
    // models, so the bag that had just dropped out was evicted as unwanted
    // (rank 0), flipped back in on the next send, and was read again --
    // 38 reads of 11 stems in twelve minutes with zero marks. The mark goes
    // on any clean bag a forecast displaces; if the bot wants it back, a
    // job will say so.
    if (map_displaced_.insert(victim).second)
        spdlog::info("[host-warm] '{}' displaced by forecast '{}' — not re-warmed by a "
                     "forecast until the map's set changes",
                     k.ref.label, incoming->ref.label);
}

nlohmann::json HostWarmer::snapshot_json() const {
    // READS A JOB OWNS. The SDXL checkpoint pool's single-flight latch is in
    // flight for a job's own load prep (an accepted-cold claim — an old bot, or
    // the bot's force backstop) and for a reactive in-lane load, neither of
    // which this warmer started — yet each is a clean-bag read that has
    // STARTED on this host, and the bot's hold logic keys "some asked burrow
    // is reading" on loading[] (a hinted burrow whose read is another job's
    // prep acked "loading" and then showed nothing here, so the bot's
    // idle-burrow rule asked a second burrow for the same file). Listed as
    // reason "prep", deduped against the warmer's own reads (pool produces
    // too) under mu_ below. Clean bags only, like everything else here.
    // Resolved OUTSIDE mu_: the pool and the registry are never taken under it.
    struct Producing { std::string stem; std::size_t bytes; };
    std::vector<Producing> producing;
    if (ModelCache::initialised()) {
        auto& pool = ModelCache::system().pool_for(
            ModelType{ModelFamily::SDXL, ModelRole::Checkpoint});
        for (const auto& k : pool.producing_keys()) {
            if (k.ref.family != ModelFamily::SDXL || k.ref.subkind != ModelSubkind::Unknown) continue;
            std::size_t bytes = 0;
            if (auto entry = disp_.registry().find_checkpoint(k.ref.label))
                bytes = static_cast<std::size_t>(entry->size_bytes);
            producing.push_back(Producing{k.ref.label, bytes});
        }
    }
    nlohmann::json out;
    {
        std::lock_guard lk(mu_);
        out["map_seq"]   = map_seq_;
        out["map_fresh"] = map_fresh_locked_();
        out["map_size"]  = map_order_.size();
        nlohmann::json loading = nlohmann::json::array();
        const auto now = std::chrono::steady_clock::now();
        for (const auto& [stem, inf] : inflight_) {
            nlohmann::json e;
            e["model"]  = stem;
            e["reason"] = inf.reason;
            e["eta_ms"] = remaining_eta_locked_(inf, inf.bytes);
            loading.push_back(std::move(e));
        }
        for (const auto& p : producing) {
            if (inflight_.count(p.stem)) continue;   // the warmer's own read, listed above
            nlohmann::json e;
            e["model"]  = p.stem;
            e["reason"] = "prep";
            // The produce's start is not known here: quote the full read (the
            // same answer probe_sdxl gives for a latch another thread owns).
            e["eta_ms"] = eta_ms_locked_(p.bytes, 0);
            loading.push_back(std::move(e));
        }
        out["loading"] = std::move(loading);
        nlohmann::json pend = nlohmann::json::array();
        std::size_t ahead = inflight_.size();
        for (const auto& p : pending_) {
            nlohmann::json e;
            e["model"]  = p.stem;
            e["reason"] = p.reason;
            e["eta_ms"] = eta_ms_locked_(0, ahead);   // unknown bytes here: 0 unless the op series speaks
            pend.push_back(std::move(e));
            ++ahead;
        }
        out["pending"] = std::move(pend);
        nlohmann::json hints = nlohmann::json::array();
        for (const auto& [id, h] : hints_) {
            if (h.deadline <= now) continue;
            nlohmann::json e;
            e["id"]     = id;
            e["model"]  = h.stem;
            e["family"] = h.family;
            hints.push_back(std::move(e));
        }
        out["hints"] = std::move(hints);
        nlohmann::json failed = nlohmann::json::array();
        for (const auto& [stem, at] : failed_)
            if (now - at < kFailedHold) failed.push_back(stem);
        out["failed"] = std::move(failed);
        out["reads_done"] = reads_done_;
        out["reads_ms"]   = static_cast<std::int64_t>(reads_ms_);
        out["read_rate_bytes_per_ms"] = ring_bytes_per_ms();
    }
    // The SDXL checkpoint pool itself: budget, residency, and every entry with
    // its in-use / wanted flags, so the bot can size its map to the pool
    // (K = floor(max/median) - lanes) and see what its map achieved.
    if (ModelCache::initialised()) {
        auto& pool = ModelCache::system().pool_for(
            ModelType{ModelFamily::SDXL, ModelRole::Checkpoint});
        nlohmann::json p;
        p["id"]             = pool.id();
        const auto capacity = pool.capacity_snapshot();
        // The bot uses max_bytes / median_entry_bytes to size its forecast
        // cache map. Preserve that retention target, not the entire domain.
        p["max_bytes"] = capacity.retention_target_bytes;
        p["retention_target_bytes"] = capacity.retention_target_bytes;
        p["resident_bytes"] = capacity.pool_resident_bytes;
        p["pending_bytes"] = capacity.pool_pending_bytes;
        p["domain_limit_bytes"] = capacity.limit_bytes;
        p["domain_resident_bytes"] = capacity.resident_bytes;
        p["domain_pending_bytes"] = capacity.pending_bytes;
        nlohmann::json entries = nlohmann::json::array();
        std::vector<std::size_t> sizes;
        for (const auto& ei : pool.entries()) {
            if (ei.bytes == 0) continue;
            const bool bake = ei.key.ref.subkind == ModelSubkind::Bake;
            const bool bag  = ei.key.ref.family == ModelFamily::SDXL
                           && ei.key.ref.subkind == ModelSubkind::Unknown;
            nlohmann::json e;
            e["model"]  = ei.key.ref.label;
            e["bytes"]  = ei.bytes;
            e["in_use"] = ei.in_use;
            e["wanted"] = wanted_rank(ei.key);
            e["bake"]   = bake;
            // A UNet/CLIP master carved from a bag (shares its slices) or the
            // fp8 UNet master kept beside it — labelled with the stem, but not
            // a bag: neither makes the stem host-warm for a claim.
            e["component"] = !bake && !bag;
            e["idle_s"] = ei.idle_s;
            entries.push_back(std::move(e));
            // The median the bot sizes its map by is the median CLEAN BAG: that
            // is what one map entry costs the pool. Component masters (a CLIP-L
            // master is ~250 MiB) dragged it down and inflated K past what the
            // pool holds — a map longer than the pool by construction.
            if (bag) sizes.push_back(ei.bytes);
        }
        p["entries"] = std::move(entries);
        std::size_t median = 0;
        if (!sizes.empty()) {
            std::sort(sizes.begin(), sizes.end());
            median = sizes[sizes.size() / 2];
        }
        p["median_entry_bytes"] = median;
        out["pool"] = std::move(p);
    }
    return out;
}

}  // namespace foxburrow
