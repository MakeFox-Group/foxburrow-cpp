#include "foxburrow/host_warmer.hpp"

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/model_type.hpp"
#include "foxburrow/scheduler_driver.hpp"
#include "foxburrow/sdxl_components.hpp"
#include "foxburrow/traffic_stats.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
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

// A read that failed recently is not re-kicked for this long; the next CLAIM
// for it is accepted instead, so the job fails through its prep with the real
// error class rather than looping on an ETA forever.
constexpr auto kFailedHold = std::chrono::seconds(60);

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

void HostWarmer::queue_front_(const std::string& stem, const std::string& reason) {
    // Claim/hint-origin reads go ahead of map reads: a real job is waiting on
    // them. Deduped: one entry per stem, the earliest reason wins.
    for (const auto& p : pending_) if (p.stem == stem) return;
    pending_.push_front(Pending{stem, reason});
}

HostWarmer::MapAck HostWarmer::set_cache_map(std::uint64_t seq, int ttl_ms,
                                            const std::vector<MapEntry>& ranked) {
    MapAck ack;
    std::vector<std::string> order;
    std::unordered_map<std::string, int> rank, weight;
    order.reserve(ranked.size());
    // Resolve outside mu_: the registry has its own lock and must never be
    // taken under ours (pool mu_ -> warmer mu_ is the only order this class
    // participates in, and the registry is taken under neither).
    for (const auto& e : ranked) {
        auto entry = disp_.registry().find_checkpoint(e.stem);
        if (!entry || entry->status != HashStatus::Ready
            || family_of(entry->kind) != ModelFamily::SDXL) {
            // Not hashed yet is not "ignored forever": ask the hasher to get
            // to it, and the bot's next map (lease/3 later) finds it Ready.
            if (entry && (entry->status == HashStatus::Pending
                          || entry->status == HashStatus::Hashing))
                disp_.registry().prioritize(entry->path);
            ++ack.ignored;
            continue;
        }
        if (rank.count(entry->name)) { ++ack.ignored; continue; }   // duplicate stem
        rank[entry->name]   = static_cast<int>(order.size()) + 1;
        weight[entry->name] = e.weight;
        order.push_back(entry->name);
        ++ack.accepted;
    }
    {
        std::lock_guard lk(mu_);
        map_seq_    = seq;
        map_ttl_ms_ = ttl_ms;
        map_at_     = std::chrono::steady_clock::now();
        map_order_  = std::move(order);
        rank_of_    = std::move(rank);
        weight_of_  = std::move(weight);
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
    auto it = rank_of_.find(k.ref.label);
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
    switch (pr.kind) {
        case ProbeKind::Warm:           ack.state = "warm";      break;
        case ProbeKind::Loading:        ack.state = "loading";   ack.eta_ms = pr.eta_ms; break;
        case ProbeKind::Cold:           ack.state = "queued";    ack.eta_ms = pr.eta_ms; break;
        case ProbeKind::FailedRecently: ack.state = "failed";    break;
        case ProbeKind::HostFull:       ack.state = "host_full"; break;
        default:                        ack.state = "unsupported"; break;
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
    const ContentKey key = sdxl_checkpoint_pool_key(ModelFamily::SDXL, entry.path, "");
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
            pr.kind = ProbeKind::Loading;
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - it->second.started).count();
            const int total = it->second.eta_ms > 0 ? it->second.eta_ms : eta_ms_locked_(bytes, 0);
            pr.eta_ms = total > 0 ? std::max(500, static_cast<int>(total - elapsed)) : 0;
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
    // that cannot hold this beside live jobs' masters answers HostFull and the
    // claim gate turns that into a routed-around refusal.
    const bool fits = pool.can_admit(bytes, {});
    if (!fits) { pr.kind = ProbeKind::HostFull; return pr; }
    pr.kind = ProbeKind::Cold;
    {
        std::lock_guard lk(mu_);
        pr.eta_ms = eta_ms_locked_(bytes, pending_.size() + inflight_.size());
        if (kick) queue_front_(entry.name, std::string(reason));
    }
    if (kick) pump();
    return pr;
}

void HostWarmer::pump() {
    auto* drv = scheduler_driver_instance();
    if (!drv || !ModelCache::initialised()) return;
    // IDLE FAST PATH: this runs once per scheduler tick (~20 ms). With nothing
    // queued and no live map there is nothing to start, so do not take the
    // pool mutex for the entry snapshot below every tick.
    {
        std::lock_guard lk(mu_);
        if (pending_.empty() && !map_fresh_locked_()) return;
    }
    // What the SDXL checkpoint pool already holds, by label — one O(entries)
    // snapshot per pump so a fully-warm map costs no per-stem stat() on every
    // scheduler tick (the key probe below needs content_tag = two stats).
    std::unordered_set<std::string> warm_labels;
    {
        auto& pool = ModelCache::system().pool_for(ModelType{ModelFamily::SDXL, ModelRole::Checkpoint});
        for (const auto& ei : pool.entries())
            if (ei.bytes > 0 && ei.key.ref.subkind != ModelSubkind::Bake)
                warm_labels.insert(ei.key.ref.label);
    }
    // Bounded: each iteration either starts one read or returns.
    for (int guard = 0; guard < 64; ++guard) {
        std::vector<Pending> cands;
        {
            std::lock_guard lk(mu_);
            prune_hints_locked_();
            for (const auto& p : pending_)
                if (!inflight_.count(p.stem)) cands.push_back(p);
            if (map_fresh_locked_()) {
                for (const auto& s : map_order_) {
                    if (warm_labels.count(s) || inflight_.count(s) || failed_recently_locked_(s)) continue;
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
            if (!entry) { drop_pending(); continue; }
            if (entry->status == HashStatus::Pending || entry->status == HashStatus::Hashing) {
                disp_.registry().prioritize(entry->path);
                continue;   // stays queued; the hasher will get to it
            }
            if (entry->status != HashStatus::Ready || family_of(entry->kind) != ModelFamily::SDXL) {
                { std::lock_guard lk(mu_); failed_[entry->name] = std::chrono::steady_clock::now(); }
                drop_pending();
                continue;
            }
            const ContentKey key = sdxl_checkpoint_pool_key(ModelFamily::SDXL, entry->path, "");
            auto& pool = ModelCache::system().pool_for(key.type());
            if (pool.get(key) || pool.producing(key)) { drop_pending(); continue; }   // already there
            // ADMISSION. A MAP read (forecast) protects the wanted set: it must
            // never evict what the bot values more than the thing it prefetches.
            // A CLAIM/HINT read is on behalf of a real job and protects only the
            // masters live jobs hold (can_admit's own test) — the map still
            // ORDERS its victims (unwanted first, then least-wanted), so a held
            // job's read evicts a forecast, never the reverse. Protecting the
            // wanted set for job-origin reads deferred them for as long as the
            // pool stayed full of idle wanted masters — i.e. forever under a
            // saturated map, which is exactly when the bot is holding jobs.
            const bool job_origin = c.reason != "map";
            const bool fits = job_origin
                ? pool.can_admit(static_cast<std::size_t>(entry->size_bytes), {})
                : pool.can_admit(static_cast<std::size_t>(entry->size_bytes),
                                 [this](const ContentKey& k) { return wanted_rank(k) > 0; });
            if (!fits) {
                // Never warm out of rank order: the map stops at the first
                // entry that does not fit beside the more-wanted ones. A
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
            {
                std::lock_guard lk(mu_);
                Inflight inf;
                inf.bytes   = static_cast<std::size_t>(entry->size_bytes);
                inf.started = std::chrono::steady_clock::now();
                inf.reason  = c.reason;
                inf.eta_ms  = eta_ms_locked_(inf.bytes, 0);
                inflight_[entry->name] = inf;
                for (auto it = pending_.begin(); it != pending_.end(); ++it)
                    if (it->stem == c.stem) { pending_.erase(it); break; }
            }
            ModelEntry e = *entry;
            std::string reason = c.reason;
            std::thread([this, e = std::move(e), reason = std::move(reason)]() mutable {
                run_warm_(std::move(e), std::move(reason));
            }).detach();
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

void HostWarmer::run_warm_(ModelEntry entry, std::string reason) {
    auto* drv = scheduler_driver_instance();
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    try {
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
    // Release the permit (wake first, then decrement — the drain in stop()
    // gates on the counter). NOTHING after end_warm() touches this object, the
    // registry or the pool: once the counter drops, stop() may return and
    // teardown proceed while this detached thread is still running. The next
    // read is chained by the driver itself — end_warm()'s wake() re-ticks the
    // scheduler loop, and that tick pumps (SchedulerDriver::loop).
    if (drv) drv->end_warm();
}

void HostWarmer::on_pool_insert(const ContentKey& k) {
    {
        std::lock_guard lk(mu_);
        failed_.erase(k.ref.label);
        for (auto it = pending_.begin(); it != pending_.end(); ++it)
            if (it->stem == k.ref.label) { pending_.erase(it); break; }
    }
    pump();
}

void HostWarmer::on_pool_evict(const ContentKey&) {
    // Called UNDER THE POOL MUTEX (from evict_to_fit_'s on_evict_). pump()
    // re-enters the pool (get / producing / can_admit), so it must NOT run
    // here — the next scheduler tick (<= 5 s, usually 20 ms) re-pumps, and a
    // read that could not fit is re-checked then. Nothing else to do: the
    // pending FIFO already holds what is wanted.
}

nlohmann::json HostWarmer::snapshot_json() const {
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
            const double elapsed = std::chrono::duration<double, std::milli>(now - inf.started).count();
            const int total = inf.eta_ms > 0 ? inf.eta_ms : eta_ms_locked_(inf.bytes, 0);
            e["eta_ms"] = total > 0 ? std::max(500, static_cast<int>(total - elapsed)) : 0;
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
        p["max_bytes"]      = pool.max_bytes();
        p["resident_bytes"] = pool.resident_bytes();
        nlohmann::json entries = nlohmann::json::array();
        std::vector<std::size_t> sizes;
        for (const auto& ei : pool.entries()) {
            if (ei.bytes == 0) continue;
            nlohmann::json e;
            e["model"]  = ei.key.ref.label;
            e["bytes"]  = ei.bytes;
            e["in_use"] = ei.in_use;
            e["wanted"] = wanted_rank(ei.key);
            e["bake"]   = (ei.key.ref.subkind == ModelSubkind::Bake);
            e["idle_s"] = ei.idle_s;
            entries.push_back(std::move(e));
            if (ei.key.ref.subkind != ModelSubkind::Bake) sizes.push_back(ei.bytes);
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
