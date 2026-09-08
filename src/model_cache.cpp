#include "foxburrow/model_cache.hpp"

#include <unordered_set>   // declined-victim skip set (r3 B3)

#include "foxburrow/gpus.hpp"   // evict_to_fit_ debits device copies via the ledger

#include "foxburrow/model_loader_gate.hpp"   // cold-load concurrency permit

#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// ModelPool
// ---------------------------------------------------------------------------

ModelPool::ModelPool(PoolId id, std::size_t size_bytes, bool forever)
    : id_(std::move(id)), max_bytes_(size_bytes), forever_(forever) {}

void ModelPool::set_on_evict(OnEvict cb) {
    std::lock_guard lk(mu_);
    on_evict_ = std::move(cb);
}

void ModelPool::set_priority_lookup(std::function<double(ModelType)> f) {
    std::lock_guard lk(mu_);
    priority_of_ = std::move(f);
}

void ModelPool::set_wanted_lookup(std::function<int(const ContentKey&)> f) {
    std::lock_guard lk(mu_);
    wanted_of_ = std::move(f);
}

void ModelPool::set_on_insert(OnInsert cb) {
    std::lock_guard lk(mu_);
    on_insert_ = std::move(cb);
}

bool ModelPool::producing(const ContentKey& k) const {
    std::lock_guard lk(mu_);
    return inflight_.count(k) > 0;
}

std::vector<ContentKey> ModelPool::producing_keys() const {
    std::lock_guard lk(mu_);
    std::vector<ContentKey> out;
    out.reserve(inflight_.size());
    for (const auto& [k, latch] : inflight_) { (void)latch; out.push_back(k); }
    return out;
}

std::shared_ptr<ModelBase> ModelPool::get(const ContentKey& k) const {
    std::lock_guard lk(mu_);
    auto it = map_.find(k);
    return it == map_.end() ? nullptr : it->second.model;
}

// Summed from the map on demand, NOT an incremental counter.
//
// The counter version charged host_bytes() at INSERT and refunded it at erase,
// which cannot see bytes that appear LATER -- and for every ComponentModel they
// do: a host master is captured during materialise (it is a D2H of what the
// family's loader produced, so it cannot exist before the first device load),
// long after the pool inserted the master at zero. Measured: the Anima VAE
// master reported 423-MiB-class content while its pool total read 0.00 GiB.
//
// It is also the same drift hazard live_kind_counts and live_lane_counts were
// written to avoid: an incremental byte counter leaks whenever one path forgets
// to refund, and a pool that believes it is fuller than it is evicts forever.
// Entries number in the tens and host_bytes() is a load (Weights::bytes() is
// computed once at finalize), so summing is cheap and cannot drift.
std::size_t ModelPool::resident_bytes_locked_() const {
    // Sum DISTINCT host allocations, not per-entry host_bytes(). Several entries
    // can keep one allocation alive -- an SDXL checkpoint bag and the CLIP/UNet
    // masters carved out of it -- and summing each entry's own view would charge
    // those bytes once per holder. Deduping by pointer identity makes the total
    // exactly the resident host RAM this pool is responsible for.
    std::size_t n = 0;
    std::unordered_set<const void*> seen;
    for (const auto& [k, e] : map_) {
        (void)k;
        if (!e.model) continue;
        e.model->for_each_host_alloc([&](const void* p, std::size_t bytes) {
            if (p && seen.insert(p).second) n += bytes;
        });
    }
    return n;
}

void ModelPool::trim_to_budget(const ContentKey* keep) {
    std::unique_lock lk(mu_);
    evict_to_fit_(0, lk, keep);
}

std::size_t ModelPool::resident_bytes() const {
    std::lock_guard lk(mu_);
    return resident_bytes_locked_();
}

std::size_t ModelPool::entry_count() const {
    std::lock_guard lk(mu_);
    return map_.size();
}

bool ModelPool::would_overflow(std::size_t bytes) const {
    return !can_admit(bytes, {});
}

bool ModelPool::can_admit(std::size_t bytes, const Protect& protect) const {
    std::lock_guard lk(mu_);
    if (max_bytes_ == 0) return true;
    // pending_: bytes promised to producers still building. A forever pool that
    // "fits" only because two in-flight masters have not inserted yet is a pool
    // that is about to fail its own guarantee.
    const std::size_t resident = resident_bytes_locked_();
    if (resident + pending_ + bytes <= max_bytes_) return true;
    if (forever_) return false;         // nothing is evictable, by definition
    // WHAT IS ACTUALLY EVICTABLE, not "everything".
    //
    // The old would_overflow answered `bytes > max_bytes_` -- "would it fit on
    // an empty pool" -- which is true only in a world where every resident
    // master can be dropped. Masters a RUNNING JOB still holds cannot: the
    // pool's own reference is one, so a use_count above 1 means someone outside
    // is using it, and evict_to_fit_ refuses to touch those. Entries the caller
    // protects (the bot's wanted set, for a forecast read) are unevictable for
    // the same purpose.
    //
    // Answering the wrong question here is how a burrow accepts work it cannot
    // hold. Prod, sucrose (125 GiB RAM, 16 GiB available): a job was admitted,
    // then re-read its 6.5 GiB checkpoint at EVERY stage because the pool could
    // not keep it -- 15.8 s of a 17.5 s job. Refusing at admission sends that
    // job to a burrow with room, which is what capacity classes are for.
    //
    // DEDUP BY ALLOCATION, in the SAME direction resident_bytes_locked_ dedups:
    // first pin every allocation an unevictable entry reaches (the held bag's
    // four slices), then count an evictable entry's allocation only if no
    // unevictable entry also holds it. An idle UNet master carved from a held
    // bag frees nothing when evicted, so it must not be counted.
    //
    // IN USE ON A CARD IS UNEVICTABLE TOO. evict_to_fit_ asks every card that
    // holds a copy of its victim to unload it BEFORE erasing the master, and a
    // card DECLINES while the copy's row is pinned (a stage between its load
    // pin and its forward) or a pipeline still holds the module (mid-forward:
    // holders_on() > 0, the unload hook's own test). A declined master survives
    // the pass and its host bytes stay. use_count does not see that state: the
    // pipeline adopts the INNER torch holder, so the pool's outer pointer stays
    // unique. The held bag pins its own four slices, but a master whose
    // allocation is NOT one of them was counted evictable while it could not
    // be evicted: the fp8 UNet form (the bf16 slice leaves the UNet master at
    // promotion), a content-shared CLIP whose slice came from an earlier
    // checkpoint's bag, a baked UNet whose bag lives in the Bake pool. Same
    // probes and the same lock order as evict_to_fit_ (pool mu_ -> the model's
    // copies mutex / the card's residency lock; both are leaves). Idle copies
    // grant — SDXLPipeline::HandleScope releases every stage's handles on exit
    // — so this pins only what a running stage is reading, while it reads.
    std::vector<Gpu*> cards;
    if (Gpus::initialised()) cards = Gpus::instance().all();
    auto in_use_on_device = [&](const ModelBase& m) {
        for (Gpu* g : cards) {
            if (!g) continue;
            const auto tok = m.device_token_on(*g);
            if (!tok) continue;
            if (g->model_pinned(tok) || m.holders_on(*g) > 0) return true;
        }
        return false;
    };
    auto unevictable = [&](const ContentKey& k, const std::shared_ptr<ModelBase>& m) {
        return m.use_count() > 1 || (protect && protect(k)) || in_use_on_device(*m);
    };
    // One pass per entry: the device probe costs two locks per resident card,
    // so each entry is classified once and its allocations sorted by that.
    std::unordered_set<const void*> pinned;
    std::vector<const ModelBase*> evictable_entries;
    for (const auto& [k, e] : map_) {
        if (!e.model) continue;
        if (unevictable(k, e.model)) {
            e.model->for_each_host_alloc([&](const void* p, std::size_t) {
                if (p) pinned.insert(p);
            });
        } else if (e.model->host_bytes() != 0) {   // a zero-byte entry frees nothing (evict_to_fit_ skips it too)
            evictable_entries.push_back(e.model.get());
        }
    }
    std::size_t evictable = 0;
    std::unordered_set<const void*> seen;
    for (const ModelBase* m : evictable_entries) {
        m->for_each_host_alloc([&](const void* p, std::size_t b) {
            if (p && !pinned.count(p) && seen.insert(p).second) evictable += b;
        });
    }
    return resident + pending_ + bytes <= max_bytes_ + evictable;
}

void ModelPool::touch_lru_(const ContentKey& k) {
    auto it = map_.find(k);
    if (it == map_.end()) return;
    lru_.erase(it->second.lru);
    lru_.push_front(k);
    it->second.lru = lru_.begin();
}

void ModelPool::evict_to_fit_(std::size_t incoming, std::unique_lock<std::mutex>&,
                              const ContentKey* keep) {
    if (max_bytes_ == 0 || forever_) return;
    // Coldest first, but a type whose evict_priority is below 1 goes ahead of
    // its neighbours even when recency would tie -- that is how "baked variants
    // before clean checkpoints" and "LoRAs before UNets" become data rather
    // than a special case in the eviction code.
    // pending_ counts masters other threads are mid-produce on. Including it is
    // what makes the pre-commit mean anything: without it every concurrent
    // producer measures a budget none of them has spent yet.
    std::size_t in_use_skipped = 0;
    std::size_t declined_skipped = 0;
    // Masters whose device-copy unload DECLINED this pass (r3 B3): a live
    // module still points into a copy even though the master's outer
    // use_count is 1 (DeviceCopy holds the INNER holder). Destroying the
    // master anyway expired the unload hooks' weak self, so the surviving
    // row's NEXT retirement granted with the module live — the owner-release
    // UAF premise. Skip them like in_use_skipped.
    std::unordered_set<ContentKey, ContentKeyHash> declined;
    while (resident_bytes_locked_() + pending_ + incoming > max_bytes_ && !lru_.empty()) {
        auto victim = lru_.end();
        double worst = 1e18;
        int    worst_rank = 0;   // pass 2 only: the least-wanted rank seen so far
        in_use_skipped = 0;
        declined_skipped = 0;
        // TWO-PASS VICTIM SELECTION under the bot's cache map. Pass 1 scores only
        // entries the map does NOT want (rank 0), by today's prio x age x restore
        // rule. Pass 2 runs only when pass 1 found nothing that can free bytes,
        // and then takes wanted entries LEAST-WANTED FIRST (highest rank number),
        // ties by today's score. No multiplier, no constant: a wanted master is
        // still evictable when nothing else can move the loop toward its goal —
        // a preference with authority over ORDER, never a veto on accepted work.
        // With no map (or a lapsed lease) wanted_of_ answers 0 for everything and
        // pass 1 is exactly the old single scan.
        auto scan = [&](bool wanted_pass) {
        in_use_skipped = 0;
        declined_skipped = 0;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            // Two DIFFERENT skip reasons, counted apart (deep-audit ES-7):
            // conflating them made the exhaustion warning below blame
            // "running jobs still hold them" when 171 of 190 firings were
            // actually device-release DECLINES — which steered a whole
            // investigation at an admission narrative.
            if (declined.count(*it)) { ++declined_skipped; continue; }
            auto m = map_.find(*it);
            if (m == map_.end()) continue;
            // SKIP host-weightless masters. Evicting one frees ZERO host bytes,
            // so it cannot move this loop toward its goal — it just throws away
            // a master (and, since ~Model destroys copies_ directly, its device
            // copies) for nothing.
            //
            // This set is SHRINKING as engines are converted: upscale, bgremove
            // and the Anima VAE now carry real host masters and are evictable
            // here; an unconverted ComponentModel still reports 0 and is
            // skipped, which is exactly the "unconverted cannot regress"
            // property the opt-in builder was designed for. reap_dead() is what
            // gives the zero-byte ones a finite lifetime.
            if (m->second.model->host_bytes() == 0) continue;
            // Never evict the entry the caller just produced -- it is about to
            // be used, and dropping it here would guarantee an immediate
            // re-produce of the same model.
            if (keep && *it == *keep) continue;
            // NEVER EVICT A MASTER A RUNNING JOB IS STILL HOLDING.
            //
            // The pool holds exactly one reference to each master, so a
            // use_count above 1 means something OUTSIDE the pool has it -- which
            // is precisely "a job is using this right now". Evicting it does not
            // even free the bytes (the holder keeps the object alive); all it
            // does is erase the map entry, so the job's NEXT STAGE misses and
            // re-produces the same model, re-reading the safetensors file to
            // build a second copy beside the one still in RAM.
            //
            // Measured in prod on sucrose (125 GiB RAM, 16 GiB available), job
            // 31598521: ONE 600x800 image read yiffymix_v52XL THREE times --
            // 5.03 s at text_encode, 5.72 s at denoise, 5.03 s at vae_decode.
            // 15.8 s of a 17.5 s job spent re-reading a file that never left
            // memory. The scoring loop had no way to see the job.
            //
            // A pool under real pressure now evicts only genuinely idle
            // masters. The job-lifetime hold (Job::add_hold on the pool's
            // ModelBase) is what makes this rule TRUE for SDXL bags: before it,
            // the bag's outer use_count was 1 at every moment (the pipeline held
            // only the inner Checkpoint pointer), so this skip never fired for
            // the very entries it was written about. can_admit() is the
            // admission term the HP-2 note asked for.
            if (m->second.model.use_count() > 1) {
                ++in_use_skipped;
                continue;
            }
            const int rank = wanted_of_ ? wanted_of_(*it) : 0;
            if (wanted_pass ? (rank <= 0) : (rank > 0)) continue;
            const double prio = priority_of_ ? priority_of_(m->second.model->type()) : 1.0;
            // Position from the back is the recency term; priority scales it, so
            // a low-priority entry needs far less idleness to be chosen.
            const double age_rank = static_cast<double>(
                std::distance(it, lru_.end()));
            // §5.3 host-pool pricing (D26, MUST item 5): the market's
            // price = reload_cost × heat, and for a host master reload is
            // disk+parse — it scales with bytes. Without this term a
            // 9.6 GiB checkpoint that takes tens of seconds to re-produce
            // scored identically to a 234 MiB VAE that restores in a
            // blink, and the pool bought the expensive re-parse over and
            // over. log2 keeps the term bounded: ~2.2x at 234 MiB,
            // ~7.3x at 9.6 GiB — recency still dominates for genuinely
            // cold entries.
            const double restore_weight = std::log2(
                1.0 + static_cast<double>(m->second.model->host_bytes()) /
                          double(64ull << 20));
            const double score = prio * age_rank * restore_weight;
            if (!wanted_pass) {
                if (score < worst) { worst = score; victim = it; }
            } else if (rank > worst_rank || (rank == worst_rank && score < worst)) {
                worst_rank = rank; worst = score; victim = it;
            }
        }
        };
        scan(/*wanted_pass=*/false);
        if (victim == lru_.end()) scan(/*wanted_pass=*/true);
        // Nothing left that can free host bytes — stop rather than spin.
        if (victim == lru_.end()) {
            // SAY WHY, when the reason is that everything left is live. Silence
            // here reads as "the pool is simply full" when it actually means
            // "this burrow accepted more concurrent work than its host RAM can
            // hold", which is an admission problem and needs to look like one.
            if (in_use_skipped > 0)
                spdlog::warn("[host-pool] cannot free host bytes: {} master(s) skipped "
                             "because running jobs still hold them ({} more declined a "
                             "device release). The pool is oversubscribed by concurrent "
                             "jobs and this insert proceeds OVER budget by the accepted "
                             "job's own bag — by design: a burrow never refuses work it "
                             "can run. The bot's cache map and its dispatch are what "
                             "relieve this.",
                             in_use_skipped, declined_skipped);
            else if (declined_skipped > 0)
                spdlog::warn("[host-pool] cannot free host bytes: all {} remaining "
                             "candidate(s) DECLINED a device release (live modules "
                             "still point into their copies) — an eviction blocker, "
                             "not pool oversubscription.", declined_skipped);
            break;
        }
        const ContentKey k = *victim;
        auto m = map_.find(k);
        if (m != map_.end()) {
            // Release device copies through the LEDGER before dropping the last
            // reference to the master. ~Model destroys copies_ directly — no
            // drop_from, no unload hook — so the GpuLedger Entry would survive as
            // a phantom charging for VRAM nobody holds. Skipped when another
            // holder remains, since the master (and its copies) outlive us then.
            bool any_declined = false;
            if (m->second.model.use_count() == 1 && Gpus::initialised()) {
                for (Gpu* g : Gpus::instance().all()) {
                    if (!g) continue;
                    if (const auto tok = m->second.model->device_token_on(*g)) {
                        bool fg = false;
                        (void)g->unload_model(tok, &fg);
                        if (!fg) any_declined = true;
                    }
                }
            }
            // HONOUR THE DECLINE (r3 B3): erase nothing — the master and its
            // hooks must survive so the eventual real retirement is granted
            // by a live hook, not defaulted-through by an expired weak self.
            if (any_declined) {
                declined.insert(k);
                // Silent skips hid the wedge shape (r4 P-6): name the
                // survivor so a pool that can free nothing says so.
                spdlog::info("[pool '{}'] evict_to_fit: '{}' declined a "
                             "device release — skipped this pass",
                             id_, k.describe());
                continue;
            }
            map_.erase(m);
        }
        lru_.erase(victim);
        if (on_evict_) on_evict_(k, keep);
    }
}

std::size_t ModelPool::emergency_release(std::size_t want_bytes) {
    std::size_t freed = 0;
    // r4 BLOCK-1: a declined victim must not END the rescue — it is skipped
    // and the scan moves on toward WARMER entries (the walk starts at the
    // coldest, rbegin). Only an exhausted LRU exits.
    std::unordered_set<ContentKey, ContentKeyHash> declined_er;
    while (freed < want_bytes) {
        ContentKey victim_key;
        std::shared_ptr<ModelBase> victim;
        {
            std::unique_lock lk(mu_);
            if (lru_.empty()) break;
            // Coldest first, host-weightless skipped (they free nothing).
            // No priority weighting and no forever check: this is the last
            // resort and it wants bytes, not policy.
            auto victim_it = lru_.end();
            for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
                if (declined_er.count(*it)) continue;
                auto m = map_.find(*it);
                if (m == map_.end() || !m->second.model) continue;
                if (m->second.model->host_bytes() == 0) continue;
                // A master a job HOLDS frees nothing when erased (the holder
                // keeps the bytes alive) and guarantees that job a second
                // cold read of the same file beside the copy still in RAM.
                // Skip it; the rescue wants bytes, and this entry has none
                // to give.
                if (m->second.model.use_count() > 1) continue;
                victim_it = std::next(it).base();
                break;
            }
            if (victim_it == lru_.end()) break;
            victim_key = *victim_it;
            auto m = map_.find(victim_key);
            victim = m->second.model;
            const std::size_t before = resident_bytes_locked_();
            bool any_declined = false;
            if (victim.use_count() <= 2 && Gpus::initialised()) {   // map + ours
                for (Gpu* g : Gpus::instance().all()) {
                    if (!g) continue;
                    if (const auto tok = victim->device_token_on(*g)) {
                        bool fg = false;
                        (void)g->unload_model(tok, &fg);
                        if (!fg) any_declined = true;
                    }
                }
            }
            // HONOUR THE DECLINE (r3 B3) even in the last resort: a declined
            // copy has a live module in it — destroying the master here is
            // how the owner-release UAF premise was manufactured. But the
            // decline ends only THIS victim's candidacy, not the rescue
            // (r4 BLOCK-1): skip it and keep scanning colder entries.
            if (any_declined) {
                declined_er.insert(victim_key);
                spdlog::warn("[host-oom] pool '{}': victim {} declined a device "
                             "release — skipping it, scanning on",
                             id_, victim_key.describe());
                continue;
            }
            map_.erase(m);
            lru_.erase(victim_it);
            const std::size_t after = resident_bytes_locked_();
            freed += (before > after) ? before - after : 0;
        }
        spdlog::warn("[host-oom] pool '{}': emergency-evicted {} ({} MiB) — "
                     "{} MiB of {} MiB target freed",
                     id_, victim_key.describe(), victim->host_bytes() >> 20,
                     freed >> 20, want_bytes >> 20);
        if (on_evict_) on_evict_(victim_key, nullptr);
        // The master itself dies when `victim` goes out of scope here -- OUTSIDE
        // the pool lock, so its destructor (device drops, Weights free) cannot
        // deadlock against a concurrent get_or_produce.
        victim.reset();
    }
    return freed;
}

std::size_t ModelCache::emergency_release(std::size_t want_bytes) {
    std::size_t freed = 0;
    // Round-robin one victim per pool per pass so no single pool is emptied
    // while another still holds a colder, larger entry. Ends when a full pass
    // frees nothing -- every pool is empty or holds only weightless masters.
    std::unordered_set<const ModelPool*> exhausted;
    while (freed < want_bytes) {
        std::size_t this_pass = 0;
        for (auto& p : pools_) {
            if (freed >= want_bytes) break;
            if (exhausted.count(&*p)) continue;
            // Ask each pool for ONE step: pass the remaining want, but a pool
            // that has a bigger coldest entry frees more than asked -- fine.
            // A pool that freed NOTHING is done — empty, or every survivor
            // declined — and re-driving its unload hooks each pass just
            // multiplies hook traffic during a host-OOM event (r5
            // BLOCK1-RETRY-AMPLIFICATION). Drop it from later passes.
            const std::size_t got = p->emergency_release(1);
            if (got == 0) exhausted.insert(&*p);
            this_pass += got;
            freed     += got;
        }
        if (this_pass == 0) break;
    }
    return freed;
}

ModelPool::HostReservation ModelPool::reserve_host(std::size_t bytes,
                                                   const ContentKey* incoming) {
    if (bytes == 0 || max_bytes_ == 0) return {};
    std::unique_lock lk(mu_);
    // Make room for the promise the same way an insert would. A forever pool
    // never evicts, so there is nothing to make room WITH — the reservation
    // is still recorded so a future host-pool admission term can see the
    // in-flight bytes (would_overflow exists for that but has NO callers
    // today — deep-audit HP-2). THIS is where a warm read's victims fall,
    // not the insert below (by then the room is made), so the incoming key
    // travels with it or the evict callback never learns the displacer.
    if (!forever_) evict_to_fit_(bytes, lk, incoming);
    pending_ += bytes;
    return HostReservation{this, bytes};
}

ModelPool::HostReservation::~HostReservation() {
    if (!pool_) return;
    std::lock_guard lk(pool_->mu_);
    pool_->pending_ -= std::min(pool_->pending_, bytes_);
}

ModelPool::HostReservation::HostReservation(HostReservation&& o) noexcept
    : pool_(o.pool_), bytes_(o.bytes_) {
    o.pool_  = nullptr;
    o.bytes_ = 0;
}

ModelPool::HostReservation&
ModelPool::HostReservation::operator=(HostReservation&& o) noexcept {
    if (this != &o) {
        // Release what we already hold first, or moving onto a live reservation
        // leaks its bytes into pending_ for the life of the process.
        if (pool_) {
            std::lock_guard lk(pool_->mu_);
            pool_->pending_ -= std::min(pool_->pending_, bytes_);
        }
        pool_    = o.pool_;
        bytes_   = o.bytes_;
        o.pool_  = nullptr;
        o.bytes_ = 0;
    }
    return *this;
}

std::size_t ModelPool::reap_dead() {
    // A forever pool is defined by never dropping anything; reaping there would
    // contradict the one guarantee it makes.
    if (forever_) return 0;
    std::size_t reaped = 0;
    std::unique_lock lk(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        auto m = map_.find(*it);
        if (m == map_.end()) { it = lru_.erase(it); continue; }   // stale index
        const auto& model = m->second.model;
        // use_count()==1 means THIS POOL is the only owner. Anything else — a
        // pipeline mid-stage, a store handing out a master — and it is live.
        if (model.use_count() != 1 || model->host_bytes() != 0) { ++it; continue; }
        bool resident_anywhere = false;
        if (Gpus::initialised()) {
            for (Gpu* g : Gpus::instance().all()) {
                if (g && model->device_token_on(*g)) { resident_anywhere = true; break; }
            }
        }
        // A resident copy is the master's whole reason to exist: reaping it
        // would strand the ledger Entry (~Model destroys copies_ directly, with
        // no unload hook) as a phantom charging for VRAM nobody holds.
        if (resident_anywhere) { ++it; continue; }
        map_.erase(m);
        it = lru_.erase(it);
        ++reaped;
    }
    return reaped;
}

std::shared_ptr<ModelBase>
ModelPool::get_or_produce(const ContentKey& key, const Producer& produce) {
    std::shared_ptr<Latch> latch;
    bool owner = false;
    {
        std::unique_lock lk(mu_);
        if (auto it = map_.find(key); it != map_.end()) {
            touch_lru_(key);
            it->second.model->touch();
            return it->second.model;
        }
        auto f = inflight_.find(key);
        if (f == inflight_.end()) {
            latch = std::make_shared<Latch>();
            inflight_.emplace(key, latch);
            owner = true;
        } else {
            latch = f->second;
        }
    }

    if (!owner) {
        // Another thread is already producing this exact key. Wait on ITS latch,
        // not the pool mutex, so unrelated keys stay servable meanwhile.
        std::unique_lock llk(latch->mu);
        latch->cv.wait(llk, [&] { return latch->done; });
        if (latch->error) std::rethrow_exception(latch->error);
        return latch->value;
    }

    std::shared_ptr<ModelBase> made;
    std::exception_ptr err;
    bool inserted = false;
    try {
        made = produce();
        if (!made) throw std::runtime_error("model pool '" + id_ + "': producer returned null");
    } catch (...) {
        err = std::current_exception();
    }

    // EVERYTHING from here to the latch publish must be exception-safe.
    //
    // produce() is already wrapped, but the insert block below is not
    // throw-free: evict_to_fit_ now drives device unloads through the ledger,
    // and push_front / emplace / host_bytes can each throw bad_alloc. A throw
    // there skipped the publish entirely, so latch->done stayed false and every
    // same-key waiter parked in an UNTIMED wait forever — one bad_alloc during a
    // cold load wedging every runner thread that wanted that model. Capturing
    // into `err` keeps a single exit path: the latch is always published, the
    // waiters all learn what happened, and the exception still propagates here.
    try {
        std::unique_lock lk(mu_);
        inflight_.erase(key);
        if (!err && made) {
            const std::size_t bytes = made->host_bytes();
            if (forever_ && max_bytes_ > 0 && resident_bytes_locked_() + bytes > max_bytes_) {
                // A never-evict pool that fills has no safe behaviour: silently
                // pinning past the budget makes size_gib a lie, and quietly
                // evicting contradicts the whole point of declaring it forever.
                err = std::make_exception_ptr(std::runtime_error(
                    "model pool '" + id_ + "' is forever=true and full (" +
                    std::to_string(resident_bytes_locked_() / (1024 * 1024)) + " of " +
                    std::to_string(max_bytes_ / (1024 * 1024)) + " MiB) — cannot admit " +
                    key.describe() + " (" + std::to_string(bytes / (1024 * 1024)) +
                    " MiB). Raise its size_gib or move a type out of it."));
                made.reset();
            } else {
                evict_to_fit_(bytes, lk, &key);
                lru_.push_front(key);
                map_.emplace(key, Entry{made, lru_.begin()});
                made->touch();
                inserted = true;
            }
        }
    } catch (...) {
        // The key is out of inflight_ (erased first), so a later retry is not
        // blocked. Surface whichever error came first.
        if (!err) err = std::current_exception();
        made.reset();
        { std::lock_guard flk(mu_); inflight_.erase(key); }
    }

    {
        std::lock_guard llk(latch->mu);
        latch->done  = true;
        latch->value = made;
        latch->error = err;
    }
    latch->cv.notify_all();
    if (err) std::rethrow_exception(err);
    // INSERT HOOK — after the latch publish, with NO pool lock held (the hook
    // wakes the status broadcaster and re-pumps the host warmer, both of which
    // may take their own locks; pool mu_ -> theirs is the only allowed order,
    // and here we hold neither).
    if (inserted) {
        OnInsert cb;
        { std::lock_guard lk(mu_); cb = on_insert_; }
        if (cb) cb(key);
    }
    // Sweep dead masters on the COLD path only. A cold produce is the one moment
    // new masters appear, it already costs a disk load (which dwarfs an
    // O(entries) scan), and putting the sweep here keeps it off every warm get().
    // Runs with the pool mutex RELEASED -- reap_dead takes it itself.
    //
    // It cannot reap what we just made: `made`, map_ and latch->value all hold
    // it, so its use_count is >= 3 and reap_dead only takes masters this pool
    // alone owns.
    if (const std::size_t n = reap_dead(); n > 0) {
        spdlog::info("cache pool '{}': reaped {} dead master(s) — no host bytes, "
                     "no device copy, no holder", id_, n);
    }
    return made;
}

void ModelPool::erase(const ContentKey& k) {
    std::lock_guard lk(mu_);
    auto it = map_.find(k);
    if (it == map_.end()) return;
    lru_.erase(it->second.lru);
    map_.erase(it);
}

std::vector<ModelPool::EntryInfo> ModelPool::entries() const {
    std::lock_guard lk(mu_);
    std::vector<EntryInfo> out;
    out.reserve(map_.size());
    std::size_t pos = 0;
    for (const auto& k : lru_) {
        auto it = map_.find(k);
        if (it == map_.end()) continue;
        out.push_back(EntryInfo{k, it->second.model->type().name(),
                                it->second.model->host_bytes(),
                                it->second.model->idle_s(), pos++,
                                it->second.model.use_count() > 1});
    }
    return out;
}

std::shared_ptr<ModelBase> ModelPool::get_or_produce_gated(
    const ContentKey& key, const GatedProducer& gp, std::size_t estimated_host_bytes) {
    if (!gp) return nullptr;
    // Delegate so there is ONE single-flight implementation. The permit is
    // acquired inside this lambda, i.e. inside the section that only the
    // winning producer runs -- parked callers hold nothing.
    return get_or_produce(key, [this, &gp, &key, estimated_host_bytes]() -> std::shared_ptr<ModelBase> {
        auto reservation = reserve_host(estimated_host_bytes, &key);
        auto token = model_loader_gate().acquire();
        return gp([&token] { token.release(); });   // idempotent early release
    });
}

void ModelPool::snapshot_values(
    const std::function<void(const std::shared_ptr<ModelBase>&)>& fn) const {
    if (!fn) return;
    std::lock_guard lk(mu_);
    // LRU order, like entries(), so a caller that cares about recency sees the
    // same sequence both ways rather than two orderings of one pool.
    for (const auto& k : lru_) {
        auto it = map_.find(k);
        if (it == map_.end() || !it->second.model) continue;
        fn(it->second.model);
    }
}

// ---------------------------------------------------------------------------
// ModelCache
// ---------------------------------------------------------------------------

namespace {
std::unique_ptr<ModelCache>& holder() {
    static std::unique_ptr<ModelCache> h;
    return h;
}
}  // namespace

ModelCache& ModelCache::system() {
    auto& h = holder();
    if (!h) throw std::runtime_error("ModelCache::system() before init()");
    return *h;
}

bool ModelCache::initialised() noexcept { return static_cast<bool>(holder()); }

void ModelCache::init(const CachesConfig& cfg) {
    auto mc = std::unique_ptr<ModelCache>(new ModelCache());
    mc->policy_ = cfg.type_policy;
    for (const auto& pc : cfg.pools) {
        auto p = std::make_unique<ModelPool>(pc.id, pc.size_bytes, pc.forever);
        p->set_priority_lookup([raw = mc.get()](ModelType t) {
            return raw->policy_for(t).evict_priority;
        });
        for (const auto& t : pc.types) mc->by_type_[t.name()] = p.get();
        spdlog::info("cache pool '{}': {:.0f} GiB{}, {} type(s)",
                     pc.id, pc.size_bytes / 1073741824.0,
                     pc.forever ? " FOREVER (never evicts)" : "", pc.types.size());
        mc->pools_.push_back(std::move(p));
    }

    // A FAMILY AND ITS BAKES MUST SHARE A POOL.
    //
    // A baked SDXL bag's host allocation is owned by masters in TWO ModelTypes:
    // the bag itself types as "<family>-bakes", while the CLIP/UNet component
    // masters carved out of it type as "<family>". Deduping is per-pool (a pool
    // sums DISTINCT allocations across its OWN entries), so splitting those two
    // types across [cache-N] sections charges the same ~5 GiB twice -- and worse,
    // evicting the low-priority bake entry then frees roughly NOTHING, because
    // the component masters in the other pool still hold the slices.
    //
    // Refuse at parse rather than silently mis-accounting. Nothing on this fleet
    // splits them today; this makes it impossible to start a burrow that would.
    for (const auto& fam : {"sdxl", "sd15", "zimage", "flux2", "anima", "wan", "ltx", "h3"}) {
        const std::string base = fam;
        const std::string bake = base + "-bakes";
        auto b = mc->by_type_.find(base);
        auto k = mc->by_type_.find(bake);
        if (b == mc->by_type_.end() || k == mc->by_type_.end()) continue;
        if (b->second != k->second) {
            throw std::runtime_error(
                "cache pools: '" + base + "' and '" + bake + "' are in DIFFERENT pools ('" +
                b->second->id() + "' vs '" + k->second->id() + "'). A baked bag's host "
                "allocation is shared with the component masters carved from it, and pool "
                "dedup does not span pools -- split like this the same bytes are charged "
                "twice and evicting the bake frees nothing. Put both types in one pool.");
        }
    }
    holder() = std::move(mc);
}

ModelPool& ModelCache::pool(const PoolId& id) {
    for (auto& p : pools_) if (p->id() == id) return *p;
    throw std::runtime_error("ModelCache: no pool '" + id + "'");
}

ModelPool& ModelCache::pool_for(ModelType t) {
    auto it = by_type_.find(t.name());
    if (it == by_type_.end()) {
        // Unreachable via a validated config -- parse rejects any producible
        // type that no pool claims. Reaching it means a type was added to the
        // build without being added to ModelType::all().
        throw std::runtime_error("ModelCache: no pool claims type '" + t.name() +
                                 "' (add it to a [cache-N] section)");
    }
    return *it->second;
}

TypePolicy ModelCache::policy_for(ModelType t) const {
    auto it = policy_.find(t.name());
    return it == policy_.end() ? TypePolicy{} : it->second;
}

std::size_t ModelCache::host_bytes_total() const {
    std::size_t n = 0;
    for (const auto& p : pools_) n += p->resident_bytes();
    return n;
}

std::vector<ModelPool*> ModelCache::pools() {
    std::vector<ModelPool*> out;
    out.reserve(pools_.size());
    for (auto& p : pools_) out.push_back(p.get());
    return out;
}

std::shared_ptr<ModelBase> ModelCache::find(const ContentKey& key) const {
    for (const auto& p : pools_) {
        if (auto m = p->get(key)) return m;
    }
    return nullptr;
}

}  // namespace foxburrow
