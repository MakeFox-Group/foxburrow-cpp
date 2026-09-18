#include "foxburrow/model_cache.hpp"

#include <unordered_set>   // declined-victim skip set (r3 B3)

#include "foxburrow/gpus.hpp"   // evict_to_fit_ debits device copies via the ledger


#include <spdlog/spdlog.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace foxburrow {

namespace {
std::size_t checked_host_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("host allocation byte total overflow");
    return a + b;
}
}  // namespace

// ---------------------------------------------------------------------------
// ModelPool
// ---------------------------------------------------------------------------

ModelPool::ModelPool(PoolId id, std::size_t size_bytes, bool forever)
    : id_(std::move(id)), max_bytes_(size_bytes), forever_(forever),
      ledger_(std::make_shared<HostLedger>()), mu_(ledger_->mu),
      pending_(ledger_->pending), allocations_(ledger_->allocations) {}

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
    for (const auto& [identity, bytes] : allocations_) {
        seen.insert(identity);
        n = checked_host_sum(n, bytes);
    }
    for (const auto& [k, e] : map_) {
        (void)k;
        if (!e.model) continue;
        e.model->for_each_host_alloc([&](const void* p, std::size_t bytes, const void* owner) {
            if (owner && owner != ledger_.get()) return;
            if (p && seen.insert(p).second) n = checked_host_sum(n, bytes);
        });
    }
    return n;
}

std::size_t ModelPool::additional_bytes_locked_(const ModelBase& incoming) const {
    std::unordered_set<const void*> seen;
    for (const auto& [identity, bytes] : allocations_) seen.insert(identity);
    for (const auto& [key, entry] : map_) {
        if (!entry.model) continue;
        entry.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
            if (p) seen.insert(p);
        });
    }
    std::size_t bytes = 0;
    incoming.for_each_host_alloc([&](const void* p, std::size_t n, const void* owner) {
        if (owner && owner != ledger_.get()) return;
        if (p && seen.insert(p).second) bytes = checked_host_sum(bytes, n);
    });
    return bytes;
}

bool ModelPool::fits_locked_(std::size_t incoming, std::size_t credit) const {
    assert(credit <= pending_);
    if (max_bytes_ == 0) return true;
    const auto resident = resident_bytes_locked_();
    if (resident > max_bytes_) return false;
    const auto remaining = max_bytes_ - resident;
    return pending_ - credit <= remaining && incoming <= remaining - (pending_ - credit);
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
    if (resident <= max_bytes_ && pending_ <= max_bytes_ - resident &&
        bytes <= max_bytes_ - resident - pending_) return true;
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
        if (e.retiring || unevictable(k, e.model)) {
            e.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
                if (p) pinned.insert(p);
            });
        } else if (e.model->host_bytes() != 0) {   // a zero-byte entry frees nothing (evict_to_fit_ skips it too)
            evictable_entries.push_back(e.model.get());
        }
    }
    std::size_t evictable = 0;
    std::unordered_set<const void*> seen;
    for (const ModelBase* m : evictable_entries) {
        m->for_each_host_alloc([&](const void* p, std::size_t b, const void* owner) {
            if (owner && owner != ledger_.get()) return;
            if (p && !pinned.count(p) && seen.insert(p).second) evictable = checked_host_sum(evictable, b);
        });
    }
    const auto retained = resident > evictable ? resident - evictable : 0;
    return retained <= max_bytes_ && pending_ <= max_bytes_ - retained &&
           bytes <= max_bytes_ - retained - pending_;
}

void ModelPool::touch_lru_(const ContentKey& k) {
    auto it = map_.find(k);
    if (it == map_.end()) return;
    lru_.splice(lru_.begin(), lru_, it->second.lru);
}

void ModelPool::evict_to_fit_(std::size_t incoming, std::unique_lock<std::mutex>& lk,
                              const ContentKey* keep, std::size_t credit,
                              const ModelBase* prepared) {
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
    while (!fits_locked_(prepared ? additional_bytes_locked_(*prepared) : incoming, credit)
           && !lru_.empty()) {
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
            if (m == map_.end() || m->second.retiring) continue;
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
            spdlog::warn("[pool '{}'] host capacity remains unresolved: {} masters held, "
                         "{} device releases declined; preparation planning must account "
                         "for the surviving allocations", id_, in_use_skipped, declined_skipped);
            break;
        }
        const ContentKey key = *victim;
        if (!retire_locked_(key, lk, keep).removed) declined.insert(key);
    }
}

ModelPool::Retirement ModelPool::retire_locked_(
    const ContentKey& key, std::unique_lock<std::mutex>& lk, const ContentKey* incoming) {
    assert(lk.owns_lock());
    auto entry = map_.find(key);
    if (entry == map_.end() || entry->second.retiring ||
        entry->second.model.use_count() != 1) return {};
    // Copy potentially allocating metadata before publishing retirement.
    OnEvict callback = on_evict_;
    auto model = entry->second.model;
    entry->second.retiring = true;
    lk.unlock();
    bool released = true;
    try {
        if (Gpus::initialised()) {
            for (Gpu* gpu : Gpus::instance().all()) {
                if (!gpu) continue;
                if (const auto token = model->device_token_on(*gpu)) {
                    bool granted = false;
                    (void)gpu->unload_model(token, &granted);
                    if (!granted) released = false;
                }
            }
        }
    } catch (...) {
        released = false;
    }
    lk.lock();
    entry = map_.find(key);
    assert(entry != map_.end() && entry->second.model == model && entry->second.retiring);
    entry->second.retiring = false;
    // Lookups remain available during teardown. A new holder or newly installed
    // copy cancels removal; no iterator or uniqueness observation crosses unlock.
    if (released && model.use_count() == 2 && Gpus::initialised()) {
        for (Gpu* gpu : Gpus::instance().all()) {
            if (gpu && model->device_token_on(*gpu)) { released = false; break; }
        }
    }
    Retirement result;
    HostReservation cleanup;
    std::vector<std::pair<const void*, std::size_t>> bound_storage;
    if (released && model.use_count() == 2) {
        // Determine the allocations losing their last pool entry before mutation,
        // so metadata allocation failure leaves both indices intact.
        std::unordered_set<const void*> retained;
        for (const auto& [other_key, other] : map_) {
            if (&other == &entry->second || !other.model) continue;
            other.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
                if (p) retained.insert(p);
            });
        }
        std::size_t bytes = 0;
        model->for_each_host_alloc([&](const void* p, std::size_t n, const void* owner) {
            if (owner && owner != ledger_.get()) return;
            if (!p || !retained.insert(p).second) return;
            if (const auto allocation = allocations_.find(p); allocation != allocations_.end())
                bound_storage.emplace_back(p, allocation->second);
            else bytes = checked_host_sum(bytes, n);
        });
        const auto pending = checked_host_sum(pending_, bytes);
        cleanup = HostReservation{ledger_, bytes};
        pending_ = pending;
        lru_.erase(entry->second.lru);
        map_.erase(entry);
        result = {true, bytes};
    }
    lk.unlock();
    model.reset();
    // Pending storage remains visible until its actual owner has been destroyed.
    // Refund before callbacks, which may themselves enter the pool.
    cleanup = {};
    lk.lock();
    for (const auto& [identity, bytes] : bound_storage)
        if (!allocations_.count(identity)) result.bytes = checked_host_sum(result.bytes, bytes);
    lk.unlock();
    if (result.removed && callback) {
        try { callback(key, incoming); }
        catch (...) {
            try { spdlog::error("[pool '{}'] eviction observer failed for {}", id_, key.describe()); }
            catch (...) {}
        }
    }
    lk.lock();
    return result;
}

std::size_t ModelPool::emergency_release(std::size_t want_bytes) {
    std::size_t freed = 0;
    std::unordered_set<ContentKey, ContentKeyHash> declined;
    std::unique_lock lk(mu_);
    while (freed < want_bytes) {
        std::optional<ContentKey> victim;
        for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) {
            if (declined.count(*it)) continue;
            const auto entry = map_.find(*it);
            if (entry == map_.end() || entry->second.retiring || !entry->second.model ||
                entry->second.model.use_count() != 1 || entry->second.model->host_bytes() == 0)
                continue;
            victim = *it;
            break;
        }
        if (!victim) break;
        const auto result = retire_locked_(*victim, lk);
        if (!result.removed) declined.insert(*victim);
        else freed = checked_host_sum(freed, result.bytes);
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
    if (bytes == 0) return {};
    std::unique_lock lk(mu_);
    // Eviction makes one bounded pass over eligible owners. Checking and
    // publishing the promise share this lock; another producer cannot spend
    // capacity between the decision and the physical allocation it funds.
    if (!forever_) evict_to_fit_(bytes, lk, incoming);
    if (!fits_locked_(bytes))
        throw HostCapacityUnavailable(*this, id_, bytes,
            checked_host_sum(resident_bytes_locked_(), pending_), max_bytes_,
            incoming && !map_.count(*incoming) ? std::optional<ContentKey>(*incoming) : std::nullopt);
    pending_ = checked_host_sum(pending_, bytes);
    return HostReservation{ledger_, bytes};
}

ModelPool::HostReservation::~HostReservation() {
    if (!ledger_) return;
    auto ledger = ledger_;
    std::lock_guard lk(ledger->mu);
    retire_locked_();
}

void ModelPool::HostReservation::bind(const void* identity) {
    if (!identity || !ledger_) throw std::logic_error("invalid host allocation claim binding");
    std::lock_guard lock(ledger_->mu);
    if (identity_) throw std::logic_error("host allocation claim is already bound");
    if (!ledger_->allocations.emplace(identity, bytes_).second)
        throw std::logic_error("host allocation identity is already charged");
    assert(ledger_->pending >= bytes_);
    ledger_->pending -= bytes_;
    identity_ = identity;
}

void ModelPool::HostReservation::retire_locked_() noexcept {
    if (!ledger_) return;
    if (identity_) {
        [[maybe_unused]] const auto erased = ledger_->allocations.erase(identity_);
        assert(erased == 1);
    } else {
        assert(ledger_->pending >= bytes_);
        ledger_->pending -= bytes_;
    }
    ledger_.reset();
    bytes_ = 0;
    identity_ = nullptr;
}

ModelPool::HostReservation::HostReservation(HostReservation&& o) noexcept
    : ledger_(o.ledger_), bytes_(o.bytes_), identity_(o.identity_) {
    o.ledger_.reset();
    o.bytes_ = 0;
    o.identity_ = nullptr;
}

ModelPool::HostReservation&
ModelPool::HostReservation::operator=(HostReservation&& o) noexcept {
    if (this != &o) {
        // Release what we already hold first, or moving onto a live reservation
        // leaks its bytes into pending_ for the life of the process.
        if (ledger_) {
            auto ledger = ledger_;
            std::lock_guard lk(ledger->mu);
            retire_locked_();
        }
        ledger_    = o.ledger_;
        bytes_   = o.bytes_;
        identity_ = o.identity_;
        o.ledger_.reset();
        o.bytes_ = 0;
        o.identity_ = nullptr;
    }
    return *this;
}

std::size_t ModelPool::reap_dead() {
    // A forever pool is defined by never dropping anything; reaping there would
    // contradict the one guarantee it makes.
    if (forever_) return 0;
    std::size_t reaped = 0;
    std::vector<std::shared_ptr<ModelBase>> retired;
    std::unique_lock lk(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        auto m = map_.find(*it);
        if (m == map_.end()) { it = lru_.erase(it); continue; }   // stale index
        const auto& model = m->second.model;
        // use_count()==1 means THIS POOL is the only owner. Anything else — a
        // pipeline mid-stage, a store handing out a master — and it is live.
        if (m->second.retiring || model.use_count() != 1 || model->host_bytes() != 0) { ++it; continue; }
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
        retired.push_back(model);
        map_.erase(m);
        it = lru_.erase(it);
        ++reaped;
    }
    return reaped;
}

std::shared_ptr<ModelBase>
ModelPool::get_or_produce(const ContentKey& key, const Producer& produce) {
    return get_or_produce_owned_(key, [&] { return Produced{{}, {}, produce()}; });
}

std::shared_ptr<ModelBase> ModelPool::get_or_produce_owned_(
    const ContentKey& key, const std::function<Produced()>& produce) {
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
        std::unique_lock llk(latch->mu);
        latch->cv.wait(llk, [&] { return latch->done; });
        if (latch->error) std::rethrow_exception(latch->error);
        return latch->value;
    }

    std::optional<Produced> produced;
    std::shared_ptr<ModelBase> made;
    std::exception_ptr error;
    try {
        produced.emplace(produce());
        made = produced->model;
        if (!made) throw std::runtime_error("model pool '" + id_ + "': producer returned null");
        std::unique_lock lk(mu_);
        const auto credit = produced->reservation ? produced->reservation->bytes() : 0;
        const auto bytes = additional_bytes_locked_(*made);
        if (forever_ && !fits_locked_(bytes, credit))
            throw std::runtime_error("model pool '" + id_ + "' is forever=true and full: " + key.describe());
        evict_to_fit_(bytes, lk, &key, credit, made.get());
        const auto remaining = additional_bytes_locked_(*made);
        if (!fits_locked_(remaining, credit))
            throw HostCapacityUnavailable(*this, id_, remaining,
                checked_host_sum(resident_bytes_locked_(), pending_), max_bytes_, key);
        lru_.push_front(key);
        try {
            const auto [entry, inserted] = map_.emplace(key, Entry{made, lru_.begin()});
            if (!inserted) throw std::logic_error("duplicate host-pool publication: " + key.describe());
        } catch (...) {
            lru_.pop_front();
            throw;
        }
        made->touch();
        // No throwing work remains between insertion and reservation retirement.
        if (produced->reservation) produced->reservation->retire_locked_();
    } catch (...) {
        error = std::current_exception();
        made.reset();
        // The produced model dies before its reservation, outside the pool lock.
        produced.reset();
    }
    {
        // A failed producer remains the single-flight owner through cleanup and
        // completion publication. A retry cannot overlap its still-live storage.
        std::lock_guard lk(mu_);
        std::lock_guard llk(latch->mu);
        latch->value = made;
        latch->error = error;
        latch->done = true;
        inflight_.erase(key);
    }
    latch->cv.notify_all();
    if (error) std::rethrow_exception(error);

    // Observers cannot turn a committed success into failure for its producer
    // while waiters and warm lookups have already received that same success.
    try {
        OnInsert callback;
        { std::lock_guard lk(mu_); callback = on_insert_; }
        if (callback) callback(key);
    } catch (...) {
        try { spdlog::error("[pool '{}'] insertion observer failed for {}", id_, key.describe()); }
        catch (...) {}
    }
    try { (void)reap_dead(); }
    catch (...) {
        try { spdlog::error("[pool '{}'] dead-master cleanup failed", id_); }
        catch (...) {}
    }
    return made;
}

void ModelPool::erase(const ContentKey& key) {
    std::unique_lock lk(mu_);
    (void)retire_locked_(key, lk);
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

void ModelPool::Preparation::reserve(std::size_t bytes) {
    if (reserved_) throw std::logic_error("host preparation storage was already declared");
    reservation_ = std::make_shared<HostReservation>(pool_.reserve_host(bytes, &key_));
    reserved_ = true;
}

std::shared_ptr<HostStorageClaim> ModelPool::Preparation::storage(std::size_t bytes) {
    if (!reserved_) throw std::logic_error("host preparation has no storage claim");
    auto child = std::make_shared<HostReservation>();
    std::lock_guard lock(pool_.mu_);
    if (bytes > reservation_->bytes_)
        throw std::logic_error("host allocation exceeds the remaining preparation claim");
    child->ledger_ = reservation_->ledger_;
    child->bytes_ = bytes;
    reservation_->bytes_ -= bytes;
    return child;
}

void ModelPool::Preparation::protect(const std::vector<const void*>& allocation_ids) {
    if (reserved_) throw std::logic_error("select shared allocations before reserving host storage");
    const std::unordered_set<const void*> selected(allocation_ids.begin(), allocation_ids.end());
    std::lock_guard lock(pool_.mu_);
    for (const auto& [key, entry] : pool_.map_) {
        bool intersects = false;
        entry.model->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
            if (selected.count(identity)) intersects = true;
        });
        if (intersects) protected_.push_back(entry.model);
    }
}

std::shared_ptr<ModelBase> ModelPool::get_or_prepare(
    const ContentKey& key, const PlannedProducer& produce) {
    return get_or_produce_owned_(key, [this, &produce, &key]() -> Produced {
        Preparation preparation(*this, key);
        auto model = produce(preparation);
        if (!preparation.reserved_)
            throw std::logic_error("host preparation did not declare its storage");
        return {std::move(preparation.reservation_), std::move(preparation.protected_), std::move(model)};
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
