#include "foxburrow/model_cache.hpp"

#include "foxburrow/gpus.hpp"   // evict_to_fit_ debits device copies via the ledger

#include "foxburrow/model_loader_gate.hpp"   // cold-load concurrency permit
#include "foxburrow/numa.hpp"                 // per-node ceilings for the host pool

#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// ModelPool
// ---------------------------------------------------------------------------

ModelPool::ModelPool(PoolId id, std::size_t size_bytes, bool forever)
    : id_(std::move(id)), max_bytes_(size_bytes), forever_(forever) {
    // Split the pool across nodes IN PROPORTION TO THE MEMORY EACH ONE HAS.
    // Measured from MemTotal per node, never a constant or an even split — an
    // even split is exactly the assumption that wedged maltose (528 GB vs
    // 264 GB, five GPUs each).
    const auto nodes = numa::active_nodes();
    if (nodes.size() < 2) return;                 // single node: flat budget is the truth
    const std::size_t total = numa::total_node_memory_bytes();
    if (total == 0) return;                       // can't read /sys — stay flat
    for (int n : nodes) {
        const std::size_t nb = numa::node_memory_bytes(n);
        if (nb == 0) continue;
        // Integer math on byte counts: multiply first (max_bytes_ is GiB-scale,
        // nb is host-RAM-scale, so the product stays far inside 64 bits).
        node_ceilings_[n] = static_cast<std::size_t>(
            (static_cast<__uint128_t>(max_bytes_) * nb) / total);
    }
    if (!node_ceilings_.empty()) {
        std::string detail;
        for (const auto& [n, c] : node_ceilings_)
            detail += " node" + std::to_string(n) + "=" +
                      std::to_string(c >> 30) + "GiB";
        spdlog::info("[pool {}] {} GiB split across {} NUMA nodes by capacity:{}",
                     id_, max_bytes_ >> 30, node_ceilings_.size(), detail);
    }
}

std::size_t ModelPool::node_ceiling_(int node) const {
    if (node < 0) return 0;
    auto it = node_ceilings_.find(node);
    return it == node_ceilings_.end() ? 0 : it->second;
}

std::size_t ModelPool::resident_bytes_on_node_locked_(int node) const {
    if (node < 0) return 0;
    // Same pointer-dedup as resident_bytes_locked_ — one allocation shared by an
    // SDXL bag and the masters carved out of it must be charged to its node once.
    std::size_t n = 0;
    std::unordered_set<const void*> seen;
    for (const auto& [k, e] : map_) {
        (void)k;
        if (!e.model || e.model->host_node() != node) continue;
        e.model->for_each_host_alloc([&](const void* p, std::size_t bytes) {
            if (p && seen.insert(p).second) n += bytes;
        });
    }
    return n;
}

void ModelPool::set_on_evict(OnEvict cb) {
    std::lock_guard lk(mu_);
    on_evict_ = std::move(cb);
}

void ModelPool::set_priority_lookup(std::function<double(ModelType)> f) {
    std::lock_guard lk(mu_);
    priority_of_ = std::move(f);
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
    std::lock_guard lk(mu_);
    if (max_bytes_ == 0) return false;
    // pending_: bytes promised to producers still building. A forever pool that
    // "fits" only because two in-flight masters have not inserted yet is a pool
    // that is about to fail its own guarantee.
    if (resident_bytes_locked_() + pending_ + bytes <= max_bytes_) return false;
    if (forever_) return true;          // nothing is evictable, by definition
    // WHAT IS ACTUALLY EVICTABLE, not "everything".
    //
    // This used to answer `bytes > max_bytes_` -- i.e. "would it fit on an empty
    // pool" -- which is true only in a world where every resident master can be
    // dropped. Masters a RUNNING JOB still holds cannot: the pool's own
    // reference is one, so a use_count above 1 means someone outside is using
    // it, and evict_to_fit_ now (correctly) refuses to touch those.
    //
    // Answering the wrong question here is how a burrow accepts work it cannot
    // hold. Prod, sucrose (125 GiB RAM, 16 GiB available): a job was admitted,
    // then re-read its 6.5 GiB checkpoint at EVERY stage because the pool could
    // not keep it -- 15.8 s of a 17.5 s job. Refusing at admission would have
    // sent that job to a burrow with room, which is what capacity classes are
    // for.
    std::size_t live = 0;
    for (const auto& [k, e] : map_)
        if (e.model && e.model.use_count() > 1) live += e.model->host_bytes();
    return bytes + live + pending_ > max_bytes_;
}

void ModelPool::touch_lru_(const ContentKey& k) {
    auto it = map_.find(k);
    if (it == map_.end()) return;
    lru_.erase(it->second.lru);
    lru_.push_front(k);
    it->second.lru = lru_.begin();
}

void ModelPool::evict_to_fit_(std::size_t incoming, std::unique_lock<std::mutex>&,
                              const ContentKey* keep, int node) {
    if (max_bytes_ == 0 || forever_) return;
    // Coldest first, but a type whose evict_priority is below 1 goes ahead of
    // its neighbours even when recency would tie -- that is how "baked variants
    // before clean checkpoints" and "LoRAs before UNets" become data rather
    // than a special case in the eviction code.
    // pending_ counts masters other threads are mid-produce on. Including it is
    // what makes the pre-commit mean anything: without it every concurrent
    // producer measures a budget none of them has spent yet.
    std::size_t in_use_skipped = 0;
    while (resident_bytes_locked_() + pending_ + incoming > max_bytes_ && !lru_.empty()) {
        auto victim = lru_.end();
        double worst = 1e18;
        in_use_skipped = 0;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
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
            // A pool under real pressure now evicts only genuinely idle masters,
            // and if that is not enough the load fails loudly through
            // would_overflow() -- which is the correct answer: refuse the job at
            // admission rather than accept it and thrash the disk for it.
            if (m->second.model.use_count() > 1) {
                ++in_use_skipped;
                continue;
            }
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
            if (score < worst) { worst = score; victim = it; }
        }
        // Nothing left that can free host bytes — stop rather than spin.
        if (victim == lru_.end()) {
            // SAY WHY, when the reason is that everything left is live. Silence
            // here reads as "the pool is simply full" when it actually means
            // "this burrow accepted more concurrent work than its host RAM can
            // hold", which is an admission problem and needs to look like one.
            if (in_use_skipped > 0)
                spdlog::warn("[host-pool] cannot free host bytes: {} master(s) skipped "
                             "because running jobs still hold them. The pool is not too "
                             "small for one job, it is oversubscribed by concurrent ones "
                             "— admission should refuse rather than let a job re-read its "
                             "checkpoint mid-flight.", in_use_skipped);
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
            if (m->second.model.use_count() == 1 && Gpus::initialised()) {
                for (Gpu* g : Gpus::instance().all()) {
                    if (!g) continue;
                    if (const auto tok = m->second.model->device_token_on(*g))
                        g->unload_model(tok);
                }
            }
            map_.erase(m);
        }
        lru_.erase(victim);
        if (on_evict_) on_evict_(k);
    }

    // ---- SECOND PASS: relieve the NODE the incoming bytes will land on -----
    //
    // The loop above balances the pool as a whole, which on a multi-node box is
    // the wrong conservation law. Pinned host pages do not migrate, so a master
    // charged to node 1 can only be relieved by evicting another master on
    // node 1 — dropping one from node 0 leaves node 1 exactly as full and the
    // kernel still unable to satisfy the allocation. That is how maltose ended
    // up with kcompactd1 spinning on a permanently exhausted node while the
    // pool believed it was inside its budget.
    //
    // Runs only where it can mean something: a real node, a ceiling derived
    // from that node's own MemTotal, and a multi-node box (node_ceilings_ is
    // empty otherwise, so single-node hosts never enter this at all).
    const std::size_t ceiling = node_ceiling_(node);
    if (ceiling == 0) return;
    while (resident_bytes_on_node_locked_(node) + incoming > ceiling) {
        // Coldest-first among THIS node's evictable masters. The scoring in the
        // pass above weighs priority and reload cost across the whole pool;
        // here the candidate set is already narrowed to one node, and taking
        // its coldest is both sufficient and easier to reason about.
        auto victim = lru_.end();
        for (auto it = lru_.end(); it != lru_.begin();) {
            --it;
            auto m = map_.find(*it);
            if (m == map_.end() || !m->second.model) continue;
            if (m->second.model->host_node() != node) continue;
            if (m->second.model->host_bytes() == 0) continue;   // frees nothing
            if (keep && *it == *keep) continue;
            if (m->second.model.use_count() > 1) continue;      // a job holds it
            victim = it;
            break;
        }
        if (victim == lru_.end()) {
            // Everything on this node is in use, pinned by policy, or weightless.
            // Stop rather than spin: would_overflow() is what refuses the job,
            // and refusing beats thrashing a node we cannot drain.
            spdlog::debug("[pool {}] node {} over its {} GiB share and nothing "
                          "evictable there", id_, node, ceiling >> 30);
            break;
        }
        const ContentKey k = *victim;
        if (auto m = map_.find(k); m != map_.end()) {
            if (m->second.model.use_count() == 1 && Gpus::initialised()) {
                for (Gpu* g : Gpus::instance().all()) {
                    if (!g) continue;
                    if (const auto tok = m->second.model->device_token_on(*g))
                        g->unload_model(tok);
                }
            }
            map_.erase(m);
        }
        lru_.erase(victim);
        if (on_evict_) on_evict_(k);
    }
}

std::size_t ModelPool::emergency_release(std::size_t want_bytes) {
    std::size_t freed = 0;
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
                auto m = map_.find(*it);
                if (m == map_.end() || !m->second.model) continue;
                if (m->second.model->host_bytes() == 0) continue;
                victim_it = std::next(it).base();
                break;
            }
            if (victim_it == lru_.end()) break;
            victim_key = *victim_it;
            auto m = map_.find(victim_key);
            victim = m->second.model;
            const std::size_t before = resident_bytes_locked_();
            if (victim.use_count() <= 2 && Gpus::initialised()) {   // map + ours
                for (Gpu* g : Gpus::instance().all()) {
                    if (!g) continue;
                    if (const auto tok = victim->device_token_on(*g))
                        g->unload_model(tok);
                }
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
        if (on_evict_) on_evict_(victim_key);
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
    while (freed < want_bytes) {
        std::size_t this_pass = 0;
        for (auto& p : pools_) {
            if (freed >= want_bytes) break;
            // Ask each pool for ONE step: pass the remaining want, but a pool
            // that has a bigger coldest entry frees more than asked -- fine.
            const std::size_t got = p->emergency_release(1);
            this_pass += got;
            freed     += got;
        }
        if (this_pass == 0) break;
    }
    return freed;
}

ModelPool::HostReservation ModelPool::reserve_host(std::size_t bytes) {
    if (bytes == 0 || max_bytes_ == 0) return {};
    std::unique_lock lk(mu_);
    // Make room for the promise the same way an insert would. A forever pool
    // never evicts, so there is nothing to make room WITH — the reservation is
    // still recorded, because its job there is to let would_overflow see the
    // in-flight bytes and fail the load by name rather than silently overshoot.
    // The RESERVING thread is the one that will produce and therefore
    // first-touch these bytes, so its node is where they will land.
    if (!forever_) evict_to_fit_(bytes, lk, nullptr, numa::current_node());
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
                evict_to_fit_(bytes, lk, nullptr,
                              made ? made->host_node() : numa::current_node());
                lru_.push_front(key);
                map_.emplace(key, Entry{made, lru_.begin()});
                made->touch();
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
                                it->second.model->idle_s(), pos++});
    }
    return out;
}

std::shared_ptr<ModelBase> ModelPool::get_or_produce_gated(
    const ContentKey& key, const GatedProducer& gp) {
    if (!gp) return nullptr;
    // Delegate so there is ONE single-flight implementation. The permit is
    // acquired inside this lambda, i.e. inside the section that only the
    // winning producer runs -- parked callers hold nothing.
    return get_or_produce(key, [&gp]() -> std::shared_ptr<ModelBase> {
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
