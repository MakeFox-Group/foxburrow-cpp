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
#include <tuple>

namespace foxburrow {

namespace {
thread_local HostPreparationScope* host_preparation_scope = nullptr;
thread_local ModelPool::Transaction* host_transaction = nullptr;
std::size_t checked_host_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("host allocation byte total overflow");
    return a + b;
}
}  // namespace

[[noreturn]] void rethrow_host_transaction(const HostCapacityUnavailable& blocked,
    std::function<bool(std::size_t, const std::shared_ptr<HostAdmissionTicket>&)> feasible) {
    const auto ready = [feasible = std::move(feasible), pool = blocked.pool,
                        missing = blocked.missing_key, publication = blocked.ready_after_publication,
                        bytes = blocked.requested_bytes, ticket = blocked.ticket] {
        // Keep a published derived representation alive through the source
        // quote, so its storage cannot be counted as reclaimable capacity.
        const auto derived = missing ? pool->get(*missing) : nullptr;
        const auto additional = derived || (publication && publication()) ? 0 : bytes;
        return feasible(additional, ticket);
    };
    throw HostCapacityUnavailable(*blocked.pool, blocked.pool->id(), blocked.requested_bytes,
        blocked.retained_bytes, blocked.limit_bytes, blocked.missing_key, blocked.ticket,
        blocked.ready_after_publication, ready);
}

// ---------------------------------------------------------------------------
// ModelPool
// ---------------------------------------------------------------------------

HostPreparationScope::HostPreparationScope(std::shared_ptr<HostAdmissionTicket> ticket,
    bool forecast, std::function<bool(const ContentKey&)> protect)
    : previous_(host_preparation_scope), ticket_(std::move(ticket)),
      forecast_(forecast), protect_(std::move(protect)) {
    host_preparation_scope = this;
}
HostPreparationScope::~HostPreparationScope() { host_preparation_scope = previous_; }
HostPreparationScope* HostPreparationScope::current() noexcept { return host_preparation_scope; }
HostPreparationScope::Attach::Attach(HostPreparationScope* scope) : previous_(host_preparation_scope) {
    host_preparation_scope = scope;
}
HostPreparationScope::Attach::~Attach() { host_preparation_scope = previous_; }

ModelPool::ModelPool(PoolId id, std::size_t size_bytes, bool forever)
    : ModelPool(std::move(id), size_bytes, forever, std::make_shared<HostLedger>(size_bytes)) {}

ModelPool::ModelPool(PoolId id, std::size_t size_bytes, bool forever,
                     std::shared_ptr<HostLedger> domain)
    : id_(std::move(id)), max_bytes_(size_bytes), forever_(forever),
      ledger_(std::move(domain)), account_(std::make_shared<PoolAccount>(PoolAccount{id_, 0})),
      mu_(ledger_->mu), pending_(ledger_->pending), allocations_(ledger_->allocations) {
    if (!max_bytes_ || !ledger_->limit_bytes)
        throw std::invalid_argument("host memory capacity must be positive");
    std::lock_guard lock(mu_);
    ledger_->pools.push_back(this);
}
ModelPool::~ModelPool() {
    std::lock_guard lock(mu_);
    std::erase(ledger_->pools, this);
    // Members and their physical claims destruct after this lock is released.
}

void ModelPool::set_on_evict(OnEvict cb) {
    std::lock_guard lk(mu_);
    on_evict_ = std::move(cb);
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
    const auto* entry = map_.peek(k);
    return entry ? entry->model : nullptr;
}

std::size_t ModelPool::resident_bytes_locked_() const {
    std::size_t bytes = 0;
    std::unordered_set<const void*> seen;
    for (const auto& [identity, allocation] : allocations_) {
        seen.insert(identity);
        bytes = checked_host_sum(bytes, allocation.bytes);
    }
    // Funded storage survives detached cache entries. Remaining library-owned
    // views are deduplicated across every pool, not once per representation.
    for (const auto* pool : ledger_->pools)
        pool->map_.for_each([&](const ContentKey&, const Entry& entry) {
            if (!entry.model) return;
            entry.model->for_each_host_alloc([&](const void* p, std::size_t n, const void* owner) {
                if (owner && owner != ledger_.get())
                    throw std::logic_error("host model belongs to another physical domain");
                if (p && seen.insert(p).second) bytes = checked_host_sum(bytes, n);
            });
        });
    return bytes;
}

std::size_t ModelPool::pool_resident_bytes_locked_() const {
    std::size_t bytes = 0;
    std::unordered_set<const void*> seen;
    for (const auto& [identity, allocation] : allocations_) {
        seen.insert(identity);
        if (allocation.account == account_) bytes = checked_host_sum(bytes, allocation.bytes);
    }
    // Unfunded shared library views are attributed to their first surviving
    // pool, once. Physical leases retain their original attribution instead.
    for (const auto* pool : ledger_->pools)
        pool->map_.for_each([&](const ContentKey&, const Entry& entry) {
            if (!entry.model) return;
            entry.model->for_each_host_alloc([&](const void* p, std::size_t n, const void*) {
                if (p && seen.insert(p).second && pool == this) bytes = checked_host_sum(bytes, n);
            });
        });
    return bytes;
}

std::vector<std::size_t> ModelPool::detached_allocation_sizes() const {
    std::lock_guard lock(mu_);
    std::unordered_set<const void*> named;
    for (const auto* pool : ledger_->pools)
        pool->map_.for_each([&](const ContentKey&, const Entry& entry) {
            if (!entry.model) return;
            entry.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
                if (p) named.insert(p);
            });
        });
    std::vector<std::size_t> sizes;
    for (const auto& [identity, allocation] : allocations_)
        if (allocation.account == account_ && !named.count(identity)) sizes.push_back(allocation.bytes);
    return sizes;
}

std::size_t ModelPool::additional_bytes_locked_(const ModelBase& incoming) const {
    std::unordered_set<const void*> seen;
    for (const auto& [identity, allocation] : allocations_) seen.insert(identity);
    for (const auto* pool : ledger_->pools)
        pool->map_.for_each([&](const ContentKey&, const Entry& entry) {
            if (!entry.model) return;
            entry.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
                if (p) seen.insert(p);
            });
        });
    std::size_t bytes = 0;
    incoming.for_each_host_alloc([&](const void* p, std::size_t n, const void* owner) {
        if (owner && owner != ledger_.get())
            throw std::logic_error("host publication belongs to another physical domain");
        if (p && seen.insert(p).second) bytes = checked_host_sum(bytes, n);
    });
    return bytes;
}

bool ModelPool::fits_locked_(std::size_t incoming, std::size_t credit) const {
    assert(credit <= pending_ && credit <= account_->pending);
    const auto fits = [&](std::size_t resident, std::size_t pending, std::size_t limit) {
        return resident <= limit && pending - credit <= limit - resident &&
               incoming <= limit - resident - (pending - credit);
    };
    if (!fits(resident_bytes_locked_(), pending_, ledger_->limit_bytes)) return false;
    // Forecasts may reshape their own target but cannot borrow another pool's
    // retention share. Accepted preparation may use all physical capacity.
    return !host_preparation_scope || !host_preparation_scope->forecast_ ||
        fits(pool_resident_bytes_locked_(), account_->pending, max_bytes_);
}

bool ModelPool::ticket_eligible_locked_(const std::shared_ptr<HostAdmissionTicket>& ticket) const {
    // A ticket is a turn for a whole PREPARATION, which makes several
    // reservations (an SDXL LoRA job reserves once per LoRA's scalars, then
    // its transaction). Granting the first one marks the ticket fulfilled and
    // pops it; treating the rest of that same preparation as a newcomer sent
    // its second reservation to the back of the queue, unwound the first, and
    // handed the head to the next waiter -- which then did the same. Two
    // multi-LoRA jobs waiting together livelocked forever, each run granting
    // one reservation and refusing the next, with gigabytes free and every
    // later preparation queued behind them (maltose 2026-09-21: nine jobs,
    // 46 KiB requests refused for 2.4 h against 8 GiB free). A fulfilled
    // ticket has had its turn: it stays eligible until its scope ends.
    if (ticket && ticket->fulfilled) return true;
    while (!ledger_->waiters.empty()) {
        const auto first = ledger_->waiters.front().lock();
        if (!first || first->fulfilled) { ledger_->waiters.pop_front(); continue; }
        return first == ticket;
    }
    return true;
}

std::shared_ptr<HostAdmissionTicket> ModelPool::deferred_ticket_locked_() {
    if (host_preparation_scope && host_preparation_scope->forecast_) return {};
    if (host_preparation_scope && host_preparation_scope->ticket_ &&
        !host_preparation_scope->ticket_->fulfilled) return host_preparation_scope->ticket_;
    auto ticket = std::make_shared<HostAdmissionTicket>();
    ledger_->waiters.push_back(ticket);
    if (host_preparation_scope) host_preparation_scope->ticket_ = ticket;
    return ticket;
}

HostCapacitySnapshot ModelPool::capacity_snapshot() const {
    std::lock_guard lock(mu_);
    return {ledger_->limit_bytes, resident_bytes_locked_(), pending_,
            pool_resident_bytes_locked_(), account_->pending, max_bytes_};
}

void ModelPool::trim_to_budget(const ContentKey* keep) {
    std::unique_lock lk(mu_);
    if (!fits_locked_(0)) evict_to_fit_(0, lk, keep);
}

std::size_t ModelPool::resident_bytes() const {
    std::lock_guard lk(mu_);
    return pool_resident_bytes_locked_();
}

std::size_t ModelPool::entry_count() const {
    std::lock_guard lk(mu_);
    return map_.size();
}

bool ModelPool::would_overflow(std::size_t bytes) const {
    return !can_admit(bytes, {});
}

bool ModelPool::can_admit(std::size_t bytes, const Protect& protect,
    const std::shared_ptr<HostAdmissionTicket>& ticket,
    const std::vector<const void*>& required_allocations) const {
    std::lock_guard lock(mu_);
    if (!ticket_eligible_locked_(ticket)) return false;
    const bool forecast = static_cast<bool>(protect);
    const auto limit = forecast ? max_bytes_ : ledger_->limit_bytes;
    const auto pending = forecast ? account_->pending : pending_;
    const auto resident = forecast ? pool_resident_bytes_locked_() : resident_bytes_locked_();
    const auto global_resident = forecast ? resident_bytes_locked_() : resident;
    const auto fits = [&](std::size_t held, std::size_t promised, std::size_t capacity) {
        return held <= capacity && promised <= capacity - held && bytes <= capacity - held - promised;
    };
    if (fits(resident, pending, limit) && fits(global_resident, pending_, ledger_->limit_bytes)) return true;
    std::vector<Gpu*> cards;
    if (Gpus::initialised()) cards = Gpus::instance().all();
    std::unordered_set<const void*> pinned(required_allocations.begin(), required_allocations.end());
    std::vector<const ModelBase*> evictable_entries;
    for (const auto* pool : ledger_->pools)
        pool->map_.for_each([&](const ContentKey& key, const Entry& entry) {
            if (!entry.model) return;
            bool held = entry.retiring || entry.model.use_count() > 1 ||
                (forecast && (pool != this || pool->forever_ || protect(key)));
            if (!held) for (auto* card : cards) {
                if (!card) continue;
                const auto token = entry.model->device_token_on(*card);
                if (token && (card->model_pinned(token) || entry.model->holders_on(*card) > 0)) {
                    held = true;
                    break;
                }
            }
            if (held) entry.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
                if (p) pinned.insert(p);
            });
            else if (entry.model->host_bytes()) evictable_entries.push_back(entry.model.get());
        });
    std::size_t evictable = 0;
    std::unordered_set<const void*> seen;
    for (const auto* model : evictable_entries)
        model->for_each_host_alloc([&](const void* p, std::size_t bytes, const void*) {
            if (!p || pinned.count(p) || !seen.insert(p).second) return;
            if (forecast) {
                const auto funded = allocations_.find(p);
                if (funded != allocations_.end() && funded->second.account != account_) return;
            }
            evictable = checked_host_sum(evictable, bytes);
        });
    const auto retained = resident > evictable ? resident - evictable : 0;
    const auto global_retained = global_resident > evictable ? global_resident - evictable : 0;
    return fits(retained, pending, limit) && fits(global_retained, pending_, ledger_->limit_bytes);
}

void ModelPool::evict_to_fit_(std::size_t incoming, std::unique_lock<std::mutex>& lock,
    const ContentKey* keep, std::size_t credit, const ModelBase* prepared) {
    // Snapshot candidates once. New arrivals cannot extend this reclamation
    // pass indefinitely while device retirement runs outside the domain lock.
    struct Candidate {
        ModelPool* pool;
        ContentKey key;
        std::tuple<bool, bool, bool, int, double> priority;
    };
    std::vector<Candidate> candidates;
    const bool forecast = host_preparation_scope && host_preparation_scope->forecast_;
    for (auto* pool : ledger_->pools) {
        if (forecast && (pool != this || pool->forever_)) continue;
        const bool over_target = checked_host_sum(pool->pool_resident_bytes_locked_(), pool->account_->pending)
            > pool->max_bytes_;
        // (most recent first: the oldest entry has age 1)
        std::size_t age_rank = pool->map_.size();
        pool->map_.for_each([&](const ContentKey& key, const Entry& entry) {
            const auto age = age_rank--;
            if (entry.retiring || entry.model.use_count() != 1 || !entry.model->host_bytes() ||
                (keep && key == *keep)) return;
            if (forecast && host_preparation_scope->protect_ && host_preparation_scope->protect_(key)) return;
            const auto rank = pool->wanted_of_ ? pool->wanted_of_(key) : 0;
            const auto priority = entry.model->evict_priority();
            const auto restore = std::log2(1.0 + static_cast<double>(entry.model->host_bytes()) /
                                                   double(64ull << 20));
            candidates.push_back({pool, key, {pool->forever_, !over_target,
                rank > 0, -rank, priority * static_cast<double>(age) * restore}});
        });
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.priority < b.priority;
    });
    for (const auto& candidate : candidates) {
        if (fits_locked_(prepared ? additional_bytes_locked_(*prepared) : incoming, credit)) break;
        if (forecast && host_preparation_scope->protect_ &&
            host_preparation_scope->protect_(candidate.key)) continue;
        // All pools use this lock. Retirement revalidates current holders and
        // keeps storage charged until actual destruction after dropping it.
        (void)candidate.pool->retire_locked_(candidate.key, lock, keep);
    }
}

ModelPool::Retirement ModelPool::retire_locked_(
    const ContentKey& key, std::unique_lock<std::mutex>& lk, const ContentKey* incoming) {
    assert(lk.owns_lock());
    auto* entry = map_.peek(key);
    if (!entry || entry->retiring || entry->model.use_count() != 1) return {};
    // Copy potentially allocating metadata before publishing retirement.
    OnEvict callback = on_evict_;
    auto model = entry->model;
    entry->retiring = true;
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
    entry = map_.peek(key);
    assert(entry && entry->model == model && entry->retiring);
    entry->retiring = false;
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
        for (const auto* pool : ledger_->pools)
            pool->map_.for_each([&](const ContentKey&, const Entry& other) {
                if (&other == entry || !other.model) return;
                other.model->for_each_host_alloc([&](const void* p, std::size_t, const void*) {
                    if (p) retained.insert(p);
                });
            });
        std::size_t bytes = 0;
        model->for_each_host_alloc([&](const void* p, std::size_t n, const void* owner) {
            if (owner && owner != ledger_.get()) return;
            if (!p || !retained.insert(p).second) return;
            if (const auto allocation = allocations_.find(p); allocation != allocations_.end())
                bound_storage.emplace_back(p, allocation->second.bytes);
            else bytes = checked_host_sum(bytes, n);
        });
        const auto pending = checked_host_sum(pending_, bytes);
        const auto pool_pending = checked_host_sum(account_->pending, bytes);
        cleanup = HostReservation{ledger_, account_, bytes};
        pending_ = pending;
        account_->pending = pool_pending;
        map_.erase(key);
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
        const auto* oldest = map_.find_oldest_if([&](const ContentKey& key, const Entry& entry) {
            return !declined.count(key) && !entry.retiring && entry.model && entry.model.use_count() == 1
                && entry.model->host_bytes() != 0;
        });
        if (!oldest) break;
        const ContentKey victim = *oldest;   // (a copy: retirement erases the entry)
        const auto result = retire_locked_(victim, lk);
        if (!result.removed) declined.insert(victim);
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

ModelPool::Transaction::Transaction(ModelPool& pool, std::size_t peak_bytes)
    : previous_(host_transaction), state_(std::make_shared<TransactionState>(pool.reserve_host(peak_bytes))) {
    host_transaction = this;
}
ModelPool::Transaction::Transaction(ModelPool& pool, std::size_t peak_bytes,
                                    std::shared_ptr<HostReservation> fund)
    : previous_(host_transaction),
      state_(std::make_shared<TransactionState>(fund ? pool.top_up(std::move(*fund), peak_bytes)
                                                     : pool.reserve_host(peak_bytes))) {
    host_transaction = this;
}
ModelPool::TransactionAttach::TransactionAttach(Transaction* transaction) : previous_(host_transaction) {
    host_transaction = transaction;
}
ModelPool::TransactionAttach::~TransactionAttach() { host_transaction = previous_; }
ModelPool::Transaction* ModelPool::current_transaction() noexcept { return host_transaction; }

ModelPool::Transaction::~Transaction() {
    host_transaction = previous_;
    const auto ledger = state_->remaining.ledger_;
    if (ledger) {
        std::lock_guard lock(ledger->mu);
        state_->active = false;
        state_->remaining.retire_locked_();
    } else state_->active = false;
}

ModelPool::HostReservation ModelPool::reserve_host(std::size_t bytes,
                                                   const ContentKey* incoming) {
    if (bytes == 0) return {};
    std::unique_lock lock(mu_);
    if (host_transaction) {
        auto& credit = host_transaction->state_->remaining;
        if (credit.ledger_ != ledger_)
            throw std::logic_error("host transaction crossed physical domains");
        if (bytes > credit.bytes_)
            throw std::logic_error("host transaction exceeded its declared physical peak");
        // Global pending capacity is unchanged; only the attribution and owner
        // of this already funded portion change before its physical binding.
        if (credit.account_ != account_) {
            const auto attributed = checked_host_sum(account_->pending, bytes);
            assert(credit.account_->pending >= bytes);
            credit.account_->pending -= bytes;
            account_->pending = attributed;
        }
        credit.bytes_ -= bytes;
        auto child = HostReservation{ledger_, account_, bytes};
        child.transaction_ = host_transaction->state_;
        return child;
    }
    admit_pending_locked_(bytes, lock, incoming);
    return HostReservation{ledger_, account_, bytes};
}

ModelPool::HostReservation ModelPool::top_up(HostReservation credit, std::size_t total_bytes,
                                             const ContentKey* incoming) {
    if (!credit.ledger_) return reserve_host(total_bytes, incoming);
    if (credit.ledger_ != ledger_) throw std::logic_error("host fund crossed physical domains");
    if (credit.identity_) throw std::logic_error("a bound host allocation is not a fund");
    if (host_transaction) throw std::logic_error("host fund topped up inside a transaction");
    // The TOTAL is the request; admit_pending_locked_ only sees the delta.
    if (total_bytes > ledger_->limit_bytes)
        throw std::length_error("host preparation peak exceeds total configured capacity: pool=" + id_ +
            " requested=" + std::to_string(total_bytes) + " limit=" + std::to_string(ledger_->limit_bytes) +
            "; a smaller preparation representation is required");
    // The promise now answers to the domain (its funding transaction is over),
    // and later to whichever transaction adopts it as remaining credit.
    credit.transaction_.reset();
    std::unique_lock lock(mu_);
    // Re-attribute to this pool's account, as a nested reserve_host would:
    // the physical pending total is unchanged.
    if (credit.account_ != account_) {
        const auto attributed = checked_host_sum(account_->pending, credit.bytes_);
        assert(credit.account_->pending >= credit.bytes_);
        credit.account_->pending -= credit.bytes_;
        account_->pending = attributed;
        credit.account_ = account_;
    }
    if (credit.bytes_ >= total_bytes) return credit;
    const auto delta = total_bytes - credit.bytes_;
    admit_pending_locked_(delta, lock, incoming);
    credit.bytes_ = total_bytes;
    return credit;
}

// Top-level admission of `bytes` of pending credit: evict idle storage to
// fit, honour the deferred-ticket queue, else throw HostCapacityUnavailable.
// Charges pending_ on success. `lock` holds mu_ and may be released for
// device release inside evict_to_fit_.
void ModelPool::admit_pending_locked_(std::size_t bytes, std::unique_lock<std::mutex>& lock,
                                      const ContentKey* incoming) {
    if (bytes > ledger_->limit_bytes)
        throw std::length_error("host preparation peak exceeds total configured capacity: pool=" + id_ +
            " requested=" + std::to_string(bytes) + " limit=" + std::to_string(ledger_->limit_bytes) +
            "; a smaller preparation representation is required");
    auto ticket = host_preparation_scope ? host_preparation_scope->ticket_ : nullptr;
    const bool turn = ticket_eligible_locked_(ticket);
    if (turn && !fits_locked_(bytes)) {
        // Establish the reclamation owner's turn before dropping the lock for
        // device release; younger producers cannot spend the capacity it frees.
        ticket = deferred_ticket_locked_();
        evict_to_fit_(bytes, lock, incoming);
    }
    // An older request may have queued while retirement dropped the lock.
    if (!ticket_eligible_locked_(ticket) || !fits_locked_(bytes))
        throw HostCapacityUnavailable(*this, id_, bytes,
            checked_host_sum(resident_bytes_locked_(), pending_), ledger_->limit_bytes,
            incoming && !map_.contains(*incoming) ? std::optional<ContentKey>(*incoming) : std::nullopt,
            ticket && !ticket->fulfilled ? ticket : deferred_ticket_locked_());
    const auto pending = checked_host_sum(pending_, bytes);
    const auto pool_pending = checked_host_sum(account_->pending, bytes);
    pending_ = pending;
    account_->pending = pool_pending;
    if (ticket) ticket->fulfilled = true;
}

std::shared_ptr<HostStorageClaim> ModelPool::adopt_existing_host(
    std::size_t bytes, const void* allocation_identity) {
    if (!bytes || !allocation_identity)
        throw std::invalid_argument("cannot adopt empty host storage");
    std::unique_lock lock(mu_);
    if (allocations_.count(allocation_identity))
        throw std::logic_error("host allocation identity is already charged");
    if (!fits_locked_(bytes)) evict_to_fit_(bytes, lock);
    // The receive already succeeded. If active owners prevent enough
    // retirement, record the overage truthfully; future fit decisions now see
    // it and must reclaim/retire before funding additional preparation.
    // Keep the claim inert until the allocation row exists. If either control
    // block or map allocation throws, no destructor can refund pending credit
    // that this adoption path never created.
    auto claim = std::make_shared<HostReservation>();
    if (!allocations_.emplace(allocation_identity,
            HostAllocation{bytes, account_}).second)
        throw std::logic_error("host allocation identity raced admission");
    claim->ledger_ = ledger_;
    claim->account_ = account_;
    claim->bytes_ = bytes;
    claim->identity_ = allocation_identity;
    return claim;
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
    if (!ledger_->allocations.emplace(identity, HostAllocation{bytes_, account_}).second)
        throw std::logic_error("host allocation identity is already charged");
    assert(ledger_->pending >= bytes_);
    ledger_->pending -= bytes_;
    assert(account_ && account_->pending >= bytes_);
    account_->pending -= bytes_;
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
        assert(account_ && account_->pending >= bytes_);
        account_->pending -= bytes_;
    }
    auto transaction = transaction_;
    while (transaction && !transaction->active) transaction = transaction->parent;
    if (transaction && bytes_) {
        auto& credit = transaction->remaining;
        assert(credit.ledger_ == ledger_ && credit.account_);
        // Retired scratch becomes reusable pending credit in the same promise.
        // Persistent allocations released after the transaction ends instead
        // refund the domain (or the nearest still-active enclosing promise).
        ledger_->pending += bytes_;
        credit.account_->pending += bytes_;
        credit.bytes_ += bytes_;
    }
    transaction_.reset();
    account_.reset();
    ledger_.reset();
    bytes_ = 0;
    identity_ = nullptr;
}

ModelPool::HostReservation::HostReservation(HostReservation&& o) noexcept
    : ledger_(o.ledger_), account_(std::move(o.account_)), bytes_(o.bytes_), identity_(o.identity_), transaction_(std::move(o.transaction_)) {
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
        account_   = std::move(o.account_);
        bytes_   = o.bytes_;
        identity_ = o.identity_;
        transaction_ = std::move(o.transaction_);
        o.ledger_.reset();
        o.bytes_ = 0;
        o.identity_ = nullptr;
    }
    return *this;
}

std::size_t ModelPool::reap_dead() {
    std::vector<std::shared_ptr<ModelBase>> retired;   // (declared first: destroyed after the lock is released)
    std::unique_lock lk(mu_);
    const auto reaped = map_.erase_if([&](const ContentKey&, Entry& entry) {
        const auto& model = entry.model;
        // use_count()==1 means THIS POOL is the only owner. Anything else — a
        // pipeline mid-stage, a store handing out a master — and it is live.
        if (entry.retiring || model.use_count() != 1 || model->host_bytes() != 0) return false;
        bool resident_anywhere = false;
        if (Gpus::initialised()) {
            for (Gpu* g : Gpus::instance().all()) {
                if (g && model->device_token_on(*g)) { resident_anywhere = true; break; }
            }
        }
        // A resident copy is the master's whole reason to exist: reaping it
        // would strand the ledger Entry (~Model destroys copies_ directly, with
        // no unload hook) as a phantom charging for VRAM nobody holds.
        if (resident_anywhere) return false;
        retired.push_back(model);
        return true;
    });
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
        if (auto* entry = map_.find(key)) {   // (made the most recent)
            entry->model->touch();
            return entry->model;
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
        {
            std::unique_lock llk(latch->mu);
            latch->cv.wait(llk, [&] { return latch->done; });
            if (!latch->error) return latch->value;
        }
        // The producer's refusal carries the producer's place in the admission
        // queue. A waiter that took it for its own would be tried again on
        // another preparation's turn, ahead of everyone between them.
        try { std::rethrow_exception(latch->error); }
        catch (const HostCapacityUnavailable& blocked) {
            std::unique_lock lk(mu_);
            throw HostCapacityUnavailable(*blocked.pool, blocked.pool->id(), blocked.requested_bytes,
                blocked.retained_bytes, blocked.limit_bytes, blocked.missing_key, deferred_ticket_locked_(),
                blocked.ready_after_publication);   // (not its transaction check: that holds the producer's ticket)
        }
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
        if (!fits_locked_(bytes, credit)) evict_to_fit_(bytes, lk, &key, credit, made.get());
        const auto remaining = additional_bytes_locked_(*made);
        if (!fits_locked_(remaining, credit))
            throw HostCapacityUnavailable(*this, id_, remaining,
                checked_host_sum(resident_bytes_locked_(), pending_), ledger_->limit_bytes, key,
                deferred_ticket_locked_());
        if (!map_.emplace(key, Entry{made}).second)
            throw std::logic_error("duplicate host-pool publication: " + key.describe());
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
    map_.for_each([&](const ContentKey& k, const Entry& entry) {
        out.push_back(EntryInfo{k, entry.model->type().name(), entry.model->host_bytes(),
                                entry.model->idle_s(), pos++, entry.model.use_count() > 1});
    });
    return out;
}

std::size_t ModelPool::Preparation::capacity_limit() const {
    return pool_.capacity_snapshot().limit_bytes;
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
    child->account_ = reservation_->account_;
    child->bytes_ = bytes;
    child->transaction_ = reservation_->transaction_;
    reservation_->bytes_ -= bytes;
    return child;
}

void ModelPool::Preparation::protect(const std::vector<const void*>& allocation_ids) {
    if (reserved_) throw std::logic_error("select shared allocations before reserving host storage");
    const std::unordered_set<const void*> selected(allocation_ids.begin(), allocation_ids.end());
    std::lock_guard lock(pool_.mu_);
    for (const auto* pool : pool_.ledger_->pools)
        pool->map_.for_each([&](const ContentKey&, const Entry& entry) {
            bool intersects = false;
            entry.model->for_each_host_alloc([&](const void* identity, std::size_t, const void*) {
                if (selected.count(identity)) intersects = true;
            });
            if (intersects) protected_.push_back(entry.model);
        });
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
    map_.for_each([&](const ContentKey&, const Entry& entry) {
        if (entry.model) fn(entry.model);
    });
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
    mc->baked_evict_priority_ = cfg.sdxl_baked_evict_priority;
    std::size_t total = 0;
    for (const auto& pool : cfg.pools) {
        if (!pool.size_bytes) throw std::invalid_argument("host retention target must be positive");
        total = checked_host_sum(total, pool.size_bytes);
    }
    if (!total) throw std::invalid_argument("host memory domain requires configured capacity");
    mc->ledger_ = std::make_shared<ModelPool::HostLedger>(total);
    for (const auto& pc : cfg.pools) {
        auto p = std::unique_ptr<ModelPool>(new ModelPool(pc.id, pc.size_bytes, pc.forever, mc->ledger_));
        for (const auto& t : pc.types) mc->by_type_[t.name()] = p.get();
        spdlog::info("cache pool '{}': {:.0f} GiB retention target{}, {} type(s)",
                     pc.id, pc.size_bytes / 1073741824.0,
                     pc.forever ? " (strongest retention preference)" : "", pc.types.size());
        mc->pools_.push_back(std::move(p));
    }

    spdlog::info("host physical domain: {} bytes total; pending and shared storage counted once", total);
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

// THE eviction weight of a type (evict_to_fit_ sorts by weight x age: below 1 goes first, above 1 last).
// A [type-<name>] section with the key overrides it; without one the type takes the figure tuned here, the same on
// every burrow (owner 2026-12-18: the defaults are in the code, not in one burrow's INI):
//   * a bake and the LoRA masters it is built from: [caches] sdxl_baked_evict_priority (0.10). A baked
//     variant is one user's, used about three times in its life; at a clean checkpoint's weight each new
//     bake displaced a clean base the cache map then read back (maltose 2026-09-21: 36 evict/re-admit
//     cycles in 10 minutes, every LoRA job 20-45 s waiting for room). LoRA masters live as briefly as the
//     bakes built from them (owner 2026-09-23).
//   * the standalone VAE: kStandaloneVaeEvictPriority (2.0). One ~161 MiB file serves every checkpoint of
//     its family and is the cheapest
//     resident to read back, so at weight 1 a ranking by bytes freed per reload cost takes the most-shared
//     object first and reloads it on nearly every job (glucose ran 2.00 from its INI; model_type.hpp).
//     A checkpoint's embedded VAE is one checkpoint's own (ModelSubkind::SdxlVae, the checkpoint's type): 1.0.
//   * a video or MOSS component, by its kind (plan 9.1: the figures each call site passed, now the kind's, so
//     every load of it is weighed the same; Q27): a text encoder is re-read cheaply from RAM and runs once a
//     job (H3/MOSS 0.4), a DiT is the job's longest-lived resident but the most expensive to keep (H3/MOSS
//     0.5), the autoencoders and LTX's small TAE are re-read in a fraction of a second (0.5, H3 audio 0.35),
//     LTX's connectors are tiny and run once (0.25).
//   * everything else: 1.0.
namespace {
double kind_evict_priority(ModelSubkind kind) noexcept {
    switch (kind) {
        case ModelSubkind::H3Text:            return 0.4;
        case ModelSubkind::H3Dit:             return 0.5;
        case ModelSubkind::H3VideoVae:        return 0.5;
        case ModelSubkind::H3AudioVae:        return 0.35;
        case ModelSubkind::LtxConnector:
        case ModelSubkind::LtxAudioConnector: return 0.25;
        case ModelSubkind::LtxTae:            return 0.5;
        case ModelSubkind::MossText:          return 0.4;
        case ModelSubkind::MossDit:           return 0.5;
        default:                              return 1.0;
    }
}
}  // namespace

double ModelCache::evict_priority_for(const ContentKey& key) const {
    const ModelType t = key.type();
    if (auto it = policy_.find(t.name()); it != policy_.end() && it->second.evict_priority)
        return *it->second.evict_priority;
    if (t.role == ModelRole::Bake || t.role == ModelRole::Lora) return baked_evict_priority_;
    if (t.role == ModelRole::Vae) return kStandaloneVaeEvictPriority;
    return kind_evict_priority(key.ref.subkind);
}

// (a pool of a tool that never brought the cache system up holds its models at the plain weight)
double ModelBase::evict_priority() const {
    return ModelCache::initialised() ? ModelCache::system().evict_priority_for(key()) : 1.0;
}

std::size_t ModelCache::host_bytes_total() const {
    std::lock_guard lock(ledger_->mu);
    return pools_.empty() ? 0 : pools_.front()->resident_bytes_locked_();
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
