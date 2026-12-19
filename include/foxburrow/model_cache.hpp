#pragma once

// One host memory domain funds every pool's physical allocations and pending
// preparations. INI pool sizes divide retention preference, not physical RAM;
// their checked sum is the domain's hard capacity. Cache retention always
// yields to accepted work, including the strongest (forever) preference.

#include "foxburrow/failure.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/host_storage_claim.hpp"
#include "foxburrow/lru_map.hpp"

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace foxburrow {

using PoolId = std::string;
class ModelPool;

// A deferred request owns its place in the admission queue. The domain keeps
// only weak references, so cancellation and failed attempts cannot strand it.
struct HostAdmissionTicket { bool fulfilled = false; };

class HostPreparationScope {
public:
    explicit HostPreparationScope(std::shared_ptr<HostAdmissionTicket> ticket = {},
        bool forecast = false, std::function<bool(const ContentKey&)> protect = {});
    ~HostPreparationScope();
    HostPreparationScope(const HostPreparationScope&) = delete;
    HostPreparationScope& operator=(const HostPreparationScope&) = delete;
    // The calling thread's preparation, or null.
    [[nodiscard]] static HostPreparationScope* current() noexcept;
    // A HELPER THREAD inside the current thread's preparation. The scope is
    // thread-local, and with it the preparation's turn in the admission queue:
    // a worker the preparation fans out to (parallel LoRA master reads)
    // reserved as a newcomer, behind every waiter, the preparation's own
    // ticket among them. A job with two LoRAs that had once been deferred was
    // then refused by its own place in the queue on every retry, for as long
    // as it lived, with room free (maltose, 2026-11-27: four jobs, the oldest
    // 46 minutes), and every cold read behind it was refused meanwhile. The
    // owning thread's scope must outlive every attached helper.
    class Attach {
    public:
        explicit Attach(HostPreparationScope* scope);
        ~Attach();
        Attach(const Attach&) = delete;
        Attach& operator=(const Attach&) = delete;
    private:
        HostPreparationScope* previous_;
    };
private:
    friend class ModelPool;
    HostPreparationScope* previous_ = nullptr;
    std::shared_ptr<HostAdmissionTicket> ticket_;
    bool forecast_ = false;
    std::function<bool(const ContentKey&)> protect_;
};

struct HostCapacitySnapshot {
    std::size_t limit_bytes = 0;
    std::size_t resident_bytes = 0;
    std::size_t pending_bytes = 0;
    std::size_t pool_resident_bytes = 0;
    std::size_t pool_pending_bytes = 0;
    std::size_t retention_target_bytes = 0;
};

// A preparation whose peak is more than the pool's whole configured capacity: no retirement makes it fit
// here, so it is too large for this burrow (another with more host memory may run it). The dispatcher tries
// the next, smaller representation on it.
class HostPeakTooLarge final : public JobFailure {
public:
    explicit HostPeakTooLarge(const std::string& message) : JobFailure(ErrorReason::TooLargeHere, message) {}
};

// A preparation may become runnable when physical owners retire. This is a
// scheduler result, not permission to allocate beyond the declared RAM budget.
class HostCapacityUnavailable : public JobFailure {
public:
    HostCapacityUnavailable(ModelPool& owner, const std::string& pool, std::size_t requested,
                            std::size_t retained, std::size_t limit,
                            std::optional<ContentKey> missing = std::nullopt,
                            std::shared_ptr<HostAdmissionTicket> queued = {},
                            std::function<bool()> publication_ready = {},
                            std::function<bool()> transaction_ready = {})
        : JobFailure(ErrorReason::HostFull, "host capacity unresolved in pool '" + pool +
              "': requested=" + std::to_string(requested) +
              " retained=" + std::to_string(retained) +
              " limit=" + std::to_string(limit)),
          pool(&owner), requested_bytes(requested), retained_bytes(retained), limit_bytes(limit),
          missing_key(std::move(missing)), ticket(std::move(queued)),
          ready_after_publication(std::move(publication_ready)),
          transaction_can_admit(std::move(transaction_ready)) {}
    ModelPool* const pool;
    const std::size_t requested_bytes;
    const std::size_t retained_bytes;
    const std::size_t limit_bytes;
    // A later publication can satisfy this request without its refused cold
    // allocation. Omitted for missing transforms of an already resident key.
    const std::optional<ContentKey> missing_key;
    const std::shared_ptr<HostAdmissionTicket> ticket;
    // Exact missing conversion publication; the predicate must retain only
    // weak source ownership so deferral itself cannot pin required capacity.
    const std::function<bool()> ready_after_publication;
    // Re-evaluate a complete preparation unit; replaces a suballocation quote.
    const std::function<bool()> transaction_can_admit;
};

// Preserve complete prerequisite feasibility when a later derived producer
// defers; exact already-published output receives its warm allocation credit.
[[noreturn]] void rethrow_host_transaction(const HostCapacityUnavailable& blocked,
    std::function<bool(std::size_t, const std::shared_ptr<HostAdmissionTicket>&)> feasible);

class ModelPool {
    struct HostLedger;
    struct PoolAccount;
    struct TransactionState;
public:
    using Producer = std::function<std::shared_ptr<ModelBase>()>;
    // (victim, incoming): `incoming` is the key whose admission forced this
    // eviction (evict_to_fit_'s `keep`), or nullptr when nothing was being
    // admitted (emergency release). The warmer needs the pair to tell a
    // victim its OWN forecast read displaced from one a job load displaced.
    using OnEvict  = std::function<void(const ContentKey&, const ContentKey*)>;

    ModelPool(PoolId id, std::size_t size_bytes, bool forever);
    ~ModelPool();
    ModelPool(const ModelPool&) = delete;
    ModelPool& operator=(const ModelPool&) = delete;

    [[nodiscard]] const PoolId& id() const noexcept { return id_; }
    [[nodiscard]] bool forever() const noexcept { return forever_; }

    // Lookup WITHOUT an LRU bump — for "is this already here" questions that
    // should not make a model look hotter than it is.
    [[nodiscard]] std::shared_ptr<ModelBase> get(const ContentKey&) const;

    // SINGLE-FLIGHT, and mandatory. get() followed by insert is check-then-act:
    // every GpuRunner thread misses, every one produces, and a 6.5 GiB bake
    // that takes ~2.1 s gets built N times. Concurrent callers for the SAME key
    // park on a per-key latch; a cold produce for key A never blocks a hit on B.
    std::shared_ptr<ModelBase> get_or_produce(const ContentKey&, const Producer&);

    // The winning producer selects reusable components and declares storage
    // before allocation. Warm hits and same-key waiters perform neither step.
    class Preparation;
    using PlannedProducer = std::function<std::shared_ptr<ModelBase>(Preparation&)>;
    std::shared_ptr<ModelBase> get_or_prepare(const ContentKey&, const PlannedProducer&);

    // Physical-domain admission after reclaiming eligible idle storage.
    [[nodiscard]] bool would_overflow(std::size_t bytes) const;

    // HOST ADMISSION TERM (deep-audit HP-2, now wired): can `bytes` be admitted
    // beside every physical owner the domain cannot evict? Unevictable = entries a job
    // holds (use_count()>1), entries `protect` names, entries a running stage
    // is reading on a card (a pinned row or a held module — exactly the states
    // in which evict_to_fit_'s device release declines), and pending_ promises.
    //
    // Evictable bytes are DEDUPED BY ALLOCATION IDENTITY, and an allocation
    // reachable from ANY unevictable entry is not evictable even when an idle
    // entry also names it: the CLIP/UNet masters carved out of a checkpoint bag
    // share the bag's slices, so "evict the idle UNet entry" frees nothing while
    // the bag is held. Counting that slice as evictable is how a pool admits a
    // load it cannot hold and sits over budget until the box OOMs.
    //
    // Two callers, two protect sets: a claim protects only in-use masters (the
    // bot's wanted list ORDERS victims, it never blocks accepted work); a
    // forecast read additionally protects the wanted masters, so a prefetch can
    // never evict something the bot values more than the thing it prefetches.
    using Protect = std::function<bool(const ContentKey&)>;
    [[nodiscard]] bool can_admit(std::size_t bytes, const Protect& protect = {},
        const std::shared_ptr<HostAdmissionTicket>& ticket = {},
        const std::vector<const void*>& required_allocations = {}) const;
    [[nodiscard]] HostCapacitySnapshot capacity_snapshot() const;
    // Sizes of the allocations charged to this pool that no pool entry names:
    // storage still alive after its entry left (a holder outside the pool),
    // or adopted buffers that were never an entry. Diagnostics only.
    [[nodiscard]] std::vector<std::size_t> detached_allocation_sizes() const;

    // Non-blocking "is a produce for this key in flight right now" probe. get()
    // cannot tell absent from being-produced, and a claim-time probe must never
    // park on the single-flight latch (that would hold the WS thread for the
    // whole multi-GiB read).
    [[nodiscard]] bool producing(const ContentKey&) const;

    // Every key with a produce in flight right now (the single-flight latches),
    // for the host_cache.loading advert: a job's own load prep or a reactive
    // in-lane load is a read that has STARTED on this host exactly like one the
    // warmer began, and the bot's hold logic keys "some asked burrow is reading"
    // on that list. O(in-flight) under mu_; never parks on a latch.
    [[nodiscard]] std::vector<ContentKey> producing_keys() const;

    // Bot-authored retention PREFERENCE (the cache map). Returns 0 = not wanted,
    // else the map rank (1 = most wanted). Consulted by evict_to_fit_: unwanted
    // entries are victims first; wanted ones go least-wanted-first only when
    // nothing else can free bytes — a preference with authority, never a veto.
    // Called UNDER mu_ from the victim loop, so it must never re-enter the pool.
    // Lock order: pool mu_ -> the lookup's own mutex, never the reverse.
    void set_wanted_lookup(std::function<int(const ContentKey&)> f);

    // Fired AFTER a produce publishes its latch (no pool lock held), on the
    // producing thread. Twin of set_on_evict. Drives the status dirty wake so a
    // landed host load is advertised within one frame instead of up to 5 s late
    // at the heartbeat — an ETA-timed re-offer must not bounce off a stale
    // "cold" advert.
    using OnInsert = std::function<void(const ContentKey&)>;
    void set_on_insert(OnInsert cb);

    // PRE-COMMIT against the budget for a master that is about to be built.
    //
    // get_or_produce is single-flight per KEY, which stops the same model being
    // built twice — it does nothing about two DIFFERENT keys being built at
    // once. Each producer charges the pool only when it INSERTS, so N concurrent
    // producers all measure a budget that none of them has spent yet and the
    // pool peaks at budget + (N-1) x master. A materialised SDXL bag is ~6.5 GiB
    // and a bake takes ~2.1 s to build, so that window is wide and the overshoot
    // is whole GiB.
    //
    // Reserving makes the in-flight bytes visible to everyone else's admission
    // for the duration. RAII: the reservation is a PLACEHOLDER, released on
    // destruction — by then the produce has either inserted (and charged its
    // real, measured bytes) or thrown (and charged nothing). Never call this
    // holding the pool mutex.
    class HostReservation : public HostStorageClaim {
    public:
        HostReservation() = default;
        ~HostReservation();
        HostReservation(HostReservation&&) noexcept;
        HostReservation& operator=(HostReservation&&) noexcept;
        HostReservation(const HostReservation&)            = delete;
        HostReservation& operator=(const HostReservation&) = delete;
        [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
        void bind(const void* allocation_identity) override;
        const void* accounting_owner() const noexcept override { return ledger_.get(); }
    private:
        friend class ModelPool;
        HostReservation(std::shared_ptr<HostLedger> ledger,
                        std::shared_ptr<PoolAccount> account, std::size_t b)
            : ledger_(std::move(ledger)), account_(std::move(account)), bytes_(b) {}
        void retire_locked_() noexcept;
        std::shared_ptr<HostLedger> ledger_;
        std::shared_ptr<PoolAccount> account_;
        std::size_t bytes_ = 0;
        const void* identity_ = nullptr;
        std::shared_ptr<TransactionState> transaction_;
    };
    // A complete declared preparation batch owns one physical-domain promise.
    // Nested source producers split it into their ordinary allocation claims.
    class Transaction {
    public:
        Transaction(ModelPool& pool, std::size_t peak_bytes);
        // Spend a promise funded earlier (see top_up): the credit becomes this
        // transaction's remaining, grown to `peak_bytes` when it is short. A
        // null fund is the plain constructor.
        Transaction(ModelPool& pool, std::size_t peak_bytes, std::shared_ptr<HostReservation> fund);
        ~Transaction();
        Transaction(const Transaction&) = delete;
        Transaction& operator=(const Transaction&) = delete;
    private:
        friend class ModelPool;
        Transaction* previous_ = nullptr;
        std::shared_ptr<TransactionState> state_;
    };

    // A HELPER THREAD inside the current thread's transaction. The credit is
    // thread-local; a worker the preparation fans out to (parallel LoRA
    // master reads) carves from the same promise while this is alive. The
    // owning thread's Transaction must outlive every attached helper.
    class TransactionAttach {
    public:
        explicit TransactionAttach(Transaction* transaction);
        ~TransactionAttach();
        TransactionAttach(const TransactionAttach&) = delete;
        TransactionAttach& operator=(const TransactionAttach&) = delete;
    private:
        Transaction* previous_;
    };
    static Transaction* current_transaction() noexcept;

    // `incoming` = the key the reservation is making room FOR, forwarded to
    // the evict callback so a victim can be attributed to its displacer.
    [[nodiscard]] HostReservation reserve_host(std::size_t bytes,
                                               const ContentKey* incoming = nullptr);
    // A FUND: a reservation one thread makes for work another thread does
    // later. The SDXL GPU bake's CPU warm stage carves its bake peak out of
    // its own compound transaction and keeps it past that transaction's end,
    // so the pool cannot fill up in the gap before the GPU bake stage runs
    // (that gap is where 18 maltose jobs bounced on 2026-09-21). Crediting the
    // fund back into a transaction needs a promise at least `total_bytes`
    // large: a short one is grown in place, the delta admitted like a fresh
    // reserve_host (evict-to-fit, ticket turn, HostCapacityUnavailable). A
    // fund already large enough is returned unchanged; an empty one is a
    // plain reserve_host. Never call this holding the pool mutex.
    [[nodiscard]] HostReservation top_up(HostReservation credit, std::size_t total_bytes,
                                         const ContentKey* incoming = nullptr);
    // Adopt a transport allocation that physically exists before job
    // admission. Reclaim idle cache entries where possible, then record the
    // actual allocation even if active owners temporarily leave the domain
    // above its retention limit. Omitting it would make subsequent admission
    // reason from fictional free RAM; refusing it cannot undo the receive.
    [[nodiscard]] std::shared_ptr<HostStorageClaim> adopt_existing_host(
        std::size_t bytes, const void* allocation_identity);
    [[nodiscard]] Weights::StorageAllocator storage_allocator(ContentKey incoming) {
        return [this, incoming = std::move(incoming)](std::size_t bytes) {
            return std::make_shared<HostReservation>(reserve_host(bytes, &incoming));
        };
    }

    class Preparation {
    public:
        // One peak claim, after component selection and before storage allocation.
        void reserve(std::size_t bytes);
        [[nodiscard]] std::size_t capacity_limit() const;
        // Split storage from the peak claim without refunding capacity. The
        // allocation owns its part independently of checkpoint publication.
        [[nodiscard]] std::shared_ptr<HostStorageClaim> storage(std::size_t bytes);
        // Keep already resident owners of selected shared allocations available
        // through publication, so preparation cannot evict its own source masters.
        void protect(const std::vector<const void*>& allocation_ids);
    private:
        friend class ModelPool;
        Preparation(ModelPool& pool, const ContentKey& key) : pool_(pool), key_(key) {}
        ModelPool& pool_;
        const ContentKey& key_;
        std::shared_ptr<HostReservation> reservation_;
        std::vector<std::shared_ptr<ModelBase>> protected_;
        bool reserved_ = false;
    };

    // Remove only an idle master whose device copies grant retirement.
    // A live holder or declined device release leaves the entry available.
    void erase(const ContentKey&);
    // Reconcile discovered physical storage against the domain capacity while
    // retaining the caller's selected master. Pool targets never strand RAM.
    void trim_to_budget(const ContentKey* keep = nullptr);
    void set_on_evict(OnEvict cb);

    // EMERGENCY HOST EVICTION. Release at least `want_bytes` of this pool's
    // host masters, coldest first, IGNORING the budget and IGNORING forever.
    //
    // This exists for one situation: a model file cannot be read into RAM
    // because the box has run out. A burrow that cannot load the model it was
    // just handed is not a burrow, so at that point nothing resident is worth
    // more than the read that is failing -- not the always-on tools, not the
    // other family's warm set. Everything is fair game and the pool that made
    // the request is not spared. Returns bytes actually released (dedup'd by
    // allocation identity, same as resident_bytes()). Fires on_evict_ so the
    // pipelines holding an evicted checkpoint are shed as usual.
    std::size_t emergency_release(std::size_t want_bytes);

    // Drop masters that are DEAD: no host bytes, no device copy left on any
    // card, and nobody but this pool holding them. Returns how many went.
    //
    // Needed because the byte-driven evictor cannot touch them -- evicting a
    // host-weightless master frees zero host bytes, so it can never move
    // evict_to_fit_ toward its goal and is skipped there by design. Without a
    // second path those masters are IMMORTAL, which is precisely what
    // ComponentStore's old private map did: it had no erase at all, so every
    // distinct payload the process ever saw kept a loader closure and a
    // SafetensorsFile mapping alive until exit.
    //
    // Deliberately does NOT fire on_evict_. That callback sheds pipelines
    // holding an evicted checkpoint; a master with no copies and no holders is
    // not something any pipeline is using, so announcing it as an eviction
    // would shed live work for a reclaim that freed nothing anyone wanted.
    std::size_t reap_dead();

    [[nodiscard]] std::size_t resident_bytes() const;
    // Forecast cache-map budget; physical capacity is capacity_snapshot().
    [[nodiscard]] std::size_t max_bytes() const noexcept { return max_bytes_; }
    [[nodiscard]] std::size_t entry_count() const;

    struct EntryInfo {
        ContentKey  key;
        std::string type;
        std::size_t bytes = 0;
        double      idle_s = 0.0;
        std::size_t lru_position = 0;   // 0 = most recently used
        bool        in_use = false;     // use_count()>1: a job holds it (unevictable)
    };
    [[nodiscard]] std::vector<EntryInfo> entries() const;

    // Visit every resident master. entries() deliberately returns METADATA, so
    // a caller that must read something off the model itself -- the SDXL status
    // endpoint reads each checkpoint's baked_lora_sig to build warm_baked, and
    // the cache-key stem cannot answer that because a baked variant's stem
    // collapses to the clean one -- has no way to reach the value through it.
    //
    // Mirrors Cache<T>::snapshot_values, including the reason it exists: copy
    // the small fields you need out under the lock and build anything larger
    // outside it. `fn` runs WITH the pool lock held, so it must not re-enter
    // the pool.
    void snapshot_values(
        const std::function<void(const std::shared_ptr<ModelBase>&)>& fn) const;

    // Per-type eviction priority, supplied by ModelCache from [type-<name>].

private:
    friend class ModelCache;
    ModelPool(PoolId id, std::size_t size_bytes, bool forever,
              std::shared_ptr<HostLedger> domain);
    [[nodiscard]] std::size_t pool_resident_bytes_locked_() const;
    [[nodiscard]] bool ticket_eligible_locked_(const std::shared_ptr<HostAdmissionTicket>&) const;
    [[nodiscard]] std::shared_ptr<HostAdmissionTicket> deferred_ticket_locked_();
    // Keep reservation credit charged while eviction temporarily releases mu_.
    // A prepared model's additional allocations are recomputed after each unlock.
    void evict_to_fit_(std::size_t incoming, std::unique_lock<std::mutex>&,
                       const ContentKey* keep = nullptr,
                       std::size_t reservation_credit = 0,
                       const ModelBase* prepared = nullptr);
    [[nodiscard]] std::size_t additional_bytes_locked_(const ModelBase&) const;
    [[nodiscard]] bool fits_locked_(std::size_t incoming,
                                    std::size_t reservation_credit = 0) const;
    void admit_pending_locked_(std::size_t bytes, std::unique_lock<std::mutex>&,
                               const ContentKey* incoming);
    struct TransactionState {
        explicit TransactionState(HostReservation credit)
            : parent(credit.transaction_), remaining(std::move(credit)) {}
        std::shared_ptr<TransactionState> parent;
        HostReservation remaining;
        bool active = true; // all access under the physical-domain mutex
    };
    struct Produced {
        // Reverse destruction order keeps storage charged through failed cleanup.
        std::shared_ptr<HostReservation> reservation;
        std::vector<std::shared_ptr<ModelBase>> protected_models;
        std::shared_ptr<ModelBase> model;
    };
    std::shared_ptr<ModelBase> get_or_produce_owned_(
        const ContentKey&, const std::function<Produced()>&);
    struct Retirement {
        bool removed = false;
        std::size_t bytes = 0;
    };
    Retirement retire_locked_(const ContentKey&, std::unique_lock<std::mutex>&,
                              const ContentKey* incoming = nullptr);

    PoolId      id_;
    std::size_t max_bytes_ = 0;
    bool        forever_   = false;

    struct PoolAccount {
        PoolId id;
        std::size_t pending = 0;
    };
    struct HostAllocation {
        std::size_t bytes = 0;
        std::shared_ptr<PoolAccount> account;
    };
    struct HostLedger {
        explicit HostLedger(std::size_t limit) : limit_bytes(limit) {}
        std::mutex mu;
        const std::size_t limit_bytes;
        std::size_t pending = 0;
        std::unordered_map<const void*, HostAllocation> allocations;
        std::vector<ModelPool*> pools; // protected by mu; no owning cycle
        std::deque<std::weak_ptr<HostAdmissionTicket>> waiters;
    };
    // Leases retain the domain and attribution after cache/pool destruction.
    std::shared_ptr<HostLedger> ledger_;
    std::shared_ptr<PoolAccount> account_;
    std::mutex& mu_;
    struct Entry {
        std::shared_ptr<ModelBase> model;
        bool retiring = false;
    };
    // The pool's entries, most recently used first. Unbounded: the pool evicts by its own rule (bytes, pins,
    // unload hooks: evict_to_fit_, emergency_release, reap_dead), never by count.
    LruMap<ContentKey, Entry, ContentKeyHash> map_{LruMap<ContentKey, Entry, ContentKeyHash>::Unbounded{}};
    // (`resident_` DELETED — an incremental byte counter charged at insert and
    //  refunded at erase. It could not see bytes that appear LATER, and for
    //  every ComponentModel they do: the host master is a D2H capture of what
    //  the family's loader produced, so it cannot exist until the first device
    //  load, long after the pool inserted the master at zero. Summed from the
    //  map instead — see resident_bytes_locked_.)
    //
    // Summed live under mu_. Entries number in the tens and host_bytes() is a
    // load, so this is cheap and, unlike a counter, cannot drift.
    [[nodiscard]] std::size_t resident_bytes_locked_() const;

    // Bytes promised to unpublished producers or retained during destruction
    // outside the pool mutex. Counted against
    // the budget alongside the resident sum so concurrent cold produces of
    // different keys see each other, instead of each measuring a budget none
    // has spent.
    std::size_t& pending_;
    // Physical owners remain charged even when no checkpoint entry survives.
    // Allocation leases own these rows; map entries only reference their bytes.
    std::unordered_map<const void*, HostAllocation>& allocations_;
    OnEvict     on_evict_;
    OnInsert    on_insert_;
    std::function<int(const ContentKey&)> wanted_of_;

    // Per-key produce latch. Deliberately NOT the pool mutex: a slow cold
    // produce must not block hits on unrelated keys.
    struct Latch {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::shared_ptr<ModelBase> value;
        std::exception_ptr error;
    };
    std::unordered_map<ContentKey, std::shared_ptr<Latch>, ContentKeyHash> inflight_;
};

class ModelCache {
public:
    static ModelCache& system();

    // Builds the pools from config. Validation already happened at parse time
    // (unknown type, type in two pools, a producible type nobody claims -- all
    // fatal there, naming the section), so this only wires what was accepted.
    // The checked sum of nonzero targets is the hard domain capacity. Empty
    // or overflowing configurations are refused, never treated as unlimited.
    static void init(const CachesConfig&);
    [[nodiscard]] static bool initialised() noexcept;

    [[nodiscard]] ModelPool& pool(const PoolId&);
    // Pool membership by TYPE, not family: ModelFamily has no member for an
    // upscaler, a bgremover, a VLM or a tagger, and does not separate a
    // checkpoint from its LoRAs.
    [[nodiscard]] ModelPool& pool_for(ModelType);
    [[nodiscard]] double evict_priority_for(const ContentKey&) const;

    [[nodiscard]] std::size_t host_bytes_total() const;
    [[nodiscard]] std::vector<ModelPool*> pools();

    // Cross-pool emergency host release -- see ModelPool::emergency_release.
    // Drains pools round-robin, coldest entry per pool per pass, until
    // `want_bytes` are freed or every pool is empty. Returns bytes freed.
    // Safe to call from a loader thread: takes no pool lock across the whole
    // sweep, only per-eviction.
    std::size_t emergency_release(std::size_t want_bytes);

    // Find a master by CONTENT alone, across every pool. Does not bump LRU and
    // never produces.
    //
    // For callers that hold a payload digest but not the identity that produced
    // it -- ComponentStore's resident_copy()/drop() are given (payload, device,
    // dtype) and nothing else, so they cannot name a pool. ContentKey compares
    // and hashes on the payload only when the hash is valid, so a key carrying
    // just the digest matches the stored one. Scanning is fine: pools number in
    // the low single digits, and the alternative -- a payload->pool side index --
    // is a second map that can disagree with the first, which is the exact defect
    // this unification exists to remove.
    [[nodiscard]] std::shared_ptr<ModelBase> find(const ContentKey&) const;

private:
    ModelCache() = default;
    std::shared_ptr<ModelPool::HostLedger> ledger_;
    std::vector<std::unique_ptr<ModelPool>> pools_;
    std::unordered_map<std::string, ModelPool*> by_type_;   // ModelType::name()
    std::unordered_map<std::string, TypePolicy> policy_;
    double baked_evict_priority_ = 0.10;   // [caches] sdxl_baked_evict_priority: a bake's and a LoRA master's weight
    static constexpr double kStandaloneVaeEvictPriority = 2.0;   // the one VAE file every checkpoint shares
};

}  // namespace foxburrow
