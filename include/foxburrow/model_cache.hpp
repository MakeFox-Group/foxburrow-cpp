#pragma once

// ModelPool / ModelCache — named system-RAM master stores, declared in the INI.
//
// A pool holds MASTERS (ModelBase), keyed by ContentKey, with its own byte
// budget and its own LRU. A ModelType masters in exactly one pool, so heavy
// traffic in one family can never cold-evict another's weights -- measured on a
// nine-card burrow, image and video weights share one LRU today, so an image
// flood hands the cold re-read back to every video job.
//
// WHAT A POOL COUNTS. Materialised host bytes ONLY. There are two host layers
// today and the budget is applied to both: dispatcher.cpp builds four
// Cache<CachedSafetensors> for parsed files AND a Cache<Checkpoint> for
// materialised bags, with its own comment noting "worst-case host RAM for
// checkpoints is 2x it" -- which on a burrow configured with checkpoint_gib=350
// is 700 GiB nominal on a 503 GiB box. The fix is not a second budget: the
// raw-file layer is not a pool at all, it is transient input to produce(),
// released when the master publishes. Then size_gib means one thing.

#include "foxburrow/config.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/model_base.hpp"

#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

using PoolId = std::string;

class ModelPool {
public:
    using Producer = std::function<std::shared_ptr<ModelBase>()>;
    using OnEvict  = std::function<void(const ContentKey&)>;

    ModelPool(PoolId id, std::size_t size_bytes, bool forever);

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

    // Same, but the produce runs under a model_loader_gate permit -- the global
    // cold-disk-load concurrency limit that Cache<T> has always enforced and
    // that a bare Producer has no way to express. A host master whose produce
    // reads and parses a multi-GiB safetensors MUST use this: without it every
    // runner thread cold-loads at once and thrashes disk and host RAM.
    //
    // The permit is taken INSIDE the single-flight section, never around it.
    // get_or_produce parks a second caller for the same key on a latch, so
    // acquiring before the call would hold a permit while merely waiting --
    // strictly worse than not gating at all.
    //
    // `gp` receives a release callback for the Cache<T> idiom: a loader that
    // splits into a serial disk-read phase and a parallel CPU phase calls it
    // between the two, so the gate does not hold other cold loads through work
    // that is safe to run concurrently. Idempotent.
    using GateRelease   = std::function<void()>;
    using GatedProducer = std::function<std::shared_ptr<ModelBase>(GateRelease)>;
    std::shared_ptr<ModelBase> get_or_produce_gated(const ContentKey&,
                                                    const GatedProducer&);

    // Would admitting `bytes` exceed the budget with nothing evictable? This is
    // what "a forever pool that fills is a hard error" actually calls -- a pool
    // that never evicts has no safe behaviour on overflow, so it must fail the
    // load loudly and by name rather than silently pin past its budget.
    [[nodiscard]] bool would_overflow(std::size_t bytes) const;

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
    class HostReservation {
    public:
        HostReservation() = default;
        ~HostReservation();
        HostReservation(HostReservation&&) noexcept;
        HostReservation& operator=(HostReservation&&) noexcept;
        HostReservation(const HostReservation&)            = delete;
        HostReservation& operator=(const HostReservation&) = delete;
        [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    private:
        friend class ModelPool;
        HostReservation(ModelPool* p, std::size_t b) : pool_(p), bytes_(b) {}
        ModelPool*  pool_  = nullptr;
        std::size_t bytes_ = 0;
    };
    [[nodiscard]] HostReservation reserve_host(std::size_t bytes);

    void erase(const ContentKey&);
    // Trim to budget NOW, optionally protecting one key.
    //
    // RESTORED (it was deleted as "nothing could ever need it"). That was true
    // only while every master's host_bytes() was known at INSERT. It is not true
    // for ComponentModel: its master is built inside materialise(), which runs
    // AFTER get_or_produce has already inserted and charged the entry -- so
    // evict_to_fit_ sees 0 bytes and does nothing. The pool then discovers the
    // real size on the NEXT cold produce into that pool, and in steady state
    // (fixed model set, no new produces) it never discovers it at all and sits
    // over budget for the life of the process.
    //
    // `keep` protects the entry the caller just built, so trimming cannot evict
    // the very thing that triggered it.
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
    [[nodiscard]] std::size_t max_bytes() const noexcept { return max_bytes_; }
    [[nodiscard]] std::size_t entry_count() const;

    struct EntryInfo {
        ContentKey  key;
        std::string type;
        std::size_t bytes = 0;
        double      idle_s = 0.0;
        std::size_t lru_position = 0;   // 0 = most recently used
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
    // <1 is evicted first. Kept as a callback rather than a copy of the policy
    // map so there is one source of truth for it.
    void set_priority_lookup(std::function<double(ModelType)> f);

private:
    // `node`: the NUMA node the incoming master will land on (first-touch, so
    // the producing thread's node), or -1 when unknown / single-node. Relieving
    // the FLAT budget alone is not enough on a multi-node box: the bytes about
    // to be pinned land on one specific node, and evicting a master that lives
    // on a different one frees nothing where the pressure is.
    void evict_to_fit_(std::size_t incoming, std::unique_lock<std::mutex>&,
                       const ContentKey* keep = nullptr, int node = -1);
    void touch_lru_(const ContentKey&);

    PoolId      id_;
    std::size_t max_bytes_ = 0;
    bool        forever_   = false;

    mutable std::mutex mu_;
    struct Entry {
        std::shared_ptr<ModelBase> model;
        std::list<ContentKey>::iterator lru;
    };
    std::unordered_map<ContentKey, Entry, ContentKeyHash> map_;
    std::list<ContentKey> lru_;          // front = most recently used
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

    // Same sum, restricted to masters whose host bytes live on `node`.
    [[nodiscard]] std::size_t resident_bytes_on_node_locked_(int node) const;

    // PER-NODE CEILING, or 0 when this box has one node (then the flat budget
    // is the whole truth and every node path below is inert).
    //
    // NODES ARE NOT EQUAL, and a flat pool budget silently assumes they are.
    // Maltose: 528 GB on node 0, 264 GB on node 1, five GPUs on each. A master
    // is first-touched by the GpuRunner that loads it, so ~half a 590 GiB pool
    // wanted to live on a 264 GB node. Node 1 exhausted, and because the pages
    // are pinned they are immovable: kcompactd1 burned 40% of a core against
    // 29.9 billion failed migrations while every host allocation touching that
    // node stalled. Small GPU stages went 10-15x slower than the same work on
    // a healthy host — a VAE decode at 5885 ms against glucose's 398 ms.
    //
    // The global LRU could not fix it: evicting a node-0 master frees nothing
    // on node 1. Pressure has to be measured and relieved PER NODE.
    //
    // Derived from each node's real MemTotal, never a constant — see
    // no-guessed-sizes. Returns 0 for an unknown node so callers fall back to
    // the flat budget alone.
    [[nodiscard]] std::size_t node_ceiling_(int node) const;
    // node -> ceiling bytes. Empty on single-node boxes.
    std::unordered_map<int, std::size_t> node_ceilings_;

    // Bytes PROMISED to producers that have not inserted yet. Counted against
    // the budget alongside the resident sum so concurrent cold produces of
    // different keys see each other, instead of each measuring a budget none
    // has spent.
    std::size_t pending_  = 0;
    OnEvict     on_evict_;
    std::function<double(ModelType)> priority_of_;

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
    // Passing a config with no pools leaves the cache empty and every
    // pool_for() lookup throws, which is what keeps the legacy caches in force
    // until their engines actually move.
    static void init(const CachesConfig&);
    [[nodiscard]] static bool initialised() noexcept;

    [[nodiscard]] ModelPool& pool(const PoolId&);
    // Pool membership by TYPE, not family: ModelFamily has no member for an
    // upscaler, a bgremover, a VLM or a tagger, and does not separate a
    // checkpoint from its LoRAs.
    [[nodiscard]] ModelPool& pool_for(ModelType);
    [[nodiscard]] TypePolicy policy_for(ModelType) const;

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
    std::vector<std::unique_ptr<ModelPool>> pools_;
    std::unordered_map<std::string, ModelPool*> by_type_;   // ModelType::name()
    std::unordered_map<std::string, TypePolicy> policy_;
};

}  // namespace foxburrow
