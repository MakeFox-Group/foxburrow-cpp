#pragma once

// GpuLedger — per-device source of truth for GPU-resident state.
//
// Every cache that can hold weights on a CUDA device (SDXL SdxlComponentOwner,
// UpscalerCache, TaggerCache, BgremoverCache, override VAE files held in
// vae_cache) registers each loaded item with the per-device registry. The
// registry owns:
//
//   • Identity        — a unique Token per loaded item, with kind/family/
//                       label so /vram can render it without each cache
//                       having to expose internals.
//   • Size            — bytes actually resident, MEASURED at register time
//                       (cudaMemGetInfo delta around the load) — never a
//                       hardcoded estimate.
//   • Recency         — last_used updated on every touch; drives LRU.
//   • Pin             — never-evict marker (operator-controlled).
//   • Unload hook     — std::function<void()> the cache provides; the
//                       registry calls this when evicting. The cache is
//                       responsible for actually dropping the tensors and
//                       calling empty_cache() inside the hook.
//
// Eviction is the registry's job alone — caches do not decide what to drop.
// Callers ask the registry to make room (`reserve_for`) or to handle an OOM
// (`recover_oom`); the registry picks the LRU non-active non-pinned entries,
// invokes their unload hooks in order, and reports bytes freed.
//
// Concurrency: thread-safe. Held by Dispatcher::Worker (one per CUDA worker),
// looked up via Dispatcher::vram_registry(device) for cross-thread loaders.

#include "foxburrow/component_id.hpp"   // §7.6.2 ComponentPayloadHash (content residency)
#include "foxburrow/vram_ledger.hpp"    // Token / Entry / EntrySnapshot / ... (the vocabulary)
#include "foxburrow/stage_peak_meter.hpp"

#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class GpuLedger;

// RAII handle for a transient VRAM reservation — the activation / cuDNN
// workspace bytes an in-flight stage is about to allocate. While alive it
// holds those bytes in the registry's deterministic ledger so concurrent
// admission on the SAME device (the other runner thread, a cross-thread aux
// load) sees them and won't double-commit the card past its budget. Released
// automatically when the stage scope exits. Move-only.
//
// This is the mechanism that replaces the old racy "read cudaMemGetInfo free,
// hope nobody else allocates" admission: reservations make the in-flight peak
// VISIBLE to the ledger between the headroom check and the actual alloc.
// VRAMReservation, AdmissionStatus and AdmissionResult now live in
// vram_ledger.hpp. They need only a forward declaration of this class, so
// keeping them here forced three files to include the whole residency
// implementation for one RAII type. `release()` is still defined in
// vram_registry.cpp, where the full class is available.

class GpuLedger {
public:
    // The ledger vocabulary this class operates on. It is DEFINED in
    // vram_ledger.hpp, not here, so a caller that merely needs to name a token
    // or build an entry does not have to include the whole residency
    // implementation. These aliases exist because the class implementation
    // spells them unqualified throughout; they are not a compatibility path for
    // callers, and they disappear when GpuLedger folds into Gpu.
    using Token            = ledger::Token;
    static constexpr Token kInvalidToken = ledger::kInvalidToken;
    using Entry            = ledger::Entry;
    using EntrySnapshot    = ledger::EntrySnapshot;

    explicit GpuLedger(torch::Device device);

    GpuLedger(const GpuLedger&) = delete;
    GpuLedger& operator=(const GpuLedger&) = delete;

    torch::Device device() const { return device_; }

    // Register a freshly-loaded entry. The caller has just finished the load
    // (weights on GPU). `bytes_measured` should be the actual cudaMemGetInfo
    // delta from before-load to after-load on this device. Returns the Token
    // that the caller will use to touch/pin/unregister.
    Token register_entry(Entry e);

    // Mark the entry "used now" — moves it to the front of the LRU list.
    // Resize a live entry IN PLACE, keeping its token identity. Returns false
    // if the token is unknown (already evicted/forgotten).
    //
    // This exists so a caller whose entry grows or shrinks does not have to
    // forget+re-register. Token churn is dangerous for anything that has been
    // admitted: a stage reservation pins the token it saw at admission time
    // and unpins exactly that token on release, so swapping in a fresh token
    // afterwards leaves the live entry UNPINNED (evictable mid-stage) while
    // the reservation's release unpins a token that no longer exists. Setting
    // bytes in place preserves pin state, reservation membership, load time
    // and access history.
    bool set_bytes(Token t, std::size_t bytes);

    void touch(Token t);

    // Set/clear pinned status. Pinned entries are never evicted.
    void pin(Token t, bool pinned);

    // True iff `t` still names a live registry entry. Tokens are monotonic and never
    // recycled, so this is a sound validity test for a cached token: false means the
    // entry it named is definitively gone (evicted), not that it was reused.
    // Cheaper than snapshot() (which locks and deep-copies + scores every entry) when
    // the caller only needs "does this token still exist?".
    bool is_resident(Token t) const;

    // True iff the token is currently pinned (an in-flight stage is using it).
    // Lets a caller decide whether an idle pipeline's components are safe to shed.
    bool is_pinned(Token t);

    // The set of tokens currently pinned — i.e. the genuinely in-use /
    // just-claimed components a running stage holds (the legitimate admission
    // path pins its keep-set + at-output LoRA BEFORE reserving, and the
    // VRAMReservation RAII unpins them at stage end). A foreign-thread eviction
    // caller (cross-GPU placement) passes this as the hard_active keep-set so it
    // cannot evict a tensor a runner is mid-forward on (audit HIGH: placement
    // eviction-vs-inflight UAF). Empty when nothing is pinned.
    std::unordered_set<Token> pinned_tokens() const;

    // Unregister WITHOUT calling unload (caller already dropped the state).
    void forget(Token t);

    // Why an unload() freed nothing. A zero return has FOUR distinct causes and
    // they call for different responses, so a caller that reports one of them as
    // the explanation for all four is lying to whoever reads the log.
    enum class UnloadOutcome : std::uint8_t {
        Freed,      // hook released the storage; bytes debited, entry erased
        Declined,   // hook returned false — a live holder still references it
        InFlight,   // another thread had already claimed this entry for unload.
                    // Dormant at parallel_stages=1 and REACHABLE under GPU-split,
                    // where two lanes evict against one shared ledger.
        Pinned,     // pinned between the caller's candidate scan and this call
        Gone,       // no such entry: never registered, or erased by a racing unload
    };

    // Force-unload one entry. Returns the bytes that were freed (the entry's
    // recorded `bytes`), or 0 if nothing was freed — pass `outcome` to learn
    // which of the five cases above applied.
    //
    // `respect_pins` is for SCAN-THEN-UNLOAD callers only — reserve_for,
    // recover_one_oom, hard_teardown — which pick victims under a shared lock
    // and unload outside it, so a token can be pinned in between. An OWNER
    // releasing its own component (SdxlComponentOwner::unload_unet, a family
    // pipeline dropping its handle) must NOT respect pins: the terminal-OOM
    // teardown runs while the failing stage's own reservation still pins the
    // very UNet it exists to free, so honouring the pin there made
    // drop_all_pipelines unable to free the working set it was written for.
    std::size_t unload(Token t, UnloadOutcome* outcome = nullptr,
                       bool respect_pins = false);

    // Free space for an upcoming allocation. Two-tier eviction policy:
    //
    //   • `hard_active` MUST NOT be evicted. These are the tokens the
    //     CURRENT step is actively using (the keep set passed to
    //     ensure_vram_for_stage).
    //
    //   • `soft_active` is preferred-keep. Typically the OTHER components
    //     of the SAME model that the next stage / next job will need —
    //     evicting them is allowed but only AFTER all non-active
    //     non-pinned entries have been considered.
    //
    // Algorithm — SEQUENTIAL, score-ascending, credited by MEASURED bytes:
    //   Order the (non-pinned ∧ ∉ hard_active) entries stale-tier first and
    //   soft-active second, ascending by keep-score within each tier. Unload
    //   them in that order, crediting each by the allocator's ACTUAL `live`
    //   (allocated_bytes) drop rather than its declared Entry.bytes, and stop
    //   the moment the credited total reaches bytes_needed. An unload that
    //   frees nothing — a declined shared module — contributes 0 and the loop
    //   simply moves on, which is what makes eviction self-heal a reference
    //   leak instead of wedging on it.
    //
    // This is deliberately NOT the exhaustive minimum-subset search. That
    // algorithm lives in estimate_eviction(), which PROJECTS a cost from
    // declared bytes and never unloads anything; a projection can afford to
    // enumerate subsets because it does not have to be right about what a
    // shared payload will actually release. This header used to document that
    // solver as if it were this function.
    //
    // Calls c10::cuda::CUDACachingAllocator::emptyCache() when at least one
    // unload actually FREED something, so the released VRAM goes back to the
    // driver rather than sitting in the torch allocator's cache — a declined
    // unload alone does not trigger it, because there is nothing to return.
    //
    // Returns total bytes freed. Verbose log shows the residency snapshot
    // before, every candidate with its tier tag and score, and — when an
    // unload frees nothing — whether that was a live holder DECLINING or a
    // concurrent evictor having already claimed the entry.
    // `allow_soft = false` confines eviction to the STALE tier: the loop
    // stops when stale is exhausted instead of widening to soft. Admission
    // STEP 2 requires this. Its `EV >= deficit` guard sums DECLARED bytes
    // while the loop credits MEASURED live deltas, so an unload that frees
    // less than it declared (a declined unload frees 0) could otherwise run
    // stale dry and spill into soft entries the caller's own stage is about
    // to reuse — the exact outcome STEP 2 exists to prevent.
    std::size_t reserve_for(std::size_t bytes_needed,
                            const std::unordered_set<Token>& hard_active,
                            const std::unordered_set<Token>& soft_active,
                            bool allow_soft = true);

    // Single-tier overload — back-compat for legacy callers. Treats
    // `active` as hard_active; soft_active is empty.
    std::size_t reserve_for(std::size_t bytes_needed,
                            const std::unordered_set<Token>& active) {
        return reserve_for(bytes_needed, active, {});
    }

    // Predictive eviction cost — for the cross-card placement
    // decision. Returns (bytes_freeable, sum_of_reload_ms_for_evicted)
    // WITHOUT actually evicting. Allows the scheduler to estimate
    // "what would running this stage on this card cost?" before
    // committing to the worker.
    using EvictionEstimate = ledger::EvictionEstimate;
    EvictionEstimate estimate_eviction(
        std::size_t bytes_needed,
        const std::unordered_set<Token>& hard_active,
        const std::unordered_set<Token>& soft_active) const;

    // OOM recovery: pick the single LRU non-active non-pinned entry, unload
    // it, empty_cache, return bytes freed. Returns 0 when there is nothing
    // left to free (caller must propagate the OOM). Designed to be called in
    // a retry loop.
    std::size_t recover_one_oom(const std::unordered_set<Token>& active);

    // True if any non-active non-pinned entries remain.
    bool has_evictable(const std::unordered_set<Token>& active) const;

    // Hard tear-down: unload EVERY non-pinned entry not in `active`,
    // call empty_cache, return total bytes freed. The most aggressive
    // recovery step — used by `with_oom_recovery` when both
    // emptyCache and the per-entry recovery loop have failed. The
    // device is left with only the caller's currently-needed handles
    // resident; everything else will be reloaded on next use.
    //
    // NOTE: any entry whose unload hook releases persistent allocator
    // scratch will also have that scratch released — this is what
    // breaks accumulation of cached intermediates across /upscale runs.
    std::size_t hard_teardown(const std::unordered_set<Token>& active);


    // Result of sample_fragmentation(): the default-pool-scoped fragmentation
    // picture + the teardown recommendation. All byte figures are DEFAULT-POOL
    // ONLY (the per-device aggregate getDeviceStats folds in private pools — the
    // retained tagger MemPool — which emptyCache({0,0}) cannot release, so the
    // aggregate ratio reports phantom fragmentation; we scope to {0,0}).
    using FragSample = ledger::FragSample;

    // Allocator-fragmentation probe (EXPECTATIONS §4 / events.hpp::
    // AllocatorFragmented). Walks the DEFAULT-pool segments via
    // CUDACachingAllocator::snapshot({0,0}, include_traces=false) to compute the
    // inactive-split ratio and the largest contiguous free run (private pools,
    // i.e. the tagger MemPool, are filtered out so they can't trip a phantom
    // teardown). Publishes AllocatorFragmented on a high ratio. When the ratio
    // AND the absolute inactive floor are both crossed, confirms a REAL
    // contiguity wall (largest free run < largest resident weight) via the
    // purpose-built cacheInfo() cross-check, runs the cheap proactive
    // emptyCache, re-samples, and only sets defrag_recommended if the wall
    // SURVIVES the cheap path. The caller (GpuRunner, at a job boundary) applies
    // the inflight/quiesce/interval gates before escalating to hard_teardown.
    FragSample sample_fragmentation();

    // Re-measure trapped_bytes_ (see its declaration). Call after any emptyCache
    // that can hand whole segments back to the driver — otherwise available_bytes()
    // keeps subtracting bytes the card no longer has trapped. Re-measures rather
    // than zeroing: emptyCache returns only FULLY-free segments, so the remainder
    // inside segments that still hold live blocks is genuinely still trapped.
    void refresh_trapped_bytes();
    // Reserved-but-UNALLOCATABLE bytes: cache the allocator holds in segments it
    // cannot hand back because each still has a live block in it. Already netted
    // out of available_bytes(); exposed so ADMISSION can net it out of the
    // budget too — a static ceiling that ignores fragmentation over-admits
    // exactly as this member's own comment describes.
    [[nodiscard]] std::size_t trapped_bytes() const {
        return trapped_bytes_.load(std::memory_order_relaxed);
    }

    // --- Fragmentation-teardown quiescence -----------------------------------
    // A full-card teardown frees modules; if a foreign thread (the WS tagger on
    // the asio pool, http_server.cpp) is mid-forward on this device, that is a
    // cross-thread UAF. The defrag controller takes frag_quiesce_mu EXCLUSIVELY
    // (try) before a teardown; foreign device ops take it SHARED (+bump the
    // counter) for the duration of their forward. A live forward → the
    // controller's try-exclusive fails OR the counter is non-zero → teardown
    // defers to the next boundary. (Generation + cross-GPU aux already gate via
    // inflight_, which reserve_aux/admit_activation bump; this covers the tagger
    // path, which bypasses both.)
    std::shared_mutex& frag_quiesce_mu() { return frag_quiesce_mu_; }
    int foreign_aux_inflight() const {
        return foreign_aux_inflight_.load(std::memory_order_acquire);
    }
    int inflight() const { return inflight_.load(std::memory_order_relaxed); }

    // CARD-WIDE CONTENTION CLOCK — cumulative milliseconds LOST to sharing,
    // accrued as dt*(N-1)/N while N reservations are in flight, and including
    // the interval still open right now.
    //
    // Fair-share, not a boolean: with N stages interleaving on one card each
    // gets ~1/N of the throughput, so (N-1)/N of the elapsed time is the share
    // the others took and 1/N is this stage's own work. A boolean clock would
    // bill two fully-overlapped 5.8 s denoises 5.8 s of contention EACH, clamp
    // their compute to 0, and emit zero-duration rows — the same useless
    // telemetry as the bug below, reached by a different route.
    //
    // GpuRunner bills contention out of a stage's pure compute, and it used to
    // do that by stamping a start time before run() and treating the WHOLE stage
    // span as contended if any other reservation existed at either sample point.
    // A 50 ms pinned tagger landing at the end of a 13 s stage therefore
    // subtracted all 13 s, clamped compute to 0, and emitted a zero-duration
    // queue_stages row — the exact opposite of the honest-compute goal that
    // block states, and reachable at the default parallel_stages=1 via the
    // tagger or a cross-GPU aux decode.
    //
    // Sampling this before and after gives the OVERLAPPED time, not the span.
    std::int64_t contended_ms() const;

    // RAII scope a foreign-thread device op (tagger forward) wraps around its
    // CUDA work: shared-locks frag_quiesce_mu + bumps foreign_aux_inflight, so a
    // concurrent teardown can neither start under it nor miss it.
    class ForeignAuxScope {
    public:
        explicit ForeignAuxScope(GpuLedger* reg)
            : reg_(reg),
              lk_(reg ? std::shared_lock<std::shared_mutex>(reg->frag_quiesce_mu_)
                      : std::shared_lock<std::shared_mutex>()) {
            if (reg_) reg_->foreign_aux_inflight_.fetch_add(1, std::memory_order_acq_rel);
        }
        ~ForeignAuxScope() {
            if (reg_) reg_->foreign_aux_inflight_.fetch_sub(1, std::memory_order_acq_rel);
        }
        ForeignAuxScope(const ForeignAuxScope&) = delete;
        ForeignAuxScope& operator=(const ForeignAuxScope&) = delete;
    private:
        GpuLedger* reg_ = nullptr;
        std::shared_lock<std::shared_mutex> lk_;
    };

    // Anti-thrash: record a completed teardown / check the per-card minimum
    // interval (g_frag_min_teardown_interval_s) has elapsed since the last one.
    void record_nuke();
    bool teardown_interval_elapsed() const;

    // Current resident-byte total (sum of all entries on this device).
    std::size_t bytes_resident() const;

    // DIAGNOSTIC: log the caching-allocator reserved(pool)/allocated(live) vs the registry's
    // tracked bytes, the derived UNTRACKED-live + off-pool amounts, and the largest allocated
    // segments — to hunt VRAM the ledger can't see (the enhance/2048² OOM-on-a-roomy-card).
    void log_vram_breakdown(const std::string& label) const;

    // Proactive pool reclaim: if the DRIVER's physical free (not the pool-crediting
    // available_bytes()) is below `need`, hand the reserved-but-free caching pool back to
    // the driver via emptyCache so a fresh contiguous alloc doesn't fault against a bloated,
    // fragmented pool the ledger thinks is "available". Fully-free-segment only (safe).
    // No-op when the driver already has room or the reclaimable pool is trivial.
    void reclaim_pool_if_tight(std::size_t need);

    // Generic single-cache locality: bytes of an entry matching the given
    // (family, label) — used for upscalers/taggers/bgremovers where each
    // request asks for exactly one model. Returns 0 if not found.
    std::size_t resident_bytes_for(const std::string& family,
                                   const std::string& label) const;

    // ---- Honest-Floor VRAM ledger (physical truth) ------------------------
    //
    // The ledger is the SINGLE source of truth for admission/eviction. The
    // structured per-component registry (entries_ + scores + unload hooks) is
    // the authority for WHAT to evict; getDeviceStats (pool/live) is exact for
    // OUR allocator; and a FRESH cudaMemGetInfo on the admission gate is the
    // only complete view of physical truth (it alone sees the CUDA context,
    // cuBLAS/cuDNN handle scratch, and foreign processes). The admission
    // denominator (available_bytes(), see its doc) is a PHYSICAL FLOOR:
    //
    //     off_ledger    = max(0, (card_total_ − drv_free) − pool)   // off-pool+ctx+foreign
    //     phys_resident = live + off_ledger                          // ≡ truth − our cached_free
    //     promised      = reserved_bytes_ + pinned_workspace_
    //     available     = budget_bytes_ − max(phys_resident, promised)
    //
    //   • budget_bytes_   — STATIC ceiling: card_total − safety. Set once at
    //                       startup AFTER our context + handle pre-warm, on a
    //                       quiescent card. Set via set_ceiling().
    //   • resident_bytes_ — sum of registered entries (eviction targeting only;
    //                       NOT the admission denominator — it under-counts
    //                       physical, which is exactly the old OOM blind spot).
    //   • reserved_bytes_ — transient in-flight activation reservations
    //                       (VRAMReservation handles), released at stage end.
    //   • offpool0_       — measured ctx + warmed handle scratch. DIAGNOSTIC ONLY:
    //                       it is reported on /vram and no longer enters this math.
    //
    // cudaMemGetInfo is now consulted on EVERY admission (10-30 µs vs multi-
    // second stages) — never cached for the gate. free_vram() and the cached
    // drv_free remain for one-time measurement + telemetry/scheduler ranking only.

    // Set the deterministic budget anchored to real post-context free memory.
    // `free_post_bytes` = cudaMemGetInfo.free measured at startup AFTER our
    // primary CUDA context is created, on a quiescent card — it already
    // excludes the context and any other process's resident bytes, so no
    // overhead estimate is layered on top. `safety_margin_bytes` absorbs
    // caching-allocator fragmentation + small untracked allocs (default 0).
    // budget = free_post − safety. Idempotent; call once per device.
    // ONE call: records the measured off-pool constant, sets the budget, and
    // arms the allocator fence. These were three steps with an UNWRITTEN
    // ordering requirement (the off-pool constant BEFORE the budget, stated only
    // in a comment). Now they cannot be done out of order.
    //
    // budget = card_total - safety. NOT card_total - offpool - safety: the
    // off-pool constant used to be subtracted here AND offset against the live
    // off-pool reading in available_bytes(), so it cancelled -- except that the
    // offset was clamped at zero, which broke the cancellation in exactly one
    // direction. A co-tenant present at startup that later DEPARTED left the
    // budget under-promising by its bytes permanently. available_bytes() is now
    // pure physical truth and needs no snapshot at all.
    //
    // Call ONCE per device at startup. The fence is armed once and never
    // re-armed; see fence_fraction().
    void set_ceiling(std::size_t offpool_bytes, std::size_t safety_bytes);

    // Record the measured off-pool constant (CUDA context + warmed cuBLAS/cuDNN
    // handle scratch) = card_total − free_post AFTER the startup pre-warm. Used

    // reanchor_budget() DELETED. It re-derived the budget from
    // (driver-free + our pool) on a timer, and every re-anchor pushed a new
    // allocator memory fence -- a HARD, sticky cap. Measured in production: 9,902
    // re-anchors in 110 minutes (90/min), with one card's budget swinging
    // 4955-11879 MiB on an 11773 MiB card. Any transient dip in driver-free (a
    // sibling lane's activation spike) ratcheted the process cap down to that
    // instant and left it there, so 1,639 allocator OOMs were thrown with the
    // card mostly free -- 50 of 50 sampled had >=2 GiB free, p50 3317 MiB. The
    // fix is not a better anchor; it is not re-anchoring. available_bytes()
    // tracks a co-tenant symmetrically without moving the fence.

    // Tri-state. `0` used to mean BOTH "unset" and "unlimited", and the two want
    // opposite failure directions: an unset budget fails OPEN (SIZE_MAX, admit
    // everything) while a release-everything path would want to fail CLOSED.
    // One sentinel for both polarities is a wedge waiting to happen.
    using BudgetState = ledger::BudgetState;
    BudgetState budget_state() const;
    // THE admission entry point. Wraps admit_activation in the exception-safe
    // boolean-pin window, so a component in `stage_pins` stays non-evictable for
    // the WHOLE forward rather than only for the duration of this call.
    //
    // hard_active alone is not that guarantee: it stops the eviction planner
    // picking a victim DURING admission, and then the protection ends when the
    // call returns. The boolean pin, transferred onto the returned reservation
    // via hold_pin, is what carries it across the forward -- which matters
    // because off-ledger consumers (a tagger forward, a cross-GPU ESRGAN/VAE
    // through reserve_aux) allocate on this device without going through
    // admission at all.
    //
    // This existed only inside SdxlComponentOwner. Z-Image and Flux2 called
    // reserve_activation directly and therefore had NO pin window, so fda9864 --
    // the fix for the "runs fine for a while, then degrades" starvation, where a
    // leaked or missing pin wedges a card holding an un-droppable stale model --
    // was live in one of three admission paths. Having one implementation is the
    // point: a family cannot forget to do this if there is nowhere to forget it.
    //
    // On any exception the pins acquired by THIS call are released before
    // rethrowing, COUNTED — not blanket-released. pin() keeps a pin_count and
    // e.pinned is a derived view of it, so a blanket release would decrement
    // tokens that were never pinned and double-decrement ones the unwinding
    // reservation is about to release, dropping a pin another holder still owns.
    // (This comment used to say "boolean pins are idempotent, so the blanket
    //  release is safe" — that was true of the old boolean flag and became wrong
    //  when pinning became a refcount.)
    //
    // PRIVATE, with Gpu as the only friend: admission is reached through
    // Gpu::reserve / Gpu::try_reserve and nowhere else. That is enforcement,
    // not convention -- a family cannot reintroduce its own admission path
    // because it cannot name this function. It is also what lets the registry
    // become an implementation detail of Gpu in step 7.
private:
    friend class Gpu;
    AdmissionResult admit_activation_pinned(
        std::size_t room_needed, std::size_t hold_bytes,
        const std::unordered_set<Token>& hard_active,
        const std::unordered_set<Token>& soft_active,
        const std::vector<Token>& stage_pins,
        std::size_t own_weights_bytes = 0,
        bool last_resort = true, unsigned defer_count = 0);

public:
    std::size_t budget_bytes() const;     // usable cap (0 when not Value)
    std::size_t reserved_bytes() const;   // transient in-flight reservations

    // --- Diagnostics for /vram. The daemon has no CLI entrypoints, so this is
    // the ONLY read path for the numbers residency decisions are made from.
    // Every one of these is otherwise private state that has to be inferred
    // from log lines, which is how a fence ratcheting 0.978 -> 0.541 went
    // unnoticed for as long as it did.

    // Measured CUDA context + warmed handle scratch (set_ceiling), as
    // currently ratcheted. Subtracted from the budget, so a wrong value here
    // moves every admission decision on the card.
    std::size_t offpool_bytes() const;

    // The fraction last handed to CUDACachingAllocator::setMemoryFraction, and
    // the wall-clock of that call. A HARD allocator cap: an over-fraction
    // allocation throws even with the card physically free. Exposed because
    // "how much may this process allocate" is not otherwise observable, and
    // because a second timestamp on a running daemon means something re-set the
    // fence -- which it must never do after startup.
    double      fence_fraction() const;
    std::int64_t fence_set_unix_s() const;

    // Physical card size as cached at startup (the denominator of the fence).
    std::size_t card_total_bytes() const;

    // Stable per-registry identity, assigned at construction. With GPU-split
    // (parallel_stages > 1) several logical workers share ONE registry per
    // physical card; two /vram rows quoting the same store_id is what proves
    // they are not each keeping a private ledger of the same memory.
    std::uint64_t store_id() const noexcept { return store_id_; }

    // Bytes the eviction planner COULD make available for a new admission.
    // Computed as available_bytes() + sum of non-pinned resident entries —
    // i.e. current free PLUS everything the planner is allowed to evict.
    // Used by the scheduler's headroom_bias to avoid falsely penalising
    // cards whose raw `free_b` is tiny because of stale residency that
    // CAN be evicted to make room. Returns SIZE_MAX when budget is unset.
    std::size_t reclaimable_bytes() const;

    // PERSISTENT headroom carved out of the budget for an off-ledger pinned
    // consumer's forward workspace — the tagger. The tagger shares a card with
    // generation but runs reactively (not through reserve_activation), so
    // without this its forward OOMs when generation has filled the card. This
    // is pure accounting (no real allocation): it shrinks available_bytes so
    // generation admission LEAVES this much physically free, which the tagger
    // forward then uses — guaranteeing tag jobs never OOM, with NO runtime
    // eviction (which would be catastrophic against a concurrently-running
    // gen). Idempotent: keeps the max requested. Set when the tagger pins.
    void reserve_pinned_workspace(std::size_t bytes);
    std::size_t pinned_workspace_bytes() const;

    // PHYSICAL-FLOOR free-for-new-work — THE admission denominator and the
    // scheduler placement number. Reads a FRESH cudaMemGetInfo.free and folds
    // the off-ledger gap (CUDA context + cuBLAS/cuDNN handle scratch + foreign
    // processes) into committed, while still crediting our OWN reusable
    // cached-free pool, so a weight is never evicted for an activation the pool
    // could already serve. Counted via max(phys_resident, promised) so an
    // in-flight hold is counted exactly once across its materialization. See
    // the .cpp for the full off_ledger / max() derivation. Returns SIZE_MAX
    // when no budget is set (non-CUDA / unconfigured) → callers treat as
    // unlimited.
    std::size_t available_bytes() const;

    // OPTIMISTIC reuse value: budget − live − reserved − pinned_ws (byte-
    // identical to the LEGACY available_bytes()). It is FOREIGN-BLIND (no
    // off_ledger term) and therefore FORBIDDEN as an admission/placement gate —
    // it is retained ONLY for sizing sites that are themselves OOM-backstopped
    // (with_oom_recovery) and want the anti-churn optimistic number.
    std::size_t available_reuse() const;

    // Admission + reservation, atomic w.r.t. concurrent reserve_activation on
    // this device. Evicts (two-tier, deterministic) until `room_needed` bytes
    // are available, then holds `hold_bytes` as a transient reservation and
    // returns the RAII handle.
    //
    //   • room_needed — headroom the stage needs before it runs: the transient
    //                   activation/workspace peak PLUS any keep components not
    //                   yet resident (they'll register as resident right after,
    //                   so they need cleared room now).
    //   • hold_bytes  — the transient peak to keep reserved for the stage's
    //                   duration (activation + cuDNN workspace). NOT the keep
    //                   components — those become resident_bytes_ when loaded.
    //
    // Best-effort: if eviction can't reach room_needed (everything else is
    // pinned/active), it frees what it can and still returns a reservation —
    // with_oom_recovery is the last-resort net for a genuinely over-subscribed
    // card, per EXPECTATIONS §3.
    VRAMReservation reserve_activation(
        std::size_t room_needed, std::size_t hold_bytes,
        const std::unordered_set<Token>& hard_active,
        const std::unordered_set<Token>& soft_active);

    // Honest-Floor admission with reject/defer (the full ladder). reserve_activation
    // above is the LEGACY wrapper (last_resort=true → never Deferred/Rejected →
    // byte-identical best-effort). New callers use this and act on the status:
    //   • own_weights_bytes — about-to-be-resident weights this stage will load
    //     (drives capacity_if_idle, so a structurally-too-big stage Rejects up front).
    //   • last_resort       — sole-eligible card: never Reject/Defer (best-effort).
    //   • defer_count       — escalates to Reject after vram_max_defers.
    AdmissionResult admit_activation(
        std::size_t room_needed, std::size_t hold_bytes,
        const std::unordered_set<Token>& hard_active,
        const std::unordered_set<Token>& soft_active,
        std::size_t own_weights_bytes = 0,
        bool last_resort = false,
        unsigned defer_count = 0);

    // Aux admission for ops that bypass admit_activation (cross-GPU ESRGAN/VAE,
    // upscaler tiles): EVICTS (via reserve_for, pinned-safe) to make room, then
    // holds `bytes`. `keep` protects the aux op's own resident weights.
    VRAMReservation reserve_aux(std::size_t bytes, const std::unordered_set<Token>& keep);

    // Like available_bytes() but uses the CACHED drv_free (no cudaMemGetInfo
    // syscall). Consumed only by /vram, which prints it beside available_bytes so
    // the drift between the cached and fresh driver reads is visible — the
    // scheduler paths this once named do not call it.
    std::size_t cached_available_bytes() const;

    // Bytes a stage could get if this card were IDLE except for its own keep set:
    // budget − pinned_ws − own_weights − Σ(hard_active resident). Drives the
    // STRUCTURAL reject vs TRANSIENT defer split (never evicts to compute it).
    //
    // offpool0 is deliberately NOT subtracted, and this comment used to say it
    // was. The budget is card_total − safety and off-pool bytes are physically
    // present in the resident total, so charging offpool0 here would double-count
    // the CUDA context and structurally reject stages that fit.
    std::size_t capacity_if_idle(std::size_t own_weights_bytes,
                                 const std::unordered_set<Token>& hard_active) const;

    // Off-pool cushion (cuBLAS/cuDNN handle scratch); set once per device at startup.
    void set_fence_floor(std::size_t bytes);

    // Called by ~VRAMReservation. Public so the RAII handle can reach it.
    void release_reservation(std::size_t bytes);

    // Free / total VRAM via cudaMemGetInfo on this device. MEASUREMENT/REPORTING
    // ONLY — never use for admission/eviction decisions (use available_bytes()).
    std::size_t free_vram() const;
    std::size_t total_vram() const;

    // Snapshot for /vram and /gpus. Oldest-last (most recent first).
    std::vector<EntrySnapshot> snapshot() const;

    // Stage peak meter for this device — fed by every stage that runs here.
    StagePeakMeter& peaks() { return peaks_; }

private:
    // Walk the DEFAULT allocator pool ({0,0}) and total its reserved bytes, the
    // free remainder trapped in partially-allocated segments, and the largest
    // contiguous free run. Shared by sample_fragmentation() and
    // refresh_trapped_bytes(); takes no registry lock (it reads the allocator).
    void walk_default_pool(std::size_t& reserved, std::size_t& inactive,
                           std::size_t& largest_free) const;

    // LRU ordering — we keep a list-like vector for O(1) at-front move via
    // generation counters; the snapshot reads them sorted by `last_used`.
    struct InternalEntry {
        Entry e;
        // Single-shot unload guard. Set under mu_ by the FIRST unload(token)
        // that claims this entry; a concurrent second unload(token) sees it set
        // and returns 0 WITHOUT re-invoking the hook (which would double-free a
        // single-owner module) or re-debiting the bytes (audit MED: concurrent
        // unload double-invokes the hook). The hook runs outside the lock, so
        // this flag is what serializes the at-most-once invocation.
        bool unloading = false;

        // Pin REFERENCE COUNT. `e.pinned` is the derived boolean view kept in
        // sync with (pin_count > 0) so every existing reader is unchanged.
        //
        // A plain bool made pins destructively shared: two live
        // VRAMReservations that both cover this entry would each pin it, and
        // whichever released FIRST cleared the flag outright — unpinning an
        // entry the other reservation still depends on, mid-stage, right where
        // eviction and OOM recovery decide what is safe to drop. Counting makes
        // the last release win instead of the first.
        //
        // Permanent pins (bgremover/upscaler caches pin once and never unpin)
        // simply sit at a count that never returns to zero, exactly as before.
        int  pin_count = 0;
    };

    mutable std::shared_mutex mu_;
    torch::Device   device_;
    std::atomic<Token> next_token_{1};
    std::unordered_map<Token, InternalEntry> entries_;
    std::size_t     resident_bytes_ = 0;
    // Deterministic ledger (see set_ceiling / available_bytes). Whether this is
    // meaningful is budget_state_, NOT a zero sentinel: zero used to mean both
    // "unset" and "unlimited", which want opposite failure directions.
    std::size_t     budget_bytes_   = 0;
    std::size_t     reserved_bytes_ = 0;
    // Persistent off-ledger workspace headroom (tagger). See reserve_pinned_workspace.
    std::size_t     pinned_workspace_bytes_ = 0;
    // --- Physical-truth accounting (Honest-Floor ledger) -------------------
    // The admission denominator is a PHYSICAL floor that folds in everything
    // the caching allocator cannot see (CUDA context, cuBLAS/cuDNN handle
    // scratch, foreign processes) via a fresh cudaMemGetInfo on the gate. See
    // available_bytes() in the .cpp for the off_ledger fold + max() form.
    std::size_t     card_total_ = 0;   // physical card size; cached once at startup
    // Measured CUDA context + warmed handle scratch at startup. DIAGNOSTIC ONLY
    // now -- it is reported on /vram and nothing else reads it. It used to be
    // subtracted from the budget and simultaneously offset against the live
    // off-pool reading, which cancelled algebraically except for a clamp that
    // broke the cancellation when a startup co-tenant departed.
    std::size_t     offpool0_   = 0;
    // TRAPPED bytes: caching-allocator memory that is free-but-unusable — the free
    // remainder of PARTIALLY-allocated default-pool segments. A segment only returns
    // to the driver when it is 100% free, so one live tensor strands the rest of its
    // segment. These bytes are counted in neither `live` nor `off_ledger`, so before
    // this they were silently credited to available_bytes() as usable headroom.
    //
    // Prod, GPU 0: 7.20 GiB live + 3.94 GiB trapped, driver had 105 MiB actually
    // allocatable. The ledger reported ~3.2 GiB free and kept admitting stages onto a
    // card that could not serve a 144 MiB request — that over-admission IS the OOM.
    //
    // Refreshed from sample_fragmentation() (runs at every job boundary on the card,
    // AFTER its internal emptyCache, so this is the genuinely unreclaimable figure),
    // by refresh_trapped_bytes() after every OTHER emptyCache — reserve_for's trailing
    // reclaim, the admission ladder's STEP 1 and STEP 3.5, reclaim_pool_if_tight — and
    // zeroed by hard_teardown once the segments are actually returned. Atomic:
    // available_bytes() is on the hot placement path and must not take a lock for it.
    //
    // Missing those four sites left the figure stale-HIGH for the rest of an
    // admission: a returned segment drops `pool` and `phys_used` together, so
    // off_ledger is unchanged and the cached term becomes phantom bytes subtracted
    // from a card that actually has them.
    std::atomic<std::size_t> trapped_bytes_{0};
    std::size_t     safety_margin_bytes_ = 0;   // reported; budget = card_total - this
    BudgetState     budget_state_ = BudgetState::Unset;
    bool            fence_armed_ = false;   // the fence is set ONCE, at startup
    std::size_t     fence_floor_bytes_ = std::size_t{192} << 20;  // off-pool cushion (set_fence_floor)
    // Last value handed to setMemoryFraction, and when. Recorded ONLY so /vram
    // can show it: the fence is a hard allocator cap that is invisible from
    // outside the process, and a moving one throws OOM on a card with GiB free.
    std::atomic<double>       fence_fraction_{0.0};
    std::atomic<std::int64_t> fence_set_unix_s_{0};
    // Stable identity for /vram (see store_id()). Assigned once at construction
    // from a process-wide counter; never reused.
    const std::uint64_t       store_id_ = next_store_id_();
    static std::uint64_t      next_store_id_() noexcept;
    // Telemetry/scheduler-scan cache of cudaMemGetInfo.free. NEVER the gate
    // value (the gate always re-reads fresh) — only the high-frequency /vram
    // status read and the scheduler's first-pass ranking consult this.
    mutable std::atomic<std::size_t>  drv_free_cached_bytes_{0};
    mutable std::atomic<std::int64_t> drv_free_stamp_ns_{0};
    // Admitted-but-not-released stage count on this device (Y-overprovision
    // occupancy). Gates every emptyCache so a co-located sibling's
    // about-to-be-reused cached-free pool is never stolen out from under it.
    std::atomic<int>          inflight_{0};
    // Contention clock backing contended_ms(). Guarded by its own small mutex
    // rather than a lock-free transition dance: inflight_ crosses the 1<->2
    // boundary a handful of times per stage, so the lock is free, and a metric
    // that races is worse than useless — it is what the billing subtracts.
    mutable std::mutex        contend_mu_;
    std::int64_t              contended_ns_ = 0;      // accrued fair-share loss
    std::chrono::steady_clock::time_point contend_stamp_{};   // last transition
    int                       contend_level_ = 0;     // inflight during that interval
    // The ONE way inflight_ changes. Mutates the counter and the contention
    // clock together under contend_mu_ — they used to be separate steps, which
    // let two concurrent transitions apply out of order and leave contend_level_
    // permanently disagreeing with inflight_.
    void bump_inflight(int delta);
    void accrue_contention_locked(std::chrono::steady_clock::time_point t,
                                  int level);
    // Fragmentation-teardown quiescence (see frag_quiesce_mu / ForeignAuxScope):
    // foreign device ops (tagger forward) shared-lock this + bump the counter;
    // the defrag controller takes it exclusive before a teardown.
    std::shared_mutex         frag_quiesce_mu_;
    std::atomic<int>          foreign_aux_inflight_{0};
    // steady_clock ns of the last hard_teardown driven by sample_fragmentation;
    // gates the per-card anti-thrash interval. 0 = never torn down.
    std::atomic<std::int64_t> last_nuke_ns_{0};
    // Fresh cudaMemGetInfo.free under CUDAGuard; refreshes the telemetry cache
    // as a side effect. Takes NEITHER mu_ NOR admission_mu_ (only CUDAGuard) —
    // the deadlock-safety cornerstone. const so available_bytes() can call it.
    std::size_t refresh_drv_free_() const;
    // Serializes reserve_activation so the available-check + eviction +
    // reservation-commit form one atomic admission step against concurrent
    // stages on this device.
    std::mutex      admission_mu_;
    StagePeakMeter  peaks_;
};

// vram_registry_for() / install_vram_registry() / uninstall_vram_registry() are
// DELETED, along with the process-global table they maintained. A card's ledger
// is owned by its Gpu; reach it through Gpus::instance().card(cuda_index).
//
// The table only ever existed because the ledger had no owner: Gpu was a
// per-LANE object, so it could not hold one without giving N lanes on a card N
// ledgers -- the split-brain 3c2c103 fixed. With Gpu as the physical card,
// one-ledger-per-card is a property of the object graph rather than an
// invariant a global map had to enforce, and lookup-by-device-index (the defect
// class behind 3c2c103 and the vram_registry.cpp:1091 teardown bug) is gone
// with it.

// The residency POLICY knobs and ResidencyPolicy/apply_residency_policy moved
// to vram_ledger.hpp: they are configuration, and declaring them here forced
// every TU that wanted one to include the whole engine. Definitions are still
// in vram_registry.cpp.


}  // namespace foxburrow
