// vmm_space.hpp — one device's virtual address space, VMM-backed.
//
// WORKING_PLAN.txt sections 2.1-2.6. This is the core the banded arena is
// rewritten onto: a large VA reservation whose PHYSICAL backing is committed
// on demand as driver granules and released back to the driver under fence
// pressure. The properties the old design predicted (and mispredicted, in
// four prod incident classes) become structural here:
//
//   - An allocation that fits the physical budget cannot fail on VIRTUAL
//     contiguity: VA is reserved at 4x physical, so a contiguous VA run for
//     any single ask exists while the 80 percent alarm is quiet, and ANY free
//     physical granule can back it. Incident class 1 (367 MiB refused beside
//     3 GiB of shattered free) has no mechanism.
//
//     READ THAT SENTENCE'S SCOPE. It is about VA, and it was for a long time
//     written as though it covered physical backing too — which is false, and
//     the falsehood cost a production incident. On maltose 2026-09-02 a
//     4898 MiB weights carve got its contiguous VA immediately and then found
//     only 3811 MiB of that run already MAPPED while 5202 MiB of idle granules
//     sat elsewhere on the card. The ask fitted the budget, the VA was
//     contiguous, and it still had to unmap and remap ~5.2 GiB of backing to
//     be served. Contiguity of VA is structural here; contiguity of BACKING is
//     not, and Band (below) is what makes it so.
//   - The budget is a DEBITED LEDGER against a boot-measured constant, never
//     a persisted prediction. Incident class 2 (poisoned hints shrinking the
//     carve under the hires cost) has no mechanism.
//   - No driver call ever runs under the space's mutex, and no event wait of
//     any kind happens here. Incident class 3 (lane threads wedged in
//     cudaEventSynchronize inside allocate) has no mechanism.
//   - Physical pages return to the driver when it runs short (trim engine,
//     hysteresis) instead of being held by an unshrinkable carve. Incident
//     class 4 (fence starvation) loses its mechanism rather than being
//     predicted better.
//
// LAYERING. This class knows the driver API, spans and granules. It does NOT
// know streams, events, tensors, tenants, slots, rings or lanes — those stay
// in Arena, which calls down. Band is the ONE bit of lifetime information that
// separates populations that must not share granules. Opaque execution and
// resource identities fund spans without importing tensor, slot or lane policy.
// alloc()/release_span() (the latter at event-
// settle time, never at DataPtr death), pin()/unpin() for the trim exclusion
// set, trim() from the watchdog, quarantine()/abandon() from the poison
// path. Thread-safe throughout; the mutex guards the tables only.
//
// Measured basis for the shape (2026-08-25, driver 595.71.05, Ada+Blackwell):
// granularity 2 MiB everywhere (asked, never assumed); fresh commit 0.043-
// 0.071 ms per granule; pooled remap 0.023-0.025 ms; 64 GiB VA reserve
// 0.013-4.6 ms; mapping does not perturb concurrently running kernels; the
// RFC-165419 pinned-copy incident does NOT reproduce (vmm_check case 0, both
// architectures, byte-exact at PCIe parity).

#pragma once

#include "foxburrow/vmm_driver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace fb {

// Idle-wait meter hook (see vmm_space.cpp): the daemon wires this to
// foxburrow::add_stage_vram_wait_ms at startup so commit-ladder sleeps
// accrue to the calling lane's active stage. Standalone tools leave it null.
void set_idle_wait_notify(void (*fn)(std::int64_t ms)) noexcept;

// Report a bounded allocator-path wait to the same meter (no-op when unwired
// or ms <= 0). For callers OUTSIDE this file that stall on allocator state —
// the arena's deadline-bounded pending-free event waits — so those seconds
// land in the vram-wait overlay instead of inflating "compute" invisibly,
// which was the exact unmeasurable-stall class the telemetry wave closed.
void notify_idle_wait(std::int64_t ms) noexcept;

// R1 (owner ruling 2026-08-31): the alloc ladder must never sleep waiting
// for another lane to free memory. When starved it calls this hook to make
// memory free NOW: evict unpinned residency above the arena (market-priced,
// cheapest heat first). Returns bytes freed. Called with NO vmm lock held,
// never under capture, never re-entrantly (thread-local guard at the caller).
void set_reclaim_hook(std::size_t (*fn)(int device, std::size_t need)) noexcept;

// Fence-sweep hook (round-6 audit): the ladder's rung terminals must know
// whether the idle they cannot harvest sits behind LIFTING vacate fences
// BEFORE they evict a resident to fund the ask — otherwise every reclaim
// round's product lands behind a fresh lane-stream fence and the loop strips
// the card of every unpinned tenant before it ever reports fence_blocked.
// VmmSpace cannot sweep on its own (fences lift only through the arena's
// parked events); the daemon wires this to Arena::sweep_slot_fences for the
// device. Same contract as the reclaim hook: NO vmm lock held, not under
// capture, noexcept. Null in standalone tools (no sweep, census as-is).
void set_fence_sweep_hook(void (*fn)(int device)) noexcept;

// Span is defined in cuda_arena.hpp today; during the re-base both headers
// need it, so it lives here under a guard the arena header mirrors.
#ifndef FB_SPAN_DEFINED
#define FB_SPAN_DEFINED
struct Span {
    std::uintptr_t base  = 0;
    std::size_t    bytes = 0;
    [[nodiscard]] constexpr std::uintptr_t end() const noexcept { return base + bytes; }
    [[nodiscard]] constexpr bool empty() const noexcept { return bytes == 0; }
    [[nodiscard]] constexpr bool contains(std::uintptr_t p) const noexcept {
        return p >= base && p < end();
    }
    [[nodiscard]] void* ptr() const noexcept { return reinterpret_cast<void*>(base); }
};
#endif

// Immutable execution identity retained by allocations after their producer
// finishes. Helpers that allocate on another host thread must propagate it.
class ExecutionScope {
public:
    explicit ExecutionScope(std::shared_ptr<const std::string> owner) noexcept;
    ~ExecutionScope();
    ExecutionScope(const ExecutionScope&) = delete;
    ExecutionScope& operator=(const ExecutionScope&) = delete;
    [[nodiscard]] static const std::shared_ptr<const std::string>& current() noexcept;
private:
    std::shared_ptr<const std::string> previous_;
};

class VmmSpace {
public:
    // Why an allocation did not return a span. The FbCudaAllocator shim maps
    // commit_oom (after its eviction ladder) to a genuine c10::OutOfMemoryError
    // carrying the exact text "CUDA out of memory"; poisoned maps to the
    // non-OOM device-failure path; va_exhausted logs the alarm state and
    // fails loudly; refused is a caller bug (zero bytes, not initialised).
    // map_failed: cuMemMap / cuMemSetAccess refused with the bytes already
    // in hand — NOT a capacity fault. Distinct so the arena skips its
    // eviction ladder (the same wrong medicine one layer up) and throw_oom
    // classifies it byte-gate by construction rather than by re-measuring.
    enum class Fail : std::uint8_t { ok, commit_oom, poisoned, va_exhausted, refused,
                                     map_failed };
    // WHICH terminal refused. commit_oom alone could not say whether the
    // budget was short, the driver refused a create, a peer held the span,
    // or a capture window closed the driver — and the torch decision was
    // being re-derived from a post-unwind snapshot instead. This is the
    // authoritative signal; throw_oom prints it and classifies from it.
    // fence_blocked: a budget-rung OR driver-rung terminal refused while the
    // card held fresh-fenced idle memory at least the size of the ask's live
    // shortfall. Bytes exist; the fence, not capacity, refused — a torch
    // would destroy peers to drain the very lanes whose events will lift it.
    // All four terminals use fenced_idle_now_ (round-9 audit).
    enum class Reason : std::uint8_t { none, budget, driver_shortfall, map_failed,
                                       capture_gated,
                                       va_exhausted, poisoned, fence_blocked, execution_plan };
    static const char* reason_name(Reason r) noexcept;

    // GRANULE-LEVEL LIFETIME SEGREGATION. This replaces `End`, which was
    // documented as "a bias, never a fence" — and a bias is exactly what the
    // 2026-09-02 maltose incident walked through: a 4898 MiB weights carve
    // found 3811 MiB contiguous while 5202 MiB of granules sat idle on the
    // card, because transient churn had been taking backing from under the
    // weight neighbourhood for hours. A bias discourages that; it cannot make
    // it impossible.
    //
    // Two populations, and they never share a granule:
    //
    //   durable   — weight slots, block-streaming rings, graph-capture pools.
    //               THE RESIDENTS: kept mapped whenever they fit, because
    //               re-buying them costs a PCIe transfer.
    //   workspace — per-job transient churn and library scratch. DISPOSABLE by
    //               definition: nothing here is needed once the job ends, so
    //               nothing here may ever cost a durable resident its backing.
    //
    // The boundary is a FRONTIER, not a split constant. Each chunk carries two
    // granule-aligned water marks; the span between them is unassigned and
    // belongs to neither band. A band claims from that gap on demand and gives
    // back to it when its own frontier tail goes free. Nothing is reserved,
    // nothing is persisted, nothing ratchets, and no percentage appears
    // anywhere — which is what the no-fixed-values/no-reservations rule
    // requires and what `End` could not express.
    //
    // WHY THE FRONTIERS ARE GRANULE-ALIGNED AND THE SPANS ARE NOT. Alignment
    // of the frontier is what makes "one granule, one band" true: a span is
    // always taken from inside one band's territory, and territory edges land
    // on granule boundaries, so no granule can be half durable and half
    // workspace. Aligning every SPAN would additionally retire the shared-edge
    // class inside a band — but this space serves ~25,000 allocations/second,
    // most of them far below 2 MiB, and rounding each to a granule would
    // consume the reservation in one denoise step. Segregation is had for
    // free; the intra-band shared edge stays, with its existing guards.
    enum class Band : std::uint8_t { durable, workspace };

    // `Backing` (per_granule/large) lived here. Both values behaved
    // identically — `large` was accepted and served per-granule, no granule
    // was ever tagged as belonging to a large handle, and the flags that
    // implied one were already dead — so the signature carried a dead enum
    // beside a live one. Removed with the introduction of Band. If large
    // handles are ever implemented, reintroduce the enum WITH the mapping
    // path that honours it; note that multi-granule handles and a
    // granule-level frontier are hostile to each other (a large handle cannot
    // be split at a frontier), so durable-only is the only shape that fits.

    // Trim/eviction exclusion flags (2.6.c). A granule with any pin bit set
    // is never trimmed and never remapped, whatever its refcount.
    //
    // kPinCapture ("between markCaptureBegin/End, or graph static") and
    // kPinPool ("MemPool-tagged span — replayed graphs read it") are GONE.
    // Neither was ever set by anything: kPinPool's only would-be writers were
    // Arena::pin_span/unpin_span, which had no callers, and kPinCapture had no
    // writer at all. They read as protection and provided none, which is the
    // same defect this change set deleted `large`, `large_id` and
    // `interior_takes` for.
    //
    // Band membership supplies locality, not lifetime protection. Arena's
    // private-pool ledger retains allocation refs after a tensor dies until
    // pool references, live tensors and final replay fences have all retired.
    // Those real refs provide the graph-pool exclusion from harvest.
    enum PinBits : std::uint8_t {
        kPinSpan = 1u << 2,   // slot/ring persistent span
    };

    VmmSpace() = default;
    VmmSpace(const VmmSpace&)            = delete;
    VmmSpace& operator=(const VmmSpace&) = delete;

    // ---- lifecycle --------------------------------------------------------

    struct InitReport {
        bool        ok = false;
        std::string error;
        std::size_t granularity   = 0;
        std::size_t va_reserved   = 0;
        std::size_t chunks        = 0;   // 1 unless the reservation assembled
    };
    // Reserve VA (target: va_multiple x physical_budget, assembled from
    // disjoint chunks if one reservation fails) and set the physical budget
    // B. B is computed by the CALLER at boot (device_total - boot-measured
    // context - INI fence floor) and is a constant for the process lifetime:
    // nothing here persists or ratchets (WORKING_PLAN 2.2).
    InitReport init(int device, std::size_t physical_budget,
                    unsigned va_multiple = 4);

    [[nodiscard]] bool        initialised() const noexcept { return inited_.load(std::memory_order_acquire); }
    [[nodiscard]] int         device() const noexcept { return device_; }
    [[nodiscard]] std::size_t budget() const noexcept { return budget_.load(std::memory_order_relaxed); }
    // One final boot measurement after every runner initializes its libraries.
    // May only reduce the physical ceiling, before scheduler admission starts.
    void seal_boot_budget(std::size_t measured_capacity);
    [[nodiscard]] std::size_t granule() const noexcept { return gran_; }

    // Driver allocations share this physical budget even when their API
    // cannot consume a VMM address. The charge precedes the driver call and
    // survives until the caller proves deallocation or cancels an unused claim.
    struct ExternalAllocation {
        std::uint64_t id;
        std::size_t bytes;
        std::string owner;
        std::string execution;
    };
    struct ExecutionStorage {
        std::shared_ptr<const std::string> owner;
        std::size_t bytes = 0;
    };
    struct SharedAllocation {
        std::uintptr_t base = 0;
        std::uint64_t id = 0;
        std::size_t bytes = 0;   // span size, for choosing one copy (residency adopt)
    };
    // Capture identities at resident publication. Logical release removes only
    // future sharing eligibility; physical funding survives stream retirement.
    [[nodiscard]] std::vector<SharedAllocation> resource_allocations(const std::string& resource) const;
    void end_resource_lifetime(std::uintptr_t base) noexcept;
    enum class ExecutionKind : std::uint8_t { durable, workspace, external };
    struct ExecutionBudget {
        std::array<std::size_t, 3> bytes{};
        [[nodiscard]] std::size_t total() const noexcept {
            std::size_t sum = 0;
            for (const auto n : bytes) {
                if (n > SIZE_MAX - sum) return SIZE_MAX;
                sum += n;
            }
            return sum;
        }
    };
    struct ExecutionProjection {
        bool valid = false;
        std::size_t held_bytes = 0;
        std::size_t deficit_bytes = 0;
        std::size_t shared_bytes = 0;
    };
    struct ExecutionReservation {
        std::shared_ptr<const std::string> owner;
        std::size_t bytes = 0, shared_bytes = 0, remaining_bytes = 0;
    };
    struct ExecutionCapacity {
        std::size_t ceiling = 0; // physical budget less unreleased driver handles
        std::vector<ExternalAllocation> external;
        std::vector<ExecutionStorage> storage;
        std::vector<ExecutionReservation> reservations;
        std::size_t held_bytes = 0;
        std::size_t headroom_bytes = 0;
    };
    [[nodiscard]] ExecutionCapacity execution_capacity() const;
    // Admission and span publication share mu_. Every shared allocation comes
    // from a pinned resident publication and is revalidated by immutable ID.
    bool claim_execution(std::shared_ptr<const std::string> owner, ExecutionBudget budget,
                         const std::vector<SharedAllocation>& resources);
    [[nodiscard]] ExecutionProjection project_execution(ExecutionBudget budget,
        const std::vector<SharedAllocation>& resources,
        const std::vector<std::shared_ptr<const std::string>>& completed = {}) const;
    void release_execution(const std::string& owner) noexcept;
    [[nodiscard]] std::size_t execution_headroom() const;
    // What this execution has funded right now, by kind (its allocations
    // still charged, cached workspace included). Read-only: for an owner that
    // outlives its stages (a card's tagger) to see what it is holding.
    [[nodiscard]] ExecutionBudget execution_usage(const std::string& owner) const;
    // The bytes `owner`'s execution claim was funded beyond its plan so far (execution_fits_locked_'s overdraft:
    // every span it held, live or cached): 0 with no claim. 9f (B): a served region's run that overdrew revokes.
    [[nodiscard]] std::size_t execution_overdraft(const std::string& owner) const;
    bool adopt_span(Span span, const std::string& resource) noexcept;
    bool rename_resource(Span span, const std::string& resource) noexcept;
    // Publish already-owned pool/IO spans without changing funding, lifetime
    // population, or allocation generation. Returns deduplicated real bytes.
    std::size_t publish_resource(const std::vector<std::uintptr_t>& addresses,
                                 const std::string& resource);
    std::uint64_t claim_external(std::size_t bytes, std::string owner,
                                 std::string execution);
    void release_external(std::uint64_t id) noexcept;
    // Driver memory the arena did not allocate and will not get back: native
    // code the driver loaded lazily for a kernel's first launch on this card
    // (native_kernel_residency.cpp). Lowers the sealed budget for good and
    // gives the driver back idle backing held beyond it; evicts nothing.
    // Returns the granule-aligned bytes charged.
    std::size_t charge_native(std::size_t bytes);
    // Driver memory a native resource holds while it lives and gives back when
    // closed (an NVENC session: video_encoder.cpp). Lowers the budget by the
    // bytes until release_standing, reclaiming what the arena held beyond it.
    // The bytes count as the space's own (driver_held_bytes), so native code
    // accounting does not charge them a second time.
    // `execution`, when it names a claim, planned these bytes as external: its plan falls by what is taken.
    std::uint64_t charge_standing(std::size_t bytes, std::string owner,
                                  const std::shared_ptr<const std::string>& execution);
    void release_standing(std::uint64_t id) noexcept;
    // Gives back up to `bytes` (granule-aligned down) of what charge_native
    // took, when the driver has been seen to hold it no longer. Returns it.
    std::size_t refund_native(std::size_t bytes);
    // What the driver holds for this space right now, by the space's own
    // count (physical handles plus external claims): two atomic reads, for
    // a caller comparing it with the driver's free memory (the boot seal's
    // `owned`, and native_kernel_residency's untracked bytes).
    [[nodiscard]] std::size_t driver_held_bytes() const noexcept {
        return physical_bytes_.load(std::memory_order_acquire) + external_bytes_.load(std::memory_order_acquire)
             + standing_bytes_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::size_t native_charged() const {
        std::lock_guard lock(mu_);
        return native_charged_;
    }
    [[nodiscard]] std::vector<ExternalAllocation> external_allocations() const;
    [[nodiscard]] std::size_t failed_release_bytes() const noexcept {
        return failed_release_bytes_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t external_bytes() const noexcept {
        return external_bytes_.load(std::memory_order_relaxed);
    }

    // Phase-B commit loop: no lock held, no driver call added.
    //
    // TELEMETRY ONLY. NOT A POLICY INPUT — and specifically NOT a bound on the
    // permanent deficit, which is the mistake d4b73ac and ca1c8ba both made and
    // both paid for in production. The high water is set while the card FIRST
    // FILLS, which is before this process's lazy cubin/plan/handle-scratch
    // growth has happened at all. Measured glucose 2026-08-29: `granted`
    // reached 31054 of a 31058 MiB budget 57 s into the boot, while the same
    // card's real non-arena footprint was still climbing and reached 1449 MiB
    // — 654 above the carve's 795 MiB ctx — half an hour later. So
    // `budget_ - granted` reported a 4 MiB deficit against a 654 MiB one. It
    // is a blind instrument for that question. Keep it for logs; do not
    // re-promote it into an admission or floor computation.
    //
    // GRANT — cuMemCreate returned CUDA_SUCCESS while this space held
    // physical_bytes_, so the driver has DEMONSTRATED it will serve that much.
    // That is a statement about the DEVICE and it does not expire, so
    // phys_granted_hw_ is MONOTONE NON-DECREASING for the process lifetime and
    // this is its ONLY writer.
    //
    // CAS, not the old load/store pair, which could lose a higher concurrent
    // reading (T1 reads hw, T2 reads hw, T2 stores 102, T1 stores 100) and so
    // was monotone in intent but not in fact. That was harmless while a refusal
    // reset it anyway; it is not harmless now, because monotonicity of
    // `granted` is this change's whole acceptance test. Lock-free, bounded by
    // the committing threads on ONE device, and it exits on the first load in
    // the steady state where p <= hw.
    void note_mem_create_grant() noexcept {
        const std::size_t p = physical_bytes_.load(std::memory_order_relaxed);
        std::size_t hw = phys_granted_hw_.load(std::memory_order_relaxed);
        while (p > hw &&
               !phys_granted_hw_.compare_exchange_weak(
                   hw, p, std::memory_order_relaxed, std::memory_order_relaxed))
            ;   // a failed CAS reloads hw; the loop exits as soon as p <= hw
    }
    // ---- allocation -------------------------------------------------------

    struct AllocResult {
        Fail                fail = Fail::refused;
        Reason              reason = Reason::none;   // which terminal, on !ok
        std::optional<Span> span;   // set iff fail == ok
    };
    // Take a VA span and ensure every overlapped granule is MAPPED,
    // committing from the pool or the driver as needed, within the budget
    // ledger. Never blocks on events; never holds the mutex across a driver
    // call (two-phase commit, WORKING_PLAN 2.5.a). Thread-safe.
    //
    // capture_gated: while the process-wide capture gate is up (see
    // try_capture_gate_enter/capture_gate_exit), an allocation that can be served entirely
    // from already-MAPPED space succeeds; one that would need a driver
    // commit fails with commit_oom immediately (no cuMem call is legal
    // during global-mode capture, on any thread).
    // `quiet`: a refusal is not logged here -- an attempt the caller's reclaim
    // ladder will retry; the ladder's final refusal is the one reported.
    AllocResult alloc(std::size_t bytes, Band band, const std::string& resource = {}, bool quiet = false) noexcept;
    // E37: the owning arena's frees awaiting their streams' events (Arena::pending_bytes_), given at each change;
    // the highest since the last sample is kept too, so a burst that drains between two charges still reaches
    // every open execution claim (pending_peak, the execution-fit line). Lock-free: the arena calls it under its
    // own mutex, never this space's.
    void note_pending_free_bytes(std::size_t bytes) noexcept {
        // (sequentially consistent, so no rise is missed: in the single order of these operations either this
        //  load of the mark follows the sampler's last exchange -- it reads the reset value or a later raise, and
        //  either that is at least `bytes` or the CAS raises it -- or it precedes the next exchange, and then the
        //  mark it read (at least `bytes` when the CAS is skipped; between exchanges the mark only rises) is at
        //  most what that exchange returns. Relaxed or acquire/release orders allow a stale read that skips the
        //  CAS and a drain before the next sample, losing a short burst. The cost, a full fence a store, is paid
        //  under the arena's mutex at each pending change.)
        arena_pending_bytes_.store(bytes);
        auto high = arena_pending_high_.load();
        while (bytes > high && !arena_pending_high_.compare_exchange_weak(high, bytes)) {}
    }
    // Why this thread's latest execution-plan refusal was refused ("" if none), with what the card's commitment was
    // made of at that moment when the refusal was measured against it (E29: the ladder's attempts are quiet, so
    // the standing refusal's own report has to carry the breakdown).
    static std::string last_refusal_cause() noexcept;
    // E37: whether this thread's latest refusal was the card's granules past its budget (the edge-granule cause),
    // and who holds each band's granule slack NOW -- the ladder's standing refusal names them (granule_slack takes
    // the space's lock and walks every funded span: once a reported refusal, never on a quiet probe).
    static bool last_refusal_on_granules() noexcept;
    [[nodiscard]] std::string granule_slack() const;

    // Return a span's bytes to the VA free list and drop each overlapped
    // granule's refcount. CALLED AT EVENT-SETTLE TIME by the arena's parked-
    // free machinery — never at DataPtr death — so a granule can never be
    // unmapped under an in-flight copy (WORKING_PLAN 2.4.b). ref==0 granules
    // stay MAPPED on the committed-idle LRU (lazy decommit, 2.4.c); only
    // trim/empty_cache/span eviction unmap.
    // Returns false for an address this space does not own.
    bool release_span(Span s) noexcept;
    // Retire a span behind a vacate fence. Both physical harvest and VA reuse
    // remain excluded until lift_vacate_fence proves every reader completed.
    bool release_span_fenced(Span s, std::string fence_label) noexcept;
    // Vacancy (reap survival): drop a span's granule refs to IDLE without
    // giving back its VA. Granules stay mapped (lazy decommit) and become
    // harvest/trim fodder; the span stays in live_spans_ so nothing can
    // overlay the VA and a later release_span still reconciles (its refs>0
    // guard makes the refs loop a no-op on an idled span).
    //
    // VACATE FENCE (the vacate→unmap context-death class). vacate_fence=true
    // registers a guard over the span's granules IN THE SAME mu_ HOLD that
    // drops their refs, so there is no instant at which they are harvestable
    // unfenced. While the guard is FENCED, every harvest consumer (the alloc
    // allocation and idle release — all route through harvest_idle_locked_)
    // skips those granules, exactly the way pending frees are skipped: a
    // still-enqueued kernel on a lane stream may be reading these bytes, and
    // a cuMemUnmap under it is an invalid access that kills the whole CUDA
    // context (five prod context deaths). The ARENA owns the CUDA events that
    // decide readiness (this class knows no streams or events — layering) and
    // lifts the fence via lift_vacate_fence once they fire; `fence_label` is
    // an OPAQUE diagnostic tag (the arena passes the displaced tenant) used
    // only by the [unmap-audit] tripwire — the space makes no decision on it.
    bool idle_span(Span s, bool vacate_fence = false,
                   std::string fence_label = {}) noexcept;
    // The arena's fence events fired: the span's granules become harvestable.
    // The guard record itself survives (un-fenced) for the [unmap-audit]
    // window and is pruned ~30 s after the vacate.
    void lift_vacate_fence(std::uintptr_t base) noexcept;
    // Re-take an idled span with ZERO driver calls. Refuse until every old
    // reader retired and every granule is mapped and healthy. A fenced span
    // should keep its identity for a later reclaim rather than being recarved.
    bool reclaim_span(Span s) noexcept;
    // Join/split fully retired contiguous vacancies without touching mappings.
    // Fund only the requested prefix; the remaining VA stays vacant.
    bool recarve_vacant_spans(const std::vector<Span>& sources, std::size_t bytes) noexcept;
    [[nodiscard]] bool span_fenced(Span s) const noexcept;

    // ---- pins / exclusion set --------------------------------------------

    void pin(Span s, std::uint8_t bits) noexcept;
    void unpin(Span s, std::uint8_t bits) noexcept;

    // Process-wide capture admission. Capture starts only when no sensitive
    // driver/event operation is active. Contention returns immediately; callers
    // keep their eager execution and may attempt capture again later.
    [[nodiscard]] static bool try_capture_gate_enter() noexcept;
    static void capture_gate_exit() noexcept;
    [[nodiscard]] static bool capture_gate_up() noexcept;
    [[nodiscard]] static bool capture_gate_owned() noexcept;
    // For a caller whose capture-sensitive claim was refused: waits while a
    // capture on ANOTHER thread holds the gate, for at most two seconds, and
    // says whether the claim is worth asking for again. False at once when
    // this thread is the one capturing (nothing to wait for: what it needs
    // had to exist before its capture began), and false when the gate is
    // still up after the two seconds. The one such wait: the allocator's
    // refused commits and the convolution plans both use it.
    [[nodiscard]] static bool await_foreign_capture() noexcept;

    class CaptureBarrier {
    public:
        CaptureBarrier() noexcept : held_(try_capture_gate_enter()) {}
        ~CaptureBarrier() { if (held_) capture_gate_exit(); }
        CaptureBarrier(const CaptureBarrier&) = delete;
        CaptureBarrier& operator=(const CaptureBarrier&) = delete;
        explicit operator bool() const noexcept { return held_; }
    private:
        bool held_;
    };

    // Nonblocking admission for driver calls and ordinary retirement events.
    // A refused event claim must defer work, retaining ownership. Nested claims
    // on one thread share the outer admission until the last claim releases.
    class CaptureSensitiveClaim {
    public:
        CaptureSensitiveClaim() noexcept;
        ~CaptureSensitiveClaim() noexcept { release(); }
        CaptureSensitiveClaim(const CaptureSensitiveClaim&) = delete;
        CaptureSensitiveClaim& operator=(const CaptureSensitiveClaim&) = delete;
        explicit operator bool() const noexcept { return held_; }
        void release() noexcept;
    private:
        bool held_ = false;
    };

    // Preallocated ownership node for cleanup that cannot run during capture.
    // The callback receives ownership under a capture-sensitive claim and must
    // either delete the node or retain it in its subsystem's failure quarantine.
    struct DeferredRelease {
        DeferredRelease* next = nullptr;
        void (*dispose)(DeferredRelease*) noexcept = nullptr;
    };
    void defer_release(DeferredRelease* owned) noexcept;
    void settle_deferred_releases() noexcept;
    [[nodiscard]] bool has_deferred_releases() const noexcept {
        return deferred_releases_.load(std::memory_order_acquire) != nullptr;
    }

    class DriverClaim;

    // Protect device lifetime without joining capture-sensitive admission.
    // Nested callers on the same thread share one driver-gate hold. The
    // intrusive thread-local chain needs no allocation and supports explicit
    // release in either order; no shared_mutex is recursively locked.
    class DeviceClaim {
    public:
        explicit DeviceClaim(VmmSpace& space) noexcept : DeviceClaim(&space) {}
        ~DeviceClaim() noexcept { release(); }
        DeviceClaim(const DeviceClaim&) = delete;
        DeviceClaim& operator=(const DeviceClaim&) = delete;
        explicit operator bool() const noexcept { return space_ != nullptr; }
        void release() noexcept;
    private:
        friend class DriverClaim;
        explicit DeviceClaim(VmmSpace* space) noexcept;
        static thread_local DeviceClaim* active_;
        VmmSpace* space_ = nullptr;
        DeviceClaim* next_ = nullptr;
        bool owns_gate_ = false;
    };

    // Lock order: capture admission -> device driver gate -> space mutex.
    // Both admissions are nonblocking. Abandonment closes new driver work
    // before draining the already admitted per-device users.
    class DriverClaim {
    public:
        explicit DriverClaim(VmmSpace& space) noexcept
            : device_(capture_ ? &space : nullptr),
              context_(device_ ? space.device_ : -1,
                       device_ ? space.context_ : nullptr) {
            if (!device_ || !context_) {
                context_.release();
                device_.release();
                capture_.release();
                return;
            }
            g_cumem_active.fetch_add(1, std::memory_order_acq_rel);
            held_ = true;
        }
        ~DriverClaim() noexcept { release(); }
        DriverClaim(const DriverClaim&) = delete;
        DriverClaim& operator=(const DriverClaim&) = delete;
        explicit operator bool() const noexcept { return held_; }
        void release() noexcept {
            if (held_) {
                held_ = false;
                g_cumem_active.fetch_sub(1, std::memory_order_acq_rel);
                context_.release();
                device_.release();
            }
            capture_.release();
        }
    private:
        CaptureSensitiveClaim capture_;
        DeviceClaim device_;
        vmm::DeviceContextGuard context_;
        bool held_ = false;
    };

    // ---- trim engine (WORKING_PLAN 2.6) -----------------------------------

    struct TrimReport {
        std::size_t pooled_released  = 0;   // bytes of POOLED handles cuMemRelease'd
        std::size_t granules_unmapped = 0;  // ref==0 idle granules decommitted
        std::size_t bytes_unmapped   = 0;
    };
    // Release at most the requested rounded physical capacity: pooled handles
    // first, then completed idle backing. No driver-memory snapshot or retained
    // floor supplies policy. Active uses and incomplete fences remain owned.
    TrimReport release_idle(std::size_t bytes) noexcept;

    // Evicts for `need` bytes beyond what the card has free now, through the
    // reclaim hook (the daemon's eviction: unpinned tenants, the executing
    // stage's keep set honoured). For an owned span the plan committed that
    // the card still cannot fund: the bytes are there by the plan's count,
    // and granule rounding or a card packed to its budget leaves the span a
    // few MiB short. Returns the bytes the hook freed; 0 with no hook, inside
    // a reclaim already, or while a graph capture stops mapping.
    std::size_t reclaim_for(std::size_t need);

    // emptyCache contract (WORKING_PLAN 2.9.f): release every POOLED handle
    // and decommit every ref==0 unpinned granule, honouring the exclusion
    // set and quarantine. Never touches live granules; never throws.
    TrimReport empty_cache() noexcept;

    // ---- poison / teardown (WORKING_PLAN 2.4.e) ---------------------------

    // Freeze every granule a span overlaps: never pooled, never trimmed,
    // never remapped; reclaimed only by abandon.
    //
    // NO DAEMON CALLER (r4 claims audit). The wedged-fence arm — the last
    // production user — moved to quarantine_idle below, and the commit that
    // moved it claimed "the blind quarantine() keeps its existing callers
    // (poison paths that own their spans)"; there were none. The unmap-
    // failure poison path marks its ONE granule inline (unmap_or_restore_),
    // and drain_pending's errored arm withholds via the block's refs. Only
    // vmm_check exercises this today. It stays because the tool's case
    // needs it, but a NEW caller must OWN the whole range: on any span
    // whose VA has been released, the r3-audit poisoning leak applies and
    // quarantine_idle is the correct call.
    void quarantine(Span s) noexcept;

    // quarantine, but ONLY the granules that are mapped and ref==0. For the
    // wedged-vacate-fence path: a HARD-reaped span's VA goes back to the
    // free list at release, so by the time its fence event errors, another
    // tenant may legitimately hold the range — a blind address-range
    // quarantine would poison the NEW tenant's granules permanently (r3
    // audit HIGH). refs>0 granules are someone else's live span and are
    // already protected from every harvest by the refs themselves; the
    // idle remainder is exactly the set the wedge needs to withhold.
    void quarantine_idle(Span s) noexcept;

    // State-only, verbatim today's discipline: drop every record, mark
    // abandoned, answer handled-dead on frees, and issue ZERO cuMem calls on
    // the dead device (handles leak to process exit; the device is offline).
    void abandon() noexcept;
    [[nodiscard]] bool abandoned() const noexcept { return abandoned_.load(std::memory_order_acquire); }

    // ---- accounting -------------------------------------------------------

    struct Stats {
        std::size_t budget            = 0;
        std::size_t va_reserved       = 0;
        std::size_t va_live           = 0;   // bytes in handed-out spans
        // The larger of the two bands' claimable runs — see
        // band_largest_va_locked_. It can only be <= what a single global free
        // list would have reported, never more, so every consumer of this term
        // gets a more conservative answer than before, never a looser one.
        std::size_t va_largest_free   = 0;
        // Per band, so a tile sizer can ask about the band it will actually
        // allocate from instead of a number contaminated by the other one.
        std::size_t va_largest_durable   = 0;
        std::size_t va_largest_workspace = 0;
        std::size_t va_territory_durable   = 0;  // bytes inside dur_hw
        std::size_t va_territory_workspace = 0;  // bytes inside ws_lw
        std::size_t va_unassigned          = 0;  // the gap: claimable by either
        std::size_t committed_durable      = 0;  // MAPPED, durable territory
        std::size_t committed_workspace    = 0;  // MAPPED, workspace territory
        std::size_t idle_durable           = 0;  // MAPPED ref==0, durable
        std::size_t idle_workspace         = 0;  // MAPPED ref==0, workspace
        // THE GAP ROW, so the three rows sum to `committed` and an operator
        // reconciling a refusal never finds bytes that are nowhere.
        // contract_band_locked_in_chunk_ hands over granules that are still
        // MAPPED (the mapping changes hands rather than being torn down), so
        // committed bytes genuinely can sit in the unassigned gap. Leaving them
        // out of both band rows hid exactly the leak class the band filter's
        // in_gap arm exists to prevent — and va_unassigned is a VA figure, so it
        // could not stand in for this.
        std::size_t committed_gap          = 0;  // MAPPED, unassigned gap
        std::size_t idle_gap               = 0;  // MAPPED ref==0, gap
        std::size_t committed         = 0;   // MAPPED granule bytes
        // MAPPED, ref==0 — the lazy-decommit reuse set. NOT ordered by age:
        // harvest_idle_locked_ evicts by position (frontier tail inward), with
        // gr.lru only separating equal offsets in different chunks. Calling
        // this an LRU set is what the comparator actually does only on a
        // multi-chunk reservation.
        std::size_t committed_idle    = 0;
        // THE FENCED SUBSET OF committed_idle, AND WHY IT IS A SEPARATE FIELD.
        //
        // committed_idle's predicate (mapped, refs==0, pins==0, un-quarantined)
        // is NOT harvest_idle_locked_'s: the harvest additionally skips any
        // granule under a live VACATE FENCE, i.e. one whose evicted tenant's
        // kernels have not signalled yet. Those bytes are idle by every
        // census test and obtainable by nobody, so counting them as credit is
        // the D1 phantom credit in a new spelling — measured on maltose
        // 2026-09-04: refusals of a 576 MiB ask printing idle=8064 MiB and
        // admissible=6445 MiB with driver_free=47 MiB, every one of them
        // carrying vacant_backed=4898 MiB of freshly-fenced backing.
        //
        // committed_idle KEEPS its old meaning (it is the census row, and the
        // band rows must still sum to `committed`). NO CONSUMER SUBTRACTS
        // THIS TODAY — it is a measurement, printed on the [fb-oom] line.
        // admissible_bytes must never subtract it (its note says why: it is
        // make_room's break test, and the fence covers exactly what each
        // eviction frees). servable_now deliberately does not either (its
        // note: every policy reader is a predictive sizer, and the fence is
        // transient). Zero whenever no fence is armed, the steady state on
        // an idle card.
        std::size_t idle_fenced       = 0;
        // Bytes in GState::draining — claimed by a harvest whose disposition
        // loop has not finalized them. No rung can take them, no idle figure
        // counts them, and a granule left draining by a loop that broke out
        // early is a leak no census could see. Printed on [fb-oom].
        std::size_t draining          = 0;
        // Last Phase-B driver failure on this device: which call (see
        // DrvCall: 0 none, 1 cuMemCreate, 2 cuMemMap, 3 cuMemSetAccess) and
        // its CUresult. A map failure with the bytes in hand and a genuine
        // create shortfall are opposite faults; before these two ints the
        // log could not tell them apart.
        int         last_drv_fail_call = 0;
        int         last_drv_fail_rc   = 0;
        // Milliseconds since that failure (steady clock), so a stale entry
        // from hours ago is not read as this refusal's cause. -1 = never.
        std::int64_t last_drv_fail_age_ms = -1;
        // VA over quarantined granules that release_span_ / unwind / drop
        // deliberately did NOT return to the free list. Counted and printed
        // on the [fb-oom] line so the leak is auditable; NOT (yet) an input
        // to va_alarm, which still reads va_live / va_reserved / the band
        // runs — va_live falls by the whole span while the free list gains
        // less, so a slow quarantine leak moves the alarm away from firing.
        // Wiring it into arm 2 is a follow-up, not a claim made here.
        std::size_t va_leaked         = 0;
        // Bytes under VACATED spans that reclaim_span would still accept:
        // every granule mapped and un-quarantined, whole-span, matching
        // reclaim_span's all-or-nothing Pass 1 exactly. A vacant span whose
        // backing a harvester already took contributes ZERO — the whole
        // point: the arena's vacant_bytes_ counter cannot see a harvest and
        // advertised 24582 MiB of nothing on the 2026-09-01 canary while
        // committed_idle read 0 (the phantom credit, root-cause D1).
        std::size_t vacant_backed     = 0;
        std::size_t va_live_peak      = 0;   // high-water of va_live
        std::size_t committed_peak    = 0;   // high-water of committed
        std::size_t reserved_peak     = 0;   // high-water of committed + pool_held
        std::size_t phys_granted_hw   = 0;   // most physical the driver has served
        std::size_t pool_held         = 0;   // POOLED (created, unmapped) handle bytes
        std::size_t in_flight         = 0;   // COMMITTING right now
        // Physical handles claimed by a harvest, awaiting unmap/disposition.
        std::size_t harvest_inflight  = 0;
        // Driver-held physical, from the ONE place it can be true: +gran on
        // every successful MemCreate, -gran on every MemRelease. Includes
        // committed, pool, stash, mid-Phase-B and mid-trim victims — the
        // last two are representable in NO other Stats term (the maltose
        // "self-process growth" residual after stash joined the ledger).
        std::size_t physical          = 0;
        std::size_t external          = 0;   // live or pending driver-allocation claims
        std::size_t failed_release    = 0;   // unmapped physical handles retained after failure
        std::size_t quarantined       = 0;
        std::size_t pinned            = 0;   // bytes with any pin bit
        std::uint64_t driver_va_calls = 0;   // EVERY cuMem* issued since init
        // REUSE CENSUS. All CUMULATIVE since init — delta them between two
        // [alloc-outcomes] lines exactly like driver_va_calls, which costs
        // nothing and perturbs nothing. Nothing in the process could report
        // the reuse hit rate before these existed, so every estimate of what
        // the reuse path was doing was a guess; interior/allocs is the number
        // that decides whether the interior pass earns its keep.
        std::uint64_t allocs           = 0;  // alloc() calls that returned ok
        std::uint64_t allocs_zero_call = 0;  // ... served with need_commit empty
        // `interior_takes` lived here and was DEAD in the same way `large`
        // was: no writer anywhere in the tree, so every prod line printed
        // interior=0 and every reading of "the interior pass earns its keep"
        // was a reading of a constant. Removed rather than documented — an
        // operator auditing reuse should not have to discover that the
        // headline reuse counter never counts. Reintroduce it WITH its writer.
        std::uint64_t rung_entries     = 0;  // budget self-trim rung entries
        // Calls to harvest_peer_locked_ that took at least one granule: a
        // band's own tier came up short and the crossing funded the rest.
        // WHAT A CROSSING TAKES: peer Tier A granules PER-GRANULE (they back
        // nothing at all), and peer vacancies whole only for a span_atomic
        // caller — a non-atomic (driver-rung) crossing legally stops at the
        // ask. Earlier text here claimed "vacant-span-atomic, never
        // granule-scattered" and "MUST BE ZERO IN STEADY STATE"; both were
        // wrong — the first named a guarantee no guard provides, and the
        // second was MEASURED wrong on glucose 2026-09-02 (xband bursts by
        // ~1,400/interval during an eviction and is flat between bursts;
        // that is granules reaching the band that now needs them, i.e. the
        // design working). Read it against the eviction/swap rate: the fault
        // signal is xband climbing on a card that is NOT swapping models —
        // see the [alloc-outcomes] comment in main.cpp for the measurement.
        std::uint64_t cross_band_takes = 0;
        std::uint64_t frontier_moves   = 0;  // extends + contracts, both bands
        // (E64) whole-granule runs the durable band lends the workspace band (va_take_locked_'s donor path):
        // carves made through one and runs returned (cumulative, like frontier_moves), and those lent now
        std::uint64_t lent_carves  = 0;
        std::uint64_t lent_returns = 0;
        std::size_t   lent_runs    = 0;
        std::size_t   lent_bytes   = 0;
        std::uint64_t lent_unrecorded = 0;   // (donor carves whose run could not be recorded: whole extent, as before)
        // Only the physical ledger determines available bytes. Virtual
        // extents include vacant/unbacked addresses and are not a debit.
        [[nodiscard]] std::size_t available_bytes() const noexcept {
            return available_after_fences() - std::min(committed_idle, idle_fenced);
        }
        // Eviction planning may credit already-retired owners so it stops
        // selecting victims once their pending fences cover the target.
        // This is not immediate allocation capacity.
        [[nodiscard]] std::size_t available_after_fences() const noexcept {
            const auto effective = budget;
            const auto held = committed + pool_held + in_flight + harvest_inflight + external + failed_release;
            return pool_held + committed_idle + (effective > held ? effective - held : 0);
        }
        bool        va_alarm          = false;  // >= 80 percent of reservation consumed
    };
    [[nodiscard]] Stats stats() const noexcept;

    // resetPeakStats support: collapse the high-water marks to current.
    void reset_peaks() noexcept;

    // The number a single new allocation IN THIS BAND can actually get right
    // now without eviction: min(that band's largest claimable VA run,
    // committed-idle + pool + uncommitted budget headroom). This is what
    // max_contiguous_bytes() reports upward — NEVER the raw VA run
    // (WORKING_PLAN section 4).
    //
    // Band-scoped on the VA term only. The physical term is deliberately
    // card-wide; the reasoning is at the definition and it is the opposite of
    // what it looks like it should be.
    [[nodiscard]] std::size_t servable_now(Band band) const noexcept;

    // The driver-VA-call counter alone, for vmm_check case 2's flatness
    // assert (steady state must be provably driver-call-free).
    [[nodiscard]] std::uint64_t driver_va_calls() const noexcept {
        return va_calls_.load(std::memory_order_relaxed);
    }

    // Address-ownership test for the routed free path.
    [[nodiscard]] bool owns(std::uintptr_t p) const noexcept;

    // Length of the live span whose base is exactly `p`, 0 if none. The
    // arena's deferred-free path needs the byte count BEFORE the span
    // settles (pending accounting, tracer), and the stored extent is the
    // only honest source — never the caller's recollection of the ask.
    [[nodiscard]] std::size_t live_bytes_at(std::uintptr_t p) const noexcept;
    [[nodiscard]] std::optional<Span> allocation_span(std::uintptr_t p) const noexcept;

    // The VA reservation windows (usually one; several when the reservation
    // assembled from disjoint chunks). Frozen after init, so callers may
    // cache them. For the ArenaTable's address routing.
    [[nodiscard]] std::vector<Span> va_windows() const;

    // Human-readable layout for /vram (granule commit-state runs, pool,
    // quarantine, counters). Bounded output.
    [[nodiscard]] std::vector<std::string> layout_lines() const;

private:
    // Bytes the arena holds beyond its budget, and the reclaim that gives
    // them back (idle pool, then the eviction hook); returns what is left.
    std::size_t deficit_() const;
    std::size_t settle_deficit_();
    struct Chunk {                 // one VA reservation
        std::uintptr_t base  = 0;
        std::size_t    bytes = 0;
        // THE FRONTIER. Both are GRANULE-ALIGNED at all times, and that is
        // the invariant the whole segregation rests on:
        //
        //   [base,   dur_hw)          durable territory
        //   [dur_hw, ws_lw)           UNASSIGNED — belongs to neither band
        //   [ws_lw,  base + bytes)    workspace territory
        //
        // Both start collapsed (dur_hw == base, ws_lw == base + bytes), so at
        // boot everything is unassigned and neither band has claimed a byte.
        // Nothing here is a reservation: a claim is table work that commits no
        // physical memory.
        //
        // TERRITORY RETURNS ON THE PEER'S DEMAND, NOT EAGERLY. There is exactly
        // one caller of contract_band_locked_in_chunk_ — extend_band_locked_,
        // on the peer band — so a band whose frontier tail goes free keeps that
        // territory until the other band actually needs it. va_territory_* is
        // therefore monotone in practice and va_unassigned only shrinks, which
        // reads like a reservation and is not one: the bytes are free VA in a
        // band's own list, claimable by that band immediately and by the peer
        // the moment it asks. Stated because the eager reading is the one an
        // operator forms from the census fields, and arena-no-fixed-no-reserve
        // is what makes the difference matter.
        std::uintptr_t dur_hw = 0;
        std::uintptr_t ws_lw  = 0;
    };
    // draining (owner order, 2026-08-30: close the VA-reuse window): a harvest
    // or trim has CLAIMED this granule under mu_ — ledger debited, handle
    // captured — but its cuMemUnmap has not run yet. Its VA sits on the free
    // list (lazy decommit gave it back at release), so before this state
    // existed a peer could take that VA, classify the granule unmapped→
    // committing, and cuMemMap over the still-live mapping; the driver rejects
    // the double-map and the peer failed to its own ladder. classify now naps
    // on draining exactly as it does on committing, and the harvester flips
    // draining→unmapped only AFTER its unmap has landed.
    enum class GState : std::uint8_t { unmapped, committing, mapped, draining };
    struct Granule {
        GState        state = GState::unmapped;
        std::uint32_t refs  = 0;
        std::uint32_t funding_refs = 0; // whole live/fenced allocations covering this granule
        std::uint8_t  pins  = 0;
        bool          quarantined = false;
        // `large` and `large_id` lived here and were DEAD: large_id had exactly
        // one occurrence in the tree (its own declaration) and `large` was only
        // ever assigned false, which made the `|| gr.large` guards in
        // harvest_idle_locked_ and trim vacuous and the "valid when mapped &&
        // !large" note below a promise about a state that cannot occur. Removed
        // rather than documented: a reader auditing eviction should not have to
        // discover that an exclusion flag never excludes anything. If large
        // handles are ever implemented, reintroduce them WITH the writer.
        std::uint64_t lru   = 0;          // stamp when refs hit 0
        CUmemGenericAllocationHandle handle{};   // valid when mapped
    };
    // `LargeMap` and `large_maps_` lived here and were DEAD with `large`:
    // nothing ever constructed one, nothing ever read the vector. They went
    // out with the flag, for the same reason the flag went.
    struct FreeBlock {             // VA free-list node (address-ordered map)
        std::size_t bytes = 0;
    };

    // -- helpers, all called with mu_ held unless noted --
    std::optional<Span> va_take_locked_(std::size_t bytes, Band band) noexcept;
    void                va_give_locked_(Span s) noexcept;
    // (E64) gives the lent run holding `va` back to durable territory when nothing of it is held any more: free
    // blocks of the workspace list and quarantined granules cover it end to end (a quarantined granule never comes
    // back, so it never holds the run's clean rest as workspace)
    void                return_lent_run_if_free_locked_(std::uintptr_t va) noexcept;
    long                gindex_(std::uintptr_t p) const noexcept;   // -1 if not ours

    // THE BAND OF AN ADDRESS, DERIVED — never stored. A per-granule tag would
    // need a writer at every transition, and a writer that is forgotten once
    // puts the tag permanently out of step with the address it describes; the
    // `large`/`large_id` fields removed from Granule are this file's own
    // record of what a state field with no reliable writer is worth. Two
    // comparisons against the chunk's own water marks cannot drift.
    //
    // nullopt = the address is in the UNASSIGNED gap (or not ours at all).
    // (E64) One exception, by a table that has one writer and one eraser: a run in durable territory the durable
    // band LENT the workspace band (lent_runs_) answers workspace -- its true band, every span in it a workspace one.
    [[nodiscard]] std::optional<Band> band_of_locked_(std::uintptr_t va) const noexcept;
    // (E64) the lent run holding `va`, or null; with none lent, one emptiness test.
    [[nodiscard]] const std::pair<const std::uintptr_t, std::size_t>* lent_run_locked_(
        std::uintptr_t va) const noexcept;
    static constexpr Band peer_band_(Band b) noexcept {
        return b == Band::durable ? Band::workspace : Band::durable;
    }

    // Move `band`'s frontier out to claim at least `bytes` of the unassigned
    // gap, pushing the claimed run onto that band's free list. Claiming is
    // PURE TABLE WORK: no driver call, no physical commit, and no change to
    // committed_bytes_ + pool_ — so it adds no third site to the two that can
    // raise that sum (see the proof at Phase C). Contracts the peer first if
    // the gap alone cannot cover. Returns false if neither can give.
    bool extend_band_locked_(Band band, std::size_t bytes) noexcept;

    // Retreat `band`'s frontier back into the gap OF ONE CHUNK, over granules
    // that are (a) wholly inside that band's own free list, so no live or
    // vacant span covers them, and (b) unmapped, or mapped with no refs, no
    // pins and no quarantine. Returns bytes returned to the gap.
    //
    // Chunk-scoped on purpose: a global contraction can satisfy a byte count
    // by taking a little from each of several chunks and leave no single chunk
    // able to serve a contiguous run, so the bytes leave the peer and the ask
    // still fails. Dormant while every host reserves one chunk, armed by any
    // memory-pressured boot that makes init() fall back to halving.
    //
    // A MAPPED granule may be handed over and this is deliberate: the mapping
    // is not torn down, it changes hands. The peer's next take finds it
    // already mapped and pays ZERO driver calls, which is strictly better than
    // unmapping it here and re-committing it there. It is not a doctrine
    // violation either — the granule backs nothing, and the band is giving it
    // up explicitly, atomically, at its own frontier, which is the opposite of
    // transient churn reaching in and taking backing from under a resident.
    //
    // Without this, a band could be VA-starved while its peer held gigabytes
    // of mapped-idle territory it was never going to use — the incident one
    // level up, in the frontier instead of the free list.
    std::size_t contract_band_locked_in_chunk_(Band band, std::size_t chunk_index,
                                               std::size_t want) noexcept;
    // Claim no more than the requested granules, excluding refs, pins,
    // quarantine and unresolved fences. Allocation visits free backing on
    // both bands before vacant spans; trim/yield visit workspace first.
    // Donors remain draining until their unmap has actually completed.
    enum TierMask : std::uint8_t { kTierA = 1u, kTierB = 2u, kTierBoth = 3u };
    std::size_t harvest_idle_locked_(
        std::size_t granules, Band band, TierMask tiers,
        std::vector<std::pair<std::uintptr_t,
                              CUmemGenericAllocationHandle>>& out) noexcept;
    // Same selection on the peer band, counting allocation crossings.
    std::size_t harvest_peer_locked_(
        std::size_t granules, Band asking, TierMask tiers,
        std::vector<std::pair<std::uintptr_t,
                              CUmemGenericAllocationHandle>>& out) noexcept;

    // One selected idle granule -> draining, handle captured, ledger moved.
    // Shared by the in-band harvest, the peer escape and trim's pass 2 so the
    // three cannot drift in what "claiming a victim" means.
    void claim_idle_granule_locked_(
        std::size_t gi, std::uintptr_t va,
        std::vector<std::pair<std::uintptr_t,
                              CUmemGenericAllocationHandle>>& out) noexcept;
    // granule index -> covering VACANT span base (0 = none), for span-atomic
    // harvesting. Empty vector when there are no vacancies at all.
    [[nodiscard]] std::vector<std::uintptr_t> vacant_cover_locked_() const noexcept;

    // Flip the first n_done harvested victims draining -> unmapped, under mu_.
    // Called by every harvest consumer AFTER its cuMemUnmaps have landed —
    // that ordering is the whole point of the draining state. n_done, not
    // victims.size(): an abandoned() break leaves the tail un-unmapped, and
    // those granules stay draining forever on a written-off space, which is
    // the honest record (their mappings leak with the context).
    void finalize_drained_(
        const std::vector<std::pair<std::uintptr_t,
                                    CUmemGenericAllocationHandle>>& victims,
        std::size_t n_done) noexcept;

    int          device_ = -1;
    CUcontext    context_ = nullptr;
    std::size_t  gran_   = 0;
    std::atomic<std::size_t> budget_{0};
    bool boot_budget_sealed_ = false;
    std::map<std::uint64_t, ExternalAllocation> external_allocations_;
    struct ExecutionClaim {
        std::shared_ptr<const std::string> owner;
        ExecutionBudget budget{}, shared{}, shared_owned{};
        std::set<std::uint64_t> shared_ids;
        // Bytes funded beyond the plan (execution_fits_locked_'s overdraft;
        // the budget itself never grows), and how many allocations did it.
        std::size_t overdraft = 0, overdraft_allocations = 0;
        // The owner's highest usage while the claim was held, per kind: the plan's accuracy, logged when
        // the claim is released (a plan larger than what its stage used is the Meta trace's error too).
        ExecutionBudget peak{};
        // E37: the card's granule slack while the claim was held, per band (durable, workspace): the most the
        // granules its funded spans cover exceeded those spans' bytes. Admission funds bytes; a card refuses
        // on granules, so a stage that leaves its granules part-filled is read here (the execution-fit line).
        std::array<std::size_t, 2> slack_peak{};
        // E37: the arena's frees awaiting their streams' events while the claim was held (arena_pending_bytes_, the
        // card's): spans still funded here, so a stage's held bytes outrun its live ones by what the card has not
        // yet run past -- read beside the slack, as both rise when freed VA is not yet reusable.
        std::size_t pending_peak = 0;
    };
    struct FundedSpan {
        std::uint64_t id;
        std::size_t bytes;
        std::shared_ptr<const std::string> owner;
        std::string resource;
        ExecutionKind kind = ExecutionKind::workspace;
    };
    // Includes in-flight mappings, ordinary allocations, complete slots/rings,
    // private graph pools and fenced retirement. Cached graph blocks stay here.
    std::map<std::uintptr_t, FundedSpan> funded_spans_;
    std::map<std::string, ExecutionBudget> execution_usage_;
    std::map<std::string, ExecutionClaim> execution_claims_;
    ExecutionBudget funded_span_bytes_{};
    std::array<std::size_t, 2> funded_granule_bytes_{};
    std::uint64_t next_span_id_ = 0;
    [[nodiscard]] ExecutionBudget execution_remaining_locked_(const ExecutionClaim& claim) const noexcept;
    void note_usage_peak_locked_(const std::string& owner) noexcept;
    // E37: the card's granule slack per band (granules its funded spans cover less those spans' bytes) and the
    // arena's pending frees, taken into every open claim's slack_peak and pending_peak; after each charge and each
    // refund (the two moves that change the slack), around a claim's opening and at its release. The pending
    // figure is the highest since the previous sample (arena_pending_high_, reset to the current value by it).
    void note_claim_peaks_locked_() noexcept;
    // E37: Arena::pending_bytes_ as it stands and its highest since the last note_claim_peaks_locked_, both given by
    // note_pending_free_bytes
    std::atomic<std::size_t> arena_pending_bytes_{0}, arena_pending_high_{0};
    // E37: who holds each band's granule slack -- every funded span's share of the granules it covers (a granule
    // funded by n spans split n ways) less its bytes, summed per owner and resource, the largest first.
    [[nodiscard]] std::string granule_slack_locked_() const;
    // The driver granules [base, end) touches: lo rounded down and hi up to a granule, iterable by granule
    // address. Every granule cover and walk in vmm_space.cpp is one of these (E37: each site wrote its own).
    struct GranuleRange {
        std::uintptr_t lo = 0, hi = 0, step = 1;
        struct iterator {
            std::uintptr_t va, step;
            std::uintptr_t operator*() const noexcept { return va; }
            iterator& operator++() noexcept { va += step; return *this; }
            bool operator!=(const iterator& other) const noexcept { return va != other.va; }
        };
        iterator begin() const noexcept { return {lo, step}; }
        iterator end() const noexcept { return {hi, step}; }
    };
    [[nodiscard]] GranuleRange granules_of_(std::uintptr_t base, std::uintptr_t end) const noexcept;
    // `floor`: each band's granule floor taken (the commitment); false, the same without it (E37: whether the floor
    // decided a refusal).
    [[nodiscard]] std::size_t execution_held_locked_(const ExecutionClaim* candidate = nullptr,
        const std::vector<std::shared_ptr<const std::string>>* completed = nullptr,
        bool floor = true) const noexcept;
    bool prepare_execution_claim_locked_(ExecutionClaim& claim,
        const std::vector<SharedAllocation>& resources) const;
    // `quiet`: a probe whose caller falls back on refusal (reclaim_span) logs
    // nothing and is not counted among the refusals unlogged; the allocation
    // that then fails says why.
    [[nodiscard]] bool execution_fits_locked_(const std::shared_ptr<const std::string>& owner,
                                            ExecutionKind kind, std::size_t bytes,
                                            bool quiet = false) const noexcept;
    bool fund_span_locked_(Span span, const std::string& resource,
                           std::optional<ExecutionKind> kind = std::nullopt, bool quiet = false) noexcept;
    // Records why execution_fits_locked_ or fund_span_locked_ refused `bytes` to `owner`, with the card-wide
    // commitment `held` it was refused against and what held is made of (last_refusal_cause reads it), and
    // logs it unless `quiet`. `on_granules`: the edge-granule cause (E37: its logged line names the slack's holders);
    // `budget_cause`: a refusal the card's commitment decided (one the granule floor may have decided too), false for
    // a refusal of another cause (an owner with no claim).
    void refuse_execution_locked_(const char* why, const std::shared_ptr<const std::string>& owner,
                                  std::size_t kind, std::size_t bytes, std::size_t held, bool quiet,
                                  bool on_granules = false, bool budget_cause = true) const noexcept;
    // Records `bytes` charged against `planned` remaining plan (bytes > planned).
    void note_overdraft_locked_(ExecutionClaim& claim, std::size_t kind, std::size_t bytes,
                                std::size_t planned) noexcept;
    void refund_span_locked_(std::uintptr_t base) noexcept;
    void refund_settled_span_locked_(Span span) noexcept;
    // refuse_execution_locked_'s log pace (guarded by mu_): a card committed
    // past its budget refuses every allocation, so one line a second, with
    // the count of refusals since the last.
    mutable std::chrono::steady_clock::time_point last_refusal_log_{};
    mutable std::size_t refusals_unlogged_ = 0;

    std::atomic<DeferredRelease*> deferred_releases_{nullptr};
    std::atomic<std::size_t> external_bytes_{0};
    std::size_t native_charged_ = 0;   // (mu_) charge_native's total
    struct StandingCharge { std::size_t bytes = 0; std::string owner; };
    std::map<std::uint64_t, StandingCharge> standing_charges_;   // (mu_)
    std::uint64_t next_standing_id_ = 0;                         // (mu_)
    std::atomic<std::size_t> standing_bytes_{0};
    std::uint64_t next_external_id_ = 0;
    std::atomic<bool> inited_{false};
    std::atomic<bool> abandoned_{false};
    // The abandon fence — see DriverClaim. Batches hold it SHARED across their
    // cuMem calls; abandon() takes it EXCLUSIVE after publishing abandoned_,
    // which drains exactly the in-flight batches. Declared here (not static)
    // because it is per-DEVICE state: one dying card must not stall claims on
    // its healthy siblings.
    // PLATFORM ASSUMPTION, stated so a toolchain change cannot arm it
    // silently: the fence's liveness argument — "abandon() cannot be starved
    // by a stream of new claims" — requires a WRITER-NON-STARVING rwlock under
    // std::shared_mutex. glibc's pthread_rwlock has been writer-non-starving
    // since 2.25 and is the only deployed backend on this fleet. The C++
    // standard leaves reader/writer priority UNSPECIFIED, so a build against a
    // reader-preferring backend (some libc++ configs) would let continuous
    // allocation activity starve abandon() indefinitely — a liveness bug, not
    // a deadlock, further mitigated by the caller quiescing lanes first.
    mutable std::shared_mutex drv_gate_;

    mutable std::mutex        mu_;
    // Every transaction owns its handles and fresh reservations through
    // in_flight_bytes_. Donor handles stay charged separately until unmap.
    std::atomic<std::size_t> harvest_inflight_{0};
    // See Stats::physical. Adjusted ONLY beside the driver calls themselves.
    std::atomic<std::size_t>  physical_bytes_{0};
    // Storage reserved at initialization: retaining a failed release never
    // allocates while unwinding a driver failure. These handles are excluded
    // from every reuse path and remain physically charged until process exit.
    std::vector<CUmemGenericAllocationHandle> failed_release_handles_;
    std::atomic<std::size_t> failed_release_bytes_{0};
    bool release_physical_handle_(CUmemGenericAllocationHandle handle) noexcept;
    // High water of physical_bytes_ across cuMemCreate GRANTS. Monotone; see
    // note_mem_create_grant(). TELEMETRY ONLY — never a policy input.
    // One word per device; nothing accumulates and nothing is timed.
    std::atomic<std::size_t>  phys_granted_hw_{0};

    // THE GRANULE STATE MACHINE, ENFORCED. WORKING_PLAN 2.4 promised
    // transition asserts and section 5's log records that they "remain
    // unwritten — they would have caught the classify race in CI". This is
    // them. Legal transitions, and there are only five:
    //
    //     unmapped   -> committing   classify picked it for this ask
    //     committing -> mapped       cuMemMap + SetAccess succeeded
    //     committing -> unmapped     commit failed, or RAII unwind
    //     mapped     -> draining     harvest/trim claimed it; unmap pending
    //     draining   -> unmapped     the claimant's cuMemUnmap has landed
    //
    // Anything else is a bug with a name. unmapped -> mapped is the classify
    // race itself (5896258): the classify loop's condvar wait released mu_
    // with the span half classified, a concurrent harvest unmapped granules
    // underneath it, and the call then published over them. mapped ->
    // committing is a double-commit. unmapped -> unmapped is a double-release,
    // which silently corrupts committed_bytes_. mapped -> unmapped DIRECTLY is
    // now illegal too: it means a reclaimer skipped draining, reopening the
    // VA-reuse window where a peer cuMemMaps over a still-live mapping.
    //
    // NOT an abort(). This is a production daemon serving users; killing it on
    // an invariant violation turns a bounded accounting bug into a fleet
    // outage. Debug builds assert so CI catches it; release logs loudly, once
    // per (from,to) pair per space, and PERFORMS the write anyway so behaviour
    // is unchanged from today — the point is to make the violation impossible
    // to miss, not to add a new failure mode. Called only under mu_.
    void set_gstate_(Granule& gr, GState to, const char* site) noexcept;

    // The ONE way a harvested/rolled-back granule's cuMemUnmap is issued. On
    // success returns true and the caller disposes of the handle as before.
    // On FAILURE the mapping is still live: the handle goes back on the
    // granule, the ledger re-commits it, and the granule is quarantined so
    // nothing (classify, harvest, trim, reclaim_span) ever reuses the VA or
    // the physical page — the torn-resident-bytes primitive (job 31823940)
    // was every caller discarding this rc and stashing/releasing a handle
    // whose page was still mapped under a warm tenant's VA. Takes mu_ itself;
    // call UNLOCKED.
    bool unmap_or_restore_(std::uintptr_t va, CUmemGenericAllocationHandle h,
                           const char* site) noexcept;
    std::uint32_t gstate_violations_seen_ = 0;   // bitmask of (from*3+to)

    std::vector<Chunk>        chunks_;
    std::size_t               va_reserved_ = 0;
    // Flat granule table across chunks (chunk-major). granule_base_[i] is the
    // table index of chunks_[i]'s first granule.
    std::vector<Granule>      granules_;
    std::vector<std::size_t>  granule_base_;

    // VA free list: address-ordered, coalescing, with an 8-bucket size index
    // in front (the measured run200 rationale).
    //
    // ONE PER BAND. This is the change that makes cross-lifetime interleave
    // INEXPRESSIBLE rather than discouraged: va_take_locked_ searches only the
    // asking band's list, so a transient's cheap-mapped-span search cannot see
    // a durable address to score in the first place. Previously pass 1 scored
    // candidates purely by how many granules were already mapped, with the
    // End bias as nothing but an iteration direction — so a cheap span in the
    // weight neighbourhood beat a correctly-placed one, by design.
    //
    // Coalescing is unchanged and stays strictly within a band. Two free
    // blocks either side of a frontier do not merge; the frontier absorbs the
    // territory instead, which is the same bytes reaching the same asks
    // through a path that keeps the segregation true.
    static constexpr int kBuckets = 8;
    struct BandState {
        std::map<std::uintptr_t, FreeBlock>                free_by_addr;
        std::vector<std::map<std::uintptr_t, std::size_t>> buckets;   // size-class -> addr -> bytes
    };
    BandState bands_[2];   // indexed by Band
    [[nodiscard]] BandState& band_(Band b) noexcept {
        return bands_[static_cast<std::size_t>(b)];
    }
    [[nodiscard]] const BandState& band_(Band b) const noexcept {
        return bands_[static_cast<std::size_t>(b)];
    }
    // Bytes of `b`'s own free list lying immediately against `b`'s frontier in
    // THIS chunk — the block that a fresh frontier claim will coalesce with.
    // Clamped to the band's territory in this chunk, so a block that coalesced
    // across a chunk boundary (possible when two reservations come back
    // VA-adjacent) can never be counted as reach this chunk does not have.
    //
    // ONE DEFINITION, TWO CALLERS, AND THAT IS THE POINT. band_largest_va_locked_
    // advertises `gap + this`; extend_band_locked_ must therefore claim only
    // `ask - this`. When the two computed it separately they disagreed, in the
    // unsafe direction: the advertiser included the adjacent block, the claimer
    // demanded the whole ask from the gap alone, so servable_now promised a run
    // the take then refused with va_exhausted — which is NOT an OOM the ladder
    // can absorb (cuda_allocator.cpp turns it into a plain c10::Error and the
    // job dies). Keep them sharing this.
    [[nodiscard]] std::size_t band_frontier_free_locked_(
        Band b, const Chunk& c) const noexcept;
    // Largest VA run this band could actually hand to a single ask: its
    // biggest free block, or a frontier-adjacent block extended through the
    // unassigned gap. Contraction of the peer can beat this; it is deliberately
    // NOT modelled, so the number errs low and never advertises a run the take
    // would have to work for.
    [[nodiscard]] std::size_t band_largest_va_locked_(Band b) const noexcept;
    // Longest run in [lo, hi) crossing no quarantined granule — the clip every
    // advertised contiguity figure goes through (see the definition).
    [[nodiscard]] std::size_t longest_clean_run_locked_(
        std::uintptr_t lo, std::uintptr_t hi) const noexcept;
    [[nodiscard]] std::size_t territory_bytes_locked_(Band b) const noexcept;
    [[nodiscard]] std::size_t unassigned_bytes_locked_() const noexcept;

    // ---- vacate fence / unmap audit (see idle_span's contract) ------------
    //
    // One record per vacated slot span, keyed by span base. FENCED means the
    // arena's per-lane-stream events have not all fired yet: no harvest may
    // claim a granule inside [lo, hi). Un-fenced records linger only for the
    // [unmap-audit] tripwire (a cuMemUnmap inside a span vacated <30 s ago is
    // logged with the tenant captured at vacate) and are pruned lazily.
    struct VacateGuard {
        std::uintptr_t lo = 0, hi = 0;   // granule-aligned cover
        bool           fenced = false;
        std::int64_t   vacated_ms = 0;   // steady_ms_() at vacate (refreshed on re-vacate)
        // steady_ms_() when this guard FIRST became fenced. NOT refreshed by
        // the union arm (a re-vacated base refreshes vacated_ms for the unmap
        // audit), so a fence whose events never fire ages honestly and the
        // fence_blocked classification's age ceiling cannot be kept "young"
        // forever by churn at the same base (round-7 audit).
        std::int64_t   first_fenced_ms = -1;
        std::string    label;            // opaque tag from the arena (tenant)
        std::uint64_t  audit_hits = 0;   // unmap-audit occurrences (rate limit)
    };
    static constexpr std::int64_t kVacateAuditWindowMs = 30'000;
    std::map<std::uintptr_t, VacateGuard> vacate_guards_;   // guarded by mu_
    [[nodiscard]] bool span_fenced_locked_(Span s) const noexcept;
    void release_retired_va_locked_() noexcept;
    std::size_t fenced_guard_count_ = 0;                    // guarded by mu_
    // Largest (hi - lo) any guard has ever had while the map is non-empty:
    // bounds vacate_fence_blocks_locked_'s descending walk (a guard whose key
    // is further below va than this cannot cover va). Reset when the map
    // empties. Guarded by mu_.
    std::size_t vacate_guard_max_bytes_ = 0;
    // Scratch for stats()'s fenced-cover merge (see the idle_fenced pass).
    // A member, not a local, so the merge takes no allocator round-trip
    // under mu_: stats() runs once per candidate on make_room's eviction
    // path. mutable because stats() is const; guarded by mu_ like the rest.
    mutable std::vector<std::pair<std::uintptr_t, std::uintptr_t>>
        fence_cov_scratch_;
    // WHICH Phase-B driver call last failed on this device, and its rc.
    // Phase B knew only `failed` and the ladder treated every failure as a
    // MemCreate shortfall; a MemMap / MemSetAccess failure with the bytes in
    // hand is a different fault with the opposite cure. Recorded (not fed
    // into policy — see the MemCreate note about d4b73ac's ratchet), logged
    // rate-limited with va/granule/provenance, and surfaced on the [fb-oom]
    // line via Stats::last_drv_fail_*, so a map failure is separable from a
    // real shortfall in one grep. 0 = none since boot.
    enum class DrvCall : int { none = 0, create = 1, map = 2, set_access = 3, release = 4 };
    // ONE packed word (call << 32 | rc as u32) so the [fb-oom] line cannot
    // print a call from one failure beside the rc of another, plus the
    // steady-clock ms of that failure so its age is printed with it.
    std::atomic<std::uint64_t> last_drv_fail_packed_{0};
    std::atomic<std::int64_t>  last_drv_fail_ms_{-1};
    // A REAL seqlock over the pair: the writer takes seq odd, stores both,
    // takes it even; the reader accepts only an even, unchanged seq. The
    // packed/ms/packed read could not see a writer that had stored ms but
    // not yet packed (round-7 audit).
    std::atomic<std::uint64_t> last_drv_fail_seq_{0};
    // WRITERS ARE SERIALISED. A seqlock is single-writer: two lanes failing
    // Phase B on one device at once would each bump seq once (odd + odd =
    // EVEN mid-store) and a reader would accept a torn pair. Readers stay
    // lock-free; the writer takes this flag for the four stores.
    std::atomic_flag last_drv_fail_wlock_;   // C++20: default-initialised clear
    void note_drv_fail_(DrvCall call, CUresult rc, std::uintptr_t va,
                        std::size_t gi, const char* provenance) noexcept;
    static const char* drv_call_name_(DrvCall c) noexcept;
    // VA over quarantined granules deliberately withheld from the free list
    // (see va_give_clean_locked_). Guarded by mu_.
    std::size_t va_leaked_ = 0;
    // The ONLY way a span's VA returns to the free list from alloc()/release:
    // gives back the clean runs and LEAKS (counts) the VA over quarantined
    // granules, clipped to [base, base+bytes). A quarantined granule handed
    // back to the free list was retaken by the next same-size ask, hit
    // Fail::poisoned in classify, and took the device "offline" — and the
    // ask after that did it again. Four sites gave VA back; one had the
    // filter. Now one function does, and all four call it.
    void va_give_clean_locked_(std::uintptr_t base, std::size_t bytes) noexcept;
    // Fenced-idle bytes (guard-driven); caller holds mu_. Shared by stats()
    // (ex 0,0, nullptr) and the budget rung's fence_blocked classification,
    // which EXCLUDES the ask's own pinned retry window [ex_lo, ex_hi) — those
    // granules are idle only because the ask unwound, and the harvest
    // excluded them too. max_age_ms < 0: no age filter (the census).
    // Otherwise only guards whose first_fenced_ms is within max_age_ms of now
    // contribute, PER GUARD — a max-over-all-guards ceiling let one fresh
    // fence keep a leaked one's bytes classified fence_blocked forever
    // (round-7 audit). first_fenced_ms restarts only when a fenced re-vacate
    // EXTENDS a record's cover (register_vacate_guard_locked_).
    std::size_t fenced_idle_locked_(std::uintptr_t ex_lo, std::uintptr_t ex_hi,
                                    std::int64_t max_age_ms) const noexcept;
    // The refusal-terminal form: takes mu_, excludes the ask's kept retry
    // window (when it has one) and applies the 4x-audit-window age ceiling.
    // ONE definition for all four terminals (two budget, two driver) so the
    // fence_blocked classification cannot drift between them (round-9).
    std::size_t fenced_idle_now_(bool have_kept, const Span& kept) noexcept;
    // Lock-free gate for the unmap-audit hook on the (hot-ish) unmap path:
    // 0 guards ⇒ no mu_ taken per cuMemUnmap. Mirrors vacate_guards_.size().
    std::atomic<std::size_t> vacate_guard_count_{0};
    // Bounding interval over every guard (the slot_lo_/slot_hi_ pattern), so
    // the audit hook costs two relaxed loads and two compares per unmap when
    // guards exist but the VA is nowhere near one — under steady slot churn
    // the guard set is non-empty almost continuously, and gating on
    // existence alone re-serialised every trim/yield unmap batch through an
    // extra mu_ acquisition per granule (r1 audit MEDIUM).
    std::atomic<std::uintptr_t> guard_lo_{0};
    std::atomic<std::uintptr_t> guard_hi_{0};
    void refresh_guard_bounds_locked_() noexcept;
    void register_vacate_guard_locked_(std::uintptr_t base, std::size_t bytes,
                                       bool fenced, std::string label) noexcept;
    void prune_vacate_guards_locked_(std::int64_t now_ms) noexcept;
    // Is `va` inside a FENCED guard? Called per candidate granule in
    // harvest_idle_locked_ — the fenced_guard_count_ short-circuit at the
    // call site keeps the common (no fence) case at zero cost.
    [[nodiscard]] bool vacate_fence_blocks_locked_(std::uintptr_t va) const noexcept;
    // The [unmap-audit] tripwire — called (unlocked) by unmap_or_restore_ on
    // every SUCCESSFUL cuMemUnmap while any guard exists; takes mu_ itself.
    void unmap_audit_(std::uintptr_t va) noexcept;
    // The shared body of release_span / release_span_fenced.
    bool release_span_(Span s, bool vacate_fence, std::string label) noexcept;

    // Live spans, by base — release_span/owns resolve exact extents here.
    std::map<std::uintptr_t, std::size_t>        live_spans_;
    // (E64) LENT RUNS, by base: whole-granule runs of durable territory lent to the workspace band when it could not
    // place an ask in its own (va_take_locked_'s donor path; written there, erased by va_give_locked_ when one free
    // block covers the run again, cleared at abandon). Their granules back only workspace spans, so per-granule
    // funding stays one kind; the run's tail past its first ask is the workspace band's free list, so later
    // workspace carves pack into the lent granules at 512 instead of each taking whole granules of its own.
    std::map<std::uintptr_t, std::size_t>        lent_runs_;
    std::size_t                                  lent_bytes_ = 0;
    // Released owners whose VA cannot yet be reused. These remain charged in
    // va_live_bytes_ until the final covering fence lifts; granule refs have
    // already moved to the fenced idle state.
    std::map<std::uintptr_t, std::size_t>        retiring_spans_;
    // Spans idled by idle_span (vacancy) and not yet reclaimed. release_span
    // MUST NOT re-decrement an idled span's granule refs: a granule shared
    // with a live neighbour at a mid-granule split would go to zero twice —
    // once at idle, once at release — and the harvest would cuMemUnmap under
    // the neighbour's live weights (audit F1, memory-corruption class).
    std::set<std::uintptr_t>                     vacant_spans_;

    // Physical handle pool: POOLED (created, unmapped) per-granule handles.
    std::deque<CUmemGenericAllocationHandle>     pool_;

    // Ledger + counters.
    std::size_t   committed_bytes_ = 0;   // MAPPED
    std::size_t   in_flight_bytes_ = 0;   // COMMITTING
    std::size_t   va_live_bytes_   = 0;
    std::size_t   va_live_peak_    = 0;
    std::size_t   committed_peak_  = 0;
    // High-water of (committed_bytes_ + pool_.size()*gran_) — what torch calls
    // reserved_bytes: physical this space holds from the driver, mapped OR pooled.
    // committed_peak_ alone is NOT that, and reporting it as the peak of a
    // `current` that includes pool_held printed peak < current whenever the pool
    // was stocked — which the budget rung's since-deleted 256 MiB margin made
    // the steady state. The pool is stocked more rarely now (the driver rung's
    // escapes, and Phase C's from_pool restores), so the broken invariant is
    // rarer — not gone, which is why this counter stays.
    // A DeviceStats whose peak sits below its own current is a broken invariant.
    // Updated at exactly ONE site (Phase C, under mu_) because that is the only
    // transition that can RAISE the sum; the proof is written at that site.
    std::size_t   reserved_peak_   = 0;
    static std::int64_t steady_ms_() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    // WHY THE LAST HARVEST FOUND NOTHING.
    //
    // The census and the harvest disagreed on lactose: [fb-oom] reported
    // 3410 MiB idle in the workspace band with nothing fenced, while the
    // harvest returned zero victims and the ask was refused on budget, 22,000
    // times. The two predicates differ by three terms, and no log line said
    // which one bit. These counters are written by every harvest scan and
    // printed when it comes up empty, so the next occurrence names the term
    // instead of inviting another round of inference.
    struct HarvestReject {
        std::size_t not_mapped = 0;   // GState != mapped
        std::size_t refs       = 0;   // still referenced by a live span
        std::size_t pins       = 0;   // pinned
        std::size_t quarantine = 0;   // withheld after a driver error
        std::size_t fenced     = 0;   // under a live vacate fence
        std::size_t band       = 0;   // wrong band, and not in the gap
        std::size_t excluded   = 0;   // inside the ask's own retry window
        std::size_t scanned    = 0;
    };
    HarvestReject last_harvest_reject_{};

    std::size_t   quarantined_bytes_ = 0;
    std::uint64_t lru_clock_ = 0;
    std::atomic<std::uint64_t> va_calls_{0};
    // See Stats' reuse census. Relaxed atomics: never read to make a decision,
    // only to be printed, so no ordering is required anywhere.
    std::atomic<std::uint64_t> allocs_{0};
    std::atomic<std::uint64_t> allocs_zero_call_{0};
    std::atomic<std::uint64_t> rung_entries_{0};
    std::atomic<std::uint64_t> cross_band_takes_{0};
    std::atomic<std::uint64_t> frontier_moves_{0};
    std::atomic<std::uint64_t> lent_carves_{0};
    std::atomic<std::uint64_t> lent_returns_{0};
    std::atomic<std::uint64_t> lent_unrecorded_{0};

    static std::atomic<int>  g_capture_gate;      // process-wide depth
    static std::atomic<int>  g_cumem_active;      // live DriverClaims, process-wide
                                                  // (observability; nothing waits on it)
    static std::mutex        g_capture_mu;
};

}  // namespace fb
