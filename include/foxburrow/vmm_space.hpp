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
// crosses this boundary, and it is exactly one bit: two allocation populations
// must not share granules. The space still cannot name a tenant, a slot or a
// lane, and must not learn to.  alloc()/release_span() (the latter at event-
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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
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
                                       peer_busy, capture_gated, claim_cap,
                                       va_exhausted, poisoned, fence_blocked };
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
    // THE CONSEQUENCE, STATED PLAINLY BECAUSE cuda_arena.cpp's band routing
    // used to lean on it: Lifetime::Pool is routed to the DURABLE band on the
    // argument that "a replayed graph reads those addresses long after the
    // capturing stage ended". Band membership does not protect a granule from
    // harvest — only refs != 0 or pins != 0 do — so that routing buys VA
    // locality and nothing else. A Pool span whose DataPtr dies while its
    // graph still replays was harvestable before this deletion and is
    // harvestable after it; what changed is that the comment no longer claims
    // otherwise. If that exposure needs closing, the fix is a real pin taken at
    // the promotion site with a real release, added WITH its writer.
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
    [[nodiscard]] std::size_t budget() const noexcept { return budget_; }
    [[nodiscard]] std::size_t granule() const noexcept { return gran_; }

    // FENCE RECONCILIATION (WORKING_PLAN 2.2.e). The watchdog measures the
    // foreign set's growth beyond the boot model each ~5 s cycle and posts
    // it here; the commit ledger enforces budget - squeeze so the space
    // stops re-committing into memory a foreign consumer now holds. Posted
    // fresh every cycle — it relaxes when the foreign set shrinks, unlike
    // the deleted persisted ratchets. Clamped to budget/4 so a wild
    // measurement cannot starve the card (the maltose ratchet lesson).
    //
    // THE DECAY NOW REACHES ZERO. A LEARNED FLOOR used to clamp it, and it is
    // deleted — six iterations, six production failure modes, and by the last
    // one it had stopped being a learner at all. Two measurements retire it:
    //
    //  1. ITS INPUT IS NOT A QUANTITY OF BYTES. gpu.cpp fed it the AIMD
    //     squeeze, which is built only by squeeze_ + 128 MiB per failed
    //     commit, rate-limited to one attack per 250 ms. Its magnitude
    //     therefore measures how LONG a shortfall episode lasted, not how many
    //     bytes are missing — 5.5 s of any episode saturates it at the
    //     budget_/4 SHAPE constant. And its arming gate (a shortfall within
    //     the last tick) ANTI-CORRELATES with genuine refusals: maltose dev=5
    //     armed it 2305 times with ZERO refusals and carried the fleet's
    //     highest floor, while dev=1 armed it 15 times against 449 real
    //     refusals and carried the lowest.
    //
    //  2. ITS OUTPUT HAD DEGENERATED INTO A CONSTANT. floor_cap() was
    //     max(budget_ - phys_granted_hw_, 512 MiB), and phys_granted_hw_
    //     reaches budget_ in the first MINUTE of a boot: glucose 2026-08-29
    //     read `granted 31054MiB` of a 31058 MiB budget 57 s after carve, so
    //     `measured` was 4 MiB and the cap read exactly 512 MiB on every
    //     sample of the boot thereafter. Two hundred lines of stamps,
    //     streaks, quiescence gates, 10-minute halvings and a CAS high water
    //     were computing kOutOfArenaReserve. That is a guessed constant with
    //     scar tissue around it, and the no-guessed-constants rule rejects it.
    //
    // What is REAL and is NOT deleted: a permanent ~400-650 MiB per-boot
    // deficit per card, from this process's lazy first-use context growth
    // (cubins, cuDNN plans, per-thread cuBLAS scratch). The floor was a broken
    // instrument that happened to land near it. It is covered instead by the
    // driver-free rescue on the watchdog's fence branch (gpu.cpp), which is
    // sized from a shortfall the tick just MEASURED — see the comment there,
    // and re-source that call site in the same commit as any change here or
    // the process loses its only proactive give-back.
    void set_budget_squeeze(std::size_t bytes) noexcept {
        squeeze_.store(std::min(bytes, budget_ / 4), std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t budget_squeeze() const noexcept {
        return squeeze_.load(std::memory_order_relaxed);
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
    // THERE IS NO REFUSE HOOK. d4b73ac had one and it was a strict ratchet
    // with no return path. The category error: a GRANT at holding P proves
    // capacity >= P, hence deficit <= budget_ - P — an UPPER bound, which is
    // what a cap is. A REFUSAL at holding P proves capacity < P + gran_, hence
    // deficit > budget_ - P - gran_ — a LOWER bound. It fed the lower bound
    // into the upper-bound cap.
    //
    // Why that could only climb, algebraically. NOTE FOR THE READER: this
    // paragraph is a HISTORICAL derivation. squeeze_floor() and floor_cap()
    // named below no longer exist — the learned floor they belonged to is
    // deleted, and set_budget_squeeze() now clamps only at a flat
    // kDriverRescueBytes reserve. It is kept because it is the proof that a
    // refusal-fed cap can have no fixed point, and that argument must not be
    // rediscovered the hard way a fourth time. At the failing MemCreate the
    // ask has ALREADY been admitted by the ledger in Phase A:
    //     committed + in_flight + pool + stash + need_new <= budget_ - squeeze_
    // and set_budget_squeeze clamps squeeze_ >= squeeze_floor(). physical_bytes_
    // counts only what was actually created, so at the refusal
    //     budget_ - physical  >=  floor + U,   U = need_new - created_so_far
    // with U >= gran_ always (the granule that just failed). Storing physical as
    // the high water therefore RAISED floor_cap() = budget_ - hw by U on every
    // refusal; the watchdog copied the cap into the floor; the higher floor
    // lowered the ledger ceiling; the next refusal recorded a deeper deficit.
    // A running maximum with a strictly positive increment has no fixed point
    // below the budget_/4 clamp — and once floor F is enforced,
    // physical <= budget_ - F <= hw, so a GRANT can never re-raise hw either.
    // The floor's own action destroyed the only evidence that could tighten it.
    //
    // MEASURED, maltose 5.9 h: `granted` fell monotonically on every card —
    // dev=7 11222 -> 10436, dev=0 11360 -> 10686 — in steps of 2, 4, 18, 20,
    // 42 MiB, i.e. the distribution of U, not the ladder's 256 MiB release and
    // not the AIMD's 128 MiB step. The cap climbed 51-64 MiB/h, reaching the
    // budget_/4 clamp (the original 25%-confiscation catastrophe) in 32-54 h.
    // Against that, what the driver actually granted at its deepest fill:
    // dev=0 11360 of 11360, dev=1 11360 of 11360, dev=7 11222 of 11222,
    // glucose dev=0 31054 of 31058. TRUE PERMANENT DEFICIT 0-112 MiB. Every
    // one of those descents was the floor measuring its own shadow.
    //
    // A refusal is now recorded by the ladder's own log lines and nothing else.
    // It has no control authority anywhere.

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
    // capture_gate_enter/exit), an allocation that can be served entirely
    // from already-MAPPED space succeeds; one that would need a driver
    // commit fails with commit_oom immediately (no cuMem call is legal
    // during global-mode capture, on any thread).
    AllocResult alloc(std::size_t bytes, Band band) noexcept;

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
    // rungs, trim, yield_to_driver — all route through harvest_idle_locked_)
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
    [[nodiscard]] bool span_fenced(Span s) const noexcept;

    // ---- pins / exclusion set --------------------------------------------

    void pin(Span s, std::uint8_t bits) noexcept;
    void unpin(Span s, std::uint8_t bits) noexcept;

    // ---- capture gate (WORKING_PLAN 2.8.a) --------------------------------
    //
    // Process-wide across ALL VmmSpace instances: global-mode stream capture
    // outlaws potentially-unsafe driver calls on every thread of the
    // process, so while ANY device captures, NO device commits or trims.
    // Peers needing a commit wait on a bounded condvar; inside the capture
    // window itself alloc() fails cleanly rather than waiting (the capturing
    // thread must not block on itself).
    static void capture_gate_enter() noexcept;
    static void capture_gate_exit() noexcept;
    [[nodiscard]] static bool capture_gate_up() noexcept;

    // A CLAIM ON THE DRIVER. Constructing one asserts "this thread is about to
    // issue cuMem calls"; it FAILS (operator bool == false) if the capture gate
    // is up. WORKING_PLAN 2.8.a demands that NO cuMem call runs inside a capture
    // window, and a bare capture_gate_up() test only NARROWS that — the gate was
    // checked once per rung and the driver-call loops that followed were
    // unguarded.
    //
    // It cannot simply be pushed narrower on the trim rungs: harvest_idle_locked_
    // has already marked its granules unmapped and cleared their handles under
    // mu_, and unmapped->mapped is precisely the illegal transition set_gstate_
    // names as the classify race. So the claim is taken BEFORE the harvest and
    // held across the disposition.
    //
    // NON-BLOCKING BY DESIGN. capture_gate_enter() does NOT wait on live claims:
    // any such wait needs a timeout constant nobody has measured, and on expiry
    // it would log-and-proceed anyway — buying no guarantee in exchange for a
    // guessed constant. What this DOES buy is exposure dropping from "a whole
    // rung or a whole trim" to "one driver-call batch already in flight when the
    // gate rose", at zero wait cost.
    //
    // NEVER construct one while mu_ is held: the single lock order in this file
    // is g_capture_mu -> mu_.
    // NOW ALSO THE ABANDON FENCE (owner order, 2026-08-30: close the last
    // race). The claim additionally holds the space's drv_gate_ SHARED for the
    // batch; abandon() sets abandoned_ and then takes drv_gate_ EXCLUSIVE,
    // which waits out exactly the batches already in flight and no more. A new
    // claim taken after abandoned_ is set fails, so once abandon() returns,
    // ZERO further cuMem calls can be issued on the space — the "up to one
    // in-flight call per thread" residual is closed.
    //
    // THE ACCEPTED RISK, stated where it lives: abandon() now waits for
    // in-flight driver calls to return, and on a poisoned context a driver
    // call can in principle hang; the wait was previously refused for exactly
    // that reason and the owner ordered it closed with that trade-off on the
    // table. The exposure is bounded to calls already inside the driver at
    // abandon time — and a cuMem call that never returns means the driver is
    // dead and the process was lost regardless.
    //
    // LOCK ORDER: drv_gate_ (shared) -> g_capture_mu, and drv_gate_ -> mu_
    // inside the batches. Nothing takes drv_gate_ while holding either. The
    // gate is acquired BEFORE g_capture_mu so a claim blocked behind a pending
    // abandon does not hold g_capture_mu and stall capture enter/exit.
    class DriverClaim {
    public:
        explicit DriverClaim(VmmSpace& sp) noexcept : gate_(sp.drv_gate_) {
            if (sp.abandoned()) { gate_.unlock(); return; }
            std::lock_guard<std::mutex> lk(g_capture_mu);
            if (g_capture_gate.load(std::memory_order_acquire) != 0) {
                gate_.unlock();
                return;
            }
            g_cumem_active.fetch_add(1, std::memory_order_acq_rel);
            held_ = true;
        }
        ~DriverClaim() noexcept { release(); }
        DriverClaim(const DriverClaim&)            = delete;
        DriverClaim& operator=(const DriverClaim&) = delete;
        explicit operator bool() const noexcept { return held_; }
        void release() noexcept {
            if (!held_) return;
            held_ = false;
            g_cumem_active.fetch_sub(1, std::memory_order_acq_rel);
            gate_.unlock();
        }
    private:
        std::shared_lock<std::shared_mutex> gate_;
        bool held_ = false;
    };

    // ---- trim engine (WORKING_PLAN 2.6) -----------------------------------

    struct TrimReport {
        std::size_t pooled_released  = 0;   // bytes of POOLED handles cuMemRelease'd
        std::size_t granules_unmapped = 0;  // ref==0 idle granules decommitted
        std::size_t bytes_unmapped   = 0;
    };
    // Release physical memory back to the driver until it has
    // `driver_free_target` bytes free, given the caller's fresh
    // cudaMemGetInfo reading. POOLED handles first (free to give back), then
    // ref==0 unpinned granules — selection is harvest_idle_locked_'s, NOT an
    // LRU: lifetime-first (all of workspace before any of durable), then
    // gap-first + cold-tail-positional within a band (distance from the
    // frontier ASCENDING; gr.lru only tiebreaks equal offsets in different
    // chunks — dormant on a 1-chunk fleet), vacant spans last and stop-at-ask.
    // A freshly-idled frontier-tail granule therefore goes FIRST; age does
    // not protect it. min_retain: never trim below this many committed bytes
    // (the committed-demand high-water guard).
    // Driver calls run outside the mutex. No-op while the capture gate is up.
    TrimReport trim(std::size_t driver_free_now,
                    std::size_t driver_free_target,
                    std::size_t min_retain) noexcept;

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
        std::size_t budget_squeeze    = 0;   // live fence-reconciliation term
        std::size_t phys_granted_hw   = 0;   // most physical the driver has served
        std::int64_t last_shortfall_ms = 0;  // steady-clock ms of last driver attack
        std::size_t pool_held         = 0;   // POOLED (created, unmapped) handle bytes
        std::size_t in_flight         = 0;   // COMMITTING right now
        std::size_t stash             = 0;   // ALL callers' private trim stashes
        // Bytes a harvest or a trim has DEBITED from committed_bytes_ but not
        // yet handed to the driver — claimed under mu_, disposed of in an
        // unlocked loop that runs one cuMemUnmap per granule.
        //
        // EXPORTED BECAUSE THE ARENA'S MIRRORS SPEND AGAINST IT AND COULD NOT
        // SEE IT. servable_now() reads the member directly, being inside the
        // class; every arena-side sum structurally could not, because there was
        // no field. That was survivable while the largest transient hole was
        // one harvest's want_g — hundreds of MiB — and stopped being so when
        // the budget rung went span_atomic: Tier B can now claim a whole
        // vacated slot (4898 MiB, ~50 ms of unmap loop) in one go, during which
        // committed has already fallen and pool/stash have not yet risen.
        // plan_fill's refill-in-place test reads `held` short by that much,
        // decides a fresh carve is affordable, and turns a zero-copy refill
        // into carve -> refuse -> hard reap -> LRU evict.
        std::size_t harvest_inflight  = 0;
        // Driver-held physical, from the ONE place it can be true: +gran on
        // every successful MemCreate, -gran on every MemRelease. Includes
        // committed, pool, stash, mid-Phase-B and mid-trim victims — the
        // last two are representable in NO other Stats term (the maltose
        // "self-process growth" residual after stash joined the ledger).
        std::size_t physical          = 0;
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
        bool        va_alarm          = false;  // >= 80 percent of reservation consumed
    };
    [[nodiscard]] Stats stats() const noexcept;

    // TARGETED IDLE->DRIVER YIELD (the 2026-08-27 audit's verdict). The
    // old full emptyCache sweeps were the process's only converter of idle
    // arena granules into driver-free bytes — crude (they decommitted
    // EVERYTHING, causing the sweep<->remap driver-lock storms), but load-
    // bearing for every out-of-arena consumer: NVENC sessions, cuBLAS/cuDNN
    // internal cudaMallocs, first-use cubin loads, foreign processes.
    // Removing them without a replacement starves all of those (10 confirmed
    // HIGH findings). This is the bounded replacement: decommit ONLY enough
    // idle granules (pins/quarantine/refs excluded — harvest's rules; the
    // selection is lifetime-first + cold-tail-positional, NOT an LRU — see
    // trim()'s note) to
    // yield `bytes` back to the driver, on THIS device only. Ignores the
    // periodic trim's high-water retention by design — this is demand-driven
    // rescue, not housekeeping. Returns bytes actually yielded.
    std::size_t yield_to_driver(std::size_t bytes) noexcept;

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

    // The VA reservation windows (usually one; several when the reservation
    // assembled from disjoint chunks). Frozen after init, so callers may
    // cache them. For the ArenaTable's address routing.
    [[nodiscard]] std::vector<Span> va_windows() const;

    // Human-readable layout for /vram (granule commit-state runs, pool,
    // quarantine, counters). Bounded output.
    [[nodiscard]] std::vector<std::string> layout_lines() const;

private:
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
    long                gindex_(std::uintptr_t p) const noexcept;   // -1 if not ours

    // THE BAND OF AN ADDRESS, DERIVED — never stored. A per-granule tag would
    // need a writer at every transition, and a writer that is forgotten once
    // puts the tag permanently out of step with the address it describes; the
    // `large`/`large_id` fields removed from Granule are this file's own
    // record of what a state field with no reliable writer is worth. Two
    // comparisons against the chunk's own water marks cannot drift.
    //
    // nullopt = the address is in the UNASSIGNED gap (or not ours at all).
    [[nodiscard]] std::optional<Band> band_of_locked_(std::uintptr_t va) const noexcept;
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
    // Harvest up to `granules` idle (mapped, ref==0, unpinned, unquarantined,
    // per-granule) granules, COLDEST-PLACED FIRST: mark them unmapped and hand
    // back their (va, handle) pairs for the CALLER to cuMemUnmap outside mu_.
    // The in-alloc self-trim rung (2.5.d "trim own pool"), trim() and
    // yield_to_driver().
    //
    // [ex_lo, ex_hi) is a half-open VA range the scan SKIPS; pass 0,0 for no
    // exclusion. It exists for exactly one caller: alloc()'s budget rung,
    // which harvests while holding its OWN retry window pinned by
    // unwind_locked(keep_va=true). If the harvest takes those granules the
    // retry re-classifies them as unmapped, need_commit GROWS, and the stash
    // sized from the previous need_commit no longer covers it — the "refused
    // 76 MiB over, forever" shape, which the rung's since-deleted 256 MiB
    // pooled margin used to paper over. With the margin gone this exclusion is
    // the ONLY thing keeping need_commit stable across the retry: DO NOT
    // WEAKEN IT.
    //
    // WHY IT IS STILL NEEDED NOW THAT SELECTION IS POSITIONAL. The original
    // argument was about age: unwind_locked drops refs but deliberately does
    // NOT restamp gr.lru (only release_span does, at the "gr.lru =
    // ++lru_clock_" line), so the caller's own just-unwound granules carry the
    // OLDEST stamps on the card and a global oldest-first scan ate them first.
    // That mechanism is gone — the scan is ordered by distance from the band's
    // frontier now, and the caller's window, freshly taken from the band's
    // PACKED end, sorts near the back. The exclusion is therefore no longer the
    // difference between working and not on the common path, and that is
    // exactly why it must not be deleted as redundant: nothing places the
    // window, a partially-mapped mosaic can put it anywhere, and pass 2 takes
    // address-preferred. It costs one range test per granule to be certain.
    //
    // Measured on maltose 2026-08-28 (boot 21:14, 82,177 rung entries in
    // 124 min): "dev=4 budget self-trim: 177 granule(s) harvested for a 87 MiB
    // ask — 38 released, 11 stashed, 128 pooled" — an 87 MiB ask is 44 granules
    // of which only 11 needed commit, i.e. 33 were already mapped and
    // ref-dropped by the unwind. Excluding the window makes need_commit stable
    // across the retry, which makes need_new provably 0 whenever the stash
    // covered, which is what makes trim -> stash -> retry a ONE-round
    // operation.
    //
    // BAND-SCOPED (the doctrine, enforced on the reclaim side). Candidates come
    // from `band` only, so a transient commit can no longer fund itself out of
    // the backing under a vacated weight slot — which is the 2026-09-02
    // incident in one sentence. `cross_band` opens the ONE permitted exception;
    // see harvest_peer_locked_.
    //
    // ORDERED BY LOCALITY, THEN AGE. Global LRU alone took victims from the
    // MIDDLE of the working set, which is precisely what turns a contiguous
    // mapped run into confetti: the coldest granule on the card is as likely to
    // sit between two live spans as anywhere else, and unmapping it mints a
    // hole that only a later commit can fill. Distance from the band's own
    // frontier, ASCENDING, takes from the cold tail where removal creates the
    // least new fragmentation.
    //
    // WHICH END IS THE TAIL IS DERIVED, not asserted: va_take_locked_ gives
    // durable the LOW edge of the lowest fitting block and workspace the HIGH
    // edge of the highest, so each band packs against its own base and its
    // frontier runs away from the packed region. The cold tail is therefore the
    // region NEAREST the frontier, in both bands. Ordering by distance
    // DESCENDING — which is what shipped first — takes from the packed heart
    // instead, i.e. it does the exact opposite of what this ordering is for.
    //
    // gr.lru breaks ties, and on this fleet it almost never runs: dist is a byte
    // offset, so two candidates tie only across CHUNKS, and every host reports
    // "VA in 1 chunk(s)". Position alone decides in practice. That is the
    // intended trade (shrinking a band inward from its cold edge is the
    // minimal-fragmentation choice), not an accident — but it is NOT "age still
    // decides", and Stats::committed_idle is not an LRU set.
    //
    // VACANT SPANS LAST — CARD-WIDE, which is what `tiers` exists for. A
    // granule under a vacated weight slot is harvested only after every
    // granule backing nothing at all has been taken, and "every" means BOTH
    // bands': the rungs drain Tier A here, then Tier A across the peer
    // escape, and only then open either band's Tier B. One combined call per
    // band got that ordering wrong — the asking band's vacancies were
    // condemned while the peer held gigabytes of disposable idle (on a video
    // host that is a warm DiT slot dying for the sake of idle SDXL scratch,
    // the exact inversion of video-first). Taking 2 MiB out of a 4898 MiB
    // vacant slot returns 2 MiB and condemns 4898 MiB to a cold PCIe reload,
    // because it makes reclaim_span's all-or-nothing Pass 1 fail — the
    // zero-driver-call vacant-reclaim fast path becomes a coin flip.
    //
    // `span_atomic` DECIDES WHETHER TIER B MAY THEN OVERSHOOT `granules` TO TAKE
    // THAT SPAN WHOLE, and the answer is a property of the CALLER'S DISPOSITION,
    // not of the harvest:
    //
    //   true  — the surplus is RETAINED as reusable backing (the budget rung
    //           pools it). The vacancy dies either way once a single granule
    //           leaves, so harvesting all 4898 MiB instead of the 6 MiB asked
    //           turns a condemned slot into remap fuel that lets following asks
    //           skip the rung entirely. This is the case the whole-span rule was
    //           written for.
    //   false — the surplus is handed BACK TO THE DRIVER (MemRelease). Whole-span
    //           taking is then a pure driver-call amplifier: a 256 MiB fence
    //           deficit issues 2,449 MemUnmap + 2,449 MemRelease under the shared
    //           driver lock and buys ~4,898 MemCreate+MemMap later to re-fill,
    //           which is the amplification this design exists to remove. It also
    //           blows through trim()'s min_retain by a whole slot. Condemning the
    //           slot is unavoidable at this tier either way; paying 19x the
    //           driver calls for it is not.
    //
    // Do NOT set it from "how strict this caller feels". Set it from whether the
    // bytes past the ask stay ours.
    //
    // `tiers` scopes the call to one tier or both. The alloc() rungs pass
    // kTierA then kTierB in separate calls so the peer escape can be consulted
    // BETWEEN them (own-A -> peer-A -> own-B -> peer-B: vacancies genuinely
    // last, card-wide). trim() and yield_to_driver() pass kTierBoth: their
    // ordering is lifetime-first (disposable workspace before durable), and a
    // workspace vacancy — the one geometry kTierBoth could mis-order — does
    // not exist (only durable slots are ever idle_span'd).
    enum TierMask : std::uint8_t { kTierA = 1u, kTierB = 2u, kTierBoth = 3u };
    std::size_t harvest_idle_locked_(
        std::size_t granules, Band band,
        std::uintptr_t ex_lo, std::uintptr_t ex_hi, bool span_atomic,
        TierMask tiers,
        std::vector<std::pair<std::uintptr_t,
                              CUmemGenericAllocationHandle>>& out) noexcept;

    // THE ONE PERMITTED CROSSING, and it is counted. When a band's own idle is
    // exhausted, refusing an accepted job while gigabytes of idle granules sit
    // on the card would be worse than the doctrine's letter — that is the exact
    // failure the self-trim rung exists to prevent ("without this rung the
    // space refused a 1739 MiB ask while holding 24 GiB idle"), and confining
    // the escape to the driver-shortfall rung would reintroduce it on the
    // budget rung for the tiled-VAE decode this work exists to fix.
    //
    // What the crossing may take is narrow, and the narrowness is the point:
    // peer granules that back NOTHING (free-list backing), and peer VACANT
    // spans — never a live span's backing. So a transient can still never
    // take backing from under a resident model; it can only be handed
    // already-dead units.
    //
    // TIER A TAKES ARE PER-GRANULE, and saying otherwise ("never
    // granule-scattered") named a guarantee no guard here provides. What
    // bounds them is the same distance ordering the in-band harvest uses: they
    // come off the PEER's cold tail, ascending from its frontier, and they back
    // nothing at all. The whole-or-nothing rule is Tier B's, about vacancies —
    // and it binds the ATOMIC caller only: a span_atomic caller takes a fully
    // takeable vacancy whole or not at all, while a non-atomic caller (the
    // driver rung) legally stops at its ask, taking a vacancy IN PART. An
    // earlier version of this comment said "never a partial vacancy"; that is
    // the atomic case's rule, not the crossing's.
    //
    // `span_atomic` carries the caller's disposition through unchanged; see
    // harvest_idle_locked_. It is NOT a strictness knob. `tiers` likewise:
    // the rungs consult peer Tier A BEFORE their own Tier B, so a reclaimable
    // slot is never condemned while dead granules remain anywhere on the card.
    //
    // [ex_lo, ex_hi) is the caller's own pinned retry window, forwarded so the
    // crossing honours it too. It is provably dormant today — a kept span stays
    // in live_spans_, so its VA never reaches a free list, so
    // contract_band_locked_in_chunk_'s whole-granule-inside-a-free-block test
    // can never retreat a frontier across it, so band_of_locked_ still answers
    // the ASKING band and neither the peer's in_band nor its in_gap arm can
    // select it. That is three steps of reasoning standing between the "DO NOT
    // WEAKEN IT" contract above and a `0, 0` at the call site; forwarding the
    // range costs one range test per candidate and removes all three.
    std::size_t harvest_peer_locked_(
        std::size_t granules, Band asking,
        std::uintptr_t ex_lo, std::uintptr_t ex_hi, bool span_atomic,
        TierMask tiers,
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
    std::size_t  gran_   = 0;
    std::size_t  budget_ = 0;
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
    std::condition_variable   commit_cv_;   // waiters on COMMITTING granules / capture gate
    // Idle-wait channel, SEPARATE from commit_cv_ on purpose: release_span,
    // idle_span and lift_vacate_fence bump idle_epoch_ and notify idle_cv_
    // ONLY when a granule truly went ref-free or harvestable, so a waiter
    // cannot be burned down by commit/unwind notify traffic.
    //
    // NO WAITER EXISTS TODAY. The ladder's bounded idle-wait that consumed
    // this channel was deleted under owner ruling R1 (no waiting after
    // acceptance) in favour of reclaim_now; nothing calls wait/wait_for on
    // idle_cv_ and nothing reads idle_epoch_. The three notify sites are
    // no-ops with a constant cost, kept so a future waiter (if R1 is ever
    // relaxed) sees every lift. Both guarded by mu_.
    std::condition_variable   idle_cv_;
    std::uint64_t             idle_epoch_ = 0;
    // Total bytes currently held in ALL in-flight callers' private stashes.
    // A stash is call-local (invisible to peers by design — that is its
    // fairness guarantee), but the bytes are real driver memory already
    // subtracted from committed_bytes_ by the harvest, so every budget
    // check must count the AGGREGATE or two concurrent stash-holding
    // callers can push true driver-held past eff_budget (audit HIGH on
    // 2f5d3b5). Atomic: read without mu_ in the checks, adjusted at every
    // stash push/pop/drain.
    std::atomic<std::size_t>  stash_outstanding_{0};
    // Bytes whose physical handles were taken OUT of committed_bytes_ or pool_
    // under mu_ but whose cuMemUnmap/cuMemRelease has not run yet: THE DRIVER
    // STILL HOLDS THEM. harvest_idle_locked_, both trim passes and raid_pool all
    // move the ledger under the lock and drive the driver outside it, and for
    // that window a peer's budget check saw bytes as free that nobody had given
    // back. The peer passes admission, its cuMemCreate fails, it takes the
    // driver rung and the AIMD raises the squeeze by 128 MiB — that squeeze
    // giveaway is the measurable harm.
    //
    // DECREMENTED PER VICTIM, AT THE MOMENT OF DISPOSITION — never in a batch
    // after the loop. A batch decrement DOUBLE-COUNTS every victim that lands in
    // the stash or the pool, because stash_put/pool_.push_back bump counters
    // that are already terms in the admission sum; the over-count then peaks at
    // victims.size()*gran_ exactly when true in-flight is zero. At the victim
    // counts this file's own comments record (644 stashed; 177 granules) that
    // would be 0.35-1.29 GiB of phantom charge visible to every peer for the
    // 16-45 ms the unmap loop runs — tipping peers into budget_short and paying
    // a full harvest each, which is the driver-call storm 098f5c8/e0e9ae1 exist
    // to kill.
    //
    // NOT physical_bytes_ instead: that misses a peer's not-yet-created Phase-B
    // granules (which in_flight_bytes_ covers), and physical + in_flight
    // double-counts every Phase-B granule already created — reintroducing the
    // same phantom magnitude. The per-victim counter is the only exact form.
    //
    // Atomic: read WITHOUT mu_ in the admission check, exactly like
    // stash_outstanding_. Zeroed by abandon(), which writes the tables off.
    std::atomic<std::size_t>  harvest_inflight_{0};
    // See Stats::physical. Adjusted ONLY beside the driver calls themselves.
    std::atomic<std::size_t>  physical_bytes_{0};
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
    enum class DrvCall : int { none = 0, create = 1, map = 2, set_access = 3 };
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
    std::atomic<std::size_t> squeeze_{0};   // fence reconciliation (2.2.e)
    std::atomic<std::int64_t> last_attack_ms_{0};      // AIMD attack rate limit (per device)
    // Yield-raise limiter, SEPARATE from last_attack_ms_ (r-w1 SQ-1/SQ-3):
    // the watchdog's standing-reserve floor arms on last_attack_ms_ (a real
    // MemCreate shortfall); a yield-driven squeeze raise must be paced but
    // must NOT masquerade as an attack, or every yield arms the flat
    // reserve on cards that never refused a MemCreate.
    std::atomic<std::int64_t> last_yield_ms_{0};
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

    static std::atomic<int>  g_capture_gate;      // process-wide depth
    static std::atomic<int>  g_cumem_active;      // live DriverClaims, process-wide
                                                  // (observability; nothing waits on it)
    static std::mutex        g_capture_mu;        // pairs with commit_cv_ waits
    static std::condition_variable g_capture_cv;
};

}  // namespace fb
