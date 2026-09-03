// vmm_space.hpp — one device's virtual address space, VMM-backed.
//
// WORKING_PLAN.txt sections 2.1-2.6. This is the core the banded arena is
// rewritten onto: a large VA reservation whose PHYSICAL backing is committed
// on demand as driver granules and released back to the driver under fence
// pressure. The properties the old design predicted (and mispredicted, in
// four prod incident classes) become structural here:
//
//   - An allocation that fits the physical budget CANNOT fail on contiguity:
//     VA is reserved at 4x physical, so a contiguous VA run for any single
//     ask always exists while the 80 percent alarm is quiet, and ANY free
//     physical granule can back it. Incident class 1 (367 MiB refused beside
//     3 GiB of shattered free) has no mechanism.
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
// in Arena, which calls down: alloc()/release_span() (the latter at event-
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
#include <vector>

namespace fb {

// Idle-wait meter hook (see vmm_space.cpp): the daemon wires this to
// foxburrow::add_stage_vram_wait_ms at startup so commit-ladder sleeps
// accrue to the calling lane's active stage. Standalone tools leave it null.
void set_idle_wait_notify(void (*fn)(std::int64_t ms)) noexcept;

// R1 (owner ruling 2026-08-31): the alloc ladder must never sleep waiting
// for another lane to free memory. When starved it calls this hook to make
// memory free NOW: evict unpinned residency above the arena (market-priced,
// cheapest heat first). Returns bytes freed. Called with NO vmm lock held,
// never under capture, never re-entrantly (thread-local guard at the caller).
void set_reclaim_hook(std::size_t (*fn)(int device, std::size_t need)) noexcept;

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
    enum class Fail : std::uint8_t { ok, commit_oom, poisoned, va_exhausted, refused };

    // Placement bias inside the reservation (WORKING_PLAN 2.3.b). A bias,
    // never a fence: persistent spans (slots, rings, pools, job-lived) grow
    // from low addresses, transient churn from high, so weeks of churn do
    // not checkerboard committed granules around long-lived spans.
    enum class End : std::uint8_t { low, high };

    // Physical backing shape (2.1.c). PerGranule = one handle per MINIMUM
    // granule; unmap alignment is correct by construction, so any granule of
    // the span can be decommitted independently — the TRANSIENT backing.
    // Large = RECOMMENDED-multiple handles up to whole-span; fewer, larger
    // driver mappings for bandwidth-bound weight reads — the SLOT and RING
    // backing, whose eviction unit is the whole span anyway.
    // BOTH VALUES BEHAVE IDENTICALLY TODAY. `large` is accepted and served
    // per-granule; there is no large-handle path and no granule is ever tagged
    // as belonging to one. Kept as a caller-side intent marker only. Do not
    // write code that assumes `large` changes the mapping strategy — it does
    // not, and the flags that used to imply it were dead and are gone.
    enum class Backing : std::uint8_t { per_granule, large };

    // Trim/eviction exclusion flags (2.6.c). A granule with any pin bit set
    // is never trimmed and never remapped, whatever its refcount.
    enum PinBits : std::uint8_t {
        kPinCapture = 1u << 0,   // between markCaptureBegin/End, or graph static
        kPinPool    = 1u << 1,   // MemPool-tagged span (replayed graphs read it)
        kPinSpan    = 1u << 2,   // slot/ring persistent span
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
    AllocResult alloc(std::size_t bytes, End end, Backing backing) noexcept;

    // Return a span's bytes to the VA free list and drop each overlapped
    // granule's refcount. CALLED AT EVENT-SETTLE TIME by the arena's parked-
    // free machinery — never at DataPtr death — so a granule can never be
    // unmapped under an in-flight copy (WORKING_PLAN 2.4.b). ref==0 granules
    // stay MAPPED on the committed-idle LRU (lazy decommit, 2.4.c); only
    // trim/empty_cache/span eviction unmap.
    // Returns false for an address this space does not own.
    bool release_span(Span s) noexcept;
    // Vacancy (reap survival): drop a span's granule refs to IDLE without
    // giving back its VA. Granules stay mapped (lazy decommit) and become
    // harvest/trim fodder; the span stays in live_spans_ so nothing can
    // overlay the VA and a later release_span still reconciles (its refs>0
    // guard makes the refs loop a no-op on an idled span).
    bool idle_span(Span s) noexcept;
    // Re-take an idled span with ZERO driver calls. false ⇒ some granule is
    // no longer GState::mapped (harvest/trim took it, or mid-drain); the
    // caller must release_span and re-carve. Two-pass: verify, then re-ref.
    bool reclaim_span(Span s) noexcept;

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
    // ref==0 unpinned granules in LRU order. min_retain: never trim below
    // this many committed bytes (the committed-demand high-water guard).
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
    void quarantine(Span s) noexcept;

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
        std::size_t va_largest_free   = 0;
        std::size_t committed         = 0;   // MAPPED granule bytes
        std::size_t committed_idle    = 0;   // MAPPED, ref==0 (lazy-decommit LRU)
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
    // LRU idle granules (pins/quarantine/refs excluded — harvest's rules) to
    // yield `bytes` back to the driver, on THIS device only. Ignores the
    // periodic trim's high-water retention by design — this is demand-driven
    // rescue, not housekeeping. Returns bytes actually yielded.
    std::size_t yield_to_driver(std::size_t bytes) noexcept;

    // resetPeakStats support: collapse the high-water marks to current.
    void reset_peaks() noexcept;

    // The number a single new allocation can actually get right now without
    // eviction: min(largest free VA run, committed-idle + pool + uncommitted
    // budget headroom). This is what max_contiguous_bytes() reports upward —
    // NEVER the raw VA run (WORKING_PLAN section 4).
    [[nodiscard]] std::size_t servable_now() const noexcept;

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
    std::optional<Span> va_take_locked_(std::size_t bytes, End end) noexcept;
    void                va_give_locked_(Span s) noexcept;
    long                gindex_(std::uintptr_t p) const noexcept;   // -1 if not ours
    // Harvest up to `granules` of the OLDEST idle (mapped, ref==0, unpinned,
    // unquarantined, per-granule) granules: mark them unmapped and hand back
    // their (va, handle) pairs for the CALLER to cuMemUnmap outside mu_.
    // The in-alloc self-trim rung (2.5.d "trim own pool") and nothing else.
    //
    // [ex_lo, ex_hi) is a half-open VA range the scan SKIPS; pass 0,0 for no
    // exclusion. It exists for exactly one caller: alloc()'s budget rung,
    // which harvests while holding its OWN retry window pinned by
    // unwind_locked(keep_va=true). unwind_locked drops refs but deliberately
    // does NOT restamp gr.lru (only release_span does, at the "gr.lru =
    // ++lru_clock_" line), so the caller's own just-unwound span granules
    // carry the OLDEST stamps on the card and this oldest-first scan
    // cannibalises them first. The retry then re-classifies them as unmapped,
    // need_commit GROWS, and the stash sized from the previous need_commit no
    // longer covers it — the "refused 76 MiB over, forever" shape, which the
    // rung's since-deleted 256 MiB pooled margin used to paper over. With the
    // margin gone this exclusion is the ONLY thing keeping need_commit stable
    // across the retry: do not weaken it. Measured on maltose
    // 2026-08-28 (boot 21:14, 82,177 rung entries in 124 min): "dev=4 budget
    // self-trim: 177 granule(s) harvested for a 87 MiB ask — 38 released, 11
    // stashed, 128 pooled" — an 87 MiB ask is 44 granules of which only 11
    // needed commit, i.e. 33 were already mapped, ref-dropped by the unwind,
    // and squarely in the harvest's oldest-first head. Excluding the window
    // makes need_commit stable across the retry, which makes need_new
    // provably 0 whenever the stash covered, which is what makes trim ->
    // stash -> retry a ONE-round operation.
    std::size_t harvest_idle_locked_(
        std::size_t granules,
        std::uintptr_t ex_lo, std::uintptr_t ex_hi,
        std::vector<std::pair<std::uintptr_t,
                              CUmemGenericAllocationHandle>>& out) noexcept;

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
    // Idle-wait channel, SEPARATE from commit_cv_ on purpose: release_span
    // bumps idle_epoch_ and notifies idle_cv_ ONLY when a granule truly went
    // ref-free, so the ladder's bounded idle-wait cannot be burned down by
    // commit/unwind notify traffic, and commit_cv_'s peer-nappers are not
    // herd-woken by every span free. Both guarded by mu_.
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
    std::map<std::uintptr_t, FreeBlock>          free_by_addr_;
    static constexpr int                         kBuckets = 8;
    std::vector<std::map<std::uintptr_t, std::size_t>> buckets_;   // size-class -> addr -> bytes

    // Live spans, by base — release_span/owns resolve exact extents here.
    std::map<std::uintptr_t, std::size_t>        live_spans_;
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
    std::size_t   quarantined_bytes_ = 0;
    std::uint64_t lru_clock_ = 0;
    std::atomic<std::uint64_t> va_calls_{0};
    // See Stats' reuse census. Relaxed atomics: never read to make a decision,
    // only to be printed, so no ordering is required anywhere.
    std::atomic<std::uint64_t> allocs_{0};
    std::atomic<std::uint64_t> allocs_zero_call_{0};
    std::atomic<std::uint64_t> rung_entries_{0};

    static std::atomic<int>  g_capture_gate;      // process-wide depth
    static std::atomic<int>  g_cumem_active;      // live DriverClaims, process-wide
                                                  // (observability; nothing waits on it)
    static std::mutex        g_capture_mu;        // pairs with commit_cv_ waits
    static std::condition_variable g_capture_cv;
};

}  // namespace fb
