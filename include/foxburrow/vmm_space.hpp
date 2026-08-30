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
#include <optional>
#include <string>
#include <vector>

namespace fb {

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
    void set_budget_squeeze(std::size_t bytes) noexcept {
        squeeze_.store(std::min(std::max(bytes, squeeze_floor()),
                                budget_ / 4),
                       std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t budget_squeeze() const noexcept {
        return squeeze_.load(std::memory_order_relaxed);
    }

    // LEARNED SQUEEZE FLOOR. The fast-decay squeeze above models foreign
    // pressure as transient, but some of what MemCreate failures measure is
    // permanent — chiefly this process's own lazy first-use context growth
    // (cubins, cuDNN plans, per-thread cuBLAS scratch), which never returns.
    // With no floor the watchdog's halving forgets the wall within seconds,
    // the ledger re-inflates to the full budget, and the card re-probes the
    // driver wall forever (2049 shortfall occurrences in one glucose boot;
    // on 12 GiB maltose cards the probe lands with idle==0 and KILLS the
    // stage). Each shortfall attack stamps its post-attack squeeze here;
    // set_budget_squeeze() clamps decay at the floor, and the floor itself
    // halves per 10 minutes since its last raise (lazily, no timer), so a
    // genuinely transient foreign consumer still releases the capacity.
    // Driven ONLY by real MemCreate failures — never NVML (telemetry-only).
    // GRANTED-PHYSICAL CEILING — the only MEASURED bound on this floor.
    //
    // The floor's INPUT is the AIMD squeeze (gpu.cpp passes cur =
    // st.budget_squeeze), and that squeeze is produced solely by
    // squeeze_ + 128 MiB per failed commit, at most one attack per 250 ms. So
    // its magnitude counts how LONG a shortfall episode lasted, not how many
    // bytes are missing: 2840/128 = 22 attacks, i.e. 5.5 s of any episode
    // saturates it at the budget_/4 SHAPE constant. Nothing in the old
    // arithmetic bounded the floor by anything the card had measured.
    //
    // Measured, maltose boot 2026-08-28 23:33 -> 08-29 15:32: the floor rose
    // 96-110 times and fell 50-60 times per card (the 10-minute halving DOES
    // fire — the raise simply has ~2x its frequency and ~216x its authority:
    // 512 MiB/s up against 2.4 MiB/s down), ending at 2805-2840 MiB on seven
    // of nine cards, exactly budget/4. Against that, what the driver had
    // actually demonstrated over the same boot:
    //     dev=0  granted 11358 MiB of budget 11360  (deficit 2 MiB, floor 2840)
    //     dev=4  granted 11346 MiB of budget 11346  (deficit 0 MiB, floor 2836)
    //     dev=7  granted 11110 MiB of budget 11222  (deficit 112 MiB, floor 2805)
    // and the deepest deficit at a GENUINE refusal was 408-512 MiB. The floor
    // was confiscating 5.5x to 1400x the real wall, and by 13:46 dev=7 was
    // refusing 256-512 MiB asks with 2043 MiB driver-free — the floor had
    // begun manufacturing the very refusals it exists to prevent.
    //
    // cuMemCreate SUCCEEDING while this space holds P bytes is the driver
    // stating it will serve P. budget_ - P is therefore a PROVEN upper bound
    // on the permanent deficit, per device, with no constant in it. Applied on
    // write AND on read, so a ceiling that tightens takes the floor with it at
    // once rather than waiting out a 10-minute halving.
    void raise_squeeze_floor(std::size_t to) noexcept {
        const std::size_t v = std::min(std::min(to, budget_ / 4), floor_cap());
        // '<', not '<=': when squeeze is pinned at the budget_/4 cap every
        // attack arrives with v exactly equal to the floor, and an
        // early-return on equality would freeze the stamp — the floor would
        // decay away after 10 quiet-stamp minutes while shortfalls were
        // still firing, reopening a slow sawtooth of the very wall re-probe
        // this floor exists to stop. Equality must RE-STAMP.
        if (v < squeeze_floor()) return;
        // Stamp before value: a reader between the two stores then sees
        // old-floor/new-stamp (floor briefly held a touch high — harmless)
        // instead of new-floor/old-stamp (floor spuriously over-decayed).
        squeeze_floor_stamp_ms_.store(steady_ms_(), std::memory_order_relaxed);
        squeeze_floor_.store(v, std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t squeeze_floor() const noexcept {
        const std::size_t cap = floor_cap();
        const std::size_t f = squeeze_floor_.load(std::memory_order_relaxed);
        if (!f) return 0;
        const auto age = steady_ms_() -
                         squeeze_floor_stamp_ms_.load(std::memory_order_relaxed);
        const auto halvings = age / (10 * 60 * 1000);
        return std::min(halvings >= 63 ? std::size_t(0) : f >> halvings, cap);
    }

    // The MEASURED deficit: budget bytes the driver has demonstrated it will
    // NOT hand this space. Returns budget_/4 until there is evidence, so boot
    // behaviour is unchanged. Note this only BINDS once the high water exceeds
    // 0.75 * budget_ — that threshold is not chosen, it is simply where this
    // bound crosses the clamp that was already there.
    [[nodiscard]] std::size_t floor_cap() const noexcept {
        const std::size_t hw = phys_granted_hw_.load(std::memory_order_relaxed);
        if (hw == 0) return budget_ / 4;              // no evidence yet
        const std::size_t measured = budget_ > hw ? budget_ - hw : 0;
        // NEVER BELOW THE OUT-OF-ARENA RESERVE.
        //
        // `budget_ - granted` bounds what the driver will serve THIS SPACE.
        // It says nothing about the other consumers inside the same process —
        // cuBLAS/cuDNN workspaces, NVENC sessions, cubin loads — which
        // allocate through the driver directly and are invisible to this
        // ledger. The floor was inadvertently reserving room for them, and
        // capping it purely on arena evidence starved them: within twenty
        // minutes of the first deploy glucose drove granted to 30,714 of a
        // 31,058 MiB budget, the cap collapsed to 344 MiB, committed reached
        // 30,330 MiB and driver-free hit 1 MiB, and cuBLAS's INTERNAL
        // cudaMalloc failed -- CUBLAS_STATUS_INTERNAL_ERROR twice, recovered
        // only by falling back to the unfused path. Zero such errors in the
        // preceding boot.
        //
        // kDriverRescueBytes (cuda_arena.hpp) is this process's already-
        // measured figure for that class: "NVENC session class ~512 MiB --
        // the encoder valve's measured threshold; cuBLAS/cuDNN workspace
        // class sits below it". Restated here rather than included because
        // cuda_arena.hpp includes THIS header, not the other way round; if
        // that figure is ever re-measured, both must move together.
        constexpr std::size_t kOutOfArenaReserve = 512ull << 20;
        return std::max(measured, kOutOfArenaReserve);
    }

    // Phase-B commit loop: no lock held, no driver call added.
    // GRANT — cuMemCreate returned CUDA_SUCCESS, so the driver has served us
    // physical_bytes_. A benign race between two committing threads can only
    // store the LOWER of two readings, i.e. leave the cap looser than ideal;
    // it can never fabricate a tighter one.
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
    // Why that could only climb, algebraically. At the failing MemCreate the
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
        std::size_t va_live_peak      = 0;   // high-water of va_live
        std::size_t committed_peak    = 0;   // high-water of committed
        std::size_t budget_squeeze    = 0;   // live fence-reconciliation term
        std::size_t squeeze_floor     = 0;   // learned permanent-shortfall floor
        std::size_t floor_cap         = 0;   // budget - granted-physical high water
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
        std::uint64_t interior_takes   = 0;  // ... where the interior pass found the run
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
    enum class GState : std::uint8_t { unmapped, committing, mapped };
    struct Granule {
        GState        state = GState::unmapped;
        std::uint32_t refs  = 0;
        std::uint8_t  pins  = 0;
        bool          quarantined = false;
        bool          large = false;      // part of a large-handle mapping
        std::uint32_t large_id = 0;       // which large mapping (index+1), 0=none
        std::uint64_t lru   = 0;          // stamp when refs hit 0
        CUmemGenericAllocationHandle handle{};   // valid when mapped && !large
    };
    struct LargeMap {              // one large-handle mapping (slot/ring span)
        std::uintptr_t base  = 0;
        std::size_t    bytes = 0;
        CUmemGenericAllocationHandle handle{};
        bool           live  = false;
    };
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
    // longer covers it — the "refused 76 MiB over, forever" shape, papered
    // over today by the rung's 256 MiB pooled margin. Measured on maltose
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

    int          device_ = -1;
    std::size_t  gran_   = 0;
    std::size_t  budget_ = 0;
    std::atomic<bool> inited_{false};
    std::atomic<bool> abandoned_{false};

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
    // See Stats::physical. Adjusted ONLY beside the driver calls themselves.
    std::atomic<std::size_t>  physical_bytes_{0};
    // High water of physical_bytes_ across cuMemCreate GRANTS, reset to the
    // instantaneous holding by every cuMemCreate REFUSAL. See floor_cap().
    // One word per device; nothing accumulates and nothing is timed.
    std::atomic<std::size_t>  phys_granted_hw_{0};

    std::vector<Chunk>        chunks_;
    std::size_t               va_reserved_ = 0;
    // Flat granule table across chunks (chunk-major). granule_base_[i] is the
    // table index of chunks_[i]'s first granule.
    std::vector<Granule>      granules_;
    std::vector<std::size_t>  granule_base_;
    std::vector<LargeMap>     large_maps_;

    // VA free list: address-ordered, coalescing, with an 8-bucket size index
    // in front (the measured run200 rationale).
    std::map<std::uintptr_t, FreeBlock>          free_by_addr_;
    static constexpr int                         kBuckets = 8;
    std::vector<std::map<std::uintptr_t, std::size_t>> buckets_;   // size-class -> addr -> bytes

    // Live spans, by base — release_span/owns resolve exact extents here.
    std::map<std::uintptr_t, std::size_t>        live_spans_;

    // Physical handle pool: POOLED (created, unmapped) per-granule handles.
    std::deque<CUmemGenericAllocationHandle>     pool_;

    // Ledger + counters.
    std::size_t   committed_bytes_ = 0;   // MAPPED
    std::size_t   in_flight_bytes_ = 0;   // COMMITTING
    std::size_t   va_live_bytes_   = 0;
    std::size_t   va_live_peak_    = 0;
    std::size_t   committed_peak_  = 0;
    std::atomic<std::size_t> squeeze_{0};   // fence reconciliation (2.2.e)
    std::atomic<std::size_t> squeeze_floor_{0};        // learned permanent shortfall
    std::atomic<std::int64_t> squeeze_floor_stamp_ms_{0};  // last raise (steady ms)
    std::atomic<std::int64_t> last_attack_ms_{0};      // AIMD attack rate limit (per device)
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
    std::atomic<std::uint64_t> interior_takes_{0};
    std::atomic<std::uint64_t> rung_entries_{0};

    static std::atomic<int>  g_capture_gate;      // process-wide depth
    static std::mutex        g_capture_mu;        // pairs with commit_cv_ waits
    static std::condition_variable g_capture_cv;
};

}  // namespace fb
