// vmm_space.cpp — see the header and WORKING_PLAN.txt sections 2.1-2.6.
//
// THE ONE HARD RULE, stated once and enforced everywhere: no cuMem call of
// any kind executes while mu_ is held, and no event wait of any kind happens
// in this file at all. Every driver interaction is two-phase — plan under
// the lock, drive unlocked, publish under the lock — with a condvar for
// peers that need a granule mid-commit. The 60-117 s denoise serialization
// and the 8-of-9-cards settle wedge both lived in violations of exactly
// this rule in the old design.

#include "foxburrow/vmm_space.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cassert>
#include <thread>
#include <stdexcept>

namespace fb {

// IDLE-WAIT METER HOOK, same idiom as the arena's g_settle_notify: vmm_space
// must stay torch-free (vmm_check links it without stage.cpp), so the daemon
// wires foxburrow::add_stage_vram_wait_ms in at startup and standalone tools
// leave it null. Called with mu_ RELEASED.
static void (*g_idle_wait_notify)(std::int64_t) = nullptr;
void set_idle_wait_notify(void (*fn)(std::int64_t)) noexcept {
    g_idle_wait_notify = fn;
}
// Out-of-file feeder (the arena's pending-free event waits). Same hook, same
// meter; a no-op in standalone tools where nothing wired it.
void notify_idle_wait(std::int64_t ms) noexcept {
    if (g_idle_wait_notify != nullptr && ms > 0) g_idle_wait_notify(ms);
}

// R1 immediate-reclamation hook (see the header): daemon wires this to
// gpu.cpp's market-priced eviction; standalone tools leave it null and the
// ladder then exits typed instead of reclaiming.
static std::size_t (*g_reclaim_hook)(int, std::size_t) = nullptr;
void set_reclaim_hook(std::size_t (*fn)(int, std::size_t)) noexcept {
    g_reclaim_hook = fn;
}
static thread_local bool t_in_reclaim = false;

// Round-6 fence-sweep hook (see the header): lifts the vacate fences whose
// events have fired so the rung terminals' fence census is current BEFORE
// they decide whether evicting a resident could serve the ask at all.
static void (*g_fence_sweep_hook)(int) = nullptr;
void set_fence_sweep_hook(void (*fn)(int)) noexcept {
    g_fence_sweep_hook = fn;
}

std::atomic<int>        VmmSpace::g_capture_gate{0};
std::atomic<int>        VmmSpace::g_cumem_active{0};
std::mutex              VmmSpace::g_capture_mu;
std::condition_variable VmmSpace::g_capture_cv;

namespace {
// The thread that raised the capture gate: an allocation needing a commit on
// THIS thread must fail cleanly (it cannot wait for itself to end capture);
// any other thread waits, bounded.
std::atomic<std::thread::id> g_capture_owner{};

constexpr std::size_t kAlignVmm = 512;   // matches the arena's kAlign
constexpr std::size_t kCaptureWaitMs = 5000;

std::size_t align_up_(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

int bucket_for_(std::size_t bytes) noexcept {
    if (bytes < (std::size_t(64) << 10)) return 0;
    if (bytes < (std::size_t(1) << 20))  return 1;
    if (bytes < (std::size_t(16) << 20)) return 2;
    if (bytes < (std::size_t(64) << 20)) return 3;
    if (bytes < (std::size_t(256) << 20)) return 4;
    if (bytes < (std::size_t(1) << 30))  return 5;
    if (bytes < (std::size_t(4) << 30))  return 6;
    return 7;
}
}  // namespace

// ---------------------------------------------------------------------------
// lifecycle
// ---------------------------------------------------------------------------

VmmSpace::InitReport VmmSpace::init(int device, std::size_t physical_budget,
                                    unsigned va_multiple) {
    InitReport rep;
    const auto& a = vmm::api();
    if (!a.ok) { rep.error = "VMM API unavailable: " + a.why; return rep; }
    gran_ = vmm::granularity(device);
    if (gran_ == 0) { rep.error = "granularity query failed"; return rep; }
    device_ = device;
    budget_ = physical_budget & ~(gran_ - 1);
    bands_[0].buckets.assign(kBuckets, {});
    bands_[1].buckets.assign(kBuckets, {});

    // Reserve VA: try one va_multiple x budget reservation; on failure,
    // assemble from halving chunks until either the target is covered or a
    // chunk would drop below 1x budget (WORKING_PLAN 2.1.a).
    std::size_t want = align_up_(budget_ * va_multiple, gran_);
    std::size_t chunk = want;
    while (va_reserved_ < want && chunk >= budget_) {
        CUdeviceptr p = 0;
        va_calls_.fetch_add(1, std::memory_order_relaxed);
        if (a.MemAddressReserve(&p, chunk, gran_, 0, 0) == CUDA_SUCCESS) {
            // FRONTIERS COLLAPSED: dur_hw at the base, ws_lw at the end, so
            // the whole chunk starts UNASSIGNED and neither band has claimed a
            // byte. The chunk deliberately does NOT go onto a free list here —
            // there is no "the" free list any more, and pre-assigning the
            // reservation to a band would be exactly the fixed carve the
            // no-reservations rule forbids. The first ask of each band claims
            // what it needs and no more.
            chunks_.push_back({static_cast<std::uintptr_t>(p), chunk,
                               static_cast<std::uintptr_t>(p),
                               static_cast<std::uintptr_t>(p) + chunk});
            granule_base_.push_back(granules_.size());
            granules_.resize(granules_.size() + chunk / gran_);
            // stats() is noexcept and merges fenced covers into this scratch
            // under mu_; an emplace_back that had to grow there would turn a
            // host bad_alloc into std::terminate. Sized here, at init, for
            // more fenced guards than a card ever holds at once, so the
            // steady-state merge never allocates. Idempotent per chunk.
            fence_cov_scratch_.reserve(256);
            va_reserved_ += chunk;
        } else {
            chunk = align_up_(chunk / 2, gran_);
        }
    }
    if (va_reserved_ < budget_) {
        rep.error = "VA reservation failed: got " +
                    std::to_string(va_reserved_ >> 20) + " MiB of budget " +
                    std::to_string(budget_ >> 20) + " MiB";
        return rep;
    }
    inited_.store(true, std::memory_order_release);
    rep.ok          = true;
    rep.granularity = gran_;
    rep.va_reserved = va_reserved_;
    rep.chunks      = chunks_.size();
    spdlog::info("[vmm] dev={} reserved {} MiB VA in {} chunk(s), granule {} KiB, "
                 "physical budget {} MiB",
                 device_, va_reserved_ >> 20, chunks_.size(), gran_ >> 10,
                 budget_ >> 20);
    return rep;
}

// ---------------------------------------------------------------------------
// VA free list (mu_ held)
// ---------------------------------------------------------------------------

std::optional<VmmSpace::Band>
VmmSpace::band_of_locked_(std::uintptr_t va) const noexcept {
    for (const auto& c : chunks_) {
        if (va < c.base || va >= c.base + c.bytes) continue;
        if (va < c.dur_hw) return Band::durable;
        if (va >= c.ws_lw) return Band::workspace;
        return std::nullopt;          // the unassigned gap
    }
    return std::nullopt;              // not ours
}

bool VmmSpace::extend_band_locked_(Band band, std::size_t bytes) noexcept {
    // Claim a granule-aligned run adjacent to the band's own frontier. The
    // frontier is the ONLY place a band may grow, which is what keeps the two
    // territories contiguous and therefore keeps band_of_locked_ a pair of
    // comparisons instead of a set membership test.
    //
    // Sized from the SHORTFALL, not from the ask, and not from a percentage, a
    // high-water or a guess: arena-no-fixed-no-reserve applies to a frontier
    // exactly as it applies to a carve.
    //
    // THE SHORTFALL, NOT THE ASK, and the difference is a refusal. The run this
    // claim actually produces is `frontier-adjacent free block + claimed`,
    // because va_give_locked_ coalesces the claim with the block that ends at
    // dur_hw (starts at ws_lw). band_largest_va_locked_ models exactly that and
    // advertises it through servable_now. Demanding the whole ask from the gap
    // alone therefore refused asks the advertiser had promised — a 120 MiB ask
    // against a 50 MiB gap and a 100 MiB adjacent block bailed out with 150 MiB
    // claimable — and the refusal is Fail::va_exhausted, which the allocator
    // turns into a plain c10::Error rather than an OutOfMemoryError, so no
    // ladder and no runner retry absorbs it: the job dies. It also over-claimed
    // territory by the size of the adjacent block on EVERY extension, draining
    // the unassigned gap faster than demand, which made the bail-out more
    // frequent the longer the process ran.
    if (bytes == 0) return false;

    // PER CHUNK, AND CONTRACTION IS TARGETED AT THE SAME CHUNK. Contracting
    // globally and claiming per-chunk can strand territory: on a multi-chunk
    // reservation the peer might give 3 granules from chunk 0 and 5 from
    // chunk 1, satisfying `want` in total while leaving no single chunk able
    // to serve a contiguous run — the bytes leave the peer's free list, land
    // in the gap, and the ask still fails. Dormant while every host reports
    // "VA in 1 chunk(s)", but init() assembles from halving chunks whenever a
    // single reservation fails, so a memory-pressured boot arms it.
    for (std::size_t ci = 0; ci < chunks_.size(); ++ci) {
        Chunk& c = chunks_[ci];
        // What the claim will coalesce with. Read BEFORE any contraction below
        // — contraction only touches the PEER's free list and the peer's
        // frontier, so this stays valid either way, but reading it first keeps
        // that independence obvious.
        const std::size_t adj = band_frontier_free_locked_(band, c);
        // At least one granule: if adj already covered the ask, va_take_locked_'s
        // pass 2 would have taken that block and never reached here. The clamp
        // exists so `want` can never be 0 and the loop always makes progress.
        const std::size_t want =
            align_up_(bytes > adj ? bytes - adj : gran_, gran_);
        std::size_t gap = c.ws_lw > c.dur_hw ? c.ws_lw - c.dur_hw : 0;
        if (gap < want) {
            // The gap alone cannot cover it. Ask the peer for the tail of its
            // own territory IN THIS CHUNK — bounded, table-only, and it can
            // only surrender granules that back nothing. One attempt: there is
            // no second thing to try, and a loop here would be a wait dressed
            // as progress.
            //
            // NOT ROLLED BACK when the attempt still comes up short, and that
            // is deliberate rather than overlooked: surrendered granules land
            // in the unassigned gap, which either band may claim by extending
            // and either band may harvest (see the in_gap arm of
            // harvest_idle_locked_). The peer's own reach is unchanged too —
            // band_largest_va_locked_ reports gap + adjacent, and the bytes
            // simply moved from the second term to the first. Nothing is lost,
            // so a rollback would be code that can only introduce a bug.
            gap += contract_band_locked_in_chunk_(peer_band_(band), ci,
                                                  want - gap);
            if (gap < want) continue;
        }
        Span claimed{};
        if (band == Band::durable) {
            claimed = Span{c.dur_hw, want};
            c.dur_hw += want;
        } else {
            c.ws_lw -= want;
            claimed = Span{c.ws_lw, want};
        }
        // AFTER the frontier moves, so band_of_locked_ already answers `band`
        // for every byte of the run and va_give_locked_ files it correctly.
        va_give_locked_(claimed);
        frontier_moves_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

std::size_t VmmSpace::contract_band_locked_in_chunk_(Band band, std::size_t ci,
                                                     std::size_t want) noexcept {
    if (ci >= chunks_.size() || want == 0) return 0;
    Chunk& c   = chunks_[ci];
    auto&  bs  = band_(band);
    std::size_t given = 0;
    while (given < want) {
        // The granule at this band's own frontier edge, and the bounds test
        // that proves the band still HAS territory in this chunk. Order
        // matters: dur_hw is always base + k*gran_, so the subtraction below
        // is only well-defined once the emptiness test has passed.
        if (band == Band::durable) {
            if (c.dur_hw < c.base + gran_) break;      // territory empty
        } else {
            if (c.ws_lw + gran_ > c.base + c.bytes) break;
        }
        const std::uintptr_t g =
            band == Band::durable ? c.dur_hw - gran_ : c.ws_lw;

        const long gi = gindex_(g);
        if (gi < 0) break;
        const Granule& gr = granules_[static_cast<std::size_t>(gi)];
        // Never hand over something in use, mid-commit, mid-drain, or parked
        // forever. `mapped` with no refs and no pins IS allowed and keeps its
        // mapping — see the header note; the peer's next take finds it mapped
        // and pays zero driver calls.
        if (gr.pins != 0 || gr.refs != 0 || gr.quarantined) break;
        if (gr.state != GState::unmapped && gr.state != GState::mapped) break;

        // The granule must lie WHOLLY inside one of this band's free blocks.
        // That is what proves no live and no vacant span covers any part of it
        // — free blocks and spans are disjoint by construction, so a granule
        // shared with a live neighbour at a mid-granule split fails this test
        // and the frontier stops there.
        auto it = bs.free_by_addr.upper_bound(g);   // first key > g
        if (it == bs.free_by_addr.begin()) break;
        --it;                                      // last key <= g
        const std::uintptr_t bb = it->first;
        const std::size_t    bn = it->second.bytes;
        if (bb + bn < g + gran_) break;

        // Carve exactly this granule out of the covering block, keeping BOTH
        // remainders. va_give_locked_ is deliberately NOT used for them: it
        // coalesces, and the only neighbour here is the granule we are giving
        // away — which is about to leave the band entirely.
        //
        // BOTH sides, not one. In a single chunk one side is always empty —
        // a block cannot extend past this chunk's frontier, so it ends
        // (durable) or starts (workspace) exactly at it. But two reservations
        // can come back VA-ADJACENT, and va_give_locked_ coalesces by address
        // with no chunk test, so the covering block can reach INTO the
        // neighbouring chunk's territory. The old arms kept only the in-chunk
        // remainder and silently dropped the out-of-chunk one from every free
        // list — bytes still inside band territory and outside va_live, i.e.
        // unreachable until abandon: a permanent VA leak surfacing as
        // premature va_exhausted. band_frontier_free_locked_ clamps for
        // exactly this adjacency; this is the same hazard on the shrink side.
        // Dormant while every host reports "VA in 1 chunk(s)", armed by any
        // memory-pressured boot whose init() fell back to halving chunks.
        bs.buckets[static_cast<std::size_t>(bucket_for_(bn))].erase(bb);
        bs.free_by_addr.erase(it);
        if (g > bb) {                              // low side: [bb, g)
            const std::size_t rem = g - bb;
            bs.free_by_addr[bb] = {rem};
            bs.buckets[static_cast<std::size_t>(bucket_for_(rem))][bb] = rem;
        }
        if (bb + bn > g + gran_) {                 // high side: [g+gran_, bb+bn)
            const std::uintptr_t rb  = g + gran_;
            const std::size_t    rem = bb + bn - rb;
            bs.free_by_addr[rb] = {rem};
            bs.buckets[static_cast<std::size_t>(bucket_for_(rem))][rb] = rem;
        }
        if (band == Band::durable) c.dur_hw -= gran_;
        else                       c.ws_lw += gran_;
        given += gran_;
    }
    if (given > 0) frontier_moves_.fetch_add(1, std::memory_order_relaxed);
    return given;
}

std::size_t VmmSpace::territory_bytes_locked_(Band b) const noexcept {
    std::size_t n = 0;
    for (const auto& c : chunks_)
        n += (b == Band::durable) ? (c.dur_hw - c.base)
                                  : (c.base + c.bytes - c.ws_lw);
    return n;
}

std::size_t VmmSpace::unassigned_bytes_locked_() const noexcept {
    std::size_t n = 0;
    for (const auto& c : chunks_) if (c.ws_lw > c.dur_hw) n += c.ws_lw - c.dur_hw;
    return n;
}

std::size_t VmmSpace::band_frontier_free_locked_(Band b,
                                                 const Chunk& c) const noexcept {
    const auto& bs = band_(b);
    if (b == Band::durable) {
        if (c.dur_hw <= c.base) return 0;              // no territory here
        auto it = bs.free_by_addr.upper_bound(c.dur_hw - 1);  // first >= dur_hw
        if (it == bs.free_by_addr.begin()) return 0;
        --it;                                          // last block below it
        if (it->first + it->second.bytes != c.dur_hw) return 0;
        // Clamped to this chunk's durable territory: two reservations can come
        // back VA-adjacent, and va_give_locked_ coalesces by address without a
        // chunk test, so a block ending at this dur_hw could in principle start
        // inside the previous chunk. Counting bytes this chunk's frontier claim
        // will not actually coalesce with would UNDER-size the claim, and an
        // under-sized claim is a run shorter than the ask.
        return std::min(it->second.bytes, c.dur_hw - c.base);
    }
    const auto it = bs.free_by_addr.find(c.ws_lw);
    if (it == bs.free_by_addr.end()) return 0;
    return std::min(it->second.bytes, c.base + c.bytes - c.ws_lw);
}

// Longest run of bytes inside [lo, hi) that crosses no QUARANTINED granule.
// A span over a quarantined granule is takeable only in its clean runs
// (va_take_locked_ rejects and carves it), so every advertised contiguity
// figure must be clipped this way or the tile/batch sizers are promised a run
// one refusal ahead of the carve. Granules outside the table (gindex_ < 0)
// are clean by definition. Zero cost when nothing is quarantined.
std::size_t VmmSpace::longest_clean_run_locked_(std::uintptr_t lo,
                                                std::uintptr_t hi) const noexcept {
    if (hi <= lo) return 0;
    if (quarantined_bytes_ == 0) return hi - lo;
    const std::uintptr_t glo = lo & ~(gran_ - 1);
    const std::uintptr_t ghi = align_up_(hi, gran_);
    std::size_t best = 0;
    std::uintptr_t run_lo = lo;
    bool in_run = false;
    for (std::uintptr_t g = glo; g < ghi; g += gran_) {
        const long gi = gindex_(g);
        const bool bad = gi >= 0 &&
                         granules_[static_cast<std::size_t>(gi)].quarantined;
        if (bad) {
            if (in_run) {
                const std::uintptr_t a = std::max(run_lo, lo);
                const std::uintptr_t b = std::min(g, hi);
                if (b > a) best = std::max(best, static_cast<std::size_t>(b - a));
                in_run = false;
            }
            continue;
        }
        if (!in_run) { run_lo = g; in_run = true; }
    }
    if (in_run) {
        const std::uintptr_t a = std::max(run_lo, lo);
        if (hi > a) best = std::max(best, static_cast<std::size_t>(hi - a));
    }
    return best;
}

std::size_t VmmSpace::band_largest_va_locked_(Band b) const noexcept {
    const auto& bs = band_(b);
    std::size_t largest = 0;
    for (const auto& [addr, blk] : bs.free_by_addr) {
        // Only a block that could RAISE the answer is worth walking granule
        // by granule (round-8 audit, V-B): clipping can only shrink it, so a
        // block no larger than the current best cannot change the result.
        if (blk.bytes <= largest) continue;
        largest = std::max(largest,
                           longest_clean_run_locked_(addr, addr + blk.bytes));
    }
    // A frontier-adjacent block plus the gap is one contiguous run once the
    // frontier moves, so the honest answer includes it — and extend_band_locked_
    // sizes its claim from the SAME helper, which is what makes that honest
    // rather than optimistic. The run is CLIPPED like any block: a
    // quarantined granule in the gap or the adjacent block splits it, and the
    // unclipped sum was the one contiguity figure this file still advertised
    // past a quarantine (round-8 audit, V-C).
    for (const auto& c : chunks_) {
        const std::size_t gap = c.ws_lw > c.dur_hw ? c.ws_lw - c.dur_hw : 0;
        const std::size_t adj = band_frontier_free_locked_(b, c);
        if (gap + adj <= largest) continue;
        // durable grows UP into the gap from dur_hw: run = [dur_hw-adj, ws_lw)
        // workspace grows DOWN from ws_lw:            run = [dur_hw, ws_lw+adj)
        const std::uintptr_t lo = b == Band::durable ? c.dur_hw - adj : c.dur_hw;
        const std::uintptr_t hi = b == Band::durable ? c.ws_lw : c.ws_lw + adj;
        largest = std::max(largest, longest_clean_run_locked_(lo, hi));
    }
    return largest;
}

std::optional<Span> VmmSpace::va_take_locked_(std::size_t bytes, Band band) noexcept {
    // TWO PASSES (the lazy-decommit reuse contract). Pass 1 considers only
    // spans whose granules are CURRENTLY MAPPED — a take there is zero
    // driver calls. Pass 2 (only when no mapped span fits) takes anything,
    // and the commit path funds it. The first cut of this preference used
    // "historically toured" VA instead of mapped-now, and trim's holes in
    // the toured region kept the commit churn alive (2.4M driver calls in
    // seven minutes on the second soak window); mapped-now is the property
    // the pass actually needs.
    //
    // BOTH PASSES NOW SEARCH ONE BAND'S LIST. That is the whole segregation:
    // pass 1 scores candidates purely by how much of the would-be span is
    // already mapped, so before the split a cheap span sitting in the middle of
    // the weight neighbourhood outscored a correctly-placed one and transient
    // reuse walked into durable memory BY DESIGN. It is not that the search now
    // rejects durable addresses — it cannot see them.
    //
    // The old End bias survives only as the split direction INSIDE a band:
    // durable keeps the low edge of a block, workspace the high edge, so each
    // band packs against its own base and its frontier tail stays the coldest
    // region — which is what makes the harvest's distance-from-frontier
    // ordering mean something.
    auto& bs = band_(band);
    const bool take_high = (band == Band::workspace);
    // How many granules of the WOULD-BE take-span are not currently mapped —
    // the number of fresh commits this choice costs. 0 = free reuse.
    const auto span_unmapped = [&](std::uintptr_t addr,
                                   std::size_t sz) -> std::size_t {
        const std::uintptr_t base = take_high ? addr + sz - bytes : addr;
        const std::uintptr_t glo = base & ~(gran_ - 1);
        const std::uintptr_t ghi = align_up_(base + bytes, gran_);
        std::size_t n = 0;
        for (std::uintptr_t g = glo; g < ghi; g += gran_) {
            const long gi = gindex_(g);
            if (gi < 0 ||
                granules_[static_cast<std::size_t>(gi)].state != GState::mapped)
                ++n;
        }
        return n;
    };
    // Does the WOULD-BE take-span cover a QUARANTINED granule? The give-back
    // filter (va_give_clean_locked_) withholds such VA when a span is
    // released, but a granule can be quarantined AFTER its VA is already on
    // the free list — unmap_or_restore_ on an idle granule (lazy decommit:
    // the span was released, the granule stayed mapped) and quarantine_idle
    // on an errored vacate fence over a hard-reaped span. Neither carves the
    // free list. Without this test the next same-size ask took that block,
    // classify returned Fail::poisoned, and a healthy card went "offline".
    // Rejecting the candidate here costs one granule walk per candidate,
    // the same walk span_unmapped already does; the block stays listed and
    // is skipped by every later take the same way.
    // A TAINTED BLOCK IS CARVED, NOT MERELY SKIPPED. Skipping alone sank the
    // block for the process life: every workspace take lands at a block's
    // HIGH edge, so one quarantined granule there made the band's largest
    // free block un-takeable at every size, forever, and every later ask
    // re-walked it. The first tainted candidate a pick meets is recorded;
    // after the bucket scan comes up empty the block is pulled from its
    // bucket and free_by_addr and its CLEAN runs are handed back through
    // va_give_clean_locked_ (which leaks and counts the quarantined middle),
    // then the pass is re-run. Each carve retires at least one quarantined
    // granule from the free list permanently, so the retry is finite.
    std::uintptr_t taint_addr = 0;
    std::size_t    taint_sz   = 0;
    int            carves     = 0;
    const auto span_tainted = [&](std::uintptr_t addr, std::size_t sz) -> bool {
        // Zero-cost on every card that has never quarantined a granule —
        // the fleet steady state. quarantined_bytes_ is monotonic.
        if (quarantined_bytes_ == 0) return false;
        const std::uintptr_t base = take_high ? addr + sz - bytes : addr;
        const std::uintptr_t glo = base & ~(gran_ - 1);
        const std::uintptr_t ghi = align_up_(base + bytes, gran_);
        for (std::uintptr_t g = glo; g < ghi; g += gran_) {
            const long gi = gindex_(g);
            if (gi >= 0 && granules_[static_cast<std::size_t>(gi)].quarantined) {
                if (taint_addr == 0) { taint_addr = addr; taint_sz = sz; }
                return true;
            }
        }
        return false;
    };

    // THREE ROUNDS, not two passes: the mapped-only and take-anything passes
    // run against the band's current territory, and if neither fits, the
    // frontier moves once and both run again. Extension is table work under
    // the lock we already hold — no driver call, no wait, no retry loop — so
    // this is not a ladder rung and must never grow into one.
    for (int round = 0; round < 2; ++round) {
    for (int pass = 0; pass < 2; ++pass) {
        // ------------------------------------------------------------------
        const bool mapped_only = (pass == 0);
        // Search from the ask's own size class upward. Pass 1 SCORES up to
        // kScoreK fitting candidates per bucket by fresh-commit cost and
        // takes a zero-cost span if one exists, else the cheapest seen —
        // all-or-nothing here made every big video ask miss (H3 cycles ~10
        // distinct big shapes; the freed mosaic rarely fits the next shape
        // exactly, and each miss fired a budget self-trim: occurrence 92k
        // in one run). Pass 2 takes anything, address-preferred.
        constexpr int kScoreK = 4;
        for (int b = bucket_for_(bytes); b < kBuckets; ++b) {
            auto& bk = bs.buckets[static_cast<std::size_t>(b)];
            if (bk.empty()) continue;
            std::uintptr_t chosen = 0;
            std::size_t    chosen_bytes = 0;
            if (mapped_only) {
                std::size_t best_cost = ~std::size_t(0);
                int scored = 0;
                const auto consider = [&](std::uintptr_t addr, std::size_t sz) {
                    if (span_tainted(addr, sz)) { ++scored; return; }
                    const std::size_t c = span_unmapped(addr, sz);
                    if (c < best_cost) { best_cost = c; chosen = addr; chosen_bytes = sz; }
                    ++scored;
                };
                if (!take_high) {
                    for (const auto& [addr, sz] : bk) {
                        if (sz < bytes) continue;
                        consider(addr, sz);
                        if (best_cost == 0 || scored >= kScoreK) break;
                    }
                } else {
                    for (auto it = bk.rbegin(); it != bk.rend(); ++it) {
                        if (it->second < bytes) continue;
                        consider(it->first, it->second);
                        if (best_cost == 0 || scored >= kScoreK) break;
                    }
                }
                // A candidate that would commit more than a quarter of the
                // ask fresh is not "reuse" — let pass 2's address policy
                // decide instead of laundering a bad pick through pass 1.
                if (chosen != 0 &&
                    best_cost * gran_ * 4 > bytes && best_cost > 0) {
                    chosen = 0; chosen_bytes = 0;
                }
            } else {
                if (!take_high) {
                    for (const auto& [addr, sz] : bk)
                        if (sz >= bytes && !span_tainted(addr, sz)) {
                            chosen = addr; chosen_bytes = sz; break;
                        }
                } else {
                    for (auto it = bk.rbegin(); it != bk.rend(); ++it)
                        if (it->second >= bytes &&
                            !span_tainted(it->first, it->second)) {
                            chosen = it->first; chosen_bytes = it->second; break;
                        }
                }
            }
            if (chosen == 0 && chosen_bytes == 0) continue;
            bk.erase(chosen);
            bs.free_by_addr.erase(chosen);
            // Split: durable keeps the low edge, remainder returns high;
            // workspace takes the HIGH edge of the block so transients pack
            // downward, away from durable's frontier.
            std::uintptr_t base;
            if (!take_high) {
                base = chosen;
                if (chosen_bytes > bytes)
                    va_give_locked_({chosen + bytes, chosen_bytes - bytes});
            } else {
                base = chosen + chosen_bytes - bytes;
                if (chosen_bytes > bytes)
                    va_give_locked_({chosen, chosen_bytes - bytes});
            }
            live_spans_[base] = bytes;
            va_live_bytes_ += bytes;
            if (va_live_bytes_ > va_live_peak_) va_live_peak_ = va_live_bytes_;
            return Span{base, bytes};
        }
        // The pass found nothing. If it met a tainted block, carve it (see
        // span_tainted) and run the SAME pass again: the block's clean runs
        // are now listed on their own and the quarantined granule's VA is
        // gone from the free list for good. Bounded: one quarantined granule
        // retired per carve, and a hard cap besides.
        // ONLY AFTER PASS 1 came up empty: pass 0 can end empty on its own
        // fresh-commit cost gate with a clean fitting block still listed for
        // pass 1, and carving then split a block and leaked a granule for
        // nothing (round-7 audit). Re-run from pass 0 so the freshly listed
        // clean pieces get the mapped-reuse preference too.
        if (pass == 1 && taint_addr != 0) {
            if (carves >= 16) { taint_addr = 0; taint_sz = 0; break; }   // cap: stop recording
            const std::uintptr_t a = taint_addr;
            const std::size_t    n = taint_sz;
            taint_addr = 0; taint_sz = 0; ++carves;
            bs.buckets[static_cast<std::size_t>(bucket_for_(n))].erase(a);
            bs.free_by_addr.erase(a);
            va_give_clean_locked_(a, n);
            pass = -1;       // re-run both passes
            continue;
        }
    }
    // Nothing in this band's territory fits. Grow it once from the gap (or
    // from the peer's free tail) and re-run both passes; on the second round
    // there is nothing further to try.
    if (round == 0 && !extend_band_locked_(band, bytes)) break;
    }
    return std::nullopt;
}

void VmmSpace::set_gstate_(Granule& gr, GState to, const char* site) noexcept {
    const GState from = gr.state;
    const auto idx = [](GState s) -> int {
        switch (s) {
            case GState::unmapped:   return 0;
            case GState::committing: return 1;
            case GState::mapped:     return 2;
            case GState::draining:   return 3;
        }
        return 0;
    };
    const bool legal =
        (from == GState::unmapped   && to == GState::committing) ||
        (from == GState::committing && to == GState::mapped)     ||
        (from == GState::committing && to == GState::unmapped)   ||
        (from == GState::mapped     && to == GState::draining)   ||
        (from == GState::draining   && to == GState::unmapped)   ||
        // draining -> mapped is the unmap-FAILURE restore (unmap_or_restore_):
        // the claimant's cuMemUnmap returned an error, so the mapping is still
        // live and the only honest record is mapped (plus quarantine).
        (from == GState::draining   && to == GState::mapped);
    if (!legal) {
        const char* names[4] = {"unmapped", "committing", "mapped", "draining"};
        const int   pair     = idx(from) * 4 + idx(to);
        const std::uint32_t bit = 1u << pair;
        if ((gstate_violations_seen_ & bit) == 0) {
            gstate_violations_seen_ |= bit;
            spdlog::error(
                "[vmm] dev={} ILLEGAL GRANULE TRANSITION {} -> {} at {}. "
                "{} The write is performed anyway (behaviour unchanged); this "
                "line is the tripwire WORKING_PLAN 2.4 asked for and section 5 "
                "recorded as never written.",
                device_, names[idx(from)], names[idx(to)], site,
                (from == GState::unmapped && to == GState::mapped)
                    ? "unmapped->mapped is THE CLASSIFY RACE (5896258): a span "
                      "was published over granules a concurrent harvest had "
                      "already unmapped."
                : (from == GState::mapped && to == GState::committing)
                    ? "mapped->committing is a DOUBLE COMMIT."
                : (from == GState::unmapped && to == GState::unmapped)
                    ? "unmapped->unmapped is a DOUBLE RELEASE and corrupts "
                      "committed_bytes_."
                : (from == GState::mapped && to == GState::unmapped)
                    ? "mapped->unmapped BYPASSED DRAINING — a reclaimer skipped "
                      "the claimed state, reopening the VA-reuse window where a "
                      "peer cuMemMaps over a still-live mapping."
                    : "no known cause — treat as an accounting corruption.");
        }
        assert(legal && "illegal granule state transition (see log)");
    }
    gr.state = to;
}

void VmmSpace::va_give_locked_(Span s) noexcept {
    if (s.bytes == 0) return;
    // Post-abandon the tables are written off and BOTH FRONTIERS ARE COLLAPSED,
    // so band_of_locked_ answers nullopt for every address in the reservation.
    // Without this arm, an in-flight alloc unwinding on the poisoned-classify or
    // wait-retry-cap path printed the "a frontier moved across a live span"
    // alarm — a false report of the exact invariant an auditor would chase
    // first, on the one path where the operator is already reading the log.
    // drop_kept() has skipped repopulating a cleared free list for the same
    // reason since 2.4.e; this is that check, at the site that needs it.
    if (abandoned()) return;
    // THE BAND IS DERIVED FROM THE ADDRESS, so no caller has to remember which
    // band a span came from, and none can get it wrong. A live span never
    // changes band: it is taken from inside one band's territory, and
    // contraction can only retreat over granules that are already in that
    // band's own FREE list, so a frontier can never move across live bytes.
    const auto b = band_of_locked_(s.base);
    if (!b) {
        // Structurally unreachable: every handed-out span sits in a band's
        // territory. Losing the VA silently would be a slow leak with no
        // symptom until va_exhausted, so say so.
        spdlog::error("[vmm] dev={} va_give of {:#x}+{} MiB lands in NO band — "
                      "VA dropped; this means a frontier moved across a live "
                      "span, which contract_band_locked_ must make impossible",
                      device_, s.base, s.bytes >> 20);
        return;
    }
    auto& bs = band_(*b);
    // Coalesce with address neighbours, WITHIN THIS BAND ONLY. Two free blocks
    // either side of a frontier are not neighbours: merging them would create
    // one block spanning both territories, and every later split of it would
    // hand durable addresses to workspace asks. The frontier absorbs that
    // territory instead.
    auto next = bs.free_by_addr.lower_bound(s.base);
    if (next != bs.free_by_addr.end() && s.end() == next->first) {
        const std::size_t nb = next->second.bytes;
        bs.buckets[static_cast<std::size_t>(bucket_for_(nb))].erase(next->first);
        s.bytes += nb;
        bs.free_by_addr.erase(next);
    }
    if (!bs.free_by_addr.empty()) {
        auto prev = bs.free_by_addr.lower_bound(s.base);
        if (prev != bs.free_by_addr.begin()) {
            --prev;
            if (prev->first + prev->second.bytes == s.base) {
                bs.buckets[static_cast<std::size_t>(bucket_for_(prev->second.bytes))]
                    .erase(prev->first);
                s.base = prev->first;
                s.bytes += prev->second.bytes;
                bs.free_by_addr.erase(prev);
            }
        }
    }
    bs.free_by_addr[s.base] = {s.bytes};
    bs.buckets[static_cast<std::size_t>(bucket_for_(s.bytes))][s.base] = s.bytes;
}

long VmmSpace::gindex_(std::uintptr_t p) const noexcept {
    for (std::size_t i = 0; i < chunks_.size(); ++i) {
        const auto& c = chunks_[i];
        if (p >= c.base && p < c.base + c.bytes)
            return static_cast<long>(granule_base_[i] + (p - c.base) / gran_);
    }
    return -1;
}

// ---------------------------------------------------------------------------
// allocation
// ---------------------------------------------------------------------------

VmmSpace::AllocResult VmmSpace::alloc(std::size_t bytes, Band band) noexcept {
    AllocResult res;
    // ABANDONED IS Fail::poisoned HERE, AND THE ACCEPTANCE CONTRACT CHANGED
    // WITH IT (2026-09-04, owner order "fix until flawless", round-6 audit).
    //
    // It was Fail::refused, documented as "a caller bug (zero bytes, not
    // initialised)", with a note calling that a known wart: the shim did not
    // special-case refused, so an ask against an already-dead device walked
    // the whole eviction ladder and ended in "CUDA out of memory" — capacity
    // class, torch-eligible, re-queued onto the dead card. The earlier note
    // held the line because vmm_check case 10 asserted Fail::refused verbatim
    // as the 2.4.e acceptance contract and rewriting a contract to match a
    // change is backwards. The contract is now rewritten ON PURPOSE:
    // tools/vmm_check.cpp asserts poisoned + Reason::poisoned, because the
    // typed exit is what every other terminal in this function does on a dead
    // device and the untyped one produced a torch of a card that was gone.
    // Fail::refused keeps its documented meaning for the two caller bugs.
    if (!initialised() || bytes == 0) { res.fail = Fail::refused; return res; }
    if (abandoned()) {   // typed: see Arena::allocate's abandoned_ guard
        res.fail = Fail::poisoned; res.reason = Reason::poisoned; return res;
    }
    // kAlignVmm (512 B) still aligns the SPAN. It no longer has anything to do
    // with placement: it was the reason segregation was inexpressible, because
    // a 512-aligned span can share a granule with its neighbour and a shared
    // granule cannot belong to one lifetime. What replaces it is the
    // granule-aligned FRONTIER — see Band. Sharing survives WITHIN a band,
    // where it always existed and where its guards already live.
    bytes = align_up_(bytes, kAlignVmm);

    const auto& a = vmm::api();
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device_;
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    // THE REFUSAL LADDER LIVES HERE (2.5.d): attempt -> on budget/driver
    // shortfall, fund the commit from the committed-idle LRU (lazy decommit
    // holds ref==0 granules MAPPED; unmapping them both releases budget and
    // returns driver memory) -> retry. Two self-trims bound the ladder;
    // peer-publish waits retry without consuming a self-trim (they spend
    // time, not memory) and are bounded by their own counter.
    int trim_attempts  = 0;
    int wait_retries   = 0;
    int reclaim_rounds = 0;   // diagnostics; the real bound is PROGRESS below
    // PEER THEFT OF THE PINNED RETRY WINDOW — see the refund note in the
    // budget rung. need_commit's size on the previous rung entry, and a
    // bounded count of attempts refunded because it GREW between them.
    std::size_t prev_rung_need_g = 0;
    bool        have_prev_need   = false;
    int         theft_refunds    = 0;
    // THE MAP-FAILURE RETRY'S OWN BOUND. trim_attempts is reset by every
    // productive reclaim_now() and decremented by the theft refund, so a
    // rung gated on it is not bounded by it: a persistent cuMemMap failure
    // would cycle map-fail -> retry -> budget rung -> reclaim (evicts a
    // resident) -> trim_attempts = 0 -> map-fail ... until the card had no
    // evictable resident left. One retry, counted here and nowhere else.
    int         map_retries      = 0;
    // Set by the map-failure rung: Phase A must take NEW VA even though a
    // span is kept. Giving the kept span back and re-taking returned the
    // identical block (address-ordered pick from the same bucket), so the
    // retry was byte-for-byte the failed attempt. Instead the failed span
    // stays live while the new one is taken, and is released afterwards.
    bool        force_fresh_va   = false;

    // R1 (owner ruling 2026-08-31) replacement for the 6 x 500 ms idle-waits:
    // once a burrow accepts work it CANNOT wait — a card MUST have space
    // evicted IMMEDIATELY. The wait's job — peer transients freeing at ~2 s
    // step boundaries — is served by IMMEDIATE reclamation instead: the hook
    // evicts unpinned residency above the arena (market order), whose spans
    // land committed-IDLE, which is exactly what the next self-trim harvests.
    // Bounded by PROGRESS, not a timer: true only if >= 1 granule was freed,
    // and every productive call permanently removes a resident from a finite
    // set — terminates with no tuned constant. Callers hold NOTHING (the
    // wait's contract, inherited). The vram-wait meter now bills the reclaim
    // wall time — same overlay, honest cause. Callers still REFUND
    // trim_attempts on true: newly-evicted idle is new material.
    const auto reclaim_now = [&]() noexcept -> bool {
        if (capture_gate_up() || g_reclaim_hook == nullptr || t_in_reclaim)
            return false;
        const auto t0 = std::chrono::steady_clock::now();
        t_in_reclaim = true;
        std::size_t freed = 0;
        try { freed = g_reclaim_hook(device_, bytes); } catch (...) { freed = 0; }
        t_in_reclaim = false;
        if (g_idle_wait_notify != nullptr)
            g_idle_wait_notify(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
        ++reclaim_rounds;
        static std::atomic<std::uint64_t> n{0};
        const auto k = n.fetch_add(1, std::memory_order_relaxed);
        if (k < 16 || (k & 0xFFu) == 0)
            spdlog::info("[vmm] dev={} immediate-reclaim round {} for a {} MiB "
                         "ask freed {} MiB (occurrence {})",
                         device_, reclaim_rounds, bytes >> 20, freed >> 20,
                         k + 1);
        return freed >= gran_;
    };

    // Release every pooled handle back to the driver — the budget rung's
    // and driver rung's shared escape. Handles are swapped out under mu_
    // and released OUTSIDE it (audit CRITICAL on e1d6a9f: MemRelease under
    // mu_ is the driver-call-under-lock shape this file exists to kill).
    // Capture re-checked after the swap: if a capture started in the gap,
    // the handles go back untouched and the raid reports failure.
    const auto raid_pool = [&](std::size_t need_granules) noexcept -> bool {
        // Claim FIRST, before the pool is emptied. This used to swap the pool
        // out, re-test the gate, and put every handle back on a loss — a
        // needless round trip that also left the pool momentarily empty for
        // peers. Claiming first makes that branch unreachable, so it is gone.
        DriverClaim claim(*this);
        if (!claim) return false;
        std::deque<CUmemGenericAllocationHandle> grab;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pool_.empty()) return false;
            // BOUNDED TO THE SHORTFALL (maltose storm 2026-09-01): swapping
            // out the WHOLE pool released ~6.8 GiB against a ~1.85 GiB
            // foreign deficit, and the rebuild re-created every granule with
            // one MemCreate+MemMap each, serialized on the driver lock
            // against 8 peers running the same storm — the ~19x driver-call
            // amplification behind 92s allocs. Release only what the ask
            // still needs plus the driver rung's own 256 MiB margin; the
            // remainder stays pooled as zero-driver-call remap fuel.
            const std::size_t want =
                need_granules + (std::size_t(256) << 20) / gran_;
            const std::size_t take = std::min(want, pool_.size());
            for (std::size_t i = 0; i < take; ++i) {
                grab.push_back(pool_.front());
                pool_.pop_front();
            }
            // Out of pool_ and not yet given back: charge it until released.
            harvest_inflight_.fetch_add(grab.size() * gran_,
                                        std::memory_order_relaxed);
        }
        for (const auto& h : grab) {
            if (abandoned()) break;   // 2.4.e: no cuMem on a dead device;
                                      // the rest leak with the context, and
                                      // abandon() zeroes harvest_inflight_
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            (void)a.MemRelease(h);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
            harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
        }
        return true;
    };

    // PRIVATE STASH: physical handles harvested by OUR self-trim, reserved
    // for THIS ask. Trims used to release+pool their harvest and retry —
    // and under an H3 commit storm the shared pool was emptied by peers
    // between our trim and our retry, EVERY time (glucose 06:09: pool=0 on
    // every retry while drv_calls jumped ~50k between consecutive refusal
    // lines; the ask refused 6x with 15 GiB idle on the card). The stash
    // makes trim -> retry deterministic: nobody else can pop it. It counts
    // as driver-held in the budget check and drains back to the shared
    // pool on every exit via the guard below.
    std::vector<CUmemGenericAllocationHandle> stash;
    // Every stash size change mirrors into stash_outstanding_ (see the
    // header comment there) — use these, never raw push/pop.
    const auto stash_put = [&](CUmemGenericAllocationHandle h) {
        stash.push_back(h);
        stash_outstanding_.fetch_add(gran_, std::memory_order_relaxed);
    };
    const auto stash_take = [&]() -> CUmemGenericAllocationHandle {
        CUmemGenericAllocationHandle h = stash.back();
        stash.pop_back();
        stash_outstanding_.fetch_sub(gran_, std::memory_order_relaxed);
        return h;
    };
    struct StashDrain {
        std::vector<CUmemGenericAllocationHandle>& s;
        VmmSpace& sp;
        ~StashDrain() {
            if (s.empty()) return;
            // DECREMENT AFTER THE PUSH, UNDER mu_ — never before the lock.
            // The old order (fetch_sub, then acquire mu_, then push to pool_)
            // opened a window — one mu_ acquisition wide, potentially behind a
            // stats() granule walk — where a whole ask's stash (multi-GiB
            // after a span-atomic Tier B harvest) was real driver-held
            // physical charged to NO term of the admission sum: a racing
            // peer's budget check under-read `held`, over-admitted past
            // eff_budget, and bought a spurious driver-rung round plus a
            // false 128 MiB AIMD squeeze attack. This order double-counts the
            // bytes for the instants both terms carry them, which errs
            // conservative — the direction every other counter here errs.
            std::lock_guard<std::mutex> lk(sp.mu_);
            // Post-abandon the space has written its tables off (2.4.e): drop
            // the handles instead of growing a pool that will never be released.
            // They leak with the context, by contract.
            if (!sp.abandoned()) {
                for (const auto& h : s) sp.pool_.push_back(h);
                // THE SECOND SITE THAT CAN RAISE committed + pool, and the
                // Phase-C comment's "exactly ONE site" proof was WRONG to omit
                // it. These handles are NOT a from_pool push-back restoring its
                // own pop: harvest_idle_locked_ debited them from
                // committed_bytes_ and they lived only in stash_outstanding_,
                // which is not a term in committed + pool. So an ask that
                // populated a stash and then exited early — va_exhausted, the
                // wait_retries refusal, or the capture-gate refusal, all
                // reachable AFTER a rung has stashed — raises the sum here
                // without ever reaching Phase C, and reserved_peak_ would
                // under-report: the exact peak < current break this counter
                // exists to eliminate, on a narrower path.
                const std::size_t reserved_now =
                    sp.committed_bytes_ + sp.pool_.size() * sp.gran_;
                if (reserved_now > sp.reserved_peak_)
                    sp.reserved_peak_ = reserved_now;
            }
            sp.stash_outstanding_.fetch_sub(s.size() * sp.gran_,
                                            std::memory_order_relaxed);
            s.clear();
        }
    } _stash_drain{stash, *this};

    // The pinned retry window (see unwind_locked's comment).
    Span kept_span{};
    bool have_kept = false;

    // FENCE GATE, RUN BEFORE EVERY reclaim_now (round-6 audit). The four
    // rung terminals used to reclaim first and classify fence_blocked only
    // once reclaim_now returned 0 — but a reclaim round's product lands
    // behind a FRESH lane-stream vacate fence (record_vacate_events_locked_:
    // one event per live lane stream) that the retry's harvest skips, so the
    // ask stayed short and the loop evicted the next cover, and the next,
    // stripping every unpinned resident off the card in microseconds before
    // the terminal ever said fence_blocked. Evicting cannot serve an ask
    // whose shortfall is already covered by idle behind a lifting fence, so
    // the classification comes FIRST: sweep (lifts what has already
    // drained), census, and if the fresh-fenced idle covers the live
    // shortfall the caller skips reclaim_now and refuses fence_blocked —
    // the runner re-queues (round-9 ruling) instead of torching. Not an R1
    // violation: nothing waits, and the skipped evictions structurally
    // could not have funded the ask. CAVEAT: a LEAKED fence (events that
    // never fire) now suppresses eviction for its age ceiling — 4 x
    // kVacateAuditWindowMs = 120 s per fence — instead of merely
    // mislabelling the terminal after a wipe; leaked fences are the
    // quarantine/errored-branch bug class and the ceiling stays. (Slot
    // evictions' product would land behind the same wedged stream, so the
    // embargo costs nothing an eviction could have bought.) Callers hold NOTHING here (reclaim_now's
    // contract); fenced_idle_now_ takes mu_ itself.
    const auto fence_gate = [&](std::size_t short_bytes) noexcept -> bool {
        if (short_bytes == 0) return false;
        if (g_fence_sweep_hook != nullptr && !capture_gate_up()) {
            try { g_fence_sweep_hook(device_); } catch (...) {}
        }
        return fenced_idle_now_(have_kept, kept_span) >= short_bytes;
    };


    for (;;) {

    // Phase A (locked): take VA, classify granules, reserve budget.
    Span span{};
    struct Need { std::size_t gi; std::uintptr_t va; };
    std::vector<Need> need_commit;
    // EXACTLY the granules this call ref-incremented, in order. Every unwind
    // walks THIS list and nothing else: the earlier whole-range sweep
    // decremented refcounts of boundary granules shared with neighboring
    // live spans that an early break had never visited (audit CRITICAL:
    // a false ref==0 puts a live-tensor granule on the trim LRU — a
    // cuMemUnmap under an in-flight read).
    std::vector<std::size_t> reffed;
    std::size_t need_new_bytes = 0;
    bool budget_short = false;
    // EXACTLY what Phase A charged to in_flight_bytes_ this iteration, so
    // Phase C subtracts the same number. It was need_commit.size()*gran_ on
    // both sides, which double-charged every stash- and pool-covered granule
    // for the whole of Phase B: those bytes were still in stash_outstanding_
    // / pool_.size() until the pop, AND in in_flight. A 1326 MiB slot fill
    // served from a stash was a 1.3 GiB phantom against every peer's budget
    // check on the card — invisible, because in_flight is off the [fb-oom]
    // line and Phase C had already released it by the time throw_oom
    // sampled. Now fresh bytes are charged in Phase A and covered bytes move
    // from their term to in_flight at the pop, one granule at a time.
    std::size_t inflight_charged = 0;
    // WHICH driver call failed in Phase B, and with what rc. The ladder used
    // to know only `failed`, and treated every Phase-B failure as a
    // MemCreate shortfall: raise the squeeze, raid the pool, harvest and
    // release idle. A MemMap or MemSetAccess failure is not a shortfall —
    // the driver has the bytes (maltose dev=8: 16 GiB free, 25 MiB refused
    // twice identically) — and that medicine makes it worse: the raid
    // empties the only pool the retry could have used, and the failing
    // handle went back INTO that pool to poison the next ask.
    DrvCall  fail_call = DrvCall::none;
    CUresult fail_rc   = CUDA_SUCCESS;
    bool retry_attempt = false;
    // Peer-nap wall time this attempt, billed to the vram-wait meter AFTER
    // mu_ is released (the notify target is a foreign function; calling it
    // under the space's lock would be a layering hole even though today's
    // wiring is a thread_local add). Without this the naps — up to 32 x
    // 100 ms per ask — vanished into "compute" with every overlay 0.
    std::int64_t nap_wait_ms = 0;

    // Exact unwind, mu_ held: transition our COMMITTING granules back,
    // decrement precisely our refs. keep_va=true KEEPS the VA span for the
    // next ladder iteration: re-taking a window per retry made every retry
    // classify a DIFFERENT slice of the churned mosaic, with a different
    // (often larger) fresh-commit need the previous trim's stash no longer
    // covered — measured 07:08 as back-to-back "1228 MiB" refusals whose
    // trims stashed the full need and whose retries still came up
    // need_new>0 against a moved target. VA is the uncontended resource
    // (80+ GiB free); pinning the window pins need_commit, which makes
    // trim -> stash -> retry finally deterministic. Kept spans are dropped
    // on every FINAL exit via drop_kept_locked.
    const auto unwind_locked = [&](bool keep_va = false) {
        for (const auto& n : need_commit) {
            Granule& gr = granules_[n.gi];
            if (gr.state == GState::committing)
                set_gstate_(gr, GState::unmapped, "unwind_locked");
        }
        for (const std::size_t gi : reffed) {
            Granule& gr = granules_[gi];
            if (gr.refs > 0) --gr.refs;
        }
        if (keep_va) {
            kept_span = span;
            have_kept = true;
        } else {
            va_give_clean_locked_(span.base, span.bytes);
            live_spans_.erase(span.base);
            // CLAMPED, like every other counter that a post-abandon caller can
            // still reach: abandon() zeroes va_live_bytes_ with the map it
            // counts, and this lambda has no abandoned() guard (drop_kept
            // does). An unclamped subtraction there wraps to ~SIZE_MAX.
            va_live_bytes_ -= std::min(va_live_bytes_, span.bytes);
            have_kept = false;
        }
    };
    // For refusal returns OUTSIDE the classify lock: give a kept span back.
    const auto drop_kept = [&] {
        if (!have_kept) return;
        std::lock_guard<std::mutex> lk(mu_);
        // Post-abandon the space has written its tables off (2.4.e) — do not
        // repopulate a free list that has already been cleared. Re-checked
        // UNDER mu_, not before it: abandon() zeroes va_live_bytes_ beside
        // the map it counts, and the old pre-lock test left a window (rung
        // refusal exits hold no DriverClaim, so abandon() can complete
        // between the test and the lock) where the subtraction below ran on
        // the zeroed counter and wrapped it to ~SIZE_MAX — pinning va_alarm
        // true and garbling va_live on every later diagnostic of the dead
        // device. The subtraction is ALSO clamped, like its two siblings, so
        // the abandon() comment's "the three subtractions in alloc() are
        // clamped" is true at all three sites.
        if (!abandoned()) {
            va_give_clean_locked_(kept_span.base, kept_span.bytes);
            live_spans_.erase(kept_span.base);
            va_live_bytes_ -= std::min(va_live_bytes_, kept_span.bytes);
        }
        have_kept = false;
    };

    {
        std::unique_lock<std::mutex> lk(mu_);
        std::optional<Span> taken;
        if (have_kept && force_fresh_va) {
            // MAP-FAILURE RETRY: take a DIFFERENT span while the failed one
            // is still live in live_spans_, so nothing can hand it back to
            // us; then release the failed span (clean runs only — a Phase
            // C.0 unmap that failed under the same driver distress may have
            // quarantined a granule in it). If no second span exists the
            // retry falls through to va_exhausted below with the old span
            // released, which is the honest answer.
            taken = va_take_locked_(bytes, band);
            va_give_clean_locked_(kept_span.base, kept_span.bytes);
            live_spans_.erase(kept_span.base);
            va_live_bytes_ -= std::min(va_live_bytes_, kept_span.bytes);
            have_kept = false;
            force_fresh_va = false;
        } else if (have_kept) {
            taken = kept_span;
        } else {
            taken = va_take_locked_(bytes, band);
        }
        if (!taken) {
            // Reached only when the band's own territory has no fitting run,
            // the unassigned gap cannot cover the ask, AND the peer band's
            // frontier tail is not free enough to give. Extension and
            // contraction are both tried inside va_take_locked_, so by here
            // there is genuinely no VA path.
            // TYPED ON A DEAD DEVICE, like every other terminal: the
            // force_fresh_va retry made this exit reachable mid-ladder, and
            // abandon() collapses both free lists, so a card that died
            // between Phase C and this Phase A lands here. Untyped it would
            // mint "CUDA out of memory" (capacity, torch-eligible) for a
            // device that is gone.
            // ONE sample: three independent loads of a flag another thread
            // sets could pair Fail::va_exhausted (capacity, torch-eligible)
            // with Reason::poisoned, or suppress the log on a live device.
            const bool dead = abandoned();
            res.fail   = dead ? Fail::poisoned : Fail::va_exhausted;
            res.reason = dead ? Reason::poisoned : Reason::va_exhausted;
            if (dead) return res;
            spdlog::error("[vmm] dev={} VA EXHAUSTED for {} MiB {} ask "
                          "(reserved {} MiB, live {} MiB, durable territory "
                          "{} MiB, workspace territory {} MiB, unassigned "
                          "{} MiB) — restart required to recover VA holes",
                          device_, bytes >> 20,
                          band == Band::durable ? "durable" : "workspace",
                          va_reserved_ >> 20, va_live_bytes_ >> 20,
                          territory_bytes_locked_(Band::durable) >> 20,
                          territory_bytes_locked_(Band::workspace) >> 20,
                          unassigned_bytes_locked_() >> 20);
            return res;
        }
        span = *taken;

        const std::uintptr_t lo = span.base & ~(gran_ - 1);
        const std::uintptr_t hi = align_up_(span.end(), gran_);
        bool wait_fail = false;
        for (std::uintptr_t g = lo; g < hi && !wait_fail; g += gran_) {
            const long gi = gindex_(g);
            if (gi < 0) continue;   // cannot happen inside our chunks
            Granule& gr = granules_[static_cast<std::size_t>(gi)];
            if (gr.quarantined) {
                unwind_locked();
                res.fail   = Fail::poisoned;
                res.reason = Reason::poisoned;
                return res;
            }
            switch (gr.state) {
                case GState::mapped:
                    ++gr.refs;
                    reffed.push_back(static_cast<std::size_t>(gi));
                    break;
                case GState::committing:
                    // A peer is mid-commit on this granule. NEVER wait here:
                    // the old in-place wait released mu_ with THIS span half
                    // classified, and a concurrent self-trim could steal our
                    // not-yet-visited granules — its stale cuMemUnmap then
                    // landed on the mapping we published moments later
                    // (audit CRITICAL). Unwind fully, wait for the peer's
                    // publish with nothing of ours exposed, retry the
                    // attempt from a clean slate.
                    wait_fail = true;
                    break;
                case GState::draining:
                    // A harvester/trim claimed this granule and its cuMemUnmap
                    // has not landed yet. Treating it as unmapped here was the
                    // VA-reuse window: this thread would cuMemCreate+cuMemMap
                    // over the still-live mapping, the driver rejects the
                    // double-map, and the ask failed to its own ladder for no
                    // real reason. Same discipline as committing: unwind,
                    // nap, retry — the claimant flips it to unmapped the
                    // moment its unmap returns.
                    wait_fail = true;
                    break;
                case GState::unmapped:
                    set_gstate_(gr, GState::committing, "classify");
                    ++gr.refs;
                    reffed.push_back(static_cast<std::size_t>(gi));
                    need_commit.push_back({static_cast<std::size_t>(gi), g});
                    break;
            }
        }
        if (wait_fail) {
            // Keep the VA through the nap: the peer holds a boundary
            // granule, not our address space, and re-taking a window per
            // nap made the retry chase the packing frontier forever.
            unwind_locked(/*keep_va=*/true);
            commit_cv_.notify_all();
            if (++wait_retries > 32) {
                static std::atomic<std::uint64_t> n{0};
                const auto k = n.fetch_add(1, std::memory_order_relaxed);
                if (k < 8 || (k & 0xFFu) == 0)
                    spdlog::warn("[vmm] dev={} REFUSED {} MiB: peer commits "
                                 "kept the span busy through {} retries "
                                 "(occurrence {})",
                                 device_, bytes >> 20, wait_retries, k + 1);
                va_give_clean_locked_(kept_span.base, kept_span.bytes);
                live_spans_.erase(kept_span.base);
                va_live_bytes_ -= std::min(va_live_bytes_, kept_span.bytes);
                have_kept = false;
                const bool dead = abandoned();   // one sample for both fields
                res.reason = dead ? Reason::poisoned : Reason::peer_busy;
                // POISONED, NOT commit_oom, IF THE DEVICE DIED UNDER US —
                // the same conversion the four rung terminals carry, which
                // this fifth terminal was missed by. A device abandoned
                // mid-ladder with a leaked draining granule under the kept
                // span spins the 32 naps and then exited as OOM -> the shim
                // threw "CUDA out of memory" -> the runner retried once onto
                // the dead card. One wasted retry and a mislabelled log; the
                // typed exit is the fix, same as its siblings.
                res.fail = dead ? Fail::poisoned : Fail::commit_oom;
                return res;
            }
            // Bounded nap for the peer's publish — with NOTHING of ours
            // held: no refs, no VA, no COMMITTING claims. A FIXED 100 ms nap,
            // not a wakeable wait: the predicate below is deliberately
            // `false`, so a notify only re-arms the wait and the timeout
            // alone ends it. (This comment's first cut claimed "any publish
            // wakes us" — wrong: wait_for re-waits while its predicate is
            // false, so a publish never shortens the nap.) That is fine; the
            // retry re-classifies from scratch, and the cap above bounds the
            // total at 32 naps.
            // R1 NOTE: this wait is on an IN-FLIGHT DRIVER CALL landing (a
            // peer's MemCreate/MemMap publish), not on another lane freeing
            // memory — the ruling outlaws waiting for frees, and this is not
            // one.
            const auto nap0 = std::chrono::steady_clock::now();
            commit_cv_.wait_for(lk, std::chrono::milliseconds(100),
                                [] { return false; });
            nap_wait_ms +=
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - nap0).count();
            retry_attempt = true;
        }

        if (!wait_fail) {
            // ZERO NEW PHYSICAL MEMORY: served entirely from mapped
            // granules. This return must precede the budget check — an
            // allocation that commits nothing cannot violate any budget,
            // but the squeeze can push eff_budget below an already-admitted
            // footprint, and running the check anyway turned the pass-1 hot
            // path into spurious commit_ooms exactly during the foreign-
            // pressure windows it exists to survive (audit CRITICAL).
            if (need_commit.empty()) {
                allocs_.fetch_add(1, std::memory_order_relaxed);
                allocs_zero_call_.fetch_add(1, std::memory_order_relaxed);
                res.fail = Fail::ok; res.span = span;
                return res;
            }

            // Budget ledger (TOCTOU-closed): count what this alloc will
            // create fresh. Pool pops convert pool_held -> committed (net
            // zero). The squeeze term is the watchdog's live foreign-
            // pressure measurement (2.2.e): committed demand yields to a
            // foreign consumer instead of fighting it 5 s at a time over
            // the fence.
            const std::size_t need_bytes  = need_commit.size() * gran_;
            const std::size_t stash_bytes = stash.size() * gran_;
            const std::size_t stash_cover = std::min(stash_bytes, need_bytes);
            const std::size_t pool_can_cover =
                std::min(pool_.size() * gran_, need_bytes - stash_cover);
            need_new_bytes = need_bytes - stash_cover - pool_can_cover;
            const std::size_t eff_budget =
                budget_ - squeeze_.load(std::memory_order_relaxed);
            // need_new == 0 commits NOTHING NEW to the driver (stash/pool
            // pops are driver-held either way) — same principle as the
            // zero-commit fast path above, and what makes a stash-funded
            // retry deterministic instead of re-losing the budget race to
            // a peer's commit storm.
            //
            // stash_outstanding_ (ALL callers' stashes) AND harvest_inflight_
            // (bytes a peer's harvest or trim debited from the ledger but has
            // not yet handed back to the driver), not just ours: both are real
            // driver-held bytes that no other counter in this sum sees.
            if (need_new_bytes > 0 &&
                committed_bytes_ + in_flight_bytes_ + pool_.size() * gran_ +
                    stash_outstanding_.load(std::memory_order_relaxed) +
                    harvest_inflight_.load(std::memory_order_relaxed) +
                    need_new_bytes > eff_budget) {
                unwind_locked(/*keep_va=*/true);
                commit_cv_.notify_all();
                budget_short = true;   // fall to the self-trim rung below
            } else {
                // FRESH bytes plus the stash pops Phase B is about to make —
                // both known exactly here, under the mu_ hold Phase A already
                // has, so Phase B's stash takes stay lock-free as designed.
                // (An earlier form charged each stash take under its own mu_
                // acquisition: 663 lock round-trips on a 1326 MiB fill, on the
                // lock stats() holds for its full granule walk.) The instant
                // between this charge and stash_take's decrement double-counts
                // those bytes, which errs conservative, exactly as StashDrain
                // does. Pool pops are charged one at a time in Phase B under
                // the lock they already take, because the pool is shared and
                // its size here is only a prediction.
                const std::size_t stash_pops =
                    std::min(stash.size(), need_commit.size()) * gran_;
                in_flight_bytes_ += need_new_bytes + stash_pops;
                inflight_charged  = need_new_bytes + stash_pops;
            }
        }
    }

    // mu_ is released here; bill the nap(s) before retrying the attempt.
    if (nap_wait_ms > 0 && g_idle_wait_notify != nullptr)
        g_idle_wait_notify(nap_wait_ms);
    if (retry_attempt) continue;

    if (budget_short) {
        rung_entries_.fetch_add(1, std::memory_order_relaxed);
        // PROGRESS STOLEN IS NOT PROGRESS SPENT. The exclusion window
        // (ex_lo/ex_hi below) stops THIS call's own harvest from eating the
        // granules it is retrying against, and it is the only thing doing that
        // job now that f32a23f deleted the 256 MiB pooled margin. It says
        // nothing to anyone else: after unwind_locked(keep_va=true) the kept
        // span's granules are mapped, refs==0, unpinned and unquarantined —
        // ordinary Tier A candidates for a peer lane's rung, the fence
        // watchdog's trim(), and yield_to_driver(), none of which can see our
        // window. The rung's unmap loop runs OUTSIDE mu_ by design (~0.02 ms a
        // granule), so that window is milliseconds wide and widest exactly when
        // the card is tight enough for a peer to want it.
        //
        // When a peer takes one, the retry re-classifies it as unmapped:
        // need_commit GROWS, the stash sized from the previous need_commit no
        // longer covers it, and need_new_bytes goes positive again. The rung
        // then re-harvests the difference and converges — but it has BURNED a
        // trim_attempt to stand still, and two attempts is the whole ladder.
        // That is the "refused 76 MiB over, forever" shape e0e9ae1 documented,
        // reached by a route the margin deletion's measurement did not cover:
        // the margin papered over the PEER case as well as the self case, and
        // only the self case was measured before it went.
        //
        // So: growth in need_commit between two rung entries is a harvest
        // taking granules out of the window, and an attempt spent on that is
        // refunded. USUALLY A PEER'S, but not provably — the window is pinned
        // VA in live_spans_ so nothing carves over it, our own unwind puts its
        // committing granules back exactly as it found them, and a quarantine
        // would have exited via Fail::poisoned in classify, yet one
        // SELF-INFLICTED route remains: the DRIVER rung below harvests with
        // NO exclusion window, deliberately ("our own window's included"), so
        // budget rung -> Phase B MemCreate refusal -> driver rung -> budget
        // rung on ONE thread re-classifies granules this thread itself just
        // unmapped. Reachable wherever a driver shortfall is — a single-lane
        // card with zero peers included, so do not chase "peer theft" there.
        // The refund is the right response either way, and conservatively
        // bounded (<= 4), like reclaim_now()'s refund, so a peer starving us
        // in a tight loop still terminates — and so does the self-route.
        if (have_prev_need && need_commit.size() > prev_rung_need_g &&
            trim_attempts > 0 && theft_refunds < 4) {
            --trim_attempts;
            ++theft_refunds;
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            if (k < 8 || (k & 0xFFu) == 0)
                spdlog::info("[vmm] dev={} budget rung: retry window lost {} "
                             "granule(s) to a concurrent harvest — usually a "
                             "peer's, or our own driver rung's no-exclusion "
                             "pass ({} -> {}); refunding the self-trim "
                             "(refund {} of 4, occurrence {})",
                             device_, need_commit.size() - prev_rung_need_g,
                             prev_rung_need_g, need_commit.size(),
                             theft_refunds, k + 1);
        }
        prev_rung_need_g = need_commit.size();
        have_prev_need   = true;
        // SELF-TRIM RUNG. The budget is spoken for but much of it can be
        // committed-IDLE (lazy decommit): unmap the oldest idle granules to
        // fund exactly this commit, pool their handles, retry. Without this
        // rung the space refused a 1739 MiB ask while holding 24 GiB idle —
        // incident class 1 reborn one layer down.
        if (trim_attempts >= 2 || capture_gate_up()) {
            // Trims exhausted is not the end: immediate reclaim has ITS OWN
            // budget (audit HIGH on e1d6a9f — two partial harvests used to
            // starve the wait entirely and refuse with reclaim_rounds still 0).
            // FENCE-BLOCKED TEST, THE SAME ONE THE victims.empty() TERMINAL
            // BELOW RUNS — AND IT RUNS BEFORE reclaim_now (round-6 audit;
            // see fence_gate). Two rungs that each harvested a Tier-A
            // trickle while the bulk of idle sat under fresh vacate fences
            // reach THIS terminal, and an unconditional Reason::budget here
            // is capacity => torch-eligible: a torch kills peers to drain
            // the very lanes whose events will lift the fence (round-9
            // audit; the second-most-common budget exit fleet-wide).
            // Computed BEFORE drop_kept so the ask's own pinned window is
            // excluded, as the harvest did. The bar is the LIVE net
            // shortfall (need minus stash), never Phase A's need_new_bytes,
            // which can be 0 after a peer raided the pool.
            const std::size_t short_now =
                (need_commit.size() > stash.size()
                     ? need_commit.size() - stash.size() : 0) * gran_;
            bool fence_blocked = fence_gate(short_now);
            if (!fence_blocked) {
                if (reclaim_now()) { trim_attempts = 0; continue; }
            }
            // Recomputed for the log line (the reclaim's freed==0 branch may
            // have swept again); the decision above stands.
            const std::size_t fenced_now = fenced_idle_now_(have_kept, kept_span);
            fence_blocked = fence_blocked || (short_now > 0 && fenced_now >= short_now);
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            if (k < 16 || (k & 0x3Fu) == 0) {
                std::lock_guard<std::mutex> lk(mu_);
                const auto& hr = last_harvest_reject_;
            spdlog::warn("[vmm] dev={} harvest scanned {} granule(s), took none: "
                         "not_mapped={} refs={} pins={} quarantined={} fenced={} "
                         "wrong_band={} excluded={}",
                         device_, hr.scanned, hr.not_mapped, hr.refs, hr.pins,
                         hr.quarantine, hr.fenced, hr.band, hr.excluded);
            spdlog::warn("[vmm] dev={} REFUSED {} MiB: BUDGET after {} "
                             "self-trims and {} reclaim round(s) — committed={} "
                             "MiB inflight={} MiB pool={} MiB stash={} MiB "
                             "(all {} MiB) need_new={} MiB short_now={} MiB "
                             "squeeze={} MiB budget={} MiB fenced={} MiB{}{} "
                             "(occurrence {})",
                             device_, bytes >> 20, trim_attempts, reclaim_rounds,
                             committed_bytes_ >> 20, in_flight_bytes_ >> 20,
                             (pool_.size() * gran_) >> 20,
                             (stash.size() * gran_) >> 20,
                             stash_outstanding_.load(std::memory_order_relaxed) >> 20,
                             need_new_bytes >> 20, short_now >> 20,
                             squeeze_.load(std::memory_order_relaxed) >> 20,
                             budget_ >> 20, fenced_now >> 20,
                             fence_blocked ? " => FENCE-BLOCKED" : "",
                             capture_gate_up() ? " CAPTURE-GATED" : "", k + 1);
            }
            drop_kept();
            const bool dead = abandoned();   // one sample for both fields
            res.reason = dead               ? Reason::poisoned
                       : capture_gate_up()  ? Reason::capture_gated
                       : fence_blocked      ? Reason::fence_blocked
                                            : Reason::budget;
            // POISONED, NOT commit_oom, IF THE DEVICE DIED UNDER US. The
            // Fail::poisoned exit added after Phase C only covers asks that
            // reach Phase B; these four rung-terminal refusals sit EARLIER in
            // the ladder and can be reached without ever getting there — and a
            // rung can spin for 2 trim_attempts of driver-call-bounded
            // immediate reclaim — no sleep component remains (R1) — yet a
            // slow eviction chain is still room for main.cpp's 120 s lane
            // deadline to abandon the device mid-loop. Returning commit_oom
            // there hands the shim a c10::OutOfMemoryError carrying the exact
            // text "CUDA out of memory", which is what the runner's is_oom
            // classifier keys on — i.e. the ask gets RETRIED onto a dead
            // device, the one thing the poisoned exit exists to prevent.
            res.fail = dead ? Fail::poisoned
                                   : Fail::commit_oom;   // genuine, or capture
            return res;
        }
        // BATCHED (the per-ask form was a driver-call storm: 12,906
        // self-trim events grinding 516k granules through release/recommit
        // in four minutes, because an eviction leaves its granules
        // committed-IDLE and every next ask paid the ledger down one ask
        // at a time). ONE harvest funds the whole ask, so the ask remaps at
        // one call per granule instead of create+map. It no longer funds a
        // pooled margin for its successors — see the sizing note below.
        //
        // RE-PLACEMENT IS NOT NEW PHYSICAL, so this rung RELEASES only the
        // ledger's genuine excess and never the ask. Proof, from the budget
        // check above (it is guarded by "need_new_bytes > 0 &&", and
        // need_new = need_bytes - stash_cover - pool_can_cover):
        //
        //   RELEASE a victim -> committed -= gran, so held -= gran.
        //   STASH   a victim -> committed -= gran, stash_outstanding += gran,
        //                       so held is UNCHANGED, but stash_cover
        //                       += gran, so need_new -= gran.
        //   POOL    a victim -> committed -= gran, pool += gran, so held is
        //                       UNCHANGED, but pool_can_cover += gran, so
        //                       need_new -= gran.
        //
        // All three move (held + need_new) down by exactly one granule. The
        // release therefore contributes NOTHING to this ask's progress that
        // stashing or pooling does not contribute more cheaply — it merely
        // guarantees a matching MemCreate later for the same bytes. Sizing
        // the overshoot as held + ask + 64 MiB made every ask on a card
        // parked at its ceiling hand ~ask+64 MiB back to the driver and take
        // it straight back: measured on maltose 2026-08-28 (boot 21:14,
        // 82,177 rung entries in 124 min = 11/s process-wide across 9 cards)
        // as lines like "dev=4 ... 177 granule(s) harvested for a 87 MiB ask
        // — 38 released, 11 stashed, 128 pooled" and, on a thin idle set,
        // "dev=5 ... 29 granule(s) harvested for a 288 MiB ask — 29
        // released, 0 stashed, 0 pooled", where the release slice consumed
        // the entire harvest and the ask funded nothing of itself at all.
        // Glucose runs the same rung 29,697 times per boot with the same
        // shape ("332 harvested ... 237 released, 95 stashed, 0 pooled").
        //
        // held > eff is now the ONLY authority to release, and it is
        // non-zero exactly when the squeeze rose under an already-admitted
        // footprint — memory that genuinely must go back. That case still
        // converges in one rung, and it converges more precisely than
        // before because it releases the excess and not a byte more.
        //
        // WHAT THIS REPLACED, AND WHY THAT SLACK IS NOW OBSOLETE. The removed
        // sizing was `held + need_new_bytes + 64 MiB`, added deliberately by
        // e0e9ae1 against a live failure: "BUDGET after 2 self-trims ...
        // need_new=80 refused 76 MiB over, forever". That was NOT re-base
        // debris, and deleting it without this note would leave the next
        // reader to rediscover the hard way why it existed.
        //
        // It was a workaround for a precondition that no longer holds. At
        // e0e9ae1's time the budget check was UNGUARDED, so driving need_new
        // to zero did not admit the ask — `held` alone still had to sit under
        // eff, and pooling leaves held invariant. Releasing exactly held-eff
        // parked the sum AT eff and eff+80 > eff refused, forever. Releasing
        // more was the only lever it had. 2f5d3b5 then added the
        // `need_new_bytes > 0 &&` guard at the head of that check, and 50c4683
        // pinned the VA window across retries. With both in place a full
        // harvest stashes the entire shortfall, the retry computes
        // need_new == 0 BEFORE the check (stash_cover/pool_can_cover are
        // resolved upstream of it), and the check is short-circuited outright
        // — held becomes irrelevant and the rung converges however close to
        // eff the card sits. The short-harvest case is unchanged in rate:
        // release moves held by V*gran, stash moves need_new by the same
        // V*gran, so both advance identically — the stash just costs two
        // driver calls per granule where the release costs four.
        // CLAIM BEFORE THE HARVEST, not after: once harvest_idle_locked_ has
        // taken the granules there is no legal way back to MAPPED, so a gate
        // that rises mid-rung cannot be honoured by bailing later.
        DriverClaim claim(*this);
        if (!claim) { ++trim_attempts; continue; }   // gate rose; bounded by the
                                                     // trim_attempts >= 2 exit
        std::size_t overshoot_g = 0;
        std::size_t need_g      = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const std::size_t eff =
                budget_ - squeeze_.load(std::memory_order_relaxed);
            // + all outstanding stashes (ours included): the harvest already
            // subtracted them from committed_bytes_, but they are still
            // driver-held, and sizing the overshoot without them
            // under-releases on a second trim round (audit HIGH on 2f5d3b5).
            const std::size_t held =
                committed_bytes_ + in_flight_bytes_ + pool_.size() * gran_ +
                stash_outstanding_.load(std::memory_order_relaxed);
            overshoot_g = held > eff ? (held - eff + gran_ - 1) / gran_ : 0;
            // THE 256 MiB POOLED MARGIN IS DELETED. Its own comment asked for
            // exactly one thing before it was touched — "re-tuning it is a
            // separate change that needs its own measurement, not a rider on a
            // release fix" — so here is the measurement, taken on maltose over
            // the 2026-09-02 run (boot 09:09, sampled at 19:43, 10.5 h):
            //
            //   - 403,457 budget-rung entries. EVERY sampled line reads
            //     "0 released" and "128 pooled": the margin is 128 of the ~180
            //     granules an average harvest takes, i.e. ~71% of all harvest
            //     work, for asks whose own need is a handful of granules
            //     ("160 granule(s) harvested for a 64 MiB ask — 0 released,
            //     32 stashed of 32 wanted, 128 pooled").
            //   - The margin does not survive to be spent. pool= reads 0 MiB
            //     on 7 of the 9 devices in the same census line that reports
            //     the rung count, and the fence watchdog logged
            //     "trim: released 256 MiB pooled + 0 MiB idle" 4,577 times in
            //     the same window — it releases the margin the rung just
            //     minted, so the next ask finds pool_can_cover == 0 and pays
            //     its own rung anyway.
            //   - The rung rate it was supposed to suppress did not fall:
            //     ~10.7/s process-wide here against the 11/s this file's own
            //     comment records from 2026-08-28, before the margin's effect
            //     could have been felt.
            //
            // So it bought nothing and cost two unmaps plus a later map per
            // margin granule, on the shared driver lock, ~400k times.
            //
            // WITHOUT IT THE RUNG STILL CONVERGES IN ONE ROUND, and that is
            // the property that mattered. Harvesting exactly need_new stashes
            // exactly need_new (nothing reaches the pool branch), and because
            // 50c4683 pins the VA window across the retry, need_commit is
            // unchanged on the retry, so stash_cover grows by precisely the
            // shortfall and the "need_new_bytes > 0 &&" guard (2f5d3b5)
            // short-circuits the budget check outright. The margin was never
            // what made trim -> stash -> retry deterministic; those two were.
            //
            // NOT the 64 MiB slack. That is a DIFFERENT constant, removed by
            // 2f5d3b5 + 50c4683, and the note recording why it existed is
            // above and stays there. Do not conflate them.
            //
            // The DRIVER rung's margin at the other harvest site is NOT
            // deleted — see the note there. It is not the same constant doing
            // the same job.
            need_g = (need_new_bytes + gran_ - 1) / gran_;
        }
        std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> victims;
        {
            std::lock_guard<std::mutex> lk(mu_);
            // EXCLUDE OUR OWN PINNED RETRY WINDOW (see harvest_idle_locked_'s
            // header comment). have_kept is always true here: the budget
            // check reached this rung through unwind_locked(keep_va=true).
            // The range is granule-aligned outward so a boundary granule
            // half-covered by the window is protected too.
            const std::uintptr_t ex_lo =
                have_kept ? (kept_span.base & ~(gran_ - 1)) : 0;
            const std::uintptr_t ex_hi =
                have_kept ? align_up_(kept_span.end(), gran_) : 0;
            const std::size_t want_g = overshoot_g + need_g;
            // span_atomic=TRUE: this rung's disposition loop below stashes the
            // ask's own need and POOLS the rest, so a Tier B overshoot stays
            // ours as remap fuel rather than going back to the driver. It is the
            // one consumer for which the whole-span rule is the better trade.
            //
            // TIER A CARD-WIDE BEFORE ANY TIER B. The combined-call form
            // (own A+B, then peer A+B) consumed the asking band's VACANCIES
            // before the peer's dead granules: a durable ask on a video card
            // with a vacated DiT slot (Tier B, ~12 GiB) and a momentarily
            // empty durable Tier A took the slot WHOLE while the workspace
            // band held gigabytes of idle backing nothing — condemning a
            // reclaimable video resident to a multi-second cold PCIe reload
            // for the sake of disposable scratch, on hosts where VIDEO COMES
            // FIRST. Vacancies are genuinely last now: own-A -> peer-A ->
            // own-B -> peer-B. This also makes Tier B's "reached only when
            // no granule on the card backs nothing" comment TRUE for the
            // rungs instead of aspirational.
            //
            // THE CROSS-BAND ESCAPE, ARMED ON THIS RUNG TOO. Only after our
            // own band came up empty, and only for what it could not cover.
            // Confining it to the driver rung would refuse an accepted job
            // while the card held idle memory — see harvest_peer_locked_.
            // OUR WINDOW IS EXCLUDED FROM THE CROSSING TOO. Dormant by the
            // header's three-step argument; passed anyway so no future change
            // to where a kept span's VA can sit re-opens the theft the refund
            // above exists to survive. xband can now count up to TWICE per
            // rung entry (a Tier A crossing and a Tier B crossing are separate
            // calls); main.cpp's census comment carries the reading.
            std::size_t got = harvest_idle_locked_(want_g, band, ex_lo, ex_hi,
                                                   true, kTierA, victims);
            if (got < want_g)
                got += harvest_peer_locked_(want_g - got, band, ex_lo, ex_hi,
                                            true, kTierA, victims);
            if (got < want_g)
                got += harvest_idle_locked_(want_g - got, band, ex_lo, ex_hi,
                                            true, kTierB, victims);
            if (got < want_g)
                (void)harvest_peer_locked_(want_g - got, band, ex_lo, ex_hi,
                                           true, kTierB, victims);
        }
        if (victims.empty()) {
            // RELEASE THE CLAIM BEFORE THE ESCAPES. Everything below this line
            // is either a nested claim of its own (raid_pool takes one) or a
            // the immediate-reclaim hook, which makes driver calls of its
            // OWN. Holding our claim across that is exactly the
            // pattern the Phase-B site fixes with its "MUST be released HERE"
            // note, and it was never applied to the two rung-local claims:
            // g_cumem_active would read non-zero for half a second with nothing
            // in flight, so a capture landing in that window logs a FALSE
            // "capture gate raised with N cuMem batch(es) still in flight" and
            // the exposure the DriverClaim design promises to bound —
            // "one driver-call batch already in flight" — becomes a whole wait.
            claim.release();
            // Zero idle is usually a WINDOW, not a state: mid-stage every
            // granule is reffed by live transients, and the stage boundary
            // that frees thousands of them is milliseconds away (measured
            // live 2026-08-26 05:38: a 20 MiB ask refused here while the
            // same log line printed idle=3208 MiB — idle that had appeared
            // between the harvest and the print). Two escapes before
            // refusing, neither legal under capture:
            //
            //  (1) RAID THE POOL. Pooled handles are unmapped physical
            //      memory we are holding for reuse; releasing them both
            //      lowers the budget sum and hands the driver real bytes.
            //  (2) IMMEDIATE RECLAIM (reclaim_now). This used to be a
            //      bounded 3x100 ms wait on idle_cv_ for the stage boundary;
            //      owner ruling R1 (no waiting after acceptance) replaced it
            //      with eviction. idle_cv_/idle_epoch_ still exist and are
            //      still notified, but NOTHING waits on them today — see the
            //      note at their declaration.
            if (!capture_gate_up()) {
                // Sized by the NET shortfall (need_new_bytes: need minus what
                // the stash and pool already cover — audit HIGH on 62f41b1:
                // need_commit.size() is the ask's TOTAL span, and with a
                // partially-filled stash from an earlier round that over-
                // released up to 2.5x again), same derivation as need_g above.
                //
                // KNOWN NULL FOR THIS ASK'S OWN ADMISSION, kept deliberately
                // (r1 audit): at this rung budget_short implies pool < need −
                // stash, so every released handle was coverable — the pool
                // term falls by X while need_new rises by exactly X and the
                // admission sum is provably unchanged. What it buys is for
                // OTHERS: real bytes to the driver and a smaller sum for
                // peers whose own need the pool over-covered. It burns one
                // trim_attempt and MemRelease/MemCreate churn for that; on
                // the DRIVER rung the same escape is load-bearing (the
                // driver genuinely needs bytes back). Removing it here is a
                // separate measured change, not a rider on an audit fix.
                if (raid_pool((need_new_bytes + gran_ - 1) / gran_)) { ++trim_attempts; continue; }
                // Fence gate BEFORE the reclaim (round-6): if fresh-fenced
                // idle already covers the shortfall, evicting cannot help.
                if (!fence_gate(need_new_bytes)) {
                    if (reclaim_now()) { trim_attempts = 0; continue; }   // waits do not consume trims
                }
            }
            // FENCE-BLOCKED IS NOT BUDGET. This terminal is reached with
            // victims.empty(): the harvest found nothing it may take. If the
            // card nonetheless holds idle memory at least the size of what
            // the harvest ASKED FOR (overshoot + need, not need alone) under
            // vacate fences — excluding the ask's own pinned window, which
            // the harvest excluded too — the bytes exist and the fence
            // refused; a torch would destroy peers to drain the very lanes
            // whose events will lift it. Classified apart so the runner
            // re-queues instead (the maltose 576 MiB / 8064 MiB idle /
            // driver_free 47 shape this file's own comments record).
            //
            // AGE-CEILINGED. Fences lift only when the arena's events fire;
            // a leaked event set leaves a fence armed for the process life.
            // That used to inflate a diagnostic; here it would route every
            // budget refusal on the card to byte-gate forever and disable
            // the capacity terminal on a card genuinely out of memory. A
            // fence older than 4x the audit window no longer classifies.
            // Computed BEFORE drop_kept so the window is still known, and
            // BEFORE the warn so the line carries the figure it argues from.
            const std::size_t fenced_now = fenced_idle_now_(have_kept, kept_span);
            const std::size_t asked_bytes = (overshoot_g + need_g) * gran_;
            // THE BAR IS THE ASK'S OWN SHORTFALL. What makes a torch pointless
            // is fresh-fenced idle at least the size of what THIS ask still
            // needs; the harvest's larger `asked` (overshoot + need) is
            // printed for the record but must not raise the bar — raising it
            // three ways at once (round-6) made the terminal torch-eligible
            // on a card with 6 GiB behind a fence beside a 512 MiB ask.
            const bool fence_blocked =
                need_new_bytes > 0 && fenced_now >= need_new_bytes;
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            if (k < 16 || (k & 0x3Fu) == 0)
                spdlog::warn("[vmm] dev={} REFUSED {} MiB: BUDGET and no idle "
                             "granule to self-trim (live/pinned, or fenced: "
                             "{} MiB{}) after {} reclaim round(s) — "
                             "need_new={} MiB asked={} MiB squeeze={} MiB "
                             "(occurrence {})",
                             device_, bytes >> 20, fenced_now >> 20,
                             fence_blocked ? " => FENCE-BLOCKED" : "",
                             reclaim_rounds, need_new_bytes >> 20,
                             asked_bytes >> 20,
                             squeeze_.load(std::memory_order_relaxed) >> 20,
                             k + 1);
            drop_kept();
            const bool dead = abandoned();   // ONE sample for both fields
            res.fail   = dead ? Fail::poisoned : Fail::commit_oom;
            res.reason = dead          ? Reason::poisoned
                       : fence_blocked ? Reason::fence_blocked
                                       : Reason::budget;
            return res;
        }
        // The overshoot slice — the ledger's GENUINE excess only, normally
        // zero — is RELEASED. The ask's own slice goes to the PRIVATE STASH
        // (pooling it lost the race to peer commit storms; see the stash
        // comment above), and the remainder is POOLED for peers' one-call
        // remaps. Disposition order is unchanged: with overshoot_g at its
        // steady-state 0 the release branch is dead and every victim flows
        // to the stash and then the pool, so `released` in the log line
        // below is now the deploy's own verification signal.
        std::size_t released = 0, stashed = 0;
        const std::size_t stash_want = need_commit.size();
        std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>>
            unmapped_ok;
        unmapped_ok.reserve(victims.size());
        for (const auto& [va, h] : victims) {
            if (abandoned()) break;   // 2.4.e
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            // Failure restores + quarantines the granule and RETAINS the
            // handle — no disposition, no drain-final for this victim.
            if (!unmap_or_restore_(va, h, "budget-self-trim")) continue;
            unmapped_ok.emplace_back(va, h);   // mapping gone; drain-final below
            // PER-VICTIM decrement in each of the three dispositions, never one
            // batch after the loop: stash_put and pool_.push_back bump counters
            // that are ALREADY terms in the admission sum, so a batch decrement
            // would double-charge every victim that lands in either.
            if (released < overshoot_g) {
                va_calls_.fetch_add(1, std::memory_order_relaxed);
                (void)a.MemRelease(h);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
                harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
                ++released;
            } else if (stash.size() < stash_want) {
                stash_put(h);                    // bumps stash_outstanding_
                harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
                ++stashed;
            } else {
                std::lock_guard<std::mutex> lk(mu_);
                pool_.push_back(h);              // bumps pool_.size()
                harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
            }
        }
        finalize_drained_(unmapped_ok, unmapped_ok.size());   // unmaps landed
        static std::atomic<std::uint64_t> trims{0};
        const auto k = trims.fetch_add(1, std::memory_order_relaxed);
        if (k < 16 || (k & 0xFFu) == 0)
            spdlog::info("[vmm] dev={} budget self-trim: {} granule(s) "
                         "harvested for a {} MiB ask — {} released, {} "
                         "stashed of {} wanted, {} pooled (occurrence {})",
                         device_, victims.size(), bytes >> 20, released,
                         stashed, stash_want,
                         unmapped_ok.size() - released - stashed, k + 1);
        ++trim_attempts;
        continue;   // retry the whole attempt
    }

    // Capture gate (WORKING_PLAN 2.8.a): no cuMem call while ANY device
    // captures. The capturing thread fails cleanly; peers wait bounded.
    if (capture_gate_up()) {
        const bool i_am_capturer =
            g_capture_owner.load(std::memory_order_acquire) == std::this_thread::get_id();
        bool cleared = false;
        if (!i_am_capturer) {
            // R1 NOTE: this waits for a CUDA-graph capture window to CLOSE
            // (an in-flight driver operation), not for another lane to free
            // memory — outside the ruling's scope. Billed to the vram-wait
            // meter (after the lock drops): up to kCaptureWaitMs of real
            // stall that used to read as compute with every overlay 0.
            const auto cw0 = std::chrono::steady_clock::now();
            {
                std::unique_lock<std::mutex> glk(g_capture_mu);
                cleared = g_capture_cv.wait_for(glk, std::chrono::milliseconds(kCaptureWaitMs),
                                                [] { return g_capture_gate.load(std::memory_order_acquire) == 0; });
            }
            if (g_idle_wait_notify != nullptr)
                g_idle_wait_notify(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - cw0).count());
        }
        if (!cleared && capture_gate_up()) {
            std::lock_guard<std::mutex> lk(mu_);
            // EXACTLY WHAT PHASE A CHARGED — never need_commit's full size.
            // When the stash covers the whole ask, inflight_charged is 0 and
            // need_commit is the whole span; subtracting the latter from a
            // counter holding the former wrapped in_flight_bytes_ to ~2^64,
            // after which every admission check on the device failed until
            // restart (round-4 audit, CRITICAL).
            in_flight_bytes_ -= std::min(in_flight_bytes_, inflight_charged);
            inflight_charged = 0;
            unwind_locked();
            // Typed on a dead device like every other terminal (the entry
            // guard ran before the wait; the device can die during it).
            const bool dead = abandoned();
            res.fail   = dead ? Fail::poisoned : Fail::commit_oom;
            res.reason = dead ? Reason::poisoned : Reason::capture_gated;
            commit_cv_.notify_all();
            return res;
        }
    }

    // Claim the driver for Phase B. The wait above can clear the gate and then
    // lose a race to a capture that rises in the gap; retry the ladder rather
    // than downgrade a rare race to commit_oom.
    DriverClaim claim(*this);
    if (!claim) {
        // UNWIND FIRST (audit C7): the retry re-runs Phase A, which re-charges
        // in_flight for what it will commit fresh and re-marks granules
        // committing — continuing with the old charge still up leaked
        // in_flight_bytes_ and committing states on every claim-refusal,
        // permanently shrinking the budget every peer sees. Mirror the
        // capture-refusal arm above, keeping the VA (we retry with it).
        // Release EXACTLY inflight_charged, never need_commit's size — see
        // the capture arm for the wrap this caused.
        {
            std::lock_guard<std::mutex> lk(mu_);
            in_flight_bytes_ -= std::min(in_flight_bytes_, inflight_charged);
            inflight_charged = 0;
            unwind_locked(/*keep_va=*/true);
        }
        // BOUNDED on a dead device (audit follow-up): DriverClaim refuses
        // FOREVER once the space is abandoned, so an unbounded retry here
        // spins the lane thread for the process's life. Exit typed — the
        // shim routes poisoned to the non-OOM device-failure path, never a
        // retry onto the dead card. A capture-window refusal stays a retry
        // (captures close), bounded by the same wait_retries cap the
        // peer-nap rung uses.
        if (abandoned() || ++wait_retries > 32) {
            drop_kept();
            const bool dead = abandoned();   // one sample for both fields
            res.fail   = dead ? Fail::poisoned : Fail::commit_oom;
            res.reason = dead ? Reason::poisoned : Reason::claim_cap;
            commit_cv_.notify_all();
            return res;
        }
        continue;
    }

    // Phase B (unlocked): drive the commits. Exact unwind on failure.
    // PROVENANCE per handle: a stash-origin handle must go BACK to the
    // stash on any failure, never to the shared pool — Phase C's unwind
    // used to donate the ask's own reserved physical to its racing peers,
    // defeating the stash exactly when a partial Phase B failure meant the
    // driver storm was at its worst (audit HIGH on 2f5d3b5/84bb914).
    struct Done { std::size_t gi; std::uintptr_t va; CUmemGenericAllocationHandle h; bool from_pool; bool from_stash; };
    std::vector<Done> done;
    done.reserve(need_commit.size());
    bool failed = false;
    std::size_t fresh_used = 0;   // bytes MemCreate'd this Phase B, vs need_new_bytes
    for (const auto& n : need_commit) {
        // 2.4.e: ZERO cuMem calls on a dead device. Checked per GRANULE, not per
        // call — abandon() runs on a poisoned context where a driver call can
        // hang, so it must never WAIT for us the way the capture gate could.
        // That bounds exposure at one in-flight call per thread, which is as
        // close to zero as a non-waiting abandon can get. The residual is stated
        // in the commit, not hidden.
        if (abandoned()) { failed = true; break; }
        CUmemGenericAllocationHandle h{};
        bool from_pool = false, from_stash = false;
        // STASH FIRST — it is this ask's reserved physical, and it needs no
        // lock: the vector is local to this call. Then the shared pool.
        if (!stash.empty()) {
            // Lock-free by design; its in_flight charge was made in Phase A
            // (stash_pops), so the take needs no ledger write here.
            h = stash_take();
            from_stash = true;
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            if (!pool_.empty()) {
                h = pool_.front(); pool_.pop_front(); from_pool = true;
                // Left pool_.size(): moves into in_flight, same as above.
                in_flight_bytes_ += gran_;
                inflight_charged += gran_;
            }
        }
        if (!from_pool && !from_stash) {
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            if (const CUresult rc = a.MemCreate(&h, gran_, &prop, 0);
                rc != CUDA_SUCCESS) {
                // NOTHING IS LEARNED HERE, deliberately. This site fires on the
                // ladder's ordinary driver rung — 4,097 times in 5.9 h on
                // maltose against 16 refusals the ladder could not ultimately
                // serve, a 256:1 ratio — and the holding it would report is one
                // the ledger, and therefore the floor itself, has already
                // fenced. Feeding that back was d4b73ac's ratchet; see the note
                // on note_mem_create_grant in vmm_space.hpp.
                //
                // "Learned" means fed into policy. RECORDED is different, and
                // it was not: no site in Phase B named the call that failed
                // or its rc, so a map failure and a real shortfall wore the
                // same "DRIVER refused" label and got the same medicine.
                fail_call = DrvCall::create; fail_rc = rc;
                note_drv_fail_(DrvCall::create, rc, n.va, n.gi, "fresh");
                failed = true; break;
            }
            physical_bytes_.fetch_add(gran_, std::memory_order_relaxed);
            // The driver just served this much: raise the proven ceiling.
            note_mem_create_grant();
            // A FRESH CREATE BEYOND PHASE A's PREDICTION. need_new_bytes was
            // sized under mu_ with pool_can_cover counted; the pool is shared
            // and a peer's raid or Phase B can empty it before we pop, so
            // this granule was costed as pool-covered and is now driver-
            // created and in no ledger term. Charge it here so a peer's
            // budget check cannot under-read held by exactly this much (the
            // StashDrain window, reopened from the other side).
            fresh_used += gran_;
            if (fresh_used > need_new_bytes) {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_bytes_ += gran_;
                inflight_charged += gran_;
            }
        }
        va_calls_.fetch_add(1, std::memory_order_relaxed);
        if (const CUresult rc = a.MemMap(n.va, gran_, 0, h, 0);
            rc != CUDA_SUCCESS) {
            fail_call = DrvCall::map; fail_rc = rc;
            note_drv_fail_(DrvCall::map, rc, n.va, n.gi,
                           from_stash ? "stash" : from_pool ? "pool" : "fresh");
            // THE HANDLE THAT FAILED TO MAP IS RELEASED, WHATEVER ITS
            // PROVENANCE. It used to go back where it came from — stash or
            // pool — and both drain to the shared pool, so if the failure was
            // a property of the handle it circulated forever and poisoned
            // every later ask that popped it; and if the failure was a
            // property of the VA, recycling the handle still bought nothing.
            // The ledger is consistent either way: a stash take already
            // debited stash_outstanding_, a pool pop already shrank
            // pool_.size(), and this granule's in_flight charge is released
            // in Phase C with the rest. cuMemRelease on an unmapped handle is
            // the ordinary path. physical_bytes_ falls by one granule for all
            // three provenances — every handle here was counted at create.
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            (void)a.MemRelease(h);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
            failed = true; break;
        }
        done.push_back({n.gi, n.va, h, from_pool, from_stash});
    }
    // One SetAccess per contiguous run of newly mapped granules (2.5.b).
    // Set `failed`, do NOT merely skip: skipping would leave failed == false and
    // Phase C would PUBLISH these granules as GState::mapped with access never
    // granted — a deliberate state-machine lie, in a file that just grew
    // transition tripwires to catch exactly that.
    if (abandoned()) failed = true;
    if (!failed && !done.empty()) {
        std::size_t run_start = 0;
        for (std::size_t i = 1; i <= done.size(); ++i) {
            const bool brk = (i == done.size()) ||
                             (done[i].va != done[i - 1].va + gran_);
            if (brk) {
                const std::uintptr_t rb = done[run_start].va;
                const std::size_t    rn = (done[i - 1].va + gran_) - rb;
                va_calls_.fetch_add(1, std::memory_order_relaxed);
                if (const CUresult rc = a.MemSetAccess(rb, rn, &acc, 1);
                    rc != CUDA_SUCCESS) {
                    fail_call = DrvCall::set_access; fail_rc = rc;
                    note_drv_fail_(DrvCall::set_access, rc, rb,
                                   done[run_start].gi, "run");
                    failed = true; break;
                }
                run_start = i;
            }
        }
    }

    // Phase C.0 (UNLOCKED, failure path only): tear down what we mapped BEFORE
    // taking mu_. This removes the file's ONLY cuMemUnmap-under-mu_, which the
    // hard rule at the top of this file forbids outright and which an exhaustive
    // grep of `a.Mem` confirms was the sole such site.
    //
    // Safe to do unlocked: these granules are still COMMITTING, so classify
    // unwinds and naps on them and harvest skips them — no peer can reach them,
    // and there is no window to race. The rest of the rollback (stash_put /
    // pool_ push, set_gstate_, handle clear) is pure table work and stays under
    // mu_ below.
    std::vector<char> unmap_failed(done.size(), 0);
    if (failed && !abandoned()) {
        for (std::size_t i = 0; i < done.size(); ++i) {
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            // Failure parks the granule mapped+quarantined with the handle
            // restored; the rollback below must then leave it alone.
            if (!unmap_or_restore_(done[i].va, done[i].h, "commit-rollback")) {
                unmap_failed[i] = 1;
                // The kept window now holds a QUARANTINED granule. Re-
                // classifying that window on the next iteration exits
                // Fail::poisoned ("device is going offline") for a healthy
                // card. Take fresh VA on the retry, exactly as the map-
                // failure rung does for the same hazard; the theft-refund
                // comparison assumes the same window and is invalidated
                // (round-9 audit; the create-failure path is the one that
                // actually coincides with driver distress).
                force_fresh_va   = true;
                have_prev_need   = false;
                prev_rung_need_g = 0;
            }
        }
    }

    // Phase C (locked): publish or unwind, exactly.
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Exactly what this iteration charged (Phase A fresh bytes plus one
        // granule per stash/pool pop in Phase B) — never need_commit's full
        // size, which over-released whenever Phase B stopped early.
        in_flight_bytes_ -= std::min(in_flight_bytes_, inflight_charged);
        if (!failed) {
            for (const auto& d : done) {
                Granule& gr = granules_[d.gi];
                set_gstate_(gr, GState::mapped, "commit-publish");
                gr.handle = d.h;
            }
            committed_bytes_ += done.size() * gran_;
            if (committed_bytes_ > committed_peak_)
                committed_peak_ = committed_bytes_;
        } else {
            // Unmap what we mapped; handles go back WHERE THEY CAME FROM —
            // stash-origin to the stash (still ours for the retry), the
            // rest to the shared pool. Then the exact ref/VA unwind.
            for (std::size_t i = 0; i < done.size(); ++i) {
                const auto& d = done[i];
                // The MemUnmap for these ran in Phase C.0, unlocked. A victim
                // whose unmap FAILED is already parked mapped+quarantined with
                // its handle restored — recycling its handle here is the
                // one-page-two-VAs primitive.
                if (unmap_failed[i]) continue;
                // PROVENANCE (maltose storm 2026-09-01): freshly-created
                // handles are THIS ask's reserved physical — pooling them
                // handed them to peers' raids, so the retry re-created every
                // granule from the driver's empty free list (the same
                // rationale the stash comment above states for from_stash).
                // from_pool handles go back to the pool, restoring the pop;
                // StashDrain returns the stash to the pool on exit, so
                // nothing leaks either way.
                if (!d.from_pool) stash_put(d.h);   // from_stash restores its
                                                    // take; fresh handles are
                                                    // this ask's reserved
                                                    // physical (raid-proof)
                else              pool_.push_back(d.h);   // restores the pop
                set_gstate_(granules_[d.gi], GState::unmapped, "commit-rollback");
                granules_[d.gi].handle = {};
            }
            unwind_locked(/*keep_va=*/true);   // driver rung may retry here
        }
        // ONE OF TWO SITES THAT CAN RAISE committed + pool. The publish branch
        // grows committed by the freshly created granules; the rollback branch
        // grows the pool by those same handles without a publish.
        //
        // THE OTHER IS StashDrain's destructor, and an earlier version of this
        // comment claimed this was the ONLY site and was wrong. It dismissed
        // StashDrain as "moves bytes a harvest already debited" — true, but the
        // debit came out of committed_bytes_ while the bytes then sat in
        // stash_outstanding_, which is NOT a term in committed + pool, so
        // pushing them to the pool genuinely raises the sum. See the update
        // there.
        //
        // The rest of the file really is non-increasing in the sum: harvest
        // dips then refills at or below its pre-value, the raid restore undoes
        // its own swap, the from_pool push-back restores its own pop, and trim
        // only decreases. Do NOT scatter further copies into the pool push
        // sites — those cannot raise it.
        {
            const std::size_t reserved_now =
                committed_bytes_ + pool_.size() * gran_;
            if (reserved_now > reserved_peak_) reserved_peak_ = reserved_now;
        }
    }
    commit_cv_.notify_all();
    // MUST be released HERE: the driver rung below runs the immediate-
    // reclaim hook, which makes driver calls of its own; holding the claim
    // across that would keep g_cumem_active non-zero — and a capture warning
    // firing — for that whole time.
    claim.release();

    // A DEVICE THAT DIED MID-ALLOC EXITS TYPED, NOT AS OOM. commit_oom is
    // converted by the shim into a c10::OutOfMemoryError that feeds the runner's
    // RETRY ladder, and retrying onto a dead device is the one thing that must
    // not happen. Fail::poisoned is the non-OOM device-failure code that drives
    // the offline/abandon path, and the arena already excludes it from both
    // retry paths.
    //
    // FIRES ON THE SUCCESS PATH TOO, deliberately: an alloc that fully published
    // on a device that died mid-call must still not hand the span back. It leaks
    // with the context, by contract (2.4.e).
    if (abandoned()) {
        drop_kept();
        res.fail   = Fail::poisoned;
        res.reason = Reason::poisoned;
        return res;
    }

    if (failed && fail_call != DrvCall::create) {
        // NOT A SHORTFALL. MemMap or MemSetAccess refused with the bytes
        // already in hand — the driver has the memory; something about THIS
        // mapping is wrong (a VA the ledger calls unmapped that the driver
        // still holds a mapping for, or a bad handle — the handle case is
        // now closed at the MemMap site, which releases it). The shortfall
        // rung below would raise the squeeze, raid the pool and release idle
        // granules, none of which touches the cause, and on maltose dev=8 it
        // did exactly that twice, identically, and then the card was torched
        // for nothing. Instead: drop the pinned VA window so the retry takes
        // fresh addresses, and retry ONCE. Bounded by trim_attempts like every
        // other rung; the refusal names the call and the rc, which no line in
        // this file did before.
        if (map_retries < 1) {
            // ONE retry, counted by its own counter (trim_attempts is reset
            // by reclaim_now and refunded by the theft path — see
            // map_retries' note). The kept span stays LIVE and Phase A takes
            // a different one beside it (force_fresh_va), because giving it
            // back and re-taking returned the identical block. The theft-
            // refund comparison is invalidated: it assumes the retry
            // classifies the same window, and this retry does not.
            ++map_retries;
            force_fresh_va = true;
            have_prev_need = false;
            prev_rung_need_g = 0;
            continue;
        }
        static std::atomic<std::uint64_t> nm{0};
        const auto km = nm.fetch_add(1, std::memory_order_relaxed);
        if (km < 32 || (km & 0x3Fu) == 0)
            // Reached only with map_retries >= 1, i.e. the fresh-VA retry
            // ran and failed too — the message states exactly that.
            spdlog::warn("[vmm] dev={} REFUSED {} MiB: DRIVER {} failed rc={} "
                         "with the bytes in hand — not a shortfall; retried "
                         "on fresh VA and failed again (occurrence {})",
                         device_, bytes >> 20, drv_call_name_(fail_call),
                         static_cast<int>(fail_rc), km + 1);
        drop_kept();
        // A DISTINCT Fail, not commit_oom: the arena's eviction ladder is
        // the same wrong medicine one layer up, and throw_oom classifies
        // this byte-gate by construction instead of re-measuring.
        res.fail   = Fail::map_failed;
        res.reason = Reason::map_failed;
        return res;
    }

    if (failed) {
        // The DRIVER refused MemCreate under foreign pressure. Idle
        // granules fund this — and they must be RELEASED, not pooled: a
        // pooled handle still holds its physical allocation, so pooling
        // would return zero bytes to the driver that just said no.
        if (trim_attempts >= 2 || capture_gate_up()) {
            // Same as the budget rung's gate: exhausted trims still leave
            // immediate reclaim its own progress bound (audit HIGH on e1d6a9f).
            // FENCE-BLOCKED applies to the driver rung too (round-9 audit),
            // and it is tested BEFORE the reclaim (round-6, see fence_gate):
            // when the only idle on the card sits under fresh vacate fences,
            // the bytes the driver needs back ARE those granules, and the
            // fence lifts within ~1 s of its own accord. A capacity
            // classification here torches peers to drain the streams whose
            // events would have lifted it. Same census, same age ceiling,
            // same live-shortfall bar as the budget rung; a leaked fence
            // still ages out into driver_shortfall.
            const std::size_t short_now =
                (need_commit.size() > stash.size()
                     ? need_commit.size() - stash.size() : 0) * gran_;
            bool fence_blocked = fence_gate(short_now);
            if (!fence_blocked) {
                if (reclaim_now()) { trim_attempts = 0; continue; }
            }
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            const std::size_t fenced_now = fenced_idle_now_(have_kept, kept_span);
            fence_blocked = fence_blocked || (short_now > 0 && fenced_now >= short_now);
            if (k < 16 || (k & 0x3Fu) == 0)
                spdlog::warn("[vmm] dev={} REFUSED {} MiB: DRIVER refused the "
                             "commit after {} self-trims and {} reclaim round(s) "
                             "short_now={} MiB fenced={} MiB{} (occurrence {})",
                             device_, bytes >> 20, trim_attempts, reclaim_rounds,
                             short_now >> 20, fenced_now >> 20,
                             fence_blocked ? " => FENCE-BLOCKED" : "", k + 1);
            drop_kept();
            const bool dead = abandoned();   // one sample for both fields
            res.fail   = dead ? Fail::poisoned : Fail::commit_oom;
            res.reason = dead          ? Reason::poisoned
                       : fence_blocked ? Reason::fence_blocked
                                       : Reason::driver_shortfall;
            return res;
        }
        // Claim before the harvest — same reason as the budget rung above.
        // NAMED rung_claim, not `claim`: the function-scope Phase-B claim is
        // still in scope here (already released), and a shadowing `claim` is a
        // trap for the next edit — release the wrong one and the fix silently
        // stops working.
        DriverClaim rung_claim(*this);
        if (!rung_claim) { ++trim_attempts; continue; }
        std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> victims;
        {
            // THIS MARGIN SURVIVES ITS SIBLING'S DELETION, and the difference
            // is the disposition, not the size. On the BUDGET rung every
            // margin granule is POOLED — retained physical that the fence
            // watchdog then releases, so the rung minted work for nothing
            // (measured; see the note at that site). Here every granule past
            // the ask's own need is MemRelease'd, and that release IS the
            // point: the driver has just refused a MemCreate, and handing it
            // back only the ask's own footprint returns nothing at all to the
            // consumer that is actually short.
            //
            // Measured in the same maltose window: 54,017 driver-rung entries
            // whose disposition lines read "281 idle granule(s) harvested
            // (0 stashed, 281 released)" and "148 ... (16 stashed, 132
            // released)". The released slice is real give-back under real
            // foreign pressure, not pool churn. Deleting it on a measurement
            // taken at the other rung would be the mistake this file's own
            // comment warns about.
            //
            // It is still a guessed constant, and it is still the only
            // give-back sizing this rung has: the driver reports THAT it
            // refused, never by how much. Sizing it from a measured deficit
            // needs a source of that deficit which does not exist yet.
            std::lock_guard<std::mutex> lk(mu_);
            // NO exclusion here (0,0), deliberately: the DRIVER refused. A
            // real shortfall outranks our own latency, so this rung stays
            // free to take any idle granule in the band, our own window's
            // included — exactly today's behaviour.
            const std::size_t want_g =
                need_commit.size() + (std::size_t(256) << 20) / gran_;
            // span_atomic=FALSE: everything past the ask's own need is
            // MemRelease'd below. A Tier B overshoot here would hand the driver
            // a whole 4898 MiB slot to satisfy a 256 MiB margin — ~4,900 driver
            // calls under the shared lock at the exact moment the driver has
            // just refused one, and ~4,900 more to re-buy the slot. The margin's
            // give-back is deliberately bounded at 256 MiB; the overshoot made
            // it unbounded.
            //
            // A genuine driver shortfall is a physical fact about the card,
            // and the bytes it needs back are fungible: any idle granule
            // anywhere serves it equally. Cross the bands for the remainder —
            // and, as at the budget rung, drain Tier A CARD-WIDE before
            // nibbling any vacancy: a stop-at-ask take still condemns the
            // slot it touches, so dead granules anywhere are strictly cheaper
            // than a reclaimable slot's cold reload.
            std::size_t got = harvest_idle_locked_(want_g, band, 0, 0, false,
                                                   kTierA, victims);
            if (got < want_g)
                got += harvest_peer_locked_(want_g - got, band, 0, 0, false,
                                            kTierA, victims);
            if (got < want_g)
                got += harvest_idle_locked_(want_g - got, band, 0, 0, false,
                                            kTierB, victims);
            if (got < want_g)
                (void)harvest_peer_locked_(want_g - got, band, 0, 0, false,
                                           kTierB, victims);
        }
        if (victims.empty()) {
            // Release before the escapes — same reason as the budget rung.
            rung_claim.release();
            // Same two escapes as the budget rung (see there): the pool is
            // exactly what the driver needs back after saying no, and zero
            // idle is a mid-stage window that a bounded wait outlives.
            // Nothing of ours is held here — Phase C unwound on failure.
            if (!capture_gate_up()) {
                // Sized by the NET shortfall (need_new_bytes: need minus what
                // the stash and pool already cover — audit HIGH on 62f41b1:
                // need_commit.size() is the ask's TOTAL span, and with a
                // partially-filled stash from an earlier round that over-
                // released up to 2.5x again), same derivation as need_g above.
                // Sized from LIVE terms, not Phase A's need_new_bytes (gate
                // #5 C1): at this rung the Phase C rollback may have grown
                // the stash since Phase A ran, so the stale value over-sized
                // the raid. need_commit is re-classified per pass and stash
                // is local — their difference IS the current net shortfall.
                if (raid_pool(need_commit.size() > stash.size()
                                  ? need_commit.size() - stash.size()
                                  : 0)) { ++trim_attempts; continue; }
                // Fence gate BEFORE the reclaim (round-6, see fence_gate).
                if (!fence_gate((need_commit.size() > stash.size()
                                     ? need_commit.size() - stash.size() : 0) * gran_)) {
                    if (reclaim_now()) { trim_attempts = 0; continue; }
                }
            }
            // Fence-blocked test, same as the other driver-rung terminal
            // (round-9 audit): "no idle granule" is exactly the shape a
            // fresh fence produces, since harvest skips fenced vacancies.
            const std::size_t fenced_now = fenced_idle_now_(have_kept, kept_span);
            const std::size_t short_now =
                (need_commit.size() > stash.size()
                     ? need_commit.size() - stash.size() : 0) * gran_;
            const bool fence_blocked = short_now > 0 && fenced_now >= short_now;
            static std::atomic<std::uint64_t> n2{0};
            const auto k2 = n2.fetch_add(1, std::memory_order_relaxed);
            if (k2 < 16 || (k2 & 0x3Fu) == 0)
                spdlog::warn("[vmm] dev={} REFUSED {} MiB: DRIVER refused and "
                             "no idle granule to release after {} reclaim round(s) "
                             "short_now={} MiB fenced={} MiB{} (occurrence {})",
                             device_, bytes >> 20, reclaim_rounds,
                             short_now >> 20, fenced_now >> 20,
                             fence_blocked ? " => FENCE-BLOCKED" : "", k2 + 1);
            drop_kept();
            const bool dead = abandoned();   // one sample for both fields
            res.fail   = dead ? Fail::poisoned : Fail::commit_oom;
            res.reason = dead          ? Reason::poisoned
                       : fence_blocked ? Reason::fence_blocked
                                       : Reason::driver_shortfall;
            return res;
        }
        // STASH the ask's slice, release only the margin. This rung's old
        // rule — "release everything, pooling returns zero bytes to the
        // driver" — was right about relieving the DRIVER but wrong about
        // funding the ASK: the retry re-created from the very bytes just
        // released, racing every other lane's churn for them and losing
        // (lactose 06:34: two release-retry rounds against the sampler's
        // own 10k-calls/s churn, stage bounced). Handles we keep and REMAP
        // need no MemCreate at all, so the ask stops depending on the
        // driver's free list entirely; only the 256 MiB margin beyond the
        // ask is genuinely handed back.
        std::size_t d_stashed = 0, d_released = 0;
        const std::size_t d_want = need_commit.size();
        std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>>
            d_ok;
        d_ok.reserve(victims.size());
        for (const auto& [va, h] : victims) {
            if (abandoned()) break;   // 2.4.e
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            // Failure restores + quarantines; the handle must NOT fund the
            // stash (remap = one page, two VAs) or go back to the driver.
            if (!unmap_or_restore_(va, h, "driver-self-trim")) continue;
            d_ok.emplace_back(va, h);
            if (stash.size() < d_want) {
                stash_put(h);                    // bumps stash_outstanding_
                harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
                ++d_stashed;
            } else {
                va_calls_.fetch_add(1, std::memory_order_relaxed);
                (void)a.MemRelease(h);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
                harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
                ++d_released;
            }
        }
        finalize_drained_(d_ok, d_ok.size());   // unmaps landed; VAs reusable
        // FAST ATTACK on the squeeze (AIMD): a MemCreate failure IS the
        // measurement that the card cannot hold the current ledger beside
        // the foreign set. RATE-LIMITED to one attack per 250 ms: failures
        // arrive in bursts of hundreds (every lane's asks fail together in
        // the same driver-empty instant), and per-failure attacks drove the
        // squeeze to the B/4 cap in one burst — 7.5 GiB of capacity handed
        // away for a ~2 GiB foreign need, minutes of decay to earn it back.
        {
            // Per-INSTANCE (= per-device) limiter: the old function-local
            // static was one window shared by every card in the process, so
            // on a 9-card box simultaneous shortfalls let only one device
            // per 250 ms attack — and, now, learn its squeeze floor.
            const auto now_ms = steady_ms_();
            auto prev = last_attack_ms_.load(std::memory_order_relaxed);
            // ONLY A MemCreate FAILURE IS A SHORTFALL MEASUREMENT. A map or
            // set-access failure says nothing about how much the card can
            // hold — the driver had 16 GiB free on maltose dev=8 while the
            // squeeze climbed 128 MiB per refusal — so it must not attack.
            if (fail_call == DrvCall::create &&
                now_ms - prev >= 250 &&
                last_attack_ms_.compare_exchange_strong(
                    prev, now_ms, std::memory_order_relaxed)) {
                set_budget_squeeze(
                    squeeze_.load(std::memory_order_relaxed) +
                    (std::size_t(128) << 20));
                // NO floor stamp here — AND THERE IS NO LONGER A FLOOR TO
                // STAMP. TWO writers raise the squeeze (r-w1 SQ-4): this
                // attack path and yield_to_driver's reserve-what-you-gave
                // raise below, both through the same 250 ms limiter; the
                // watchdog in gpu.cpp only decays it.
                //
                // The attack path stamped a learned floor twice and was wrong
                // both times: first from peer collisions during video loads
                // (sucrose pinned floor=cap for hours), then — with a
                // peers-in-flight gate — from a video load's OWN ladder
                // attacks, which have no peers by definition (glucose pinned
                // floor=3690 MiB and refused 30 MiB asks with 3.2 GiB
                // driver-free). The watchdog's quiescent-tick raiser that
                // replaced it was wrong a third way and is also deleted: its
                // input counted how LONG an episode lasted rather than how
                // many bytes were missing, and its cap had degenerated to a
                // constant. Nothing learns a wall here any more, because there
                // is no wall to learn — only a flat out-of-arena reserve.
                // See the decay branch in gpu.cpp.
            }
        }
        static std::atomic<std::uint64_t> dtrims{0};
        const auto dk = dtrims.fetch_add(1, std::memory_order_relaxed);
        if (dk < 16 || (dk & 0xFFu) == 0)
            spdlog::info("[vmm] dev={} driver-shortfall self-trim: {} idle "
                         "granule(s) harvested ({} stashed, {} released), "
                         "squeeze raised to {} MiB, retrying "
                         "{} MiB (occurrence {})",
                         device_, victims.size(), d_stashed, d_released,
                         squeeze_.load(std::memory_order_relaxed) >> 20,
                         bytes >> 20, dk + 1);
        ++trim_attempts;
        continue;
    }
    res.fail = Fail::ok; res.span = span;
    allocs_.fetch_add(1, std::memory_order_relaxed);
    return res;

    }   // ladder loop (every exit above returns or continues)
}

// Claim one already-selected idle granule for the caller's unmap. Shared by
// the in-band harvest and the peer escape so the two cannot drift.
void VmmSpace::claim_idle_granule_locked_(
    std::size_t gi, std::uintptr_t va,
    std::vector<std::pair<std::uintptr_t,
                          CUmemGenericAllocationHandle>>& out) noexcept {
    Granule& gr = granules_[gi];
    out.emplace_back(va, gr.handle);
    // draining, NOT unmapped: the caller's cuMemUnmap has not run yet, and
    // marking unmapped here reopened the VA-reuse window (classify would
    // hand this VA to a peer that then cuMemMaps over the live mapping).
    // The caller finalizes draining -> unmapped after its unmap lands.
    set_gstate_(gr, GState::draining, "harvest_idle");
    gr.handle = {};
    committed_bytes_ -= gran_;
    // These bytes are now in NO ledger term until the caller's disposition loop
    // unmaps/releases/stashes/pools each one. Charge them explicitly so a peer's
    // admission check cannot see them as free.
    harvest_inflight_.fetch_add(gran_, std::memory_order_relaxed);
}

// Granule index -> base of the VACANT span covering it, 0 for "none". A flat
// vector, not a map: |vacant_spans_| is one entry per vacated weight slot, but
// a vacated 4898 MiB slot is 2,449 granules, so a map would be thousands of
// node allocations per harvest under mu_. The caller already walks every
// granule, so one zeroed vector of the same length costs a memset and turns
// the lookup into an index.
std::vector<std::uintptr_t> VmmSpace::vacant_cover_locked_() const noexcept {
    std::vector<std::uintptr_t> cover;
    if (vacant_spans_.empty()) return cover;   // the common case: no allocation
    cover.assign(granules_.size(), 0);
    for (const std::uintptr_t vb : vacant_spans_) {
        const auto lit = live_spans_.find(vb);
        if (lit == live_spans_.end()) continue;
        const std::uintptr_t lo = vb & ~(gran_ - 1);
        const std::uintptr_t hi = align_up_(vb + lit->second, gran_);
        for (std::uintptr_t g = lo; g < hi; g += gran_) {
            const long gi = gindex_(g);
            // A base of 0 is not a legal VA here (chunks come from
            // cuMemAddressReserve), so 0 is safe as the "not covered" value.
            if (gi >= 0) cover[static_cast<std::size_t>(gi)] = vb;
        }
    }
    return cover;
}

std::size_t VmmSpace::harvest_idle_locked_(
    std::size_t granules, Band band,
    std::uintptr_t ex_lo, std::uintptr_t ex_hi, bool span_atomic,
    TierMask tiers,
    std::vector<std::pair<std::uintptr_t,
                          CUmemGenericAllocationHandle>>& out) noexcept {
    last_harvest_reject_ = HarvestReject{};   // per-scan, read on an empty result
    // Candidates are ref==0 MAPPED granules with no pins and no quarantine —
    // the same exclusion set trim honours (2.6.c) — MINUS the caller's own
    // pinned retry window (see the header): those granules are idle only
    // because the caller unwound to come here, and tearing them down grows the
    // very need_commit the harvest is funding.
    //
    // THREE THINGS CHANGED, and each has its own reason:
    //
    //  1. BAND FILTER. Candidates come from `band` only. This is the reclaim
    //     side of the doctrine and it is what makes the 2026-09-02 incident
    //     structurally impossible: transient churn can no longer fund its
    //     commit out of the backing under a vacated weight slot.
    //
    //  2. LOCALITY BEFORE AGE. The old key was gr.lru alone, i.e. global
    //     oldest-first, which takes victims from wherever the coldest granule
    //     happens to sit — statistically the MIDDLE of the working set. Each
    //     such take mints a hole between two live runs. Distance from the
    //     band's own frontier, ASCENDING, takes from the cold tail where a hole
    //     costs nothing.
    //
    //     WHICH END IS THE COLD TAIL FOLLOWS FROM va_take_locked_, and it is
    //     the opposite of what "durable grows up" suggests. Durable takes the
    //     LOW edge of the LOWEST fitting block (take_high=false), so it packs
    //     against c.base while its frontier dur_hw runs away upward: the tail
    //     is the HIGH end, AT the frontier. Workspace takes the HIGH edge of
    //     the HIGHEST fitting block, so it packs against the chunk end while
    //     ws_lw runs away downward: its tail is the LOW end, again AT the
    //     frontier. Both bands pack AWAY from their frontier, so in both the
    //     coldest region is the one NEAREST it — which is why this sorts
    //     ascending and why the note at va_take_locked_'s split ("each band
    //     packs against its own base and its frontier tail stays the coldest
    //     region") is the statement to trust. Descending sent every harvest,
    //     every trim and every foreign-pressure yield straight into the packed,
    //     live-interleaved heart of the band — minting exactly the hole between
    //     two live spans that this ordering exists to prevent.
    //
    //     AGE IS THE TIEBREAK AND IT IS NEARLY ALWAYS DORMANT: dist is a byte
    //     offset, so within ONE chunk no two candidates tie and position alone
    //     decides. Every host in this fleet reports "VA in 1 chunk(s)", so on
    //     the fleet gr.lru only ever separates equal offsets in DIFFERENT
    //     chunks. That is the intended trade — the mission is fragmentation,
    //     and shrinking a band strictly inward from its cold edge is the
    //     minimal-fragmentation choice — but do not read it as "age still
    //     decides", which is what the first cut of this comment claimed.
    //
    //  3. VACANT SPANS LAST, coldest span first, and WHOLE only when the caller
    //     KEEPS what it does not need (span_atomic — see the header). Tier A is
    //     every idle granule backing nothing at all; only when Tier A is
    //     exhausted does Tier B open. Harvesting 2 MiB out of a 4898 MiB vacant
    //     slot returns 2 MiB and condemns 4898 MiB to a cold PCIe reload,
    //     because it makes reclaim_span's all-or-nothing Pass 1 fail — so when
    //     the surplus stays ours (pooled) taking the span whole is strictly
    //     better. When the surplus goes back to the DRIVER it is strictly worse:
    //     the slot is condemned either way and the whole-span take just pays 19x
    //     the driver calls for it, under the shared driver lock, at the moment
    //     the card is already in trouble.
    struct Cand {
        std::uint64_t  lru;
        std::size_t    dist;      // from this band's frontier; SMALLER = colder tail
        std::size_t    gi;
        std::uintptr_t va;
        bool           in_gap;    // belongs to neither band: take before any of ours
    };
    std::vector<Cand>  tier_a;
    // Tier B, keyed by vacant span base so a span is taken whole or not at all.
    //
    // A granule failing a filter makes the vacancy PARTIAL — the span cannot
    // leave as a unit however the caller is disposed. Without that bit,
    // "whole" meant "every granule that survived the filters", and the atomic
    // branch below took a subset while asserting it had taken the span —
    // exactly the confetti outcome the whole-span rule exists to forbid.
    //
    // WHY the granule failed is a second, separate fact, and conflating the
    // two mis-ordered the take loop (r1 audit): a single `partial` bit called
    // an already-lost slot and a fully-reclaimable-but-protected slot the same
    // thing, and the sort then put INTACT vacancies ahead of both — so each
    // trim cycle condemned a FRESH slot while a previous cycle's half-drained
    // one sat there already lost. Split:
    //
    //   condemned — a member granule would fail reclaim_span's Pass 1 no
    //               matter what this harvest does (not mapped, or
    //               quarantined). The slot is already lost; continuing to
    //               drain it costs ZERO additional slots.
    //   filtered  — every member granule is still mapped and unquarantined,
    //               but at least one is protected from THIS harvest (a shared
    //               edge's refs, pins, the band/gap test, or the caller's
    //               exclusion window). The slot is still fully reclaimable;
    //               taking from it condemns a live slot AND yields the fewest
    //               granules per slot destroyed.
    struct VacSpan {
        std::uint64_t     lru       = ~std::uint64_t(0);
        bool              condemned = false;
        bool              filtered  = false;
        std::vector<Cand> g;
    };
    std::map<std::uintptr_t, VacSpan> tier_b;
    const auto cover = vacant_cover_locked_();

    for (std::size_t ci = 0; ci < chunks_.size(); ++ci) {
        const auto& c = chunks_[ci];
        const std::size_t base = granule_base_[ci];
        const std::size_t n    = c.bytes / gran_;
        for (std::size_t k = 0; k < n; ++k) {
            const Granule& gr = granules_[base + k];
            // THE VACANCY IS RESOLVED BEFORE THE FILTERS, not after. Every
            // filter below can drop a granule that belongs to a vacant span,
            // and Tier B's atomic branch has to know that happened — otherwise
            // it takes what survived and calls it the whole span.
            const std::uintptr_t vb =
                cover.empty() ? 0 : cover[base + k];
            // THE VA IS STAMPED FROM THE WINNER'S OWN CHUNK, HERE, INSIDE THE
            // CHUNK LOOP. trim's deleted scan carried this same note because
            // it once computed the address after its outer loop, from the
            // CURRENT chunk's base against a winner that could belong to an
            // earlier one — a size_t underflow that cuMemUnmaps a garbage
            // address while releasing a live handle. Dormant while every host
            // reports "VA in 1 chunk(s)", but init() assembles the reservation
            // from halving chunks whenever one fails, so a memory-pressured
            // boot arms it silently. This is now the ONLY victim selector in
            // the file; keep the stamp at the point of selection and the chunk
            // and the index stay correct by construction.
            const std::uintptr_t va = c.base + k * gran_;
            // Band filter, derived from the address (no tag, no writer).
            //
            // THE UNASSIGNED GAP IS HARVESTABLE BY EITHER BAND, and it has to
            // be. Contraction hands over granules that may still be MAPPED
            // (the mapping changes hands rather than being torn down), so if
            // the peer's extension then fails, or the gap is simply larger
            // than the next claim, those granules sit in no band. A strict
            // band filter would make them invisible to every harvest while
            // they still hold budget — a slow leak of committed bytes with no
            // symptom until a refusal. They belong to nobody, which means they
            // back nothing, which means anybody may take them.
            const bool in_band = (band == Band::durable) ? (va < c.dur_hw)
                                                         : (va >= c.ws_lw);
            const bool in_gap  = (va >= c.dur_hw && va < c.ws_lw);
            // ONE REJECTION POINT, so no filter can drop a vacancy's granule
            // without the vacancy hearing about it. The band and range tests
            // are compares on values already in registers, so evaluating them
            // before the state test costs nothing measurable and buys a single
            // place where `partial` is set.
            // VACATE FENCE: a granule under a span vacated ahead of its lane
            // streams' events is NOT harvestable yet — a still-enqueued
            // kernel may be reading it, and unmapping it is the context-death
            // class. Skipped the way pending frees are skipped (host-async;
            // the arena lifts the fence when its events fire). The count
            // short-circuit keeps the common no-fence scan at zero cost.
            const bool fence_blocked =
                fenced_guard_count_ != 0 && vacate_fence_blocks_locked_(va);
            const bool usable =
                gr.state == GState::mapped && gr.refs == 0 &&
                gr.pins == 0 && !gr.quarantined && !fence_blocked &&
                (in_band || in_gap) &&
                !(ex_hi > ex_lo && va >= ex_lo && va < ex_hi);
            if (!usable) {
                // Attribute the rejection. First matching term wins, in the
                // order the predicate evaluates, so the count reads as "what
                // stopped it" rather than "what else was also true".
                auto& hr = last_harvest_reject_;
                ++hr.scanned;
                if (gr.state != GState::mapped)      ++hr.not_mapped;
                else if (gr.refs != 0)               ++hr.refs;
                else if (gr.pins != 0)               ++hr.pins;
                else if (gr.quarantined)             ++hr.quarantine;
                else if (fence_blocked)              ++hr.fenced;
                else if (!(in_band || in_gap))       ++hr.band;
                else                                 ++hr.excluded;
                if (vb != 0) {
                    // The CAUSE decides the vacancy's fate (see VacSpan): a
                    // granule reclaim_span would reject condemns the slot
                    // outright; one that is merely protected from this
                    // harvest leaves it reclaimable.
                    auto& vs = tier_b[vb];
                    if (gr.state != GState::mapped || gr.quarantined)
                        vs.condemned = true;
                    else
                        vs.filtered = true;
                }
                continue;
            }
            // Distance from this band's growth edge, which is the band's COLD
            // TAIL (see note 2 above: both bands pack away from their own
            // frontier). Smaller = colder. A gap granule belongs to nobody, so
            // it backs nothing for anybody and is the first thing to take;
            // it sorts by its own flag rather than by a distance, because the
            // subtraction would run the wrong way and wrap.
            const std::size_t dist =
                in_gap ? 0
                       : (band == Band::durable
                              ? static_cast<std::size_t>(c.dur_hw - va)
                              : static_cast<std::size_t>(va - c.ws_lw));
            const Cand cd{gr.lru, dist, base + k, va, in_gap};
            if (vb == 0) {
                tier_a.push_back(cd);
            } else {
                auto& vs = tier_b[vb];
                vs.lru = std::min(vs.lru, gr.lru);
                vs.g.push_back(cd);
            }
        }
    }

    std::size_t taken = 0;
    if ((tiers & kTierA) != 0 && !tier_a.empty()) {
        const std::size_t take = std::min(granules, tier_a.size());
        std::partial_sort(
            tier_a.begin(), tier_a.begin() + static_cast<std::ptrdiff_t>(take),
            tier_a.end(),
            [](const Cand& x, const Cand& y) {
                // Gap granules first (they belong to no band), then the band's
                // own frontier tail inward, then age. An explicit flag rather
                // than a sentinel distance: a workspace granule sitting exactly
                // at ws_lw has dist 0 too, and a sentinel would silently merge
                // the two groups.
                if (x.in_gap != y.in_gap) return x.in_gap;
                if (x.dist != y.dist) return x.dist < y.dist;   // cold tail first
                return x.lru < y.lru;                           // then oldest
            });
        for (std::size_t i = 0; i < take; ++i) {
            claim_idle_granule_locked_(tier_a[i].gi, tier_a[i].va, out);
            ++taken;
        }
    }
    if ((tiers & kTierB) != 0 && taken < granules && !tier_b.empty()) {
        // ALREADY-CONDEMNED VACANCIES FIRST — continuing to drain a slot a
        // previous harvest broke costs ZERO additional slots, and the old
        // intact-first order did the opposite: under sustained pressure each
        // trim cycle condemned a fresh intact slot while the half-drained one
        // from the last cycle sat there already lost (N cold multi-GiB
        // reloads where one would have done). Then INTACT before FILTERED:
        // once a reclaimable slot must die, an intact one gives the atomic
        // caller its whole-span remap fuel and every caller the most granules
        // per slot destroyed, and its remainder is next cycle's condemned
        // pool; a filtered slot is the worst value on both counts (a live
        // slot condemned for the fewest granules), so it goes last. The first
        // cut of this comment justified intact-first with "a partial vacancy
        // is already condemned by whatever holds its missing granule" — false
        // for refs/pins/window causes (still fully reclaimable), and arguing
        // the wrong order even where it was true. Coldest-first inside each
        // group, as everywhere.
        std::vector<const VacSpan*> spans;
        spans.reserve(tier_b.size());
        for (const auto& kv : tier_b) spans.push_back(&kv.second);
        std::sort(spans.begin(), spans.end(),
                  [](const VacSpan* x, const VacSpan* y) {
                      if (x->condemned != y->condemned) return x->condemned;
                      if (x->filtered != y->filtered) return !x->filtered;
                      return x->lru < y->lru;
                  });
        for (const VacSpan* vs : spans) {
            if (taken >= granules) break;
            // WHOLE ONLY WHEN THE SURPLUS STAYS OURS, and the overshoot is
            // deliberate where it happens.
            //
            // A 3-granule ask can take a 2,449-granule vacancy here. The
            // rungs reach Tier B only when NO granule on the card backs
            // nothing — own Tier A and the peer escape's Tier A both ran dry
            // first (the split-call ordering at the rung sites; trim and
            // yield order by lifetime instead, where the only mis-orderable
            // geometry, a workspace vacancy, does not exist). So the vacancy
            // is going to be destroyed either way — taking 3 granules out of
            // it returns 6 MiB and still condemns 4898 MiB to a cold PCIe
            // reload. So when the caller RETAINS what
            // it does not need (span_atomic: the budget rung pools it), taking
            // the whole 4898 MiB turns a condemned slot into remap fuel that
            // lets following asks skip the rung entirely — demand-driven, where
            // the deleted 256 MiB margin was a constant.
            //
            // When the caller RELEASES the surplus to the driver — trim, the
            // driver rung's margin, yield_to_driver — the trade inverts and the
            // overshoot is pure amplification: ~4,900 driver calls now under the
            // shared lock plus ~4,900 to re-buy, to satisfy a 256 MiB deficit,
            // which is the storm this design exists to remove. It also lets a
            // fence trim blow through min_retain by a whole slot. Those callers
            // pass span_atomic=false and stop at their ask.
            //
            // THE COST OF THE ATOMIC CASE, stated so nobody has to rediscover
            // it: harvest_inflight_ carries the whole vacancy for the length of
            // the caller's unmap loop (~50 ms for 2,449 granules), and peers'
            // admission checks see it as spoken-for for that window. Unlike the
            // phantom charge the per-victim decrement exists to prevent, this
            // one is REAL — the driver does still hold those bytes — and it is
            // bounded by one slot, which is the only unit a vacancy has.
            //
            // Coldest-first, and no size preference: LRU is the eviction
            // policy everywhere else in this system, and VmmSpace deliberately
            // knows nothing about what a span costs to re-buy. Size-aware
            // victim choice belongs in plan_reclaim, which has the prices.
            // ("Coldest-first inside each group" is the SPAN ordering —
            // vs->lru above. A non-atomic take then consumes a span's
            // granules in ADDRESS order, low end first, because vs->g is
            // built by the ascending granule scan. No capacity effect: any
            // partial take condemns the span whatever the intra-span order,
            // the remainder stays harvestable, and the VA stays one unit.)
            // A PARTIAL VACANCY (condemned OR filtered) IS NEVER ATOMIC,
            // whatever the caller asked for. span_atomic buys one thing — a
            // condemned span leaves as a unit, so the surplus is remap fuel
            // instead of confetti — and a vacancy with an untakeable granule
            // cannot deliver it however many of the rest we take.
            // Overshooting on one would pay the whole-span driver-call bill
            // for a slot that stays broken, so it stops at the ask like
            // every non-atomic caller does.
            const bool atomic = span_atomic && !vs->condemned && !vs->filtered;
            for (const Cand& cd : vs->g) {
                if (!atomic && taken >= granules) break;
                claim_idle_granule_locked_(cd.gi, cd.va, out);
                ++taken;
            }
        }
    }
    return taken;
}

std::size_t VmmSpace::harvest_peer_locked_(
    std::size_t granules, Band asking,
    std::uintptr_t ex_lo, std::uintptr_t ex_hi, bool span_atomic,
    TierMask tiers,
    std::vector<std::pair<std::uintptr_t,
                          CUmemGenericAllocationHandle>>& out) noexcept {
    // THE CROSS-BAND ESCAPE. Reached only after the same-band harvest came up
    // short at the same tier. Same predicate, same tiering, same
    // span-atomicity — it is literally the in-band harvest pointed at the
    // peer — so the doctrine's substance survives the crossing: nothing live
    // is ever touched. What IS taken follows the caller's terms exactly:
    // Tier A crossings are per-granule; a span_atomic Tier B crossing takes
    // a fully-takeable vacancy whole; a non-atomic one stops at the ask,
    // taking a vacancy in part. (An earlier version claimed "no vacancy is
    // taken in part, and no durable backing is granule-scattered" — both
    // named guarantees the code never provided; see the header.)
    //
    // WHY THIS EXISTS ON BOTH RUNGS AND NOT JUST THE DRIVER RUNG. Confining it
    // to a genuine driver shortfall reads like the stricter choice and is the
    // more dangerous one: on an image card idle is overwhelmingly durable
    // (vacated slots), so a tiled-VAE decode's mid-loop workspace commit would
    // find its own band empty and refuse while gigabytes of dead durable
    // granules sat on the card. That is the failure the self-trim rung was
    // built to prevent — "without this rung the space refused a 1739 MiB ask
    // while holding 24 GiB idle" — reproduced one level up, and a decode whose
    // inputs are consumed is not retriable in place.
    //
    // COUNTED, and the count is a RATE to read in context, not a zero to
    // enforce. "Zero in steady state, else the frontier is mis-placed" was
    // the first reading and it was MEASURED wrong on a video card (glucose
    // 2026-09-02): evictions burst xband by ~1,400/interval by design —
    // that is a swapped model's granules reaching the band that now needs
    // them. The fault signal is xband climbing on a card that is NOT
    // swapping models; the full measurement lives at main.cpp's
    // [alloc-outcomes] census comment.
    //
    // THE CALLER'S EXCLUSION WINDOW CROSSES WITH IT. See the header: it is
    // dormant by a three-step argument about where a kept span's VA can be,
    // and forwarding it means no future change to that geometry can silently
    // re-open the "refused 76 MiB over, forever" shape.
    const std::size_t got = harvest_idle_locked_(
        granules, peer_band_(asking), ex_lo, ex_hi, span_atomic, tiers, out);
    if (got > 0) cross_band_takes_.fetch_add(1, std::memory_order_relaxed);
    return got;
}

void VmmSpace::finalize_drained_(
    const std::vector<std::pair<std::uintptr_t,
                                CUmemGenericAllocationHandle>>& victims,
    std::size_t n_done) noexcept {
    if (n_done == 0) return;
    // ONE mu_ hold for the whole batch, deliberately — and the bound that
    // makes it legal: the loop body is gindex_ (a scan over chunks_, which is
    // ONE entry on every host in this fleet — the multi-chunk case is the
    // reservation fallback) plus one state store. At the largest harvest the
    // file's comments record (644 granules) that is ~644 compare-and-stores,
    // low single-digit microseconds.
    //
    // TRIM NOW USES THIS TOO, and its batches are the largest in the file:
    // empty_cache() drives one pass sized at the whole committed set, which on
    // a 24 GiB card is ~12k entries of trivial work — still microseconds, and
    // still with every unmap already landed before entry. (Trim used to relock
    // per granule because its driver calls sat between pick and finalize; it
    // now batches like the rungs, with harvest_inflight_ covering the window.)
    // If chunks_ ever grows materially, gindex_ stops being O(1) and this
    // should move to per-victim locking.
    std::lock_guard<std::mutex> lk(mu_);
    for (std::size_t i = 0; i < n_done && i < victims.size(); ++i) {
        const long gi = gindex_(victims[i].first);
        if (gi < 0) continue;
        Granule& gr = granules_[static_cast<std::size_t>(gi)];
        // Only our own claim: a granule some later actor already recycled
        // (impossible today — draining blocks classify — but cheap to guard)
        // is left alone rather than yanked out of its new life.
        if (gr.state == GState::draining)
            set_gstate_(gr, GState::unmapped, "drain-final");
    }
}

const char* VmmSpace::drv_call_name_(DrvCall c) noexcept {
    switch (c) {
        case DrvCall::create:     return "cuMemCreate";
        case DrvCall::map:        return "cuMemMap";
        case DrvCall::set_access: return "cuMemSetAccess";
        case DrvCall::none:       break;
    }
    return "none";
}

// The ONE place a Phase-B driver failure is named. Before this, the three
// sites set `failed = true` and nothing else: no call, no rc, no address. A
// cuMemMap refusing a VA the ledger calls unmapped (16 GiB driver-free,
// 25 MiB refused twice identically, then a torch — maltose dev=8) was
// indistinguishable from a genuine cuMemCreate shortfall in the log, in the
// refusal reason, and in the ladder's response. Rate-limited like every
// other line here; the atomics keep the LAST failure for the [fb-oom] line.
void VmmSpace::note_drv_fail_(DrvCall call, CUresult rc, std::uintptr_t va,
                              std::size_t gi, const char* provenance) noexcept {
    const std::uint64_t packed =
        (static_cast<std::uint64_t>(static_cast<int>(call)) << 32) |
        static_cast<std::uint32_t>(static_cast<int>(rc));
    // Seqlock write: odd while the pair is torn, even when whole; a reader
    // accepts only an even, unchanged seq. Single writer at a time (see
    // last_drv_fail_wlock_): two unserialised writers made odd + odd = EVEN
    // mid-store. The stores are four relaxed atomics, so the hold is
    // nanoseconds and never nests.
    while (last_drv_fail_wlock_.test_and_set(std::memory_order_acquire)) {}
    last_drv_fail_seq_.fetch_add(1, std::memory_order_acq_rel);        // odd
    last_drv_fail_ms_.store(steady_ms_(), std::memory_order_relaxed);
    last_drv_fail_packed_.store(packed, std::memory_order_relaxed);
    last_drv_fail_seq_.fetch_add(1, std::memory_order_release);        // even
    last_drv_fail_wlock_.clear(std::memory_order_release);
    static std::atomic<std::uint64_t> n{0};
    const auto k = n.fetch_add(1, std::memory_order_relaxed);
    if (k < 32 || (k & 0x3Fu) == 0) {
        // Through the dlopen'd table, never a direct cu* symbol: this TU is
        // also linked into vmm_check, which carries no libcuda. Guarded:
        // this function is noexcept and error_string()/spdlog allocate.
        try {
            spdlog::warn("[vmm] dev={} PHASE-B {} FAILED rc={} ({}) va={:#x} "
                         "gi={} handle={} (occurrence {})",
                         device_, drv_call_name_(call), static_cast<int>(rc),
                         vmm::error_string(rc), va, gi, provenance, k + 1);
        } catch (...) {}
    }
}

const char* VmmSpace::reason_name(Reason r) noexcept {
    switch (r) {
        case Reason::none:            return "none";
        case Reason::budget:          return "budget";
        case Reason::driver_shortfall:return "driver_shortfall";
        case Reason::map_failed:      return "map_failed";
        case Reason::peer_busy:       return "peer_busy";
        case Reason::capture_gated:   return "capture_gated";
        case Reason::claim_cap:       return "claim_cap";
        case Reason::va_exhausted:    return "va_exhausted";
        case Reason::poisoned:        return "poisoned";
        case Reason::fence_blocked:   return "fence_blocked";
    }
    return "?";
}

// Fenced-idle bytes, guard-driven (see Stats::idle_fenced for why not
// granule-driven). TAKES mu_ -- the caller must NOT hold it (a plain
// std::mutex; trusting the old "caller holds mu_" wording self-deadlocks
// inside the OOM ladder). Used by the four alloc() rung terminals; stats()
// uses fenced_idle_locked_ under its own lock.
std::size_t VmmSpace::fenced_idle_now_(bool have_kept, const Span& kept) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (fenced_guard_count_ == 0) return 0;
    const std::uintptr_t fx_lo = have_kept ? (kept.base & ~(gran_ - 1)) : 0;
    const std::uintptr_t fx_hi = have_kept ? align_up_(kept.end(), gran_) : 0;
    // Fresh fences only (per guard, on first_fenced_ms): a leaked fence ages
    // out of the classification on its own.
    return fenced_idle_locked_(fx_lo, fx_hi, 4 * kVacateAuditWindowMs);
}

std::size_t VmmSpace::fenced_idle_locked_(std::uintptr_t ex_lo,
                                          std::uintptr_t ex_hi,
                                          std::int64_t max_age_ms) const noexcept {
    std::size_t fenced_idle = 0;
    auto& cov = fence_cov_scratch_;
    cov.clear();
    const std::int64_t now = max_age_ms >= 0 ? steady_ms_() : 0;
    for (const auto& [gb, g] : vacate_guards_) {
        (void)gb;
        if (!g.fenced || g.hi <= g.lo) continue;
        // Per-guard age filter on first_fenced_ms (never refreshed by the
        // union arm): a leaked fence ages out of the classification on its
        // own, whatever churn happens beside it.
        if (max_age_ms >= 0 &&
            (g.first_fenced_ms < 0 || now - g.first_fenced_ms > max_age_ms))
            continue;
        cov.emplace_back(g.lo, g.hi);
    }
    std::sort(cov.begin(), cov.end());
    const auto count_range = [&](std::uintptr_t lo, std::uintptr_t hi) noexcept {
        for (std::uintptr_t g = lo; g < hi; g += gran_) {
            // The caller's own retry window is excluded exactly as the
            // harvest excludes it: those granules are idle only because the
            // ask unwound to get here, and counting them credited the ask
            // with its own footprint (fence_blocked from a stale fence over
            // a 256 MiB window against a 64 MiB shortfall on a full card).
            if (ex_hi > ex_lo && g >= ex_lo && g < ex_hi) continue;
            const long gi = gindex_(g);
            if (gi < 0) continue;
            const Granule& gr = granules_[static_cast<std::size_t>(gi)];
            // The census predicate, VERBATIM, plus nothing: a granule counts
            // as fenced-idle only if it counts as idle, so
            // idle_fenced <= committed_idle holds unconditionally.
            if (gr.state == GState::mapped && gr.refs == 0 &&
                gr.pins == 0 && !gr.quarantined)
                fenced_idle += gran_;
        }
    };
    // Explicit first-element flag, never a zero sentinel on the bound:
    // refresh_guard_bounds_locked_ used a `hi == 0` sentinel and it was
    // a latent narrowing bug; both now use an explicit flag.
    bool have = false;
    std::uintptr_t clo = 0, chi = 0;
    for (const auto& [lo, hi] : cov) {
        if (!have) { clo = lo; chi = hi; have = true; continue; }
        if (lo <= chi) { chi = std::max(chi, hi); continue; }
        count_range(clo, chi);
        clo = lo; chi = hi;
    }
    if (have) count_range(clo, chi);
    return fenced_idle;
}

void VmmSpace::va_give_clean_locked_(std::uintptr_t base,
                                     std::size_t bytes) noexcept {
    // Post-abandon the free lists are cleared and va_give_locked_ no-ops;
    // walking granules_ (whose quarantine flags survive abandon) would only
    // count leaks and log for a dead device.
    if (abandoned()) return;
    const std::uintptr_t lo   = base & ~(gran_ - 1);
    const std::uintptr_t hi   = align_up_(base + bytes, gran_);
    const std::uintptr_t s_lo = base, s_hi = base + bytes;
    const auto give_run = [&](std::uintptr_t rlo, std::uintptr_t rhi) {
        const std::uintptr_t a = std::max(rlo, s_lo);
        const std::uintptr_t b = std::min(rhi, s_hi);
        if (b > a) va_give_locked_({a, b - a});
    };
    std::uintptr_t run_lo = 0;
    bool in_run = false;
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        const bool bad = gi >= 0 &&
                         granules_[static_cast<std::size_t>(gi)].quarantined;
        if (bad) {
            if (in_run) { give_run(run_lo, g); in_run = false; }
            // Counted: the leaked extent inside this span, printed on the
            // [fb-oom] line. Two provenances sum here: a released/unwound
            // span (va_live already fell by the whole span at the caller)
            // and a carved FREE-LIST block (never in va_live). Diagnostic
            // only; no decision reads va_leaked_.
            const std::uintptr_t a = std::max(g, s_lo);
            const std::uintptr_t b = std::min(g + gran_, s_hi);
            if (b > a) va_leaked_ += b - a;
            static std::atomic<std::uint64_t> nq{0};
            const auto kq = nq.fetch_add(1, std::memory_order_relaxed);
            if (kq < 16 || (kq & 0xFFu) == 0) {
                try {   // noexcept function; the logger allocates
                    spdlog::warn("[vmm] dev={} VA over quarantined granule "
                                 "gi={} va={:#x} LEAKED (not returned to the "
                                 "free list; leaked total {} MiB) "
                                 "(occurrence {})",
                                 device_, gi, g, va_leaked_ >> 20, kq + 1);
                } catch (...) {}
            }
            continue;
        }
        if (!in_run) { run_lo = g; in_run = true; }
    }
    if (in_run) give_run(run_lo, hi);
}

bool VmmSpace::unmap_or_restore_(std::uintptr_t va,
                                 CUmemGenericAllocationHandle h,
                                 const char* site) noexcept {
    const auto& a = vmm::api();
    const CUresult rc = a.MemUnmap(static_cast<CUdeviceptr>(va), gran_);
    if (rc == CUDA_SUCCESS) {
        // [unmap-audit] tripwire: an unmap inside a span vacated <30 s ago is
        // exactly the geometry of the vacate→unmap context-death class — with
        // the fence in place it can only mean the fence LIFTED first (events
        // fired), so the line is a cheap always-on record, not an alarm. The
        // bounding-interval gate (guard_lo_/guard_hi_, the slot_lo_/slot_hi_
        // pattern) keeps the cost at two relaxed loads and two compares for
        // every unmap that is nowhere near a guarded span — which under
        // steady slot churn is nearly all of them, and an existence-only gate
        // re-serialised whole trim batches through an extra mu_ per granule.
        if (va >= guard_lo_.load(std::memory_order_relaxed) &&
            va <  guard_hi_.load(std::memory_order_relaxed) &&
            vacate_guard_count_.load(std::memory_order_relaxed) != 0)
            unmap_audit_(va);
        return true;
    }
    // A failed unmap means the mapping is STILL LIVE. Every caller previously
    // discarded this rc and disposed of the handle anyway — stash (remap: the
    // same physical page writable through a second VA), pool, or MemRelease
    // (the driver re-issues the page to a foreign allocation) — while
    // finalize marked the granule unmapped. That is the torn-resident-bytes
    // primitive (job 31823940): a warm tenant's weights silently overwritten
    // under a VA the ledger says is clean. On failure the handle goes BACK on
    // the granule, the ledger re-commits it, and the granule is QUARANTINED:
    // quarantine fails reclaim_span (the covering span cold-reloads), poisons
    // classify, and is excluded from every harvest/trim pass — the mapping is
    // parked until restart, never reused, never torn.
    std::lock_guard<std::mutex> lk(mu_);
    const long gi = gindex_(va);
    spdlog::error("[vmm] dev={} MemUnmap FAILED rc={} va={:#x} at {} — handle "
                  "retained, granule quarantined (gi={})",
                  device_, static_cast<int>(rc), va, site, gi);
    if (gi < 0) {
        // Structurally unreachable (va always came from our own granule
        // table). If it ever fires the handle is deliberately LEAKED — a
        // MemRelease here would hand a still-mapped page back to the driver,
        // which is the exact primitive this function exists to prevent. The
        // error line above is the record.
        return false;
    }
    Granule& gr = granules_[static_cast<std::size_t>(gi)];
    gr.handle = h;
    if (gr.state == GState::draining) {
        // Harvest/trim debited committed_bytes_ and charged harvest_inflight_
        // when it claimed the granule; the claim is hereby cancelled.
        harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
        set_gstate_(gr, GState::mapped, site);
        committed_bytes_ += gran_;
    } else if (gr.state == GState::committing) {
        // Commit-rollback path: a mapping we created refuses to die. It was
        // never in committed_bytes_; it is now, because it stays mapped.
        set_gstate_(gr, GState::mapped, site);
        committed_bytes_ += gran_;
    }
    if (!gr.quarantined) {
        gr.quarantined = true;
        quarantined_bytes_ += gran_;
    }
    return false;
}

std::size_t VmmSpace::yield_to_driver(std::size_t bytes) noexcept {
    // Same non-harvest guards as trim(): no cuMem traffic while ANY device
    // captures (a MemUnmap under a live graph capture is an invalidated
    // graph at best), and an abandoned space has a zero-driver-calls
    // contract (verify audit findings on 5fac31e).
    if (!initialised() || abandoned() || bytes == 0)
        return 0;
    // Held across the harvest AND the releases below, for the same reason trim
    // holds one: the granules are unmapped under mu_ before the driver calls run.
    DriverClaim claim(*this);
    if (!claim) return 0;
    std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> victims;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // No exclusion (0,0): this is demand-driven rescue for an
        // out-of-arena consumer, and it has no retry window of its own.
        //
        // WORKSPACE FIRST. An NVENC session, a cuBLAS internal cudaMalloc or a
        // first-use cubin load should eat disposable memory before it eats a
        // resident model's backing. Before the split this function harvested
        // with no lifetime term at all, so a video encoder starting up could
        // decommit a warm DiT's granules — the only video-only exposure in the
        // set, and it cost nothing to close.
        // span_atomic=FALSE: every victim is MemRelease'd below. A 32 MiB NVENC
        // rescue must not decommit a 4898 MiB vacated slot whole and then log
        // "4898 MiB decommitted (32 MiB asked)".
        const std::size_t want_g = (bytes + gran_ - 1) / gran_;
        // kTierBoth: lifetime-first ordering (all of workspace before any of
        // durable) is this caller's doctrine, and the geometry a combined
        // call could mis-order — a workspace vacancy ahead of durable Tier A
        // — does not exist (only durable slots are ever idle_span'd).
        const std::size_t got =
            harvest_idle_locked_(want_g, Band::workspace, 0, 0, false,
                                 kTierBoth, victims);
        // Then durable, because refusing a foreign consumer outright is worse
        // than giving up a dead weight slot's backing — this is the same
        // "10 confirmed HIGH findings if the give-back disappears" contract.
        //
        // NOT harvest_peer_locked_, for trim()'s reason exactly: cross_band_takes
        // means "an ALLOCATION had to cross the bands", and it is the one signal
        // the rollout watches to decide whether the frontier is mis-placed. A
        // yield is not an allocation and visits both bands BY DESIGN (workspace
        // first, durable as the rescue), so routing it through the counted path
        // made every routine NVENC/cuBLAS first-use rescue on a video host read
        // as a frontier fault. Same call, same tiering, without the count.
        if (got < want_g)
            (void)harvest_idle_locked_(want_g - got, Band::durable, 0, 0, false,
                                       kTierBoth, victims);
    }
    if (victims.empty()) return 0;
    // Unmap + release OUTSIDE mu_ (the MemRelease-under-lock audit rule).
    const auto& a = vmm::api();
    std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> y_ok;
    y_ok.reserve(victims.size());
    for (const auto& [va, h] : victims) {
        if (abandoned()) break;   // 2.4.e
        va_calls_.fetch_add(1, std::memory_order_relaxed);
        // Failure restores + quarantines; releasing a still-mapped page hands
        // it to a foreign allocation while our VA still reads it.
        if (!unmap_or_restore_(va, h, "yield-to-driver")) continue;
        va_calls_.fetch_add(1, std::memory_order_relaxed);
        (void)a.MemRelease(h);
        physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
        harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
        y_ok.emplace_back(va, h);
    }
    finalize_drained_(y_ok, y_ok.size());   // unmaps landed; VAs reusable
    const std::size_t yielded = y_ok.size() * gran_;
    // RESERVE WHAT WAS GIVEN AWAY (deep-audit H2/SR-3): without this the
    // budget still permitted re-committing the yielded granules, so the
    // very next allocation took them straight back — measured 05:58:26,
    // 512 MiB yielded and the beneficiary's retry failing 71 ms later.
    // RATE-LIMITED like the AIMD raiser above and capped at the same
    // 128 MiB step (r-w1 SQ-1): an unlimited raiser beside a limited one
    // is how 7.5 GiB was handed away in one burst last time; a yield
    // storm now moves the squeeze at the same bounded pace as every other
    // attack. The watchdog decay walks it back as pressure recedes; the
    // setter's budget/4 cap bounds the total.
    if (yielded > 0) {
        const auto now_ms = steady_ms_();
        auto prev = last_yield_ms_.load(std::memory_order_relaxed);
        if (now_ms - prev >= 250 &&
            last_yield_ms_.compare_exchange_strong(
                prev, now_ms, std::memory_order_relaxed)) {
            set_budget_squeeze(
                squeeze_.load(std::memory_order_relaxed) +
                std::min<std::size_t>(yielded, std::size_t(128) << 20));
        }
    }
    spdlog::info("[vmm] dev={} yield-to-driver: {} MiB decommitted "
                 "({} MiB asked), squeeze now {} MiB — bounded rescue for "
                 "an out-of-arena consumer", device_, yielded >> 20,
                 bytes >> 20,
                 squeeze_.load(std::memory_order_relaxed) >> 20);
    return yielded;
}

void VmmSpace::reset_peaks() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    va_live_peak_   = va_live_bytes_;
    committed_peak_ = committed_bytes_;
    reserved_peak_  = committed_bytes_ + pool_.size() * gran_;
}

bool VmmSpace::release_span(Span s) noexcept {
    return release_span_(s, /*vacate_fence=*/false, {});
}

bool VmmSpace::release_span_fenced(Span s, std::string fence_label) noexcept {
    return release_span_(s, /*vacate_fence=*/true, std::move(fence_label));
}

bool VmmSpace::release_span_(Span s, bool vacate_fence,
                             std::string label) noexcept {
    if (!initialised()) return false;
    if (abandoned()) return true;   // handled-dead
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_spans_.find(s.base);
    if (it == live_spans_.end()) return false;
    const std::size_t bytes = it->second;   // STORED extent, never the ask
    live_spans_.erase(it);
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.base + bytes, gran_);
    bool freed_idle = false;
    // A VACANT span already dropped its refs at idle_span — decrementing
    // again would zero a shared edge granule TWICE and let the harvest
    // cuMemUnmap under a live neighbour's weights (audit F1).
    const bool was_vacant = vacant_spans_.erase(s.base) > 0;
    if (!was_vacant) {
        for (std::uintptr_t g = lo; g < hi; g += gran_) {
            const long gi = gindex_(g);
            if (gi < 0) continue;
            Granule& gr = granules_[static_cast<std::size_t>(gi)];
            if (gr.refs > 0 && --gr.refs == 0) {
                gr.lru = ++lru_clock_;
                freed_idle = true;
            }
            // Lazy decommit: the granule STAYS mapped (2.4.c).
        }
    }
    // Clean runs only; VA over a quarantined granule is leaked and counted.
    // See va_give_clean_locked_ for why (a recycled quarantined VA took the
    // device offline on every same-size ask), and note it is the ONE
    // give-back path — the three sites inside alloc() call it too.
    // The fenced variant (hard reap of a not-yet-vacant slot): the guard is
    // registered under the SAME mu_ hold that dropped the refs, so no
    // harvest can see these granules unfenced. A hard reap of an
    // already-VACANT slot arrives through plain release_span — its guard
    // from the original vacate is still standing (range-keyed) and covers
    // the now-band-idle granules identically.
    if (vacate_fence)
        register_vacate_guard_locked_(s.base, bytes, /*fenced=*/true,
                                      std::move(label));
    if (span_fenced_locked_(Span{s.base, bytes})) {
        retiring_spans_.emplace(s.base, bytes);
    } else {
        va_live_bytes_ -= bytes;
        va_give_clean_locked_(s.base, bytes);
    }
    // Newly idle granules are harvest material for the ladder's trims.
    // Bump the epoch and notify idle_cv_ ONLY — commit_cv_'s
    // peer-nappers are waiting on publishes, not frees, and herd-waking
    // them on every span free is pure mu_ churn (audit MEDIUM x2 on
    // e1d6a9f).
    if (freed_idle) {
        ++idle_epoch_;
        idle_cv_.notify_all();
    }
    return true;
}

bool VmmSpace::idle_span(Span s, bool vacate_fence,
                         std::string fence_label) noexcept {
    if (!initialised()) return false;
    if (abandoned()) return true;   // handled-dead, same as release_span
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_spans_.find(s.base);
    if (it == live_spans_.end()) return false;
    if (vacant_spans_.count(s.base)) {
        // Already idled: no-op, never double-decrement. Unreachable with
        // vacate_fence=true today (the reap's soft arm gates on !vacant()),
        // and this arm registers NO guard — a fence "armed" here would be a
        // caller's false belief. Tripwire, not a gate (audit r4 INFO).
        if (vacate_fence) {
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            if (k < 8 || (k & 0xFFu) == 0)
                spdlog::warn("[vmm] dev={} idle_span(fenced) on an ALREADY-"
                             "vacant span (base={:#x}) — no new guard is "
                             "registered; the original vacate's range-keyed "
                             "guard is the only cover (occurrence {})",
                             device_, s.base, k + 1);
        }
        return true;
    }
    const std::size_t bytes = it->second;   // STORED extent, never the ask
    // TRIPWIRE, not a gate: "only durable slots are ever idle_span'd" is the
    // premise trim()/yield_to_driver()'s kTierBoth lifetime-first ordering
    // rests on (a workspace vacancy is the one geometry that ordering could
    // mis-rank against durable Tier A, and it must not exist). The sole
    // caller today is the arena's slot reap, which vacates durable carves
    // only — this line pins the invariant against a future vacancy caller
    // instead of leaving it to a comment. Behaviour is unchanged either way.
    if (band_of_locked_(s.base) == Band::workspace) {
        static std::atomic<std::uint64_t> n{0};
        const auto k = n.fetch_add(1, std::memory_order_relaxed);
        if (k < 8 || (k & 0xFFu) == 0)
            spdlog::error("[vmm] dev={} idle_span on a WORKSPACE span "
                          "(base={:#x}, {} MiB) — violates the only-durable-"
                          "slots-vacate premise trim/yield's tier ordering "
                          "rests on (occurrence {})",
                          device_, s.base, bytes >> 20, k + 1);
    }
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.base + bytes, gran_);
    bool freed_idle = false;
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        if (gi < 0) continue;
        Granule& gr = granules_[static_cast<std::size_t>(gi)];
        if (gr.refs > 0 && --gr.refs == 0) {
            gr.lru = ++lru_clock_;
            freed_idle = true;
        }
        // Lazy decommit: the granule STAYS mapped (2.4.c) — and here the VA
        // stays held too, which is the whole point.
    }
    vacant_spans_.insert(s.base);
    // ATOMIC WITH THE REF DROP, by design: the loop above just made these
    // granules idle-harvestable, and this guard is what keeps a harvest off
    // them until the arena's lane-stream events fire. Registering it in a
    // separate call would leave a window in which a concurrent harvest
    // cuMemUnmaps a granule a still-enqueued kernel is reading — the exact
    // context-death class the fence exists to close.
    if (vacate_fence)
        register_vacate_guard_locked_(s.base, bytes, /*fenced=*/true,
                                      std::move(fence_label));
    // NO live_spans_.erase, NO va_give_locked_: the VA is genuinely still
    // held, so va_live_bytes_ stays charged and no other span can overlay
    // this range. Only PHYSICAL steal (harvest/trim of the now-idle
    // granules) is possible, and reclaim_span detects exactly that.
    if (freed_idle) {
        ++idle_epoch_;
        idle_cv_.notify_all();
    }
    return true;
}

bool VmmSpace::reclaim_span(Span s) noexcept {
    if (!initialised() || abandoned()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_spans_.find(s.base);
    if (it == live_spans_.end()) return false;
    const std::size_t bytes = it->second;
    if (span_fenced_locked_(Span{s.base, bytes})) return false;
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.base + bytes, gran_);
    // Pass 1 — VERIFY before touching anything: every granule still mapped.
    // committing/draining/unmapped all mean "not ours any more" (a harvester
    // claimed or took it) and the whole reclaim fails atomically.
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        if (gi < 0) return false;
        const Granule& gr = granules_[static_cast<std::size_t>(gi)];
        if (gr.state != GState::mapped || gr.quarantined) return false;
    }
    // Pass 2 — re-ref, mirroring idle_span's decrement one-for-one. Edge
    // granules shared with a live neighbour go N -> N+1, symmetric with
    // their N -> N-1 at idle_span.
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        ++granules_[static_cast<std::size_t>(gi)].refs;
    }
    vacant_spans_.erase(s.base);
    // The span is LIVE again: refs > 0 protect every granule from harvest,
    // so a guard that covers EXACTLY this span has nothing left to guard,
    // and leaving it would make a later legitimate trim of the RE-vacated
    // span audit-log against this reclaim's stale timestamp.
    //
    // A still-FENCED guard WIDER than the span is the one exception (audit
    // r4 HIGH, VA-reuse geometry): this span is a smaller re-carve at the
    // base of a fenced hard-reaped predecessor, and the guard's tail —
    // beyond this span's extent, refs==0, the old tenant's events unfired —
    // is protected by nothing but the guard. It must outlive the reclaim;
    // the arena sweep lifts it when the events fire, and the stale-audit
    // cost in this rare shape is accepted.
    if (auto git = vacate_guards_.find(s.base); git != vacate_guards_.end()) {
        VacateGuard& g = git->second;
        if (!g.fenced || (g.lo >= lo && g.hi <= hi)) {
            if (g.fenced && fenced_guard_count_ > 0) --fenced_guard_count_;
            vacate_guards_.erase(git);
            refresh_guard_bounds_locked_();
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// vacate fence / unmap audit
// ---------------------------------------------------------------------------

void VmmSpace::refresh_guard_bounds_locked_() noexcept {
    // Explicit first-element flag. The previous `hi == 0` sentinel meant a
    // guard with hi == 0 made the NEXT guard overwrite lo instead of min-ing
    // it, silently narrowing the hull — unreachable today (hi is always
    // align_up_(base + bytes) over a non-zero reservation) but the hull is
    // what unmap_or_restore_'s audit tripwire gates on, and a narrowed hull
    // is a skipped audit, not a crash. Cheap insurance.
    std::uintptr_t lo = 0, hi = 0;
    bool first = true;
    for (const auto& [b, g] : vacate_guards_) {
        (void)b;
        if (first) { lo = g.lo; hi = g.hi; first = false; }
        else { lo = std::min(lo, g.lo); hi = std::max(hi, g.hi); }
    }
    guard_lo_.store(lo, std::memory_order_relaxed);
    guard_hi_.store(hi, std::memory_order_relaxed);
    vacate_guard_count_.store(vacate_guards_.size(), std::memory_order_relaxed);
}

void VmmSpace::register_vacate_guard_locked_(std::uintptr_t base,
                                             std::size_t bytes, bool fenced,
                                             std::string label) noexcept {
    const std::int64_t now = steady_ms_();
    prune_vacate_guards_locked_(now);
    const std::uintptr_t lo = base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(base + bytes, gran_);
    // Registered covers only ever union upward, so the running max is exact.
    vacate_guard_max_bytes_ = std::max<std::size_t>(vacate_guard_max_bytes_, hi - lo);
    auto& g = vacate_guards_[base];
    // A re-vacate of a base whose old record lingers: fold, keeping the
    // fenced count honest (a still-fenced old record stays one fenced unit).
    if (!g.fenced && fenced) { ++fenced_guard_count_; g.first_fenced_ms = now; }
    if (g.fenced) {
        // NEVER SHRINK A STILL-FENCED COVER (audit r4 HIGH). The old
        // record's arena events are unfired: a hard-reaped span's freed VA
        // re-carved into a SMALLER slot at the same base re-registers here
        // on that slot's own vacate, and overwriting the extent exposed the
        // old span's tail — mapped, refs==0, events pending — to the very
        // next harvest. Union the covers; the arena merges the event sets
        // the same way (slot_fences_[base]), so the sweep lifts this record
        // only when EVERY vacate's events have fired. The label stays the
        // oldest tenant's — its kernels are the longest-trailing readers.
        // A fenced re-vacate that EXTENDS the cover brings unfired events
        // over granules this record never covered: the fence is genuinely
        // young again there, so its age restarts. A same-extent re-vacate
        // does not refresh it — that is how a leaked fence still ages out of
        // the budget rung's fence_blocked classification (round-8 audit).
        if (fenced && (lo < g.lo || hi > g.hi)) g.first_fenced_ms = now;
        g.lo = std::min(g.lo, lo);
        g.hi = std::max(g.hi, hi);
        g.vacated_ms = now;
    } else {
        g.lo = lo;
        g.hi = hi;
        g.vacated_ms = now;
        g.label = std::move(label);
        g.audit_hits = 0;
    }
    g.fenced = g.fenced || fenced;
    refresh_guard_bounds_locked_();
}

void VmmSpace::prune_vacate_guards_locked_(std::int64_t now_ms) noexcept {
    for (auto it = vacate_guards_.begin(); it != vacate_guards_.end(); ) {
        // NEVER prune a FENCED guard on age: readiness is the arena's events'
        // to decide, and an aged-out fence is exactly the unmap-under-kernels
        // window reopened. Un-fenced records exist only for the audit window.
        if (!it->second.fenced &&
            now_ms - it->second.vacated_ms > kVacateAuditWindowMs)
            it = vacate_guards_.erase(it);
        else
            ++it;
    }
    if (vacate_guards_.empty()) vacate_guard_max_bytes_ = 0;   // the walk bound's only reset besides abandon()
    refresh_guard_bounds_locked_();
}

void VmmSpace::lift_vacate_fence(std::uintptr_t base) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = vacate_guards_.find(base);
    if (it == vacate_guards_.end()) return;
    const bool was_fenced = it->second.fenced;
    if (was_fenced && fenced_guard_count_ > 0) --fenced_guard_count_;
    it->second.fenced = false;   // record stays for the audit window
    release_retired_va_locked_();
    prune_vacate_guards_locked_(steady_ms_());
    // The granules this fence was withholding are harvestable NOW. This
    // bump-and-notify was written to wake rungs parked in bounded idle waits
    // (audit r4 LOW); those waits were deleted under owner ruling R1 and
    // NOTHING waits on idle_cv_ today, so this is a no-op with a constant
    // cost, kept only so a future waiter sees the lift. See the declaration.
    if (was_fenced) {
        ++idle_epoch_;
        idle_cv_.notify_all();
    }
}

bool VmmSpace::span_fenced_locked_(Span s) const noexcept {
    if (fenced_guard_count_ == 0) return false;
    for (const auto& [base, guard] : vacate_guards_) {
        (void)base;
        if (guard.fenced && guard.lo < s.end() && s.base < guard.hi)
            return true;
    }
    return false;
}

bool VmmSpace::span_fenced(Span s) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return span_fenced_locked_(s);
}

void VmmSpace::release_retired_va_locked_() noexcept {
    for (auto it = retiring_spans_.begin(); it != retiring_spans_.end();) {
        const Span span{it->first, it->second};
        if (span_fenced_locked_(span)) { ++it; continue; }
        va_live_bytes_ -= span.bytes;
        va_give_clean_locked_(span.base, span.bytes);
        it = retiring_spans_.erase(it);
    }
}

bool VmmSpace::vacate_fence_blocks_locked_(std::uintptr_t va) const noexcept {
    // GUARDS MAY OVERLAP (audit r4 HIGH): a fenced hard-reaped span's freed
    // VA can be re-carved into smaller slots whose own vacates register
    // records at INTERIOR bases. The predecessor-by-base record is then not
    // the only candidate — an outer still-fenced guard covers addresses the
    // inner record's [lo, hi) does not, and testing only the predecessor
    // handed exactly those tail granules to the harvest with the outer
    // fence's events unfired. Walk every record with base <= va; the map is
    // small (pruned to the audit window) and this path only runs while
    // fenced_guard_count_ != 0, so the walk costs nothing where it matters.
    //
    // AND A GUARD CAN COVER va FROM A KEY ABOVE IT (audit r5 HIGH). Span
    // bases are kAlignVmm(512)-aligned, not granule-aligned, so a
    // mid-granule-based span's record keys up to gran_-1 bytes PAST its own
    // aligned-down cover lo. The harvest probes granule-aligned addresses:
    // for the HEAD granule of every such fenced span, va = lo < key, and a
    // walk that only descends never tests the guard — handing that granule
    // to the harvest with the lane-stream events unfired, the exact
    // vacate→unmap context-death class on a one-granule window per vacate.
    // Since lo == key & ~(gran_-1) structurally (both register arms derive
    // it from the map key), only keys in (va, va + gran_) can reach down to
    // va: probe those first — typically zero or one — then walk down.
    for (auto it = vacate_guards_.upper_bound(va);
         it != vacate_guards_.end() && it->first < va + gran_; ++it) {
        const VacateGuard& g = it->second;
        if (g.fenced && va >= g.lo && va < g.hi) return true;
    }
    // BOUNDED WALK: a guard's key is its lo, so a guard starting more than the
    // largest cover ever registered below va cannot reach va. Without this
    // bound every NON-blocked granule (the common case) paid the full
    // descending walk, once per candidate granule inside harvest_idle_locked_
    // -- O(granules x guards) under mu_, worst exactly in model-switch storms.
    for (auto it = vacate_guards_.upper_bound(va);
         it != vacate_guards_.begin(); ) {
        --it;
        if (it->first + vacate_guard_max_bytes_ <= va) break;
        const VacateGuard& g = it->second;
        if (g.fenced && va >= g.lo && va < g.hi) return true;
    }
    return false;
}

void VmmSpace::unmap_audit_(std::uintptr_t va) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    // Overlap-aware for the same reason vacate_fence_blocks_locked_ is —
    // an unmap inside an OUTER record's tail must still carry the audit
    // line. First covering record walking down by base (the innermost).
    auto hit = vacate_guards_.end();
    for (auto it = vacate_guards_.upper_bound(va);
         it != vacate_guards_.begin(); ) {
        --it;
        if (va >= it->second.lo && va < it->second.hi) { hit = it; break; }
    }
    if (hit == vacate_guards_.end()) {
        // Above-key geometry, mirroring vacate_fence_blocks_locked_ (audit
        // r5 HIGH): the head granule of a mid-granule-based span keys past
        // its own cover lo, and without this probe the tripwire built for
        // exactly the head-granule unmap class is silent in the one
        // geometry where the fence used to fail.
        for (auto it = vacate_guards_.upper_bound(va);
             it != vacate_guards_.end() && it->first < va + gran_; ++it) {
            if (va >= it->second.lo && va < it->second.hi) { hit = it; break; }
        }
    }
    if (hit == vacate_guards_.end()) return;
    auto it = hit;
    VacateGuard& g = it->second;
    const std::int64_t ago = steady_ms_() - g.vacated_ms;
    if (ago > kVacateAuditWindowMs) return;
    // A whole-span disposition is thousands of granules; first hit and every
    // 256th carry the line, the count carries the rest.
    const auto n = ++g.audit_hits;
    if (n == 1 || (n & 0xFFu) == 0)
        spdlog::warn("[unmap-audit] dev={} base={:#x} tenant={} "
                     "vacated_ms_ago={} (granule va={:#x}, hit {} of this "
                     "span)",
                     device_, it->first,
                     g.label.empty() ? "<unknown>" : g.label, ago, va, n);
}

// ---------------------------------------------------------------------------
// pins / capture gate
// ---------------------------------------------------------------------------

void VmmSpace::pin(Span s, std::uint8_t bits) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.end(), gran_);
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        if (gi >= 0) granules_[static_cast<std::size_t>(gi)].pins |= bits;
    }
}

void VmmSpace::unpin(Span s, std::uint8_t bits) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.end(), gran_);
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        if (gi >= 0) granules_[static_cast<std::size_t>(gi)].pins &=
            static_cast<std::uint8_t>(~bits);
    }
}

namespace {
unsigned capture_sensitive_active = 0; // protected by g_capture_mu
thread_local unsigned capture_sensitive_depth = 0;
}

VmmSpace::CaptureSensitiveClaim::CaptureSensitiveClaim() noexcept {
    std::lock_guard lk(g_capture_mu);
    if (capture_sensitive_depth == 0) {
        if (g_capture_gate.load(std::memory_order_relaxed) != 0) return;
        ++capture_sensitive_active;
    }
    ++capture_sensitive_depth;
    held_ = true;
}

void VmmSpace::CaptureSensitiveClaim::release() noexcept {
    if (!held_) return;
    std::lock_guard lk(g_capture_mu);
    held_ = false;
    assert(capture_sensitive_depth > 0);
    if (--capture_sensitive_depth == 0) {
        assert(capture_sensitive_active > 0);
        --capture_sensitive_active;
        g_capture_cv.notify_all();
    }
}

void VmmSpace::capture_gate_enter() {
    std::unique_lock lk(g_capture_mu);
    const auto owner = std::this_thread::get_id();
    if (g_capture_owner.load(std::memory_order_relaxed) == owner) {
        g_capture_gate.fetch_add(1, std::memory_order_release);
        return;
    }
    if (capture_sensitive_depth != 0)
        throw std::logic_error("capture cannot begin inside a driver/event batch");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    if (!g_capture_cv.wait_until(lk, deadline, [] {
            return g_capture_gate.load(std::memory_order_relaxed) == 0;
        }))
        throw std::runtime_error("capture barrier timed out waiting for another capture");
    g_capture_owner.store(owner, std::memory_order_release);
    g_capture_gate.store(1, std::memory_order_release);
    if (!g_capture_cv.wait_until(lk, deadline, [] { return capture_sensitive_active == 0; })) {
        g_capture_owner.store(std::thread::id{}, std::memory_order_release);
        g_capture_gate.store(0, std::memory_order_release);
        g_capture_cv.notify_all();
        throw std::runtime_error("capture barrier timed out draining driver/event batches");
    }
}

void VmmSpace::capture_gate_exit() noexcept {
    std::lock_guard lk(g_capture_mu);
    assert(g_capture_owner.load(std::memory_order_relaxed) == std::this_thread::get_id());
    assert(g_capture_gate.load(std::memory_order_relaxed) > 0);
    if (g_capture_gate.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        g_capture_owner.store(std::thread::id{}, std::memory_order_release);
        g_capture_cv.notify_all();
    }
}

bool VmmSpace::capture_gate_up() noexcept {
    return g_capture_gate.load(std::memory_order_acquire) > 0;
}

// ---------------------------------------------------------------------------
// trim / empty_cache
// ---------------------------------------------------------------------------

VmmSpace::TrimReport VmmSpace::trim(std::size_t driver_free_now,
                                    std::size_t driver_free_target,
                                    std::size_t min_retain) noexcept {
    TrimReport rep;
    if (!initialised() || abandoned()) return rep;
    // Held for the WHOLE trim, not tested once: both passes below issue driver
    // calls after harvesting under mu_, and a gate rising mid-trim cannot be
    // honoured by bailing out once granules are already unmapped.
    DriverClaim claim(*this);
    if (!claim) return rep;   // capture window: no cuMem traffic (2.8.a)
    if (driver_free_now >= driver_free_target) return rep;
    std::size_t deficit = driver_free_target - driver_free_now;

    const auto& a = vmm::api();
    // Pass 1: POOLED handles are free to give back.
    std::vector<CUmemGenericAllocationHandle> to_release;
    {
        std::lock_guard<std::mutex> lk(mu_);
        while (!pool_.empty() && deficit > 0) {
            to_release.push_back(pool_.front());
            pool_.pop_front();
            // Out of pool_ and not yet released: charge until the driver has it.
            harvest_inflight_.fetch_add(gran_, std::memory_order_relaxed);
            deficit -= std::min(deficit, gran_);
        }
    }
    for (auto h : to_release) {
        if (abandoned()) break;   // 2.4.e
        va_calls_.fetch_add(1, std::memory_order_relaxed);
        (void)a.MemRelease(h);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
        harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
        rep.pooled_released += gran_;
    }

    // Pass 2: ref==0, unpinned, unquarantined, mapped granules — but never
    // below min_retain committed bytes.
    //
    // SELECTION IS harvest_idle_locked_'s, NOT A SECOND COPY OF IT. This loop
    // used to carry its own victim scan, and the two drifted: the harvest grew
    // an exclusion window, a per-victim ledger discipline and a multi-chunk VA
    // stamping fix that this scan had to be given separately. Routing both
    // through one selector is what stops the next such fix landing in one place
    // only — and it hands trim the band preference and the
    // distance-from-frontier ordering for free.
    //
    //   - WORKSPACE FIRST. Trim gives memory back to a driver under genuine
    //     foreign pressure. Disposable bytes are the right ones to give: a
    //     workspace granule costs a re-commit, a durable one costs a PCIe
    //     re-read of a model. Only when workspace has nothing left does it
    //     reach durable.
    //   - COLD TAIL FIRST, then age, so a trim does not shatter the middle of
    //     a mapped run the way global LRU did.
    //   - VACANT SPANS WHOLE, and last. A fence trim taking two granules out
    //     of a vacated 4898 MiB weight slot returns 4 MiB and forces a full
    //     cold reload of the slot.
    //
    // BATCHED, holding no lock across the driver calls, exactly like the
    // rungs: the old form re-scanned every granule on the card under mu_ for
    // EACH granule it took, which is quadratic in the deficit at the precise
    // moment the card is under pressure. harvest_inflight_ already covers the
    // pick-to-unmap window, which is what makes the batch safe.
    while (deficit > 0) {
        std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> victims;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (committed_bytes_ <= min_retain) break;
            const std::size_t room_g = (committed_bytes_ - min_retain) / gran_;
            const std::size_t want_g =
                std::min(room_g, (deficit + gran_ - 1) / gran_);
            if (want_g == 0) break;
            // span_atomic=FALSE at both: every victim below is MemRelease'd, so
            // a Tier B overshoot is bytes handed to the driver that this trim
            // was never asked for and that must be re-bought over PCIe. A
            // 256 MiB fence deficit taking a 4898 MiB vacated slot whole is
            // ~4,900 driver calls under the shared lock — the amplification this
            // design exists to remove, arriving through the fix for it.
            // kTierBoth: same lifetime-first rationale as yield_to_driver's
            // note — a workspace vacancy, the one geometry this could
            // mis-order against durable Tier A, does not exist.
            const std::size_t got =
                harvest_idle_locked_(want_g, Band::workspace, 0, 0, false,
                                     kTierBoth, victims);
            if (got < want_g)
                (void)harvest_idle_locked_(want_g - got, Band::durable, 0, 0,
                                           false, kTierBoth, victims);
            // NOT harvest_peer_locked_: that counter means "an allocation had
            // to cross the bands", which is a frontier-placement signal. A
            // trim deliberately visits both and would drown it.
            //
            // min_retain IS NOW RESPECTED, by want_g and by span_atomic=false
            // together. want_g has always been clamped to (committed - min_retain)
            // /gran_; what defeated it was Tier B overshooting want_g by a whole
            // vacant span, so a 128-granule budget could take 2,449. With the
            // overshoot off at this consumer, the clamp is the bound it reads
            // like. It is still checked per batch rather than per granule, so a
            // peer's concurrent commit can move committed_bytes_ underneath the
            // batch — a hint, not a ledger invariant.
        }
        if (victims.empty()) break;
        std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> t_ok;
        t_ok.reserve(victims.size());
        bool dead = false;
        for (const auto& [va, h] : victims) {
            if (abandoned()) { dead = true; break; }   // 2.4.e
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            // Failure restores + quarantines the granule; quarantine excludes
            // it from the next pick, so the loop still advances. SKIP, do not
            // abort the trim: that is the pre-existing behaviour, and it is the
            // right one — a quarantined granule shrinks the candidate set, so
            // the outer loop still terminates, while aborting would leave a
            // driver under genuine shortfall un-served because of one bad
            // mapping.
            if (!unmap_or_restore_(va, h, "trim")) continue;
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            (void)a.MemRelease(h);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
            harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
            t_ok.emplace_back(va, h);
            ++rep.granules_unmapped;
            rep.bytes_unmapped += gran_;
            deficit -= std::min(deficit, gran_);
        }
        // drain-final: the unmaps have landed, the VAs may be re-served. On an
        // abandoned break the tail stays draining forever, the honest record
        // of a mapping that leaks with the context.
        finalize_drained_(t_ok, t_ok.size());
        if (dead) break;
        // TERMINATION, with no counter and no timer: every iteration either
        // takes at least one granule out of the idle set (t_ok non-empty, so
        // deficit falls) or quarantines at least one (permanently excluded
        // from every later harvest). Both shrink the candidate set, so
        // `victims` eventually comes back empty and the guard above breaks.
    }
    if (rep.pooled_released + rep.bytes_unmapped > 0)
        spdlog::info("[vmm] dev={} trim: released {} MiB pooled + {} MiB idle "
                     "granules back to the driver",
                     device_, rep.pooled_released >> 20, rep.bytes_unmapped >> 20);
    return rep;
}

VmmSpace::TrimReport VmmSpace::empty_cache() noexcept {
    // The whole pool plus every idle granule, same exclusions.
    return trim(0, ~std::size_t(0) >> 1, 0);
}

// ---------------------------------------------------------------------------
// quarantine / abandon
// ---------------------------------------------------------------------------

void VmmSpace::quarantine(Span s) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.end(), gran_);
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        if (gi < 0) continue;
        Granule& gr = granules_[static_cast<std::size_t>(gi)];
        if (!gr.quarantined) {
            gr.quarantined = true;
            quarantined_bytes_ += gran_;
        }
    }
}

void VmmSpace::quarantine_idle(Span s) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uintptr_t lo = s.base & ~(gran_ - 1);
    const std::uintptr_t hi = align_up_(s.end(), gran_);
    for (std::uintptr_t g = lo; g < hi; g += gran_) {
        const long gi = gindex_(g);
        if (gi < 0) continue;
        Granule& gr = granules_[static_cast<std::size_t>(gi)];
        // ONLY mapped ref==0 granules — see the header. A refs>0 granule
        // belongs to a live span (the range was legitimately re-served after
        // a hard reap gave the VA back), and refs already keep every harvest
        // off it; poisoning it would leak the bytes for the process life the
        // moment that innocent tenant releases. A granule that is not even
        // mapped is not ours to freeze either (a harvester already took it;
        // its disposition ran or will run under its own rules).
        if (gr.state != GState::mapped || gr.refs != 0) continue;
        if (!gr.quarantined) {
            gr.quarantined = true;
            quarantined_bytes_ += gran_;
        }
    }
}

void VmmSpace::abandon() noexcept {
    // PUBLISH FIRST, THEN DRAIN THE DRIVER (owner order, 2026-08-30). With
    // abandoned_ visible, every NEW DriverClaim fails; taking drv_gate_
    // exclusive then waits out exactly the batches already inside their cuMem
    // calls. When the unique lock is granted, the driver is quiet and stays
    // quiet — the old "up to one in-flight call per thread" residual is
    // closed. The hang trade-off is documented at DriverClaim.
    //
    // The gate is taken and RELEASED before mu_: the batches hold drv_gate_
    // shared while taking mu_ inside, so holding exclusive across our own mu_
    // acquisition below would deadlock against a batch that holds shared and
    // wants mu_. Order everywhere is drv_gate_ -> mu_, never inverted.
    abandoned_.store(true, std::memory_order_release);
    { std::unique_lock<std::shared_mutex> drain(drv_gate_); }
    std::lock_guard<std::mutex> lk(mu_);
    // Zero the harvest counter AFTER the drain. The old underflow race — a
    // disposition thread reading abandoned()==false for victim K and running
    // its fetch_sub after this zeroing — is now structurally impossible: every
    // disposition loop runs under a shared drv_gate_ hold, and the drain above
    // waited all of those out before we got here. No fetch_sub can follow this
    // store, on any interleaving.
    harvest_inflight_.store(0, std::memory_order_relaxed);
    // State-only from here: ZERO further driver calls on the dead device (the
    // gate guarantees it now, not just the per-victim checks). Handles leak to
    // process exit by design (2.4.e).
    //
    // Capture the pool BEFORE clearing it. The literal `0` this used to pass was
    // evaluated after pool_.clear(), so the one figure an operator needs at
    // device death — how much physical just leaked — always printed zero.
    const std::size_t pool_leak = pool_.size() * gran_;
    pool_.clear();
    for (auto& bs : bands_) {
        bs.free_by_addr.clear();
        for (auto& b : bs.buckets) b.clear();
    }
    // Frontiers collapse with the tables: an abandoned space owns no
    // territory, so nothing here can answer a band question afterwards.
    for (auto& c : chunks_) { c.dur_hw = c.base; c.ws_lw = c.base + c.bytes; }
    live_spans_.clear();
    retiring_spans_.clear();
    vacant_spans_.clear();
    // Vacate guards die with the tables: nothing can unmap on an abandoned
    // space (the gate guarantees zero further cuMem calls), so a standing
    // fence protects nothing and a lingering audit record describes VAs the
    // space no longer owns.
    vacate_guards_.clear();
    vacate_guard_max_bytes_ = 0;
    fenced_guard_count_ = 0;
    refresh_guard_bounds_locked_();
    // ZEROED BESIDE THE MAP IT COUNTS, like harvest_inflight_ above. Clearing
    // live_spans_ while leaving this charged left the one counter va_alarm
    // keys on reporting spans that no longer exist on a dead device. The
    // three subtractions in alloc() that can still run afterwards are clamped
    // for the same reason — this store makes them all no-ops instead of a
    // size_t wrap to ~SIZE_MAX, which would pin va_alarm true forever and put
    // an absurd va_live on every diagnostic line for the rest of the process.
    va_live_bytes_ = 0;
    spdlog::warn("[vmm] dev={} ABANDONED: {} MiB committed + {} MiB pool leak "
                 "until process exit (device offline)",
                 device_, committed_bytes_ >> 20, pool_leak >> 20);
}

// ---------------------------------------------------------------------------
// accounting
// ---------------------------------------------------------------------------

VmmSpace::Stats VmmSpace::stats() const noexcept {
    Stats st;
    std::lock_guard<std::mutex> lk(mu_);
    st.budget          = budget_;
    st.va_reserved     = va_reserved_;
    st.va_live         = va_live_bytes_;
    st.committed       = committed_bytes_;
    st.pool_held       = pool_.size() * gran_;
    st.in_flight       = in_flight_bytes_;
    // Stashed handles are live cuMemCreate allocations the NVML probe
    // charges to this process; leaving them out of the export made the
    // watchdog's identity read a trim's own harvest as FOREIGN pressure —
    // squeeze inflated, eff_budget shrank for the very ask holding the
    // stash, which trimmed more and stashed more (the self-feeding
    // "4.6 GiB self-process growth" loop on maltose cold loads, and the
    // second face of the in_flight hole 45a32ea closed).
    st.stash           = stash_outstanding_.load(std::memory_order_relaxed);
    // See the field's note: the arena-side mirrors spend against this term and
    // had no way to read it.
    st.harvest_inflight =
        harvest_inflight_.load(std::memory_order_relaxed);
    st.physical        = physical_bytes_.load(std::memory_order_relaxed);
    st.quarantined     = quarantined_bytes_;
    st.va_live_peak    = va_live_peak_;
    st.committed_peak  = committed_peak_;
    st.reserved_peak   = reserved_peak_;
    st.budget_squeeze  = squeeze_.load(std::memory_order_relaxed);
    st.phys_granted_hw = phys_granted_hw_.load(std::memory_order_relaxed);
    st.last_shortfall_ms = last_attack_ms_.load(std::memory_order_relaxed);
    st.driver_va_calls = va_calls_.load(std::memory_order_relaxed);
    st.allocs           = allocs_.load(std::memory_order_relaxed);
    st.allocs_zero_call = allocs_zero_call_.load(std::memory_order_relaxed);
    st.rung_entries     = rung_entries_.load(std::memory_order_relaxed);
    st.cross_band_takes = cross_band_takes_.load(std::memory_order_relaxed);
    st.frontier_moves   = frontier_moves_.load(std::memory_order_relaxed);
    std::size_t idle = 0, pinned = 0, fenced_idle = 0, draining = 0;
    // Per-band sums come from the same single walk, keyed off the frontier —
    // no second pass and no tag.
    for (std::size_t ci = 0; ci < chunks_.size(); ++ci) {
        const auto& c = chunks_[ci];
        const std::size_t base = granule_base_[ci];
        const std::size_t n    = c.bytes / gran_;
        for (std::size_t k = 0; k < n; ++k) {
            const Granule& gr = granules_[base + k];
            const std::uintptr_t va = c.base + k * gran_;
            const bool dur = va < c.dur_hw;
            const bool ws  = va >= c.ws_lw;
            // The gap is the third row, not a hole in the census: a contracted
            // granule keeps its mapping while it changes hands, so committed
            // bytes really can live here. dur/ws/gap partition the chunk, so the
            // three rows sum to `committed` exactly.
            const bool gap = !dur && !ws;
            if (gr.state == GState::mapped) {
                if (dur) st.committed_durable   += gran_;
                if (ws)  st.committed_workspace += gran_;
                if (gap) st.committed_gap       += gran_;
                if (gr.refs == 0 && gr.pins == 0 && !gr.quarantined) {
                    idle += gran_;
                    if (dur) st.idle_durable   += gran_;
                    if (ws)  st.idle_workspace += gran_;
                    if (gap) st.idle_gap       += gran_;
                    // idle_fenced is NOT measured here — see the guard-driven
                    // pass after this walk, and the note there for why a
                    // per-granule probe was the wrong shape.
                }
            }
            if (gr.state == GState::draining) draining += gran_;
            if (gr.pins != 0) pinned += gran_;
        }
    }
    // FENCED IDLE, DRIVEN FROM THE GUARDS RATHER THAN FROM THE GRANULES.
    //
    // The obvious shape — test each idle granule with
    // vacate_fence_blocks_locked_ inside the walk above — is O(idle granules x
    // guards) and cannot be rescued by a bounding-interval gate. That probe
    // walks vacate_guards_ descending with no early exit unless it finds a
    // covering fence, so every NON-blocked granule (the common case) pays the
    // full walk; and guard_lo_/guard_hi_ is a single union hull, so two guards
    // at opposite ends of the carve make it span the whole reservation and
    // reject nothing. A model-switch storm — precisely when this term matters
    // — scatters guards across the durable band and degenerates the hull.
    //
    // That cost lands in the worst possible place: stats() is called by
    // admissible_bytes(), which make_room and evict_unpinned_for call ONCE PER
    // EVICTION CANDIDATE, and the whole walk runs under mu_, the lock every
    // alloc and release_span contends. It is the profile-parse outage shape,
    // O(N) work under a dispatch-path lock.
    //
    // Inverted, it is O(guards + fenced bytes / gran_), each fenced granule
    // paying gindex_'s linear scan of chunks_ (one to a handful) — the guard scan
    // includes UN-fenced records, which linger 30 s for the unmap audit, plus
    // an O(k log k) sort of the k fenced covers. Covers are merged first
    // because register_vacate_guard_locked_'s union arm and overlapping
    // hard-reap guards can cover the same granule twice, and double-counting
    // would break the idle_fenced <= committed_idle invariant the [fb-oom]
    // line's reading depends on. The scratch vector is a member so this
    // takes no allocator round-trip under mu_ — stats() sits on make_room's
    // per-candidate path, and that is the lock every alloc contends.
    if (fenced_guard_count_ != 0) fenced_idle = fenced_idle_locked_(0, 0, -1);
    st.committed_idle = idle;
    st.idle_fenced    = fenced_idle;
    st.draining       = draining;
    {
        // Consistent (call, rc, ms) triple: the writer stores ms then
        // packed; read packed, ms, packed and retry if packed moved.
        std::uint64_t p = 0; std::int64_t ms = -1;
        bool stable = false;
        for (int tries = 0; tries < 4 && !stable; ++tries) {
            const std::uint64_t s0 = last_drv_fail_seq_.load(std::memory_order_acquire);
            if (s0 & 1u) continue;                       // writer mid-store
            p  = last_drv_fail_packed_.load(std::memory_order_relaxed);
            ms = last_drv_fail_ms_.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            stable = last_drv_fail_seq_.load(std::memory_order_relaxed) == s0;
        }
        // A torn read (four consecutive changes — a shortfall storm) reports
        // the WHOLE triple as unknown (-1), never a call/rc from one failure
        // beside an age from another, and never a stale pair presented as
        // whole (round-8 audit).
        if (stable) {
            st.last_drv_fail_call = static_cast<int>(p >> 32);
            st.last_drv_fail_rc   = static_cast<int>(static_cast<std::uint32_t>(p));
            st.last_drv_fail_age_ms = ms < 0 ? -1 : steady_ms_() - ms;
        } else {
            st.last_drv_fail_call   = -1;
            st.last_drv_fail_rc     = -1;
            st.last_drv_fail_age_ms = -1;
        }
    }
    st.va_leaked      = va_leaked_;
    st.pinned         = pinned;
    st.va_territory_durable   = territory_bytes_locked_(Band::durable);
    st.va_territory_workspace = territory_bytes_locked_(Band::workspace);
    st.va_unassigned          = unassigned_bytes_locked_();
    st.va_largest_durable     = band_largest_va_locked_(Band::durable);
    st.va_largest_workspace   = band_largest_va_locked_(Band::workspace);
    // Backing available after outstanding vacate fences retire. Admission and
    // eviction use this predictive credit; only reclaim_span checks current
    // fence readiness. Withholding the credit here would make every freshly
    // fenced eviction appear to free zero bytes and evict further warm models.
    // Cost: |vacant_spans_| is one entry per vacant slot; the
    // granule sweep above already walks every granule, so this is strictly
    // cheaper than what the function does today, under the same mu_ hold.
    std::size_t vbacked = 0;
    for (const std::uintptr_t base : vacant_spans_) {
        const auto lit = live_spans_.find(base);
        if (lit == live_spans_.end()) continue;
        const std::uintptr_t lo = base & ~(gran_ - 1);
        const std::uintptr_t hi = align_up_(base + lit->second, gran_);
        bool all_backed = true;
        for (std::uintptr_t g = lo; g < hi && all_backed; g += gran_) {
            const long gi = gindex_(g);
            if (gi < 0) { all_backed = false; break; }
            const Granule& gr = granules_[static_cast<std::size_t>(gi)];
            if (gr.state != GState::mapped || gr.quarantined)
                all_backed = false;
        }
        if (all_backed) vbacked += lit->second;
    }
    st.vacant_backed = vbacked;
    // The best a SINGLE ask could do, whichever band it lands in. This is
    // <= what one global free list would have reported (a band's claimable
    // run is its own free blocks plus the gap, which is a subset), so every
    // consumer gets a more conservative number than before, never a looser
    // one. max_contiguous_bytes()'s consumers are tile and batch sizers, and
    // erring low there costs a smaller tile; erring high costs an OOM
    // mid-decode.
    st.va_largest_free =
        std::max(st.va_largest_durable, st.va_largest_workspace);
    // TWO ARMS, BECAUSE THE SPLIT GAVE VA A SECOND WAY TO RUN OUT.
    //
    // Arm 1, unchanged: 80 percent of the whole reservation is live. That is
    // the process-wide exhaustion this alarm was built for, back when one free
    // list spanned the reservation and it was the only shape available.
    //
    // Arm 2 is the BAND-LOCAL shape, and arm 1 structurally cannot see it.
    // va_take_locked_ searches one band's free list; extension can only claim
    // from the gap plus the peer's frontier tail; and the gap only shrinks,
    // because territory returns solely on the peer's demand. So a band can
    // refuse with Fail::va_exhausted while va_live sits at a fifth of the
    // reservation and the other band holds the rest — the one alarm meant to
    // precede that failure could not fire for the only form of it that is now
    // reachable.
    //
    // The condition: nothing left in the gap, so neither band can grow any
    // further, AND some band's largest claimable run has collapsed to under an
    // eighth of the territory that band owns. Both halves are needed — a small
    // largest-run while the gap is fat is just a packed band with room to
    // extend, which is normal and not an alarm.
    //
    // DIAGNOSTIC ONLY. This flag gates no allocation and no admission decision
    // — it appears in occupancy() and the granule map's header — so the
    // eighth is a reporting threshold, not a tunable in a capacity path.
    const auto band_starved = [&](std::size_t largest,
                                  std::size_t territory) noexcept {
        return territory > 0 && largest * 8 < territory;
    };
    st.va_alarm =
        (va_live_bytes_ * 5 >= va_reserved_ * 4)          // 80 percent
        || (st.va_unassigned == 0 &&
            (band_starved(st.va_largest_durable, st.va_territory_durable) ||
             band_starved(st.va_largest_workspace, st.va_territory_workspace)));
    return st;
}

std::size_t VmmSpace::servable_now(Band band) const noexcept {
    const Stats st = stats();
    // The SAME six terms alloc() spends against: effective budget (budget
    // minus squeeze), committed, in_flight, pool, stash_outstanding,
    // harvest_inflight. This function predates the squeeze retrofit that
    // landed on admissible_bytes/would_need/max_admissible/layout_view and
    // was the only sibling missed, so it over-reported by exactly the
    // squeeze — 528 MiB advertised against 16 MiB obtainable on the
    // 2026-09-01 canary, next to a 25 MiB ask being refused. Not cosmetic:
    // max_contiguous_bytes() returns this verbatim to every tile and batch
    // sizer, and the squeeze is largest precisely when the card is tightest
    // (root-cause D5). harvest_inflight_ is an atomic read AFTER stats()
    // released mu_ — no lock added (audit A4).
    const std::size_t eff =
        st.budget > st.budget_squeeze ? st.budget - st.budget_squeeze : 0;
    const std::size_t spoken_for =
        st.committed + st.pool_held + st.in_flight + st.stash
      + harvest_inflight_.load(std::memory_order_relaxed);
    // THE PHYSICAL TERM STAYS CARD-WIDE, and this is a deliberate answer to
    // an obvious-looking "fix". It is tempting to band-scope committed_idle
    // here, so a workspace ask is told only about workspace idle. That would
    // be WRONG, and measurably too conservative: the cross-band escape lets
    // either band reach the peer's idle — Tier A granules directly, vacant
    // spans whole — so every idle granule on the card genuinely is obtainable
    // by this ask. Scoping it would halve the number a tile sizer sees on an
    // image card, where idle is overwhelmingly durable, for no gain in safety.
    //
    // Physical is one shared ledger. Bands partition VA and granule OWNERSHIP,
    // not bytes. That is also why admissible_bytes, admissible_from,
    // would_need and max_admissible_bytes are NOT band-scoped: they are
    // fungible-byte questions, their proofs are about the budget, and every
    // one of those proofs survives the split untouched. Do not "complete" the
    // lockstep by scoping them — the divergence to avoid is between what
    // admission promises and what alloc() delivers, and alloc() spends the
    // same shared budget.
    // FENCE-BLOCKED IDLE IS DELIBERATELY *NOT* SUBTRACTED HERE. Stats::
    // idle_fenced measures it, and the temptation to net it out of this term
    // is obvious — a fenced granule is one no harvest can take, so promising
    // it looks like the same over-report this function's own note warns
    // about. Two reasons it is wrong HERE, and both have to hold before
    // anyone re-adds it.
    //
    // 1. EVERY POLICY CONSUMER OF THIS NUMBER IS PREDICTIVE, NOT IMMEDIATE
    //    (the other three readers are telemetry: the [fb-oom] line, the
    //    [alloc-outcomes] census's servable_ws, and the /vram/map
    //    dashboard). The policy callers are tile and batch sizers
    //    deciding what to run NEXT — pick_vae_tile_* via arena_max_contiguous
    //    in sdxl_helpers and anima_pipeline, and their step-downs. A fence is
    //    transient by construction: it lifts as soon as the lane streams
    //    drain past the vacate, and half of them are gone inside ~700 ms.
    //    The bytes a sizer is asking about are bytes it will spend after
    //    that, so counting them is the ACCURATE answer for this question,
    //    not a generous one.
    //
    //    ONE READER IS IMMEDIATE, and "every" would be false without naming
    //    it: sdxl_helpers' reduce_config re-reads this number inside the
    //    VAE-decode OOM retry loop, stepping the config down until the
    //    formula peak fits the CURRENT run. Over-reporting there costs extra
    //    throws (a config too large for the moment passes the check, is
    //    retried, and throws again), never a wrong final answer: the ladder
    //    is finite and rethrows the original OOM at the smallest config.
    //    Acceptable, and the same status quo it had before this term
    //    existed.
    //
    // 2. UNDER-REPORTING HERE BUYS EVICTIONS, NOT SMALLER TILES. The note
    //    above ("erring low costs a smaller tile") is incomplete and must
    //    not be used to justify the subtraction. pick_vae_tile_* does not
    //    only size against this number — when the ask does not fit it walks
    //    the eviction list and returns components_to_evict, which the SDXL
    //    callers unload immediately (pre_evict_tokens in sdxl_helpers). The
    //    anima callers read only tile_size/tile_batch and drop that field —
    //    itself a suspect worth its own look, since the selector's contract
    //    sizes the tile against memory those evictions would free. So a
    //    peer's model switch, which fences several GiB for a fraction of a
    //    second, would fund an SDXL component eviction and a cold reload
    //    that nothing needed, every time it overlapped a decode.
    //
    // The place the distinction genuinely bites is an IMMEDIATE allocation,
    // and that is the ladder in alloc() — which does not consult this
    // function. Until there is evidence that fence-blocked idle is what
    // refuses those asks (Stats::idle_fenced on the [fb-oom] line is the
    // instrument for exactly that), this stays a measurement and changes no
    // behaviour. Do not wire it into a policy term on the strength of the
    // hypothesis alone.
    const std::size_t physical =
        st.committed_idle + st.pool_held +
        (eff > spoken_for ? eff - spoken_for : 0);
    // THE VA TERM IS BAND-SCOPED, because that one is not fungible. A run in
    // durable's territory cannot serve a workspace ask at all — a band's
    // search cannot even see it. Reporting the better of the two, as
    // st.va_largest_free does for the census, would advertise a contiguous run
    // to a caller that structurally cannot be given it.
    const std::size_t va_run = band == Band::durable ? st.va_largest_durable
                                                     : st.va_largest_workspace;
    return std::min(va_run, physical);
}

bool VmmSpace::owns(std::uintptr_t p) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& c : chunks_)
        if (p >= c.base && p < c.base + c.bytes) return true;
    return false;
}

std::size_t VmmSpace::live_bytes_at(std::uintptr_t p) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = live_spans_.find(p);
    return it == live_spans_.end() ? 0 : it->second;
}

std::optional<Span> VmmSpace::allocation_span(std::uintptr_t p) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_spans_.upper_bound(p);
    if (it == live_spans_.begin()) return std::nullopt;
    --it;
    if (p - it->first >= it->second) return std::nullopt;
    return Span{it->first, it->second};
}

std::vector<Span> VmmSpace::va_windows() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Span> out;
    out.reserve(chunks_.size());
    for (const auto& c : chunks_) out.push_back(Span{c.base, c.bytes});
    return out;
}

std::vector<std::string> VmmSpace::layout_lines() const {
    std::vector<std::string> out;
    const Stats st = stats();
    out.push_back("vmm dev=" + std::to_string(device_) +
                  " budget=" + std::to_string(st.budget >> 20) +
                  "MiB committed=" + std::to_string(st.committed >> 20) +
                  "MiB (idle " + std::to_string(st.committed_idle >> 20) +
                  "MiB) pool=" + std::to_string(st.pool_held >> 20) +
                  "MiB va_live=" + std::to_string(st.va_live >> 20) +
                  "MiB va_largest_free=" + std::to_string(st.va_largest_free >> 20) +
                  "MiB drv_calls=" + std::to_string(st.driver_va_calls) +
                  (st.va_alarm ? " VA_ALARM" : ""));
    // ONE ROW PER BAND, added rather than folded in: an operator staring at
    // this dump to explain a refusal needs to know which band was short, and a
    // single merged total cannot say.
    out.push_back("  band durable   territory=" +
                  std::to_string(st.va_territory_durable >> 20) +
                  "MiB committed=" + std::to_string(st.committed_durable >> 20) +
                  "MiB (idle " + std::to_string(st.idle_durable >> 20) +
                  "MiB) largest_free=" + std::to_string(st.va_largest_durable >> 20) + "MiB");
    out.push_back("  band workspace territory=" +
                  std::to_string(st.va_territory_workspace >> 20) +
                  "MiB committed=" + std::to_string(st.committed_workspace >> 20) +
                  "MiB (idle " + std::to_string(st.idle_workspace >> 20) +
                  "MiB) largest_free=" + std::to_string(st.va_largest_workspace >> 20) + "MiB");
    // The gap row exists so the three committed figures reconcile against
    // `committed` above. va_unassigned is VA; committed/idle here are backing
    // that a contraction handed over still mapped.
    out.push_back("  gap (unassigned) va=" + std::to_string(st.va_unassigned >> 20) +
                  "MiB committed=" + std::to_string(st.committed_gap >> 20) +
                  "MiB (idle " + std::to_string(st.idle_gap >> 20) + "MiB)");
    out.push_back("  frontier_moves=" + std::to_string(st.frontier_moves) +
                  " cross_band_takes=" + std::to_string(st.cross_band_takes));
    // Commit-state runs, bounded.
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t emitted = 0;
    for (std::size_t ci = 0; ci < chunks_.size() && emitted < 64; ++ci) {
        const std::size_t base = granule_base_[ci];
        const std::size_t n    = chunks_[ci].bytes / gran_;
        std::size_t run_start = 0;
        auto state_of = [&](std::size_t k) {
            const Granule& g = granules_[base + k];
            // draining gets its own bucket: it is a sub-millisecond transient
            // normally, so seeing it in this dump at all means a drainer is
            // stuck (or the space is abandoned with a leaked tail) — folding
            // it into "unmapped" hid exactly the granule an operator would be
            // staring at this dump to explain.
            if (g.quarantined) return 3;
            if (g.state == GState::draining) return 4;
            return g.state == GState::mapped ? (g.refs ? 1 : 2) : 0;
        };
        for (std::size_t k = 1; k <= n && emitted < 64; ++k) {
            if (k == n || state_of(k) != state_of(run_start)) {
                static const char* names[] = {"unmapped", "live", "idle",
                                              "QUARANTINED", "DRAINING"};
                out.push_back("  chunk" + std::to_string(ci) + " +" +
                              std::to_string(run_start * gran_ >> 20) + "MiB.." +
                              std::to_string(k * gran_ >> 20) + "MiB " +
                              names[state_of(run_start)]);
                ++emitted;
                run_start = k;
            }
        }
    }
    return out;
}

}  // namespace fb
