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
#include <limits>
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
    auto& bs = band_(band);
    const bool high = band == Band::workspace;

    // Search every fitting size class for a completely backed run before
    // considering fresh mappings. Runs may lie inside a free block: a hole
    // at its preferred edge must not hide reusable storage farther inside.
    // Busy and quarantined granules are barriers, never reasons to sleep.
    const auto find_run = [&](std::uintptr_t addr, std::size_t size,
                              bool mapped_only) -> std::uintptr_t {
        const auto end = addr + size;
        std::uintptr_t run_lo = high ? end : addr;
        std::uintptr_t run_hi = run_lo;
        for (std::uintptr_t cursor = high ? end : addr;
             high ? cursor > addr : cursor < end;) {
            const auto g = (high ? cursor - 1 : cursor) & ~(gran_ - 1);
            const auto lo = std::max(addr, g);
            const auto hi = std::min(end, g + gran_);
            const long gi = gindex_(g);
            bool usable = false;
            if (gi >= 0) {
                const auto& gr = granules_[static_cast<std::size_t>(gi)];
                usable = !gr.quarantined &&
                    (gr.state == GState::mapped ||
                     (!mapped_only && gr.state == GState::unmapped));
            }
            if (usable) {
                if (high) run_lo = lo;
                else run_hi = hi;
                if (run_hi - run_lo >= bytes)
                    return high ? run_hi - bytes : run_lo;
            } else {
                run_lo = run_hi = high ? lo : hi;
            }
            cursor = high ? lo : hi;
        }
        return 0;
    };

    for (int round = 0; round < 2; ++round) {
        for (bool mapped_only : {true, false}) {
            for (int b = bucket_for_(bytes); b < kBuckets; ++b) {
                auto& bucket = bs.buckets[static_cast<std::size_t>(b)];
                std::uintptr_t block = 0, base = 0;
                std::size_t size = 0;
                const auto consider = [&](std::uintptr_t addr, std::size_t n) {
                    if (n < bytes) return false;
                    const auto found = find_run(addr, n, mapped_only);
                    if (found == 0) return false;
                    block = addr; base = found; size = n;
                    return true;
                };
                if (high) {
                    for (auto it = bucket.rbegin(); it != bucket.rend(); ++it)
                        if (consider(it->first, it->second)) break;
                } else {
                    for (const auto& [addr, n] : bucket)
                        if (consider(addr, n)) break;
                }
                if (base == 0) continue;
                bucket.erase(block);
                bs.free_by_addr.erase(block);
                if (base > block) va_give_locked_({block, base - block});
                if (base + bytes < block + size)
                    va_give_locked_({base + bytes, block + size - base - bytes});
                live_spans_[base] = bytes;
                va_live_bytes_ += bytes;
                va_live_peak_ = std::max(va_live_peak_, va_live_bytes_);
                return Span{base, bytes};
            }
        }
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
    if (!initialised() || bytes == 0 ||
        bytes > std::numeric_limits<std::size_t>::max() - (kAlignVmm - 1)) {
        res.fail = Fail::refused;
        return res;
    }
    bytes = align_up_(bytes, kAlignVmm);

    struct Page {
        std::size_t gi;
        std::uintptr_t va;
        CUmemGenericAllocationHandle handle{};
        bool reserved = false;
        bool mapped = false;
    };
    Span span{};
    std::vector<Page> pages;
    std::vector<std::size_t> refs;
    std::size_t charged = 0;
    Reason reason = Reason::budget;

    // The span and ALL its backing refs remain owned until publish or
    // rollback. Reclamation cannot grow this transaction's missing set.
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (abandoned()) {
            res.fail = Fail::poisoned; res.reason = Reason::poisoned;
            return res;
        }
        const auto taken = va_take_locked_(bytes, band);
        if (!taken) {
            res.fail = Fail::va_exhausted; res.reason = Reason::va_exhausted;
            return res;
        }
        span = *taken;
        const auto lo = span.base & ~(gran_ - 1);
        const auto hi = align_up_(span.end(), gran_);
        for (auto va = lo; va < hi; va += gran_) {
            const auto gi = static_cast<std::size_t>(gindex_(va));
            auto& gr = granules_[gi];
            assert(!gr.quarantined &&
                   (gr.state == GState::mapped || gr.state == GState::unmapped));
            ++gr.refs;
            refs.push_back(gi);
            if (gr.state == GState::unmapped) {
                set_gstate_(gr, GState::committing, "transaction-claim");
                pages.push_back({gi, va});
            }
        }
        if (pages.empty()) {
            allocs_.fetch_add(1, std::memory_order_relaxed);
            allocs_zero_call_.fetch_add(1, std::memory_order_relaxed);
            res.fail = Fail::ok; res.span = span;
            return res;
        }
    }

    const auto missing = [&]() {
        return static_cast<std::size_t>(std::count_if(
            pages.begin(), pages.end(), [](const Page& p) { return !p.reserved; }));
    };
    const auto reserve_handle_locked = [&](CUmemGenericAllocationHandle h) {
        const auto it = std::find_if(pages.begin(), pages.end(),
                                    [](const Page& p) { return !p.reserved; });
        assert(it != pages.end());
        it->handle = h;
        it->reserved = true;
        charged += gran_;
        in_flight_bytes_ += gran_;
    };
    const auto rollback = [&](Fail fail) {
        // Any successful mappings have already been undone while holding
        // the driver claim. Failed unmaps retain their quarantined handles.
        std::lock_guard<std::mutex> lk(mu_);
        if (abandoned()) {
            res.fail = Fail::poisoned; res.reason = Reason::poisoned;
            return res;
        }
        for (const auto& p : pages) {
            auto& gr = granules_[p.gi];
            if (gr.quarantined) continue;
            assert(!p.mapped);
            if (p.handle != 0) pool_.push_back(p.handle);
            if (gr.state == GState::committing)
                set_gstate_(gr, GState::unmapped, "transaction-rollback");
        }
        assert(in_flight_bytes_ >= charged);
        in_flight_bytes_ -= charged;
        for (const auto gi : refs) {
            assert(granules_[gi].refs > 0);
            --granules_[gi].refs;
        }
        va_give_clean_locked_(span.base, span.bytes);
        live_spans_.erase(span.base);
        va_live_bytes_ -= span.bytes;
        reserved_peak_ = std::max(reserved_peak_,
                                 committed_bytes_ + pool_.size() * gran_);
        res.fail = fail; res.reason = reason;
        return res;
    };

    bool reclaimed = false;
    // Claim pool handles and fresh capacity in the same critical section.
    // There is no forecast of future pool pops and no uncharged driver create.
    // At most one exact-deficit eviction pass is allowed per transaction.
    const auto fund = [&](bool allow_fresh) {
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (abandoned()) return false;
                for (auto& p : pages) {
                    if (p.reserved) continue;
                    if (!pool_.empty()) {
                        p.handle = pool_.front();
                        pool_.pop_front();
                        p.reserved = true;
                        charged += gran_; in_flight_bytes_ += gran_;
                    }
                }
                const auto squeeze = squeeze_.load(std::memory_order_relaxed);
                const auto effective = budget_ - std::min(budget_, squeeze);
                const auto held = committed_bytes_ + in_flight_bytes_ +
                    pool_.size() * gran_ +
                    harvest_inflight_.load(std::memory_order_relaxed);
                auto fresh = allow_fresh && effective > held
                    ? (effective - held) / gran_ : 0;
                for (auto& p : pages) {
                    if (p.reserved || fresh == 0) continue;
                    p.reserved = true;
                    charged += gran_; in_flight_bytes_ += gran_;
                    --fresh;
                }
            }
            auto deficit = missing();
            if (deficit == 0) return true;

            DriverClaim claim(*this);
            if (!claim) { reason = Reason::capture_gated; return false; }
            rung_entries_.fetch_add(1, std::memory_order_relaxed);
            std::vector<std::pair<std::uintptr_t, CUmemGenericAllocationHandle>> victims;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (abandoned()) return false;
                // Free workspace on either band precedes vacant residents.
                // Never unmap a whole model merely to fund a few granules.
                std::size_t got = harvest_idle_locked_(
                    deficit, band, 0, 0, false, kTierA, victims);
                if (got < deficit)
                    got += harvest_peer_locked_(
                        deficit - got, band, 0, 0, false, kTierA, victims);
                if (got < deficit)
                    got += harvest_idle_locked_(
                        deficit - got, band, 0, 0, false, kTierB, victims);
                if (got < deficit)
                    (void)harvest_peer_locked_(
                        deficit - got, band, 0, 0, false, kTierB, victims);
            }
            for (const auto& [va, h] : victims) {
                if (abandoned()) return false;
                va_calls_.fetch_add(1, std::memory_order_relaxed);
                if (!unmap_or_restore_(va, h, "transaction-fund")) continue;
                std::lock_guard<std::mutex> lk(mu_);
                // The claim prevents abandon from clearing these tables.
                auto& gr = granules_[static_cast<std::size_t>(gindex_(va))];
                set_gstate_(gr, GState::unmapped, "transaction-donor");
                reserve_handle_locked(h);
                harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
            }
            claim.release();
            deficit = missing();
            if (deficit == 0) return true;

            // A completed fence can expose existing backing. An incomplete
            // fence protects a real use; evicting more residents cannot end it.
            if (!capture_gate_up() && g_fence_sweep_hook != nullptr) {
                try { g_fence_sweep_hook(device_); } catch (...) {}
            }
            if (fenced_idle_now_(true, span) >= deficit * gran_) {
                reason = Reason::fence_blocked;
                return false;
            }
            if (reclaimed || t_in_reclaim || capture_gate_up() ||
                g_reclaim_hook == nullptr) return false;
            reclaimed = true;
            t_in_reclaim = true;
            const auto start = std::chrono::steady_clock::now();
            try { (void)g_reclaim_hook(device_, deficit * gran_); } catch (...) {}
            t_in_reclaim = false;
            notify_idle_wait(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start).count());
            // Re-check and claim the result once. No waits, refunds, or
            // repeated eviction based on a stale report of freed bytes.
        }
    };

    if (!fund(true)) return rollback(Fail::commit_oom);

    const auto& a = vmm::api();
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    // Acquire all physical handles before mapping any of them. On a genuine
    // create shortfall, keep the handles already acquired and fund only the
    // remainder from existing backing. No release/recreate storm or speculative
    // squeeze attack; a mapping error never enters capacity reclamation.
    bool create_shortfall = false;
    {
        DriverClaim claim(*this);
        if (!claim) {
            reason = Reason::capture_gated;
            return rollback(Fail::commit_oom);
        }
        for (auto& p : pages) {
            if (abandoned()) return rollback(Fail::poisoned);
            if (p.handle != 0) continue;
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            const auto rc = a.MemCreate(&p.handle, gran_, &prop, 0);
            if (rc != CUDA_SUCCESS) {
                p.handle = {};
                note_drv_fail_(DrvCall::create, rc, p.va, p.gi, "reserved");
                reason = Reason::driver_shortfall;
                if (rc != CUDA_ERROR_OUT_OF_MEMORY) {
                    reason = Reason::map_failed;
                    return rollback(Fail::map_failed);
                }
                create_shortfall = true;
                break;
            }
            physical_bytes_.fetch_add(gran_, std::memory_order_relaxed);
            note_mem_create_grant();
        }
    }
    if (create_shortfall) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!abandoned()) {
                for (auto& p : pages) {
                    if (p.handle != 0) continue;
                    p.reserved = false;
                    charged -= gran_; in_flight_bytes_ -= gran_;
                }
            }
        }
        if (!fund(false)) return rollback(Fail::commit_oom);
    }

    DriverClaim claim(*this);
    if (!claim) {
        reason = Reason::capture_gated;
        return rollback(Fail::commit_oom);
    }
    bool failed = false;
    for (auto& p : pages) {
        if (abandoned()) return rollback(Fail::poisoned);
        assert(p.reserved && p.handle != 0);
        va_calls_.fetch_add(1, std::memory_order_relaxed);
        const auto rc = a.MemMap(p.va, gran_, 0, p.handle, 0);
        if (rc != CUDA_SUCCESS) {
            note_drv_fail_(DrvCall::map, rc, p.va, p.gi, "reserved");
            // A suspect unmapped handle must never circulate through the pool.
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            (void)a.MemRelease(p.handle);
            physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
            p.handle = {};
            failed = true;
            break;
        }
        p.mapped = true;
    }
    if (!failed) {
        for (std::size_t begin = 0; begin < pages.size();) {
            if (abandoned()) return rollback(Fail::poisoned);
            std::size_t end = begin + 1;
            while (end < pages.size() && pages[end].va == pages[end - 1].va + gran_)
                ++end;
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            const auto rc = a.MemSetAccess(pages[begin].va,
                                          (end - begin) * gran_, &access, 1);
            if (rc != CUDA_SUCCESS) {
                note_drv_fail_(DrvCall::set_access, rc, pages[begin].va,
                               pages[begin].gi, "run");
                failed = true;
                break;
            }
            begin = end;
        }
    }
    if (failed) {
        for (auto& p : pages) {
            if (abandoned()) return rollback(Fail::poisoned);
            if (!p.mapped) continue;
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            if (unmap_or_restore_(p.va, p.handle, "transaction-rollback"))
                p.mapped = false;
            // A failed unmap stays mapped, referenced, and quarantined until
            // rollback drops this transaction's refs. Its handle stays there.
        }
        reason = Reason::map_failed;
        return rollback(Fail::map_failed);
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (abandoned()) {
            res.fail = Fail::poisoned; res.reason = Reason::poisoned;
            return res;
        }
        for (const auto& p : pages) {
            auto& gr = granules_[p.gi];
            gr.handle = p.handle;
            set_gstate_(gr, GState::mapped, "transaction-publish");
        }
        assert(charged == pages.size() * gran_);
        committed_bytes_ += charged;
        in_flight_bytes_ -= charged;
        committed_peak_ = std::max(committed_peak_, committed_bytes_);
        reserved_peak_ = std::max(reserved_peak_,
                                 committed_bytes_ + pool_.size() * gran_);
    }
    allocs_.fetch_add(1, std::memory_order_relaxed);
    res.fail = Fail::ok; res.span = span;
    return res;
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
