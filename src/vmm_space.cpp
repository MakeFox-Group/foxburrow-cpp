// vmm_space.cpp — see the header and WORKING_PLAN.txt sections 2.1-2.6.
//
// THE ONE HARD RULE, stated once and enforced everywhere: no cuMem call of
// any kind executes while mu_ is held, and no event wait of any kind happens
// in this file at all. Every driver interaction is two-phase — plan under
// the lock, drive unlocked, publish under the lock — with owned references and handle
// reservations. Placement skips granules held by an unfinished transaction. The 60-117 s denoise serialization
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

namespace {
thread_local std::shared_ptr<const std::string> t_execution;
}
ExecutionScope::ExecutionScope(std::shared_ptr<const std::string> owner) noexcept
    : previous_(std::move(t_execution)) { t_execution = std::move(owner); }
ExecutionScope::~ExecutionScope() { t_execution = std::move(previous_); }
const std::shared_ptr<const std::string>& ExecutionScope::current() noexcept { return t_execution; }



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
// This thread's latest execution-plan refusal, quiet or not (VmmSpace::last_refusal_cause): the ladder's final
// report names it, with what the card's commitment was made of when it was measured (E29).
struct RefusalRecord {
    const char* cause = "";
    bool measured = false;   // (false: refused before held was measured against: the figures are not this refusal's)
    std::size_t held = 0, budget = 0, funded_durable = 0, funded_workspace = 0, external = 0, granule_durable = 0,
                granule_workspace = 0, unspent = 0, claims = 0, failed_release = 0;
    bool on_granules = false;   // (E37: the edge-granule cause -- the card's granules, not its bytes, past budget)
};
static thread_local RefusalRecord t_last_refusal;
// A refusal with no measurement (the card abandoned, a span that could not be recorded).
static void refuse_unmeasured(const char* cause) noexcept { t_last_refusal = RefusalRecord{cause}; }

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

namespace {
// The thread that raised the capture gate: an allocation needing a commit on
// THIS thread cannot wait for itself to end capture. Other threads use
// nonblocking capture-sensitive admission and retain denied resource owners.
std::atomic<std::thread::id> g_capture_owner{};

constexpr std::size_t kAlignVmm = 512;   // matches the arena's kAlign

std::size_t align_up_(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

// (E64) whether each address of an ascending walk lies in a lent run: one pass over the sorted runs, not a lookup a
// granule (the census and the harvest walk every granule under mu_). A run may begin before `from` (two VA-adjacent
// chunks: a free block, and so a run, can cross between them).
class LentWalk {
public:
    LentWalk(const std::map<std::uintptr_t, std::size_t>& runs, std::uintptr_t from) noexcept
        : runs_(runs), it_(runs.upper_bound(from)) {
        if (it_ != runs_.begin() && std::prev(it_)->first + std::prev(it_)->second > from) --it_;
    }
    bool holds(std::uintptr_t va) noexcept {
        while (it_ != runs_.end() && it_->first + it_->second <= va) ++it_;
        return it_ != runs_.end() && it_->first <= va;
    }
private:
    const std::map<std::uintptr_t, std::size_t>& runs_;
    std::map<std::uintptr_t, std::size_t>::const_iterator it_;
};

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
    vmm::DeviceContextGuard context(device);
    if (!context) {
        rep.error = "owning CUDA context unavailable: " +
                    vmm::error_string(context.result());
        return rep;
    }
    context_ = context.context();
    gran_ = vmm::granularity(device);
    if (gran_ == 0) { rep.error = "granularity query failed"; return rep; }
    device_ = device;
    budget_ = physical_budget & ~(gran_ - 1);
    failed_release_handles_.reserve(budget() / gran_);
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
        const auto partial_reserved = va_reserved_;
        for (const auto& reserved : chunks_) {
            va_calls_.fetch_add(1, std::memory_order_relaxed);
            (void)a.MemAddressFree(static_cast<CUdeviceptr>(reserved.base),
                                   reserved.bytes);
        }
        chunks_.clear();
        granule_base_.clear();
        granules_.clear();
        va_reserved_ = 0;
        context_ = nullptr;
        rep.error = "VA reservation failed: got " +
                    std::to_string(partial_reserved >> 20) + " MiB of budget " +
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
        if (va < c.dur_hw) return lent_run_locked_(va) ? Band::workspace : Band::durable;
        if (va >= c.ws_lw) return Band::workspace;
        return std::nullopt;          // the unassigned gap
    }
    return std::nullopt;              // not ours
}

const std::pair<const std::uintptr_t, std::size_t>*
VmmSpace::lent_run_locked_(std::uintptr_t va) const noexcept {
    if (lent_runs_.empty()) return nullptr;
    auto it = lent_runs_.upper_bound(va);
    if (it == lent_runs_.begin()) return nullptr;
    --it;
    return va < it->first + it->second ? &*it : nullptr;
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
    std::uintptr_t lo, hi;
    if (b == Band::durable) {
        if (c.dur_hw <= c.base) return 0;
        auto it = bs.free_by_addr.upper_bound(c.dur_hw - 1);
        if (it == bs.free_by_addr.begin()) return 0;
        --it;
        if (it->first + it->second.bytes != c.dur_hw) return 0;
        lo = std::max(it->first, c.base);
        hi = c.dur_hw;
    } else {
        const auto it = bs.free_by_addr.find(c.ws_lw);
        if (it == bs.free_by_addr.end()) return 0;
        lo = c.ws_lw;
        hi = std::min(c.ws_lw + it->second.bytes, c.base + c.bytes);
    }
    // Only the usable suffix/prefix can join new territory. A free byte
    // sharing a granule with a peer's unfinished commit is not available.
    // Crediting the whole block would extend by just one granule and still
    // refuse a large allocation despite a sufficient unassigned gap.
    std::size_t usable = 0;
    for (auto cursor = b == Band::durable ? hi : lo;
         b == Band::durable ? cursor > lo : cursor < hi;) {
        const auto g = (b == Band::durable ? cursor - 1 : cursor) & ~(gran_ - 1);
        const auto gi = gindex_(g);
        if (gi < 0) break;
        const auto& gr = granules_[static_cast<std::size_t>(gi)];
        if (gr.quarantined ||
            (gr.state != GState::mapped && gr.state != GState::unmapped)) break;
        const auto begin = std::max(g, lo);
        const auto end = std::min(g + gran_, hi);
        usable += end - begin;
        cursor = b == Band::durable ? begin : end;
    }
    return usable;
}

// Longest run of bytes inside [lo, hi) that crosses no QUARANTINED granule.
// A span over a quarantined granule is takeable only in its clean runs
// (va_take_locked_ rejects and carves it), so every advertised contiguity
// figure must be clipped this way or the tile/batch sizers are promised a run
// one refusal ahead of the carve. Granules outside the table (gindex_ < 0)
// are clean by definition. Zero cost when nothing is quarantined.
VmmSpace::GranuleRange VmmSpace::granules_of_(std::uintptr_t base, std::uintptr_t end) const noexcept {
    return {base & ~(gran_ - 1), align_up_(end, gran_), gran_};
}

std::size_t VmmSpace::longest_clean_run_locked_(std::uintptr_t lo,
                                                std::uintptr_t hi) const noexcept {
    if (hi <= lo) return 0;
    if (quarantined_bytes_ == 0) return hi - lo;
    std::size_t best = 0;
    std::uintptr_t run_lo = lo;
    bool in_run = false;
    for (const std::uintptr_t g : granules_of_(lo, hi)) {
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
    // Workspace can borrow whole free granules from durable territory when
    // a live durable span pins the frontier. Address placement is a preference,
    // not a capacity partition; no resident or fenced allocation is moved.
    if (b == Band::workspace) {
        for (const auto& [addr, block] : band_(Band::durable).free_by_addr) {
            const auto lo = align_up_(addr, gran_);
            const auto hi = (addr + block.bytes) & ~(gran_ - 1);
            if (hi > lo && hi - lo > largest)
                largest = std::max(largest, longest_clean_run_locked_(lo, hi));
        }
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
    if (band == Band::workspace) {
        auto& donor = band_(Band::durable);
        const auto extent = align_up_(bytes, gran_);
        // Whole granules keep execution-kind funding unambiguous even though
        // the backing address lies in the peer's preferred territory: the RUN
        // is whole granules, lent (E64, below); the span is the ask.
        for (bool mapped_only : {true, false}) {
            for (int b = bucket_for_(extent); b < kBuckets; ++b) {
                auto& bucket = donor.buckets[static_cast<std::size_t>(b)];
                for (const auto& [address, size] : bucket) {
                    const auto lo = align_up_(address, gran_);
                    const auto hi = (address + size) & ~(gran_ - 1);
                    if (hi <= lo || hi - lo < extent) continue;
                    // find_run uses the request size; trim it down to a whole
                    // granule run before consuming the larger funded extent.
                    const auto found = find_run(lo, hi - lo, mapped_only);
                    if (!found) continue;
                    const auto base = found & ~(gran_ - 1);
                    if (base < lo || base + extent > hi ||
                        longest_clean_run_locked_(base, base + extent) < extent) continue;
                    // Copy before erasing the referenced map entry.
                    const auto block = address;
                    const auto block_size = size;
                    bucket.erase(block);
                    donor.free_by_addr.erase(block);
                    if (base > block) va_give_locked_({block, base - block});
                    if (base + extent < block + block_size)
                        va_give_locked_({base + extent, block + block_size - base - extent});
                    // (E64) LENT, not spent: the run is the workspace band's until it empties, the span its ask (512,
                    // as the band path's), and the tail the workspace free list -- given after the run is recorded,
                    // so band_of files it there. A run that cannot be recorded (host memory) is the whole extent
                    // as before this design: the granules still one kind, the tail inside the span, counted.
                    try {
                        lent_runs_.emplace(base, extent);
                    } catch (...) {
                        lent_unrecorded_.fetch_add(1, std::memory_order_relaxed);
                        live_spans_[base] = extent;
                        va_live_bytes_ += extent;
                        va_live_peak_ = std::max(va_live_peak_, va_live_bytes_);
                        return Span{base, extent};
                    }
                    lent_bytes_ += extent;
                    lent_carves_.fetch_add(1, std::memory_order_relaxed);
                    live_spans_[base] = bytes;
                    va_live_bytes_ += bytes;
                    va_live_peak_ = std::max(va_live_peak_, va_live_bytes_);
                    if (bytes < extent) va_give_locked_({base + bytes, extent - bytes});
                    return Span{base, bytes};
                }
            }
        }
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
    // (E64) and never across a lent run's edge: a block spanning one would hand durable addresses to workspace asks
    // (or keep a run from ever reading empty). Both outside every run is the common case -- two null lookups.
    const auto same_run = [&](std::uintptr_t x, std::uintptr_t y) {
        return lent_run_locked_(x) == lent_run_locked_(y);
    };
    // Coalesce with address neighbours, WITHIN THIS BAND ONLY. Two free blocks
    // either side of a frontier are not neighbours: merging them would create
    // one block spanning both territories, and every later split of it would
    // hand durable addresses to workspace asks. The frontier absorbs that
    // territory instead.
    auto next = bs.free_by_addr.lower_bound(s.base);
    if (next != bs.free_by_addr.end() && s.end() == next->first && same_run(s.base, next->first)) {
        const std::size_t nb = next->second.bytes;
        bs.buckets[static_cast<std::size_t>(bucket_for_(nb))].erase(next->first);
        s.bytes += nb;
        bs.free_by_addr.erase(next);
    }
    if (!bs.free_by_addr.empty()) {
        auto prev = bs.free_by_addr.lower_bound(s.base);
        if (prev != bs.free_by_addr.begin()) {
            --prev;
            if (prev->first + prev->second.bytes == s.base && same_run(prev->first, s.base)) {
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

void VmmSpace::return_lent_run_if_free_locked_(std::uintptr_t va) noexcept {
    const auto* run = lent_run_locked_(va);
    if (!run) return;
    const std::uintptr_t lo = run->first, hi = run->first + run->second;
    // HELD: any live span (vacant ones are live too) or retiring one with its base in the run -- every span in a run
    // was carved inside it (the donor's own at its base, the rest from its free blocks, which never cross its edge),
    // so a base test finds them all. A quarantined granule holds nothing by itself: what it cost is leaked VA, as
    // va_give_clean_locked_ keeps it, never a reason to keep the run's clean rest workspace.
    const auto held_in = [&](const std::map<std::uintptr_t, std::size_t>& spans) {
        const auto it = spans.lower_bound(lo);
        return it != spans.end() && it->first < hi;
    };
    if (held_in(live_spans_) || held_in(retiring_spans_)) return;
    // (`run` points into lent_runs_: read before the erase, never after)
    if (lent_bytes_ < run->second) {
        // (an accounting defect: said, the figure zeroed rather than wrapped -- never silent)
        try {
            spdlog::error("[vmm] dev={} lent_bytes {} below the lent run {:#x}+{} it counts", device_, lent_bytes_,
                          lo, run->second);
        } catch (...) {}
        lent_bytes_ = 0;
        assert(false && "lent_bytes_ below a lent run it counts");   // (a debug build stops on it as well)
    } else {
        lent_bytes_ -= run->second;
    }
    lent_runs_.erase(lo);
    lent_returns_.fetch_add(1, std::memory_order_relaxed);
    // Every workspace free block inside the run (none starts before it and reaches in): out of the workspace lists
    // and given again -- durable territory now, by band_of -- clean runs only, a quarantined granule's VA leaked and
    // counted there. The re-give touches only the durable lists, so the workspace iterator stays valid.
    auto& ws = band_(Band::workspace);
    for (auto it = ws.free_by_addr.lower_bound(lo); it != ws.free_by_addr.end() && it->first < hi;) {
        const Span piece{it->first, it->second.bytes};
        ws.buckets[static_cast<std::size_t>(bucket_for_(piece.bytes))].erase(piece.base);
        it = ws.free_by_addr.erase(it);
        va_give_clean_locked_(piece.base, piece.bytes);
    }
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

VmmSpace::AllocResult VmmSpace::alloc(std::size_t bytes, Band band, const std::string& resource, bool quiet) noexcept {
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
        if (!execution_fits_locked_(ExecutionScope::current(),
                band == Band::durable ? ExecutionKind::durable : ExecutionKind::workspace, bytes, quiet)) {
            res.fail = Fail::refused; res.reason = Reason::execution_plan;
            return res;
        }
        const auto taken = va_take_locked_(bytes, band);
        if (!taken) {
            res.fail = Fail::va_exhausted; res.reason = Reason::va_exhausted;
            return res;
        }
        span = *taken;
        // The execution plan funds requested tensor bytes (a lent run's span is
        // the ask too, E64); physical edge granules are charged separately.
        if (!fund_span_locked_(Span{span.base, bytes}, resource,
                band == Band::durable ? ExecutionKind::durable : ExecutionKind::workspace, quiet)) {
            live_spans_.erase(span.base);
            va_live_bytes_ -= span.bytes;
            va_give_clean_locked_(span.base, span.bytes);
            res.fail = Fail::refused; res.reason = Reason::execution_plan;
            return res;
        }
        for (const auto va : granules_of_(span.base, span.end())) {
            const auto gi = static_cast<std::size_t>(gindex_(va));
            auto& gr = granules_[gi];
            assert(!gr.quarantined &&
                   (gr.state == GState::mapped || gr.state == GState::unmapped));
            ++gr.refs;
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
    std::size_t donor_target = 0;
    const auto reserve_handle_locked = [&](CUmemGenericAllocationHandle h) {
        while (donor_target < pages.size() && pages[donor_target].reserved)
            ++donor_target;
        assert(donor_target < pages.size());
        auto& p = pages[donor_target++];
        p.handle = h;
        p.reserved = true;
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
        for (const auto va : granules_of_(span.base, span.end())) {
            const auto gi = static_cast<std::size_t>(gindex_(va));
            assert(granules_[gi].refs > 0);
            --granules_[gi].refs;
        }
        // (out of the table before its VA comes back: E64's return asks whether anything still holds a lent run)
        live_spans_.erase(span.base);
        va_give_clean_locked_(span.base, span.bytes);
        refund_settled_span_locked_(span);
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
            if (!capture_gate_up() && g_fence_sweep_hook != nullptr) {
                try { g_fence_sweep_hook(device_); } catch (...) {}
            }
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
                const auto effective = budget();
                const auto held = committed_bytes_ + in_flight_bytes_ +
                    pool_.size() * gran_ +
                    harvest_inflight_.load(std::memory_order_relaxed) +
                    external_bytes_.load(std::memory_order_relaxed) + failed_release_bytes_;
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
                    deficit, band, kTierA, victims);
                if (got < deficit)
                    got += harvest_peer_locked_(
                        deficit - got, band, kTierA, victims);
                if (got < deficit)
                    got += harvest_idle_locked_(
                        deficit - got, band, kTierB, victims);
                if (got < deficit)
                    (void)harvest_peer_locked_(
                        deficit - got, band, kTierB, victims);
            }
            donor_target = 0;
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
            (void)release_physical_handle_(p.handle);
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
        for (const std::uintptr_t g : granules_of_(vb, vb + lit->second)) {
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
    TierMask tiers,
    std::vector<std::pair<std::uintptr_t,
                          CUmemGenericAllocationHandle>>& out) noexcept {
    last_harvest_reject_ = HarvestReject{};   // per-scan, read on an empty result
    // Refs held by allocation transactions and active spans exclude their
    // backing throughout reclamation. Unresolved asynchronous fences remain
    // barriers even after an owner has dropped its logical references.
    struct Cand {
        std::uint64_t  lru;
        std::size_t    dist;      // from this band's frontier; SMALLER = colder tail
        std::size_t    gi;
        std::uintptr_t va;
        bool           in_gap;    // belongs to neither band: take before any of ours
    };
    std::vector<Cand>  tier_a;
    // Prefer already damaged vacancies before intact ones. Among intact
    // spans, unfiltered backing yields the most memory per displaced slot.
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
        LentWalk lent_walk(lent_runs_, c.base);   // (E64: k ascends, so does va)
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
            // (E64: a granule of a lent run is the workspace band's -- band_of's one exception, read the same way)
            const bool lent    = va < c.dur_hw && lent_walk.holds(va);
            const bool in_band = (band == Band::durable) ? (va < c.dur_hw && !lent)
                                                         : (va >= c.ws_lw || lent);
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
                (in_band || in_gap);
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
            // (a lent granule sorts first in its borrower's harvest, beside the gap's: it is the farthest from the
            //  workspace frontier, and the subtraction would wrap)
            const std::size_t dist =
                in_gap || lent ? 0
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
            // Keep the unused remainder mapped; remap only this ask's deficit.
            for (const Cand& cd : vs->g) {
                if (taken >= granules) break;
                claim_idle_granule_locked_(cd.gi, cd.va, out);
                ++taken;
            }
        }
    }
    return taken;
}

std::size_t VmmSpace::harvest_peer_locked_(
    std::size_t granules, Band asking,
    TierMask tiers,
    std::vector<std::pair<std::uintptr_t,
                          CUmemGenericAllocationHandle>>& out) noexcept {
    // A crossing funds an allocation, never a periodic trim.
    const std::size_t got = harvest_idle_locked_(
        granules, peer_band_(asking), tiers, out);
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
        case DrvCall::release:    return "cuMemRelease";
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
        case Reason::capture_gated:   return "capture_gated";
        case Reason::va_exhausted:    return "va_exhausted";
        case Reason::poisoned:        return "poisoned";
        case Reason::fence_blocked:   return "fence_blocked";
        case Reason::execution_plan:  return "execution_plan";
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
    const auto fx = have_kept ? granules_of_(kept.base, kept.end()) : GranuleRange{0, 0, gran_};
    const std::uintptr_t fx_lo = fx.lo, fx_hi = fx.hi;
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
    // (lo and hi are guard covers, granule-aligned: the range walks them as they are)
    const auto count_range = [&](std::uintptr_t lo, std::uintptr_t hi) noexcept {
        for (const std::uintptr_t g : granules_of_(lo, hi)) {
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
    const auto cover = granules_of_(base, base + bytes);
    const std::uintptr_t hi = cover.hi;
    const std::uintptr_t s_lo = base, s_hi = base + bytes;
    const auto give_run = [&](std::uintptr_t rlo, std::uintptr_t rhi) {
        const std::uintptr_t a = std::max(rlo, s_lo);
        const std::uintptr_t b = std::min(rhi, s_hi);
        if (b > a) va_give_locked_({a, b - a});
    };
    std::uintptr_t run_lo = 0;
    bool in_run = false;
    for (const std::uintptr_t g : cover) {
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
    // (E64) THE RETURN, at the release that leaves nothing of a lent run held -- here, where every span's VA comes
    // back (a release, a retirement, an unwound alloc), never in va_give_locked_: va_take gives a carve's remainders
    // before its span is live, and a return then would hand back the run being carved from. Here even a span wholly
    // over quarantined granules, which gives nothing back, still asks. No sweep, no timer.
    if (!lent_runs_.empty()) return_lent_run_if_free_locked_(base);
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

bool VmmSpace::release_physical_handle_(CUmemGenericAllocationHandle handle) noexcept {
    va_calls_.fetch_add(1, std::memory_order_relaxed);
    const auto result = vmm::api().MemRelease(handle);
    if (result == CUDA_SUCCESS) {
        physical_bytes_.fetch_sub(gran_, std::memory_order_relaxed);
        return true;
    }
    note_drv_fail_(DrvCall::release, result, 0, SIZE_MAX, "retained-unmapped");
    std::lock_guard lock(mu_);
    // Every retained handle owns a granule inside the fixed physical budget;
    // initialization reserved at least that many metadata slots.
    assert(failed_release_handles_.size() < failed_release_handles_.capacity());
    failed_release_handles_.push_back(handle);
    failed_release_bytes_ += gran_;
    return false;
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
    // A VACANT span already dropped its refs at idle_span — decrementing
    // again would zero a shared edge granule TWICE and let the harvest
    // cuMemUnmap under a live neighbour's weights (audit F1).
    const bool was_vacant = vacant_spans_.erase(s.base) > 0;
    if (!was_vacant) {
        for (const std::uintptr_t g : granules_of_(s.base, s.base + bytes)) {
            const long gi = gindex_(g);
            if (gi < 0) continue;
            Granule& gr = granules_[static_cast<std::size_t>(gi)];
            if (gr.refs > 0 && --gr.refs == 0) {
                gr.lru = ++lru_clock_;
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
        refund_settled_span_locked_(Span{s.base, bytes});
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
    // premise release_idle()'s kTierBoth lifetime-first ordering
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
    for (const std::uintptr_t g : granules_of_(s.base, s.base + bytes)) {
        const long gi = gindex_(g);
        if (gi < 0) continue;
        Granule& gr = granules_[static_cast<std::size_t>(gi)];
        if (gr.refs > 0 && --gr.refs == 0) {
            gr.lru = ++lru_clock_;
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
    if (!span_fenced_locked_(Span{s.base, bytes}))
        refund_settled_span_locked_(Span{s.base, bytes});
    // NO live_spans_.erase, NO va_give_locked_: the VA is genuinely still
    // held, so va_live_bytes_ stays charged and no other span can overlay
    // this range. Only PHYSICAL steal (harvest/trim of the now-idle
    // granules) is possible, and reclaim_span detects exactly that.
    return true;
}

bool VmmSpace::recarve_vacant_spans(const std::vector<Span>& sources, std::size_t bytes) noexcept {
    if (sources.empty() || !bytes || bytes % kAlignVmm || !initialised() || abandoned()) return false;
    std::lock_guard lock(mu_);
    if (abandoned() || !initialised()) return false;
    const auto base = sources.front().base;
    auto end = base;
    for (const auto& source : sources) {
        const auto found = live_spans_.find(source.base);
        if (source.base != end || source.bytes > UINTPTR_MAX - end ||
            found == live_spans_.end() || found->second != source.bytes ||
            !vacant_spans_.count(source.base) || funded_spans_.count(source.base) ||
            span_fenced_locked_(source) || band_of_locked_(source.base) != Band::durable)
            return false;
        end += source.bytes;
    }
    if (bytes > end - base) return false;
    const auto prefix_end = base + bytes;
    const auto cover = granules_of_(base, prefix_end);
    for (const auto address : cover) {
        const auto index = gindex_(address);
        if (index < 0) return false;
        const auto& granule = granules_[static_cast<std::size_t>(index)];
        if (granule.state != GState::mapped || granule.quarantined) return false;
    }
    // (Quiet, here and at the funding below: the caller tries its next run of
    // vacant slots and then a fresh span, and the reclaim ladder reports the
    // refusal that stands. Logged here, a load served 27 ms later read as an
    // error: glucose 2026-12-08 14:03, a 160 MiB VAE on the 5080.)
    if (!execution_fits_locked_(ExecutionScope::current(), ExecutionKind::durable, bytes, /*quiet=*/true)) return false;
    // Preallocate map nodes before funding or changing any existing extent.
    std::map<std::uintptr_t, std::size_t> tail_span;
    std::set<std::uintptr_t> tail_vacancy;
    try {
        if (prefix_end < end) {
            tail_span.emplace(prefix_end, end - prefix_end);
            tail_vacancy.emplace(prefix_end);
        }
    } catch (...) { return false; }
    if (!fund_span_locked_(Span{base, bytes}, {}, std::nullopt, /*quiet=*/true)) return false;
    for (const auto& source : sources) {
        if (source.base != base) live_spans_.erase(source.base);
        vacant_spans_.erase(source.base);
        // Every donor fence was checked above. An unfenced historical audit
        // label must not survive the new allocation generation and geometry.
        vacate_guards_.erase(source.base);
    }
    live_spans_.find(base)->second = bytes;
    if (!tail_span.empty()) {
        live_spans_.insert(tail_span.extract(tail_span.begin()));
        vacant_spans_.insert(tail_vacancy.extract(tail_vacancy.begin()));
    }
    for (const auto address : cover)
        ++granules_[static_cast<std::size_t>(gindex_(address))].refs;
    refresh_guard_bounds_locked_();
    return true;
}

bool VmmSpace::reclaim_span(Span s) noexcept {
    if (!initialised() || abandoned()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_spans_.find(s.base);
    if (it == live_spans_.end()) return false;
    const std::size_t bytes = it->second;
    if (span_fenced_locked_(Span{s.base, bytes})) return false;
    const auto cover = granules_of_(s.base, s.base + bytes);
    // Pass 1 — VERIFY before touching anything: every granule still mapped.
    // committing/draining/unmapped all mean "not ours any more" (a harvester
    // claimed or took it) and the whole reclaim fails atomically.
    for (const std::uintptr_t g : cover) {
        const long gi = gindex_(g);
        if (gi < 0) return false;
        const Granule& gr = granules_[static_cast<std::size_t>(gi)];
        if (gr.state != GState::mapped || gr.quarantined) return false;
    }
    if (!vacant_spans_.count(s.base)) return true;
    // (Quiet: every caller falls back to a fresh span on refusal.)
    if (!execution_fits_locked_(ExecutionScope::current(),
            band_of_locked_(s.base) == Band::durable ? ExecutionKind::durable : ExecutionKind::workspace, bytes,
            /*quiet=*/true)) return false;
    if (!fund_span_locked_(Span{s.base, bytes}, {}, std::nullopt, /*quiet=*/true)) return false;
    // Pass 2 — re-ref, mirroring idle_span's decrement one-for-one. Edge
    // granules shared with a live neighbour go N -> N+1, symmetric with
    // their N -> N-1 at idle_span.
    for (const std::uintptr_t g : cover) {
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
        if (!g.fenced || (g.lo >= cover.lo && g.hi <= cover.hi)) {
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
    const auto cover = granules_of_(base, base + bytes);
    const std::uintptr_t lo = cover.lo, hi = cover.hi;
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
    for (const auto base : vacant_spans_) {
        const auto found = live_spans_.find(base);
        if (found != live_spans_.end()) refund_settled_span_locked_(Span{base, found->second});
    }
    for (auto it = retiring_spans_.begin(); it != retiring_spans_.end();) {
        const Span span{it->first, it->second};
        if (span_fenced_locked_(span)) { ++it; continue; }
        // (out of the table before its VA comes back: E64's return asks whether anything still holds a lent run)
        it = retiring_spans_.erase(it);
        va_live_bytes_ -= span.bytes;
        va_give_clean_locked_(span.base, span.bytes);
        refund_settled_span_locked_(span);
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
    for (const std::uintptr_t g : granules_of_(s.base, s.end())) {
        const long gi = gindex_(g);
        if (gi >= 0) granules_[static_cast<std::size_t>(gi)].pins |= bits;
    }
}

void VmmSpace::unpin(Span s, std::uint8_t bits) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::uintptr_t g : granules_of_(s.base, s.end())) {
        const long gi = gindex_(g);
        if (gi >= 0) granules_[static_cast<std::size_t>(gi)].pins &=
            static_cast<std::uint8_t>(~bits);
    }
}

namespace {
unsigned capture_sensitive_active = 0; // protected by g_capture_mu
thread_local unsigned capture_sensitive_depth = 0;
}

thread_local VmmSpace::DeviceClaim* VmmSpace::DeviceClaim::active_ = nullptr;

VmmSpace::DeviceClaim::DeviceClaim(VmmSpace* space) noexcept {
    if (!space || space->abandoned()) return;
    bool nested = false;
    for (auto* current = active_; current; current = current->next_)
        if (current->space_ == space) { nested = true; break; }
    if (!nested) {
        try {
            if (!space->drv_gate_.try_lock_shared()) return;
        } catch (...) { return; }
        if (space->abandoned()) { space->drv_gate_.unlock_shared(); return; }
        owns_gate_ = true;
    }
    space_ = space;
    next_ = active_;
    active_ = this;
}

void VmmSpace::DeviceClaim::release() noexcept {
    if (!space_) return;
    auto** link = &active_;
    while (*link && *link != this) link = &(*link)->next_;
    // Claims guard synchronous issuing scopes and cannot migrate between host
    // threads. Retained cleanup owners acquire a new claim on their worker.
    if (!*link) std::terminate();
    *link = next_;
    if (owns_gate_) {
        auto* successor = active_;
        while (successor && successor->space_ != space_) successor = successor->next_;
        if (successor) successor->owns_gate_ = true;
        else space_->drv_gate_.unlock_shared();
    }
    space_ = nullptr;
    next_ = nullptr;
    owns_gate_ = false;
}

void VmmSpace::defer_release(DeferredRelease* owned) noexcept {
    if (!owned) return;
    assert(owned->dispose != nullptr);
    // Common destruction processes only this owner. It never drains another
    // lane's session or waits for capture to end. The device gate prevents
    // abandonment while a cleanup callback is still inside the driver.
    DriverClaim claim(*this);
    if (claim) {
        owned->dispose(owned);
        return;
    }
    auto* head = deferred_releases_.load(std::memory_order_relaxed);
    do { owned->next = head; }
    while (!deferred_releases_.compare_exchange_weak(
        head, owned, std::memory_order_release, std::memory_order_relaxed));
}

void VmmSpace::settle_deferred_releases() noexcept {
    DriverClaim claim(*this);
    if (!claim) return;
    auto* next = deferred_releases_.exchange(nullptr, std::memory_order_acquire);
    while (next) {
        auto* owned = next;
        next = owned->next;
        owned->next = nullptr;
        owned->dispose(owned);
    }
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
    }
}

bool VmmSpace::try_capture_gate_enter() noexcept {
    std::lock_guard lock(g_capture_mu);
    const auto owner = std::this_thread::get_id();
    if (g_capture_owner.load(std::memory_order_relaxed) == owner) {
        g_capture_gate.fetch_add(1, std::memory_order_release);
        return true;
    }
    if (capture_sensitive_depth != 0 || capture_sensitive_active != 0 ||
        g_capture_gate.load(std::memory_order_relaxed) != 0)
        return false;
    g_capture_owner.store(owner, std::memory_order_release);
    g_capture_gate.store(1, std::memory_order_release);
    return true;
}

bool VmmSpace::capture_gate_owned() noexcept {
    return g_capture_owner.load(std::memory_order_acquire) == std::this_thread::get_id();
}

void VmmSpace::capture_gate_exit() noexcept {
    std::lock_guard lk(g_capture_mu);
    assert(g_capture_owner.load(std::memory_order_relaxed) == std::this_thread::get_id());
    assert(g_capture_gate.load(std::memory_order_relaxed) > 0);
    if (g_capture_gate.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        g_capture_owner.store(std::thread::id{}, std::memory_order_release);
    }
}

bool VmmSpace::capture_gate_up() noexcept {
    return g_capture_gate.load(std::memory_order_acquire) > 0;
}

bool VmmSpace::await_foreign_capture() noexcept {
    if (capture_gate_owned()) return false;
    // A capture is a fraction of a second and there is seldom one: the gate
    // is looked at again every half millisecond, and its own paths carry
    // nothing for this.
    const auto begun = std::chrono::steady_clock::now();
    while (capture_gate_up()) {
        if (std::chrono::steady_clock::now() - begun >= std::chrono::seconds(2)) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return true;
}

// ---------------------------------------------------------------------------
// trim / empty_cache
// ---------------------------------------------------------------------------

VmmSpace::TrimReport VmmSpace::release_idle(std::size_t bytes) noexcept {
    TrimReport rep;
    if (!initialised() || abandoned()) return rep;
    // Held for the WHOLE trim, not tested once: both passes below issue driver
    // calls after harvesting under mu_, and a gate rising mid-trim cannot be
    // honoured by bailing out once granules are already unmapped.
    DriverClaim claim(*this);
    if (!claim) return rep;   // capture window: no cuMem traffic (2.8.a)
    if (!bytes) return rep;
    std::size_t deficit = bytes;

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
        if (release_physical_handle_(h)) rep.pooled_released += gran_;
        harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
    }
    deficit = bytes - std::min(bytes, rep.pooled_released);

    // Pass 2: release mapped granules with no live references, pins, or quarantine.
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
            if (!committed_bytes_) break;
            const std::size_t room_g = committed_bytes_ / gran_;
            const std::size_t want_g =
                std::min(room_g, deficit / gran_ + (deficit % gran_ != 0));
            if (want_g == 0) break;
            // span_atomic=FALSE at both: every victim below is MemRelease'd, so
            // a Tier B overshoot is bytes handed to the driver that this trim
            // was never asked for and that must be re-bought over PCIe. A
            // 256 MiB fence deficit taking a 4898 MiB vacated slot whole is
            // ~4,900 driver calls under the shared lock — the amplification this
            // design exists to remove, arriving through the fix for it.
            // kTierBoth: the shared selector's lifetime-first rationale;
            // note — a workspace vacancy, the one geometry this could
            // mis-order against durable Tier A, does not exist.
            const std::size_t got =
                harvest_idle_locked_(want_g, Band::workspace, kTierBoth, victims);
            if (got < want_g)
                (void)harvest_idle_locked_(want_g - got, Band::durable, kTierBoth, victims);
            // NOT harvest_peer_locked_: that counter means "an allocation had
            // to cross the bands", which is a frontier-placement signal. A
            // trim deliberately visits both and would drown it.
            //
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
            const bool released = release_physical_handle_(h);
            harvest_inflight_.fetch_sub(gran_, std::memory_order_relaxed);
            t_ok.emplace_back(va, h);
            if (released) {
                ++rep.granules_unmapped;
                rep.bytes_unmapped += gran_;
                deficit -= std::min(deficit, gran_);
            }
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
    return release_idle(~std::size_t(0) >> 1);
}

// ---------------------------------------------------------------------------
// quarantine / abandon
// ---------------------------------------------------------------------------

void VmmSpace::quarantine(Span s) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::uintptr_t g : granules_of_(s.base, s.end())) {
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
    for (const std::uintptr_t g : granules_of_(s.base, s.end())) {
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
    lent_runs_.clear();
    lent_bytes_ = 0;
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

std::vector<VmmSpace::SharedAllocation>
VmmSpace::resource_allocations(const std::string& resource) const {
    std::vector<SharedAllocation> result;
    if (resource.empty()) return result;
    std::lock_guard lock(mu_);
    if (abandoned()) return result;
    for (const auto& [base, span] : funded_spans_) {
        if (span.resource != resource || vacant_spans_.count(base) ||
            !live_spans_.count(base)) continue;
        result.push_back({base, span.id, span.bytes});
    }
    return result;
}

void VmmSpace::end_resource_lifetime(std::uintptr_t base) noexcept {
    std::lock_guard lock(mu_);
    const auto found = funded_spans_.find(base);
    if (found != funded_spans_.end()) found->second.resource.clear();
}

VmmSpace::ExecutionBudget VmmSpace::execution_remaining_locked_(const ExecutionClaim& claim) const noexcept {
    ExecutionBudget remaining;
    const auto found = claim.owner ? execution_usage_.find(*claim.owner) : execution_usage_.end();
    for (std::size_t kind = 0; kind != remaining.bytes.size(); ++kind) {
        const auto usage = found == execution_usage_.end() ? 0 : found->second.bytes[kind];
        const auto limit = claim.budget.bytes[kind] - std::min(claim.budget.bytes[kind], claim.shared.bytes[kind]);
        const auto consumed = usage - std::min(usage, claim.shared_owned.bytes[kind]);
        remaining.bytes[kind] = limit - std::min(limit, consumed);
    }
    return remaining;
}

std::size_t VmmSpace::execution_held_locked_(const ExecutionClaim* candidate,
    const std::vector<std::shared_ptr<const std::string>>* completed, bool floor) const noexcept {
    const auto add = [](std::size_t a, std::size_t b) {
        return b > SIZE_MAX - a ? SIZE_MAX : a + b;
    };
    ExecutionBudget demand = funded_span_bytes_;
    demand.bytes[2] = external_bytes_.load(std::memory_order_relaxed);
    const auto include = [&](const ExecutionClaim& claim) {
        const auto remaining = execution_remaining_locked_(claim);
        for (std::size_t kind = 0; kind != demand.bytes.size(); ++kind)
            demand.bytes[kind] = add(demand.bytes[kind], remaining.bytes[kind]);
    };
    for (const auto& [name, claim] : execution_claims_) {
        (void)name;
        // Forecast only unspent commitments. Every already-funded allocation,
        // granule, resident, output and pending free remains physically charged.
        // Match the exact attempt owner, not a reusable textual stage name.
        if (completed && std::find(completed->begin(), completed->end(), claim.owner) != completed->end())
            continue;
        include(claim);
    }
    if (candidate) include(*candidate);
    // Each lifetime population occupies complete driver granules. Slack in
    // those same granules can satisfy future spans of that population, so it
    // is covered once. Actual covered granules provide the fragmentation floor.
    for (std::size_t kind = 0; kind != funded_granule_bytes_.size(); ++kind) {
        if (floor) demand.bytes[kind] = std::max(demand.bytes[kind], funded_granule_bytes_[kind]);
        if (gran_ && demand.bytes[kind] <= SIZE_MAX - (gran_ - 1))
            demand.bytes[kind] = align_up_(demand.bytes[kind], gran_);
        else if (demand.bytes[kind]) return SIZE_MAX;
    }
    return add(demand.total(), failed_release_bytes_.load(std::memory_order_relaxed));
}

void VmmSpace::refuse_execution_locked_(const char* why, const std::shared_ptr<const std::string>& owner,
                                        std::size_t kind, std::size_t bytes, std::size_t held,
                                        bool quiet, bool on_granules, bool budget_cause) const noexcept {
    // What held is made of (execution_held_locked_): per kind, the larger of its funded spans plus every claim's
    // unspent commitment (external charges with kind 2) and its granule floor, rounded up to a granule; plus
    // frees the driver failed. Not a sum of the figures recorded.
    // (recorded quiet or not, and paced or not: a walk over this card's open claims, one per stage running on it)
    std::size_t unspent = 0, owner_remaining = 0;
    for (const auto& [name, claim] : execution_claims_) {
        (void)name;
        const auto remaining = execution_remaining_locked_(claim);
        unspent = remaining.total() > SIZE_MAX - unspent ? SIZE_MAX : unspent + remaining.total();
        if (owner && claim.owner == owner && kind < remaining.bytes.size()) owner_remaining = remaining.bytes[kind];
    }
    // E37: the granules' refusal is also any the granule floor DECIDED -- held as execution_held_locked_ makes it
    // but without each band's floor (its bytes and unspent claims alone, rounded up) would have admitted it: under
    // the budget for a refusal of held past it, room for the excess past the owner's plan for an overdraft's
    // (12-22 23:11: a stage refused past its plan while the 5080's workspace granules held 4,389 MiB for 1,882 MiB
    // of spans). Slack present but not deciding is no such refusal.
    if (!on_granules && budget_cause) {
        const auto without = execution_held_locked_(nullptr, nullptr, /*floor=*/false);
        const auto excess = held > budget() ? 0 : bytes - std::min(bytes, owner_remaining);
        on_granules = without < held && without <= budget() && excess <= budget() - without;
    }
    t_last_refusal = RefusalRecord{why, true, held, budget(), funded_span_bytes_.bytes[0], funded_span_bytes_.bytes[1],
                                   external_bytes_.load(std::memory_order_relaxed), funded_granule_bytes_[0],
                                   funded_granule_bytes_[1], unspent, execution_claims_.size(),
                                   failed_release_bytes_.load(std::memory_order_relaxed), on_granules};
    if (quiet) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - last_refusal_log_ < std::chrono::seconds(1)) {
        ++refusals_unlogged_;
        return;
    }
    const auto unlogged = refusals_unlogged_;
    last_refusal_log_ = now;
    refusals_unlogged_ = 0;
    // (One pace for every reason: the count is of refusals of any of them.)
    try {
        spdlog::error("[execution-plan] dev={} owner={} kind={} requested={} REFUSED ({}{}) (+{} refusal(s) unlogged)",
            device_, owner ? *owner : std::string("-"), kind, bytes, last_refusal_cause(),
            on_granules ? "; granule slack held by " + granule_slack_locked_() : std::string(), unlogged);
    } catch (...) {}
}

bool VmmSpace::last_refusal_on_granules() noexcept { return t_last_refusal.on_granules; }

std::string VmmSpace::granule_slack() const {
    std::lock_guard lock(mu_);
    return granule_slack_locked_();
}

std::string VmmSpace::last_refusal_cause() noexcept {
    const auto& r = t_last_refusal;
    try {
        if (!r.measured) return r.cause;
        return fmt::format("{}; bytes: held={} budget={} funded durable={} workspace={} external={} "
                           "granule durable={} workspace={} unspent_claims={} across {} claim(s) failed_release={}",
                           r.cause, r.held, r.budget, r.funded_durable, r.funded_workspace, r.external,
                           r.granule_durable, r.granule_workspace, r.unspent, r.claims, r.failed_release);
    } catch (...) {}
    // (out of host memory: the cause alone, or nothing if even that cannot be made)
    try { return r.cause; } catch (...) { return {}; }
}

bool VmmSpace::execution_fits_locked_(const std::shared_ptr<const std::string>& owner,
                                      ExecutionKind kind, std::size_t bytes, bool quiet) const noexcept {
    const auto held = execution_held_locked_();
    if (abandoned()) {
        refuse_unmeasured("the card's memory is abandoned");
        return false;
    }
    if (held > budget()) {
        // The card is committed past its budget already: nothing more is
        // funded, inside a plan or not.
        refuse_execution_locked_("card already committed past its budget", owner, static_cast<std::size_t>(kind),
                                 bytes, held, quiet);
        return false;
    }
    if (!owner) return true; // The selected span is checked before its mapping can begin.
    const auto found = execution_claims_.find(*owner);
    if (found == execution_claims_.end() || found->second.owner != owner) {
        refuse_execution_locked_("owner holds no execution claim on this card", owner,
                                 static_cast<std::size_t>(kind), bytes, held, quiet, false, /*budget_cause=*/false);
        return false;
    }
    const auto remaining = execution_remaining_locked_(found->second);
    const auto index = static_cast<std::size_t>(kind);
    if (bytes <= remaining.bytes[index]) return true;
    // OVERDRAFT. A stage that outgrows its plan is a planner defect, but the
    // plan is a promise to the OTHER tenants of this card, not a ceiling for
    // its own sake: admit the excess when the card still honours every other
    // commitment, and refuse only when it cannot. Refusing a stage on a
    // mostly idle card made the job fail identically on every card and every
    // retry (maltose 2026-09-24: a GPU bake 323 KiB over its plan, ~15
    // retries per job), since a retry rebuilds the same plan.
    //
    // THE CLAIM IS NOT GROWN. Funding charges real usage; once usage passes
    // the plan the claim's remaining clamps at zero, so execution_held counts
    // exactly the funded bytes plus every OTHER claim's unspent commitment.
    // Funding the excess raises held by at most (bytes - remaining), and
    // fund_span_locked_ rechecks the exact figure, with this VA's edge
    // granules, under the same mutex -- so nothing speculative survives a
    // failed allocation (the first form grew the budget here and leaked it
    // into admission whenever the caller failed afterwards).
    if (bytes - remaining.bytes[index] <= budget() - held) return true;
    // (recorded quietly: the line below is this refusal's own, with the claim's figures)
    refuse_execution_locked_("the allocation passes its plan and the card cannot fund the overdraft", owner, index,
                             bytes, held, true);
    if (quiet) return false;
    try {
        const auto usage = execution_usage_.find(*owner);
        const auto used = usage == execution_usage_.end() ? 0 : usage->second.bytes[index];
        spdlog::error("[execution-plan] dev={} owner={} kind={} requested={} remaining={} budget={} used={} shared={} shared_owned={}",
            device_, *owner, index, bytes, remaining.bytes[index], found->second.budget.bytes[index],
            used, found->second.shared.bytes[index], found->second.shared_owned.bytes[index]);
    } catch (...) {}
    return false;
}

bool VmmSpace::fund_span_locked_(Span span, const std::string& resource,
                                 std::optional<ExecutionKind> requested_kind, bool quiet) noexcept {
    // (whatever refuses below, the cause reported is this call's own; a funded span leaves the thread's last
    // refusal as it was)
    const auto unrecorded = [] {
        refuse_unmeasured("the span could not be recorded");
        return false;
    };
    if (next_span_id_ == UINT64_MAX) return unrecorded();
    const auto kind = requested_kind.value_or(band_of_locked_(span.base) == Band::durable
        ? ExecutionKind::durable : ExecutionKind::workspace);
    const auto index = static_cast<std::size_t>(kind);
    const auto& owner = ExecutionScope::current();
    // The owner's plan headroom before this charge, for the overdraft
    // record (execution_fits_locked_ admits the excess).
    ExecutionClaim* claim = nullptr;
    std::size_t planned = SIZE_MAX;
    if (owner)
        if (const auto found = execution_claims_.find(*owner);
            found != execution_claims_.end() && found->second.owner == owner) {
            claim = &found->second;
            planned = execution_remaining_locked_(*claim).bytes[index];
        }
    // Everything that can throw is in this block and comes before the charge (the owner's key, the usage row,
    // the record's insertion): a failure here has charged nothing and leaves no row it made. The charge below
    // throws nothing.
    std::string key;
    ExecutionBudget* usage = nullptr;
    auto made = execution_usage_.end();   // (the usage row this call made, if any)
    const auto failed = [&] {
        if (made != execution_usage_.end()) execution_usage_.erase(made);
        return unrecorded();
    };
    try {
        key = owner ? *owner : std::string{};
        const auto row = execution_usage_.try_emplace(key);
        if (row.second) made = row.first;
        usage = &row.first->second;
        const auto [entry, inserted] = funded_spans_.emplace(span.base,
            FundedSpan{++next_span_id_, span.bytes, owner, resource, kind});
        (void)entry;
        if (!inserted) return failed();
    } catch (...) { return failed(); }
    usage->bytes[index] += span.bytes;
    note_usage_peak_locked_(key);
    funded_span_bytes_.bytes[index] += span.bytes;
    for (const auto va : granules_of_(span.base, span.end()))
        if (granules_[static_cast<std::size_t>(gindex_(va))].funding_refs++ == 0)
            funded_granule_bytes_[index] += gran_;
    note_claim_peaks_locked_();   // (E37: after the charge, so a refused span's slack is in the peak too)
    // Recheck the actual selected VA, including its edge granules, while
    // the same mutex still excludes every other admission/allocation.
    if (const auto held = execution_held_locked_(); held > budget()) {
        // Refused after the charge: this span's edge granules, or another
        // population's granule floor, took held past the budget.
        // (E37: marked as the granules' refusal; the line that reports it -- here unless quiet, else the ladder's
        //  standing one -- names both bands' slack holders, either band's floor being the possible cause)
        refuse_execution_locked_("funding the span and its edge granules passes the budget", owner, index,
                                 span.bytes, held, quiet, /*on_granules=*/true);
        refund_span_locked_(span.base);
        return false;
    }
    // Recorded only now that it is charged.
    if (claim && span.bytes > planned) note_overdraft_locked_(*claim, index, span.bytes, planned);
    return true;
}

void VmmSpace::note_overdraft_locked_(ExecutionClaim& claim, std::size_t kind, std::size_t bytes,
                                      std::size_t planned) noexcept {
    const bool first = claim.overdraft == 0;
    claim.overdraft += bytes - planned;
    ++claim.overdraft_allocations;
    if (!first) return;
    try {
        static constexpr const char* kKinds[] = {"durable", "workspace", "external"};
        spdlog::warn("[execution-overdraft] dev={} owner={} kind={} requested={} plan_remaining={} "
                     "plan={} -- the stage outgrew its resource plan and the card had room; "
                     "funded beyond the plan (planner defect to fix)",
            device_, claim.owner ? *claim.owner : std::string{}, kind < 3 ? kKinds[kind] : "?",
            bytes, planned, claim.budget.bytes[kind]);
        // WHAT THE STAGE HOLDS AT THAT MOMENT, largest first: the plan was built from a
        // trace of the same code, so the span the trace did not have is in this list. (The
        // warning alone named a defect and nothing to look at.)
        std::vector<std::pair<std::size_t, const FundedSpan*>> held;
        std::size_t total = 0;
        // (E37: where those spans lie -- VA runs of adjacent spans and the distinct granules they touch, in base
        //  order -- and how many are freed but still funded behind a vacate fence or as vacant slots. The counts
        //  rest on funded_spans_ being ordered by base with no two spans overlapping: a granule shared with the
        //  previous counted span is skipped by granule_end.)
        std::size_t runs = 0, granules = 0, retiring = 0, retiring_bytes = 0;
        std::uintptr_t run_end = 0, granule_end = 0;
        for (const auto& [base, span] : funded_spans_) {
            if (span.owner != claim.owner || static_cast<std::size_t>(span.kind) != kind) continue;
            held.emplace_back(span.bytes, &span);
            total += span.bytes;
            if (base != run_end) ++runs;
            run_end = base + span.bytes;
            for (const auto va : granules_of_(base, run_end))
                if (va >= granule_end) {
                    ++granules;
                    granule_end = va + gran_;
                }
            if (retiring_spans_.count(base) || vacant_spans_.count(base)) {
                ++retiring;
                retiring_bytes += span.bytes;
            }
        }
        std::sort(held.begin(), held.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string listed;
        for (std::size_t i = 0; i < held.size() && i < 24; ++i)
            listed += fmt::format("{}{}{}", i ? ", " : "", held[i].first,
                                  held[i].second->resource.empty() ? "" : "(" + held[i].second->resource + ")");
        // (E37: and who holds the card's granule slack, when the overdrawn band's granules outrun its bytes by more
        //  than a granule -- the 12-22 failures' shape; once a claim, at its first overdraft, under the lock)
        std::string slack;
        if (kind < funded_granule_bytes_.size() && funded_granule_bytes_[kind] > funded_span_bytes_.bytes[kind] &&
            funded_granule_bytes_[kind] - funded_span_bytes_.bytes[kind] > gran_) {
            slack = "; granule slack held by (not walked: out of memory)";
            try { slack = "; granule slack held by " + granule_slack_locked_(); } catch (...) {}
        }
        spdlog::warn("[execution-overdraft] dev={} owner={} holds {} {} span(s), {} byte(s), the largest: {}; "
                     "in {} VA run(s) touching {:.1f} MiB of granules, {} retiring span(s) {} byte(s); the card's "
                     "pending frees {:.1f} MiB{}",
            device_, claim.owner ? *claim.owner : std::string{}, held.size(), kind < 3 ? kKinds[kind] : "?",
            total, listed, runs, static_cast<double>(granules * gran_) / 1048576.0, retiring, retiring_bytes,
            static_cast<double>(arena_pending_bytes_.load()) / 1048576.0, slack);
    } catch (...) {}
}

void VmmSpace::refund_span_locked_(std::uintptr_t base) noexcept {
    const auto found = funded_spans_.find(base);
    if (found == funded_spans_.end()) return;
    const auto& span = found->second;
    const auto kind = static_cast<std::size_t>(span.kind);
    auto usage = execution_usage_.find(span.owner ? *span.owner : std::string{});
    assert(usage != execution_usage_.end() && usage->second.bytes[kind] >= span.bytes);
    usage->second.bytes[kind] -= span.bytes;
    if (!usage->second.total()) execution_usage_.erase(usage);
    for (auto& [name, claim] : execution_claims_) {
        (void)name;
        if (!claim.shared_ids.erase(span.id)) continue;
        assert(claim.shared.bytes[kind] >= span.bytes);
        claim.shared.bytes[kind] -= span.bytes;
        if (claim.owner == span.owner) claim.shared_owned.bytes[kind] -= span.bytes;
    }
    assert(funded_span_bytes_.bytes[kind] >= span.bytes);
    funded_span_bytes_.bytes[kind] -= span.bytes;
    for (const auto va : granules_of_(base, base + span.bytes)) {
        auto& granule = granules_[static_cast<std::size_t>(gindex_(va))];
        assert(granule.funding_refs != 0);
        if (--granule.funding_refs == 0) funded_granule_bytes_[kind] -= gran_;
    }
    funded_spans_.erase(found);
    note_claim_peaks_locked_();   // (a refund raises the slack when its granules stay funded by a neighbour)
}

void VmmSpace::refund_settled_span_locked_(Span span) noexcept {
    if (span_fenced_locked_(span)) return;
    for (const auto va : granules_of_(span.base, span.end())) {
        const auto gi = gindex_(va);
        if (gi >= 0 && granules_[static_cast<std::size_t>(gi)].quarantined) return;
    }
    refund_span_locked_(span.base);
}

bool VmmSpace::prepare_execution_claim_locked_(ExecutionClaim& claim,
                                               const std::vector<SharedAllocation>& resources) const {
    if (!initialised() || abandoned()) return false;
    for (const auto& reference : resources) {
        const auto found = funded_spans_.find(reference.base);
        if (found == funded_spans_.end() || found->second.id != reference.id ||
            found->second.resource.empty() || vacant_spans_.count(reference.base) ||
            !live_spans_.count(reference.base)) return false;
        const auto& span = found->second;
        if (!claim.shared_ids.insert(span.id).second) continue;
        const auto kind = static_cast<std::size_t>(span.kind);
        if (span.bytes > SIZE_MAX - claim.shared.bytes[kind]) return false;
        claim.shared.bytes[kind] += span.bytes;
        if (claim.owner && span.owner == claim.owner) claim.shared_owned.bytes[kind] += span.bytes;
    }
    for (std::size_t kind = 0; kind != claim.budget.bytes.size(); ++kind) {
        // A shared declaration cannot silently erase workspace or substitute
        // a bigger resident copy than the plan prepared for that population.
        if (claim.shared.bytes[kind] > claim.budget.bytes[kind]) return false;
        if (claim.budget.bytes[kind] > SIZE_MAX - (gran_ - 1)) return false;
        claim.budget.bytes[kind] = align_up_(claim.budget.bytes[kind], gran_);
    }
    return true;
}

VmmSpace::ExecutionProjection VmmSpace::project_execution(ExecutionBudget proposed,
    const std::vector<SharedAllocation>& resources,
    const std::vector<std::shared_ptr<const std::string>>& completed) const {
    std::lock_guard lock(mu_);
    ExecutionClaim claim{nullptr, proposed, {}, {}, {}};
    if (!prepare_execution_claim_locked_(claim, resources)) return {};
    const auto held = execution_held_locked_(&claim, &completed);
    return {true, held, held - std::min(held, budget()), claim.shared.total()};
}

bool VmmSpace::claim_execution(std::shared_ptr<const std::string> owner, ExecutionBudget proposed,
                               const std::vector<SharedAllocation>& resources) {
    if (!owner || owner->empty()) throw std::invalid_argument("execution has no identity");
    for (int pass = 0; pass != 2; ++pass) {
        std::size_t deficit = 0;
        {
            std::lock_guard lock(mu_);
            if (execution_claims_.count(*owner)) return false;
            ExecutionClaim claim{owner, proposed, {}, {}, {}};
            if (!prepare_execution_claim_locked_(claim, resources)) return false;
            const auto held = execution_held_locked_(&claim);
            if (held <= budget()) {
                // (E37: the pending frees' high mark so far goes to the claims already open; one landing between
                //  this sample and the next, during the admission, is the new claim's too)
                note_claim_peaks_locked_();
                execution_claims_.emplace(*owner, std::move(claim));
                note_claim_peaks_locked_();   // (E37: the slack the claim opens on, before its first charge)
                return true;
            }
            deficit = held - budget();
        }
        if (pass != 0 || !g_reclaim_hook || t_in_reclaim || capture_gate_up()) return false;
        struct ReclaimScope {
            ReclaimScope() { t_in_reclaim = true; }
            ~ReclaimScope() { t_in_reclaim = false; }
        } reclaim;
        (void)g_reclaim_hook(device_, deficit);
        if (g_fence_sweep_hook) g_fence_sweep_hook(device_);
    }
    return false;
}

void VmmSpace::note_usage_peak_locked_(const std::string& owner) noexcept {
    const auto claim = execution_claims_.find(owner);
    const auto usage = execution_usage_.find(owner);
    if (claim == execution_claims_.end() || usage == execution_usage_.end()) return;
    for (std::size_t k = 0; k < usage->second.bytes.size(); ++k)
        claim->second.peak.bytes[k] = std::max(claim->second.peak.bytes[k], usage->second.bytes[k]);
}

void VmmSpace::note_claim_peaks_locked_() noexcept {
    // (the highest since the last sample, the mark brought back to the value as it stands; a rise racing the
    //  exchange reaches this sample or the next, none lost: why the orders are sequentially consistent, see
    //  note_pending_free_bytes. The closing load of the current value is not needed for that: it reports a
    //  notifier that has stored but not yet raised the mark one sample earlier.)
    const auto pending = std::max(arena_pending_high_.exchange(arena_pending_bytes_.load()),
                                  arena_pending_bytes_.load());
    for (auto& [name, claim] : execution_claims_) {
        (void)name;
        for (std::size_t k = 0; k < funded_granule_bytes_.size(); ++k)
            claim.slack_peak[k] = std::max(claim.slack_peak[k], funded_granule_bytes_[k] -
                                           std::min(funded_granule_bytes_[k], funded_span_bytes_.bytes[k]));
        claim.pending_peak = std::max(claim.pending_peak, pending);
    }
}

std::string VmmSpace::granule_slack_locked_() const {
    // (signed: a span sharing its granules can hold less than its bytes' worth of them)
    struct Holder { long long slack = 0; std::size_t spans = 0, bytes = 0; };
    static constexpr const char* kBands[] = {"durable", "workspace"};
    std::string out;
    for (std::size_t kind = 0; kind != funded_granule_bytes_.size(); ++kind) {
        std::map<std::string, Holder> by;
        for (const auto& [base, span] : funded_spans_) {
            if (static_cast<std::size_t>(span.kind) != kind) continue;
            std::size_t share = 0;
            for (const auto va : granules_of_(base, base + span.bytes)) {
                const auto refs = granules_[static_cast<std::size_t>(gindex_(va))].funding_refs;
                share += gran_ / (refs ? refs : 1);
            }
            auto& h = by[(span.owner ? *span.owner : std::string("-")) + " " +
                         (span.resource.empty() ? std::string("-") : span.resource)];
            h.slack += static_cast<long long>(share) - static_cast<long long>(span.bytes);
            ++h.spans;
            h.bytes += span.bytes;
        }
        std::vector<std::pair<std::string, Holder>> sorted(by.begin(), by.end());
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.second.slack > b.second.slack; });
        out += fmt::format("{}{} [", kind ? "; " : "", kBands[kind]);
        for (std::size_t i = 0; i < sorted.size() && i < 8; ++i)
            out += fmt::format("{}{}: {} span(s) {:.1f} MiB, slack {:.1f} MiB", i ? ", " : "", sorted[i].first,
                               sorted[i].second.spans, static_cast<double>(sorted[i].second.bytes) / 1048576.0,
                               static_cast<double>(sorted[i].second.slack) / 1048576.0);
        out += fmt::format("] of {} holder(s)", sorted.size());
    }
    return out;
}

void VmmSpace::release_execution(const std::string& owner) noexcept {
    std::lock_guard lock(mu_);
    if (const auto found = execution_claims_.find(owner); found != execution_claims_.end()) {
        note_claim_peaks_locked_();   // (E37: what rose since the claim's last charge or refund, before it is said)
        const auto& claim = found->second;
        try {
            if (claim.overdraft)
                spdlog::warn("[execution-overdraft] dev={} owner={} finished {} byte(s) over plan across {} allocation(s)",
                    device_, owner, claim.overdraft, claim.overdraft_allocations);
            // The plan against what the stage used, per kind (durable, workspace, external): the
            // cross-check of every plan in service (design A2).
            // (E37: granule_slack_peak, the card's per band, MiB: what its granules held past its spans' bytes)
            spdlog::info("[execution-fit] dev={} owner={} planned={}/{}/{} peak={}/{}/{} unused={} "
                         "granule_slack_peak_mib={:.1f}/{:.1f} pending_free_peak_mib={:.1f}",
                device_, owner, claim.budget.bytes[0], claim.budget.bytes[1], claim.budget.bytes[2],
                claim.peak.bytes[0], claim.peak.bytes[1], claim.peak.bytes[2],
                static_cast<long long>(claim.budget.total()) - static_cast<long long>(claim.peak.total()),
                static_cast<double>(claim.slack_peak[0]) / 1048576.0,
                static_cast<double>(claim.slack_peak[1]) / 1048576.0,
                static_cast<double>(claim.pending_peak) / 1048576.0);
        } catch (...) {}
    }
    execution_claims_.erase(owner);
    if (auto usage = execution_usage_.find(owner);
        usage != execution_usage_.end() && !usage->second.total()) execution_usage_.erase(usage);
    // Allocation owners outlive the claim, including outputs and graph pools.
}

std::size_t VmmSpace::execution_headroom() const {
    std::lock_guard lock(mu_);
    if (abandoned() || !initialised()) return 0;
    const auto held = execution_held_locked_();
    return budget() - std::min(budget(), held);
}

VmmSpace::ExecutionBudget VmmSpace::execution_usage(const std::string& owner) const {
    std::lock_guard lock(mu_);
    const auto found = execution_usage_.find(owner);
    return found == execution_usage_.end() ? ExecutionBudget{} : found->second;
}

std::size_t VmmSpace::execution_overdraft(const std::string& owner) const {
    std::lock_guard lock(mu_);
    const auto found = execution_claims_.find(owner);
    return found == execution_claims_.end() ? 0 : found->second.overdraft;
}

bool VmmSpace::adopt_span(Span span, const std::string& resource) noexcept {
    std::lock_guard lock(mu_);
    const auto found = funded_spans_.find(span.base);
    if (abandoned() || found == funded_spans_.end() || span_fenced_locked_(span)) return false;
    std::string replacement;
    try { replacement = resource; } catch (...) { return false; }
    if (next_span_id_ == UINT64_MAX) return false;
    auto& allocation = found->second;
    const auto& owner = ExecutionScope::current();
    for (const auto& [name, claim] : execution_claims_) {
        (void)name;
        if (claim.shared_ids.count(allocation.id)) return false;
    }
    if (allocation.owner != owner) {
        // Replacing an idle slot transfers its existing charge. Nothing is
        // freed, mapped, or made visible to a kernel by this operation.
        if (!owner) return false;
        const auto claim = execution_claims_.find(*owner);
        if (claim == execution_claims_.end() || claim->second.owner != owner ||
            allocation.bytes > execution_remaining_locked_(claim->second).bytes[static_cast<std::size_t>(allocation.kind)]) return false;
        decltype(execution_usage_)::iterator incoming_row;
        try { incoming_row = execution_usage_.try_emplace(*owner).first; }
        catch (...) { return false; }
        auto& incoming = incoming_row->second;
        const auto kind = static_cast<std::size_t>(allocation.kind);
        auto outgoing = execution_usage_.find(allocation.owner ? *allocation.owner : std::string{});
        assert(outgoing != execution_usage_.end() && outgoing->second.bytes[kind] >= allocation.bytes);
        outgoing->second.bytes[kind] -= allocation.bytes;
        incoming.bytes[kind] += allocation.bytes;
        note_usage_peak_locked_(*owner);
        if (!outgoing->second.total()) execution_usage_.erase(outgoing);
        allocation.owner = owner;
    }
    // Refill creates a new contents generation even when the VA and physical
    // charge stay put. Stale publication references cannot bind the new fill.
    allocation.id = ++next_span_id_;
    allocation.resource = std::move(replacement);
    return true;
}

bool VmmSpace::rename_resource(Span span, const std::string& resource) noexcept {
    std::lock_guard lock(mu_);
    const auto found = funded_spans_.find(span.base);
    if (abandoned() || found == funded_spans_.end()) return false;
    // Sharing binds allocation identities, so a rename cannot substitute a copy.
    try { found->second.resource = resource; } catch (...) { return false; }
    return true;
}

std::size_t VmmSpace::publish_resource(const std::vector<std::uintptr_t>& addresses,
                                       const std::string& resource) {
    if (resource.empty()) throw std::invalid_argument("resource publication requires identity");
    std::lock_guard lock(mu_);
    if (abandoned()) throw std::runtime_error("resource publication on abandoned device");
    std::map<std::uintptr_t, std::string> replacements;
    std::size_t bytes = 0;
    for (const auto address : addresses) {
        auto found = funded_spans_.upper_bound(address);
        if (found == funded_spans_.begin()) throw std::logic_error("resource storage is not funded");
        --found;
        if (address - found->first >= found->second.bytes || vacant_spans_.count(found->first) ||
            !live_spans_.count(found->first))
            throw std::logic_error("resource storage is not live");
        if (!found->second.resource.empty() && found->second.resource != resource)
            throw std::logic_error("resource storage belongs to another publication");
        if (replacements.emplace(found->first, resource).second) {
            if (found->second.bytes > SIZE_MAX - bytes) throw std::overflow_error("resource bytes overflow");
            bytes += found->second.bytes;
        }
    }
    // Every validation and potentially throwing copy precedes publication.
    for (auto& [base, name] : replacements) funded_spans_.at(base).resource.swap(name);
    return bytes;
}

std::uint64_t VmmSpace::claim_external(std::size_t bytes, std::string owner,
                                        std::string execution) {
    if (execution.empty()) throw std::logic_error("external allocation has no execution owner");
    if (!bytes || !initialised() || abandoned()) return 0;
    if (bytes > SIZE_MAX - (gran_ - 1))
        throw std::overflow_error("external allocation size overflow");
    const auto charge = align_up_(bytes, gran_);
    std::uint64_t id = 0;
    {
        std::lock_guard lock(mu_);
        if (abandoned()) return 0;
        const auto ceiling = budget();
        const auto external = external_bytes_.load(std::memory_order_relaxed);
        if (charge > ceiling || external > ceiling - charge) return 0;
        const auto active = execution_claims_.find(execution);
        if (active == execution_claims_.end() ||
            !execution_fits_locked_(active->second.owner, ExecutionKind::external, charge)) return 0;
        const auto planned = execution_remaining_locked_(active->second).bytes[2];
        auto& usage = execution_usage_[execution];
        if (next_external_id_ == UINT64_MAX)
            throw std::overflow_error("external allocation identity exhausted");
        id = ++next_external_id_;
        external_allocations_.emplace(id, ExternalAllocation{id, charge, std::move(owner), std::move(execution)});
        usage.bytes[2] += charge;
        note_usage_peak_locked_(execution);
        external_bytes_.store(external + charge, std::memory_order_relaxed);
        if (charge > planned) note_overdraft_locked_(active->second, 2, charge, planned);
    }
    // Publishing the debit FIRST prevents a parallel VMM commit from taking
    // back the capacity we are about to return to the driver. Existing uses
    // stay protected. No driver-free snapshot sets or changes this charge.
    try {
        if (!abandoned() && settle_deficit_() == 0) return id;
    } catch (...) {
        release_external(id);
        throw;
    }
    release_external(id);
    return 0;
}

std::size_t VmmSpace::deficit_() const {
    std::lock_guard lock(mu_);
    const auto ceiling = budget();
    const auto held = committed_bytes_ + pool_.size() * gran_ + in_flight_bytes_
        + harvest_inflight_.load(std::memory_order_relaxed)
        + external_bytes_.load(std::memory_order_relaxed) + failed_release_bytes_;
    return held > ceiling ? held - ceiling : 0;
}

std::size_t VmmSpace::settle_deficit_() {
    auto need = deficit_();
    if (need) (void)release_idle(need);
    need = deficit_();
    if (need && g_reclaim_hook && !t_in_reclaim && !capture_gate_up()) {
        t_in_reclaim = true;
        try { (void)g_reclaim_hook(device_, need); }
        catch (...) { t_in_reclaim = false; throw; }
        t_in_reclaim = false;
        need = deficit_();
        if (need) (void)release_idle(need);
    }
    return deficit_();
}

std::size_t VmmSpace::reclaim_for(std::size_t need) {
    if (!need || !initialised() || abandoned()) return 0;
    if (!g_reclaim_hook || t_in_reclaim || capture_gate_up()) return 0;
    t_in_reclaim = true;
    std::size_t freed = 0;
    try { freed = g_reclaim_hook(device_, need); }
    catch (...) { t_in_reclaim = false; throw; }
    t_in_reclaim = false;
    return freed;
}

std::uint64_t VmmSpace::charge_standing(std::size_t bytes, std::string owner,
                                        const std::shared_ptr<const std::string>& execution) {
    if (!bytes || !initialised() || abandoned()) return 0;
    if (bytes > SIZE_MAX - (gran_ - 1)) throw std::overflow_error("standing charge size overflow");
    const auto charge = align_up_(bytes, gran_);
    std::uint64_t id = 0;
    {
        std::lock_guard lock(mu_);
        if (!boot_budget_sealed_) throw std::logic_error("standing charge before the boot budget was sealed");
        const auto ceiling = budget();
        const auto taken = std::min(charge, ceiling);
        budget_.store(ceiling - taken, std::memory_order_relaxed);
        id = ++next_standing_id_;
        standing_charges_.emplace(id, StandingCharge{taken, std::move(owner)});
        standing_bytes_.fetch_add(taken, std::memory_order_acq_rel);
        // The part of it the execution planned as external is now the standing charge's: taken out of the
        // claim's unspent plan in the same step, so those bytes are counted once (as standing), not twice
        // (as standing and as the claim's room still to be used).
        if (execution)
            if (const auto claim = execution_claims_.find(*execution); claim != execution_claims_.end())
                claim->second.budget.bytes[2] -= std::min(taken, execution_remaining_locked_(claim->second).bytes[2]);
    }
    try {
        (void)settle_deficit_();
    } catch (const std::exception& error) {
        spdlog::warn("[vmm] dev={} reclaim after a standing charge failed: {}", device_, error.what());
    }
    return id;
}

void VmmSpace::release_standing(std::uint64_t id) noexcept {
    std::lock_guard lock(mu_);
    const auto found = standing_charges_.find(id);
    if (found == standing_charges_.end()) return;
    budget_.store(budget() + found->second.bytes, std::memory_order_relaxed);
    standing_bytes_.fetch_sub(found->second.bytes, std::memory_order_acq_rel);
    standing_charges_.erase(found);
}

std::size_t VmmSpace::refund_native(std::size_t bytes) {
    if (!bytes || !initialised()) return 0;
    std::lock_guard lock(mu_);
    // (never more than was charged: the sealed boot budget is the ceiling)
    const auto refund = std::min(bytes & ~(gran_ - 1), native_charged_);
    native_charged_ -= refund;
    budget_.store(budget() + refund, std::memory_order_relaxed);
    return refund;
}

std::size_t VmmSpace::charge_native(std::size_t bytes) {
    if (!bytes || !initialised() || abandoned()) return 0;
    if (bytes > SIZE_MAX - (gran_ - 1)) throw std::overflow_error("native charge size overflow");
    const auto charge = align_up_(bytes, gran_);
    std::size_t taken = 0;
    {
        std::lock_guard lock(mu_);
        if (!boot_budget_sealed_) throw std::logic_error("native code charged before the boot budget was sealed");
        const auto ceiling = budget();
        taken = std::min(charge, ceiling);
        budget_.store(ceiling - taken, std::memory_order_relaxed);
        native_charged_ += taken;
    }
    // Idle backing the arena held beyond the lowered budget goes back to the
    // driver now. Nothing is evicted from here (the caller holds its card's
    // accounting lock, and an eviction takes the residency's): a deficit still
    // left is met by the next admission, which reclaims for what it admits.
    if (const auto need = deficit_()) (void)release_idle(need);
    return taken;
}

void VmmSpace::release_external(std::uint64_t id) noexcept {
    std::lock_guard lock(mu_);
    const auto found = external_allocations_.find(id);
    if (found == external_allocations_.end()) return;
    auto usage = execution_usage_.find(found->second.execution);
    assert(usage != execution_usage_.end() && usage->second.bytes[2] >= found->second.bytes);
    usage->second.bytes[2] -= found->second.bytes;
    if (!usage->second.total()) execution_usage_.erase(usage);
    external_bytes_.fetch_sub(found->second.bytes, std::memory_order_relaxed);
    external_allocations_.erase(found);
}

VmmSpace::ExecutionCapacity VmmSpace::execution_capacity() const {
    std::lock_guard lock(mu_);
    ExecutionCapacity result;
    const auto physical = budget();
    result.ceiling = physical - std::min(physical, failed_release_bytes_.load(std::memory_order_relaxed));
    std::map<std::string, ExecutionStorage> storage;
    for (const auto& [base, span] : funded_spans_) {
        (void)base;
        auto& row = storage[span.owner ? *span.owner : std::string{}];
        row.owner = span.owner;
        row.bytes += span.bytes;
    }
    result.storage.reserve(storage.size());
    for (const auto& [name, row] : storage) { (void)name; result.storage.push_back(row); }
    result.held_bytes = execution_held_locked_();
    result.headroom_bytes = budget() - std::min(budget(), result.held_bytes);
    result.reservations.reserve(execution_claims_.size());
    for (const auto& [name, claim] : execution_claims_) {
        (void)name;
        result.reservations.push_back({claim.owner, claim.budget.total(), claim.shared.total(),
                                      execution_remaining_locked_(claim).total()});
    }
    result.external.reserve(external_allocations_.size());
    for (const auto& [id, allocation] : external_allocations_) {
        (void)id;
        result.external.push_back(allocation);
    }
    return result;
}

std::vector<VmmSpace::ExternalAllocation> VmmSpace::external_allocations() const {
    std::lock_guard lock(mu_);
    std::vector<ExternalAllocation> result;
    result.reserve(external_allocations_.size());
    for (const auto& [id, allocation] : external_allocations_) {
        (void)id;
        result.push_back(allocation);
    }
    return result;
}

void VmmSpace::seal_boot_budget(std::size_t measured_capacity) {
    std::lock_guard<std::mutex> lock(mu_);
    if (boot_budget_sealed_) throw std::logic_error("VMM boot budget already sealed");
    if (!initialised()) throw std::logic_error("VMM boot budget before initialization");
    const auto ceiling = std::min(budget(), measured_capacity & ~(gran_ - 1));
    const auto held = committed_bytes_ + pool_.size() * gran_ + in_flight_bytes_
                    + harvest_inflight_.load(std::memory_order_relaxed)
                    + external_bytes_.load(std::memory_order_relaxed) + failed_release_bytes_;
    if (ceiling < held) throw std::runtime_error("boot resources exceed measured VMM budget");
    budget_.store(ceiling, std::memory_order_relaxed);
    boot_budget_sealed_ = true;
}

VmmSpace::Stats VmmSpace::stats() const noexcept {
    Stats st;
    std::lock_guard<std::mutex> lk(mu_);
    st.budget          = budget_;
    st.va_reserved     = va_reserved_;
    st.va_live         = va_live_bytes_;
    st.committed       = committed_bytes_;
    st.pool_held       = pool_.size() * gran_;
    st.in_flight       = in_flight_bytes_;
    st.harvest_inflight =
        harvest_inflight_.load(std::memory_order_relaxed);
    st.physical        = physical_bytes_.load(std::memory_order_relaxed);
    st.external        = external_bytes_.load(std::memory_order_relaxed);
    st.failed_release  = failed_release_bytes_;
    st.quarantined     = quarantined_bytes_ + failed_release_bytes_;
    st.va_live_peak    = va_live_peak_;
    st.committed_peak  = committed_peak_;
    st.reserved_peak   = reserved_peak_;
    st.phys_granted_hw = phys_granted_hw_.load(std::memory_order_relaxed);
    st.driver_va_calls = va_calls_.load(std::memory_order_relaxed);
    st.allocs           = allocs_.load(std::memory_order_relaxed);
    st.allocs_zero_call = allocs_zero_call_.load(std::memory_order_relaxed);
    st.rung_entries     = rung_entries_.load(std::memory_order_relaxed);
    st.cross_band_takes = cross_band_takes_.load(std::memory_order_relaxed);
    st.frontier_moves   = frontier_moves_.load(std::memory_order_relaxed);
    st.lent_carves      = lent_carves_.load(std::memory_order_relaxed);
    st.lent_returns     = lent_returns_.load(std::memory_order_relaxed);
    st.lent_unrecorded  = lent_unrecorded_.load(std::memory_order_relaxed);
    st.lent_runs        = lent_runs_.size();
    st.lent_bytes       = lent_bytes_;
    std::size_t idle = 0, pinned = 0, fenced_idle = 0, draining = 0;
    // Per-band sums come from the same single walk, keyed off the frontier —
    // no second pass and no tag.
    for (std::size_t ci = 0; ci < chunks_.size(); ++ci) {
        const auto& c = chunks_[ci];
        const std::size_t base = granule_base_[ci];
        const std::size_t n    = c.bytes / gran_;
        LentWalk lent_walk(lent_runs_, c.base);   // (E64: k ascends, so does va)
        for (std::size_t k = 0; k < n; ++k) {
            const Granule& gr = granules_[base + k];
            const std::uintptr_t va = c.base + k * gran_;
            // (E64: a lent run's granules are the workspace band's, as band_of answers)
            const bool lent = va < c.dur_hw && lent_walk.holds(va);
            const bool dur = va < c.dur_hw && !lent;
            const bool ws  = va >= c.ws_lw || lent;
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
    // (E64: a lent run lies inside the durable frontier and is the workspace band's, as the census rows count it;
    //  the two figures still sum with the gap to the reservation)
    const auto durable_territory = territory_bytes_locked_(Band::durable);
    const auto lent_territory = std::min(lent_bytes_, durable_territory);
    st.va_territory_durable   = durable_territory - lent_territory;
    st.va_territory_workspace = territory_bytes_locked_(Band::workspace) + lent_territory;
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
        bool all_backed = true;
        for (const std::uintptr_t g : granules_of_(base, base + lit->second)) {
            const long gi = gindex_(g);
            if (gi < 0) { all_backed = false; break; }
            const Granule& gr = granules_[static_cast<std::size_t>(gi)];
            if (gr.state != GState::mapped || gr.quarantined) {
                all_backed = false;
                break;
            }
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
    const auto st = stats();
    const auto va_run = band == Band::durable ? st.va_largest_durable
                                             : st.va_largest_workspace;
    return std::min(va_run, st.available_bytes());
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
                  " cross_band_takes=" + std::to_string(st.cross_band_takes) +
                  " lent=" + std::to_string(st.lent_runs) + "x" + std::to_string(st.lent_bytes >> 20) +
                  "MiB lent_carves=" + std::to_string(st.lent_carves) +
                  " lent_returns=" + std::to_string(st.lent_returns) +
                  " lent_unrecorded=" + std::to_string(st.lent_unrecorded));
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
