// cuda_arena.hpp — foxburrow's VRAM address space: lifetimes, spans, routing.
//
// Deliberately FREE of libtorch types. Everything here is addresses, sizes and
// policy; nothing here knows what a Tensor is. The torch binding lives in
// cuda_allocator.hpp and is a thin shim over this.
//
// GEOMETRY (the shape steps 4-5 fill in):
//
//   base                                                              end
//    | WEIGHTS ->              <- FREE ->                  <- SCRATCH  |
//    [ slot 0 | slot 1 | ... ].....................[ pools | job | lanes | ws ]
//    ^                       ^                     ^                        ^
//    base              weight_high            scratch_low                 end
//
// Left and right are a BIAS, not a fence. Placement prefers a side by lifetime;
// it is never restricted to one. Any request that fits any hole gets it,
// including a workspace in a weight-side hole. Refusing an allocation that fits
// somewhere is the behaviour this whole design exists to delete. The one hard
// rule is about WHAT may sit in the middle: bounded-lifetime things (transients,
// workspaces, lane bands) freely; anything unbounded (a refcounted graph pool)
// never, because it wedges the two frontiers apart while the card has room.

#pragma once

#include "foxburrow/alloc_owner.hpp"
#include "foxburrow/pool_simulation.hpp"   // PoolGrowth, HolderFree: the growth record the plan's replay shares
#include "foxburrow/ring_model.hpp"  // [ring-ab] parity twins
#include "foxburrow/vmm_space.hpp"   // the VMM core the arena rides on

#include <functional>
#include <exception>
#include <stdexcept>
#include <memory>

// cudaStream_t / cudaEvent_t only — this header stays free of libtorch types so
// cuda_arena.cpp can be built and reasoned about without them.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow::plan { class PlanVariant; }

namespace foxburrow::plan {
class StageCursor;   // (plan_offsets.hpp: E23 step 9's walk of a stage's program)
}  // namespace foxburrow::plan

namespace fb {

// (E40) What a pool's growth trace (Arena::trace_pool_growth) has not said yet: the sizes it armed that no growth
// has said (ascending), and the bytes of each traced growth's holder still live (ascending) -- one not yet freed
// has logged no [pool-growth-holder] line, so its absence is said here rather than read as a lost line (its later
// free, typically the pool owner's teardown, logs that free's stack).
struct TracedPoolGrowth {
    std::vector<std::size_t> unsaid, holders_live;
};

// ---------------------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------------------
//
// Lifetime is a property of the ALLOCATION, never inherited from the enclosing
// scope. Five engines force this independently: Anima fp8 promotion, LTX/H3
// NVFP4 dequant, FBCache residuals, StageBus publishes, and at-output LoRA --
// where A/B are Job-lived but the per-call xa/delta products are Transient, and
// conflating them leaks ~10-14k allocations per forward across 30 steps.

enum class Lifetime : std::uint8_t {
    Bootstrap,  // pre-carve. Direct driver alloc. Must be empty when we carve.
    Weights,    // slot bump arena, low end. Released by evicting a tenant.
    Ring,       // block-streaming ring entry. FIFO, lives inside its own slot.
    Workspace,  // cuBLAS/cuBLASLt/cuDNN scratch. Pre-placed, and RECLAIMABLE:
                // clearCublasWorkspacesForStream() drops it per stream, so this
                // band is a legitimate eviction target, not dead space.
    Pool,       // graph-capture pool / tagger MemPool sub-arena.
    Job,        // NOTHING IS EVER TAGGED Job. Read this before reasoning about
                // it. It was documented as "outlives its producing stage:
                // StageBus payloads, graph static I/O, at-output LoRA A/B
                // factors", and that is an INTENT, not a behaviour: the only
                // writer would have been alloc_as(), which had no callers and
                // is deleted. The two surviving mentions are the name string
                // and a placement predicate that groups it with Pool. A
                // StageBus payload is therefore Transient like everything else
                // and is kept alive by its DataPtr refcount, not by its tag.
    Transient,  // per-lane band. NOT "reset to empty at the stage boundary" --
                // that described the pre-VMM banded arena. Under VmmSpace,
                // Arena::drain_lane only COUNTS the lane's live blocks and
                // resets the peak; it frees nothing, and blocks die with their
                // DataPtr deleters like any other allocation.
};

inline constexpr int kLifetimeCount = 7;

[[nodiscard]] const char* lifetime_name(Lifetime lt) noexcept;

// The lifetime a thread's allocations take when nothing says otherwise.
// RAII and RESTORING (never set-and-leave): a scope that leaked its value would
// silently mistag every later allocation on the thread.
class LifetimeScope {
public:
    explicit LifetimeScope(Lifetime lt) noexcept;
    ~LifetimeScope();
    LifetimeScope(const LifetimeScope&)            = delete;
    LifetimeScope& operator=(const LifetimeScope&) = delete;

    [[nodiscard]] static Lifetime current() noexcept;

private:
    Lifetime prev_;
};

// alloc_as(Lifetime, Fn) lived here — "explicit per-allocation override for the
// sites where scope is the wrong answer" — and had ZERO callers for its entire
// life. Deleted. Together with the enum note above it advertised a tagging
// facility that nothing used, which sent a NaN investigation on 2026-08-30
// chasing a Lifetime::Job/Transient distinction that does not exist at runtime.
// If a per-allocation override is ever genuinely needed, add it back WITH its
// first caller in the same commit.

// ---------------------------------------------------------------------------
// Lanes
// ---------------------------------------------------------------------------
//
// parallel_stages puts N runner threads on one card, each on its own stream.
// Two concurrent pushers on one band would let lane A coalesce past lane B's
// live top, so bands are per LANE, not per card.

inline constexpr std::uint32_t kMaxLanes = 8;

// A card's process constants (E35: int8cr::make_card_constants, made at boot) occupy weight slots under tenants
// with this prefix: policy-pinned for the process, with no residency row by design.
inline constexpr std::string_view kCardConstantTenantPrefix = "card-constants:";

// Names the model whose weights the calling thread is loading, so the arena
// can record which tenant occupies a slot. RAII and restoring, like
// LifetimeScope: a leaked value would mislabel every later load on the thread.
class WeightTenantScope {
public:
    explicit WeightTenantScope(std::string tenant) noexcept;
    ~WeightTenantScope();
    WeightTenantScope(const WeightTenantScope&)            = delete;
    WeightTenantScope& operator=(const WeightTenantScope&) = delete;
    [[nodiscard]] static const std::string& current() noexcept;
private:
    std::string prev_;
};

// Called when a slot refill displaces a tenant, so whoever else tracks
// residency can retire it. Installed by main so cuda_arena stays free of
// libtorch and foxburrow types.
// The hook returns TRUE only if the tenant's bytes are genuinely released. A
// false is the owner declining because something is still forwarding through
// that module, and it must be honoured -- see ComponentTenancy::unload.
// EVERY RESIDENT TENANT IS A CANDIDATE, not just the ones holding a slot.
//
// plan_reclaim can only see the slot table, and a slot is what a component gets
// when it loads through allocate_storage_on. Families that build their device
// tensors another way -- Z-Image, Anima and Flux2 stream their blocks, the VAEs
// load through load_into -- are BAND-backed, so reclaim could not name them and
// therefore never evicted them. They accumulated until the card was full, and a
// job that needed room got an OOM while gigabytes of models nothing was running
// sat resident.
//
// Family is not the question and never was: a model no live stage is using is
// evictable, whatever loaded it and whatever engine it belongs to. This hook
// lets the allocator ask residency for that list -- unpinned tenants, largest
// first -- without cuda_arena.cpp learning any foxburrow types.
using EvictableLister = void (*)(int device,
                                 std::vector<std::pair<std::string, std::size_t>>& out);
void set_evictable_lister(EvictableLister fn) noexcept;
void list_evictable(int device,
                    std::vector<std::pair<std::string, std::size_t>>& out) noexcept;

// Arm the arena's self-check assertions (VmmSpace ledger cross-checks and the
// slot-overlap verify). Startup only.
extern bool g_arena_verify;
void set_arena_verify(bool on) noexcept;

void set_slot_evict_hook(bool (*fn)(int device, const std::string& tenant)) noexcept;

// Settle-time shadow frees: called (with the arena lock held) at every point
// the arena genuinely returns a block's bytes to service — the deferred
// settle AND the immediate-free tail. The shadow Ledger frees its extent
// here, never at DataPtr death, so its contiguity is servable truth.
void set_settle_notify(void (*fn)(int device, std::uintptr_t base)) noexcept;

// Ledger-as-placer hint (MUST 2b): absolute base where the Ledger places
// `bytes` inside `window`, 0 = no answer. Called under the arena lock.
struct Span;
void set_place_hint(std::uintptr_t (*fn)(int device, std::size_t bytes,
                                         Span window, bool low)) noexcept;

// Span-shaped byte returns (slot reap, ring release): the shadow retires
// everything it holds inside the span the instant the arena returns it.
void set_settle_span(void (*fn)(int device, std::uintptr_t base,
                                std::size_t bytes)) noexcept;

// LANE-STREAM LISTER (vacate fence). Every stream a lane on `device` may
// still have kernels enqueued on — what the slot reap records its fence
// events against before a vacated span's granules become harvestable (see
// VmmSpace::idle_span's vacate-fence contract). Installed by main (the
// arena cannot look up at Gpus, by layering); unset = no fence, the
// standalone-tool shape. False: a stream could not be listed (host memory) -- the fence is degraded, never partial.
using LaneStreamLister = bool (*)(int device, std::vector<cudaStream_t>& out);
void set_lane_stream_lister(LaneStreamLister fn) noexcept;
// (E53) FILL STREAM SOURCE: the stream the committing thread's weight slot fill copies on (the fill stream of
// its lane, PinnedStagingRing::fill_stream), which commit_fill orders after the slot's prior users, and in `lane`
// the committing thread's own stream (ordered after them too: other writes into the slot -- a kernel's, an
// at::full -- run there; null is the legacy default stream, an unsplit card's lanes'). Null returned: the
// committing stream is no lane's (an external or graph stream) -- no fill stream, no vacate fence lists it: the
// commit is refused (the band path).
// Installed by main; unset = fills copy on the caller's stream, unfenced, as before (the standalone-tool shape).
// Throws when a lane's fill stream cannot be made: the commit is refused.
using FillStreamOf = cudaStream_t (*)(int device, cudaStream_t* lane);
void set_fill_stream_of(FillStreamOf fn) noexcept;

// P6 slot authority, first flip: when installed AND armed, plan_fill answers
// its pin question from this hook (the Ledger's owner-audited pin view, fed
// by the same residency propagation that feeds slot pins) instead of the
// slot's own pins_. derive-ab measured the two views identical; the flip
// makes the Ledger the AUTHORITY while the slot count remains as scoring
// shadow. Installed by cuda_allocator (layering: the arena cannot look up).
void set_slot_pin_authority(bool (*pinned)(int device,
                                           const std::string& tenant),
                            bool armed) noexcept;
// Second read transfer: OCCUPANCY. bytes(dev, tenant) > 0 answers what
// sl.occupied() answers today for the same tenant string, from the Ledger's
// tenant registry. Armed by the same flag family; scored the same way.
void set_slot_occupancy_authority(
    std::uint64_t (*bytes)(int device, const std::string& tenant),
    bool armed) noexcept;
[[nodiscard]] bool notify_slot_evicted(int device, const std::string& tenant) noexcept;

void          set_lane(std::uint32_t lane) noexcept;
std::uint32_t current_lane() noexcept;

// STAGE EPOCH — bumped once per stage boundary, by the runner's trace bracket.
//
// Anything that CACHES a device tensor across calls must compare this and
// rebuild when it moves. Lifetime::Transient is "reset to empty at the stage
// boundary", so a cached Transient tensor is still `defined()`, still on the
// right device and still holding the right cached VALUE after the boundary --
// while the bytes underneath have been handed to someone else. None of the
// usual validity checks can see that.
//
// This is what the fp8 frozen activation-scale cache was doing
// (x_scale_dev_lane_ in no_init_layers.hpp), and it is why that NaN needed
// peers: solo, nothing else claims the freed four bytes so the stale read still
// returns the right number, and only a co-tenant turns it into garbage.
void          bump_stage_epoch() noexcept;
std::uint64_t stage_epoch() noexcept;

// WHAT EACH LANE IS DOING, for failure reports only.
//
// The SDXL NaN is confirmed cross-lane (214 generations at one lane produced 0
// against ~41 predicted) yet peers-in-module is always 0, so no peer is inside
// the same forward(). The interference therefore comes from a lane doing
// something ELSE on the card — a load, an evict, another family's stage — and
// nothing currently records what that was at the moment of failure. Written
// once per stage boundary, read only when a forward comes back NaN.
void        set_lane_activity(int device, std::uint32_t lane, std::string what);
std::string lane_activity_snapshot(int device);

// ---------------------------------------------------------------------------
// Addresses
// ---------------------------------------------------------------------------

// The driver fence floor (WORKING_PLAN 2.2.b): driver-free below this is
// foreign starvation — the trim engine's trigger and the budget's third
// term. INI-declared ([defaults] fence_floor_mb) with this as the compiled
// default; sized to cover the largest measured single foreign burst (NVENC
// session open, cuDNN plan growth). Moved here from band_hint.hpp, which
// dies with the hint machinery.
inline constexpr std::size_t kDriverFenceFloor = 128ull << 20;

// Max-dims SDXL hires single-stage cost. OWNER RULE: a 12 GiB card MUST be able
// to place max-dimension hires jobs. Hoisted here from a function-local in
// cuda_allocator.cpp so the BOOT check and the RUNTIME check use one number
// instead of two copies that can drift.
//
// The boot check tests the carved budget. That is necessary and not sufficient:
// the dispatch-side reject gate compares against planner_discounted_ceiling(),
// which is span less the fence squeeze less the settle discount, so a card can
// clear this at carve and fall under it later. Measured maltose 2026-08-30:
// carve clears with 63-166 MiB of margin, and the live discounted ceilings sat
// at 10710-11360 against this floor -- real margin, but thin enough that a
// permanent reserve must not be allowed to eat it silently.
inline constexpr std::size_t kHiresFloor = 10276ull << 20;

// 512 B matches what the caching allocator guaranteed, so nothing that was
// happy before can become unhappy. Under-aligning is not free: at::_scaled_mm
// TORCH_CHECKs outright and SageAttention's cp.async.cg.shared.global faults.
// Measured cost: 0.0009% on a 2,516-tensor checkpoint.
inline constexpr std::size_t kAlign = 512;

// Slot bases align harder than allocations so a slot's internal layout is
// reproducible regardless of what was carved before it.
inline constexpr std::size_t kSlotAlign = 2u << 20;   // 2 MiB

constexpr std::size_t align_up(std::size_t n, std::size_t a = kAlign) noexcept {
    return (n + a - 1) & ~(a - 1);
}

// A half-open address range. Defined in vmm_space.hpp (FB_SPAN_DEFINED);
// the shape is unchanged from the banded design.

inline constexpr int kMaxDevices = 16;

// ---------------------------------------------------------------------------
// Arena — one device's address space. Carved in step 4; in shadow mode it is
// never carved, so owner() finds nothing and every free forwards to stock.
// ---------------------------------------------------------------------------

// THE BAND IS GONE (WORKING_PLAN.txt 2.11.a). Placement geometry inside a
// fixed carve was the mechanism behind every 2026-08-25 incident class; the
// VmmSpace member below replaces the whole family: bands, the LaneHeap, the
// elastic big-transient region, and the settle ladders. What follows is the
// one piece of the Band's surface that outlives it.

// What drain_lane reports at a stage boundary — wholesale reclaim of the
// lane's transient blocks plus the residual tripwire (>16 MiB left at a
// boundary is an upstream leak, not normal).
// Keyed by layout hash alone, deliberately. Family and subkind are labels;
// the hash IS the structural identity, and it is computed from the module the
// loader is about to fill, so nothing has to be plumbed down to reach it.
using LayoutKey = std::uint64_t;
using RingOwner = std::uint64_t;

struct DrainReport {
    std::size_t   residual_bytes  = 0;
    std::uint32_t residual_blocks = 0;
    std::size_t   published_bytes = 0;
    std::uint32_t published_blocks = 0;
    std::size_t   peak_bytes      = 0;
    bool           heap_reset = false;   // kept for report-shape compatibility
    std::uintptr_t span_base  = 0;
    std::size_t    span_bytes = 0;
    [[nodiscard]] bool clean() const noexcept { return residual_blocks == 0; }
};

// decision, which a bump cursor can never give you.
//
// Deliberately NOT tied to an engine or a component kind. The arena owns the
// whole VRAM space and does not care what is in it: a UNet, a DiT, a text
// encoder and a VAE are all "a module made of blocks", and any of them can be
// streamed when the card cannot hold it resident. That is the difference
// between an allocator that supports streaming and four engines that each
// implement it.
class RingSlot {
public:
    // P6 ring binding: the FIFO arithmetic is the host-proven RingModel —
    // the [ring-ab] twin that scored 3072/0 offset-for-offset against the
    // old inline cursor on real zimage streaming IS the cursor now. This
    // class keeps what a model can't own: the span, the key, the tenant.
    RingSlot() = default;
    RingSlot(RingOwner owner, LayoutKey key, Span span, std::uint32_t depth,
             std::size_t entry_bytes) noexcept
        : owner_(owner), key_(key), span_(span), model_(depth, entry_bytes) {}

    [[nodiscard]] RingOwner owner() const noexcept { return owner_; }
    [[nodiscard]] bool retiring() const noexcept { return retiring_; }
    void retire() noexcept { retiring_ = true; }
    [[nodiscard]] std::size_t storage_refs() const noexcept { return storage_refs_; }
    void release_storage() noexcept { if (storage_refs_ > 0) --storage_refs_; }
    void record_use(cudaStream_t stream) {
        for (const auto seen : streams_) if (seen == stream) return;
        streams_.push_back(stream);
    }
    [[nodiscard]] const std::vector<cudaStream_t>& streams() const noexcept { return streams_; }
    [[nodiscard]] LayoutKey     key()   const noexcept { return key_; }
    [[nodiscard]] Span          span()  const noexcept { return span_; }
    [[nodiscard]] std::uint32_t depth() const noexcept { return model_.depth(); }
    // WHO THESE BYTES BELONG TO -- the same tenant string a slot carries, so
    // ring memory can be attributed to a component instead of being an
    // anonymous standing reservation.
    //
    // This does NOT make a ring directly freeable by a reclaiming thread. The
    // entries hold the live weights of a module that stays cached between jobs,
    // so the only safe release is still the owner's (BlockPrefetcher's
    // destructor, when the component store drops the module). What the tenant
    // buys is ACCOUNTING: reclaim can see that evicting this component returns
    // its ring span too, so it stops after the right number of victims instead
    // of under-counting by gigabytes and taking more than it needed.
    [[nodiscard]] const std::string& tenant() const noexcept { return tenant_; }
    void set_tenant(std::string t) noexcept { tenant_ = std::move(t); }
    [[nodiscard]] std::size_t   entry_bytes() const noexcept {
        return model_.entry_bytes();
    }
    [[nodiscard]] std::size_t   capacity()    const noexcept { return span_.bytes; }
    [[nodiscard]] bool          owns(std::uintptr_t p) const noexcept {
        return span_.contains(p);
    }

    // Begin filling the entry for `block_index`. Resets that entry's cursor so
    // the walk reproduces the same offsets it used last cycle.
    void begin_block(std::uint64_t block_index) noexcept {
        model_.begin_block(block_index);
    }
    void end_block() noexcept { model_.end_block(); }
    [[nodiscard]] bool filling() const noexcept { return model_.filling(); }

    // Hand out the next region inside the ACTIVE entry. Returns nullopt when the
    // block does not fit its entry, which is a sizing error rather than an
    // out-of-memory: the caller falls back to a band and the report says the
    // entry was undersized.
    [[nodiscard]] std::optional<Span> bump(std::size_t bytes) noexcept {
        const auto off = model_.bump(bytes);
        if (!off) return std::nullopt;
        ++storage_refs_;
        return Span{span_.base + *off, align_up(bytes)};
    }

private:
    RingOwner                owner_ = 0;
    LayoutKey                key_ = 0;
    Span                     span_{};
    foxburrow::RingModel     model_{0, 0};
    std::string              tenant_;
    std::size_t              storage_refs_ = 0;
    bool                     retiring_ = false;
    std::vector<cudaStream_t> streams_;
};

class WeightSlot {
public:
    // Which band this slot's span was carved from, so reaping the slot can put
    // the span back where it came from. Without this a reaped slot's bytes are
    // simply lost: the arena would know the region is unused and still be
    // unable to say which free list may hand it out again.
    enum class Home : std::uint8_t { Weights, Middle };

    WeightSlot() noexcept : gen_(next_gen()) {}
    WeightSlot(LayoutKey key, Span span, Home home) noexcept
        : key_(key), span_(span), gen_(next_gen()), home_(home) {}

    [[nodiscard]] Home        home() const noexcept { return home_; }
    [[nodiscard]] LayoutKey   key() const noexcept { return key_; }
    [[nodiscard]] Span        span() const noexcept { return span_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return span_.bytes; }
    [[nodiscard]] std::size_t used() const noexcept { return bump_; }
    [[nodiscard]] bool        occupied() const noexcept { return !tenant_.empty(); }
    [[nodiscard]] const std::string& tenant() const noexcept { return tenant_; }
    [[nodiscard]] std::uint32_t pins() const noexcept { return pins_; }

    // OCCUPANCY GENERATION. Bumped every time this slot's BYTES stop meaning
    // what they meant -- a fill, a release, a rename.
    //
    // Instrumentation with teeth: a forward that captures this when it pins and
    // re-reads it when it unpins can PROVE whether the weights it was reading
    // were replaced underneath it. Without it "the slot was refilled mid-forward"
    // is a story told by correlating timestamps, and tonight that correlation
    // came up empty while the output was still nan -- which is exactly the case
    // where a guess is worth nothing and a counter is worth everything.
    [[nodiscard]] std::uint64_t generation() const noexcept { return gen_; }
    // (bump_generation() is deleted, r5 ID-4: it had no callers and its bare
    // ++gen_ would re-open the ABA the global next_gen() closes.)

    // Hand out the next region. Same call order => same offsets, every time.
    [[nodiscard]] std::optional<Span> bump(std::size_t bytes) noexcept;

    // Begin filling with `tenant`. Resets the cursor so the walk reproduces the
    // previous layout exactly. Returns true if this is a REFILL (the slot
    // already held a different tenant of the same layout), which is the case
    // that costs no allocation at all.
    bool begin_fill(std::string tenant) noexcept;

    // TWO KINDS OF PIN, and the difference is the difference between "not right
    // now" and "never".
    //
    // A STAGE pin is held for the duration of one forward and released when it
    // ends. A POLICY pin comes from configuration -- keep this tagger resident --
    // and nothing releases it. Both forbid displacing the slot at this instant,
    // so both count for reclaim and refill. Only the policy pin is permanent, so
    // only it may be subtracted from the admission CEILING: charging a peer
    // lane's stage pin against "could this card ever run the job" answers never
    // for something that becomes true the moment that stage finishes.
    void  pin(bool policy = false) noexcept {
        ++pins_;
        // First pin after a fill CLOSES the load->pin window: the consumer has
        // taken ownership, so the slot is now protected by the pin count and
        // no longer needs the freshly-committed refill guard.
        fresh_unpinned_ = false;
        if (policy) ++policy_pins_;
    }
    void  unpin(bool policy = false) noexcept {
        if (pins_ > 0) --pins_;
        if (policy && policy_pins_ > 0) --policy_pins_;
    }
    [[nodiscard]] std::uint32_t policy_pins() const noexcept { return policy_pins_; }
    // A slot freshly named by begin_fill whose consumer has NOT yet taken its
    // first pin. The ledger pin view still reads UNPINNED here (the pin lands a
    // few instructions later up in the load caller), so plan_fill would happily
    // refill it — renaming the slot and overwriting the just-loaded bytes the
    // consumer is about to hand to a stage. That is the load->pin aliasing that
    // produced NaN latents/contexts under concurrent same-layout loads
    // (parallel-4). plan_fill treats a fresh_unpinned occupant as non-evictable.
    [[nodiscard]] bool fresh_unpinned() const noexcept { return fresh_unpinned_; }
    // Reap survival: a VACANT slot keeps its VA span and mapped granules but
    // holds no tenant and no granule refs — a same-layout refill reclaims it
    // with ZERO driver calls (the churn multiplier's cure); real cross-layout
    // pressure can still harvest its idle granules, detected at reclaim.
    [[nodiscard]] bool vacant() const noexcept { return vacant_; }
    void set_vacant(bool v) noexcept { vacant_ = v; }

    // LRU ORDER. A monotonic stamp from the arena's own counter, bumped every
    // time this slot is filled or pinned. Needed because there can now be
    // SEVERAL slots of one layout: with a single slot the victim was whoever
    // occupied it and no ordering was required, which is exactly why a card
    // evicted the model it had used one step ago and kept models idle for five
    // minutes (measured 2026-08-20: 1 of 11 evictions picked the LRU).
    // A wall clock is deliberately avoided — this only ever needs an ORDER.
    [[nodiscard]] std::uint64_t last_use() const noexcept { return last_use_; }
    void touch(std::uint64_t stamp) noexcept { last_use_ = stamp; }
    // Re-label the occupant WITHOUT touching the bytes or the cursor. Used when
    // a fill is mutated in place into something else -- see Arena::rename_tenant.
    void  rename(std::string tenant) noexcept { tenant_ = std::move(tenant); gen_ = next_gen(); }
    // Generation stamps are GLOBALLY monotonic (r4 P-3): a per-slot ++
    // restarts from that slot's own history, so a recarve that rebuilds the
    // slot vector could mint a fresh slot at an old base whose counter
    // walks back through a captured ident's value (ABA). One process-wide
    // counter makes every stamp unique for the life of the process.
    static std::uint64_t next_gen() noexcept;
    bool  release() noexcept;          // drop the tenant; refuses while pinned
    // Who held this slot LAST (captured by release()). The reap runs after
    // release has cleared tenant_, and the vacate fence's [unmap-audit] line
    // wants a name — this is the only place one survives to.
    [[nodiscard]] const std::string& last_tenant() const noexcept {
        return last_tenant_;
    }
    [[nodiscard]] bool owns(std::uintptr_t p) const noexcept { return span_.contains(p); }

private:
    LayoutKey     key_  = 0;
    Span          span_{};
    std::size_t   bump_ = 0;
    std::string   tenant_;
    std::string   last_tenant_;
    std::uint32_t pins_ = 0;
    std::uint32_t policy_pins_ = 0;
    std::uint64_t gen_  = 0;
    bool          fresh_unpinned_ = false;
    bool          vacant_ = false;
    std::uint64_t last_use_ = 0;
    Home          home_ = Home::Weights;
};

// What a weight load reports back, for the acceptance criteria in §6.
struct FillReport {
    bool          refill        = false;  // same layout, different tenant
    bool          same_tenant   = false;  // literally already resident
    LayoutKey     key           = 0;
    std::size_t   slot_bytes    = 0;
    std::uintptr_t base         = 0;
    std::string   evicted;                // tenant displaced, if any
};

class Arena {
public:
    // ARENA-TRUTH transient map for the OOM inventory: the middle band's
    // live/free block layout PLUS the per-lane heap's live transient blocks —
    // i.e. the activation intermediates the shadow-based dump never shows.
    [[nodiscard]] std::vector<std::string> transient_map_lines() const;

    // ── The whole VRAM layout, structured ───────────────────────────────
    //
    // /api/v1/vram answers "which models are resident", which is a residency
    // question, not a memory-layout one. Every hard diagnosis this month needed
    // the layout instead: the weights band being smaller than one CLIP-G, a
    // 577 MiB ask evicting a 1326 MiB slot because the middle had no run left,
    // slots carved at a bf16 size for fp8 tenants. All of it was reconstructed
    // from log archaeology because nothing could be asked directly.
    //
    // Bands are the arena's fixed regions; `virgin` is the untouched gap
    // between a band's two bump frontiers, and `largest_free` is the biggest
    // single run it can still serve — the number that actually decides whether
    // an allocation succeeds, which `free` alone never tells you.
    struct BandView {
        std::string   name;
        std::uintptr_t base   = 0;
        std::size_t   capacity = 0;
        std::size_t   live     = 0;
        std::size_t   peak     = 0;
        std::size_t   virgin   = 0;   // bump_hi - bump_lo
        std::size_t   largest_free = 0;
        std::size_t   low_reserve  = 0;   // soft class line, 0 = none
        // Address-ordered LIVE/FREE runs, coalesced. The difference between
        // "3322 MiB free" and "largest run 25 MiB" is only legible here: one
        // says the band has room, the other says nothing can use it, and only
        // the block layout says WHY.
        std::vector<std::string> blocks;
    };
    struct SlotView {
        LayoutKey     key   = 0;
        std::uintptr_t base = 0;
        std::size_t   capacity = 0;
        std::size_t   used     = 0;
        std::string   tenant;             // empty = free slot holding its span
        std::uint32_t pins = 0;
        bool          from_weights_band = false;
        // The stamp the eviction policy actually orders on. Exposed so a test
        // can score LRU the way the arena decides it -- PER LAYOUT -- instead
        // of at model level, where evicting the coldest clip_g while a colder
        // clip_l survives reads as a miss and is not one.
        std::uint64_t last_use = 0;
    };
    struct LayoutView {
        int         device = 0;
        Span        arena{};
        std::size_t admissible = 0;
        std::size_t max_contiguous = 0;
        std::size_t pending_free = 0;   // parked behind CUDA events
        std::size_t poisoned = 0;
        std::vector<BandView> bands;    // weights, middle, lanes, ws, job, pool
        std::vector<SlotView> slots;
        std::size_t rings = 0;
        std::size_t ring_bytes = 0;
    };
    [[nodiscard]] LayoutView layout_view() const;

    Arena() = default;
    Arena(const Arena&)            = delete;
    Arena& operator=(const Arena&) = delete;

    [[nodiscard]] bool carved() const noexcept {
        return carved_.load(std::memory_order_acquire);
    }
    [[nodiscard]] int  device() const noexcept { return device_; }
    // span().bytes is the PHYSICAL budget B (WORKING_PLAN section 4) — a
    // per-card boot constant, NEVER the VA reservation. span().base is the
    // first VA chunk's base, for display only; address-containment questions
    // go through owns_address()/the ArenaTable, because the reservation can
    // be several disjoint chunks.
    [[nodiscard]] Span span() const noexcept { return span_; }
    // The VA reservation windows, for ArenaTable::freeze's address routing.
    [[nodiscard]] std::vector<Span> va_windows() const;
    [[nodiscard]] bool owns_address(std::uintptr_t p) const noexcept {
        return space_.owns(p);
    }

    void bind_device(int d) noexcept { device_ = d; }

    struct CarveRequest {
        std::size_t   capacity     = 0;   // driver bytes to take
        std::uint32_t lanes        = 1;
        std::size_t   lane_band    = 0;   // per-lane transient reserve
        std::size_t   job_band     = 0;
        std::size_t   pool_reserve = 0;
        std::size_t   workspace    = 0;
        // Explicit weights-band size. 0 = auto (a fraction of the remainder).
        // Set large on a VIDEO card so the ~12-15 GiB DiT gets its OWN
        // contiguous band instead of sharing the middle, where the text
        // encoder's load/evict churn + workspaces fragment away the contiguous
        // run its slot needs (run240: video starved, DiT scattered to 928
        // chunks). Image UNets fit the big band fine, so image is not starved.
        std::size_t   weights_band = 0;
        // capacity == 0 means "size this card from its OWN free memory, less
        // auto_reserve". The band sizes above stay fleet-wide -- they are sized
        // for a typical stage, which is not a per-card notion -- but the arena
        // itself must not be, or a 32 GiB card in a box with a 12 GiB one gets
        // a 12 GiB arena and strands the rest.
        std::size_t   auto_reserve = 0;
            // Per-card lane count (cuda index -> parallel_stages). `lanes` above is
        // the fleet MAX because the request is shared; a 1-lane image card
        // carved with the 5090's four lane bands wastes ~1.3 GiB it needs for
        // its SDXL set (measured: the 5070's UNet evicted for a 577 MiB VAE
        // tile with 3 x 437 MiB of lane band sitting empty).
        std::unordered_map<int, std::uint32_t> lanes_by_device;
        // Devices with a PINNED tagger. Their pool band must hold the
        // tagger's retained MemPool (Pool NEVER spills to the middle — an
        // undersized band silently sends the pool to STOCK, i.e. back
        // outside the arena) and their weights band must hold the tagger's
        // weights. Filled by main from the dispatcher's workers.
        std::set<int> tagger_devices;
        // Devices whose op policy permits the SDXL hires stage. The hires-floor
        // verdict judges only these: a card that may never run hires (a
        // tag/upscale-only burrow) has no floor to fall under. nullopt: every
        // carved card is judged.
        std::optional<std::set<int>> hires_devices;
        // Middle soft class regions (big/medium transient split, the video
        // tuning). Previously keyed off weights_band != 0 as a video-card
        // proxy; explicit now, so a tagger card can pin its weights band
        // without inheriting the video middle layout.
        bool middle_class_regions = false;
    };
    struct CarveReport {
        bool        ok = false;
        std::string error;
        Span        arena{};
        std::size_t transient_bytes = 0;
        std::size_t job_bytes       = 0;
        std::size_t pool_bytes      = 0;
        std::size_t workspace_bytes = 0;
        std::size_t middle_bytes    = 0;
    };
    CarveReport carve(const CarveRequest& req, Span driver_span);

    // RE-CARVE A LIVE ARENA over the same driver span.
    //
    // The band split is a decision about a WORKING SET, and on a small card the
    // right split is not a property of the hardware. H3 alone can present three
    // different text encoders (49120 / 25884 / 14960 MiB on disk, streaming to
    // ~5409 / ~4015 / ~2663 MiB resident) in any combination with two DiT
    // builds, and the bot may pick any of them per job. A layout carved once at
    // startup is therefore wrong for most of them: too small a weights band and
    // the encoder cannot land (measured: `need=2663 MiB` reserved, then an
    // allocator OOM with 299 MiB free); too large and it steals the middle the
    // sampling activation needs, which is what sets the clip length.
    //
    // Only legal on an IDLE arena -- every band live()==0, no slots, nothing
    // pending -- which the caller arranges by draining. Refuses otherwise
    // rather than moving memory out from under a live tensor; `idle()` lets the
    // caller ask first.
    CarveReport recarve(const CarveRequest& req);

    // Every band empty, no slots held, no deferred frees outstanding: the
    // precondition for recarve().
    [[nodiscard]] bool idle() const noexcept;

    // The request this arena was last carved with. A re-carve varies ONE term
    // (usually the weights band) and must leave the rest exactly as the card
    // was set up -- lane count, tagger pinning, workspace sizing -- so the
    // caller starts from this rather than reconstructing it and getting a
    // detail wrong.
    [[nodiscard]] CarveRequest last_request() const noexcept;

    // Placement is a BIAS, not a fence: try the preferred band, then the
    // middle, then any other band with room. Refusing a request that fits
    // somewhere is the behaviour this design exists to delete.
    // Typed result (WORKING_PLAN 2.5.e): the shim converts commit_oom — after
    // its eviction ladder — into a genuine c10::OutOfMemoryError carrying the
    // exact text "CUDA out of memory"; poisoned drives the offline path and
    // never the retry ladder; va_exhausted fails loudly with the alarm state.
    struct AllocOut {
        VmmSpace::Fail      fail = VmmSpace::Fail::refused;
        VmmSpace::Reason    reason = VmmSpace::Reason::none;   // which terminal
        std::optional<Span> span;   // set iff fail == ok
        std::exception_ptr error;   // host metadata failure, rethrown by binding
    };
    using PoolId = std::pair<std::uint64_t, std::uint64_t>;
    [[nodiscard]] AllocOut allocate(std::size_t bytes, Lifetime lt,
                                    std::uint32_t lane, PoolId pool = {},
                                    cudaStream_t stream = nullptr) noexcept;
    bool                   deallocate(std::uintptr_t base) noexcept;
    [[nodiscard]] std::optional<Span> allocation_span(std::uintptr_t p) const noexcept {
        return space_.allocation_span(p);
    }
    bool create_pool(PoolId id);
    bool release_pool(PoolId id) noexcept;
    [[nodiscard]] int pool_use_count(PoolId id) const noexcept;
    // How many blocks a private pool holds (live or cached). A pool that held
    // the same number before and after some work did not grow for it.
    [[nodiscard]] std::size_t pool_block_count(PoolId id) const noexcept;
    // Diagnostic: the blocks a private pool holds right now (live and cached, or live only), each at the bytes it
    // was carved for (PoolBlock::carved, the plan's measure; a lent span may be larger -- never summed as physical
    // bytes). Empty for a pool the arena does not hold.
    [[nodiscard]] std::vector<std::size_t> pool_block_sizes(PoolId id, bool live_only = false) const;
    // Diagnostic (E40): the next growth of a block of each of `sizes` (aligned as the pool carves them) in pool
    // `id` is logged with its stack and the pool's blocks that could have served it, once per size -- exact sizes,
    // so a pool that grows thousands of blocks logs only the few asked for. False for a pool the arena does not hold.
    // Each entry is (bytes, to pass): the growths of that size to let pass first -- the caller's count of the
    // plan's growths of it still to come, so the traced growth is the first past the plan's (0: its next growth).
    // Read as the first extra only while the real growths of that size come in the plan's order; a growth attempt
    // the arena refuses gives its count back (Arena::allocate's TracedCountBack), so the count is the pool's
    // growths.
    bool trace_pool_growth(PoolId id, const std::vector<std::pair<std::size_t, std::size_t>>& sizes);
    // What pool `id`'s trace has not said yet (TracedPoolGrowth, above the class).
    [[nodiscard]] TracedPoolGrowth traced_pool_growth(PoolId id) const;
    // How many private pools the arena holds (in use, or finished and not
    // yet retired). It stays near the number of stages running: one that
    // climbs with uptime is pools that are never erased, and every pool free
    // walks them all ([alloc-pools] logs it once a minute).
    [[nodiscard]] std::size_t pool_count() const noexcept;
    // Diagnostic: the blocks an execution owner's workspace pool holds right now (live and cached), each at its
    // carved bytes (as pool_block_sizes). Empty when the owner has no pool.
    [[nodiscard]] std::vector<std::size_t> execution_pool_block_sizes(const std::string& owner,
                                                                      bool live_only = false) const;
    // Diagnostic: of those, the blocks that are neither live nor yet reusable -- released by their tensor, waiting
    // on a stream to finish -- at their carved bytes.
    [[nodiscard]] std::vector<std::size_t> execution_pool_waiting_sizes(const std::string& owner) const;
    bool configure_pool(PoolId id, std::optional<bool> use_on_oom,
                        bool no_split = false) noexcept;
    void empty_pool_cache(PoolId id = {}) noexcept;
    void record_pool_use(PoolId id, cudaStream_t stream);
    void retain_pool_resource(PoolId id, std::shared_ptr<void> resource);
    std::size_t publish_pool_resource(PoolId id, const std::vector<std::uintptr_t>& io,
                                      const std::string& resource);
    void retain_allocation_resource(std::uintptr_t base, std::shared_ptr<void> resource);
    [[nodiscard]] bool check_pool_live(PoolId id,
                                      const std::set<std::uintptr_t>& expected) const noexcept;

    // STREAM-ORDERED REUSE. Without this the arena is only correct for
    // single-stream work.
    //
    // A block allocated on one stream and then used by another -- an async H2D
    // on a copy stream, which is exactly what block streaming does -- must not
    // be handed to the next allocation the instant it is freed. The freeing
    // thread only knows the CPU is done with it; the copy stream may still be
    // reading or writing it. Reuse it and the next tensor is written over an
    // in-flight transfer.
    //
    // That is not theoretical: Z-Image streams its DiT blocks H2D on a separate
    // stream, and with immediate reuse its sampler produced an all-NaN latent
    // and a black frame at HTTP 200. The same model renders correctly with
    // fb_allocator=off, because stock's allocator implements exactly this.
    //
    // record_use marks a block as touched by a stream; deallocate then defers it
    // behind a CUDA event per recorded stream, and allocate reclaims deferred
    // blocks once their events retire.
    void record_use(std::uintptr_t base, cudaStream_t stream) noexcept;

    // Deferred blocks whose events have not yet retired, and their bytes. For
    // the occupancy line: memory that is free in intent but not yet reusable
    // looks exactly like a leak otherwise.
    [[nodiscard]] std::size_t pending_free_bytes() const noexcept;

    // Bytes released behind still-armed vacate/ring fences (slot vacates and
    // ring releases gate their granules behind lane-stream events — 892754e).
    // Harvest-invisible until the events fire, which is typically
    // milliseconds; the reserve path's torch gate reads this to tell a
    // TRANSIENT shortfall (settle and re-measure) from a permanent one
    // (torch). Sum of the armed SlotFence spans, under mu_.
    [[nodiscard]] std::size_t fenced_slot_bytes() const noexcept;

    // DURABLE-BAND TRAFFIC THAT IS NOT A RESIDENT. Count and bytes of
    // allocations that routed to the durable band (Weights/Ring/Pool) and fell
    // through to the SPACE — no ring entry, no slot bump — i.e. they were
    // about to become ordinary spans inside the weight neighbourhood. Counted
    // at the fall-through, BEFORE the space answers, so a refused ask counts
    // too: a census-only overcount bounded by the refusal rate. CUMULATIVE,
    // like every other census term; delta two [alloc-outcomes] lines for a
    // rate.
    //
    // WHY THIS EXISTS. band_for() classifies on the allocation's Lifetime tag,
    // and Lifetime is set by LifetimeScope, so any site may put anything in the
    // durable band by opening a scope. Two do it on the VIDEO path for
    // deliberately non-durable objects, and both predate the fence:
    //
    //   include/foxburrow/fbcache.hpp  — the FBCache residual history clones
    //     each computed residual under LifetimeScope(Weights). Per STEP,
    //     rotating depth 3; 4*S*H*E bytes, which at H3's 13044 tokens / 5376
    //     hidden / 2 B is ~535 MiB allocated and freed every computed step.
    //   src/minimax_h3_pipeline.cpp    — the sampling setup scope (pack
    //     position ids, rope tables "~1.1 GiB at 44k tokens", refined text
    //     states, initial latents). Per JOB, freed at job end.
    //
    // Both chose Weights as a PLACEMENT BIAS, against a measured incident (the
    // 04:02 refusal map, 10.3 GiB of middle shredded into <2.9 GiB runs), at a
    // time when the tag moved an allocation to a band's low edge and nothing
    // more. The fence turned that bias into tenancy: they now churn inside the
    // band the weight carve draws from, which is the fragmentation this design
    // exists to remove, and xband cannot see it because it never crosses.
    //
    // RETAGGING THEM IS A BEHAVIOUR CHANGE ON THE VIDEO PATH and needs its own
    // measurement — the incident their comments cite is real, and the H3 job
    // that reproduces it runs on exactly one host. This counter is what makes
    // the decision measurable instead of argued: it says how much per-step and
    // per-job churn the durable band is actually absorbing, per device, in the
    // one census line an operator watches.
    [[nodiscard]] std::pair<std::uint64_t, std::uint64_t>
    durable_unslotted() const noexcept {
        return {durable_unslotted_.load(std::memory_order_relaxed),
                durable_unslotted_bytes_.load(std::memory_order_relaxed)};
    }
    // D52 quarantine: bytes withheld from reuse because their deferred-free
    // event errored (poisoned context). Nonzero = this device is dying.
    [[nodiscard]] std::size_t poisoned_bytes() const noexcept;
    // A failed producer synchronization has no reusable completion proof.
    // This state has no invented byte charge; its owners retain their pins.
    void mark_completion_failed() noexcept {
        completion_failed_.store(true, std::memory_order_release);
    }
    [[nodiscard]] bool completion_failed() const noexcept {
        return completion_failed_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool failed_completion() const noexcept {
        return completion_failed() || poisoned_bytes() != 0;
    }

    // TEST HOOK ([defaults] fb_simulate_poison_device): fakes the D52 signal
    // so the poison→offline→abandon path can be exercised on healthy
    // hardware. No block is actually withheld — only the counter moves.
    void debug_poison(std::size_t bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        poisoned_bytes_ += bytes;
    }
    // abandon_device steps 4–6 (docs/redesign/ABANDON_DEVICE_QUIESCE.md), the
    // Arena's state-only slice: discard every pending event WITHOUT querying
    // it (query can hang or lie on a poisoned context; handles are dropped,
    // not destroyed or pooled — context teardown reclaims them), forget the
    // pending flow, and mark the arena abandoned so allocate() refuses and
    // deallocate() answers handled-dead. Freeing the driver span is the
    // OWNER's step (FbCudaAllocator::abandon_device), after this. Returns the
    // driver span the owner may now free ({} = not carved / already
    // abandoned). Idempotent; caller quiesces lanes FIRST.
    Span abandon() noexcept;
    [[nodiscard]] bool abandoned() const noexcept {
        return abandoned_.load(std::memory_order_acquire);
    }
    // preferred_band_span / owning_band_span are DELETED with the shadow
    // ledger's placement A/B (WORKING_PLAN 2.11.b): there are no bands to
    // compare placements against.
    // Ring absorption's observability gate: {count, total bytes} of the
    // block-streaming ring entries — the last slot-shaped machinery the
    // Ledger doesn't own. Read by [alloc-outcomes].
    [[nodiscard]] std::pair<std::size_t, std::size_t>
    ring_summary() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        std::size_t n = 0, b = 0;
        for (const auto& r : rings_) { ++n; b += r.capacity(); }
        return {n, b};
    }

    // How often the stream machinery actually engaged. Counters, not opinions:
    // the deferral was assumed to be covering the streamed families for three
    // rounds of debugging while the real reach was never measured.
    struct StreamStats {
        std::uint64_t attempted = 0;  // record_use calls that arrived at all
        std::uint64_t recorded = 0;   // record_use calls that stuck
        std::uint64_t deferred = 0;   // frees parked behind an event
        std::uint64_t immediate = 0;  // frees returned to a band at once
    };
    [[nodiscard]] StreamStats stream_stats() const noexcept;

    // Classify storage handed to downstream consumers; retain its full charge.
    // The marker dies with the allocation and is cleared on pool reuse.
    void publish_stage_output(std::uintptr_t storage_base) noexcept;
    DrainReport drain_lane(std::uint32_t lane) noexcept;

    // {live, peak} transient bytes for a lane since its last drain — the
    // stage-watermark feed. TRANSIENTS ONLY, which is the fix for the
    // contaminated ws profiles (the shadow's lane watermark attributed
    // whole-model weight mints to whichever lane's thread loaded them;
    // measured: sdxl "live" p95 24.8 GiB on a 32 GiB card). Weights never
    // enter the lane index, so peak - live is a real workspace number.
    //
    // LOGICAL, not settle-time (ws contamination, second head): a freed
    // transient used to stay in the settle-time counter until its stream
    // events retired, so the peak measured allocation TURNOVER under settle
    // latency — an SDXL denoise loop read as an 18 GiB "workspace" on a
    // card whose true concurrent demand was ~2 GiB, the admission gate
    // charged that p95 per distinct model, every card looked full, and
    // mid-job stages hopped to cold cards reloading everything. The
    // watermark reads the logical counters (decremented the moment the
    // free is ISSUED); settle latency is already charged at admission by
    // the ceiling's pending-free discount — charging it here too was a
    // double count.
    [[nodiscard]] std::pair<std::size_t, std::size_t>
    lane_watermark(std::uint32_t lane) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (lane >= kMaxLanes) return {0, 0};
        return {lane_logical_bytes_[lane], lane_peak_[lane]};
    }

    [[nodiscard]] std::size_t free_middle() const noexcept;
    [[nodiscard]] std::size_t weights_live() const noexcept;

    // What a NEW allocation can actually reach, which is not the same as total
    // free space. A weight request tries the weight band then the middle; it
    // never touches a lane/job/pool band. Reporting total headroom to the
    // admission gate over-admits by exactly those bands and puts the OOM back.
    [[nodiscard]] std::size_t admissible_bytes() const noexcept;
    // For eviction stop conditions only: includes backing awaiting fences.
    [[nodiscard]] std::size_t admissible_after_fences() const noexcept;

    // THE BIGGEST SINGLE BLOCK a request can still be given.
    //
    // admissible_bytes() is a SUM -- middle free plus weight-side free -- and is
    // the right number for "how much work can this card take". It is the WRONG
    // number for sizing one allocation, twice over: a request lands in one band,
    // not both, and within a band the free bytes are a scattered list.
    //
    // A MAX across the two reachable bands, not a sum, for the same reason.
    //
    // This is what a tile chooser, a batch sizer, or anything else picking the
    // shape of a single buffer has to ask. Sizing against the sum is how the
    // VAE decode came to pick a 1153 MiB tile against 1400 MiB of free-but-
    // shattered middle and then fail the allocation 32 times in a second.
    [[nodiscard]] std::size_t max_contiguous_bytes() const noexcept;

    // THE BAND A LIFETIME IS SERVED FROM. One definition: Arena::allocate routes
    // with it, and max_contiguous_bytes(Lifetime) reports with it, so a
    // diagnostic can never describe the other band's contiguity.
    [[nodiscard]] static constexpr VmmSpace::Band band_for(Lifetime lt) noexcept {
        return (lt == Lifetime::Weights || lt == Lifetime::Ring ||
                lt == Lifetime::Pool)
                   ? VmmSpace::Band::durable
                   : VmmSpace::Band::workspace;
    }

    // max_contiguous_bytes() for the band `lt` will actually land in. The no-arg
    // form is hard-wired to the WORKSPACE band because every tile and batch
    // sizer that calls it is sizing a transient — correct for them, and wrong
    // for a refusal message about a Weights allocation, which is the one line an
    // operator greps after an OOM. A diagnostic that disagrees with the gate it
    // describes sends the next reader hunting the wrong bug.
    [[nodiscard]] std::size_t max_contiguous_bytes(Lifetime lt) const noexcept;

    // WHAT THIS CARD CAN SEAT WITHOUT DISTURBING A RUNNING STAGE.
    //
    // Free bytes, plus everything resident that no live stage is reading. It is
    // the admission question, and it is none of the other three:
    //
    //   admissible_bytes()  free RIGHT NOW -- too strict. On a single-lane card
    //                       the previous job's model is always resident, so
    //                       gating on this defers every job forever. Evicting it
    //                       is correct and free; that card should fly.
    //   max_admissible()    the ceiling with only POLICY pins subtracted -- too
    //                       loose for admission. It answers "could this card ever
    //                       run this", and says yes while four peers are mid-
    //                       forward on the memory.
    //   would_need()        a deficit, capped at what reclaim can reach. Says how
    //                       far short, not whether the shortfall is somebody's
    //                       live working set.
    //
    // The distinction that matters is between evicting the LAST job's model
    // (correct, cheap, what a one-lane card does every time) and evicting a
    // CONCURRENT peer's (thrash, and on an oversubscribed card, failure). Stage
    // pins mark the second: a pin means a live forward is reading those bytes.
    //
    // seatable_bytes() itself is DELETED as a public query (WORKING_PLAN
    // section 4): its only caller was the disabled admission gate at
    // scheduler_driver.cpp 390-415. The DISCIPLINE it encoded survives as the
    // internal admitted-working-set debit ledger (plan 2.7.b).

    // ---- feasibility -----------------------------------------------------
    //
    // "Could this EVER fit here, after giving up everything giveable?"
    //
    // This is a different question from admissible_bytes(), and confusing the
    // two is how a job gets accepted onto a card it can never run on: the
    // scheduler sees a card that is merely BUSY, places the job, and the
    // failure surfaces halfway through as an OOM with the work already half
    // done and the user already charged.
    //
    // A card that cannot host a job even with the card emptied must reject it
    // STRUCTURALLY, at placement, so it reroutes to one that can. A card that
    // is simply full right now must accept it and evict.
    struct Feasibility {
        bool        fits_now         = false;  // without giving anything up
        bool        fits_ever        = false;  // after evicting all we may
        std::size_t available_now    = 0;
        std::size_t ceiling          = 0;      // free + everything reclaimable
        std::size_t immovable_bytes  = 0;      // ALL pinned slot bytes (stage + policy)
        std::size_t stage_pinned_bytes = 0;    // pinned by a live stage ONLY —
                                               // the structural-refusal term
                                               // (policy pins are already
                                               // subtracted inside ceiling;
                                               // using immovable there
                                               // double-subtracted them,
                                               // audit C6)
        std::size_t capacity         = 0;
    };
    [[nodiscard]] Feasibility can_fit(std::size_t bytes) const;

    // The stable per-card budget B (WORKING_PLAN section 4). Under the unified
    // space there is no separate activation region: weights and activations
    // draw from the same physical budget, so the resident-or-stream decision
    // tests activation <= a fraction of (B - its own weight bytes) at the one
    // live caller (module_load.hpp), making the decision deterministic again.
    [[nodiscard]] std::size_t scratch_capacity() const noexcept;
    // weights_capacity() is DELETED (section 4): its only caller was dead code.

    // The ceiling on its own: every byte we could hand out if we gave up
    // everything not currently pinned by a running stage.
    [[nodiscard]] std::size_t max_admissible_bytes() const noexcept;
    // What a STANDING execution reservation holds beside its policy-pinned
    // residents: a card's tagger keeps one tag job's working memory reserved
    // for the life of the process (Gpu, "THE CARD'S TAGGER"). The ledger
    // counts the reservation itself in every projection; this is for the
    // CEILING figures (max_admissible_bytes, can_fit), which ask what the
    // card could give once idle and would otherwise count memory that no
    // idleness ever returns. Immovable, exactly like a policy pin. 0 when no
    // such reservation is held.
    void set_standing_reservation(std::size_t bytes) noexcept {
        standing_reservation_.store(bytes, std::memory_order_release);
    }
    // The sealed physical budget the ledger admits against: one atomic read.
    // (space_stats().budget is the same number, got by walking every granule
    // under the space's mutex: never for a figure that placement asks of
    // every card on every pass.)
    [[nodiscard]] std::size_t budget_bytes() const noexcept { return space_.budget(); }
    [[nodiscard]] std::size_t standing_reservation() const noexcept {
        return standing_reservation_.load(std::memory_order_acquire);
    }

    // --- weight slots -----------------------------------------------------
    //
    // begin_fill picks (or carves) the slot for `key`, evicting the previous
    // tenant of that same slot if there is one -- which is the ONLY eviction
    // decision fixed slots leave to make. There is no search and no scoring:
    // the victim is the occupant.
    // PLAN then COMMIT, and the split is load-bearing.
    //
    // A refill overwrites the slot's bytes. If the displaced tenant's module is
    // still alive its tensors point into those bytes, so overwriting first and
    // evicting afterwards corrupts them -- and the corruption is deterministic,
    // which means it hashes identically and an md5 check waves it through. A
    // fully black render is what that looks like.
    //
    // plan_fill mutates NOTHING. It names who must go. The caller evicts for
    // real -- dropping the module, releasing the tensors -- and only then calls
    // commit_fill, which resets the cursor so the walk reproduces the layout.
    struct FillPlan {
        int         slot     = -1;
        bool        refill   = false;
        bool        resident = false;   // this exact tenant already occupies it
        std::string must_evict;
        std::size_t slot_bytes = 0;
        std::uintptr_t base    = 0;
        LayoutKey   key        = 0;
        std::uint64_t generation = 0;
        // (E48) this plan funded its slot -- carved it, recarved it from vacancies, or reclaimed a vacancy -- so no
        // kernel has read its bytes since: a refused commit may vacate it unfenced (release_unfilled_plan)
        bool        claimed    = false;
    };
    [[nodiscard]] std::optional<FillPlan> plan_fill(LayoutKey key,
                                                    std::size_t bytes,
                                                    const std::string& tenant);
    // Returns whether the commit actually armed a slot fill (r4
    // F3-CALLER-BLIND): false when the plan's base vanished or a peer lane
    // already holds the fill. A refused caller MUST NOT claim the slot in
    // its logs or arm its end_fill guard — its walk takes the band path.
    // `refusal`, when given, receives why it refused (a static string; null on success) -- every refusal path names
    // itself, the caller says it (E48: a silent refusal sent a load to the band path with no word why).
    [[nodiscard]] bool commit_fill(const FillPlan& plan, const std::string& tenant,
                                   const char** refusal = nullptr) noexcept;
    // (E48) After a refused commit: the slot this plan funded (plan.claimed), still unoccupied, unpinned and not
    // mid-fill, is vacated at once -- unfenced, since nothing has read it since the plan funded it -- so its durable
    // charge is refunded before the band path loads the model again (a held empty slot beside the band copy was the
    // model twice). Only that slot, and only at the plan's generation (a peer that filled and released it in the gap
    // may still have kernels reading it: then it is not this plan's to vacate unfenced). A free slot the plan took
    // without funding it is not released here -- its bytes may have been read; the fenced reap vacates it under
    // pressure. Returns the bytes vacated (their refund can wait for a fence sweep when a wider fenced guard covers
    // the base); 0 when the plan funded nothing or its slot is someone's now (`why` says which).
    std::size_t release_unfilled_plan(const FillPlan& plan, const char** why) noexcept;
    void end_fill() noexcept;
    // Whether this thread is filling a weight slot now (a fill open: a nested begin_weight_fill joins it rather than
    // opening a second slot, whose end_fill would leave the outer one's filler count behind for good), and for
    // which tenant (empty when none).
    static bool filling_on_this_thread() noexcept;
    // (E53) The fill stream [p, p + bytes) may be copied on: the stream commit_fill ordered after the prior users of
    // the slot this thread is filling, when the bytes lie in it; else null (the caller's stream). No lock.
    static cudaStream_t fill_stream_holding(const void* p, std::size_t bytes) noexcept;
    // The run trace's op names (9.6 (c11)): while a scope lives on a thread (a stage's, with a run trace directory
    // set), a thread-local RecordFunction callback keeps the innermost ATen operator's name, and the run trace
    // writes it after each execution-pool allocation (`o <op>`, a line readers that do not know it skip) -- as the
    // plan trace names each of its allocations' makers. Without a directory the scope registers nothing.
    class RunOpNamesScope {
    public:
        RunOpNamesScope() noexcept;
        ~RunOpNamesScope();
        RunOpNamesScope(const RunOpNamesScope&) = delete;
        RunOpNamesScope& operator=(const RunOpNamesScope&) = delete;

    private:
        std::uint64_t handle_ = 0;
        bool on_ = false;
        bool counted_ = false;   // (counted on the thread's scope count: the directory read once, here)
    };
    static const std::string& filling_tenant_on_this_thread() noexcept;

    // ---- block streaming, for any component -------------------------------
    //
    // Claim (or reuse) this owner's ring for `key`, sized depth x entry_bytes.
    // Different owners never share writable storage, even for equal layouts.
    // Returns false when the arena cannot find the span, and the caller
    // falls back to ordinary band allocations -- slower, but correct.
    // `tenant` names the component these entries belong to -- see
    // RingSlot::tenant(). Empty is allowed and means "unattributed": the ring
    // still works, it just does not show up in the per-tenant accounting, so a
    // reclaim that evicts its owner will under-count what it got back.
    bool ensure_ring(RingOwner owner, LayoutKey key, std::uint32_t depth, std::size_t entry_bytes,
                     const std::string& tenant = {});

    // Ring bytes held on behalf of one tenant. Zero when it holds none.
    //
    // This is the number reclaim was missing. Evicting a component drops its
    // module, which destroys its BlockPrefetcher, which hands back every ring
    // it created -- so the bytes an eviction actually frees are the tenant's
    // slot capacity PLUS this. Without it, reclaim priced a 1 GiB component at
    // 1 GiB when taking it really returned 4, and kept evicting.
    [[nodiscard]] std::size_t ring_bytes_for_tenant(const std::string& tenant) const noexcept;

    // Bracket one block's fill. Between these, Weights/Ring allocations on this
    // thread come from the ring entry for `block_index` and cost nothing.
    // `min_depth` is the caller's in-flight window (lookahead+1): a ring
    // shallower than it is refused HERE, at the bracket, not only at
    // ensure_ring — the ensure's answer is stale by the time this takes mu_
    // (the owner can retire in the gap), and filling a shallower ring reuses
    // an entry the forward pass is
    // still reading. Refusal leaves the thread's bracket unset, which sends
    // this block to the bands — the documented safe direction, same as the
    // mid-fill refusal.
    [[nodiscard]] bool begin_ring_block(RingOwner owner, LayoutKey key,
                                        std::uint64_t block_index,
                                        std::uint32_t min_depth) noexcept;
    void end_ring_block() noexcept;

    [[nodiscard]] std::size_t ring_bytes_for(LayoutKey key) const noexcept;
    // Is a ring entry open on this arena right now? The shared loading path asks
    // so it can stand its slot claim down: a streamed block must come from its
    // ring entry and nowhere else.
    [[nodiscard]] bool ring_filling() const noexcept;

    // release_unused_rings() is DELETED, not merely uncalled. Its declaration
    // comment here sold the exact reasoning the black-frame incident refuted
    // ("releasing costs a re-carve rather than correctness") while the
    // definition forbade calling it -- a trap for whoever read only this
    // header. Wholesale ring reclaim needs owner-gone proof plus a
    // copy/compute completion proof, supplied by release_ring below;
    // make_room's note (cuda_allocator.cpp) keeps the incident record.

    // Relinquish this owner's ring. Its storage refs and stream events keep
    // the span alive until neither host handles nor device work can use it.
    //
    // THIS is how a ring becomes reclaimable, and the caller is the only thing
    // that can safely say so: the BlockPrefetcher that created it, from its
    // destructor. A ring's entries hold the live weights of a module that stays
    // cached between jobs, so the arena cannot tell from the outside whether
    // anyone still points into the span -- filling() only means "mid-write", and
    // reclaiming on that basis handed live weights to another family and
    // returned black frames at HTTP 200.
    //
    // Module tensor members may be destroyed after their prefetcher member.
    // Their DataPtr releases complete the owner handoff under the arena lock.
    std::size_t release_ring(RingOwner owner, LayoutKey key,
                            std::optional<cudaStream_t> copy_stream = {}) noexcept;

    // ---- reclaim: making room instead of refusing ------------------------
    //
    // "If libtorch needs a workspace, it asks us for what it wants, we evict
    // until we have it available and hand it over." Without this, allocate()
    // refuses and the request falls through to stock -- which on a card where
    // the arena holds 85% of the VRAM is not a safety net but a cliff. Measured
    // before this existed: a 1,154 MiB VAE tile activation was refused by the
    // arena and then failed in stock against 1,093 MiB of free driver memory,
    // 34 OOM throws in one burst, on a card with 2.5 GiB free INSIDE the arena.
    //
    // Two steps, because only the first is safe to do under the arena lock.

    // Step 1: reap slots that are already EMPTY. A released slot keeps its span
    // reserved -- that is what makes a refill free -- so a card whose slots have
    // all been released still has no room for scratch until someone hands those
    // spans back. No unload hooks are involved, so this runs inline.
    // Returns bytes returned to the bands.
    std::size_t reap_free_slots(bool hard = false) noexcept;
    // Acceptance-suite passthrough (vmm_check case 3v's snapshot method).
    [[nodiscard]] std::uint64_t driver_va_calls() const noexcept {
        return space_.driver_va_calls();
    }

    // WAIT for deferred frees to retire, and return the bytes recovered.
    //
    // Eviction does not hand memory back directly. It drops a module, whose
    // tensors free -- and a free that another stream may still be reading is
    // STREAM-ORDERED: it parks in the pending queue behind a CUDA event instead
    // of returning to its band. So the reclaim ladder can evict exactly the
    // right tenant, free exactly the right bytes, and still find nothing
    // available a microsecond later.
    //
    // MEASURED: "reclaimed for 1153 MiB: 1 tenant(s) evicted, 0 MiB of slot span
    // returned to the bands" immediately followed by an ALLOCATOR OOM for 1154
    // MiB -- and the same job succeeding on its retry seconds afterwards, once
    // the events had retired on their own. The memory was always there.
    //
    // BLOCKING, deliberately, and only on this path. Synchronising on events
    // under the arena lock is the pathology that made every allocation O(pending)
    // driver calls -- but that was on the HOT path, on every allocation. This is
    // the last step before failing a user's job, where the alternative to waiting
    // a few hundred microseconds is throwing away work that is about to fit.
    std::size_t settle_pending() noexcept;

    // big_region_begin/end are DELETED with the elastic region (2.11.a): the
    // unified space serves any transient the budget allows, contiguously.

    // Settle deferred frees by WAITING for their events — step 4's pattern
    // (snapshot the per-stream head events, drop mu_, synchronize, retake,
    // drain non-blocking), packaged for the unload boundary. A big band-backed
    // release right before heavy stream work parks its bytes behind that
    // work's events; measured on H3: 14,988 MiB pending at the DiT load, so
    // the card filled TWICE — once with corpses, once with the DiT — and the
    // forward starved. Called where the lane stream is quiet (right after the
    // unloads, before the next load enqueues), the waits are near-free.
    std::size_t settle_wait() noexcept;

    // settle_wait, iterated to EXHAUSTION. One head-sync tranche is routinely
    // not enough on a big-ask miss: run269 refused a 3123 MiB ask with
    // 8286 MiB parked in 28 deferred blocks — one pass left the largest hole
    // 300 MiB short. This waits out every event that guards a pending free,
    // blocking the caller until the GPU retires the work that pins them.
    // Rare path only (big-ask miss headed for a stock OOM): there the trade
    // is hundreds of milliseconds of host stall against a dead job.
    std::size_t settle_wait_all() noexcept;

    // Spans of blocks freed-but-parked behind stream events — the memory map
    // labels them "pending_free" rather than live or hole.
    [[nodiscard]] std::vector<Span> pending_spans() const noexcept;

    // ---- VMM space pass-throughs (the shim and the watchdog drive these) --
    //
    // The space's ledger, verbatim (getDeviceStats, the fence watchdog, the
    // /vram reshape all read it).
    void seal_boot_budget(std::size_t measured_capacity) {
        space_.seal_boot_budget(measured_capacity);
    }
    std::size_t charge_native(std::size_t bytes) { return space_.charge_native(bytes); }
    std::size_t refund_native(std::size_t bytes) { return space_.refund_native(bytes); }
    std::uint64_t charge_standing(std::size_t bytes, std::string owner,
                                  const std::shared_ptr<const std::string>& execution) {
        return space_.charge_standing(bytes, std::move(owner), execution);
    }
    void release_standing(std::uint64_t id) noexcept { space_.release_standing(id); }
    [[nodiscard]] std::size_t native_charged() const { return space_.native_charged(); }
    [[nodiscard]] std::size_t driver_held_bytes() const noexcept { return space_.driver_held_bytes(); }
    // The driver granule this card's space funds in (a span of S bytes covers up to ceil(S / g) + 1 of them).
    [[nodiscard]] std::size_t granule() const noexcept { return space_.granule(); }
    [[nodiscard]] VmmSpace::Stats space_stats() const noexcept {
        return space_.stats();
    }
    // This thread's standing execution-plan refusal on this card, said: VmmSpace::last_refusal_cause, and for the
    // granules' cause (E37) who holds the card's granule slack as it stands now (one walk, at the report).
    [[nodiscard]] std::string refusal_cause() const noexcept {
        auto cause = VmmSpace::last_refusal_cause();
        if (VmmSpace::last_refusal_on_granules()) try {
            cause += "; granule slack held by " + space_.granule_slack();
        } catch (...) {}
        return cause;
    }
    // emptyCache contract (2.9.f): settle what events allow, reap free
    // slots, then release pooled handles and decommit idle granules.
    VmmSpace::TrimReport empty_cache() noexcept;
    // pin_span/unpin_span lived here — "the shim pins spans allocated inside a
    // pool window so trim and eviction never touch replay-read granules" — and
    // had ZERO callers for their entire life, alongside kPinPool and
    // kPinCapture, which nothing ever set. Deleted, on this change's own
    // precedent: it removed `large`, `large_id` and `interior_takes` for
    // exactly this (a flag with no writer is a guarantee that never fires and
    // an operator reading it reads a constant), and then leaned the Pool
    // routing on a fourth. What actually protects a granule from harvest is
    // refs != 0 or pins != 0, and kPinSpan — which IS written, at the slot and
    // ring carve sites — is the whole of the pin machinery in service.
    // resetPeakStats passthrough.
    void reset_space_peaks() noexcept { space_.reset_peaks(); }
    [[nodiscard]] std::size_t external_allocation_size(std::size_t bytes) const {
        const auto quantum = space_.granule();
        if (!quantum || bytes > SIZE_MAX - (quantum - 1))
            throw std::overflow_error("external allocation size overflow");
        return (bytes + quantum - 1) & ~(quantum - 1);
    }
    [[nodiscard]] VmmSpace::ExecutionCapacity execution_capacity() const;
    [[nodiscard]] std::vector<VmmSpace::SharedAllocation>
    resource_allocations(const std::string& resource) const {
        return failed_completion() ? std::vector<VmmSpace::SharedAllocation>{}
                                   : space_.resource_allocations(resource);
    }

    bool claim_execution(std::shared_ptr<const std::string> owner, VmmSpace::ExecutionBudget budget,
                         const std::vector<VmmSpace::SharedAllocation>& resources) {
        return !failed_completion() && space_.claim_execution(std::move(owner), budget, resources);
    }
    // claim_execution, and when it is refused once more after everything the refusal's evictions freed
    // behind CUDA fences has settled: the one way a claim is asked for (a stage's, the tagger's seat, a
    // transfer's normalising copy, an encode hold). Waiting for the driver's maintenance tick instead
    // would leave an accepted stage idle after its room was arranged.
    bool claim_execution_settled(const std::shared_ptr<const std::string>& owner, VmmSpace::ExecutionBudget budget,
                                 const std::vector<VmmSpace::SharedAllocation>& resources) {
        if (claim_execution(owner, budget, resources)) return true;
        (void)settle_wait_all();
        return claim_execution(owner, budget, resources);
    }
    [[nodiscard]] VmmSpace::ExecutionProjection project_execution(VmmSpace::ExecutionBudget budget,
        const std::vector<VmmSpace::SharedAllocation>& resources,
        const std::vector<std::shared_ptr<const std::string>>& completed = {}) const {
        return failed_completion() ? VmmSpace::ExecutionProjection{}
                                   : space_.project_execution(budget, resources, completed);
    }
    void release_execution(const std::string& owner) noexcept;
    // The bytes `owner`'s execution has drawn past its plan so far (VmmSpace::execution_overdraft); 0 once released.
    [[nodiscard]] std::size_t execution_overdraft(const std::string& owner) const {
        return space_.execution_overdraft(owner);
    }
    // The pool half of release_execution alone: the execution's workspace
    // pool is closed and its cached blocks retire, while its reservation
    // stands. For an execution that outlives its stages (a card's tagger,
    // whose reservation is never given up between tag jobs): the next
    // allocation under it opens a fresh pool.
    void retire_execution_pool(const std::string& owner) noexcept;
    // E23 step 9: the end of a stage run's offsets for `owner` (the runner, at the stage's end): its offer dropped,
    // its pool's region released (or at its last live sub-span's free) and reported; a pool that outlives the stage
    // (a card's tagger) serves no later stage from it.
    // (`completed`: the stage succeeded -- said on its regions' run lines, stage_completed: 1, or 0 for a cancel or a
    //  failure; a region retire_execution_pool_ ended before this close keeps -1)
    void close_stage_offsets(const std::string& owner, bool completed) noexcept;
    // E23 step 9: a stage's static offsets for `owner`'s execution pool, made by the runner before the stage's first
    // allocation (outside this arena's lock: making them can take ~150 ms); the pool takes them when it is made, and
    // its retirement reports the run (per op: plan::record_stage_run, a [plan-offsets-run] line). An offer no pool
    // took is dropped at the owner's retirement.
    // `shadow`: the cursor walks and places, the pool serves every allocation, and each placement is kept against
    // the pool block that served it (its range live until that block is freed): the run's conflicts, unplanned
    // (9h') allocations, held ranges and losses measured with no region (9.6: a region beside a pool that a
    // diverging run also uses overdraws its plan, decision 9f).
    void offer_stage_offsets(const std::string& owner, std::shared_ptr<foxburrow::plan::StageCursor> cursor,
                             std::string family, std::string op, bool shadow) noexcept;
    [[nodiscard]] std::size_t execution_headroom() const {
        return failed_completion() ? 0 : space_.execution_headroom();
    }
    [[nodiscard]] VmmSpace::ExecutionBudget execution_usage(const std::string& owner) const {
        return space_.execution_usage(owner);
    }

    std::uint64_t claim_external(std::size_t bytes, std::string owner,
                                 std::string execution) {
        if (failed_completion()) return 0;
        sweep_slot_fences();
        return space_.claim_external(bytes, std::move(owner), std::move(execution));
    }
    [[nodiscard]] VmmSpace::DeviceClaim device_claim() noexcept { return VmmSpace::DeviceClaim(space_); }
    [[nodiscard]] VmmSpace::DriverClaim driver_claim() noexcept { return VmmSpace::DriverClaim(space_); }
    void defer_release(VmmSpace::DeferredRelease* owned) noexcept { space_.defer_release(owned); }
    void settle_deferred_releases() noexcept { space_.settle_deferred_releases(); }
    [[nodiscard]] bool has_deferred_releases() const noexcept { return space_.has_deferred_releases(); }
    void release_external(std::uint64_t id) noexcept { space_.release_external(id); }
    [[nodiscard]] std::vector<VmmSpace::ExternalAllocation> external_allocations() const {
        return space_.external_allocations();
    }
    // VACATE-FENCE SWEEP (host-async, never blocks): query the fence events
    // recorded at slot vacate and lift the space-side guard for every span
    // whose events have all fired. Bounded work — a cudaEventQuery per
    // outstanding event, of which there are at most (vacated slots x lanes).
    void sweep_slot_fences() noexcept;
    // MAPPED-but-idle bytes (lazy-decommit LRU) — the measured input for a
    // full flush (torch's "yield everything idle"), never a guessed size.
    [[nodiscard]] std::size_t idle_bytes() const noexcept {
        return space_.stats().committed_idle;
    }

    // Step 2: name the OCCUPIED slots whose eviction would cover `bytes`,
    // largest first (fewest tenants displaced for the room). Pinned slots are
    // never named: a pin means a live stage is reading those bytes. The caller
    // must run the unload hooks OUTSIDE the arena lock -- a hook drops modules
    // and frees tensors, which re-enters deallocate -- and then call
    // reap_free_slots() and retry.
    [[nodiscard]] std::vector<std::string> plan_reclaim(std::size_t bytes) const;

    // plan_hole_evictions is DELETED (WORKING_PLAN 2.11.a): contiguity misses
    // have no mechanism under VMM — any ask that fits the physical budget gets
    // contiguous VA by construction.

    // Pin/unpin a slot by its occupant. A pinned slot refuses refill and is
    // never named by plan_reclaim -- which is what makes "evict, then fill" safe
    // rather than hopeful.
    //
    // These MUST be driven from wherever stage pins are taken. They were not:
    // pins lived only on the residency row, so WeightSlot::pins() was always
    // zero, the refill guard in plan_fill could never fire, and the first
    // caller to ask the arena for room mid-stage evicted the UNet out from under
    // a running denoise. It rendered black.
    // The slot's occupancy generation for `tenant`, 0 if it holds no slot.
    //
    // Capture at pin, compare at unpin. A CHANGE means the bytes a live stage
    // was reading were replaced while it read them -- the one failure that
    // produces correct-looking numbers going in and nan coming out, which is
    // precisely the shape this burrow keeps returning to users. Correlating log
    // timestamps could not settle it; this can.
    [[nodiscard]] std::uint64_t tenant_generation(const std::string& tenant) const noexcept;
    // By SPAN BASE, not name (r6 ARF-3): names are not identities — two
    // slots can carry one name mid-race, and a first-match name scan can
    // answer for the wrong slot. The base names exactly one slot.
    [[nodiscard]] std::uint64_t generation_at(std::uintptr_t base) const noexcept;

    // Returns the SPAN BASE of the slot that took the pin; 0 for a band pin.
    // NAME IS NOT AN IDENTITY. A slot can be RENAMED under a live pin (the
    // in-place LoRA bake), and two slots of one layout can then answer to the
    // same name — after which a name-keyed unpin decrements a DIFFERENT slot
    // than the one the pin landed on and the real one stays pinned until
    // restart. Measured glucose 2026-08-31 02:00:47: 4898 MiB gone, h3 off
    // the card for 46 minutes, no warning emitted anywhere.
    std::uintptr_t pin_tenant(const std::string& tenant,
                              bool policy = false) noexcept;
    // Band pins only (no slot answered at pin time), and legacy name-keyed
    // release for callers that pinned before the base was threaded through.
    void unpin_tenant(const std::string& tenant, bool policy = false) noexcept;
    // Release the pin taken on the slot at `base` — the identity a rename
    // cannot move.
    void unpin_slot_at(std::uintptr_t base, bool policy = false) noexcept;
    // DETECTOR ONLY (never clears — clearing would let a later carve reuse a
    // base a live TenancyPins still holds). Reports, at error level: two
    // occupied slots sharing a tenant name (the 2026-08-31 rename-collision
    // state), and a stage-pinned slot with no live residency row (an orphan
    // no unpin path can reach). Returns the violation count.
    std::size_t audit_slot_invariants(
        const std::function<bool(const std::string&)>& row_alive);

    // The slot's occupant is now something else, in place. Same bytes, same
    // slot, new identity.
    //
    // The resident LoRA bake needs exactly this: the UNet slot is filled under
    // the CLEAN checkpoint name, then W += delta is merged straight into those
    // bytes, and from that moment the occupant is a baked variant. Without a
    // rename the slot answers to the clean name while residency answers to
    // "<model>#bake=<sig>", and the two disagreeing has consequences that are
    // not cosmetic: pin_tenant finds no slot, so the UNet a LoRA job is
    // denoising through is NOT pinned and reclaim may take it mid-forward.
    //
    // It also keeps variants distinguishable. Leaving every bake under the
    // clean name would make plan_fill report the next, DIFFERENT bake already
    // resident and skip the refill, running one LoRA stack's weights for
    // another's request.
    bool rename_tenant(const std::string& from, const std::string& to) noexcept;

    // owner_release: the caller proves the module is already gone (the
    // residency unload hook GRANTED before this call) — skips the
    // fresh-unpinned veto that would otherwise orphan a loaded-but-never-
    // pinned tenant. The slot-scoped mid-fill veto applies to everyone.
    [[nodiscard]] bool        evict_tenant(const std::string& tenant,
                                           bool owner_release = false) noexcept;

    // Slot identity for an owner release that must survive forget() (audit
    // r3 B2): two live rows can name ONE tenant (decline + reload), so a
    // name-keyed owner release resolved to the WRONG slot — the old one, a
    // fresh-unpinned copy a live forward may still be reading. Capture
    // {base, generation} BEFORE the hook, release only that exact identity.
    struct SlotIdent { std::uintptr_t base = 0; std::uint64_t gen = 0; };
    [[nodiscard]] std::optional<SlotIdent>
    tenant_slot_identity(const std::string& tenant) const noexcept;
    // The slots this thread's commit_fill calls committed, in order (a load's rollback: ModelLoader releases those
    // a load committed when it throws before its residency row exists -- an orphan otherwise, E29 audit F1). A mark
    // is the record's length; since(mark) lists what came after it; truncate(mark) drops it.
    static std::size_t fill_record_mark() noexcept;
    static std::vector<SlotIdent> fill_record_since(std::size_t mark);
    static void fill_record_truncate(std::size_t mark) noexcept;
    // Release iff the slot at ident.base still holds `tenant` at ident.gen.
    // Mid-fill veto applies; the fresh-unpinned veto does not (this IS the
    // owner path — the grant proved the module gone for THIS identity).
    [[nodiscard]] bool evict_tenant_exact(const std::string& tenant,
                                          SlotIdent ident) noexcept;
    [[nodiscard]] bool        is_resident(const std::string& tenant) const noexcept;
    [[nodiscard]] std::size_t slot_bytes_for(LayoutKey key) const noexcept;
    // Capacity of the slot `tenant` occupies (0 if it holds none) -- what a
    // reclaim gets back by evicting it.
    [[nodiscard]] std::size_t slot_bytes_for_tenant(const std::string& tenant) const noexcept;

    // ---- placement queries -----------------------------------------------
    //
    // The scheduler used to answer these from a model of VRAM it kept itself:
    // a per-card byte total, a per-label residency map, and a 120-line eviction
    // plan built on every candidate card of every placement and then thrown
    // away unread. That model could be -- and repeatedly was -- wrong in ways
    // the card never was, because nothing forced the two to agree.
    //
    // These are the same questions asked of the thing that actually owns the
    // memory. They take the arena lock and touch no CUDA API, so they are cheap
    // enough to call per candidate card and cannot themselves synchronise.

    // Who occupies the slot this layout would use. Empty when the slot is free,
    // or when no slot for that layout has been carved yet -- both mean "a fill
    // here displaces nobody", which is what the caller is asking.
    [[nodiscard]] std::string slot_tenant(LayoutKey key) const noexcept;

    // Which layout's slot holds `tenant`, 0 when it is not slot-resident.
    // 0 is unambiguous: a LayoutKey is a hash of a non-empty descriptor, and
    // the fill path rejects key 0 before a slot is ever carved for it.
    [[nodiscard]] LayoutKey slot_for(const std::string& tenant) const noexcept;

    // What it costs to make `tenant` the occupant of the slot for `key`.
    //
    // This is the scheduler's ranking input, and its shape is the point: a
    // switch is not one number. Refilling a slot that is free costs a transfer;
    // refilling one that is occupied costs a transfer AND throws away work
    // somebody may want back in a minute; refilling one that is PINNED cannot
    // be done at all right now and must not be scored as merely expensive.
    struct SwitchCost {
        bool        resident     = false;  // already the occupant: free
        bool        blocked      = false;  // occupant pinned by a live stage
        bool        would_carve  = false;  // no slot yet; one must be carved
        std::size_t refill_bytes = 0;      // host->device bytes to write
        std::size_t evict_bytes  = 0;      // resident bytes displaced
        std::string displaces;             // the occupant that would go
    };
    [[nodiscard]] SwitchCost switch_cost(LayoutKey key, std::size_t bytes,
                                         const std::string& tenant) const;

    // How many bytes would have to be evicted for `bytes` to be admissible.
    // 0 means it already fits. Capped at what eviction can actually reach, so
    // a request larger than the card can EVER serve reports the reachable
    // deficit rather than an unreachable one -- use can_fit().fits_ever for the
    // structural question.
    [[nodiscard]] std::size_t would_need(std::size_t bytes) const noexcept;

    // Is every occupied slot pinned -- by a live stage, or by a policy (a configured residency, a card's
    // process constants)?
    //
    // This is the one condition eviction cannot resolve, and section 1.10 asks
    // for it by name: when a request will not fit and all_pinned() is true,
    // there is nothing to take and retrying is a spin. The correct response is
    // to fail the job and let it reroute -- and to print the map, because a
    // card that reaches this state has either over-admitted lanes or leaked a
    // pin, and those two need telling apart.
    [[nodiscard]] bool all_pinned() const noexcept;

    [[nodiscard]] std::size_t headroom_bytes() const noexcept;
    [[nodiscard]] std::string describe() const;
    // Per-band live/capacity/virgin plus the slot table, for the one question a
    // fallthrough to stock always raises: the arena had how much, where?
    [[nodiscard]] std::string occupancy() const;

    // FULL per-slot inventory for the forensic dump (owner requirement
    // 2026-09-01: every log line's GPU must show EVERY allocated slot). The
    // canary cascade left "slots=13 (47298MiB)" with no way to say WHOSE
    // slots or whether their residency rows were still alive — the exact
    // orphan question the postmortem needed. Snapshot under mu_.
    struct SlotInfo {
        std::string   tenant;      // "" = vacant
        std::uintptr_t base = 0;
        std::size_t   capacity = 0;
        std::size_t   used = 0;
        std::uint32_t pins = 0;
        std::uint64_t generation = 0;
        bool          middle_band = false;
    };
    [[nodiscard]] std::vector<SlotInfo> slot_inventory() const;

    // admissible_bytes computed FROM a caller-supplied stats snapshot
    // (audit 8-1): the fb-oom line's D1-signature grep — idle=0 with
    // admissible>0 must never co-occur — is only sound when both terms come
    // from ONE snapshot; three independent samples let a peer's vacate land
    // in the gap and manufacture the signature. Takes mu_ for the arena's
    // own terms only.
    [[nodiscard]] std::size_t admissible_from(
        const VmmSpace::Stats& st) const noexcept;

private:
    std::atomic<bool>  carved_{false};
    int                device_ = -1;
    Span               span_{};
    // SEVERAL PER LAYOUT, not one.
    //
    // It was one per layout, and that made the card's capacity for models equal
    // to one: every SDXL checkpoint shares five layout keys, so a second model's
    // UNet had nowhere to go but refill the first one's slot. Measured
    // 2026-08-20 across ten checkpoints on a 29952 MiB card — resident plateaued
    // at 11333 MiB with 13858 MiB admissible, and the victim was the model used
    // one step earlier every time, because "the victim is whoever holds the
    // slot" is not an eviction policy, it is the absence of one.
    //
    // A new slot is now carved while the band can give the span, and only when
    // it cannot does a load evict — the least recently used slot of that layout.
    std::vector<WeightSlot> slots_;
    // Monotonic stamp source for WeightSlot::last_use. Guarded by mu_.
    std::uint64_t           slot_clock_ = 0;
    // Streaming windows, one per streamed layout. Same left-edge reasoning as
    // slots: long-lived, so they must not sit between two transient regions.
    std::vector<RingSlot>   rings_;
    // ring_filling_ is GONE -- it is a THREAD-LOCAL in cuda_arena.cpp now, for
    // the same reason the lifetime and the tenant are. As a shared member, two
    // lanes streaming on one card wrote into each other's ring entries; see the
    // note at begin_ring_block. Whether ANY thread is inside a given ring is
    // still per-ring state and still lives on RingSlot::filling().
    // The layout being filled, by KEY rather than by index. Reaping empty slots
    // erases vector elements and shifts every index after them, so an index here
    // would silently start pointing at a different slot -- the same class of bug
    // as the two records that could disagree, just spelled in integers.
    // WHICH slot THIS THREAD is filling is a thread_local in cuda_arena.cpp
    // (t_filling_key). It was a member here, and with N lanes per device that
    // meant one lane's commit_fill clobbered another's, routing its weights
    // into the wrong slot -- black images in production.
    //
    // What stays shared is the SET of slots some lane is mid-fill on, because
    // that is what a RECLAIMING thread has to ask before taking one. Refcounted:
    // two lanes can legitimately fill the same layout at once.
    std::unordered_map<LayoutKey, std::uint32_t> filling_keys_;
    // The SPAN BASES currently mid-fill (audit r2 B1-1a): filling_keys_ is
    // layout-scoped, and multiple slots share a layout by design — a
    // key-scoped take-time veto refused idle tenants in sibling slots of a
    // key someone else was filling, which at take time (row already gone)
    // manufactured orphans. The base identifies the exact slot. REFCOUNTED
    // (r3 F1): two lanes racing plan_fill's unlocked gap can both select
    // one base; a plain set let the first end_fill drop the veto while the
    // second lane's walk was live. commit_fill also REFUSES the second
    // commit outright (F3) — the refcount is the belt under that refusal.
    std::unordered_map<std::uintptr_t, std::uint32_t> filling_bases_;
    // Resolve a slot by (layout, span base). The base is stable across
    // reap_free_slots_locked_'s compaction; an index is not. Everything that
    // holds a slot ACROSS a call that can reap must use this.
    [[nodiscard]] int slot_index_at_(LayoutKey k, std::uintptr_t base) const noexcept {
        if (base == 0) return -1;
        for (std::size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].key() == k && slots_[i].span().base == base)
                return static_cast<int>(i);
        return -1;
    }

    [[nodiscard]] int      slot_index_(LayoutKey k) const noexcept {
        for (std::size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].key() == k) return static_cast<int>(i);
        return -1;
    }
    std::size_t reap_free_slots_locked_(bool hard = false) noexcept;
    std::size_t retire_ring_locked_(std::size_t index) noexcept;
    std::size_t vacant_bytes_ = 0;  // sum of vacant slot spans, guarded by mu_
    // Precondition for recarve(): the weights/middle pair holds nothing.
    [[nodiscard]] bool weight_split_movable_locked_() const noexcept;
    void        recompute_slot_bounds_locked_() noexcept;

    // ---- stream-ordered free ------------------------------------------------
    // Preallocated at ordinary-span publication. Stream uses, deferred-free
    // linkage and resource ownership survive until the final completion proof.
    struct PoolResource {
        std::shared_ptr<void> owner;
        PoolResource* next = nullptr;
    };
    struct StreamUse {
        StreamUse() = default;
        StreamUse(const StreamUse&) = delete;
        StreamUse& operator=(const StreamUse&) = delete;
        ~StreamUse() {
            while (resources != nullptr) {
                auto* node = resources;
                resources = node->next;
                delete node;
            }
        }
        std::vector<cudaStream_t> streams;
        PoolResource* resources = nullptr;
        std::uintptr_t next_deferred = 0;
        bool capture_deferred = false;
        bool quarantined = false;
    };
    std::unordered_map<std::uintptr_t, StreamUse> stream_uses_;
    // ---- stream-ordered frees, the way the caching allocator does it -------
    //
    // A block freed while other streams may still be reading it cannot be
    // reused until those streams pass the point of use. The question is how to
    // find out cheaply.
    //
    // The original shape here was one flat vector of pending blocks, each
    // carrying its events, scanned END TO END on every allocation with a
    // cudaEventQuery per event -- under the arena lock. That is O(pending)
    // driver round trips per allocation. A denoise makes ~57,000 allocations,
    // so at one lane (where nothing contends and single-stream traffic retires
    // frees immediately, leaving pending_ near empty) it cost nothing, and at
    // four lanes on one card it serialised the whole device: measured on
    // Glucose with both GPUs at 0-9% utilisation while every lane sat blocked
    // and SDXL denoises that take ~3s took 60-117s. The GPUs were idle. The
    // lanes were queued behind each other inside the allocator.
    //
    // THE PROPERTY THAT MAKES THE SCAN UNNECESSARY: events recorded on a given
    // stream complete IN ORDER. So a per-stream FIFO can be processed from the
    // front and abandoned at the first event that is not ready -- everything
    // behind it is necessarily not ready either. That is exactly what
    // c10's CUDACachingAllocator::process_events does, and it is why upstream
    // can hold a per-device mutex (it has one too) without this pathology: its
    // critical sections never contain an unbounded number of driver calls.
    //
    // A block used by N streams gets one event per stream and an event_count of
    // N; each stream's queue decrements it, and the block is released when the
    // count reaches zero. That is upstream's arrangement as well.
    struct PendingBlock {
        std::uintptr_t base  = 0;
        std::size_t    bytes = 0;
        int            event_count = 0;   // outstanding events across all streams
    };
    // Blocks awaiting their events, keyed by base. Small: only blocks that were
    // genuinely touched by a second stream ever land here.
    std::unordered_map<std::uintptr_t, PendingBlock> pending_blocks_;
    // Capture exclusion forbids even recording a retirement event. Retain
    // both the allocation refs and its complete stream set until admission.
    std::uintptr_t capture_deferred_head_ = 0;
    bool deferred_ring_retirement_ = false;
    bool pool_retirement_pending_ = false;
    struct StageRegion;   // (E23 step 9, below and cuda_arena.cpp)
    // E45: why a block that holds a request did not serve it when the pool grew past it. At every growth of an
    // execution pool, every one of the pool's blocks at least the request's size (and only those) is named by its
    // state (one census, fitting_block_state_locked_): [pool-growth]'s list names each block, and the pool counts
    // its growths by each state among them, said at its retirement ([pool-refusals]); a growth the plan's
    // simulation did not make is one of these. `too_large` is a block bigger than the reuse rule's ratio lets the
    // request take (pool_block_serves), named before any other state; `live` is a block a tensor still holds (the
    // run's live set outgrowing the simulation's); `uncached` one freed but neither cached nor behind its events
    // (on its way back: capture-deferred, or between its free and its index). `cached` is a block the reuse would
    // have taken: the reuse takes it, so the count expects none (one counted is a cached block missing from
    // cached_by_size); only the listing of a region's own growth (which skips the reuse, `making`) names one. A
    // growth passing several states counts in each, so the states can sum past the growths; a growth with no block
    // at least its size is counted apart (PrivatePool::bare_growths).
    enum class BlockRefusal : std::uint8_t { too_large, live, quarantined, retiring, pending, other_stream, uncached,
                                             other_class, cached };
    static constexpr std::size_t kBlockRefusals = 9;
    // (its names, in its order: [pool-growth]'s and [pool-refusals]' words)
    static constexpr std::array<const char*, kBlockRefusals> kBlockRefusalNames{
        "too-large", "live", "quarantined", "retiring", "pending-events", "other-stream", "uncached", "other-class",
        "cached"};
    struct PrivatePool {
        PrivatePool() = default;
        PrivatePool(const PrivatePool&) = delete;
        PrivatePool& operator=(const PrivatePool&) = delete;
        ~PrivatePool() {
            while (resources != nullptr) {
                auto* node = resources;
                resources = node->next;
                delete node;
            }
        }
        std::uint64_t generation = 0;
        int use_count = 0;
        std::size_t live_blocks = 0;
        bool release_cache = false;
        bool use_on_oom = false;
        bool no_split = false;
        // An execution pool reuses temporary workspace on its submitting
        // stream. Unlike a graph pool, its dead blocks can retire while a
        // published output still owns another block from the same pool.
        bool execution_workspace = false;
        // E40: block sizes (aligned) whose growth past a count is logged with its stack, each once
        // (trace_pool_growth): size -> the growths of it still to pass -- a block the plan's simulation did not
        // grow, or grew fewer of, named where the run asks for it.
        std::map<std::size_t, std::size_t> traced_growth;
        // (E45: the execution pool's growths, and those past a block that holds the request, by the states of those
        //  blocks -- a growth counted once per state among them -- with their bytes; the growths with no such
        //  block apart)
        std::size_t growths = 0, growth_bytes = 0, bare_growths = 0, bare_bytes = 0;
        std::array<std::size_t, kBlockRefusals> refused_growths{}, refused_bytes{};
        // (E45: the execution pool's allocations counted in order -- a reuse and a growth each, a served region's
        //  sub-span none: the run trace's numbering for a stage whose region did not serve -- and each growth's
        //  ordinal and bytes, said at its retirement when the stage overdrew ([pool-growths]), to set beside a traced
        //  twin's pool_replay.py --growths: the first growth that differs is where the run left its twin.
        //  Each growth names its HOLDER too: the live block the reuse rule would have taken had it been freed (the
        //  smallest live block that holds the request within the rule's ratio, the earliest of equal ones), by the
        //  ordinal of the allocation that took it -- the tensor whose free came later than the plan's. A holder's
        //  free is recorded once (`holder_freed`: its ordinal, the pool's ordinal at the free, and its mark: 'x' when
        //  another thread than its taker freed it; 'c' when it was no longer the live holder when the growth
        //  committed -- freed, or freed and taken again, while serve() had dropped the arena's lock -- and its
        //  ordinal is then the growth's own, the free somewhere in the carve), so a late free reads as how late and
        //  from where; a holder never freed before the retirement is one the stage still held at its end. (A block
        //  another thread's growth is carving has no ordinal until that growth commits, so a census in that window
        //  passes it over and may name a larger holder or none: diagnostic noise, one pool's threads only.)
        //  `growth_at_lost`: a growth or free whose record could not be kept, so the lists are incomplete and say so.)
        std::size_t allocations = 0;
        std::vector<foxburrow::plan::PoolGrowth> growth_at;
        std::vector<foxburrow::plan::HolderFree> holder_freed;
        bool growth_at_lost = false;
        std::set<std::uintptr_t> blocks;
        // (E36) the pool's load-phase blocks (PoolBlock::off_phase), and the threads ARMED -- one of whose blocks
        // was carved or cached since that thread's last release pass: an armed thread's next program allocation
        // gives its own cached ones back (another thread's allocation neither walks nor re-arms them)
        // (a fixed few, never an allocation: arming cannot fail where a carve or a free has no way back -- a pool's
        //  loads run on its stage's thread, a pool shared by more loading threads than this keeps the extra ones'
        //  blocks cached, held to its end, never lost)
        std::set<std::uintptr_t> off_blocks;
        static constexpr std::size_t kOffArmed = 8;
        std::array<std::thread::id, kOffArmed> off_armed{};
        std::size_t off_armed_count = 0;
        std::uint64_t off_arms_dropped = 0;   // (a loading thread past kOffArmed: said on the pool's refusals line)
        void arm_off(std::thread::id thread) noexcept {
            if (off_armed_for(thread)) return;
            if (off_armed_count == kOffArmed) {
                ++off_arms_dropped;
                return;
            }
            off_armed[off_armed_count++] = thread;
        }
        bool off_armed_for(std::thread::id thread) const noexcept {
            const auto end = off_armed.begin() + static_cast<std::ptrdiff_t>(off_armed_count);
            return std::find(off_armed.begin(), end, thread) != end;
        }
        void disarm_off(std::thread::id thread) noexcept {
            const auto end = off_armed.begin() + static_cast<std::ptrdiff_t>(off_armed_count);
            off_armed_count = static_cast<std::size_t>(std::remove(off_armed.begin(), end, thread) - off_armed.begin());
        }
        // Blocks that were cached when indexed, by size: where a reuse looks.
        // Candidates only -- the block's own state decides whether it is
        // handed out, so a stale entry costs a skip and a missing one costs a
        // missed reuse; neither can issue a block that is in use. A pool that
        // keeps thousands of blocks live (a training step holds every
        // activation for backward) is otherwise walked on every allocation.
        std::multimap<std::size_t, std::uintptr_t> cached_by_size;
        std::vector<cudaStream_t> streams;
        PoolResource* resources = nullptr;
        // (stage_run_trace_directory, E23: an execution pool's allocations and frees in the plan trace's format,
        //  each block's allocation number by its base; written at retirement)
        std::vector<std::string> run_trace;
        // (base -> its allocation number and its own line, so an unwind takes back exactly that line)
        std::unordered_map<std::uintptr_t, std::pair<std::size_t, std::size_t>> run_index;
        std::size_t run_count = 0;
        // (E23 step 9) the stage run's static offsets, when the runner offered them (StageRegion, cuda_arena.cpp)
        std::shared_ptr<StageRegion> region;
    };
    // (E23's run trace: one allocation or free of an execution pool, recorded when the trace is on)
    // (`program`: an allocation Arena::allocate's region branch walked -- on the stage's thread, the region live --
    //  which may carry the cursor's pending match line; any other leaves it pending for the stage's own allocation)
    // (`block`: the block's carved bytes, PoolBlock::carved; `grew`: the pool grew for it, a `g` line after its own
    //  -- the block bytes alone cannot tell a growth from a larger block reused: pool_replay.py, E45)
    void note_run_allocation_locked_(PrivatePool& pool, std::size_t asked, std::uintptr_t base, std::size_t block,
                                     bool program, bool grew) noexcept;
    void note_run_free_locked_(PrivatePool& pool, std::uintptr_t base) noexcept;
    // An allocation recorded and then unwound before any tensor had it: its line and index entry taken back.
    void unnote_run_allocation_locked_(PrivatePool& pool, std::uintptr_t base) noexcept;
    struct PoolBlock {
        PoolId pool;
        Span span;
        // (E45) the bytes the block was carved for -- its ask aligned as the arena aligns one (512), the size the
        // plan's PoolSimulation gives the block -- and the size every reuse decision reads (the cache's index, the
        // reuse rule, the census, a holder). The span is what the space returned and what the release gives back:
        // a workspace carve the durable band lends spans whole granules (VmmSpace::va_take_locked_'s donor path,
        // E59), so a 208 KiB block filed at its 2 MiB span refused every ask under a quarter of that (the reuse
        // rule's ratio) and the pool grew a block an ask where its plan reused one. Never more than the span.
        std::size_t carved = 0;
        cudaStream_t stream = nullptr;
        bool live = true;
        bool ready = false;
        bool cached = false;
        bool quarantined = false;
        bool retiring = false;
        // (E36) the load phase that carved it (plan::StageAllocationScope::off_phase: an allocation inside an
        // OffProgram scope, on the stage's thread when the pool has a region); 0: not a load's. One record for the
        // reuse's segregation (StageRegion::block_serves) and the release (release_ended_off_phase_locked_), region
        // or none.
        std::uint64_t off_phase = 0;
        bool off_counted_live = false;   // (E36: live at a program allocation, counted once since it was cached)
        std::thread::id off_thread;      // (E36: the thread whose load carved it; its program allocation releases it)
        // E45: an execution pool's block keeps the ordinal of the allocation that last took it
        // (PrivatePool::allocations; 0 for a region's own block, and in every other pool, which counts none) and
        // whether a growth named it its holder (its free is then recorded, PrivatePool::holder_freed). Any pool's
        // block keeps the thread that carved it or last reused it, and (E40) whether a TRACED growth (a size a
        // plan's simulation never grew, Arena::trace_pool_growth) named it its holder: its free is then logged once
        // with its stack, `[pool-growth-holder]` -- the growth's stack says who asked, this one what let go of the
        // block the simulation had free by then. The mark is set at the census, before the carve: a growth the
        // carve then refuses or unwinds (retried untraced, its size spent) leaves its holder marked, its line
        // already said. Still live when its pool's owner reads traced_pool_growth (a training segment's end), it
        // is named there; its later free (typically the segment's teardown, leave_card) logs that free's stack.
        std::size_t ordinal = 0;
        std::thread::id taker;
        bool holder = false;
        bool trace_free = false;
    };
    // (E36) At a pool's program allocation after a load phase, on the load's thread with no OffProgram scope open
    // (a region or none: a stage planned or not, MOSS's LoRA merge among them): the load phase's CACHED blocks
    // (PoolBlock::off_phase) are retired from the pool -- the same
    // stream-fenced path a retired pool's blocks take: their spans go back to the card when their events retire
    // (asynchronous: the allocation that asks still counts them; later carves, and every other stage, get the
    // granules) -- and an Off block still LIVE there is counted (off_live_at_program) and kept, released when it is
    // freed and cached (note_off_cached_locked_ re-arms the pass). A block not yet retirable (behind its events,
    // capture-deferred) is asked again at the next program allocation. The lane watermark drops with the release:
    // the bytes are really freed.
    void release_ended_off_phase_locked_(PrivatePool& pool) noexcept;
    // (E36) a block cached: a load phase's re-arms its carving thread's release pass (PrivatePool::off_armed)
    void note_off_cached_locked_(PrivatePool& pool, std::uintptr_t base) noexcept;
    // (E45) why `block`, at least `asked` (aligned) bytes, does not serve that request of this thread's class on
    // `stream` -- the reuse's own tests: its size past the reuse rule's ratio, the block's own unusable states
    // (live, quarantined, retiring), then the class, then the states that pass (behind events, another stream's)
    BlockRefusal fitting_block_state_locked_(const PrivatePool& pool, std::uintptr_t base, const PoolBlock& block,
                                             std::size_t asked, cudaStream_t stream) const noexcept;
    std::uint64_t next_pool_generation_ = 1;
    std::uint64_t next_execution_pool_id_ = 1;
    std::map<PoolId, PrivatePool> private_pools_;
    std::map<std::string, PoolId> execution_pools_;
    std::unordered_map<std::uintptr_t, PoolBlock> pool_blocks_;
    // E23 step 9: one stage run's static offsets in its execution pool (its cursor, the region block, the live and
    // fenced sub-spans, its counters), and each issued sub-span by its address (checked before the pool blocks: a
    // sub-span at offset 0 has the region block's own address).
    struct RegionSpan {
        std::shared_ptr<StageRegion> region;
        std::size_t offset = 0, bytes = 0;
        std::uint32_t site = 0;      // (the program site the cursor placed it at: a held one is reported by it)
        bool other_stream = false;   // (record_use saw another stream: its range is fenced at its free)
        bool published = false;      // (publish_stage_output: a stage's output, not a residual)
    };
    std::map<std::string, std::shared_ptr<StageRegion>> offered_regions_;
    std::unordered_map<std::uintptr_t, RegionSpan> region_spans_;
    struct RegionReport {
        std::string line;
        bool error = false;   // (a lost cursor, a conflict or a failed region: a defect, logged at error)
        // (9f (B): the run for its variant's serving proof, recorded with the line AFTER the lock -- the cache's
        //  locks and the store's reads never under the arena's)
        std::string proof_key = {};
        std::shared_ptr<const foxburrow::plan::PlanVariant> proof_variant = {};
        bool proof_defective = false;
        std::size_t proof_residual = 0;
        bool proof_revoke = false;   // (a SERVED run defective or past the residual it was funded with)
        // (E35, E59: an undeclared class's native callers -- off-program, kept -- raw under the lock, resolved when
        //  said, each list under its label)
        struct Callers {
            const char* label = "";
            std::vector<std::uintptr_t> addresses;
        };
        std::vector<Callers> callers = {};
    };
    std::vector<RegionReport> region_reports_;   // (runs reported under the lock, said by its ReportingLock)
    // The arena lock of every path whose work may end a stage's region (a stage's close or retirement, an
    // allocation's shadow placement, a free): the region reports queued under it are taken while it is held and said
    // after it is released -- logged, and fed to their variants' proofs (note_variant_run takes plan-cache locks,
    // never under the arena's). Every queued report is said by the lock it was queued under, so no run waits for a
    // later stage to reach its proof (a defective one would otherwise leave its variant served meanwhile). A path
    // that ends without the lock held leaves its reports to the next. A report queued under any other lock of the
    // arena is said as a defect (queue_region_report_locked_), never left waiting unsaid.
    class ReportingLock {
    public:
        explicit ReportingLock(Arena& arena) : arena_(arena), lock_(arena.mu_) { arena_.reporting_ = true; }
        ReportingLock(const ReportingLock&) = delete;
        ReportingLock& operator=(const ReportingLock&) = delete;
        ~ReportingLock();
        void lock() {
            lock_.lock();
            arena_.reporting_ = true;
        }
        void unlock() {
            arena_.reporting_ = false;
            lock_.unlock();
        }
    private:
        Arena& arena_;
        std::unique_lock<std::mutex> lock_;
    };
    bool reporting_ = false;   // (under mu_: the lock held is a ReportingLock)
    // (under mu_: reports queued under a lock that does not say them, and reports lost to a failed queue -- each
    //  said, after the lock, by the next ReportingLock; never file work under the arena's lock)
    std::uint64_t unsaid_reports_ = 0, lost_reports_ = 0;
    // A run's report queued under the lock (its ReportingLock says it); under another lock, counted a defect of the
    // path (its proof run waits for the next ReportingLock, which says the count); a report that cannot be queued,
    // counted lost (its proof run with it), said the same way.
    void queue_region_report_locked_(RegionReport report) noexcept;
    // (shadow regions: each placement by the pool block that served it)
    std::unordered_map<std::uintptr_t, RegionSpan> shadow_spans_;
    // (`final`: the owner's release, its stage over; otherwise the owner goes on, and a stage run's offsets the pool
    //  held are offered again for its next pool: the cursor walks the whole stage)
    void retire_execution_pool_(const std::string& owner, bool final) noexcept;
    // A region's end, under the lock: released now with its report queued, or, sub-spans still live, at the last
    // one's free (held).
    void end_region_locked_(StageRegion& region) noexcept;
    // The queued reports, logged and fed to their proofs (after the lock: ReportingLock).
    void log_region_reports_(std::vector<RegionReport> reports) noexcept;
    // A sub-span's free (false: `base` is none); the region released when its pool has retired and this was its
    // last live sub-span.
    bool free_region_span_locked_(std::uintptr_t base) noexcept;
    // A region ended with sub-spans live, released when its last one goes (served or measured).
    void release_if_done_locked_(StageRegion& region) noexcept;
    // A measured placement's pool block gone (freed, unwound, quarantined): its range freed or fenced, its record
    // dropped; then the region released if it was its last.
    // (`fence`: the range is fenced whatever the record says -- a quarantined block; `unmade`: the block never
    //  reached a user -- its placement is taken back out of the counts)
    void shadow_forget_locked_(std::uintptr_t base, bool fence = false, bool unmade = false) noexcept;
    // A shadow region's pending placement kept against the pool block that served it (true: kept).
    bool shadow_place_locked_(StageRegion& r, const std::shared_ptr<StageRegion>& region,
                              std::uintptr_t base) noexcept;
    // The region block given back (to its pool's cache or behind its streams' events) and its run reported (the
    // report's line returned, for the caller to log after the lock).
    RegionReport release_region_locked_(StageRegion& region) noexcept;
    void drain_pool_caches_locked_() noexcept;
    bool free_pool_block_locked_(std::uintptr_t base) noexcept;
    [[nodiscard]] std::vector<std::size_t> pool_block_sizes_locked_(PoolId id, bool live_only) const;
    // Call before setting block.cached: enters the block in its pool's reuse
    // index unless it is already cached (and so already indexed).
    void index_cached_block_locked_(PrivatePool& pool, const PoolBlock& block) noexcept;
    // Failed completion proofs retain their complete VMM spans until abandon.
    // Keep identity after removing pending_blocks_: successful sibling events
    // and late interior frees must never turn a quarantined span into free VA.
    std::map<std::uintptr_t, std::size_t> quarantined_spans_;
    [[nodiscard]] bool quarantined_locked_(std::uintptr_t base) const noexcept;
    void quarantine_locked_(Span span) noexcept;
    // Per-stream FIFO of (event, block base). Front-to-back, stop at not-ready.
    std::unordered_map<cudaStream_t,
                       std::deque<std::pair<cudaEvent_t, std::uintptr_t>>> pending_events_;
    std::size_t              pending_bytes_ = 0;
    // Every change of pending_bytes_ goes through these, which mirror it into the space (E37: the execution
    // claims' pending-free peak, VmmSpace::note_pending_free_bytes).
    void pending_add_locked_(std::size_t bytes) noexcept;
    void pending_sub_locked_(std::size_t bytes) noexcept;
    // D52: bytes quarantined because their event errored with something other
    // than NotReady — a poisoned context, not a retired event. A dying DMA may
    // still touch these blocks, so they are withdrawn from the pending flow
    // WITHOUT returning to a band; only abandon_device (P4) reclaims them by
    // freeing the whole carve. Nonzero = the device is dying; surfaced loudly.
    std::size_t              poisoned_bytes_ = 0;
    std::atomic<bool>        completion_failed_{false};
    std::atomic<std::size_t> standing_reservation_{0};   // see set_standing_reservation
    // Set by abandon(): the carve's addresses are dead with their context.
    std::atomic<bool>        abandoned_{false};
    StreamStats              sstats_{};
    // Events are recycled: creating and destroying one per deferred free is a
    // driver round trip on the hot path.
    std::vector<cudaEvent_t> event_pool_;
    // Events whose record FAILED. Kept out of the pool (poison-pill rule) and
    // NOT destroyed here: take_event_locked_ hands out RECYCLED handles that
    // drain_pending_locked_ / the fence sweep pushed back, and settle_wait /
    // the pending-wait rung copy such handles out and poll them with mu_
    // released -- destroying one under that poll is a driver-handle UAF.
    // Never destroyed (abandon() drops them with the context). Grows only on
    // record failures, i.e. driver distress: a bounded handle leak, accepted.
    std::vector<cudaEvent_t> dead_events_;
    [[nodiscard]] cudaEvent_t take_event_locked_() noexcept;
    void        release_immediate_locked_(std::uintptr_t base) noexcept;
    bool        deallocate_locked_(std::uintptr_t base) noexcept;
    std::size_t drain_pending_locked_(bool block) noexcept;
    bool wait_events_(const std::vector<cudaEvent_t>& events, int ms) noexcept;

    // ---- vacate fences (slot spans) ----------------------------------------
    // Slot spans are exempt from record_use/deallocate stream tracking BY
    // DESIGN (wholesale reclaim), so nothing parked a vacated span behind
    // the lane streams that may still have kernels reading it — and the
    // host-immediate vacate→harvest→cuMemUnmap chain is the proven
    // context-death class. One fence per vacated span: an event per live
    // lane stream, recorded at vacate under mu_ (bounded, like deallocate's
    // per-stream records), with the space-side guard registered atomically
    // inside idle_span/release_span_fenced. sweep_slot_fences_locked_ lifts
    // the guard once every event fires; a WEDGED fence (event error = dying
    // context, the D52 shape) QUARANTINES the span instead — the same
    // machinery drain_pending's poisoned blocks use: the granules leave the
    // idle census (no phantom idle_bytes() for torch's flush logic, r1
    // audit MEDIUM), stay excluded from every harvest and from
    // reclaim_span (the covering slot cold-reloads), and only abandon()
    // reclaims them. The span extent is carried for exactly that call.
    struct SlotFence {
        Span span{};
        std::vector<cudaEvent_t> events;
    };
    std::unordered_map<std::uintptr_t, SlotFence> slot_fences_;
    // `degraded`, when non-null, is set true if any live lane stream FAILED
    // to get an event recorded (create/record failure — driver distress).
    // An empty return with *degraded==true means the fence could not be
    // armed AT ALL; the vacate arms keep the slot instead of proceeding
    // unfenced (audit r4: the silent all-fail arm restored the pre-fix
    // vacate→harvest→unmap behaviour in exactly the regime that kills).
    [[nodiscard]] std::vector<cudaEvent_t>
    record_vacate_events_locked_(bool* degraded = nullptr,
                                const std::vector<cudaStream_t>* extra = nullptr) noexcept;
    void sweep_slot_fences_locked_() noexcept;

    // Bounding interval over every slot span, so the free path can skip the
    // slot scan with two comparisons. Frees are the hot path -- a stage does
    // ~58k of them -- and all but a handful are scratch addresses nowhere near
    // the slot region.
    std::uintptr_t slot_lo_ = 0;
    std::uintptr_t slot_hi_ = 0;
    [[nodiscard]] bool in_slot_region_(std::uintptr_t p) const noexcept {
        return p >= slot_lo_ && p < slot_hi_;
    }
    // Pins held on tenants that have NO slot -- the band-backed components (LTX,
    // H3) whose loaders hand-place tensors instead of walking a module. Kept so
    // pin/unpin stay symmetric; the protection itself lives on the residency
    // row, which is what the evictable lister consults.
    std::unordered_map<std::string, std::uint32_t> band_pins_;
    // THE core (WORKING_PLAN 2.1-2.6). Everything the six bands, the
    // LaneHeap and the elastic region used to be.
    VmmSpace           space_;
    // Live-transient index (plan 2.3.e): base -> {lane, bytes}, entries added
    // on Transient serves, erased where the bytes genuinely return to service
    // (the immediate tail and release_immediate_locked_). drain_lane's
    // stage-boundary residual tripwire (>16 MiB left = upstream leak) reads
    // it per lane; the free path resolves a base's length from it. One flat
    // map, the shape lane_heap_live_ had, because the free path looks up by
    // ADDRESS and only drain_lane ever filters by lane.
    struct LaneLive {
        std::uint32_t lane;
        std::size_t   bytes;
        // The logical decrement fired (free issued). Guards the settle path
        // against double-decrementing, and covers release_immediate callers
        // that never went through deallocate (rollbacks).
        bool          logical_freed = false;
        // Lifetime::Workspace — library scratch (cuBLAS/cuBLASLt/cuDNN).
        //
        // IT COUNTS TOWARD THE WATERMARK AND NOT TOWARD THE RESIDUAL, and the
        // two are different questions. The watermark asks what the lane
        // concurrently needed, and scratch is part of that. drain_lane's
        // residual asks what a stage LEFT BEHIND that it should have freed —
        // and cuBLAS keeps its workspace for the life of the (handle, stream)
        // BY DESIGN (gpu_runner's warm-up mints 2 GiB of it across a video
        // card's four lanes, before any stage runs). Counting that as residual
        // would fire the >16 MiB tripwire at every stage boundary on every
        // lane, for memory that is behaving exactly as intended, and a
        // tripwire that always fires is a tripwire nobody reads.
        bool          workspace     = false;
        bool          published     = false; // stage output or registered graph IO
    };
    std::unordered_map<std::uintptr_t, LaneLive> lane_live_;
    // There is deliberately NO settle-time byte counter beside these: the
    // map (with its per-block logical_freed flag) already answers every
    // physical question, and the r-ws audit found the old lane_live_bytes_
    // written twice and read nowhere.
    std::size_t        lane_logical_bytes_[kMaxLanes]{};  // free-issued (watermark feed)
    std::size_t        lane_peak_[kMaxLanes]{};           // peak of LOGICAL
    // See durable_unslotted(). Atomics, not mu_-guarded members: they are
    // written on the allocate fast path and read from the census thread.
    std::atomic<std::uint64_t> durable_unslotted_{0};
    std::atomic<std::uint64_t> durable_unslotted_bytes_{0};
    // Issue-time logical release for the watermark; idempotent per block.
    void logical_release_locked_(std::uintptr_t base) noexcept;
    // Logical release + drop the lane index entry (bookkeeping only — never
    // touches the span). The settle path and the quarantine path share it.
    void lane_forget_locked_(std::uintptr_t base) noexcept;
    // What carve() was last handed. See last_request().
    CarveRequest        last_req_{};
    mutable std::mutex mu_;
};

// Carve every enabled device. Bounded retry that NAMES the still-resident PID
// on failure, because "cudaMalloc: out of memory" at startup with no other
// context is exactly the message that turns a routine restart into a manual
// recovery.
struct CarveOutcome {
    int         device = -1;
    bool        ok     = false;
    std::string detail;
};
std::vector<CarveOutcome> arena_carve_all(const Arena::CarveRequest& per_device,
                                          const std::vector<int>& devices);

// ---------------------------------------------------------------------------
// ArenaTable — address -> Arena, for the free path.
// ---------------------------------------------------------------------------
//
// raw_delete(void*) gives us NOTHING: no device, no stream, no size. And the
// free path cannot consult the current device -- a DataPtr minted on device 1 is
// routinely freed while device 0 is current (the WorkQueue reaper frees CUDA
// tensors from its own thread). Ownership is resolved by ADDRESS.
//
// Frozen after carve, so lookup is a lock-free binary search over <=16 entries.

class ArenaTable {
public:
    void   freeze(Arena* const* arenas, int n);
    [[nodiscard]] Arena* owner(std::uintptr_t p) const noexcept;
    [[nodiscard]] bool   frozen() const noexcept {
        return frozen_.load(std::memory_order_acquire);
    }

private:
    struct Entry {
        std::uintptr_t base  = 0;
        std::uintptr_t end   = 0;
        Arena*         arena = nullptr;
    };
    // One entry per VA WINDOW, not per device: a reservation that assembled
    // from disjoint chunks contributes several. 4x headroom over the device
    // count covers the measured fallback shapes with room to spare.
    static constexpr int kMaxEntries = kMaxDevices * 4;
    Entry             entries_[kMaxEntries]{};
    int               count_ = 0;
    std::atomic<bool> frozen_{false};
};

// ---------------------------------------------------------------------------
// Instrumentation — step 3's real deliverable.
// ---------------------------------------------------------------------------
//
// Four questions this plan's decisions rest on, answered from live traffic
// rather than from a hand-replayed tape:
//
//   1. Are transient frees interior or LIFO? (Is a free list needed at all, or
//      would a stack do?) Counts out-of-order frees and the live-vs-extent gap.
//   2. How many lanes are concurrently inside a stage, and what is each one's
//      live peak? Sizes LaneBand.
//   3. What is still live at a stage boundary, and how big? Sizes JobBand.
//   4. Which (handle, stream) workspaces exist, and under which stage? Confirms
//      the pre-placement list is complete.

struct LaneTrace {
    std::uint64_t allocs        = 0;
    std::uint64_t frees         = 0;
    std::uint64_t interior_free = 0;  // freed something that was not the edge
    std::uint64_t edge_free     = 0;  // freed the most recent live allocation
    std::size_t   live_bytes    = 0;
    std::size_t   live_peak     = 0;  // max simultaneously-live bytes
    std::size_t   extent        = 0;  // what a pure bump/stack would have needed
    std::size_t   interior_bytes_peak = 0;  // most bytes dead-but-trapped at once
};

struct DeviceTrace {
    LaneTrace     lane[kMaxLanes];
    std::uint64_t by_lifetime_allocs[kLifetimeCount]{};
    std::size_t   by_lifetime_live[kLifetimeCount]{};
    std::size_t   by_lifetime_peak[kLifetimeCount]{};
    std::uint32_t lanes_concurrent      = 0;
    std::uint32_t lanes_concurrent_peak = 0;
    std::uint64_t workspace_allocs      = 0;
    std::size_t   workspace_bytes       = 0;
};

// RAII owner scope: blocks minted inside it belong to `obj` (a live master —
// diagnostics read model.name off it) or, in the string form, to a generic
// tag for things with no object behind them. Nests; restores on destruction.
// The CALLING THREAD's current alloc owner (Tracer→Ledger step b data side):
// the resolved display name (live object first, else the scope string, else
// empty) and the object pointer when one is in scope. The shadow mirror uses
// this to tag its claims with real tenants instead of anonymous extents.
struct CurrentAllocOwner {
    std::string                          name;
    std::weak_ptr<const AllocOwner>      obj;
};
[[nodiscard]] CurrentAllocOwner current_alloc_owner();

class AllocOwnerScope {
public:
    explicit AllocOwnerScope(std::weak_ptr<const AllocOwner> obj);
    explicit AllocOwnerScope(std::string tag);
    ~AllocOwnerScope();
    AllocOwnerScope(const AllocOwnerScope&)            = delete;
    AllocOwnerScope& operator=(const AllocOwnerScope&) = delete;

private:
    std::weak_ptr<const AllocOwner> prev_obj_;
    std::string                     prev_tag_;
    bool                            obj_form_;
};

// Enabled only when [defaults] fb_allocator = shadow. Cheap enough to leave on
// (two relaxed atomics on the hot path) but not free, so it is a flag.
class Tracer {
public:
    static Tracer& instance() noexcept;

    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] bool enabled() const noexcept {
        return enabled_.load(std::memory_order_relaxed);
    }

    // One row of the live-allocation rollup the OOM inventory prints: how many
    // UNNAMED (non-registry) live blocks each (lane, lifetime) pair holds and
    // their byte sum — the "why are there 391 workspaces still allocated?!"
    // half of the picture, next to residency's named components.
    struct LiveRollup {
        std::uint32_t lane   = 0;
        Lifetime      lt     = Lifetime::Bootstrap;
        std::uint64_t blocks = 0;
        std::size_t   bytes  = 0;
    };
    [[nodiscard]] std::vector<LiveRollup> live_breakdown(int device);

    void on_alloc(int device, std::uint32_t lane, Lifetime lt,
                  std::uintptr_t p, std::size_t bytes) noexcept;
    void on_free(int device, std::uintptr_t p) noexcept;
    // Wholesale reclaim (a slot span returning to its band has no per-block
    // frees): drop every live entry in [lo, hi). Without this each slot
    // evict+reap leaves one UNet's worth of ghost entries (~1,680 blocks)
    // in the live map, and the OOM inventory reports phantom weights.
    void on_free_range(int device, std::uintptr_t lo, std::uintptr_t hi) noexcept;

    // The current allocation owner for THIS THREAD, by name — who the next
    // minted blocks belong to. ComponentLoadScope sets the component's label
    // around its load; empty restores stage-tag attribution. Returns the
    // previous value so scopes nest.
    static std::string set_alloc_owner(std::string name);

    // The OBJECT form (preferred): blocks carry a weak_ptr back to the real
    // owning object, and diagnostics read model.name off the live object.
    // The string form above is the fallback for allocations with no object
    // behind them (stage scratch, workspaces).
    static std::weak_ptr<const AllocOwner>
    set_alloc_owner_obj(std::weak_ptr<const AllocOwner> obj);

    // One extent of the 1-D ADDRESS-ORDERED memory map ("VRAM left to right").
    // Owners are real names: a component label ("yiffymix_v52XL.unet"), a
    // stage tag for scratch ("sdxl_denoise_base"), "free_space_hole",
    // "pending_free" (freed, parked behind a stream event), or "unknown" —
    // and an unknown entry is a BUG in attribution, not an acceptable answer.
    struct MapExtent {
        std::uintptr_t off   = 0;    // relative to the carve base
        std::size_t    bytes = 0;
        std::string    owner;
        Lifetime       lt    = Lifetime::Bootstrap;
        std::uint32_t  lane  = 0;
        bool           free_ = false;
        // The REAL owner object when one exists — dyncast to the concrete
        // type (a ModelBase master, a Stage) and act on it: this is what
        // lets eviction policy read `if (auto* s = dynamic_cast<Stage*>...)
        // { if (s->progress() > 0.8) wait; }` instead of string-matching.
        std::weak_ptr<const AllocOwner> obj;
    };
    // Live tracer blocks of `device`, address-sorted and coalesced by owner.
    // Free holes / pending / unknown are the CALLER's to synthesize against
    // the arena's band + pending state (gpu.cpp::log_vram_inventory does).

    void stage_begin(int device, std::uint32_t lane, const std::string& stage);
    // Reports what was STILL LIVE at the boundary -- the JobBand population.
    void stage_end(int device, std::uint32_t lane);

    void note_workspace(int device, std::size_t bytes) noexcept;

    [[nodiscard]] DeviceTrace snapshot(int device) const;
    [[nodiscard]] std::string report() const;

private:
    Tracer() = default;
    std::atomic<bool> enabled_{false};
};

}  // namespace fb
