// cuda_arena.cpp — lifetimes, address routing, and the shadow-mode tracer.

#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/plan_cache.hpp"   // note_variant_run, after the lock (9f (B))

#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/pool_simulation.hpp"   // pool_block_serves: the reuse rule the plan simulates
#include "foxburrow/stage_profiler.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include <ATen/record_function.h>
#include <c10/util/Backtrace.h>
#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <execinfo.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace fb {

// ---------------------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------------------

const char* lifetime_name(Lifetime lt) noexcept {
    switch (lt) {
        case Lifetime::Bootstrap: return "bootstrap";
        case Lifetime::Weights:   return "weights";
        case Lifetime::Ring:      return "ring";
        case Lifetime::Workspace: return "workspace";
        case Lifetime::Pool:      return "pool";
        case Lifetime::Job:       return "job";
        case Lifetime::Transient: return "transient";
    }
    return "?";
}

namespace {
// Bootstrap, not Transient: anything allocated before a stage claims a lifetime
// is by definition pre-carve or out-of-band, and must not silently land in a
// lane band that gets reset underneath it.
thread_local Lifetime      t_lifetime = Lifetime::Bootstrap;
thread_local std::uint32_t t_lane     = 0;

}  // namespace

LifetimeScope::LifetimeScope(Lifetime lt) noexcept : prev_(t_lifetime) {
    t_lifetime = lt;
}
LifetimeScope::~LifetimeScope() { t_lifetime = prev_; }
Lifetime LifetimeScope::current() noexcept { return t_lifetime; }

namespace {
thread_local std::string t_tenant;
}  // namespace

WeightTenantScope::WeightTenantScope(std::string tenant) noexcept
    : prev_(t_tenant) { t_tenant = std::move(tenant); }
WeightTenantScope::~WeightTenantScope() { t_tenant = std::move(prev_); }
const std::string& WeightTenantScope::current() noexcept { return t_tenant; }

namespace {
bool (*g_evict_hook)(int, const std::string&) = nullptr;
}  // namespace

// Diagnostic gate for the overlap assertion, set once at startup from
// [defaults] arena_verify. A plain bool rather than a runtime_tuning() call
// because this is read on the allocation hot path, and cuda_arena.cpp stays
// free of the config and libtorch headers by design.
bool g_arena_verify = false;
void set_arena_verify(bool on) noexcept { g_arena_verify = on; }

namespace {
EvictableLister g_evictable_lister = nullptr;
}  // namespace

void set_evictable_lister(EvictableLister fn) noexcept { g_evictable_lister = fn; }

void list_evictable(int device,
                    std::vector<std::pair<std::string, std::size_t>>& out) noexcept {
    out.clear();
    if (g_evictable_lister != nullptr) g_evictable_lister(device, out);
}

void set_slot_evict_hook(bool (*fn)(int, const std::string&)) noexcept {
    g_evict_hook = fn;
}

// Settle-time shadow frees (MUST item 1): the shadow Ledger counts a free
// only when the arena actually returns the bytes to service. This hook is
// the arena's announcement of that instant; without it the shadow freed at
// DataPtr death and ran gigabytes optimistic while frees sat parked behind
// stream events (the saturation taxonomy's root divergence).
static void (*g_settle_notify)(int, std::uintptr_t) = nullptr;
void set_settle_notify(void (*fn)(int, std::uintptr_t)) noexcept {
    g_settle_notify = fn;
}

// MUST 2b: Ledger-as-placer hint. Answers WHERE the Ledger would place
// `bytes` inside `window` (absolute base, 0 = no answer); the band then
// EXECUTES that choice via claim_at. Installed by cuda_allocator (the led
// lives there); called with the arena lock held, takes only the shadow
// lock — same arena→shadow order as the settle hook.
static std::uintptr_t (*g_place_hint)(int, std::size_t, Span, bool) = nullptr;
// Span-shaped byte returns (slot reap, ring release, evict) never emit a
// per-address settle — the shadow must retire everything it holds inside
// the span at the instant the arena returns it to service. THIS is the
// coverage whose absence refuted the park/settle mirror twice (runs
// 176/192: divergences exactly at span-returned addresses).
static void (*g_settle_span)(int, std::uintptr_t, std::size_t) = nullptr;
void set_settle_span(void (*fn)(int, std::uintptr_t, std::size_t)) noexcept {
    g_settle_span = fn;
}
void set_place_hint(std::uintptr_t (*fn)(int, std::size_t, Span,
                                         bool)) noexcept {
    g_place_hint = fn;
}
// Vacate-fence stream source (see the header). Function pointer for the same
// layering reason as every hook here: cuda_arena.cpp stays free of foxburrow
// and libtorch types, and Lane lives above it.
static LaneStreamLister g_lane_stream_lister = nullptr;
void set_lane_stream_lister(LaneStreamLister fn) noexcept {
    g_lane_stream_lister = fn;
}
static FillStreamOf g_fill_stream_of = nullptr;
void set_fill_stream_of(FillStreamOf fn) noexcept {
    g_fill_stream_of = fn;
}
// Returns whether the bytes are actually free now. False means the owner
// declined -- something is still forwarding through that module -- and the
// caller must leave the slot alone. With no hook installed nothing can have
// been released, so the honest answer is false rather than a hopeful true.
bool notify_slot_evicted(int device, const std::string& tenant) noexcept {
    return g_evict_hook != nullptr && g_evict_hook(device, tenant);
}

// P6 slot-pin authority (see header). armed=false keeps the slot's own
// pins_ authoritative; the hook is still consulted nowhere (derive-ab does
// the pre-flip scoring at the caller). armed=true makes the Ledger's answer
// the one plan_fill obeys — same source feeding both by propagation, so the
// flip is behaviorally proven-identical before it ever arms.
static bool (*g_slot_pinned_hook)(int, const std::string&) = nullptr;

void set_slot_pin_authority(bool (*pinned)(int, const std::string&),
                            bool armed) noexcept {
    g_slot_pinned_hook     = pinned;
    (void)armed;   // 2d: authority is unconditional; the hook's presence is the arm
}

static std::uint64_t (*g_slot_bytes_hook)(int, const std::string&) = nullptr;

void set_slot_occupancy_authority(
    std::uint64_t (*bytes)(int, const std::string&), bool armed) noexcept {
    g_slot_bytes_hook       = bytes;
    (void)armed;
}

void          set_lane(std::uint32_t lane) noexcept { t_lane = lane; }
std::uint32_t current_lane() noexcept { return t_lane; }

// Process-wide, not per lane: the stage boundary resets every lane's transient
// band, and a cache that spans lanes (one per module, indexed by lane) has to
// invalidate all of its slots when any boundary passes. Relaxed is enough --
// this only ever needs to CHANGE, and the read and the bump are separated by a
// whole stage.
namespace { std::atomic<std::uint64_t> g_stage_epoch{1}; }
void          bump_stage_epoch() noexcept { g_stage_epoch.fetch_add(1, std::memory_order_relaxed); }
std::uint64_t stage_epoch()      noexcept { return g_stage_epoch.load(std::memory_order_relaxed); }

// See the note in cuda_arena.hpp. One small string per (device, lane), written
// at stage boundaries and read only on a failure, so the mutex is never on a
// hot path.
namespace {
std::mutex  g_act_mu;
std::string g_act[kMaxDevices][kMaxLanes];
}  // namespace

void set_lane_activity(int device, std::uint32_t lane, std::string what) {
    if (device < 0 || device >= static_cast<int>(kMaxDevices) || lane >= kMaxLanes) return;
    std::lock_guard<std::mutex> lk(g_act_mu);
    g_act[device][lane] = std::move(what);
}

std::string lane_activity_snapshot(int device) {
    if (device < 0 || device >= static_cast<int>(kMaxDevices)) return {};
    std::lock_guard<std::mutex> lk(g_act_mu);
    std::string out;
    for (std::uint32_t l = 0; l < kMaxLanes; ++l) {
        if (g_act[device][l].empty()) continue;
        if (!out.empty()) out += ' ';
        out += "lane" + std::to_string(l) + "=" + g_act[device][l];
    }
    return out.empty() ? std::string("(nothing recorded)") : out;
}

// ---------------------------------------------------------------------------
// ArenaTable
// ---------------------------------------------------------------------------

void ArenaTable::freeze(Arena* const* arenas, int n) {
    count_ = 0;
    for (int i = 0; i < n; ++i) {
        Arena* a = arenas[i];
        if (a == nullptr || !a->carved()) continue;
        // One entry per VA WINDOW: the reservation can be several disjoint
        // chunks, and every one of them routes frees to this arena.
        for (const Span& w : a->va_windows()) {
            if (count_ >= kMaxEntries) {
                spdlog::error("[fb-alloc] ArenaTable overflow at dev={}: VA "
                              "window 0x{:x}+{} MiB NOT routed — frees in it "
                              "will fall through to stock and leak",
                              a->device(), w.base, w.bytes >> 20);
                break;
            }
            entries_[count_++] = Entry{w.base, w.end(), a};
        }
    }
    std::sort(entries_, entries_ + count_,
              [](const Entry& x, const Entry& y) { return x.base < y.base; });
    frozen_.store(true, std::memory_order_release);
}

Arena* ArenaTable::owner(std::uintptr_t p) const noexcept {
    // No lock: immutable once frozen, and this is the hot free path. Before
    // freeze there is nothing to own, which is exactly shadow mode.
    if (!frozen_.load(std::memory_order_acquire)) return nullptr;
    int lo = 0, hi = count_ - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (p < entries_[mid].base)      hi = mid - 1;
        else if (p >= entries_[mid].end) lo = mid + 1;
        else                             return entries_[mid].arena;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Tracer
// ---------------------------------------------------------------------------

namespace {

struct LiveBlock {
    std::uint32_t lane  = 0;
    Lifetime      lt    = Lifetime::Bootstrap;
    std::size_t   bytes = 0;
    std::uint64_t seq   = 0;
    std::uint32_t owner = 0;   // index into DeviceState::owner_names; 0 = none
    // The REAL owner, when one exists: a weak_ptr back to the master object.
    // Diagnostics lock it and read the name live; expired-with-live-blocks is
    // itself a leak finding the memory map prints as such.
    std::weak_ptr<const AllocOwner> obj;
};

// The current allocation OWNER for this thread — who the next minted blocks
// belong to, by NAME. Set by ComponentLoadScope (the component's label) so a
// load's weights carry their model's name, and consulted at on_alloc. When
// empty, the owner is synthesized from the lane's current stage tag — a
// transient then reads as "sdxl_denoise_base" rather than "unknown". The
// memory map the OOM inventory prints is only as honest as this tag.
thread_local std::string t_alloc_owner;
thread_local std::weak_ptr<const AllocOwner> t_alloc_owner_obj;

struct DeviceState {
    mutable std::mutex                             mu;
    std::unordered_map<std::uintptr_t, LiveBlock>  live;
    // Interned owner names. Index 0 reserved as "<none>"; lookups and inserts
    // happen under mu on the alloc path (a short string hash — measured noise
    // against the existing per-alloc work).
    std::vector<std::string>                       owner_names{"<none>"};
    std::unordered_map<std::string, std::uint32_t> owner_ids;
    DeviceTrace                                    t;
    std::uint64_t                                  seq = 0;
    // Highest sequence number currently live, per lane. A free of exactly this
    // block is an EDGE free (stack-like); anything else is INTERIOR and is what
    // makes a free list necessary rather than optional.
    std::uint64_t top_seq[kMaxLanes]{};
    std::string   stage[kMaxLanes];
    bool          in_stage[kMaxLanes]{};
    std::size_t   lane_extent[kMaxLanes]{};
    // Counters at stage_begin, so the per-stage line reports a DELTA. Without
    // this every stage reports the lane's lifetime totals, which makes a late
    // cheap stage look identical to the expensive one before it.
    LaneTrace     at_begin[kMaxLanes];
};

DeviceState& state(int device) {
    static DeviceState s[kMaxDevices];
    static DeviceState overflow;
    if (device < 0 || device >= kMaxDevices) return overflow;
    return s[device];
}

}  // namespace

Tracer& Tracer::instance() noexcept {
    static Tracer t;
    return t;
}

void Tracer::on_alloc(int device, std::uint32_t lane, Lifetime lt,
                      std::uintptr_t p, std::size_t bytes) noexcept {
    if (!enabled() || p == 0) return;
    if (lane >= kMaxLanes) lane = kMaxLanes - 1;
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);

    const std::uint64_t seq = ++s.seq;
    // Resolve the owner: the OBJECT form wins (a live master; diagnostics
    // read model.name off it). Otherwise the thread-local string tag (a load
    // with no master object), else the lane's current stage tag so scratch is
    // at least attributed to the stage that made it. Strings interned per
    // device; the object rides the block as a weak_ptr.
    std::uint32_t owner = 0;
    const bool has_obj = !t_alloc_owner_obj.expired();
    if (!has_obj) {
        const std::string& name =
            !t_alloc_owner.empty() ? t_alloc_owner : s.stage[lane];
        if (!name.empty()) {
            auto it = s.owner_ids.find(name);
            if (it == s.owner_ids.end()) {
                owner = static_cast<std::uint32_t>(s.owner_names.size());
                s.owner_names.push_back(name);
                s.owner_ids.emplace(name, owner);
            } else {
                owner = it->second;
            }
        }
    }
    s.live.emplace(p, LiveBlock{lane, lt, bytes, seq, owner,
                                has_obj ? t_alloc_owner_obj
                                        : std::weak_ptr<const AllocOwner>{}});
    s.top_seq[lane] = seq;

    LaneTrace& L = s.t.lane[lane];
    ++L.allocs;
    L.live_bytes += bytes;
    L.live_peak   = std::max(L.live_peak, L.live_bytes);
    s.lane_extent[lane] += bytes;
    L.extent = std::max(L.extent, s.lane_extent[lane]);

    const auto i = static_cast<int>(lt);
    ++s.t.by_lifetime_allocs[i];
    s.t.by_lifetime_live[i] += bytes;
    s.t.by_lifetime_peak[i]  = std::max(s.t.by_lifetime_peak[i],
                                        s.t.by_lifetime_live[i]);
}

void Tracer::on_free_range(int device, std::uintptr_t lo,
                           std::uintptr_t hi) noexcept {
    if (!enabled() || hi <= lo) return;
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);
    for (auto it = s.live.begin(); it != s.live.end();) {
        if (it->first >= lo && it->first < hi) {
            const auto& b = it->second;
            LaneTrace& L = s.t.lane[b.lane];
            L.live_bytes -= std::min(L.live_bytes, b.bytes);
            ++L.frees;
            // by_lifetime_live, as on_free does: without it every wholesale
            // span retirement left it charged forever and report()'s
            // still_live ratcheted. lane_extent is NOT touched here: on_free
            // only lowers it on an edge free (top_seq), and doing it
            // unconditionally would make the lane's next real free misclassify.
            const auto li = static_cast<int>(b.lt);
            s.t.by_lifetime_live[li] -= std::min(s.t.by_lifetime_live[li], b.bytes);
            it = s.live.erase(it);
        } else {
            ++it;
        }
    }
}

std::string Tracer::set_alloc_owner(std::string name) {
    std::string prev = std::move(t_alloc_owner);
    t_alloc_owner = std::move(name);
    return prev;
}

std::weak_ptr<const AllocOwner>
Tracer::set_alloc_owner_obj(std::weak_ptr<const AllocOwner> obj) {
    std::weak_ptr<const AllocOwner> prev = std::move(t_alloc_owner_obj);
    t_alloc_owner_obj = std::move(obj);
    return prev;
}

CurrentAllocOwner current_alloc_owner() {
    CurrentAllocOwner out;
    if (auto o = t_alloc_owner_obj.lock()) {
        out.name = o->alloc_owner_name();
        out.obj  = t_alloc_owner_obj;
    } else {
        out.name = t_alloc_owner;   // string form, possibly empty
    }
    return out;
}

AllocOwnerScope::AllocOwnerScope(std::weak_ptr<const AllocOwner> obj)
    : obj_form_(true) {
    prev_obj_ = Tracer::set_alloc_owner_obj(std::move(obj));
}
AllocOwnerScope::AllocOwnerScope(std::string tag) : obj_form_(false) {
    prev_tag_ = Tracer::set_alloc_owner(std::move(tag));
}
AllocOwnerScope::~AllocOwnerScope() {
    if (obj_form_) (void)Tracer::set_alloc_owner_obj(std::move(prev_obj_));
    else           (void)Tracer::set_alloc_owner(std::move(prev_tag_));
}


std::vector<Tracer::LiveRollup> Tracer::live_breakdown(int device) {
    std::vector<LiveRollup> out;
    if (!enabled()) return out;
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);
    // (lane, lifetime) → rollup, small fixed key space.
    LiveRollup grid[kMaxLanes][kLifetimeCount];
    for (const auto& [addr, b] : s.live) {
        (void)addr;
        auto& g  = grid[b.lane][static_cast<int>(b.lt)];
        g.lane   = b.lane;
        g.lt     = b.lt;
        g.blocks += 1;
        g.bytes  += b.bytes;
    }
    for (auto& row : grid)
        for (auto& g : row)
            if (g.blocks > 0) out.push_back(g);
    std::sort(out.begin(), out.end(),
              [](const LiveRollup& a, const LiveRollup& b) {
                  return a.bytes > b.bytes;
              });
    return out;
}

void Tracer::on_free(int device, std::uintptr_t p) noexcept {
    if (!enabled() || p == 0) return;
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);

    auto it = s.live.find(p);
    if (it == s.live.end()) return;   // allocated before tracing was enabled
    const LiveBlock b = it->second;
    s.live.erase(it);

    LaneTrace& L = s.t.lane[b.lane];
    ++L.frees;
    L.live_bytes -= std::min(L.live_bytes, b.bytes);

    if (b.seq == s.top_seq[b.lane]) {
        // Edge free: a stack allocator could have popped here.
        ++L.edge_free;
        s.lane_extent[b.lane] -= std::min(s.lane_extent[b.lane], b.bytes);
    } else {
        // Interior free: the block is dead but trapped behind a live one. This
        // is the case that decides free-list-vs-stack, and every eager op of the
        // form h = f(h) produces one -- the input dies while the output lives.
        ++L.interior_free;
        const std::size_t trapped = s.lane_extent[b.lane] - L.live_bytes;
        L.interior_bytes_peak = std::max(L.interior_bytes_peak, trapped);
    }

    const auto i = static_cast<int>(b.lt);
    s.t.by_lifetime_live[i] -= std::min(s.t.by_lifetime_live[i], b.bytes);
}

void Tracer::stage_begin(int device, std::uint32_t lane, const std::string& stage) {
    if (!enabled()) return;
    if (lane >= kMaxLanes) lane = kMaxLanes - 1;
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);
    s.stage[lane]    = stage;
    s.in_stage[lane] = true;
    s.at_begin[lane] = s.t.lane[lane];
    // Per-stage extent and peak start fresh: what this stage would have needed
    // on its own is the number that sizes a band, not what the lane has ever
    // needed cumulatively.
    s.lane_extent[lane]              = s.t.lane[lane].live_bytes;
    s.t.lane[lane].extent            = s.t.lane[lane].live_bytes;
    s.t.lane[lane].live_peak         = s.t.lane[lane].live_bytes;
    s.t.lane[lane].interior_bytes_peak = 0;
    ++s.t.lanes_concurrent;
    s.t.lanes_concurrent_peak = std::max(s.t.lanes_concurrent_peak,
                                         s.t.lanes_concurrent);
}

void Tracer::stage_end(int device, std::uint32_t lane) {
    if (!enabled()) {
        // D18 flipped mode: per-op accounting is retired, but the PROFILE
        // FEED must not die with it — admission eats these rows (measured
        // on the first flipped-stack soak: journal stage rows stopped, only
        // host telemetry flowed). The carve peak the runner's bracket
        // stashed carries the row; ingest already prefers live_peak_carve,
        // and the Tracer-only fields are honestly zero.
        foxburrow::StageProfiler::instance().record(
            device, lane >= kMaxLanes ? kMaxLanes - 1 : lane, {});
        return;
    }
    if (lane >= kMaxLanes) lane = kMaxLanes - 1;
    DeviceState& s = state(device);

    std::size_t   residual_bytes  = 0;
    std::uint32_t residual_blocks = 0;
    std::size_t   by_lt[kLifetimeCount]{};
    std::string   stage;
    LaneTrace     snap;
    LaneTrace     base;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        for (const auto& [addr, b] : s.live) {
            if (b.lane != lane) continue;
            (void)addr;
            residual_bytes += b.bytes;
            ++residual_blocks;
            by_lt[static_cast<int>(b.lt)] += b.bytes;
        }
        stage = s.stage[lane];
        snap  = s.t.lane[lane];
        base  = s.at_begin[lane];
        if (s.in_stage[lane] && s.t.lanes_concurrent > 0) --s.t.lanes_concurrent;
        s.in_stage[lane]    = false;
        s.lane_extent[lane] = residual_bytes;
    }

    // Deltas: what THIS stage did.
    const std::uint64_t d_allocs   = snap.allocs        - base.allocs;
    const std::uint64_t d_frees    = snap.frees         - base.frees;
    const std::uint64_t d_interior = snap.interior_free - base.interior_free;
    const std::uint64_t d_edge     = snap.edge_free     - base.edge_free;
    const double interior_pct =
        d_frees ? (100.0 * static_cast<double>(d_interior) /
                   static_cast<double>(d_frees))
                : 0.0;
    const double extent_ratio =
        snap.live_peak ? (static_cast<double>(snap.extent) /
                          static_cast<double>(snap.live_peak))
                       : 0.0;

    // The clean-edge criterion, per STAGE (not per step): SDXL's denoise
    // legitimately carries x / context_batch / sigmas across all 30 steps.
    std::ostringstream lt;
    for (int i = 0; i < kLifetimeCount; ++i) {
        if (by_lt[i] == 0) continue;
        lt << ' ' << lifetime_name(static_cast<Lifetime>(i)) << '='
           << (by_lt[i] >> 20) << "MiB";
    }
    spdlog::info(
        "[fb-trace] dev={} lane={} stage={} allocs={} frees={} interior={} ({:.1f}%) "
        "edge={} live_peak={}MiB extent={}MiB ({:.1f}x) trapped_peak={}MiB "
        "residual={}blk/{}MiB{}",
        device, lane, stage, d_allocs, d_frees, d_interior, interior_pct,
        d_edge, snap.live_peak >> 20, snap.extent >> 20, extent_ratio,
        snap.interior_bytes_peak >> 20, residual_blocks, residual_bytes >> 20,
        lt.str());

    // The same numbers become a persisted StageProfile row (redesign P1).
    // This log line is for eyes; the journal is what the Planner's cost model
    // will read. The OOM flag is left false here — a stage that dies in an
    // OOM unwinds through this same bracket, and marking failures is the
    // runner's knowledge, wired when the failure path starts recording too.
    {
        foxburrow::StageProfileMeasured pm;
        pm.live_peak       = snap.live_peak;
        pm.extent          = snap.extent;
        pm.trapped_peak    = snap.interior_bytes_peak;
        pm.residual_bytes  = residual_bytes;
        pm.residual_blocks = residual_blocks;
        pm.allocs          = d_allocs;
        pm.frees           = d_frees;
        pm.lifetime_count  = kLifetimeCount;
        for (int i = 0; i < kLifetimeCount; ++i) pm.by_lifetime[i] = by_lt[i];
        foxburrow::StageProfiler::instance().record(device, lane, pm);
    }
}

void Tracer::note_workspace(int device, std::size_t bytes) noexcept {
    if (!enabled()) return;
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);
    ++s.t.workspace_allocs;
    s.t.workspace_bytes += bytes;
}

DeviceTrace Tracer::snapshot(int device) const {
    DeviceState& s = state(device);
    std::lock_guard<std::mutex> lk(s.mu);
    return s.t;
}

std::string Tracer::report() const {
    std::ostringstream os;
    os << "fb allocator shadow trace\n";
    for (int d = 0; d < kMaxDevices; ++d) {
        const DeviceTrace t = snapshot(d);
        std::uint64_t allocs = 0;
        for (const auto& L : t.lane) allocs += L.allocs;
        if (allocs == 0) continue;

        os << "  dev " << d << "  lanes_peak=" << t.lanes_concurrent_peak
           << "  workspaces=" << t.workspace_allocs
           << " (" << (t.workspace_bytes >> 20) << " MiB)\n";
        for (std::uint32_t l = 0; l < kMaxLanes; ++l) {
            const LaneTrace& L = t.lane[l];
            if (L.allocs == 0) continue;
            const double interior_pct =
                L.frees ? (100.0 * static_cast<double>(L.interior_free) /
                           static_cast<double>(L.frees))
                        : 0.0;
            const double waste =
                L.live_peak ? (static_cast<double>(L.extent) /
                               static_cast<double>(L.live_peak))
                            : 0.0;
            os << "    lane " << l << ": allocs=" << L.allocs
               << " frees=" << L.frees
               << " interior=" << L.interior_free << " (" << interior_pct << "%)"
               << " edge=" << L.edge_free
               << " live_peak=" << (L.live_peak >> 20) << "MiB"
               << " extent=" << (L.extent >> 20) << "MiB"
               << " extent/live=" << waste << "x"
               << " trapped_peak=" << (L.interior_bytes_peak >> 20) << "MiB\n";
        }
        for (int i = 0; i < kLifetimeCount; ++i) {
            if (t.by_lifetime_allocs[i] == 0) continue;
            os << "    " << lifetime_name(static_cast<Lifetime>(i))
               << ": allocs=" << t.by_lifetime_allocs[i]
               << " peak=" << (t.by_lifetime_peak[i] >> 20) << "MiB"
               << " still_live=" << (t.by_lifetime_live[i] >> 20) << "MiB\n";
        }
    }
    return os.str();
}


// ---------------------------------------------------------------------------
// Band — bump + segregated free list
// ---------------------------------------------------------------------------
// The Band's method bodies are DELETED with the class (WORKING_PLAN 2.11.a).
// ---------------------------------------------------------------------------

Arena::LayoutView Arena::layout_view() const {
    LayoutView v;
    v.device = device_;
    if (!carved_.load(std::memory_order_acquire)) return v;

    // The space's own numbers first — its lock, not ours.
    const VmmSpace::Stats st = space_.stats();
    std::vector<std::string> space_lines = space_.layout_lines();

    std::lock_guard<std::mutex> lk(mu_);
    v.arena        = span_;
    v.admissible = st.available_bytes();
    v.pending_free = pending_bytes_;
    v.poisoned     = poisoned_bytes_ + st.quarantined;
    // The workspace band, in lockstep with max_contiguous_bytes() — this feeds
    // the same capacity dashboards, and the two disagreeing about the same
    // question is the exact class of divergence the mirrors exist to prevent.
    v.max_contiguous = space_.servable_now(VmmSpace::Band::workspace);

    // ONE view row for the unified space, where six band rows used to be.
    // The blocks are the granule commit-state map — the thing every hard
    // diagnosis this month actually needed (WORKING_PLAN section 4). The
    // granule map now carries a per-band summary in its first three lines
    // (VmmSpace::layout_lines), so an operator reading /vram can still see
    // which band was short without a second row here.
    BandView bv;
    bv.name         = "space";
    bv.base         = span_.base;
    bv.capacity     = st.budget;
    bv.live         = st.va_live;
    bv.peak         = st.committed;          // committed high-water proxy
    bv.virgin       = st.budget > st.committed + st.pool_held
                        ? st.budget - st.committed - st.pool_held : 0;
    // THE WORKSPACE BAND, in lockstep with v.max_contiguous above. This row
    // used to carry st.va_largest_free — the MAX of the two bands — while
    // max_contiguous beside it was workspace-scoped, so /vram/map answered the
    // same question with a two-band figure and a one-band figure on the same
    // card, and http_server derives `fragmented` from THIS one. The row
    // describes what a fresh transient can get, which is the workspace band's
    // claimable run; the per-band breakdown an operator needs is in the granule
    // map's first three lines (VmmSpace::layout_lines).
    bv.largest_free = st.va_largest_workspace;
    bv.blocks       = std::move(space_lines);
    v.bands.push_back(std::move(bv));

    v.slots.reserve(slots_.size());
    for (const auto& sl : slots_) {
        SlotView sv;
        sv.key      = sl.key();
        sv.base     = sl.span().base;
        sv.capacity = sl.capacity();
        sv.used     = sl.used();
        sv.tenant   = sl.tenant();
        sv.pins     = sl.pins();
        sv.from_weights_band = false;   // no bands to be from
        sv.last_use = sl.last_use();
        v.slots.push_back(std::move(sv));
    }
    for (const auto& r : rings_) { ++v.rings; v.ring_bytes += r.span().bytes; }
    return v;
}

std::vector<std::string> Arena::transient_map_lines() const {
    std::vector<std::string> out;
    if (!carved_.load(std::memory_order_acquire)) return out;
    const auto fmt = [](std::uint64_t b) -> std::string {
        char x[32];
        if (b >= (1ull << 30)) std::snprintf(x, sizeof x, "%.2fgb", b / double(1ull << 30));
        else if (b >= (1ull << 20)) std::snprintf(x, sizeof x, "%llumb",
                                                  (unsigned long long)(b >> 20));
        else std::snprintf(x, sizeof x, "%llukb", (unsigned long long)(b >> 10));
        return x;
    };
    // The space's granule/VA map is the layout now.
    for (auto& l : space_.layout_lines()) out.push_back(std::move(l));
    std::lock_guard<std::mutex> lk(mu_);
    // Per-lane live transients (the activation intermediates), aggregated so
    // a stage that mints thousands does not flood the log.
    // HELD vs PENDING-FREE, split (r-ws B3/ACC-3): "live" used to lump a
    // stage's working tensors with frees waiting on stream events, which is
    // exactly the conflation the logical/physical split removed from the
    // watermark — the inventory says which is which now.
    // Library scratch is split out rather than folded into "transient": it is
    // in lane_live_ now (it is part of the lane's working set, see
    // Arena::allocate), it behaves differently — held for the life of a
    // (handle, stream) — and an operator reading a 2 GiB "transient held" that
    // is really four lanes' cuBLAS workspaces would chase the wrong leak.
    struct LaneAgg {
        std::uint64_t count = 0, held = 0, pending = 0, largest = 0, ws = 0;
    };
    std::map<std::uint32_t, LaneAgg> per_lane;
    for (const auto& [base, info] : lane_live_) {
        (void)base;
        auto& la = per_lane[info.lane];
        la.count += 1;
        if (info.workspace) la.ws += info.bytes;
        (info.logical_freed ? la.pending : la.held) += info.bytes;
        la.largest = std::max<std::uint64_t>(la.largest, info.bytes);
    }
    for (const auto& [lane, la] : per_lane)
        out.push_back("  lane" + std::to_string(lane) + " transient held="
                      + fmt(la.held) + " pending-free=" + fmt(la.pending)
                      + " (of which lib-scratch " + fmt(la.ws) + ")"
                      + " (" + std::to_string(la.count) + " blk, largest "
                      + fmt(la.largest) + ")");
    return out;
}

std::optional<Span> WeightSlot::bump(std::size_t bytes) noexcept {
    const std::size_t need = align_up(bytes);
    if (need > span_.bytes - bump_) return std::nullopt;
    Span out{span_.base + bump_, need};
    bump_ += need;
    return out;
}

std::uint64_t WeightSlot::next_gen() noexcept {
    static std::atomic<std::uint64_t> g{0};
    return g.fetch_add(1, std::memory_order_relaxed) + 1;
}

bool WeightSlot::begin_fill(std::string tenant) noexcept {
    const bool refill = occupied() && tenant_ != tenant;
    // Reset the cursor. This is what makes the walk reproduce the previous
    // layout byte for byte: the loader calls bump() in the same order for the
    // same module, so every tensor lands on the address it had last time.
    bump_  = 0;
    tenant_ = std::move(tenant);
    // The bytes now mean something else. Anything holding a reference to what
    // was here is holding garbage, and generation() is how it finds out.
    gen_ = next_gen();
    // The just-loaded bytes are unprotected until the consumer takes its first
    // pin (up in the load caller, a few instructions after end_fill drops
    // filling_keys_). Guard that window: plan_fill will refuse to refill this
    // slot until the pin lands. Cleared by WeightSlot::pin().
    fresh_unpinned_ = true;
    return refill;
}

bool WeightSlot::release() noexcept {
    if (pins_ > 0) return false;
    // Keep the name past the release: the reap's vacate fence labels its
    // [unmap-audit] record with WHO was displaced, and by the time the reap
    // runs, tenant_ is empty by definition.
    if (!tenant_.empty()) last_tenant_ = tenant_;
    tenant_.clear();
    bump_ = 0;
    gen_ = next_gen();
    // pins_ == 0 with policy_pins_ > 0 is a bookkeeping leak (a policy pin
    // released through the non-policy path) — carrying it forward poisons
    // max_admissible_bytes' immovable sum forever. Zero it with the tenant.
    policy_pins_ = 0;
    // A released slot is nobody's fresh fill (r2 B1-1b): leaving the flag
    // set was inert only because every reader short-circuits on occupied()
    // first — half an escape hatch nobody should get to rediscover.
    fresh_unpinned_ = false;
    return true;
}

// ---------------------------------------------------------------------------
// Arena — weight slots
// ---------------------------------------------------------------------------

std::optional<Arena::FillPlan> Arena::plan_fill(LayoutKey key, std::size_t bytes,
                                                const std::string& tenant) {
    if (!carved()) return std::nullopt;
    if (abandoned_.load(std::memory_order_acquire)) return std::nullopt;

    // AN UNNAMED OCCUPANT GETS NO SLOT.
    //
    // Occupancy is a name: occupied() is "tenant_ is non-empty". Fill a slot
    // under an empty tenant and it reads as permanently EMPTY -- nothing can pin
    // it, no refill can recognise it as resident, and reap_free_slots hands its
    // span back to the band while every tensor in it is still live. Scratch then
    // lands on top of a loaded model.
    //
    // That is not hypothetical: the VAE reached allocate_storage_on through
    // VAECache::materialise, which called it directly instead of through
    // load_module_from_weights and so never opened a WeightTenantScope. Its
    // weights were served from an anonymous slot, reaped underneath it, and the
    // decode produced NaN -- a black frame at HTTP 200, on the very first job.
    //
    // Refusing here is the safe direction: the caller falls back to ordinary
    // band allocations, which cost real memory but belong to nobody else.
    if (tenant.empty()) {
        static std::atomic<std::uint64_t> anon{0};
        const auto k = anon.fetch_add(1, std::memory_order_relaxed);
        if (k < 4 || (k & 0x3FFu) == 0) {
            spdlog::warn("[fb-slot] dev={} key=0x{:x} refused a slot for an "
                         "UNNAMED tenant ({} MiB) -- the loader did not open a "
                         "WeightTenantScope; serving from the bands instead "
                         "(occurrence {})",
                         device_, key, bytes >> 20, k + 1);
        }
        return std::nullopt;
    }

    std::unique_lock<std::mutex> lk(mu_);

    // ONE FILLER PER SLOT AT A TIME.
    if (abandoned_.load(std::memory_order_relaxed)) return std::nullopt;
    //
    // A slot has ONE bump cursor. begin_fill resets it and every bump() advances
    // it, so two lanes filling the same layout at once interleave their walks:
    // each tensor lands at whatever offset the other thread's last bump left
    // behind, and both modules come out with their weights at the wrong
    // addresses. That is not a partial failure, it is two corrupt models.
    //
    // With N lanes on a device this is reachable whenever two jobs want the same
    // component -- which, for the SDXL checkpoint four lanes are all serving, is
    // the COMMON case rather than a rare one.
    //
    // Refusing sends the second filler to ordinary band allocations: it costs
    // that load its slot (a real allocation instead of a free refill) and
    // nothing else. Slower and correct beats fast and black.
    if (filling_keys_.count(key) > 0) {
        static std::atomic<std::uint64_t> busy{0};
        const auto k = busy.fetch_add(1, std::memory_order_relaxed);
        if (k < 4 || (k & 0xFFu) == 0)
            spdlog::info("[fb-slot] dev={} key=0x{:x} already being filled by "
                          "another lane -- serving this one from the bands "
                          "(occurrence {})", device_, key, k + 1);
        return std::nullopt;
    }

    FillPlan p;
    p.key = key;

    // SEVERAL SLOTS PER LAYOUT, chosen in this order:
    //
    //   1. the slot already holding THIS tenant  — a refill in place, free
    //   2. any UNOCCUPIED slot of this layout    — reuse, no carve, no victim
    //   3. a NEW slot, while the band can give the span  — accumulation
    //   4. the LEAST RECENTLY USED occupied slot — eviction, only under pressure
    //
    // It used to be "the first slot with this key IS the slot", which made a
    // card's capacity for models exactly one per layout and made the victim
    // whoever happened to hold it. Measured across ten checkpoints on the
    // 29952 MiB 5090: resident plateaued at 11333 MiB with 13858 MiB still
    // admissible, and 10 of 11 evictions took the model used ONE STEP earlier
    // while models idle for 300+ s survived. Steps 3 and 4 are the fix: hold
    // everything that fits, and when it stops fitting give up the coldest.
    int idx = -1;
    // COLDEST EVICTABLE SLOT OF THIS LAYOUT, HELD BY SPAN BASE.
    //
    // NOT an index. reap_free_slots_locked_() below erases unoccupied slots and
    // COMPACTS slots_, so every index captured before it shifts. An LRU victim
    // chosen up here and used after the reap therefore names a DIFFERENT slot --
    // possibly another layout's, possibly another lane's freshly loaded one --
    // and filling it tears a module that is being read. That is the NaN-decode
    // class, and it is the same invalidation that already had to be fixed in
    // commit_fill and in the weight walk. The span base is the one identity a
    // compaction cannot move.
    std::uintptr_t lru_base = 0;
    bool claimed = false;   // (E48: this plan funds the slot it names -- FillPlan::claimed)
    {
        int free_idx = -1;
        std::uint64_t lru_stamp = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            WeightSlot& sl = slots_[i];
            if (sl.key() != key) continue;
            if (sl.occupied() && sl.tenant() == tenant) { idx = static_cast<int>(i); break; }
            if (!sl.occupied()) { if (free_idx < 0) free_idx = static_cast<int>(i); continue; }
            // Only an unpinned slot is a candidate victim: a pinned one is
            // being read by a live stage right now, and taking it is a
            // use-after-free, not an eviction.
            if (sl.pins() == 0 && sl.last_use() < lru_stamp) {
                lru_stamp = sl.last_use();
                lru_base  = sl.span().base;
            }
        }
        if (idx < 0 && free_idx >= 0) idx = free_idx;   // no reap runs before use
        // Otherwise fall through to the carve below; lru_idx is the fallback if
        // the band has nothing left to give.
    }

    // A VACANT slot (reap survival) must be re-claimed before use. Success
    // is the zero-driver-call fast path: same VA, same mapping, begin_fill
    // resets the cursor, the H2D copy was owed anyway. Failure means a
    // harvester took part of the backing while it sat vacant — genuine
    // cross-layout pressure — so give the VA back and re-carve, paying the
    // cost only when memory truly moved.
    if (idx >= 0 && slots_[static_cast<std::size_t>(idx)].vacant()) {
        WeightSlot& vsl = slots_[static_cast<std::size_t>(idx)];
        const Span vsp = vsl.span();
        if (space_.reclaim_span(vsp)) {
            space_.pin(vsp, VmmSpace::kPinSpan);
            vsl.set_vacant(false);
            if (vacant_bytes_ >= vsp.bytes) vacant_bytes_ -= vsp.bytes;
            claimed = true;
            spdlog::info("[fb-slot] dev={} key=0x{:x} vacant slot reclaimed "
                         "({} MiB, 0 driver calls)", device_, key,
                         vsp.bytes >> 20);
        } else {
            if (space_.span_fenced(vsp)) return std::nullopt;
            (void)space_.release_span(vsp);
            if (vacant_bytes_ >= vsp.bytes) vacant_bytes_ -= vsp.bytes;
            slots_.erase(slots_.begin() + idx);
            recompute_slot_bounds_locked_();
            idx = -1;   // try other mapped vacancies before creating a new span
        }
    }

    // A layout change must not move bytes merely because its old layout key
    // differs. Join/split retired vacancies in place before asking VMM for new
    // VA; only the exact incoming prefix is funded and pinned. Surplus remains
    // available for another layout or a later merge back to a larger model.
    if (idx < 0) {
        if (!slot_fences_.empty()) sweep_slot_fences_locked_();
        const auto want = align_up(bytes);
        std::vector<std::size_t> vacant;
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const auto& slot = slots_[i];
            if (slot.vacant() && !slot.occupied() && !slot.pins() &&
                !filling_bases_.count(slot.span().base)) vacant.push_back(i);
        }
        std::sort(vacant.begin(), vacant.end(), [&](auto left, auto right) {
            return slots_[left].span().base < slots_[right].span().base;
        });
        struct VacancyRun { std::vector<Span> spans; std::size_t bytes = 0; };
        std::vector<VacancyRun> runs;
        for (std::size_t first = 0; first < vacant.size(); ++first) {
            VacancyRun run;
            for (auto next = first; next < vacant.size(); ++next) {
                const auto span = slots_[vacant[next]].span();
                if (!run.spans.empty() && run.spans.back().end() != span.base) break;
                if (span.bytes > SIZE_MAX - run.bytes) break;
                run.bytes += span.bytes;
                run.spans.push_back(span);
                if (run.bytes >= want) { runs.push_back(std::move(run)); break; }
            }
        }
        std::sort(runs.begin(), runs.end(), [](const auto& left, const auto& right) {
            return left.bytes < right.bytes;
        });
        // No vector allocation may fail after VMM has committed the recarve.
        slots_.reserve(slots_.size() + 1);
        for (const auto& run : runs) {
            if (!space_.recarve_vacant_spans(run.spans, want)) continue;
            const auto base = run.spans.front().base;
            const auto end = run.spans.back().end();
            std::erase_if(slots_, [&](const auto& slot) {
                return slot.span().base >= base && slot.span().base < end;
            });
            idx = static_cast<int>(slots_.size());
            slots_.emplace_back(key, Span{base, want}, WeightSlot::Home::Weights);
            space_.pin(Span{base, want}, VmmSpace::kPinSpan);
            claimed = true;
            if (run.bytes > want) {
                slots_.emplace_back(0, Span{base + want, run.bytes - want}, WeightSlot::Home::Weights);
                slots_.back().set_vacant(true);
            }
            assert(vacant_bytes_ >= want);
            vacant_bytes_ -= want;
            recompute_slot_bounds_locked_();
            spdlog::info("[fb-slot] dev={} key=0x{:x} recarved {} MiB from {} vacant span(s), "
                         "{} MiB remain vacant, 0 driver calls", device_, key, want >> 20,
                         run.spans.size(), (run.bytes - want) >> 20);
            break;
        }
    }

    // The small-layout contiguity guard (18 clip_l orphans vs the UNet run)
    // is DELETED, and the reason it stays deleted has changed.
    //
    // It used to read "under VMM an ask that fits the physical budget gets
    // contiguous VA by construction, so a small slot cannot eat a large
    // layout's run." That is TRUE OF VA AND FALSE OF BACKING, and the elision
    // cost a production incident: on maltose 2026-09-02 a 4898 MiB carve got
    // its contiguous VA instantly and then found 3811 MiB of it mapped beside
    // 5202 MiB of idle granules elsewhere on the card. Contiguous VA was never
    // the scarce thing.
    //
    // What makes it safe to stay deleted now is granule-band segregation: a
    // small DURABLE slot and a large one draw from the same band, so the
    // orphan-vs-run question is real but confined and still bounded by LRU
    // eviction under commit_oom pressure — while transient churn, which is
    // what actually shredded the run, can no longer reach these addresses at
    // all.

    // A weight slot stores the exact 512-byte-aligned tensor layout. Physical
    // driver granules are charged by VmmSpace, including shared edge granules;
    // padding each component to a ring-entry boundary would spend storage that
    // is absent from the executable representation.
    if (idx < 0) {
        const std::size_t want = align_up(bytes);
        // UNDER PRESSURE, REFILL IN PLACE — the rule that keeps steady-state
        // model switches driver-call-free. A new slot may only be carved out
        // of genuinely UNCOMMITTED budget headroom. Once committed+pool
        // fills the effective budget, carving anyway just makes the ladder
        // evict and reap an older slot, releasing and recommitting its whole
        // span through the driver — measured as ~900k driver calls in three
        // minutes of checkpoint churn (~10k per switch), where an identity
        // refill of the same-layout LRU slot costs ZERO driver traffic (same
        // span, cursor reset, the H2D copy it needed anyway). The banded
        // design had this property by construction; this rule restores it.
        if (lru_base != 0) {
            const auto sst = space_.stats();
            const auto unavailable = sst.external + sst.failed_release;
            const auto eff = sst.budget - std::min(sst.budget, unavailable);
            // + in_flight: same undercount the watchdog's identity/drift
            // sites fixed — a peer's mid-commit is driver-held NOW, and
            // pretending otherwise picks a fresh carve that the space's
            // own (in_flight-aware) budget check then thrashes against.
            //
            // + harvest_inflight: THE SAME UNDERCOUNT, ONE TERM LATER, and the
            // span-atomic budget rung made it the biggest of the two. A harvest
            // debits committed_bytes_ under mu_ and only credits pool/stash in
            // an unlocked disposition loop; between those, a whole vacated slot
            // can be missing from every other term in this sum. Reading `held`
            // short by 4898 MiB is exactly how a cheap refill-in-place becomes
            // the ~10k-driver-calls-per-model-switch regime this test exists to
            // prevent. alloc()'s own budget check has counted it since the
            // stash retrofit; this mirror could not, until the term was
            // exported.
            if (sst.committed + sst.pool_held + sst.in_flight +
                    sst.harvest_inflight + want > eff)
                idx = slot_index_at_(key, lru_base);
        }
    }

    if (idx < 0) {
        const std::size_t want = align_up(bytes);
        // A NEW SLOT, while the budget can give the span. It goes in the
        // DURABLE band: a slot is the archetypal resident, kept mapped
        // whenever it fits because re-buying it costs a PCIe transfer.
        //
        // The Backing::large intent marker is gone with the enum — it never
        // changed the mapping strategy, and the property it was reaching for
        // (a slot's eviction unit is its whole span) is now enforced where it
        // belongs: the harvest treats a vacated slot's span as atomic, so
        // nothing can take 2 MiB out of a 4898 MiB vacancy and condemn the
        // rest.
        //
        // The commit runs driver calls, so the arena lock is DROPPED around
        // it (the same no-unbounded-work-under-mu_ rule the event waits
        // follow). Two lanes racing this carve for one key at worst mint two
        // slots of that layout — legal since multi-slot, and the colder one
        // is LRU fodder — but each span is exclusively its taker's.
        auto got = VmmSpace::AllocResult{};
        lk.unlock();
        got = space_.alloc(want, VmmSpace::Band::durable, tenant, /*quiet=*/true);
        lk.lock();
        if (abandoned_.load(std::memory_order_relaxed)) return std::nullopt;
        if (got.fail != VmmSpace::Fail::ok) {
            // Budget pressure: return empty slots' spans to the space and
            // retry once. reap under mu_, commit outside it. Soft reap:
            // vacates (survival) — the granules go idle-harvestable, the VA
            // stays for zero-call reclaim.
            if (reap_free_slots_locked_() > 0) {
                lk.unlock();
                got = space_.alloc(want, VmmSpace::Band::durable, tenant, /*quiet=*/true);
                lk.lock();
            }
        }
        if (got.fail == VmmSpace::Fail::va_exhausted) {
            // Vacant spans hold VA; only VA pressure justifies destroying
            // them (hard reap = the pre-vacancy release).
            if (reap_free_slots_locked_(/*hard=*/true) > 0) {
                lk.unlock();
                got = space_.alloc(want, VmmSpace::Band::durable, tenant, /*quiet=*/true);
                lk.lock();
            }
        }
        if (got.fail == VmmSpace::Fail::ok) {
            if (abandoned_.load(std::memory_order_relaxed)) return std::nullopt;
            space_.pin(*got.span, VmmSpace::kPinSpan);
            slots_.emplace_back(key, *got.span, WeightSlot::Home::Weights);
            idx = static_cast<int>(slots_.size()) - 1;
            claimed = true;
            recompute_slot_bounds_locked_();
        } else {
            // THE CARD IS FULL FOR THIS LAYOUT. Now — and only now — evict:
            // the least recently used unpinned slot of this same layout,
            // re-resolved by span base (a reap may have compacted slots_
            // while the lock was down). Plain LRU is the whole policy — the
            // coalescing-yield override died with the bands.
            //
            // Its justification was "a refused carve under VMM means the
            // PHYSICAL budget is short, never that the free bytes are in the
            // wrong places", which the 2026-09-02 incident refuted: the bytes
            // WERE in the wrong places, 5202 MiB of them, and the carve was
            // refused anyway. The right answer was not to restore a
            // placement-aware eviction policy here but to stop the bytes
            // landing in the wrong places at all — granule-band segregation in
            // VmmSpace, which makes the old sentence true by construction
            // instead of by assertion. Plain LRU stays correct because within
            // the durable band the free bytes now genuinely are interchangeable.
            idx = slot_index_at_(key, lru_base);
            if (idx < 0) return std::nullopt;
            // The lock was DOWN across the carve attempt — a concurrent soft
            // reap may have VACATED this very slot in the window (audit F2:
            // filling a still-vacant slot H2D-copies into granules a harvest
            // can steal mid-fill — memory corruption). Re-run the reclaim.
            if (slots_[static_cast<std::size_t>(idx)].vacant()) {
                WeightSlot& vsl = slots_[static_cast<std::size_t>(idx)];
                const Span vsp = vsl.span();
                if (space_.reclaim_span(vsp)) {
                    space_.pin(vsp, VmmSpace::kPinSpan);
                    vsl.set_vacant(false);
                    if (vacant_bytes_ >= vsp.bytes) vacant_bytes_ -= vsp.bytes;
                    claimed = true;
                    spdlog::info("[fb-slot] dev={} key=0x{:x} vacant slot "
                                 "re-reclaimed post-carve ({} MiB, 0 driver "
                                 "calls)", device_, key, vsp.bytes >> 20);
                } else {
                    if (space_.span_fenced(vsp)) return std::nullopt;
                    (void)space_.release_span(vsp);
                    if (vacant_bytes_ >= vsp.bytes) vacant_bytes_ -= vsp.bytes;
                    slots_.erase(slots_.begin() + idx);
                    recompute_slot_bounds_locked_();
                    return std::nullopt;
                }
            }
        }
    }

    const WeightSlot& sl = slots_[static_cast<std::size_t>(idx)];
    // Pinned means a live stage is using these bytes. Refusing is the
    // difference between a swap and a use-after-free.
    // THE FIRST SLOT-AUTHORITY FLIP: with the Ledger armed, ITS pin view
    // answers the refusal (fed by the same residency propagation that feeds
    // pins_, measured identical by derive-ab before arming). The slot count
    // stays as the scoring shadow: any disagreement between what the
    // authority said and what pins_ would have said logs loudly.
    // Occupancy: second read transfer. The Ledger's tenant registry answers
    // "does the occupant still hold bytes" for the same tenant string; the
    // slot's own flag stays as scoring shadow.
    // P6 2d: the Ledger IS the authority — the slot-side fallback answers
    // (occupied()/pins_) are DELETED as decision inputs. The derive-ab
    // disagreement logs survive as tripwires while the slot fields remain
    // pure bookkeeping for the refill mechanics below.
    bool occupied = sl.occupied();
    if (!sl.tenant().empty() && g_slot_bytes_hook != nullptr) {
        const bool led_occ = g_slot_bytes_hook(device_, sl.tenant()) > 0;
        if (!led_occ && occupied) {
            // A STALE TENANT NAME, and it is not merely cosmetic.
            //
            // The module that filled this slot has been dropped -- its extents
            // are freed and the ledger, which is the occupancy authority, holds
            // zero bytes for the name. But the SLOT still carries the name,
            // because releasing it is the unload path's job and a module can go
            // without that path running (a pool eviction of the master, a
            // drop_copy).
            //
            // plan_fill itself was fine: it takes the ledger's answer and
            // refills. Everything ELSE that asks the slot table is not.
            // Arena::is_resident(tenant) tests occupied() && name-match, so a
            // dead model reads as RESIDENT -- the placement scorer then credits
            // that card as warm for a model it will have to reload, and the
            // reclaim ladder counts the span as an occupied victim it can
            // "free" when it is already free.
            //
            // So clear it here, where the divergence is detected, instead of
            // logging a warning about it 5 times per 10 model switches and
            // leaving the table wrong. release() refuses while pinned, which is
            // the correct guard: a pinned slot has a live reader whatever the
            // ledger thinks.
            // THE LOAD->PIN WINDOW APPLIES HERE TOO.
            //
            // fresh_unpinned() marks a slot whose fill has committed but whose
            // consumer has not taken its first pin. The ledger legitimately
            // reads zero for it -- the extents are minted as the walk proceeds
            // -- so "ledger says empty" is NOT stale state in that window, it is
            // a load in flight. Clearing there hands the slot to another lane
            // which refills it under the first one's module: NaN latents, a
            // black frame at HTTP 200, exactly the failure the refill path below
            // already refuses for. Measured as six 'NaN decode output --
            // degenerate latents' in a 24-job two-lane mixed soak.
            //
            // Only a slot that is unpinned AND not mid-handoff is genuinely
            // stale.
            // DO NOT RELEASE IT HERE. pins() == 0 does NOT mean nobody holds
            // these bytes.
            //
            // A pin spans a STAGE; a module handle outlives one. The standalone
            // VAE is held by its master across stages and shared by every lane on
            // the card, so between two decodes its slot reads pins == 0 while
            // three live modules still point into it. Releasing on a pin count
            // alone handed that span to the next filler and tore a module being
            // read -- 'NaN decode output', and a GENERATION DISAGREEMENT beside
            // it saying the slot's bytes had stopped meaning what they meant.
            //
            // Every other release path in this file asks the OWNER first, via
            // notify_slot_evicted / forget_label running the unload hook, and
            // honours a DECLINE. That is the only safe way to take a span, and
            // the refill path below already does it. So take the ledger's answer
            // for the DECISION -- which is all plan_fill needs, and what it did
            // before I added the release -- and let the ordinary eviction path
            // do the taking.
            const WeightSlot& mut = slots_[static_cast<std::size_t>(idx)];
            if (mut.fresh_unpinned()) {
                spdlog::debug("[fb-slot] dev={} '{}' reads empty in the ledger "
                              "but is freshly filled and awaiting its first pin "
                              "— NOT stale, leaving it alone",
                              device_, sl.tenant());
                occupied = true;   // live: mid-handoff, NOT stale
            } else if (mut.pins() == 0) {
                // Believed free for THIS decision only. The refill below evicts
                // it properly, through the owner's unload hook.
                spdlog::debug("[fb-slot] dev={} '{}' reads empty in the ledger; "
                              "treating the slot as available and letting the "
                              "refill path evict it through its owner",
                              device_, sl.tenant());
                occupied = false;
            } else {
                // Pinned, or release refused: the slot is genuinely in use and
                // the ledger is the one that is behind. Say so loudly, and keep
                // the bytes -- believing the ledger here is how live weights get
                // overwritten.
                spdlog::warn("[derive-ab] dev={} OCCUPANCY DISAGREEMENT on '{}': "
                             "ledger=false slot=true and the slot is PINNED",
                             device_, sl.tenant());
                occupied = true;
            }
        } else if (led_occ && !occupied) {
            // The other direction: the ledger holds bytes for a slot that
            // believes it is empty. Never silently overwrite those.
            spdlog::warn("[derive-ab] dev={} OCCUPANCY DISAGREEMENT on '{}': "
                         "ledger=true slot=false — refusing to treat as free",
                         device_, sl.tenant());
            occupied = true;
        }
        // led_occ == occupied: they agree, nothing to decide.
    }
    if (occupied && sl.tenant() != tenant) {
        // LOAD->PIN WINDOW GUARD. The occupant was just committed by begin_fill
        // and its consumer has not yet taken its first pin, so the ledger pin
        // view below still reads UNPINNED even though a stage is about to read
        // these exact bytes. Refilling now renames the slot and overwrites
        // them mid-handoff — the aliasing that produced NaN latents/contexts
        // under concurrent same-layout loads (parallel-4, run226). Refuse; the
        // caller falls back to a band allocation for THIS load (slower, real
        // memory, but nobody else's bytes). The guard lifts the instant the
        // occupant is pinned.
        if (sl.fresh_unpinned()) {
            spdlog::debug("[fb-slot] dev={} key=0x{:x} refusing refill of '{}' "
                          "(freshly loaded, awaiting first pin) — '{}' loads "
                          "outside the slot", device_, sl.key(), sl.tenant(),
                          tenant);
            return std::nullopt;
        }
        // With no external authority installed the slot's OWN pin count is
        // the authority — the pre-P6 shape, restored when the shadow ledger
        // was deleted (WORKING_PLAN 2.11.b). The hook remains consultable so
        // a future owner-audited source can take the seat the same way.
        const bool refuse = (g_slot_pinned_hook != nullptr)
                                ? g_slot_pinned_hook(device_, sl.tenant())
                                : sl.pins() > 0;
        if (g_slot_pinned_hook != nullptr && refuse != (sl.pins() > 0))
            spdlog::warn("[derive-ab] dev={} AUTHORITY DISAGREEMENT on '{}': "
                         "authority={} slot_pins={}",
                         device_, sl.tenant(), refuse, sl.pins());
        if (refuse) return std::nullopt;
    }

    // A SECOND FILL OF A LIVE TENANT IS A REWRITE, NOT A REUSE.
    //
    // "resident" used to be handed back as a plan, and the caller then
    // commit_fill'd it: cursor reset, and the walk wrote this checkpoint's
    // weights over bytes a module of the SAME tenant was already holding --
    // possibly mid-forward on another lane, possibly mid-BAKE. Measured
    // (sucrose 2026-08-17 12:59:51-54, cuda:0, 3 lanes): lane 0 filled the
    // UNet slot for yiffInHell_VANTABLACK and began an in-place LoRA bake on
    // it; lane 1 loaded the CLEAN yiffInHell_VANTABLACK 1.7 s later, matched
    // the occupant by name, got this "resident" plan, and re-walked the same
    // bytes while the bake was mutating them. Both copies came out torn:
    // every clean job that card ran afterwards sampled to x_final=nan
    // (five in a row, 13:00:47..13:01:02), and the identical race is the
    // overnight indigoFurryMixXL#bake NaN.
    //
    // A live occupant of this exact tenant means the master's own copy map
    // should have served the caller and did not (a renamed slot, a copy
    // dropped without clearing the slot). Whatever the cause, writing into
    // it cannot be right. Refuse; the caller serves this load from the bands
    // -- real memory instead of a free refill, and nobody else's bytes.
    // Slot-side occupancy is the test, not the ledger's: the ledger had NO
    // row for the clean tenant in the measured case (that is the
    // "OCCUPANCY DISAGREEMENT ledger=false slot=true" line 4 ms before the
    // torn load), while the slot very much held the bytes.
    if (sl.occupied() && sl.tenant() == tenant) {
        static std::atomic<std::uint64_t> dup{0};
        const auto k = dup.fetch_add(1, std::memory_order_relaxed);
        if (k < 16 || (k & 0x3Fu) == 0)
            spdlog::warn("[fb-slot] dev={} key=0x{:x} slot already holds a LIVE "
                         "copy of '{}' -- refusing a second fill (it would rewrite "
                         "bytes a module of that tenant is holding); this load "
                         "serves from the bands (occurrence {})",
                         device_, key, tenant, k + 1);
        return std::nullopt;
    }

    p.slot       = idx;
    p.slot_bytes = sl.capacity();
    p.base       = sl.span().base;
    p.generation = sl.generation();
    p.resident   = false;
    p.refill     = sl.occupied();
    if (p.refill) p.must_evict = sl.tenant();
    p.claimed    = claimed && !p.refill;
    return p;
}

std::size_t Arena::release_unfilled_plan(const FillPlan& plan, const char** why) noexcept {
    const auto none = [why](const char* reason) -> std::size_t {
        if (why != nullptr) *why = reason;
        return 0;
    };
    if (why != nullptr) *why = nullptr;
    if (!plan.claimed) return none("the plan funded no slot");
    // (the same admission reap_free_slots_locked_ takes: no vacate while a capture forbids it)
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return none("a capture forbids the vacate now -- deferred to a later reap");
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return none("the device is abandoned");
    for (auto& sl : slots_) {
        if (sl.key() != plan.key || sl.span().base != plan.base) continue;
        if (sl.occupied() || sl.pins() > 0 || filling_bases_.count(plan.base) > 0)
            return none("the slot is another fill's now");
        // (a fill or a release since the plan bumped it: a peer used these bytes, its kernels maybe still queued)
        if (sl.generation() != plan.generation) return none("the slot's generation moved since the plan");
        if (sl.vacant()) return none("the slot is vacant already");
        const Span sp = sl.span();
        // (unfenced: the plan funded it and no fill wrote it, so no kernel can be reading it -- reap's fence guards
        //  bytes a module was reading; the same unpin, idle and settle as reap_free_slots_locked_'s vacate)
        space_.unpin(sp, VmmSpace::kPinSpan);
        if (!space_.idle_span(sp, false, sl.last_tenant())) {
            space_.pin(sp, VmmSpace::kPinSpan);
            return none("the space did not recognise the span");
        }
        if (g_settle_span != nullptr) g_settle_span(device_, sp.base, sp.bytes);
        Tracer::instance().on_free_range(device_, sp.base, sp.end());
        sl.set_vacant(true);
        vacant_bytes_ += sp.bytes;
        return sp.bytes;
    }
    return none("no slot of the plan's key at its base any more");
}

bool Arena::ensure_ring(RingOwner owner, LayoutKey key, std::uint32_t depth,
                        std::size_t entry_bytes, const std::string& tenant) {
    if (!carved() || owner == 0 || key == 0 || depth == 0 || entry_bytes == 0)
        return false;
    if (entry_bytes > std::numeric_limits<std::size_t>::max() - (kAlign - 1))
        return false;
    // Entries share one owned VMM span. Tensor alignment reproduces the
    // declared loader layout; individual entries need no granule padding.
    const std::size_t entry = align_up(entry_bytes);
    if (entry > std::numeric_limits<std::size_t>::max() / depth) return false;
    const std::size_t want = entry * depth;
    std::unique_lock<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return false;
    const auto existing = [&]() -> RingSlot* {
        for (auto& ring : rings_)
            if (ring.owner() == owner && ring.key() == key) return &ring;
        return nullptr;
    };
    const auto compatible = [&](RingSlot& ring) {
        if (ring.retiring() || ring.depth() < depth || ring.entry_bytes() < entry)
            return false;
        if (ring.tenant().empty() && !tenant.empty()) ring.set_tenant(tenant);
        return true;
    };
    if (auto* ring = existing()) return compatible(*ring);

    // Commit outside the arena lock. Different owners keep different spans;
    // a repeated claim by this owner resolves its own winner after the gap.
    const auto allocate = [&]() {
        lk.unlock();
        auto result = space_.alloc(want, VmmSpace::Band::durable);
        lk.lock();
        return result;
    };
    auto got = allocate();
    if (abandoned_.load(std::memory_order_relaxed)) return false;
    if (got.fail != VmmSpace::Fail::ok && reap_free_slots_locked_() > 0)
        got = allocate();
    if (abandoned_.load(std::memory_order_relaxed)) return false;
    if (got.fail == VmmSpace::Fail::va_exhausted &&
        reap_free_slots_locked_(/*hard=*/true) > 0)
        got = allocate();
    // A CARD PACKED TO ITS BUDGET. The plan committed the ring's bytes, and
    // the card can still be a few MiB short of funding the span: the plan
    // counts bytes, the card funds whole granules, and residents filled the
    // rest (maltose 2026-12-08 18:53, a 4070 Super: a 90 MiB text-encoder ring
    // refused by 4 MiB with 11.6 GiB of residents on an 11.1 GiB budget; the
    // job failed, and so did the next four on that card). Nothing here
    // evicted: only free slots were reaped. Accepted work outranks a warm
    // tenant, so the ring evicts for itself, once, and what that frees is
    // waited for below like any other parked storage.
    if (got.fail != VmmSpace::Fail::ok && got.fail != VmmSpace::Fail::poisoned
        && got.fail != VmmSpace::Fail::va_exhausted) {
        lk.unlock();
        std::size_t freed = 0;
        try { freed = space_.reclaim_for(want + 2 * space_.granule()); }
        catch (const std::exception& error) {
            spdlog::warn("[fb-ring] dev={} reclaim for a {} MiB ring failed: {}", device_, want >> 20, error.what());
        }
        lk.lock();
        if (abandoned_.load(std::memory_order_relaxed)) return false;
        if (auto* ring = existing()) return compatible(*ring);
        if (freed) {
            (void)drain_pending_locked_(/*block=*/false);
            if (!slot_fences_.empty()) sweep_slot_fences_locked_();
            (void)reap_free_slots_locked_();
            got = allocate();
            spdlog::info("[fb-ring] dev={} evicted {} MiB for a {} MiB ring the card could not fund: {}",
                         device_, freed >> 20, want >> 20,
                         got.fail == VmmSpace::Fail::ok ? "served" : "still refused, waiting for what is parked");
        }
    }
    // The ring belongs to a committed plan, so its bytes are on the card;
    // they can still be parked: an evicted tenant's or a finished stage's
    // storage waits behind stream events and vacate fences, and another
    // thread's graph capture stops all mapping for a moment. Failing here
    // fails the job ("committed streaming ring could not be materialized":
    // an LTX text encode on glucose 2026-10-07 11:27:20, one stage after a
    // 1.3 GiB tenant was evicted, and 21 times before it in that log). Wait
    // for what is parked, bounded, while there is something to wait for.
    if (got.fail != VmmSpace::Fail::ok && got.fail != VmmSpace::Fail::poisoned) {
        const auto begun = std::chrono::steady_clock::now();
        while (got.fail != VmmSpace::Fail::ok && got.fail != VmmSpace::Fail::poisoned
               && !abandoned_.load(std::memory_order_relaxed)
               && (!pending_blocks_.empty() || !slot_fences_.empty() || VmmSpace::capture_gate_up())
               && std::chrono::steady_clock::now() - begun < std::chrono::seconds(2)) {
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            lk.lock();
            (void)drain_pending_locked_(/*block=*/false);
            if (!slot_fences_.empty()) sweep_slot_fences_locked_();
            (void)reap_free_slots_locked_();
            if (auto* ring = existing()) return compatible(*ring);
            got = allocate();
        }
        if (got.fail == VmmSpace::Fail::ok)
            spdlog::info("[ring-rescue] dev={} ring of {} MiB served {:.1f} ms after its first refusal",
                         device_, want >> 20, std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - begun).count());
    }
    if (abandoned_.load(std::memory_order_relaxed) ||
        got.fail != VmmSpace::Fail::ok) return false;
    if (auto* ring = existing()) {
        (void)space_.release_span(*got.span); // never served; no device reader
        return compatible(*ring);
    }
    space_.pin(*got.span, VmmSpace::kPinSpan);
    rings_.emplace_back(owner, key, *got.span, depth, entry);
    rings_.back().set_tenant(tenant);
    spdlog::info("[fb-ring] dev={} owner={} key=0x{:x} depth={} entry={} MiB "
                 "total={} MiB tenant={}",
                 device_, owner, key, depth, entry >> 20, got.span->bytes >> 20,
                 tenant.empty() ? "<unattributed>" : tenant.c_str());
    return true;
}

std::size_t Arena::ring_bytes_for_tenant(const std::string& tenant) const noexcept {
    if (!carved() || tenant.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t n = 0;
    for (const auto& r : rings_)
        if (r.tenant() == tenant) n += r.capacity();
    return n;
}

// WHICH RING THIS THREAD IS FILLING IS PER-THREAD STATE, exactly like the
// lifetime and the tenant above -- and for the same reason. It was a shared
// member on the Arena, and with more than one lane loading on a card the two
// interleave into each other:
//
//   thread A  begin_ring_block(K_a)          ring_filling_ = K_a
//   thread B  begin_ring_block(K_b)          ring_filling_ = K_b
//   thread A  allocate -> ring_filling() true, but the key is K_B, so A's
//             weights are written into B's RING ENTRY
//   thread A  end_ring_block()               ends B's ring, ring_filling_ = 0
//   thread B  allocate -> ring_filling() FALSE, so B falls through to a slot
//             claim with no tenant, is refused, and lands in the bands
//
// Both halves were in the log of the run that found this, in order: four
// "refused a slot for an UNNAMED tenant" warnings against a Z-Image ring key,
// and a Z-Image job that returned a FULLY BLACK 1024x1024 image at HTTP 200.
// The first half is the visible one and is harmless by itself -- the refusal is
// the safe direction. The first half is A corrupting B's weights, and that is
// what turns into NaN and a black frame.
//
// This did not reproduce at one lane per card, which is the only configuration
// the streaming path had ever run in.
thread_local LayoutKey t_ring_filling = 0;
thread_local RingOwner t_ring_owner = 0;

bool Arena::begin_ring_block(RingOwner owner, LayoutKey key, std::uint64_t block_index,
                             std::uint32_t min_depth) noexcept {
    if (!carved() || t_ring_filling != 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return false;
    for (auto& r : rings_)
        if (r.owner() == owner && r.key() == key && !r.retiring()) {
            // DEPTH GUARD AT THE BRACKET (audit r6): ensure_ring's refusal
            // runs under a DIFFERENT mu_ hold, so its answer is stale here —
            // a peer releasing this ring and re-carving the key shallower in
            // the gap would hand this thread entries whose reuse distance is
            // below its in-flight window (entry overwritten while the
            // forward still reads it: torn weights). Refuse at the one place
            // the fill is actually armed; the block streams from the bands.
            if (r.depth() < min_depth) {
                static std::atomic<std::uint64_t> n{0};
                const auto k = n.fetch_add(1, std::memory_order_relaxed);
                if (k < 8 || (k & 0xFFu) == 0)
                    spdlog::warn("[fb-ring] dev={} key=0x{:x} bracket refused: "
                                 "ring depth {} < in-flight window {} (ring "
                                 "swapped shallower since ensure); block "
                                 "streams from the bands (occurrence {})",
                                 device_, key, r.depth(), min_depth, k + 1);
                return false;
            }
            // ONE WRITER PER RING, for the same reason a slot has one filler.
            // active_ and bump_[active_] are per-RING state: a second lane
            // calling begin_block resets the entry the first is mid-way through
            // writing, and both blocks come out interleaved.
            //
            // Two lanes streaming the same layout is not exotic -- it is what
            // four SDXL lanes or two Anima lanes on one card do by default.
            //
            // Leaving t_ring_filling at 0 sends this thread's block to the
            // bands: a real allocation instead of a free ring entry, for that
            // block only. The Lifetime::Ring guard still stops it claiming a
            // weight slot, so there is nowhere unsafe for it to land.
            if (r.filling()) return false;
            r.begin_block(block_index);
            t_ring_filling = key;
            t_ring_owner = owner;
            return true;
        }
    return false;
}

void Arena::end_ring_block() noexcept {
    if (!carved()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (std::size_t i = 0; i < rings_.size(); ++i) {
        auto& ring = rings_[i];
        if (ring.owner() != t_ring_owner || ring.key() != t_ring_filling) continue;
        ring.end_block();
        if (ring.retiring() && ring.storage_refs() == 0) (void)retire_ring_locked_(i);
        break;
    }
    t_ring_filling = 0;
    t_ring_owner = 0;
}

// Ring releases carry the SAME vacate fence as slot reaps (audit r4: rings
// were the one wholesale release outside the fence while sharing its crash
// shape — a torched streamed job's lane stream still holds kernels READING
// ring entries when ~BlockPrefetcher drops them, and an unfenced release
// put those granules on the vacate→harvest→cuMemUnmap path). On a normal
// job-end teardown the events fire near-immediately and the next sweep
// pools them. If any required fence is missing, the arena retains the whole
// span in quarantine after the prefetcher owner is gone.
std::size_t Arena::release_ring(RingOwner owner, LayoutKey key,
                               std::optional<cudaStream_t> copy_stream) noexcept {
    if (!carved() || owner == 0 || key == 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    for (std::size_t i = 0; i < rings_.size(); ++i) {
        auto& r = rings_[i];
        if (r.owner() != owner || r.key() != key) continue;
        if (copy_stream) r.record_use(*copy_stream);
        r.retire();
        return retire_ring_locked_(i);
    }
    return 0;
}

std::size_t Arena::retire_ring_locked_(std::size_t i) noexcept {
    auto& r = rings_[i];
    if (!r.retiring() || r.storage_refs() != 0) return 0;
    const LayoutKey key = r.key();
    // Mid-write is the one moment it is genuinely unsafe to take even from
    // the owner: the walk that is filling this entry is still running.
    if (r.filling()) return 0;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) { deferred_ring_retirement_ = true; return 0; }
    const Span sp = r.span();
    // Tracer rows go BEFORE the release: once release_span returns the VA a
    // concurrent alloc can be handed it and register new rows we would
    // then erase. (On a rolled-back release the rows are simply gone from
    // the trace -- an under-report, diagnostics only.)
    Tracer::instance().on_free_range(device_, sp.base, sp.end());
    space_.unpin(sp, VmmSpace::kPinSpan);
    bool degraded = false;
    std::vector<cudaEvent_t> evs = record_vacate_events_locked_(&degraded, &r.streams());
    if (degraded) {
        dead_events_.insert(dead_events_.end(), evs.begin(), evs.end());
        quarantine_locked_(sp);
        rings_.erase(rings_.begin() + static_cast<std::ptrdiff_t>(i));
        spdlog::error("[fb-ring] dev={} key=0x{:x} quarantined {} MiB: "
                      "a required retirement fence could not be recorded",
                      device_, key, sp.bytes >> 20);
        return 0;
    }
    const bool ok = evs.empty()
        ? space_.release_span(sp)
        : space_.release_span_fenced(
              sp, "ring:" + std::to_string(key));
    if (!ok) {
        for (cudaEvent_t e : evs) event_pool_.push_back(e);
        space_.pin(sp, VmmSpace::kPinSpan);
        return 0;
    }
    // The settle (shadow admission) only now that the span is actually
    // given up: it used to fire before a release that can roll back.
    if (g_settle_span != nullptr) g_settle_span(device_, sp.base, sp.bytes);
    if (!evs.empty()) {
        auto& f = slot_fences_[sp.base];
        if (f.span.bytes == 0) f.span = sp;
        else f.span.bytes = std::max(f.span.bytes, sp.bytes);
        f.events.insert(f.events.end(), evs.begin(), evs.end());
    }
    rings_.erase(rings_.begin() + static_cast<std::ptrdiff_t>(i));
    spdlog::info("[fb-ring] dev={} key=0x{:x} released {} MiB (owner gone)",
                 device_, key, sp.bytes >> 20);
    return sp.bytes;
}

// release_unused_rings() lived here and is DELETED (r4 vacate-fence audit).
// It had zero callers since the r6 unmap-path audit, and the vacate fence
// inside it could not make it callable for a ring whose owner is alive —
// the holes are recorded at make_room's note (cuda_allocator.cpp), with the
// measured black-frame incident. Wholesale ring reclaim that proves the
// owner gone and drains the copy stream IS ~BlockPrefetcher -> release_ring.

bool Arena::ring_filling() const noexcept {
    // No lock: this is THIS thread's own bracket state. Taking mu_ here would
    // also deadlock the allocate path, which asks while already holding it.
    return carved() && !abandoned_.load(std::memory_order_acquire) && t_ring_filling != 0;
}

std::size_t Arena::ring_bytes_for(LayoutKey key) const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t bytes = 0;
    for (const auto& r : rings_) if (r.key() == key) bytes += r.capacity();
    return bytes;
}

// WHICH SLOT THIS THREAD IS FILLING IS PER-THREAD, like the lifetime, the
// tenant and the ring key. It was a shared member, and that is a PROD INCIDENT:
//
//   lane A  commit_fill      t_filling = keyA
//   lane B  commit_fill      t_filling = keyB      <- clobbers A
//   lane A  allocate         routes into B's SLOT  <- A's weights, B's home
//   lane A  end_fill         t_filling = 0
//   lane B  allocate         falls through to the weights band
//
// Both models end up with their weights split across the wrong homes, and both
// render garbage. MEASURED on Glucose at four lanes under real traffic: an SDXL
// denoise reported "x_final: mean=nan" and an LTX dit_sample reported
// "NON-FINITE=1179648" on its latent within the same second, and users got black
// images.
//
// This is the identical defect to ring_filling_, fixed earlier in this same
// file. I made that one thread-local and did not check its twin twelve lines
// away. Any "what am I currently doing" state on a shared Arena is per-thread by
// construction -- there is one Arena per DEVICE and N lanes per device.
//
// The RECLAIM guards must NOT read the thread-local: a reclaiming thread asking
// its own key learns nothing about what another lane is mid-fill on. They read
// filling_keys_, the shared set, which is what "somebody is filling this slot"
// actually means.
thread_local LayoutKey t_filling_key = 0;
// ...AND WHICH SLOT OF THAT LAYOUT. With several slots per key the key alone no
// longer names a slot, and the weight walk in allocate() bumps from whichever
// one it resolves first: the loader would write this model's tensors into
// another model's span while commit_fill opened a third. Two corrupt modules,
// presenting as the NaN / black-render class documented above. The span base is
// the stable identity — slot INDICES move when reap_free_slots_locked_ compacts
// the vector.
thread_local std::uintptr_t t_filling_base = 0;
// (E53) ...its end, when the slot's prior users were ordered onto the card's fill stream at commit_fill (0: the
// fill copies on the caller's stream)
thread_local std::uintptr_t t_filling_end = 0;
thread_local cudaStream_t t_filling_stream = nullptr;
// ...for whom (a nested fill under another tenant is a defect, said), and every slot this thread committed (a
// failed load's rollback: Arena::fill_record_*).
thread_local std::string t_filling_tenant;
thread_local std::vector<Arena::SlotIdent> t_fill_record;

bool Arena::commit_fill(const FillPlan& plan, const std::string& tenant, const char** refusal) noexcept {
    // (E48: each refusal names itself for the caller's line)
    const auto refuse = [refusal](const char* why) {
        if (refusal != nullptr) *refusal = why;
        return false;
    };
    if (refusal != nullptr) *refusal = nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return refuse("the device is abandoned");
    if (tenant.empty()) return refuse("no tenant");
    // RESOLVE BY SPAN BASE, NOT BY KEY. There are now several slots per layout,
    // so slot_index_(key) — first match — would begin_fill on a slot the plan
    // never chose: the bump cursor of one model's slot reset while another
    // model's weights are written into it. That is two corrupt modules, and it
    // would look like the NaN/black-render class this file already documents.
    // The base is the one identity that is stable between plan and commit; the
    // index is not, because reap_free_slots_locked_ compacts the vector.
    int idx = -1;
    for (std::size_t i = 0; i < slots_.size(); ++i)
        if (slots_[i].key() == plan.key && slots_[i].span().base == plan.base) {
            idx = static_cast<int>(i);
            break;
        }
    if (idx < 0) return refuse("no slot of the plan's key at its base any more");
    // REFUSE A DOUBLE COMMIT (r3 F3): plan_fill's one-filler test runs under
    // mu_ but nothing is marked until here, so two lanes racing the gap can
    // both select this base — two interleaved bump cursors is two torn
    // models. The second committer gets no begin_fill: its walk finds a
    // cursor it did not reset and degrades to the band path instead of
    // corrupting the first lane's fill.
    if (filling_bases_.count(plan.base) > 0) {
        spdlog::warn("[fb-slot] commit_fill REFUSED: base {:#x} already "
                     "mid-fill by a peer lane (plan raced the unlocked gap) "
                     "— this fill takes the band path", plan.base);
        return refuse("a peer lane is mid-fill on the base");
    }
    auto& sl = slots_[static_cast<std::size_t>(idx)];
    // The plan may outlive another complete fill, a rename, or a recarve at
    // the same address. Only the exact observed occupant can be replaced.
    if (sl.generation() != plan.generation) return refuse("the slot's generation moved since the plan");
    if (sl.tenant() != plan.must_evict) return refuse("the slot's occupant changed since the plan");
    if (sl.pins() != 0) return refuse("the slot is pinned by a live stage");
    if (sl.fresh_unpinned()) return refuse("the slot is freshly filled, awaiting its first pin");
    // THE SAME RE-CHECK plan_fill MAKES (audit F2), here too: the lock was down
    // between plan and commit while the caller evicted plan.must_evict, and a
    // concurrent soft reap can VACATE this slot in that window — unoccupied,
    // unpinned, not yet in filling_bases_, it passes reap's keep test. A
    // vacated slot keeps its key and base, so the lookup above still finds
    // it, and begin_fill + the allocate fast path would H2D straight into
    // granules a harvest is entitled to unmap mid-copy (torn weights/NaN).
    if (sl.vacant()) {
        const Span vsp = sl.span();
        if (!space_.reclaim_span(vsp)) {
            spdlog::warn("[fb-slot] commit_fill REFUSED: base {:#x} was vacated in the "
                         "plan/commit gap and is not yet reclaimable — this fill takes "
                         "the band path", plan.base);
            // Keep a fenced slot's address for later identity reuse. A later
            // plan discards it only if its backing was actually harvested.
            return refuse("the slot was vacated in the plan/commit gap and is not yet reclaimable");
        }
        space_.pin(vsp, VmmSpace::kPinSpan);
        sl.set_vacant(false);
        if (vacant_bytes_ >= vsp.bytes) vacant_bytes_ -= vsp.bytes;
        spdlog::info("[fb-slot] dev={} key=0x{:x} vacant slot re-reclaimed at commit "
                     "({} MiB)", device_, plan.key, vsp.bytes >> 20);
    }
    // (E53) THE SLOT'S PRIOR USERS, ORDERED ONTO THE FILL STREAM: the fill's copies run on its lane's fill stream
    // (never behind the lane's in-flight kernels), so whatever may still read this span waits there first. Every
    // slot not freshly CLAIMED by this plan (FillPlan::claimed: carved new, or recarved / reclaimed from vacated
    // spans, whose vacate fences reclaim_span and recarve_vacant_spans prove retired) may have readers in flight on
    // any lane -- a refill's live occupant, and a slot RELEASED but not vacated (evict_tenant: release() clears the
    // tenant, records no fence; plan_fill hands it out as an unoccupied slot) -- unpin does not fence, forget_label
    // is the host's claim only: an event is recorded now on every lane stream, as the vacate fence records them, and
    // the fill stream AND the committing lane's stream wait on them (other writes into the slot -- a kernel's, an
    // at::full -- run on the lane). A fence that cannot be ordered refuses the commit (the band path), never a write
    // unordered against a reader.
    std::uintptr_t fill_end = 0;
    cudaStream_t fill = nullptr;
    if (g_fill_stream_of != nullptr) {
        cudaStream_t lane = nullptr;   // (null: the legacy default stream -- an unsplit card's lanes -- a stream too)
        try {
            fill = g_fill_stream_of(device_, &lane);
        } catch (...) {
            return refuse("the lane's fill stream could not be made");
        }
        // (a stream no lane owns -- an external or graph stream -- has no fill stream and no vacate fence lists it:
        //  its fill would copy where no later fence orders a harvest after it -- the band path instead)
        if (fill == nullptr) return refuse("the committing stream is no lane's: no fill stream fences it");
        bool degraded = false;
        std::vector<cudaEvent_t> recorded;
        if (!plan.claimed) recorded = record_vacate_events_locked_(&degraded);
        const auto give_back = [&] { for (cudaEvent_t e : recorded) event_pool_.push_back(e); };
        if (degraded) {
            dead_events_.insert(dead_events_.end(), recorded.begin(), recorded.end());
            return refuse("a refill's fence over the occupant's readers could not be recorded");
        }
        vmm::DeviceContextGuard context(device_);
        if (!context) {
            give_back();
            return refuse("no device context to order the fill after the slot's readers");
        }
        bool ordered = true;
        for (cudaEvent_t e : recorded)
            if (cudaStreamWaitEvent(fill, e, 0) != cudaSuccess || cudaStreamWaitEvent(lane, e, 0) != cudaSuccess)
                ordered = false;
        give_back();   // (a wait captures its event's state when enqueued: the events are free again)
        if (!ordered) {
            (void)cudaGetLastError();
            return refuse("the fill could not be ordered after the slot's readers");
        }
        fill_end = plan.base + sl.span().bytes;
    }
    if (!space_.adopt_span(sl.span(), tenant)) return refuse("the space refused to adopt the span for the tenant");
    (void)sl.begin_fill(tenant);
    sl.touch(++slot_clock_);        // a fill is a use — seeds the LRU order
    t_filling_key  = plan.key;
    t_filling_base = plan.base;
    t_filling_end  = fill_end;
    t_filling_stream = fill;
    try {
        t_filling_tenant = tenant;
        t_fill_record.push_back(SlotIdent{plan.base, sl.generation()});
    } catch (...) {
        // (host memory: the load still loads; only a failed load's rollback would miss this slot -- said)
        try {
            spdlog::error("[fb-slot] dev={} slot {:#x} for '{}' not recorded: a failed load would leave it held",
                          device_, plan.base, tenant);
        } catch (...) {}
    }
    ++filling_keys_[plan.key];
    // Slot-scoped mid-fill identity (r2/r3). With the double-commit refusal
    // above, a base's count can never exceed 1 — the map is a refcount only
    // to pair mechanically with end_fill's decrement. Tripwire it (r4 F1):
    // a 2 here means the refusal was bypassed and two walks share a cursor.
    if (++filling_bases_[plan.base] > 1)
        spdlog::error("[fb-slot] filling_bases_ count {} for base {:#x} — "
                      "double-commit guard bypassed, THIS IS A BUG",
                      filling_bases_[plan.base], plan.base);
    return true;
}

bool Arena::filling_on_this_thread() noexcept { return t_filling_key != 0; }

cudaStream_t Arena::fill_stream_holding(const void* p, std::size_t bytes) noexcept {
    const auto at = reinterpret_cast<std::uintptr_t>(p);
    const bool held = t_filling_end != 0 && at >= t_filling_base && at < t_filling_end && bytes <= t_filling_end - at;
    return held ? t_filling_stream : nullptr;
}

namespace {
// (the stage thread's operator stack while a RunOpNamesScope lives: each name RecordFunction's own -- a dispatched
//  operator's schema name, stable; a string-named scope's, valid while its RecordFunction lives -- read only between
//  its begin and its end, copied into the trace line at once; a null entry: a name that could not be pushed, kept so
//  the end's pop stays paired)
thread_local std::vector<const char*> t_run_ops;
thread_local int t_run_ops_scopes = 0;
}  // namespace

Arena::RunOpNamesScope::RunOpNamesScope() noexcept {
    if (foxburrow::stage_run_trace_directory.empty()) return;
    counted_ = true;
    if (t_run_ops_scopes++ != 0) return;
    try {
        auto callback = at::RecordFunctionCallback(
            [](const at::RecordFunction& function) -> std::unique_ptr<at::ObserverContext> {
                try {
                    t_run_ops.push_back(function.name());
                } catch (...) {
                    // (host memory: no entry, so the end's pop would take the caller's -- the stack is cleared and
                    //  this stage's names stop, never misattributed)
                    t_run_ops.clear();
                }
                return nullptr;
            },
            [](const at::RecordFunction&, at::ObserverContext*) {
                if (!t_run_ops.empty()) t_run_ops.pop_back();
            }).scopes({at::RecordScope::FUNCTION});
        handle_ = at::addThreadLocalCallback(std::move(callback));
        on_ = true;
    } catch (...) {
        try {
            spdlog::error("[run-trace] the operator names could not be observed: the run trace names none");
        } catch (...) {}
    }
}

Arena::RunOpNamesScope::~RunOpNamesScope() {
    if (on_) {
        at::removeCallback(handle_);
        t_run_ops.clear();
    }
    if (counted_ && t_run_ops_scopes > 0) --t_run_ops_scopes;
}
const std::string& Arena::filling_tenant_on_this_thread() noexcept { return t_filling_tenant; }
std::size_t Arena::fill_record_mark() noexcept { return t_fill_record.size(); }
std::vector<Arena::SlotIdent> Arena::fill_record_since(std::size_t mark) {
    if (mark >= t_fill_record.size()) return {};
    return {t_fill_record.begin() + static_cast<std::ptrdiff_t>(mark), t_fill_record.end()};
}
void Arena::fill_record_truncate(std::size_t mark) noexcept {
    if (mark < t_fill_record.size()) t_fill_record.resize(mark);
}

void Arena::end_fill() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (t_filling_key != 0) {
        auto it = filling_keys_.find(t_filling_key);
        if (it != filling_keys_.end() && --it->second == 0) filling_keys_.erase(it);
    }
    if (t_filling_base != 0) {
        auto bi = filling_bases_.find(t_filling_base);
        if (bi != filling_bases_.end() && --bi->second == 0)
            filling_bases_.erase(bi);
    }
    t_filling_key  = 0;
    t_filling_base = 0;
    t_filling_end  = 0;
    t_filling_stream = nullptr;
    t_filling_tenant.clear();
}

void Arena::recompute_slot_bounds_locked_() noexcept {
    slot_lo_ = 0;
    slot_hi_ = 0;
    for (const auto& sl : slots_) {
        const auto lo = sl.span().base;
        const auto hi = lo + sl.span().bytes;
        if (slot_hi_ == 0) { slot_lo_ = lo; slot_hi_ = hi; }
        else { slot_lo_ = std::min(slot_lo_, lo); slot_hi_ = std::max(slot_hi_, hi); }
    }
}

std::size_t Arena::reap_free_slots_locked_(bool hard) noexcept {
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return 0;
    // THE GUARD LIVES HERE, for every caller. mu_ is held, and abandon()
    // stores abandoned_ under mu_, so this load is exact: after an abandon no
    // reap records vacate events (cudaSetDevice / EventCreate / EventRecord)
    // on the dead context. The rungs in allocate / plan_fill / ensure_ring
    // all re-take mu_ after dropping it around space_.alloc and reach here.
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    std::size_t freed = 0;
    std::size_t w = 0;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        auto& sl = slots_[i];
        // Keep anything a tenant still occupies, anything a live stage has
        // pinned, and the slot currently being filled -- that one has no tenant
        // recorded yet at the moment its first tensor is allocated.
        //
        // SHARED, not the thread-local: this runs on whichever thread needs
        // room, and "is ANY lane mid-fill on this slot" is the question. Asking
        // our own key would happily reap a slot another lane is writing into.
        // That requirement is absolute and unchanged.
        //
        // filling_bases_, not filling_keys_ (both are shared, so the safety
        // argument above holds identically for either). The scope is what
        // changes: multiple slots share a layout by design, so a key-scoped
        // keep-test froze EVERY sibling slot of a layout out of the reap set
        // for the whole duration of any one fill of it — the exact
        // over-scoping audit r2 B1-1a already corrected at the take-time veto
        // (see filling_bases_' declaration). The base names the one slot
        // actually being written into.
        const bool keep = sl.occupied() || sl.pins() > 0
                       || filling_bases_.count(sl.span().base) > 0;
        if (keep) {
            if (w != i) slots_[w] = std::move(slots_[i]);
            ++w;
            continue;
        }
        const Span sp = sl.span();
        if (!hard) {
            // VACATE, don't destroy (reap survival). The old release_span
            // here was the churn MULTIPLIER: it gave the VA back, so the
            // same layout's next fill carved fresh VA and funded its commit
            // by harvesting these very granules — cuMemUnmap+cuMemMap per
            // granule, 43,814 cuMem calls in one maltose device-minute, a
            // 4.9 GiB fill's alloc at 100,866 ms against a 450 ms copy.
            // Vacancy keeps VA + mapping + slot; the granule refs drop to
            // idle so REAL cross-layout pressure can still harvest them.
            if (!sl.vacant()) {
                // (settle / tracer retirement is announced BELOW, only on the
                // arms that actually give the span up — the degraded-fence and
                // idle_span-false arms keep the slot.)
                // Pin off FIRST or trim could never touch these granules —
                // an unreclaimable reservation, which the no-reserve rule
                // forbids. reclaim re-pins on reuse.
                space_.unpin(sp, VmmSpace::kPinSpan);
                // FENCE BEFORE THE REFS DROP. Slot spans never enter the
                // stream-use defer machinery (record_use exempts them by
                // design), so nothing else orders this vacate against the
                // lane streams — and a kernel enqueued against these weights
                // can trail the host by SECONDS (Episode 5: a CLIP-L evicted
                // 20 ms after a peer lane loaded it, encode kernels still
                // queued). Record one event per live lane stream NOW, while
                // refs still protect the granules; idle_span registers the
                // space-side guard atomically with the drop, and the sweep
                // lifts it when the events fire. No lister (standalone
                // tools) = no fence = today's behaviour.
                bool fence_degraded = false;
                std::vector<cudaEvent_t> fence_evs =
                    record_vacate_events_locked_(&fence_degraded);
                if (fence_degraded) {
                    // ANY degraded record keeps the slot, not just a total
                    // failure (audit r5 HIGH — the r4 fix stopped at
                    // evs.empty()). A PARTIAL set arms a fence that is
                    // missing at least one live lane stream: the recorded
                    // events fire, the sweep lifts the guard, and the
                    // harvest unmaps under the un-evented stream's still
                    // queued kernels — the five-deaths class with the fence
                    // nominally armed. Which stream loses its event is
                    // arbitrary (the pool feeds the sorted list head-first,
                    // and take_event_locked_ CREATES only when the pool is
                    // dry — i.e. precisely during concurrent-vacate bursts,
                    // when driver memory is shortest). Vacating on a partial
                    // fence is therefore the same bet as vacating unfenced.
                    // Keep the slot instead (re-pin, same shape as the
                    // idle_span-false arm below); the next reap retries.
                    // Under PERSISTENT create failure slots wedge un-vacated
                    // for reap cycles — bounded, recoverable, visible (the
                    // DEGRADED warn) — versus a context death.
                    // The partial events guard nothing: back to the pool
                    // (re-recording a pooled event is legal and resets it).
                    for (cudaEvent_t e : fence_evs) event_pool_.push_back(e);
                    space_.pin(sp, VmmSpace::kPinSpan);
                    if (w != i) slots_[w] = std::move(slots_[i]);
                    ++w;
                    continue;
                }
                if (space_.idle_span(sp, !fence_evs.empty(),
                                     sl.last_tenant())) {
                    if (g_settle_span != nullptr)
                        g_settle_span(device_, sp.base, sp.bytes);
                    Tracer::instance().on_free_range(device_, sp.base, sp.end());
                    if (!fence_evs.empty()) {
                        auto& f = slot_fences_[sp.base];
                        // UNION, never overwrite (audit r4 HIGH): a lingering
                        // same-base fence still carries the predecessor
                        // span's unfired events, and its extent is what the
                        // wedge path quarantines — shrinking it would leave
                        // the old tail outside the quarantine.
                        if (f.span.bytes == 0) f.span = sp;
                        else f.span.bytes = std::max(f.span.bytes, sp.bytes);
                        f.events.insert(f.events.end(), fence_evs.begin(),
                                        fence_evs.end());
                    }
                    sl.set_vacant(true);
                    vacant_bytes_ += sp.bytes;
                    // HONEST — AND ONLY SINCE THE HARVEST BECAME SPAN-ATOMIC.
                    //
                    // This number is what both retry rungs believe: the caller
                    // reaps, sees freed > 0, and retries a contiguous carve
                    // against it. It claimed the vacancy is "obtainable via
                    // harvest NOW", and until the harvest treated a vacancy as
                    // an atomic unit that was a claim about a pile of
                    // confetti: any concurrent transient commit could take two
                    // granules out of the middle of this span, after which the
                    // bytes were still counted here but the contiguous run
                    // they described no longer existed. That is precisely how
                    // a 4898 MiB ask gets funded out of 5202 MiB of scattered
                    // idle and then finds 3811 MiB.
                    //
                    // It holds now, and the guard is TWO mechanisms, not one.
                    // A concurrent transient can no longer see this span's
                    // granules at all (the band filter), and the one harvest
                    // that takes vacancies for its OWN retention — the
                    // span_atomic budget rung, via the cross-band escape —
                    // takes the span as a unit. That "as a unit" is the
                    // ATOMIC crossing's property only: the non-atomic
                    // consumers (trim, the DRIVER rung's crossing, yield)
                    // stop at their ask and so take a vacancy IN PART — the
                    // closing paragraph below is why that is not a phantom
                    // credit either. DO NOT LAND THIS SENTENCE AHEAD OF
                    // THOSE — on its own it would only make the rungs believe a
                    // lie more firmly.
                    //
                    // THE EXACT RESIDUAL, so nobody mistakes it for the old
                    // confetti: a granule this span SHARES with a live
                    // neighbour (durable spans are kAlignVmm-split, not
                    // granule-split) has refs != 0, so no harvest may take it —
                    // it stays mapped while the rest of the vacancy goes, and
                    // the span is then partially backed. That is not a phantom
                    // credit: stats().vacant_backed applies reclaim_span's
                    // all-or-nothing predicate, so such a span contributes ZERO
                    // to vacant_credit the moment it happens. The credit here is
                    // taken while the span is whole, which it is.
                    //
                    // Same for the disposition at the three release-side
                    // consumers (trim, driver rung, yield): they stop at their
                    // ask rather than taking a vacancy whole, so a vacancy they
                    // touch is partial by design — and vacant_backed drops it
                    // for exactly the same reason.
                    freed += sp.bytes;
                } else {
                    // Space no longer recognises the span — keep the slot,
                    // same as the old release-failure arm, and re-pin. The
                    // fence events guard nothing now; back to the pool
                    // (re-recording a pooled event is legal and resets it).
                    for (cudaEvent_t e : fence_evs) event_pool_.push_back(e);
                    space_.pin(sp, VmmSpace::kPinSpan);
                }
            }
            if (w != i) slots_[w] = std::move(slots_[i]);
            ++w;
            continue;
        }
        // HARD reap (VA pressure / empty_cache): the pre-vacancy behaviour.
        std::vector<cudaEvent_t> hard_fence_evs;
        bool hard_degraded = false;
        if (!sl.vacant()) {
            // (settle / tracer retirement is announced below, after `ok`: the
            // degraded-fence and release-failure exits keep the slot.)
            // Back to the space. The span was pinned kPinSpan at carve; the
            // pin comes off first or trim could never touch these granules.
            space_.unpin(sp, VmmSpace::kPinSpan);
            // FENCE the hard vacate too — same window as the soft arm, and
            // this path goes straight to band-idle granules, which trim and
            // the rungs would otherwise take immediately. An ALREADY-vacant
            // slot needs nothing here: its fence from the original vacate is
            // range-keyed and still standing.
            hard_fence_evs = record_vacate_events_locked_(&hard_degraded);
            if (hard_degraded) {
                // Same rule as the soft arm (audit r5 HIGH): ANY degraded
                // record — partial included — keeps the slot. A partial
                // fence is missing at least one live lane stream, and this
                // path goes straight to band-idle granules trim and the
                // rungs take immediately: releasing on it is the same bet
                // as releasing unfenced. Give the partial events back,
                // re-pin, keep the slot, let the next reap retry.
                for (cudaEvent_t e : hard_fence_evs) event_pool_.push_back(e);
                hard_fence_evs.clear();
                space_.pin(sp, VmmSpace::kPinSpan);
                if (w != i) slots_[w] = std::move(slots_[i]);
                ++w;
                continue;
            }
        }
        const bool ok = hard_fence_evs.empty()
            ? space_.release_span(sp)
            : space_.release_span_fenced(sp, sl.last_tenant());
        if (ok) {
            if (g_settle_span != nullptr)
                g_settle_span(device_, sp.base, sp.bytes);
            // The span dies wholesale — tell the tracer, or its live map
            // keeps a ghost UNet per evicted slot and the OOM inventory
            // reports phantom unnamed weights.
            Tracer::instance().on_free_range(device_, sp.base, sp.end());
        }
        if (ok && !hard_fence_evs.empty()) {
            auto& f = slot_fences_[sp.base];
            // UNION, never overwrite — see the soft arm.
            if (f.span.bytes == 0) f.span = sp;
            else f.span.bytes = std::max(f.span.bytes, sp.bytes);
            f.events.insert(f.events.end(), hard_fence_evs.begin(),
                            hard_fence_evs.end());
        }
        if (!ok) {
            for (cudaEvent_t e : hard_fence_evs) event_pool_.push_back(e);
            // The band no longer recognises this block. Dropping the slot anyway
            // would lose the region for the process's life, so keep the slot --
            // it is still a usable slot, just not reclaimable.
            if (w != i) slots_[w] = std::move(slots_[i]);
            ++w;
            continue;
        }
        if (sl.vacant() && vacant_bytes_ >= sp.bytes) vacant_bytes_ -= sp.bytes;
        freed += sp.bytes;
    }
    slots_.resize(w);
    if (freed > 0) recompute_slot_bounds_locked_();
    return freed;
}

std::size_t Arena::reap_free_slots(bool hard) noexcept {
    if (!carved()) return 0;
    // abandon() does not clear carved_, so the allocator keeps handing out
    // this arena after the device is dead. Without this guard a post-abandon
    // reap ran record_vacate_events_locked_ — event create/record/setDevice —
    // against the dead context. It degraded gracefully (every record fails,
    // the slot is kept and re-pinned, a DEGRADED warn) but it was driver
    // traffic on a device the abandon contract says must see none, and its
    // sibling sweep_slot_fences already had this exact check.
    if (abandoned_.load(std::memory_order_acquire)) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    // RE-TESTED UNDER THE LOCK. abandon() takes mu_ first and stores
    // abandoned_ inside it, so a load before the lock can read false, lose
    // the race to abandon() on the lock, and then run the reap on the dead
    // context anyway — record_vacate_events_locked_ has no check of its own.
    // The pre-lock load is the cheap fast path; this one is the guarantee.
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    // Lift what earlier vacates' events already allow, so this reap's freed
    // credit is spent against granules a harvest can actually take.
    if (!slot_fences_.empty()) sweep_slot_fences_locked_();
    return reap_free_slots_locked_(hard);
}

// big_region_begin/end are DELETED with the elastic region (2.11.a).

std::size_t Arena::settle_pending() noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    if (!slot_fences_.empty()) sweep_slot_fences_locked_();
    // NON-BLOCKING. This was cudaEventSynchronize, on the theory that reclaim
    // was failing because an eviction's frees were still parked behind events.
    //
    // THE DATA REFUTED IT: 51 calls, every one returning 0 MiB. Not once did a
    // blocking drain recover a byte -- the queue is empty when reclaim runs, so
    // the bytes an eviction frees were never sitting in it. The hypothesis was
    // wrong and the cost was not: this takes the arena lock and then blocks on
    // the GPU, which is the same shape as the two serialization bugs already
    // found tonight, and stage times went to anima_dit_sample 319647ms against a
    // 21s baseline with both cards idle.
    //
    // Kept as a non-blocking sweep because it is free there -- a cudaEventQuery
    // per active stream, stopping at the first unready front -- and harmless.
    return drain_pending_locked_(/*block=*/false);
}

std::size_t Arena::settle_wait() noexcept {
    if (!carved()) return 0;
    std::unique_lock<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    (void)drain_pending_locked_(/*block=*/false);
    if (!slot_fences_.empty()) sweep_slot_fences_locked_();
    if (pending_blocks_.empty()) return 0;
    std::vector<cudaEvent_t> heads;
    heads.reserve(pending_events_.size());
    for (const auto& kv : pending_events_)
        if (!kv.second.empty() && kv.second.front().first != nullptr)
            heads.push_back(kv.second.front().first);
    if (!heads.empty()) {
        lk.unlock();
        // Deadline-bounded (2.7.c): an event on a dying context never fires,
        // and the unbounded sync here is the lane-wedge shape. On timeout the
        // caller simply recovers less; nothing blocks forever.
        (void)wait_events_(heads, 2000);
        lk.lock();
    }
    return drain_pending_locked_(/*block=*/false);
}

std::size_t Arena::settle_wait_all() noexcept {
    if (!carved()) return 0;
    std::size_t total = 0;
    // Each settle_wait pass retires at least the head block of every stream
    // queue, so the pass count is bounded by the deepest queue; the cap is a
    // backstop against a stream whose heads never resolve (quarantined
    // events release no bytes and would otherwise read as progress-less).
    for (int pass = 0; pass < 64; ++pass) {
        const std::size_t got = settle_wait();
        total += got;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pending_blocks_.empty()) return total;
        }
        if (got == 0) break;
    }
    return total;
}

VmmSpace::TrimReport Arena::empty_cache() noexcept {
    if (!carved()) return {};
    // Settle what the events allow and return tenantless slot spans first,
    // so the space's sweep below sees the true idle set.
    (void)settle_pending();
    (void)reap_free_slots(/*hard=*/true);   // empty_cache's contract: return
                                            // everything to the driver
    return space_.empty_cache();
}

std::vector<Span> Arena::pending_spans() const noexcept {
    std::vector<Span> out;
    if (!carved()) return out;
    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(pending_blocks_.size());
    for (const auto& [base, pb] : pending_blocks_) {
        (void)base;
        out.push_back(Span{pb.base, pb.bytes});
    }
    for (auto base = capture_deferred_head_; base != 0;
         base = stream_uses_.at(base).next_deferred)
        out.push_back(Span{base, space_.live_bytes_at(base)});
    return out;
}

std::vector<std::string> Arena::plan_reclaim(std::size_t bytes) const {
    std::vector<std::string> out;
    if (!carved() || bytes == 0) return out;
    std::lock_guard<std::mutex> lk(mu_);

    // CHEAPEST COVER, not largest-first (D6). Every evicted byte is a byte
    // re-bought over PCIe 3.0 on the next request for that tenant, so the
    // right victim set is the one whose TOTAL capacity covers the deficit
    // with the least overshoot. Largest-first optimized for fewest tenants
    // displaced and produced the measured pathology: a ~264 MiB deficit
    // evicting a 4,898 MiB UNet that the very next job reloaded — ~5 GiB of
    // H2D re-bought to serve a quarter-gigabyte hole, on repeat.
    //
    //   (a) If any single unpinned slot covers the deficit, take the
    //       SMALLEST such slot — one displacement, minimal re-buy.
    //   (b) Otherwise no single slot suffices: accumulate largest-first
    //       (fewest displacements) until covered.
    //
    // Recency/heat pricing stays out: residency carries idle times, but its
    // lock is taken BEFORE the arena's on the pin path, so consulting it
    // under mu_ here inverts the documented order. The full market (reload
    // cost × demand heat, minimal-cover proofs) is the Ledger's P3 scorer.
    std::vector<const WeightSlot*> cand;
    for (const auto& sl : slots_)
        // SHARED filling_keys_ — naming a slot another lane is mid-fill on
        // would have the caller evict the tenant out from under a live write.
        if (sl.occupied() && sl.pins() == 0 &&
            filling_keys_.count(sl.key()) == 0 && !sl.fresh_unpinned())
            // fresh_unpinned: same exclusion as plan_fill and the hole plan —
            // a committed fill whose consumer has not pinned yet is mid-race,
            // not idle.
            cand.push_back(&sl);

    const WeightSlot* single = nullptr;
    for (const auto* sl : cand)
        if (sl->capacity() >= bytes &&
            (single == nullptr || sl->capacity() < single->capacity()))
            single = sl;

    std::size_t got = 0;
    if (single != nullptr) {
        got = single->capacity();
        out.push_back(single->tenant());
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const WeightSlot* a, const WeightSlot* b) {
                      return a->capacity() > b->capacity();
                  });
        for (const auto* sl : cand) {
            if (got >= bytes) break;
            got += sl->capacity();
            out.push_back(sl->tenant());
        }
    }
    // Short of the ask even after naming everything: say so by returning what
    // there is. The caller retries the allocation regardless -- a partial
    // reclaim can still succeed when the deficit was in one band rather than in
    // the arena as a whole.
    return out;
}

// plan_hole_evictions is DELETED (2.11.a) and STAYS deleted — but not for the
// reason originally given ("no contiguity misses under VMM"). There were
// contiguity misses: the 2026-09-02 maltose carve is one, and it was a BACKING
// miss rather than a VA miss, which is the distinction that sentence blurred.
// A hole planner is the wrong repair even so — it lets the holes form and then
// evicts to close them. Granule-band segregation stops transient churn minting
// them in durable space in the first place, and the harvest's span-atomic
// vacancy rule stops a partial take shredding a slot that is already dead.
// If a hole planner is ever wanted again, it needs a measurement showing holes
// forming WITHIN the durable band, which is a different claim entirely.

std::uint64_t Arena::tenant_generation(const std::string& tenant) const noexcept {
    if (!carved() || tenant.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) return sl.generation();
    return 0;
}

std::uint64_t Arena::generation_at(std::uintptr_t base) const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.span().base == base) return sl.generation();
    return 0;
}

std::uintptr_t Arena::pin_tenant(const std::string& tenant, bool policy) noexcept {
    if (!carved() || tenant.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    for (auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) {
            sl.pin(policy);
            // A PIN IS A USE, and it is the only signal of one that reaches the
            // arena: a model can be read by many stages without any allocation
            // happening, so filling alone would order slots by LOAD time and
            // call a hot, constantly-pinned model "least recently used".
            sl.touch(++slot_clock_);
            spdlog::debug("[fb-pin] dev={} PIN {} @0x{:x} -> {}",
                          device_, tenant, sl.span().base, sl.pins());
            return sl.span().base;
        }
    ++band_pins_[tenant];
    spdlog::debug("[fb-pin] dev={} PIN {} (band-backed) -> {}",
                  device_, tenant, band_pins_[tenant]);
    return 0;
}

void Arena::unpin_slot_at(std::uintptr_t base, bool policy) noexcept {
    if (!carved() || base == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return;
    for (auto& sl : slots_)
        if (sl.span().base == base) {
            if (sl.pins() == 0) {
                spdlog::warn("[fb-slot] dev={} unpin @0x{:x} ('{}') found the "
                             "slot at ZERO pins -- a double release",
                             device_, base, sl.tenant());
                return;
            }
            sl.unpin(policy);
            spdlog::debug("[fb-pin] dev={} UNPIN @0x{:x} -> {}",
                          device_, base, sl.pins());
            return;
        }
    spdlog::warn("[fb-slot] dev={} unpin @0x{:x} names no slot -- the slot was "
                 "released or recarved while pinned", device_, base);
}

std::size_t Arena::audit_slot_invariants(
        const std::function<bool(const std::string&)>& row_alive) {
    if (!carved()) return 0;
    // DETECTOR, NOT A CLEARER. An earlier draft zeroed orphaned pins here,
    // which breaks base-as-identity: a cleared slot becomes releasable, a
    // later carve can reuse its base, and the stage's eventual
    // unpin_slot_at(base) then decrements an innocent occupant. F1 (pin by
    // span base) and F2 (rename refuses duplicate names) close the leak at
    // the source; this reports if they ever fail, which is a bug report,
    // never routine maintenance.
    std::vector<std::pair<std::uintptr_t, std::string>> pinned;
    std::size_t violations = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Invariant 1: no two occupied slots share a tenant name — the exact
        // state the 2026-08-31 rename collision created, and the one a
        // rows-only liveness check CANNOT see (the orphan's name has a live
        // row: the healthy slot's).
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].occupied()) continue;
            for (std::size_t j = i + 1; j < slots_.size(); ++j)
                if (slots_[j].occupied() &&
                    slots_[j].tenant() == slots_[i].tenant()) {
                    ++violations;
                    spdlog::error("[fb-slot] dev={} DUPLICATE TENANT: slots "
                                  "@0x{:x} and @0x{:x} both hold '{}' — every "
                                  "name-keyed resolve is now ambiguous",
                                  device_, slots_[i].span().base,
                                  slots_[j].span().base, slots_[i].tenant());
                }
            if (slots_[i].pins() > 0 && slots_[i].policy_pins() == 0)
                pinned.emplace_back(slots_[i].span().base, slots_[i].tenant());
        }
    }
    // Invariant 2: a stage-pinned slot has a live residency row. ASK
    // RESIDENCY WITH NO ARENA LOCK HELD — residency -> arena is the only
    // permitted direction (the ABBA this file documents).
    for (const auto& c : pinned)
        if (!row_alive(c.second)) {
            ++violations;
            spdlog::error("[fb-slot] dev={} ORPHANED PIN: slot @0x{:x} '{}' "
                          "is pinned with NO residency row — pin and unpin "
                          "lost each other; the bytes are unreachable until "
                          "restart",
                          device_, c.first, c.second);
        }
    return violations;
}

void Arena::unpin_tenant(const std::string& tenant, bool policy) noexcept {
    if (!carved() || tenant.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return;
    for (auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) {
            sl.unpin(policy);
            spdlog::debug("[fb-pin] dev={} UNPIN {} -> {}", device_, tenant, sl.pins());
            return;
        }
    if (auto it = band_pins_.find(tenant); it != band_pins_.end()) {
        if (--it->second == 0) band_pins_.erase(it);
        return;
    }
    // Neither a slot NOR a band pin answered to that name, which means the pin
    // and the unpin disagree about the tenant -- the mismatch that made
    // WeightSlot::pins() permanently zero and let a refill land on a UNet a
    // denoise was still reading. Worth saying out loud; now it only says it
    // when it is true.
    spdlog::warn("[fb-slot] dev={} unpin found NO slot and NO band pin for "
                 "tenant '{}' -- pin and unpin disagree about the name",
                 device_, tenant);
}

bool Arena::rename_tenant(const std::string& from, const std::string& to) noexcept {
    if (!carved() || from.empty() || to.empty() || from == to) return false;
    std::lock_guard<std::mutex> lk(mu_);
    // Band pins are keyed by NAME, not by slot, so they do not travel on their
    // own the way a slot's pin count does. Merge rather than overwrite: the
    // target name may legitimately hold pins of its own already.
    // Find the slot to rename FIRST. On the healthy bake path the slot was
    // FILLED under the bake name already (sdxl_components passes the bake
    // tenant as the fill override), so no slot answers to `from` and this is
    // the documented quiet no-op — the duplicate check below must not run
    // there, or every slot-backed bake logs a false error.
    WeightSlot* target = nullptr;
    for (auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == from) { target = &sl; break; }
    if (target != nullptr) {
        // EVERY name-keyed resolve -- pin, unpin, generation, plan_fill,
        // evict -- takes the FIRST match, so a duplicate name makes those
        // five calls silently address different slots. That is the exact
        // state (glucose 2026-08-31) that orphaned a 4898 MiB pin: the
        // rename targeted a STALE same-layout slot answering to the clean
        // name while the bake's own slot already held `to`.
        for (const auto& sl : slots_)
            if (&sl != target && sl.occupied() && sl.tenant() == to) {
                spdlog::error("[fb-slot] dev={} REFUSING rename '{}' -> '{}': "
                              "slot @0x{:x} already holds that tenant. "
                              "Renaming @0x{:x} would make two slots answer "
                              "to one name.",
                              device_, from, to, sl.span().base,
                              target->span().base);
                return false;
            }
    }
    if (auto it = band_pins_.find(from); it != band_pins_.end()) {
        band_pins_[to] += it->second;
        band_pins_.erase(it);
    }
    if (target != nullptr) {
        if (!space_.rename_resource(target->span(), to)) return false;
        target->rename(to);
        return true;
    }
    return false;
}

std::optional<Arena::SlotIdent>
Arena::tenant_slot_identity(const std::string& tenant) const noexcept {
    if (!carved()) return std::nullopt;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant)
            return SlotIdent{sl.span().base, sl.generation()};
    return std::nullopt;
}

bool Arena::evict_tenant_exact(const std::string& tenant,
                               SlotIdent ident) noexcept {
    if (!carved()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& sl : slots_)
        if (sl.span().base == ident.base) {
            // Exact identity or nothing (r3 B2): a rename, refill, or
            // release since the capture bumps gen_ — the slot is no longer
            // the one the grant was about.
            if (!sl.occupied() || sl.tenant() != tenant
                || sl.generation() != ident.gen)
                return false;
            // The gen check guards idents captured BEFORE a fill; it does
            // NOT guard an ident captured DURING one (r5 B1): begin_fill
            // stamps tenant_ on its first line, so a mid-fill slot answers
            // tenant_slot_identity by name for the whole H2D walk with
            // gen_ frozen at the fill's own stamp. The base-scoped veto
            // stays, unconditionally — a legitimate owner release follows
            // a granted forget() of a REGISTERED row, and rows exist only
            // after end_fill, so this clause can never veto one. The
            // key-scoped belt is deliberately absent on this owner-only
            // path (it could orphan a never-pinned slot while a sibling
            // of the same layout fills — the D3 class).
            if (filling_bases_.count(sl.span().base) > 0) return false;
            if (!sl.release()) return false;
            space_.end_resource_lifetime(sl.span().base);
            return true;
        }
    return false;
}

bool Arena::evict_tenant(const std::string& tenant,
                         bool owner_release) noexcept {
    if (!carved()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) {
            // MID-FILL VETO, always, SLOT-scoped (audit B1 + r2 B1-1a):
            // begin_fill stamps the tenant before register_model creates
            // the residency row, so an ABSENT-row reclaim could reach a
            // slot a peer is actively filling — release() would reset
            // bump_ under the filler's weight walk (every subsequent
            // tensor aliasing an already-allocated one) and the first reap
            // after end_fill would vacate the span under a live module.
            // Scoped by SPAN BASE, not layout key: multiple slots share a
            // layout by design, and the key-scoped veto refused idle
            // tenants in sibling slots.
            // Belt (r3 chief, scoped r4 BLOCK-2, described honestly r5
            // ID-6): plan_fill marks NEITHER map — both are marked only at
            // commit_fill and cleared only at end_fill — so the
            // plan→commit window is covered by neither
            // clause; commit_fill's own double-commit refusal is what
            // guards it. What the key clause adds is a wider heuristic: a
            // fresh, never-pinned slot whose LAYOUT someone is mid-filling
            // is suspect. It applies only to callers that cannot prove the
            // module is gone: an OWNER release follows a granted forget()
            // and must not be vetoed by a sibling's fill of the same key.
            if (filling_bases_.count(sl.span().base) > 0)
                return false;
            if (!owner_release
                && filling_keys_.count(sl.key()) > 0 && sl.fresh_unpinned())
                return false;
            // FRESH-UNPINNED VETO only for callers that cannot prove the
            // module is gone (r2 B1-1, critical): a filled-but-never-
            // pinned slot may be pre-register mid-materialise. An OWNER
            // RELEASE (retire_row_and_vacate_ after forget() GRANTED — the
            // unload hook already dropped the module) must skip this veto,
            // or every loaded-but-not-yet-pinned model retired through the
            // choke point leaves a permanently unnameable occupied slot:
            // the D3 orphan class this machinery exists to close, minted
            // by its own guard.
            if (!owner_release && sl.fresh_unpinned())
                return false;
            if (!sl.release()) return false;
            space_.end_resource_lifetime(sl.span().base);
            return true;
        }
    return false;
}

bool Arena::is_resident(const std::string& tenant) const noexcept {
    if (!carved()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) return true;
    return false;
}

std::size_t Arena::slot_bytes_for_tenant(const std::string& tenant) const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) return sl.capacity();
    return 0;
}

std::size_t Arena::slot_bytes_for(LayoutKey key) const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.key() == key) return sl.capacity();
    return 0;
}

// ---------------------------------------------------------------------------
// Placement queries. See the header for why these live here and not in the
// scheduler. All of them take the lock and none of them touch CUDA.
// ---------------------------------------------------------------------------

std::string Arena::slot_tenant(LayoutKey key) const noexcept {
    if (!carved()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.key() == key) return sl.occupied() ? sl.tenant() : std::string{};
    return {};
}

LayoutKey Arena::slot_for(const std::string& tenant) const noexcept {
    if (!carved() || tenant.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) return sl.key();
    return 0;
}

Arena::SwitchCost Arena::switch_cost(LayoutKey key, std::size_t bytes,
                                     const std::string& tenant) const {
    SwitchCost c;
    if (!carved()) {
        // Nothing carved means nothing is resident and nothing is in the way:
        // the whole cost is the transfer. Reporting "free" here would rank an
        // un-carved card above a card that already holds the weights.
        c.refill_bytes = bytes;
        c.would_carve  = true;
        return c;
    }
    std::lock_guard<std::mutex> lk(mu_);

    const WeightSlot* slot = nullptr;
    for (const auto& sl : slots_)
        if (sl.key() == key) { slot = &sl; break; }

    if (slot == nullptr) {
        // No slot for this layout yet. It has to be carved out of the weight
        // band or the middle, so the cost is the transfer plus whatever the
        // carve itself has to displace -- which would_need answers below, and
        // which the caller folds in. Carving is charged as a distinct fact
        // rather than as extra bytes: it is a layout CHANGE, and section 1.11's
        // hysteresis wants to see those specifically.
        c.would_carve  = true;
        c.refill_bytes = bytes;
        return c;
    }

    if (slot->occupied() && slot->tenant() == tenant) {
        c.resident = true;               // already there; refill_bytes stays 0
        return c;
    }

    c.refill_bytes = bytes;
    if (slot->occupied()) {
        c.displaces   = slot->tenant();
        c.evict_bytes = slot->used();
        // A pinned occupant is not "expensive to displace", it is undisplaceable
        // for as long as the pin is held. The distinction has to survive into
        // the score or the ranker picks the card it cannot actually use.
        c.blocked = slot->pins() > 0;
    }
    return c;
}

std::size_t Arena::would_need(std::size_t bytes) const noexcept {
    if (!carved()) return 0;

    // Same denominator admissible_bytes() reports: what a new allocation can
    // get right now without eviction, from the space's ledger.
    //
    // THE SPACE'S LOCK FIRST, THEN OURS. This was the one site of the four
    // that sampled stats() while already holding mu_, so it took the two
    // locks in the opposite order to its siblings (layout_view says it in as
    // many words: "The space's own numbers first — its lock, not ours").
    // Nothing calls back from the space into the arena today, so it was not
    // yet a deadlock; it was the inversion sitting there waiting for the
    // first such callback to be added.
    const VmmSpace::Stats st = space_.stats();
    std::lock_guard<std::mutex> lk(mu_);
    const std::size_t have = st.available_bytes();
    if (bytes <= have) return 0;
    const std::size_t deficit = bytes - have;

    // Cap at what eviction can actually deliver. An uncapped answer invites the
    // caller to evict everything for a request that still will not fit -- the
    // card ends up empty AND the job still fails, which is strictly worse than
    // failing with the weights intact.
    std::size_t reachable = 0;
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.pins() == 0 && filling_keys_.count(sl.key()) == 0)
            reachable += sl.capacity();
    for (const auto& r : rings_)
        if (!r.filling()) reachable += r.capacity();

    return deficit < reachable ? deficit : reachable;
}

bool Arena::all_pinned() const noexcept {
    if (!carved()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    bool any_occupied = false;
    for (const auto& sl : slots_) {
        if (!sl.occupied()) continue;
        any_occupied = true;
        if (sl.pins() == 0) return false;
    }
    // A ring nothing is filling is reclaimable, so its presence means there is
    // still something to take even when every slot is pinned.
    for (const auto& r : rings_)
        if (!r.filling() && r.capacity() > 0) return false;
    // An empty card is not "all pinned" -- there is simply nothing there, and
    // the caller's remedy for that is different (it does not fit at all).
    return any_occupied;
}


// ---------------------------------------------------------------------------
// Arena
// ---------------------------------------------------------------------------

// carve() binds this arena to its VMM space. `driver_span` carries the
// PHYSICAL BUDGET B in .bytes (WORKING_PLAN 2.2: device_total minus the
// boot-measured context minus the INI fence floor, computed by the caller
// fresh at every start — nothing persisted, nothing ratcheted). .base is
// ignored: there is no cudaMalloc'd region any more; VA comes from the
// space's own reservation. The band fields of CarveRequest are accepted and
// recorded (last_request() keeps its contract) but carve no geometry —
// there is none to carve.
Arena::CarveReport Arena::carve(const CarveRequest& req, Span driver_span) {
    CarveReport rep;
    if (carved_.load(std::memory_order_acquire)) {
        rep.error = "arena already carved";
        return rep;
    }
    const std::size_t budget = driver_span.bytes;
    if (device_ < 0 || budget == 0) {
        rep.error = "no device bound or zero budget";
        return rep;
    }
    // init reserves VA and issues driver calls: outside mu_ by the hard rule.
    const auto ir = space_.init(device_, budget);
    if (!ir.ok) {
        rep.error = "vmm init failed: " + ir.error;
        return rep;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const auto windows = space_.va_windows();
    span_ = Span{windows.empty() ? 0 : windows.front().base, budget};
    spdlog::info("[fb-alloc] dev={} VMM space bound: budget={} MiB, va={} MiB "
                 "in {} chunk(s), granule={} KiB",
                 device_, budget >> 20, ir.va_reserved >> 20, ir.chunks,
                 ir.granularity >> 10);
    rep.arena           = span_;
    rep.transient_bytes = 0;
    rep.job_bytes       = 0;
    rep.pool_bytes      = 0;
    rep.workspace_bytes = 0;
    rep.middle_bytes    = budget;   // one pool; "middle" reads as the whole
    rep.ok              = true;
    last_req_           = req;
    carved_.store(true, std::memory_order_release);
    return rep;
}

std::vector<Span> Arena::va_windows() const { return space_.va_windows(); }

Arena::CarveRequest Arena::last_request() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return last_req_;
}

bool Arena::idle() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return carved_.load(std::memory_order_acquire) && weight_split_movable_locked_();
}

// Under the unified space there is no weights/middle boundary to move, so a
// re-carve has nothing to do: the budget serves whatever mix the jobs
// present. Kept as an advisory no-op that reports ok on an idle arena
// (WORKING_PLAN section 4) so h3_retune_bands-era callers keep their
// decision shape until the Phase 4 caller audit retires them.
bool Arena::weight_split_movable_locked_() const noexcept {
    if (!slots_.empty()) return false;
    if (!pending_blocks_.empty()) return false;
    return true;
}

Arena::CarveReport Arena::recarve(const CarveRequest& req) {
    std::lock_guard<std::mutex> lk(mu_);
    CarveReport rep;
    if (!carved_.load(std::memory_order_acquire)) {
        rep.error = "arena not carved";
        return rep;
    }
    if (!weight_split_movable_locked_()) {
        rep.error = "arena not idle";
        return rep;
    }
    last_req_.weights_band = req.weights_band;
    rep.ok           = true;
    rep.arena        = span_;
    rep.middle_bytes = span_.bytes;
    return rep;
}

// DEADLINE-BOUNDED event wait (WORKING_PLAN 2.7.c): cudaEventQuery polling
// with a wall-clock ceiling, never cudaEventSynchronize. An event on a
// poisoned context can simply never fire, and the unbounded sync is how 8 of
// 9 lane threads on one host wedged with the GPUs at 0%. On timeout the
// caller fails its single allocation to the runner ladder instead.
// Returns true when every event retired inside the deadline.
bool Arena::wait_events_(const std::vector<cudaEvent_t>& evs, int ms) noexcept {
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds(ms);
    bool all = true;
    for (cudaEvent_t e : evs) {
        for (;;) {
            cudaError_t st;
            {
                // Only one nonblocking query is inside the lock. Abandon
                // cannot publish between this check and the CUDA call; the
                // polling delay and the full wait remain outside the lock.
                std::lock_guard<std::mutex> lk(mu_);
                if (abandoned_.load(std::memory_order_relaxed)) return false;
                VmmSpace::CaptureSensitiveClaim claim;
                if (!claim) return false;
                st = cudaEventQuery(e);
                if (st != cudaSuccess && st != cudaErrorNotReady) {
                    cudaGetLastError();
                    for (const auto& [stream, queue] : pending_events_) {
                        (void)stream;
                        for (const auto& [event, base] : queue) {
                            if (event != e) continue;
                            auto pending = pending_blocks_.find(base);
                            if (pending == pending_blocks_.end()) continue;
                            quarantine_locked_(Span{base, pending->second.bytes});
                            pending_sub_locked_(pending->second.bytes);
                            pending_blocks_.erase(pending);
                        }
                    }
                    return false;
                }
            }
            if (st == cudaSuccess) break;
            if (std::chrono::steady_clock::now() >= deadline) { all = false; break; }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if (!all) break;
    }
    return all;
}

// The whole allocation path (WORKING_PLAN 2.3/2.5). What six bands, a
// LaneHeap, an elastic region and a five-rung settle ladder used to be:
//
//   1. drain retired deferred frees (non-blocking, O(streams))
//   2. ring-entry fast path (streamed block fills — zero-cost reuse)
//   3. slot-bump fast path (weight fills — reproduces the layout walk)
//   4. the space: contiguous VA + committed granules, two-ended bias
//   5. on refusal with parked frees: deadline-bounded wait, retry once
//
// The lock is DROPPED across every driver-call site (space commits, event
// waits) — the 60-117 s denoise serialization lives in violating that.
bool Arena::create_pool(PoolId id) {
    std::lock_guard<std::mutex> lk(mu_);
    // The maximum first word belongs exclusively to execution workspace
    // pools. External graph/private pool identities cannot alias that space.
    if (abandoned_.load(std::memory_order_relaxed) || id == PoolId{} ||
        id.first == std::numeric_limits<std::uint64_t>::max()) return false;
    auto [it, inserted] = private_pools_.try_emplace(id);
    auto& pool = it->second;
    if (inserted) pool.generation = next_pool_generation_++;
    if ((!inserted && pool.use_count == 0) ||
        pool.use_count == std::numeric_limits<int>::max()) return false;
    ++pool.use_count;
    return true;
}

bool Arena::release_pool(PoolId id) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return true;
    auto it = private_pools_.find(id);
    if (it == private_pools_.end() || it->second.use_count <= 0) return false;
    --it->second.use_count;
    return true;
}

// E23 step 9 (the design file's 9.4): one stage run's static offsets in its execution pool.
// A pool block's class beside a stage's region (StageRegion::note_pool_block): what the plan holds it as.
enum class PoolClass : std::uint8_t { RunOnly = 0, Kept = 1, Input = 2, Off = 3 };
thread_local PoolClass t_pool_class = PoolClass::RunOnly;

struct Arena::StageRegion {
    StageRegion() = default;
    StageRegion(const StageRegion&) = delete;
    StageRegion& operator=(const StageRegion&) = delete;
    // (E38: the open region a cursor counts, from on() to its release -- its verdict given -- or, never released, to
    //  here: its run's verdict waits for none open)
    ~StageRegion() {
        if (cursor && !released) cursor->note_region_closed();
    }
    std::shared_ptr<foxburrow::plan::StageCursor> cursor;
    std::string family, op;
    std::string owner;   // (its execution's: 9f (B) reads the claim's overdraft at a served run's end)
    // (the claim's overdraft when a pool took the region -- its first execution allocation -- and when it ended,
    //  both read under the arena's lock while the claim stands (Arena::release_execution ends every region before
    //  it releases the claim: a caller releasing the claim first would read 0 at the end, never overdrawn): its own
    //  overdraft is the growth between, whenever the region is released -- a held one after the claim's release,
    //  MOSS's after its next region began. Growth between one region's end and the next pool's take -- work outside
    //  any pool -- is neither region's.)
    std::size_t overdraft_at = 0, overdraft_end = 0;
    bool shadow = false;             // (placements measured against the pool's blocks; no region block is made)
    std::size_t shadow_at = 0, shadow_bytes = 0;   // (this allocation's placement, kept once the pool serves it)
    bool shadow_pending = false;
    // (this allocation's match, for the run trace's m-line when plan_trace_dir is set: what the cursor matched it
    //  to -- site, where -- and what became of it: p placed, c conflict, u unplanned (the site and op named are the
    //  instance put back, still to come), f fenced, s another stream; kept through the allocation's retry)
    bool trace_match = false;
    char trace_kind = 'p';
    std::uint32_t trace_site = 0;
    foxburrow::plan::StageCursor::Where trace_where{};
    std::thread::id thread;          // the stage's: the cursor is walked by its plan_repeat, unlocked
    // (the cursor's counts when this region began: a stage whose pool is closed mid-run -- MOSS -- has a region per
    //  pool on one cursor, each reporting its own part; the first one counts the stage)
    bool first = true;
    std::uint64_t skipped_before = 0, to_end_before = 0;
    bool lost_before = false;
    // (and when it ended: a region held past its end is reported later, the cursor gone on with the next one)
    std::uint64_t skipped_at_end = 0, to_end_at_end = 0;
    std::uint64_t loop_stops_before = 0, loop_stops_at_end = 0;
    std::uint64_t detached_before = 0, detached_at_end = 0;   // (E38: per region, as loop_stops)
    bool lost_at_end = false;
    std::string lost_why;
    std::string held_what;   // (at its end, its live sub-spans: how many, their bytes, the largest by site)
    // (the first conflict, else the first unplanned allocation (9h'): the site placed and the live sub-span its
    //  range met)
    std::string first_conflict;
    // (E35, E59) what took a declared class -- the off-program one, the kept one -- past its term: the weight tenant
    // of the load allocating then (fb::WeightTenantScope: a ModelLoader's component -- the MOSS merge inside the
    // DiT's load is the DiT's; none for work outside any load), the allocation's lifetime, its ask and the block
    // carved for it, the class's carve against its term -- said on an undeclared run's report, so each undeclared
    // allocation is named, never guessed
    struct PastTerm {
        std::string by;
        std::array<void*, 48> frames{};   // (the same allocation's native callers: ::backtrace, raw)
        int depth = 0;
    };
    PastTerm off_program_past, kept_past;
    Span span{};                     // the region block (empty: not made yet)
    cudaStream_t stream = nullptr;   // its stream: the first matched allocation's (the null stream is one)
    bool stream_set = false;
    bool failed = false;             // no further sub-spans (a sub-span or a fence that could not be recorded)
    bool retired = false;            // ended: released then, or at its last live sub-span's free
    bool released = false;           // its block given back and its run reported (once)
    bool quarantined = false;        // its block quarantined (an unrecordable stream): said once
    std::pmr::unsynchronized_pool_resource nodes;
    struct LiveRange {
        std::size_t bytes = 0;
        std::uint32_t site = 0;   // (the program site whose instance holds it)
        std::uint64_t placement = 0;   // (its place in the region's placements, 1 the first: 9h''')
        foxburrow::plan::StageCursor::Where where{};   // (where the walk stood when it was placed: reports)
    };
    std::uint64_t placements = 0;   // (placements made: the latest's number)
    // (the sizes put back since the latest placement, one entry per put-back: an op makes at most
    //  kOpWorkspaces of its own -- Reduce.cuh's global reduction allocates its buffer and its semaphores back to
    //  back (launch_reduce_kernel), an accumulation buffer besides when the output cannot accumulate -- and two or
    //  three can align to one size (512 bytes: a small reduction's buffer and semaphores both, 9.6 (c5d)); a size
    //  put back that many times is a kept instance's next, a conflict, so the latest placement never holds the
    //  cursor; stale once `placements` moves, cleared then)
    static constexpr std::size_t kOpWorkspaces = 3;
    std::uint64_t put_back_at = 0;
    std::pmr::vector<std::size_t> put_back_sizes{&nodes};
    std::pmr::map<std::size_t, LiveRange> live{&nodes};       // offset -> its live sub-span
    std::pmr::map<std::size_t, std::size_t> fenced{&nodes};   // offset -> bytes: another stream used them
    // A match the cursor consumed that the pool served: the next allocation of the same size AND kind (an arriving
    // input or the program's, `unserved_input`) is its retry (the caller's reclaim ladder) and goes to the pool
    // directly; anything else clears it. (A same-size, same-kind allocation after a failure the caller did not retry
    // is taken for one: that op is then the pool's, the walk unharmed.) `unserved_input` is read only with a
    // non-zero `unserved` (allocate returns before this for zero bytes), so a clear of `unserved` alone suffices.
    std::size_t unserved = 0;
    bool unserved_input = false;
    // (and that consumed match's class: its retry's pool block is filed the same, and counted the same -- an
    //  input's retry is an arrival unless RunOnly, a non-input's never is. A CPU-prepared input's site: Kept to the
    //  end, else RunOnly, E41)
    PoolClass unserved_class = PoolClass::RunOnly;
    // E62: the pending match was the region's own making, refused by the card for the moment (MakingRefused): its
    // retry -- the caller's reclaim ladder (FbCudaAllocator::allocate: it evicts inline, sweeps retired frees, and
    // for an ask of 256 MiB or more or after an eviction runs its existing deadline-bounded settle and evict-poll
    // rungs; Arena::allocate itself never waits) -- makes the region at
    // that match's offset again instead of taking the pool, and a retry that makes it takes back the refusal's
    // counts (region_refused, its run-only): a correct plan is not revoked for one moment's refusal. Its offset and
    // whether the refusal counted a run-only allocation (a CPU-prepared input's or a program instance's, not a stage
    // input's arrival).
    bool unserved_making = false;
    std::size_t unserved_making_offset = 0;
    bool unserved_making_prepared = false;
    bool unserved_making_run_only = false;
    // E42: the pool's blocks beside the region, by base, with the class that carved them -- kept after their free: a
    // cached block's reuse is segregated by them (block_serves; an off-program block's phase is the pool block's own,
    // PoolBlock::off_phase) -- and the bytes each class has carved, what the claim counts of it, live or cached
    // (StageRunCounts' peaks).
    struct Carver {
        PoolClass kind = PoolClass::RunOnly;
        std::size_t filed = 0;   // (the bytes this block was filed at, given back at its release)
        std::size_t tail = 0;    // (its span past them: a lent granule run's tail, given back with it)
    };
    std::unordered_map<std::uintptr_t, Carver> block_class;
    std::size_t class_carved[4] = {0, 0, 0, 0};
    // (E59) what the space's lent whole granules hold past the asks a declared class's blocks were carved for: a
    // workspace carve the durable band lends (VmmSpace::va_take_locked_'s donor path) spans whole granules, the plan's
    // asks do not -- live (given back at each block's release) and its peak, said on the run's line, filed to no
    // class
    std::size_t borrowed_tail = 0, borrowed_tail_peak = 0;
    foxburrow::plan::StageRunCounts counts;
    static std::size_t bytes_of(std::size_t bytes) noexcept { return bytes; }
    static std::size_t bytes_of(const LiveRange& range) noexcept { return range.bytes; }
    // The first range of `ranges` that [at, at + bytes) meets (the one under `at`, else one starting inside), or
    // the end.
    template <typename Ranges>
    static auto met(Ranges& ranges, std::size_t at, std::size_t bytes) -> decltype(ranges.end()) {
        auto it = ranges.lower_bound(at);
        if (it != ranges.begin() && std::prev(it)->first + bytes_of(std::prev(it)->second) > at) return std::prev(it);
        return it != ranges.end() && it->first < at + bytes ? it : ranges.end();
    }
    template <typename Ranges>
    static bool meets(const Ranges& ranges, std::size_t at, std::size_t bytes) {
        return met(ranges, at, bytes) != ranges.end();
    }
    // A placement met: counted (unplanned, or a conflict), the first of each kind said in the run's report -- which
    // instance the cursor placed, and which live one holds its range (none: the region's end); a conflict's over an
    // unplanned one's.
    void note_met(bool unplanned, std::uint32_t placed, std::size_t at, std::size_t bytes,
                  const std::pair<const std::size_t, LiveRange>* holder) noexcept {
        auto& count = unplanned ? counts.unplanned : counts.conflicts;
        if (count++ != 0 || (unplanned && !first_conflict.empty())) return;
        try {
            // (where the walk stood, and how many placements before this one -- the next, placements + 1 -- the
            //  holder was made)
            const auto holder_text =
                !holder ? std::string("the region's end")
                        : fmt::format("{} at {} +{}, placed {} before at pass {} body {} op {}",
                                      cursor->site_text(holder->second.site), holder->first, holder->second.bytes,
                                      placements + 1 - holder->second.placement, holder->second.where.pass,
                                      holder->second.where.body, holder->second.where.op);
            // (the position on its own: a walk it cannot read never costs the rest of the report)
            std::string position = "an unreadable walk";
            try { position = cursor->position_text(); } catch (...) {}
            first_conflict = fmt::format(" first_{}=[{} at {} +{} meets {}; at {}]",
                                         unplanned ? "unplanned" : "conflict", cursor->site_text(placed), at, bytes,
                                         holder_text, position);
        } catch (...) {}
    }
    // A block the pool CARVED beside the region for an allocation of class `kind`, filed to that class at its held
    // bytes for the rest of the region: the claim counts a block from its carve to the pool's release, cached after
    // its free or not, so a class's count is the bytes it made the pool hold (E42: filed at the live asks, a load's
    // freed scratch, cached beside the program, was no term's, and a served run overdrew). Remembered by base for the
    // reuse's segregation (a reused block is its carver's already); a block that cannot be remembered is filed and
    // segregated as run-only: the residual overstated, never under. Exact for every term: a kept block is an
    // instance kept to the stage's end, never freed while the region runs (one freed and asked again larger carves
    // past the kept term: undeclared, said, never silent), so the kept class carves its asks -- each block filed at its
    // carving ask aligned as the arena aligns one (512), the plan's measure. NOT at the span the space returned: a
    // workspace carve the durable band lends spans whole granules (E59: two 1,612.10 MiB kept frames filed at 1,614
    // each, 3.8 MiB past a term that was exact), a tail that depends on where the space found room, never on the
    // program -- held apart (borrowed_tail) and said; each off-program phase carves what its own load measure's
    // pool grows (MetaLoadMeasure::held; a stage's several loads add up, each its own pool); the run-only class is the
    // residual's measure, and a run proves its variant only with none (region_verdict) -- filed at its whole span,
    // the tail included: a residual measured is overstated, never under.
    void note_pool_block(std::uintptr_t base, std::size_t held, std::size_t asked, PoolClass kind) noexcept {
        const auto file = [&](PoolClass k) {
            return k == PoolClass::RunOnly ? held : std::min(held, fb::align_up(asked, fb::kAlign));
        };
        std::size_t filed = file(kind);
        try {
            block_class[base] = Carver{kind, filed, held - filed};
        } catch (...) {
            block_class.erase(base);   // (no earlier block's class at this address read for it)
            kind = PoolClass::RunOnly;
            filed = held;
        }
        borrowed_tail += held - filed;
        borrowed_tail_peak = std::max(borrowed_tail_peak, borrowed_tail);
        auto& carved = class_carved[static_cast<int>(kind)];
        carved += filed;
        auto& peak = kind == PoolClass::Kept  ? counts.kept_peak_bytes
                   : kind == PoolClass::Input ? counts.input_peak_bytes
                   : kind == PoolClass::Off   ? counts.off_program_peak_bytes
                                              : counts.run_only_peak_bytes;
        // (said only for a peak past a declared term -- off-program or kept, the two a report prints: no string,
        //  no unwinding under the lock for work the plan declared)
        const bool declared_class = kind == PoolClass::Off || kind == PoolClass::Kept;
        const auto term = !declared_class         ? std::size_t{0}
                        : kind == PoolClass::Off ? cursor->terms().off_program
                                                 : cursor->terms().kept;
        if (declared_class && carved > peak && carved > term) {
            auto& past = kind == PoolClass::Off ? off_program_past : kept_past;
            past.by.clear();   // (a description that cannot be made is none, never an earlier peak's)
            try {
                const auto& tenant = fb::WeightTenantScope::current();
                past.by = fmt::format("{} lifetime={} asked {:.2f} MiB, its span {:.2f} MiB; the class {:.2f} of "
                                      "{:.2f} MiB",
                                      tenant.empty() ? std::string_view("no load's tenant") : std::string_view(tenant),
                                      fb::lifetime_name(fb::LifetimeScope::current()),
                                      static_cast<double>(asked) / 1048576.0, static_cast<double>(held) / 1048576.0,
                                      static_cast<double>(carved) / 1048576.0, static_cast<double>(term) / 1048576.0);
            } catch (...) {}
            // (the callers of the allocation that raised the peak, as the run trace takes them: ::backtrace under the
            //  lock, primed at startup in every configuration, resolved after it)
            past.depth = ::backtrace(past.frames.data(), static_cast<int>(past.frames.size()));
        }
        peak = std::max<std::uint64_t>(peak, carved);
    }
    // Whether a cached block may serve an allocation of class `kind` (E42). The plan funds each load's scratch as a
    // pool of its own (transient_load_bytes: MetaAllocationTraceScope::pooled_bytes, a stage's loads added up) and
    // the program's from an empty pool, so an off-program block serves only its own phase's work and nothing else
    // takes one; a SERVED region funds each class beside it by its own term, so there every class takes only its own
    // blocks. A shadow region's program classes share their blocks, as the plan's pool figure simulates them. A block
    // this region did not carve is run-only's.
    // (`off_phase`: the block's, PoolBlock::off_phase -- a load phase's block serves only that phase's asks,
    //  whatever class the ask is filed in -- a region that failed or retired files a load's ask run-only -- and an
    //  Off ask only such a block)
    bool block_serves(std::uintptr_t base, std::uint64_t off_phase, PoolClass kind) const noexcept {
        if (off_phase != 0 || kind == PoolClass::Off)
            return off_phase == foxburrow::plan::StageAllocationScope::off_phase();
        const auto it = block_class.find(base);
        const auto carver = it == block_class.end() ? Carver{} : it->second;
        if (cursor->terms().served && !shadow) return carver.kind == kind;
        return true;
    }
    // A region on `cursor`, its counts from where the cursor is now.
    static std::shared_ptr<StageRegion> on(std::shared_ptr<foxburrow::plan::StageCursor> cursor, std::string family,
                                           std::string op, std::thread::id thread, bool first) {
        auto region = std::make_shared<StageRegion>();
        region->skipped_before = cursor->skipped();
        region->loop_stops_before = cursor->loop_stops();
        region->detached_before = cursor->detached();
        region->to_end_before = cursor->to_end();
        region->lost_before = cursor->lost();
        region->cursor = std::move(cursor);
        region->cursor->note_region_open();   // (E38: closed by the region's destruction, whatever ends it)
        region->family = std::move(family);
        region->op = std::move(op);
        region->thread = thread;
        region->first = first;
        return region;
    }
};

void Arena::offer_stage_offsets(const std::string& owner, std::shared_ptr<foxburrow::plan::StageCursor> cursor,
                                std::string family, std::string op, bool shadow) noexcept {
    if (!cursor) return;
    try {
        auto region = StageRegion::on(std::move(cursor), std::move(family), std::move(op),
                                      std::this_thread::get_id(), true);
        region->shadow = shadow;
        region->owner = owner;
        std::lock_guard<std::mutex> lk(mu_);
        offered_regions_[owner] = std::move(region);
    } catch (...) {
        try {
            spdlog::error("[plan-offsets-run] dev={} owner={}: the offsets could not be offered: the stage runs on "
                          "the pool", device_, owner);
        } catch (...) {}
    }
}

void Arena::close_stage_offsets(const std::string& owner) noexcept {
    {
        ReportingLock lk(*this);
        offered_regions_.erase(owner);
        if (const auto execution = execution_pools_.find(owner); execution != execution_pools_.end())
            if (const auto pool = private_pools_.find(execution->second);
                pool != private_pools_.end() && pool->second.region) {
                const auto region = std::move(pool->second.region);   // (the pool serves no later stage from it)
                pool->second.region.reset();
                end_region_locked_(*region);
                if (!abandoned_.load(std::memory_order_relaxed) && !completion_failed()) drain_pool_caches_locked_();
            }
    }
}

void Arena::end_region_locked_(StageRegion& r) noexcept {
    if (r.retired) return;   // (ended already)
    r.retired = true;
    r.overdraft_end = r.owner.empty() ? 0 : space_.execution_overdraft(r.owner);
    r.skipped_at_end = r.cursor->skipped();
    r.loop_stops_at_end = r.cursor->loop_stops();
    r.detached_at_end = r.cursor->detached();
    r.to_end_at_end = r.cursor->to_end();
    r.lost_at_end = r.cursor->lost() && !r.lost_before;
    if (r.lost_at_end) {
        try {
            r.lost_why = r.cursor->lost_why();
        } catch (...) {}
    }
    if (!r.live.empty()) {
        r.counts.held = 1;   // (released at its last live sub-span's free)
        // (what it holds, for its report: tensors of the stage still alive at its end, which the plan did not keep
        //  to the end -- each a planned instance the run kept longer, the region's whole block with it)
        try {
            std::vector<std::pair<std::size_t, std::uint32_t>> held;   // (bytes, site)
            std::size_t bytes = 0;
            for (const auto& [offset, range] : r.live) {
                (void)offset;
                held.emplace_back(range.bytes, range.site);
                bytes += range.bytes;
            }
            std::sort(held.begin(), held.end(), std::greater<>());
            r.held_what = fmt::format(" held_spans={} held_mib={:.1f}", held.size(), static_cast<double>(bytes) /
                                                                                       1048576.0);
            for (std::size_t i = 0; i < held.size() && i < 4; ++i)
                r.held_what += fmt::format(" [{} {:.1f} MiB]", r.cursor->site_text(held[i].second),
                                           static_cast<double>(held[i].first) / 1048576.0);
        } catch (...) {}
        return;
    }
    queue_region_report_locked_(release_region_locked_(r));
}

namespace {
// A native return address as `module+offset` -- addr2line's address: an object's offset for a shared object or a
// PIE, the address itself for a fixed-address executable (foxburrowd is ET_EXEC: an offset from its base named the
// wrong functions, 12-22). ::dladdr: never under the arena's lock. Resolved offline by
// tools/testset/plan_paths/run_trace_callers.py.
std::string return_address_text(std::uintptr_t address) {
    Dl_info info{};
    if (::dladdr(reinterpret_cast<void*>(address), &info) == 0 || !info.dli_fname)
        return fmt::format("?+{:#x}", address);
    const char* name = std::strrchr(info.dli_fname, '/');
    const bool fixed = info.dli_fbase && reinterpret_cast<const ElfW(Ehdr)*>(info.dli_fbase)->e_type == ET_EXEC;
    return fmt::format("{}+{:#x}", name ? name + 1 : info.dli_fname,
                       fixed ? address : address - reinterpret_cast<std::uintptr_t>(info.dli_fbase));
}
}  // namespace

void Arena::log_region_reports_(std::vector<RegionReport> reports) noexcept {
    for (const auto& report : reports) {
        // (a report whose line could not be made still feeds its proof; its callers resolved here, after the lock)
        if (!report.line.empty()) {
            // (the callers apart: a resolution that throws costs its suffix, never the line)
            std::string callers;
            bool unresolved = false;
            try {
                for (const auto& list : report.callers) {
                    std::string text;
                    for (const auto address : list.addresses) text += " " + return_address_text(address);
                    if (!text.empty()) callers += std::string(" ") + list.label + "=[" + text.substr(1) + "]";
                }
            } catch (...) {
                unresolved = true;   // (no allocation in the handler: said below, in the line's own try)
            }
            try {
                if (unresolved) callers = " (callers unresolved)";
                const auto line = report.line + callers;
                if (report.error) spdlog::error("{}", line);
                else spdlog::info("{}", line);
            } catch (...) {}
        }
        if (report.proof_variant)
            foxburrow::plan::note_variant_run(report.proof_key, report.proof_variant, report.proof_defective,
                                              report.proof_residual, report.proof_revoke);
    }
}

Arena::ReportingLock::~ReportingLock() {
    std::vector<RegionReport> reports;
    std::uint64_t unsaid = 0, lost = 0;
    if (lock_.owns_lock()) {
        reports.swap(arena_.region_reports_);
        std::swap(unsaid, arena_.unsaid_reports_);
        std::swap(lost, arena_.lost_reports_);
        arena_.reporting_ = false;
        lock_.unlock();
    }
    if (unsaid || lost) try {
        spdlog::error("[plan-offsets-run] dev={}: {} run report(s) were queued under a lock that does not say them "
                      "(a path missing its ReportingLock: their proof runs waited until now), {} lost to a failed "
                      "queue (their proof runs with them)", arena_.device_, unsaid, lost);
    } catch (...) {}
    arena_.log_region_reports_(std::move(reports));
}

void Arena::queue_region_report_locked_(RegionReport report) noexcept {
    try {
        region_reports_.push_back(std::move(report));
        if (!reporting_) ++unsaid_reports_;
    } catch (...) {
        ++lost_reports_;
    }
}

void Arena::release_if_done_locked_(StageRegion& r) noexcept {
    if (!r.retired || !r.live.empty() || r.released) return;
    // (a region held past its end: released with its last sub-span, reported by that free's ReportingLock)
    const bool had_block = !r.span.empty();
    queue_region_report_locked_(release_region_locked_(r));
    // (a region block given back drains with its pool's cache; a measured region has none -- and is released from
    //  inside free_pool_block_locked_, mid-update, where no drain may run)
    if (had_block) drain_pool_caches_locked_();
}

void Arena::shadow_forget_locked_(std::uintptr_t base, bool fence, bool unmade) noexcept {
    const auto shadowed = shadow_spans_.find(base);
    if (shadowed == shadow_spans_.end()) return;
    const auto region = shadowed->second.region;
    auto& r = *region;
    r.live.erase(shadowed->second.offset);
    if (unmade && r.counts.matched) --r.counts.matched;
    if (fence || shadowed->second.other_stream) {
        try {
            // (the larger of two fences at one offset)
            auto& fenced = r.fenced[shadowed->second.offset];
            fenced = std::max(fenced, shadowed->second.bytes);
        } catch (...) {
            r.failed = true;
        }
    }
    shadow_spans_.erase(shadowed);
    release_if_done_locked_(r);
}

bool Arena::shadow_place_locked_(StageRegion& r, const std::shared_ptr<StageRegion>& region,
                                 std::uintptr_t base) noexcept {
    // (the stage thread's own allocation only: another thread's block is not the placement's)
    if (!r.shadow || !r.shadow_pending || std::this_thread::get_id() != r.thread) return false;
    r.shadow_pending = false;
    try {
        // (a block or a range already kept is a defect of the measurement: it ends, never miscounts)
        if (!shadow_spans_.emplace(base, RegionSpan{region, r.shadow_at, r.shadow_bytes, r.cursor->last_site(),
                                                    false, false}).second)
            throw std::logic_error("a measured block kept twice");
        try {
            if (!r.live.emplace(r.shadow_at, StageRegion::LiveRange{r.shadow_bytes, r.cursor->last_site(),
                                                                    r.placements + 1, r.cursor->where()}).second)
                throw std::logic_error("a measured range kept twice");
        } catch (...) {
            shadow_spans_.erase(base);
            throw;
        }
        ++r.placements;
        ++r.counts.matched;
        return true;
    } catch (...) {
        r.failed = true;   // (a placement that cannot be kept ends the measurement, never a wrong count)
        return false;
    }
}

bool Arena::free_region_span_locked_(std::uintptr_t base) noexcept {
    const auto it = region_spans_.find(base);
    if (it == region_spans_.end()) return false;
    const auto region = it->second.region;
    auto& r = *region;
    // (the run trace's free line: the region's pool, found only while tracing)
    if (!foxburrow::stage_run_trace_directory.empty())
        for (auto& [id, pool] : private_pools_)
            if (pool.region == region) {
                note_run_free_locked_(pool, base);
                break;
            }
    const auto offset = it->second.offset, bytes = it->second.bytes;
    const bool fence = it->second.other_stream;
    region_spans_.erase(it);
    r.live.erase(offset);
    if (fence) {
        // (another stream used the range: it is not reused in this stage, the region block's release waits for
        //  that stream; a fence that cannot be kept ends the region's serving, never a reuse)
        try {
            r.fenced.emplace(offset, bytes);
        } catch (...) {
            r.failed = true;
        }
    }
    release_if_done_locked_(r);
    return true;
}

Arena::RegionReport Arena::release_region_locked_(StageRegion& r) noexcept {
    if (r.released) return {};
    r.released = true;
    if (!r.span.empty()) (void)free_pool_block_locked_(r.span.base);
    auto& c = r.counts;
    c.stages = r.first ? 1 : 0;
    c.skipped = r.skipped_at_end - r.skipped_before;
    c.loop_stops = r.loop_stops_at_end - r.loop_stops_before;
    c.detached = r.detached_at_end - r.detached_before;
    const bool lost = r.lost_at_end;
    c.lost = lost ? 1 : 0;
    // 9f (B): a served region's run, and whether it drew past the residual it was funded with; any run past the plan's
    // declared terms beside its program (off-program work past transient_load_bytes, kept instances past the
    // offsets' kept_to_end) is defective for the proof -- an allocation neither placed nor declared (step (5)'s gate)
    // (a served region is a run of its variant when it walked any program allocation -- placed, the pool's
    //  run-only, a conflict, an unplanned put-back, a refused region block -- or was lost or failed: a merge's
    //  pool (off-program work only) is none; the kept set's measurement (record_kept_run) still counts only
    //  regions that matched. It overdrew when its run-only blocks passed the residual it was funded with, or its
    //  execution was funded past its plan WHILE IT RAN -- every span held, cached ones too: the claim's overdraft's
    //  growth from the pool's taking the region to its end, which counts what no class carved (a block of the pool's
    //  before the region); a merge's before it is not its own)
    const auto& terms = r.cursor->terms();
    const bool served = !r.shadow && terms.served &&
                        (c.matched || c.run_only || c.conflicts || c.unplanned || c.region_refused || lost || r.failed);
    c.served = served ? 1 : 0;
    c.overdrawn = served && (c.run_only_peak_bytes > terms.residual ||
                             r.overdraft_end > r.overdraft_at) ? 1 : 0;
    const bool undeclared = foxburrow::plan::run_undeclared(c, *r.cursor);
    const bool defective = foxburrow::plan::run_defective(c, *r.cursor, r.failed);
    // (a run for the proof: a region that walked the program, or failed or was lost -- a shadow region that matched
    //  nothing, a merge's pool, proves nothing; a served one that walked any of it does, matched or not)
    const bool proves = c.matched || lost || r.failed || served;
    // (E38: this region's word on its answer, gathered on the cursor, and the region closed -- before anything that
    //  can throw; the stage's end reads them all)
    r.cursor->note_region_verdict(foxburrow::plan::region_verdict(c, *r.cursor, r.failed, proves,
                                                                  r.to_end_at_end - r.to_end_before,
                                                                  r.overdraft_end > r.overdraft_at));
    r.cursor->note_region_closed();
    try {
        // (an undeclared class's callers, as raw addresses, by the class: resolved when the report is said)
        std::vector<RegionReport::Callers> callers;
        const auto past_callers = [&](const char* label, const StageRegion::PastTerm& past) {
            if (past.depth <= 0) return;
            auto& list = callers.emplace_back(RegionReport::Callers{label, {}});
            for (int i = 0; i < past.depth; ++i)
                list.addresses.push_back(reinterpret_cast<std::uintptr_t>(past.frames[static_cast<std::size_t>(i)]));
        };
        if (c.off_program_peak_bytes > terms.off_program) past_callers("off_program_callers", r.off_program_past);
        if (c.kept_peak_bytes > terms.kept) past_callers("kept_callers", r.kept_past);
        foxburrow::plan::record_stage_run(r.family, r.op, c);
        foxburrow::plan::record_kept_run(*r.cursor, c, r.failed);
        return {fmt::format("[plan-offsets-run] dev={} family={} op={} region_mib={:.1f} matched={} to_end={} "
                            "to_end_inputs={} run_only={} run_only_peak_mib={:.1f} kept_peak_mib={:.1f} "
                            "input_peak_mib={:.1f} "
                            "off_program_peak_mib={:.1f} "
                            "skipped={} loop_stops={} other_stream={} "
                            "other_thread={} "
                            "fenced={} conflicts={} unplanned={} inputs={} unscoped_inputs={} off_program={} held={} "
                            "region_refused={} retries={} detached={} loops={} passes={} failed={} lost={} "
                            "served={} overdrawn={} undeclared={} declared_kept_mib={:.1f} "
                            "declared_off_program_mib={:.1f} off_released_mib={:.1f} off_live_at_program={} "
                            "borrowed_tail_peak_mib={:.1f}{}",
                            device_, r.family,
                            r.op, static_cast<double>(r.cursor->offsets().plan.region) / 1048576.0, c.matched,
                            r.to_end_at_end - r.to_end_before, c.to_end_inputs, c.run_only,
                            static_cast<double>(c.run_only_peak_bytes) / 1048576.0,
                            static_cast<double>(c.kept_peak_bytes) / 1048576.0,
                            static_cast<double>(c.input_peak_bytes) / 1048576.0,
                            static_cast<double>(c.off_program_peak_bytes) / 1048576.0, c.skipped, c.loop_stops,
                            c.other_stream,
                            c.other_thread, c.fenced, c.conflicts, c.unplanned, c.inputs, c.unscoped_inputs,
                            c.off_program, c.held, c.region_refused, c.retries, c.detached,
                            r.cursor->loops_entered(),
                            r.cursor->passes_begun(),
                            r.failed ? 1 : 0, c.lost, c.served, c.overdrawn, undeclared ? 1 : 0,
                            static_cast<double>(terms.kept) / 1048576.0,
                            static_cast<double>(terms.off_program) / 1048576.0,
                            static_cast<double>(c.off_released_bytes) / 1048576.0, c.off_live_at_program,
                            static_cast<double>(r.borrowed_tail_peak) / 1048576.0,
                            lost ? " (" + r.lost_why + ")" : std::string()) + r.held_what + r.first_conflict +
                            (c.off_program_peak_bytes > terms.off_program
                                 ? " off_program_by=[" + (r.off_program_past.by.empty() ? std::string("unattributed")
                                                                                        : r.off_program_past.by) + "]"
                                 : std::string()) +
                            (c.kept_peak_bytes > terms.kept
                                 ? " kept_by=[" + (r.kept_past.by.empty() ? std::string("unattributed")
                                                                          : r.kept_past.by) + "]"
                                 : std::string()),
                // (a conflict -- a range past the region's end, or one the placed site's own earlier instance
                //  holds (9h''), or another site's whose unmatch could not be made -- is a served region's defect
                //  and a measured one's measurement; an unplanned one -- another site's instance holding it: a
                //  kernel's workspace, unmatched -- neither; a lost cursor or a failed region is a defect either
                //  way)
                (!r.shadow && c.conflicts != 0) || lost || r.failed,
                proves ? r.cursor->template_key() : std::string(),
                proves ? r.cursor->variant() : nullptr,
                defective,
                static_cast<std::size_t>(c.run_only_peak_bytes),
                served && (defective || c.overdrawn != 0),
                std::move(callers)};
    } catch (...) {
        return {};
    }
}

void Arena::retire_execution_pool(const std::string& owner) noexcept { retire_execution_pool_(owner, false); }

void Arena::retire_execution_pool_(const std::string& owner, bool final) noexcept {
    std::vector<std::string> run_trace;   // (written after the lock: no file work under it)
    {
    ReportingLock lk(*this);   // (E23 step 9's run lines, said after the lock)
    if (final) offered_regions_.erase(owner);   // (an offer no pool took: the stage made no execution allocation)
    if (auto execution = execution_pools_.find(owner);
        execution != execution_pools_.end()) {
        if (auto pool = private_pools_.find(execution->second);
            pool != private_pools_.end()) {
            if (auto& region = pool->second.region) {
                // (released now, before the pool's cache drains, or at its last live sub-span's free)
                end_region_locked_(*region);
                // (an owner that goes on -- a stage that closes its pool part-way -- offers its cursor to its next
                //  pool, which makes a region of its own, its counts from here; one that cannot
                //  be offered leaves the rest of the stage on the pool, said; the runner's close at the stage's end
                //  drops an offer no pool took)
                if (!final) {
                    try {
                        auto next = StageRegion::on(region->cursor, region->family, region->op, region->thread, false);
                        next->shadow = region->shadow;
                        next->owner = region->owner;
                        offered_regions_[owner] = std::move(next);
                    } catch (...) {
                        try {
                            queue_region_report_locked_({fmt::format("[plan-offsets-run] dev={} family={} op={}: the "
                                                                     "offsets could not be offered to the next pool: "
                                                                     "the rest of the stage runs on the pool", device_,
                                                                     region->family, region->op), true});
                        } catch (...) {}
                    }
                }
                pool->second.region.reset();
            }
            // (E45: its growths, those with no block at least their size, and those past one by why it did not
            //  serve -- said for every pool that grew, so a run's "none" is read, not inferred)
            if (const auto& p = pool->second; p.execution_workspace && (p.growths != 0 || p.off_arms_dropped != 0)) {
                std::string refused;
                try {
                    for (std::size_t i = 0; i < kBlockRefusals; ++i)
                        if (p.refused_growths[i] != 0)
                            refused += fmt::format(" {}={}/{:.1f}MiB", kBlockRefusalNames[i], p.refused_growths[i],
                                                   static_cast<double>(p.refused_bytes[i]) / 1048576.0);
                    // (E36: load blocks of threads past PrivatePool::kOffArmed, held to the pool's end)
                    if (p.off_arms_dropped != 0)
                        refused += fmt::format("; load-release arms dropped={}", p.off_arms_dropped);
                    // (E45: an overdrawn stage's growths in order, `ordinal:bytes`, `<holder` after a growth that
                    //  passed a live block (its holder's ordinal), for its traced twin's replay; then the holders'
                    //  frees, `holder>ordinal at its free` with its mark (`x`: another thread freed it; `c`: gone at
                    //  the growth's commit, the ordinal the growth's), and the holders still unfreed at the
                    //  retirement -- a count to trust only on a line without "incomplete": a holder free whose record
                    //  was lost reads as unfreed. The `c` dedupe scans holder_freed, one entry a freed holder, once
                    //  per growth whose holder is gone: bounded by the pool's growths (568 the most seen:
                    //  moss_text_encode 35828920~2367.0#2, run 12-25 07:10:53, read in "E45 READING 12-25 07:2x" of
                    //  docs/plans/design-unified-plan-system-2026-12-16.md).)
                    // (one entry a growth: a stage's pool grows tens to hundreds of times, ~25 bytes an entry, and
                    //  the line is said only for a stage that overdrew)
                    if ((!p.growth_at.empty() || p.growth_at_lost) && space_.execution_overdraft(owner) != 0) {
                        std::string at;
                        std::set<std::size_t> holders, freed;
                        for (const auto& g : p.growth_at) {
                            at += fmt::format(" {}:{}", g.ordinal, g.asked);
                            if (g.holder != 0) {
                                at += fmt::format("<{}", g.holder);
                                holders.insert(g.holder);
                            }
                        }
                        if (!holders.empty())
                            at += p.holder_freed.empty() ? "; holders freed: none" : "; holders freed:";
                        for (const auto& f : p.holder_freed) {
                            at += fmt::format(" {}>{}", f.holder, f.at);
                            if (f.mark != 0) at += f.mark;
                            freed.insert(f.holder);
                        }
                        const auto unfreed = std::count_if(holders.begin(), holders.end(),
                                                           [&](std::size_t h) { return freed.count(h) == 0; });
                        if (!holders.empty()) at += fmt::format("; unfreed at retirement {}", unfreed);
                        queue_region_report_locked_({fmt::format("[pool-growths] dev={} owner={} allocations={} "
                                                                 "growths={}{}:{}", device_, owner, p.allocations,
                                                                 p.growths,
                                                                 p.growth_at_lost
                                                                     ? fmt::format(" (incomplete: {} growths "
                                                                                   "and {} holder frees listed)",
                                                                                   p.growth_at.size(),
                                                                                   p.holder_freed.size())
                                                                     : std::string(), at), false});
                    }
                    queue_region_report_locked_({fmt::format("[pool-refusals] dev={} owner={} growths={}/{:.1f}MiB, "
                                                             "no block that size={}/{:.1f}MiB, past a block that "
                                                             "size:{}", device_, owner, p.growths,
                                                             static_cast<double>(p.growth_bytes) / 1048576.0,
                                                             p.bare_growths,
                                                             static_cast<double>(p.bare_bytes) / 1048576.0,
                                                             refused.empty() ? std::string(" none") : refused), false});
                } catch (...) {}
            }
            run_trace.swap(pool->second.run_trace);
            pool->second.run_index.clear();
            pool->second.use_count = 0;
            pool->second.release_cache = true;
            pool_retirement_pending_ = true;
        }
        execution_pools_.erase(execution);
        if (!abandoned_.load(std::memory_order_relaxed) && !completion_failed())
            drain_pool_caches_locked_();
    }
    }
    if (run_trace.empty()) return;
    try {
        // (appended, a header a retirement: an owner retired twice, a stage run again, keeps both, as the plan
        //  trace keeps each build)
        const auto path = std::filesystem::path(foxburrow::stage_run_trace_directory) /
                          foxburrow::trace_file_name(owner + ".cuda" + std::to_string(device_) + ".run.trace");
        std::ofstream out(path, std::ios::binary | std::ios::app);
        out << "H stage=" << owner << " cuda=" << device_ << " side=run\nT\n";
        // (a caller line's raw addresses as `module+offset`, each address resolved once: ::dladdr outside the lock)
        std::unordered_map<std::uintptr_t, std::string> resolved;
        const auto resolve = [&resolved](std::uintptr_t address) -> const std::string& {
            if (const auto it = resolved.find(address); it != resolved.end()) return it->second;
            return resolved.emplace(address, return_address_text(address)).first->second;
        };
        for (const auto& line : run_trace) {
            if (!line.starts_with("c ")) { out << line << '\n'; continue; }
            out << 'c';
            std::istringstream addresses(line.substr(2));
            std::string word;
            while (addresses >> word) out << ' ' << resolve(std::stoull(word, nullptr, 16));
            out << '\n';
        }
        out << "E 0 0\n";
        out.close();   // (flushed here, so a full disk is seen by the check below)
        static std::atomic<bool> warned{false};
        if (!out && !warned.exchange(true))
            spdlog::warn("[run-trace] {} could not be written (said once)", path.string());
    } catch (...) {}   // (a diagnostic: a file that cannot be written is lost, never the retirement)
}

void Arena::note_off_cached_locked_(PrivatePool& pool, std::uintptr_t base) noexcept {
    const auto found = pool_blocks_.find(base);
    if (found == pool_blocks_.end() || found->second.off_phase == 0) return;
    pool.arm_off(found->second.off_thread);
    found->second.off_counted_live = false;   // (cached again: live at a later program allocation is counted again)
}

void Arena::release_ended_off_phase_locked_(PrivatePool& pool) noexcept {
    if (abandoned_.load(std::memory_order_relaxed)) return;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return;   // (a capture forbids the retirement now: still armed, the next program allocation asks again)
    const auto self = std::this_thread::get_id();
    pool.disarm_off(self);
    auto* const r = pool.region.get();   // (a region's counts; none: a stage with no plan, released alike)
    bool again = false;   // (a block not yet retirable -- behind its events, or capture-deferred: asked again)
    for (auto it = pool.off_blocks.begin(); it != pool.off_blocks.end();) {
        const auto base = *it++;   // (advanced first: the retirement erases this block from the pool's sets)
        const auto found = pool_blocks_.find(base);
        if (found == pool_blocks_.end()) continue;
        auto& block = found->second;
        if (block.off_thread != self) continue;   // (another thread's load: its own program allocation's)
        if (quarantined_locked_(base)) block.quarantined = true;   // (as drain_pool_caches_locked_ re-checks)
        if (block.live) {
            // (a load temporary the program outlived: kept, counted once -- released at its free,
            //  note_off_cached_locked_)
            if (!block.off_counted_live) {
                block.off_counted_live = true;
                if (r) ++r->counts.off_live_at_program;
            }
            continue;
        }
        const auto uses = stream_uses_.find(base);
        if (block.quarantined || block.retiring) continue;
        if (pending_blocks_.count(base) != 0 || (uses != stream_uses_.end() && uses->second.capture_deferred)) {
            again = true;
            continue;
        }
        // (retired as drain_pool_caches_locked_ retires a finished pool's block: fenced on every pool stream, out of
        //  the cache -- its index entry stale, skipped by the reuse -- and released when its events retire; a block no
        //  stream used (no stream-use record) has nothing to fence: deallocate_locked_ releases it at once)
        if (uses != stream_uses_.end()) {
            try {
                auto& streams = uses->second.streams;
                for (const auto stream : pool.streams)
                    if (std::find(streams.begin(), streams.end(), stream) == streams.end()) streams.push_back(stream);
            } catch (...) {
                continue;   // (no room for the fence: the block stays cached, the pool's to the end)
            }
        }
        const auto bytes = block.span.bytes;
        block.cached = false;
        block.retiring = true;
        // (the class the region filed it in -- Off, or run-only when the region's class branch did not run (failed,
        //  retired) -- gives its carved bytes back; a block it never filed (its record failed: counted run-only,
        //  overstated, never under), none)
        std::optional<StageRegion::Carver> filed;
        if (r)
            if (const auto c = r->block_class.find(base); c != r->block_class.end()) {
                filed = c->second;
                r->block_class.erase(c);
            }
        (void)deallocate_locked_(base);
        // (counted only when the retirement took: a fence that could not be recorded quarantines the span, held)
        if (r && !quarantined_locked_(base)) {
            if (filed) {
                auto& carved = r->class_carved[static_cast<int>(filed->kind)];
                carved -= std::min(carved, filed->filed);
                r->borrowed_tail -= std::min(r->borrowed_tail, filed->tail);
            }
            // (the span itself, as the space gives it back: what the release returned to the card, not its class's
            //  filed bytes)
            r->counts.off_released_bytes += bytes;
        }
    }
    if (again) pool.arm_off(self);
}

Arena::BlockRefusal Arena::fitting_block_state_locked_(const PrivatePool& pool, std::uintptr_t base,
                                                       const PoolBlock& block, std::size_t asked,
                                                       cudaStream_t stream) const noexcept {
    // (a block past the reuse rule's ratio never serves the request, whatever else it is)
    if (!foxburrow::plan::pool_block_serves(block.span.bytes, asked)) return BlockRefusal::too_large;
    if (block.live) return BlockRefusal::live;
    if (block.quarantined) return BlockRefusal::quarantined;
    if (block.retiring) return BlockRefusal::retiring;
    // (a block of another class never serves this request, whatever its events: named after the block's own unusable
    //  states, before the passing ones)
    if (pool.region && !pool.region->block_serves(base, block.off_phase, t_pool_class))
        return BlockRefusal::other_class;
    if (pending_blocks_.count(base) != 0) return BlockRefusal::pending;
    if (!block.ready && block.stream != stream) return BlockRefusal::other_stream;
    if (!block.cached) return BlockRefusal::uncached;
    return BlockRefusal::cached;
}

void Arena::note_run_allocation_locked_(PrivatePool& pool, std::size_t asked, const Span& span,
                                        bool program, bool grew) noexcept {
    if (!pool.execution_workspace || foxburrow::stage_run_trace_directory.empty()) return;
    try {
        if (pool.run_trace.size() >= foxburrow::kRunTraceMaxLines) {
            if (pool.run_trace.size() == foxburrow::kRunTraceMaxLines) pool.run_trace.push_back("truncated");
            return;
        }
        // (the line first: a line that could not be added indexes nothing)
        pool.run_trace.push_back("a" + std::to_string(asked) + "/" + std::to_string(span.bytes));
        pool.run_index[span.base] = {++pool.run_count, pool.run_trace.size() - 1};
        // (its operator, when the stage thread observes them -- RunOpNamesScope)
        if (!t_run_ops.empty() && t_run_ops.back() && pool.run_trace.size() < foxburrow::kRunTraceMaxLines)
            pool.run_trace.push_back(std::string("o ") + t_run_ops.back());
        // (and its callers: the native return addresses, raw here -- only ::backtrace under the lock, primed at
        //  startup so its first call's loading never happens here -- made `module+offset` when the file is written,
        //  outside the lock (retire_execution_pool_'s `resolve`); resolved offline by tools/testset/plan_paths/
        //  run_trace_callers.py. An allocation's op names no caller when the code calls at::empty itself, a
        //  kernel's workspace or a helper's temporary: 9.6 (c10'))
        if (pool.run_trace.size() < foxburrow::kRunTraceMaxLines) {
            // (deep enough to leave the allocator and LibTorch's dispatch: 16 frames ended inside them, 12-22)
            std::array<void*, 48> frames{};
            const int depth = ::backtrace(frames.data(), static_cast<int>(frames.size()));
            std::string line = "c";
            for (int i = 0; i < depth; ++i)
                line += fmt::format(" {:#x}", reinterpret_cast<std::uintptr_t>(frames[static_cast<std::size_t>(i)]));
            pool.run_trace.push_back(std::move(line));
        }
        // (the cursor's match of it, on the stage's thread: `m<kind> <site> <pass>.<body>.<op>`; the trace's
        //  readers skip lines they do not know; an allocation the region branch never walked is no match)
        if (program && pool.region && pool.region->trace_match && std::this_thread::get_id() == pool.region->thread &&
            pool.run_trace.size() < foxburrow::kRunTraceMaxLines) {
            const auto& r = *pool.region;
            pool.run_trace.push_back(fmt::format("m{} {} {}.{}.{}", r.trace_kind, r.trace_site, r.trace_where.pass,
                                                 r.trace_where.body, r.trace_where.op));
            pool.region->trace_match = false;
        }
        // (E45: a growth says so, last of its lines -- readers that walk an allocation's `o`/`c`/`m` lines stop here.
        //  At the cap it is not written, and a failed push is lost with the rest of the line's work: a trace at the
        //  cap is refused by pool_replay.py, and the pool's own count (PrivatePool::growths) has every growth
        //  whatever the trace kept)
        if (grew && pool.run_trace.size() < foxburrow::kRunTraceMaxLines) pool.run_trace.push_back("g");
    } catch (...) {}
}

void Arena::unnote_run_allocation_locked_(PrivatePool& pool, std::uintptr_t base) noexcept {
    const auto it = pool.run_index.find(base);
    if (it == pool.run_index.end()) return;
    // (its own line and every line after it -- its operator `o`, its callers `c`, its match `m`, its growth `g` --
    //  while it is the pool's last allocation: under the same lock nothing else was written after them; a free
    //  line `f` after it would say it was not)
    const auto own = it->second.second;
    bool trailing_own = own < pool.run_trace.size();
    for (auto i = own + 1; trailing_own && i < pool.run_trace.size(); ++i)
        trailing_own = pool.run_trace[i].starts_with('o') || pool.run_trace[i].starts_with('m') ||
                       pool.run_trace[i].starts_with('c') || pool.run_trace[i] == "g";
    if (trailing_own && it->second.first == pool.run_count) {
        pool.run_trace.resize(own);
        --pool.run_count;
    }
    pool.run_index.erase(it);
}

void Arena::note_run_free_locked_(PrivatePool& pool, std::uintptr_t base) noexcept {
    if (!pool.execution_workspace || foxburrow::stage_run_trace_directory.empty()) return;
    try {
        if (const auto it = pool.run_index.find(base); it != pool.run_index.end()) {
            // (past the cap the index still lets go of the block; no line is added)
            if (pool.run_trace.size() < foxburrow::kRunTraceMaxLines)
                pool.run_trace.push_back("f" + std::to_string(it->second.first));
            pool.run_index.erase(it);
        }
    } catch (...) {}
}

void Arena::release_execution(const std::string& owner) noexcept {
    retire_execution_pool_(owner, true);
    // Every surviving allocation retains its execution identity and physical
    // charge after the reservation ends, through its final completion fence.
    space_.release_execution(owner);
}

std::vector<std::size_t> Arena::pool_block_sizes_locked_(PoolId id, bool live_only) const {
    std::vector<std::size_t> sizes;
    const auto pool = private_pools_.find(id);
    if (pool == private_pools_.end()) return sizes;
    for (const auto base : pool->second.blocks)
        if (const auto block = pool_blocks_.find(base);
            block != pool_blocks_.end() && (!live_only || block->second.live))
            sizes.push_back(block->second.span.bytes);
    return sizes;
}

bool Arena::trace_pool_growth(PoolId id, const std::vector<std::pair<std::size_t, std::size_t>>& sizes) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto pool = private_pools_.find(id);
    if (pool == private_pools_.end()) return false;
    for (const auto& [size, planned] : sizes) pool->second.traced_growth[align_up(size)] = planned;
    return true;
}

TracedPoolGrowth Arena::traced_pool_growth(PoolId id) const {
    std::lock_guard<std::mutex> lk(mu_);
    TracedPoolGrowth out;
    const auto pool = private_pools_.find(id);
    if (pool == private_pools_.end()) return out;
    for (const auto& [size, planned] : pool->second.traced_growth) out.unsaid.push_back(size);
    for (const auto base : pool->second.blocks)
        if (const auto block = pool_blocks_.find(base);
            block != pool_blocks_.end() && block->second.live && block->second.trace_free)
            out.holders_live.push_back(block->second.span.bytes);
    std::sort(out.holders_live.begin(), out.holders_live.end());
    return out;
}

std::vector<std::size_t> Arena::pool_block_sizes(PoolId id, bool live_only) const {
    std::lock_guard<std::mutex> lk(mu_);
    return pool_block_sizes_locked_(id, live_only);
}

std::vector<std::size_t> Arena::execution_pool_block_sizes(const std::string& owner,
                                                           bool live_only) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto execution = execution_pools_.find(owner);
    return execution == execution_pools_.end() ? std::vector<std::size_t>{}
                                               : pool_block_sizes_locked_(execution->second, live_only);
}

std::vector<std::size_t> Arena::execution_pool_waiting_sizes(const std::string& owner) const {
    std::vector<std::size_t> sizes;
    std::lock_guard<std::mutex> lk(mu_);
    const auto execution = execution_pools_.find(owner);
    if (execution == execution_pools_.end()) return sizes;
    const auto pool = private_pools_.find(execution->second);
    if (pool == private_pools_.end()) return sizes;
    for (const auto base : pool->second.blocks)
        if (const auto block = pool_blocks_.find(base);
            block != pool_blocks_.end() && !block->second.live && !block->second.cached)
            sizes.push_back(block->second.span.bytes);
    return sizes;
}

std::size_t Arena::pool_block_count(PoolId id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = private_pools_.find(id);
    return it == private_pools_.end() ? 0 : it->second.blocks.size();
}

std::size_t Arena::pool_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return private_pools_.size();
}

int Arena::pool_use_count(PoolId id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = private_pools_.find(id);
    return it == private_pools_.end() ? 0 : it->second.use_count;
}

bool Arena::configure_pool(PoolId id, std::optional<bool> use_on_oom,
                           bool no_split) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return true;
    const auto it = private_pools_.find(id);
    if (it == private_pools_.end()) return false;
    if (use_on_oom.has_value()) it->second.use_on_oom = *use_on_oom;
    // Blocks are retained whole; this policy never splits pool allocations.
    it->second.no_split = it->second.no_split || no_split;
    return true;
}

void Arena::record_pool_use(PoolId id, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return;
    const auto it = private_pools_.find(id);
    if (it == private_pools_.end()) return;
    auto& streams = it->second.streams;
    if (std::find(streams.begin(), streams.end(), stream) == streams.end())
        streams.push_back(stream);
}

std::size_t Arena::publish_pool_resource(PoolId id, const std::vector<std::uintptr_t>& io,
                                        const std::string& resource) {
    std::lock_guard lock(mu_);
    const auto found = private_pools_.find(id);
    if (found == private_pools_.end() || found->second.execution_workspace)
        throw std::logic_error("graph publication requires its retained capture pool");
    auto addresses = io;
    addresses.insert(addresses.end(), found->second.blocks.begin(), found->second.blocks.end());
    const auto bytes = space_.publish_resource(addresses, resource);
    // Static graph IO can have originated as ordinary transient tensors.
    // Publication transfers their lifetime to the registered graph owner.
    for (const auto base : addresses)
        if (auto live = lane_live_.find(base); live != lane_live_.end())
            live->second.published = true;
    return bytes;
}

void Arena::retain_pool_resource(PoolId id, std::shared_ptr<void> resource) {
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed))
        throw std::runtime_error("cannot retain a resource on an abandoned arena");
    auto& pool = private_pools_.at(id);
    for (auto* node = pool.resources; node != nullptr; node = node->next)
        if (node->owner == resource) return;
    pool.resources = new PoolResource{std::move(resource), pool.resources};
}

void Arena::retain_allocation_resource(std::uintptr_t base, std::shared_ptr<void> resource) {
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed))
        throw std::runtime_error("cannot retain a resource on an abandoned arena");
    // (E23 step 9: a sub-span's resources ride its region block's record, kept to the region's release: never less
    //  than the tensor's own completion)
    const auto span = region_spans_.find(base);
    auto& record = stream_uses_.at(span == region_spans_.end() ? base : span->second.region->span.base);
    for (auto* node = record.resources; node != nullptr; node = node->next)
        if (node->owner == resource) return;
    record.resources = new PoolResource{std::move(resource), record.resources};
}

bool Arena::check_pool_live(PoolId id,
                            const std::set<std::uintptr_t>& expected) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    const auto pit = private_pools_.find(id);
    if (pit == private_pools_.end()) return expected.empty();
    if (expected.size() != pit->second.live_blocks) return false;
    for (const auto base : expected) {
        const auto it = pool_blocks_.find(base);
        if (it == pool_blocks_.end() || it->second.pool != id || !it->second.live)
            return false;
    }
    return true;
}

void Arena::empty_pool_cache(PoolId id) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (abandoned_.load(std::memory_order_relaxed)) return;
    for (auto& [key, pool] : private_pools_)
        if ((id == PoolId{} || id == key) && pool.use_count == 0) {
            pool.release_cache = true;
            pool_retirement_pending_ = true;
        }
    drain_pool_caches_locked_();
}

void Arena::drain_pool_caches_locked_() noexcept {
    if (!pool_retirement_pending_) return;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return;
    pool_retirement_pending_ = false;
    for (auto pit = private_pools_.begin(); pit != private_pools_.end();) {
        auto& pool = pit->second;
        if (pool.use_count == 0 && pool.release_cache) pool_retirement_pending_ = true;
        if (pool.use_count != 0 || (!pool.execution_workspace && pool.live_blocks != 0) ||
            !pool.release_cache) {
            ++pit;
            continue;
        }
        // Every block it still holds is live: nothing here can retire until
        // one of them is freed (which runs this again). A finished stage's
        // pool can stay in that state for as long as something outlives the
        // stage -- fp8 calibration keeps one small tensor per promoted layer
        // on its module -- and this function runs on every pool free:
        // walking those blocks each time cost a training step that frees
        // twenty thousand tensors about 700 ms.
        //
        // NOT A POOL WITH NO BLOCKS LEFT. Its blocks leave it one by one as
        // their retirements complete (release_immediate_locked_), after this
        // loop marked them, so a finished stage's pool is normally empty the
        // next time this runs -- and "all of its zero blocks are live" was
        // true of it: it was skipped here and never erased. Every stage left
        // one entry behind, this walk runs on every pool free under the
        // arena's lock, and a burrow slowed with its uptime (2026-10-08,
        // maltose: 9 s an image after its restart, 62 s a day later, half of
        // the daemon's CPU time in this loop).
        if (!pool.blocks.empty() && pool.live_blocks == pool.blocks.size()) {
            ++pit;
            continue;
        }
        for (auto bit = pool.blocks.begin(); bit != pool.blocks.end();) {
            const auto base = *bit;
            auto& block = pool_blocks_.at(base);
            if (quarantined_locked_(base)) block.quarantined = true;
            if (block.live || block.quarantined || block.retiring) { ++bit; continue; }
            // (a block with no stream-use record has nothing to fence: deallocate_locked_ releases it at once)
            const auto record = stream_uses_.find(base);
            if (pending_blocks_.count(base) != 0 ||
                (record != stream_uses_.end() && record->second.capture_deferred)) { ++bit; continue; }
            // The graph may have replayed long after the tensor's logical
            // free. Fence every pool stream at final retirement, not merely
            // the streams known when that temporary was first cached.
            try {
                if (record != stream_uses_.end()) {
                    auto& uses = record->second.streams;
                    for (const auto stream : pool.streams)
                        if (std::find(uses.begin(), uses.end(), stream) == uses.end())
                            uses.push_back(stream);
                }
            } catch (...) {
                // Metadata exhaustion cannot discard a completion obligation.
                // Existing pool/block records retain refs without allocating.
                block.quarantined = true;
                poisoned_bytes_ += block.span.bytes;
                ++bit;
                continue;
            }
            // Keep pool resource ownership until this final completion proof
            // retires. A failed record/query must retain the stream owner too.
            block.retiring = true;
            ++bit;
            (void)deallocate_locked_(base);
        }
        if (pool.blocks.empty()) pit = private_pools_.erase(pit);
        else ++pit;
    }
}

void Arena::index_cached_block_locked_(PrivatePool& pool, const PoolBlock& block) noexcept {
    if (block.cached) return;
    try {
        pool.cached_by_size.emplace(block.span.bytes, block.span.base);
    } catch (...) {
        // Out of memory for one index node: the block is cached but is not
        // found for reuse. Its ownership and retirement do not use the index.
    }
}

bool Arena::free_pool_block_locked_(std::uintptr_t base) noexcept {
    auto bit = pool_blocks_.find(base);
    if (bit == pool_blocks_.end()) return false;
    auto& block = bit->second;
    if (!block.live) return true;
    auto& pool = private_pools_.at(block.pool);
    block.live = false;
    --pool.live_blocks;
    if (block.trace_free) {
        // (E40: a traced growth's holder freed: what let go of it, by its stack; once)
        block.trace_free = false;
        try {
            // (a pool without ordinals names the block by its base, as the growth's line did; the stack is taken
            //  under the lock, as the growth's is: once a traced growth, a handful a job)
            spdlog::info("[pool-growth-holder] side=stage freed bytes={} stack:\n{}",
                         (block.ordinal != 0 ? fmt::format("{}#{}", block.span.bytes, block.ordinal)
                                             : fmt::format("{}@{:#x}", block.span.bytes, base)) +
                             (std::this_thread::get_id() != block.taker ? " other-thread=1" : ""),
                         c10::get_backtrace(1, 40));
        } catch (...) {}
    }
    if (block.holder) {
        // (E45: a growth's holder freed: when, among the pool's allocations, and by whom)
        block.holder = false;
        try {
            pool.holder_freed.push_back(PrivatePool::HolderFree{
                block.ordinal, pool.allocations, std::this_thread::get_id() != block.taker ? 'x' : '\0'});
        } catch (...) {
            pool.growth_at_lost = true;
        }
    }
    // (a quarantined block -- a region whose other stream could not be recorded -- is never cached for reuse)
    if (quarantined_locked_(base)) block.quarantined = true;
    // (a block beside a region stays its carver's class, counted, until the pool releases it: E42)
    if (shadow_spans_.count(base)) shadow_forget_locked_(base);   // (a measured placement's block freed)
    note_run_free_locked_(pool, base);
    const auto uses = stream_uses_.find(base);
    if (!block.quarantined && uses != stream_uses_.end() && uses->second.streams.size() == 1 &&
        uses->second.streams.front() == block.stream) {
        // Same-pool, same-stream reuse is ordered by CUDA submission and
        // needs no host-queryable event, including during capture. Other
        // streams require the ordinary deferred completion proof.
        index_cached_block_locked_(pool, block);
        block.cached = true;
        note_off_cached_locked_(pool, base);   // (E36: a load block cached after its phase: released at the next ask)
    } else {
        (void)deallocate_locked_(base);
    }
    drain_pool_caches_locked_();
    return true;
}

Arena::AllocOut Arena::allocate(std::size_t bytes, Lifetime lt,
                                std::uint32_t lane, PoolId pool_id,
                                cudaStream_t stream) noexcept {
    AllocOut out;
    if (!carved()) return out;                       // refused
    if (abandoned_.load(std::memory_order_acquire) || completion_failed()) {
        // TYPED. A default `refused` here skipped the shim's poisoned
        // reroute, ran the full eviction ladder against a dead arena, and
        // reached throw_oom with Reason::none — a requeue onto a card that is
        // going offline (and, before the class gate, a torch of it).
        out.fail   = VmmSpace::Fail::poisoned;
        out.reason = VmmSpace::Reason::poisoned;
        return out;
    }
    if (bytes == 0) return out;
    ReportingLock lk(*this);   // (a shadow placement or an unwound block may end a region)
    if (abandoned_.load(std::memory_order_relaxed) || completion_failed()) {
        out.fail = VmmSpace::Fail::poisoned;
        out.reason = VmmSpace::Reason::poisoned;
        return out;
    }

    // 0. Reclaim deferred blocks whose streams have retired. Non-blocking: a
    //    cudaEventQuery per stream FRONT, and only when there are any.
    (void)drain_pending_locked_(/*block=*/false);
    //    ... and lift any vacate fences whose events fired, so the rungs
    //    below see the granules a finished stream just made harvestable.
    if (!slot_fences_.empty()) sweep_slot_fences_locked_();

    if (pool_id == PoolId{} && (lt == Lifetime::Transient || lt == Lifetime::Workspace)) {
        const auto plan = foxburrow::StageResourcePlanScope::current();
        const auto& owner = ExecutionScope::current();
        if (plan && plan->workspace_reuse_bytes != 0 && owner) {
            try {
                auto execution = execution_pools_.find(*owner);
                if (execution == execution_pools_.end()) {
                    if (next_execution_pool_id_ == std::numeric_limits<std::uint64_t>::max())
                        throw std::overflow_error("execution workspace pool identity exhausted");
                    const PoolId id{std::numeric_limits<std::uint64_t>::max(),
                                    next_execution_pool_id_++};
                    auto [pool, inserted] = private_pools_.try_emplace(id);
                    if (!inserted)
                        throw std::logic_error("execution workspace pool identity collision");
                    pool->second.generation = next_pool_generation_++;
                    pool->second.use_count = 1;
                    pool->second.execution_workspace = true;
                    try {
                        execution = execution_pools_.emplace(*owner, id).first;
                    } catch (...) {
                        private_pools_.erase(pool);
                        throw;
                    }
                    // (E23 step 9: the runner's offer for this stage, taken by its pool)
                    if (const auto offer = offered_regions_.find(*owner); offer != offered_regions_.end()) {
                        offer->second->overdraft_at = space_.execution_overdraft(*owner);
                        pool->second.region = std::move(offer->second);
                        offered_regions_.erase(offer);
                    }
                }
                pool_id = execution->second;
            } catch (...) {
                out.error = std::current_exception();
                return out;
            }
        }
    }

    // E23 step 9 (9.4): an execution-pool allocation the stage's cursor matches is a sub-span of its region; the
    // region block itself is made at the first match, through the pool's block path below (`making`). Anything
    // else -- no match, an instance kept to the stage's end, another stream, a range live (9h''': the latest
    // placement, another site's, holding it, unmatched up to kOpWorkspaces times a size; any other holder, a
    // conflict) or fenced, the cursor lost -- is the pool's, counted run-only.
    std::shared_ptr<StageRegion> making;
    std::size_t making_offset = 0, making_bytes = 0;
    bool making_input = false;   // (the match making the region was an arriving input's)
    bool making_prepared = false;   // (and its site a CPU-prepared input's: a program instance, E41)
    bool making_retry = false;   // (E62: the retry of a refused making: its refusal is counted already)
    // (a call that set out to make the region and returns without it -- the card refused it now, the pool closed
    //  meanwhile -- leaves that allocation to the pool: the caller's retry (its reclaim ladder, a capture's wait)
    //  takes the pool, the cursor already past its op; a later first match makes the region)
    struct MakingRefused {
        std::shared_ptr<StageRegion>& making;
        const std::size_t& offset;
        const std::size_t& bytes;
        const bool& input;
        const bool& prepared;
        const bool& retry;
        ~MakingRefused() {
            if (!making || !making->span.empty()) return;
            making->unserved = bytes;
            making->unserved_input = input;
            // (its retry's class; a stage input's arrival is never run-only, a CPU-prepared one's is the program's)
            const bool arrival = input && !prepared;
            making->unserved_class = arrival ? PoolClass::Input : PoolClass::RunOnly;
            // (E62: its retry makes the region again; a refused retry is counted once, at the first refusal)
            making->unserved_making = true;
            making->unserved_making_offset = offset;
            making->unserved_making_prepared = prepared;
            if (retry) return;
            making->unserved_making_run_only = !arrival;
            ++making->counts.region_refused;
            if (!arrival) ++making->counts.run_only;
        }
    } making_refused{making, making_offset, making_bytes, making_input, making_prepared, making_retry};
    // (E40: a growth attempt of a traced size that counts no growth -- refused, its pool closed meanwhile, served
    //  from a ring entry or a slot, or its region's first sub-span unrecorded -- gives back what it took: a passed
    //  planned growth, or the trace itself (re-armed at 0, so the growth that does happen is traced too; the
    //  attempt's record stays said). `traced_size` is cleared the moment the block is the pool's (just before the
    //  growth's counting, below), so whatever the call does after keeps it, but for the region's failure there.
    //  Destroyed under the lock, as above. Two attempts of one size overlapping in serve()'s unlocked window, or a
    //  re-arm there, can misplace one count: a diagnostic's, arming once a segment)
    PoolId traced_pool{};
    std::size_t traced_size = 0;
    bool traced_took_trace = false;   // (the attempt took the trace itself, not a passed growth)
    struct TracedCountBack {
        std::map<PoolId, PrivatePool>& pools;
        const PoolId& pool;
        const std::size_t& size;
        const bool& took_trace;
        ~TracedCountBack() {
            if (size == 0) return;
            try {   // (a re-arm that cannot be made is a diagnostic's loss, never the allocation's)
                const auto p = pools.find(pool);
                if (p == pools.end()) return;
                auto& traced = p->second.traced_growth;
                if (took_trace) traced.try_emplace(size, 0);
                else if (const auto t = traced.find(size); t != traced.end()) ++t->second;
            } catch (...) {}
        }
    } traced_count_back{private_pools_, traced_pool, traced_size, traced_took_trace};
    // (the region branch walked this allocation, on the stage's thread: only such a one may carry the cursor's
    //  pending match line into the run trace; any other leaves it pending for the stage's own allocation)
    bool walked = false;
    t_pool_class = PoolClass::RunOnly;   // (this call's class, set by the region branch, taken by its pool path)
    if (pool_id != PoolId{} && (lt == Lifetime::Transient || lt == Lifetime::Workspace)) {
        const auto pit = private_pools_.find(pool_id);
        if (pit != private_pools_.end() && pit->second.region && !pit->second.region->failed &&
            !pit->second.region->retired) {
            auto& r = *pit->second.region;
            const std::size_t aligned = align_up(bytes);
            bool served = false;
            // (a stage input arriving: matched to the program's input sites only, StageCursor::match; work outside the
            //  traced program: never matched, the cursor's state untouched)
            using foxburrow::plan::StageAllocation;
            const auto kind = foxburrow::plan::StageAllocationScope::current();
            const bool input = kind == StageAllocation::Input;
            const bool off = std::this_thread::get_id() == r.thread && kind == StageAllocation::OffProgram;
            const bool program = std::this_thread::get_id() == r.thread && !off;
            walked = program;
            if (program && input) ++r.counts.inputs;
            // (this allocation is the pending match's retry: the same size and kind, from the stage's thread)
            const bool retry = program && r.unserved == aligned && r.unserved_input == input;
            // (anything else from the stage's thread: no retry; another thread's says nothing of it)
            if (program && !retry) {
                r.unserved = 0;
                // (E62: a refused making's retry is its next allocation or none; its latch goes with it)
                r.unserved_making = false;
                r.unserved_making_run_only = false;
            }
            const auto to_end_before = r.cursor->to_end();
            // (a shadow placement waits for this allocation's own retry only)
            if (program && !retry) r.shadow_pending = false;
            if (program && !retry) r.trace_match = false;
            bool shadowed = false, arrived = false;
            if (std::this_thread::get_id() != r.thread) {
                ++r.counts.other_thread;   // (the cursor is the stage thread's: another thread's is the pool's)
            } else if (off) {
                ++r.counts.off_program;
                t_pool_class = PoolClass::Off;
            } else if (retry && r.unserved_making && r.span.empty() && !r.shadow) {
                // (E62: the retry of the region's refused making: the region made again at that match's offset,
                //  this call growing the pool by it, as the first match's call set out to -- the cursor already
                //  passed the op, so its offset is the one kept. The first match's guards hold unchanged: the plan,
                //  the offset and the size are the same (past_end), and with no span and no shadow there is no live
                //  or fenced range and no stream set yet. unserved_making holds only while the span is empty: set
                //  by MakingRefused on an empty span, cleared here and by any other program allocation)
                ++r.counts.retries;   // (E38: a retried allocation disturbs the run's verdict, never its proof)
                r.unserved = 0;
                r.unserved_making = false;
                making = pit->second.region;
                making_offset = r.unserved_making_offset;
                making_bytes = aligned;
                making_input = input;
                making_prepared = r.unserved_making_prepared;
                making_retry = true;
                bytes = r.cursor->offsets().plan.region;
                served = true;
            } else if (retry) {
                ++r.counts.retries;   // (E38: a retried allocation is counted again: the run's verdict is disturbed)
                r.unserved = 0;   // (the retry of a match the pool served: the cursor already passed it)
                shadowed = r.shadow_pending;   // (a shadow placement's retry: still that placement)
                // (the pending match's class and counting, again: a stage input's Input and a prepared input's Kept
                //  are arrivals, never run-only; a prepared input's pool-served program site is run-only, counted
                //  again as every retried program instance is, E41)
                t_pool_class = r.unserved_class;
                arrived = input && r.unserved_class != PoolClass::RunOnly;
            } else if (const auto at = r.cursor->match(aligned, input); !at) {
                // (an op kept to the stage's end was consumed: its retry must not take the next op)
                if (r.cursor->to_end() != to_end_before) {
                    r.unserved = aligned;
                    r.unserved_input = input;
                    // (kept to the end; an input site's instance outside an Input scope is still an arrival: a
                    //  stage input's is input_copy_bytes, never the plan's kept_to_end. A CPU-prepared input's is
                    //  the stage's own upload, which kept_to_end holds: Kept, arriving or not, E41)
                    r.unserved_class = r.cursor->last_match_prepared() ? PoolClass::Kept
                                     : input                            ? PoolClass::Input
                                                                        : PoolClass::Kept;
                    t_pool_class = r.unserved_class;
                    if (input) ++r.counts.to_end_inputs;   // (E38: a to_end site an arrival took, never run-only)
                } else if (input) {
                    t_pool_class = PoolClass::Input;   // (an arrival no site of its size takes: input_copy_bytes)
                } else if (r.cursor->last_passed_input()) {
                    // ((c5f) a program allocation that passed an input site of its own size and found no program site:
                    //  an upload made outside its StageInputScope -- the alarm; the allocation is run-only, as any
                    //  allocation no site takes, and the proof misses: the sweep's defect, never absorbed. Counted
                    //  once: the run-only path below marks r.unserved, so a retry takes the retry branch, no second
                    //  match)
                    ++r.counts.unscoped_inputs;
                }
                // (an input -- its site kept to the stage's end (a prepared one's Kept, E41), or none of its size
                //  here: data the stage receives, the pool's, never run-only)
                arrived = input;
            } else {
                // (a program allocation matched its own program site: beside an input site no arrival took, no alarm
                //  ((c5f): the alarm is a pass with no program site after it, above))
                r.trace_match = true;
                r.trace_kind = 'p';
                r.trace_site = r.cursor->last_site();
                r.trace_where = r.cursor->where();
                const auto region_bytes = r.cursor->offsets().plan.region;
                const bool past_end = *at > region_bytes || aligned > region_bytes - *at;
                const auto live_end = r.live.end();
                const auto holder = past_end ? live_end : StageRegion::met(r.live, *at, aligned);
                if (past_end || holder != live_end) {
                    // (9h''': a range past the region's end is the plan's defect. A live range the region's LATEST
                    //  placement holds, another site's, says this allocation is not the planned instance but a
                    //  kernel's own workspace -- CUDA's reductions (Reduce.cuh) allocate buffer and semaphores
                    //  right after the op's output, while it lives, and the Meta trace makes neither -- so the
                    //  cursor is put back for the instance still to come and the pool serves this one. Any other
                    //  holder -- an older instance, or the placed site's own -- is the run keeping an instance past
                    //  its program: a conflict, a defect, and the cursor goes on.)
                    const auto placed = r.cursor->last_site();
                    // (an unmatch the cursor cannot make -- no match to undo, lost, nested, its frame moved --
                    //  leaves it gone on: a conflict)
                    bool unplanned = false;
                    if (!past_end && holder->second.site != placed && holder->second.placement == r.placements) {
                        if (r.put_back_at != r.placements) {
                            r.put_back_sizes.clear();
                            r.put_back_at = r.placements;
                        }
                        if (static_cast<std::size_t>(std::count(r.put_back_sizes.begin(), r.put_back_sizes.end(),
                                                                aligned)) < StageRegion::kOpWorkspaces) {
                            try {
                                // (room first, so a size is recorded only for a put-back made)
                                r.put_back_sizes.reserve(r.put_back_sizes.size() + 1);
                                unplanned = r.cursor->unmatch();
                                if (unplanned) r.put_back_sizes.push_back(aligned);
                            } catch (...) {}   // (no room: not put back, a conflict)
                        }
                    }
                    r.note_met(unplanned, placed, *at, aligned, past_end ? nullptr : &*holder);
                    r.trace_kind = unplanned ? 'u' : 'c';
                } else if (StageRegion::meets(r.fenced, *at, aligned)) {
                    ++r.counts.fenced;
                    r.trace_kind = 'f';
                } else if (r.stream_set && stream != r.stream) {
                    ++r.counts.other_stream;
                    r.trace_kind = 's';
                } else if (r.shadow) {
                    // (measured, not served: the pool serves it, and the placement is kept against its block)
                    r.shadow_pending = true;
                    r.shadow_at = *at;
                    r.shadow_bytes = aligned;
                    if (!r.stream_set) {
                        r.stream = stream;
                        r.stream_set = true;
                    }
                    shadowed = true;
                } else if (r.span.empty()) {
                    making = pit->second.region;
                    making_offset = *at;
                    making_bytes = aligned;
                    making_input = input;
                    making_prepared = r.cursor->last_match_prepared();
                    bytes = region_bytes;   // (this call grows the pool by the region; the match is served in it)
                    served = true;
                } else {
                    try {
                        const auto base = r.span.base + *at;
                        region_spans_.emplace(base, RegionSpan{pit->second.region, *at, aligned,
                                                                  r.cursor->last_site(), false, false});
                        try {
                            r.live.emplace(*at, StageRegion::LiveRange{aligned, r.cursor->last_site(),
                                                                       r.placements + 1, r.cursor->where()});
                            ++r.placements;
                        } catch (...) {
                            region_spans_.erase(base);
                            throw;
                        }
                        ++r.counts.matched;
                        out.fail = VmmSpace::Fail::ok;
                        out.span = Span{base, aligned};
                        // (a served sub-span is the run's allocation too: its line, its match, its free's line)
                        note_run_allocation_locked_(pit->second, aligned, Span{base, aligned}, walked, false);
                        return out;
                    } catch (...) {
                        r.failed = true;   // (a sub-span that cannot be recorded ends the region's serving)
                    }
                }
                if (!served) {
                    r.unserved = aligned;
                    r.unserved_input = input;
                    // (a matched program instance the pool serves: run-only; a stage input: its own class, an
                    //  arrival, never run-only. A CPU-prepared input's site is the stage's own program instance,
                    //  which the region holds and nothing beside it: run-only, E41)
                    const bool arrival = input && !r.cursor->last_match_prepared();
                    r.unserved_class = arrival ? PoolClass::Input : PoolClass::RunOnly;
                    t_pool_class = r.unserved_class;
                    arrived = arrival;
                }
            }
            if (!served && !shadowed && !arrived && !off) ++r.counts.run_only;
        }
    }

    std::uint64_t pool_generation = 0;
    // (E45: the census of the pool's blocks that hold the request, taken at a growth, counted when the block is
    //  carved; `held_any` false is a growth with no such block)
    std::array<bool, kBlockRefusals> passed{};
    bool held_any = false;
    // (E45: the growth's holder -- the smallest live block within the reuse rule's ratio, the earliest of equal
    //  ones -- by its base and ordinal; 0: none)
    std::uintptr_t holder_base = 0;
    std::size_t holder_ordinal = 0, holder_bytes = 0;
    if (pool_id != PoolId{}) {
        auto pit = private_pools_.find(pool_id);
        if (pit == private_pools_.end() || pit->second.use_count == 0) return out;
        auto& pool = pit->second;
        pool_generation = pool.generation;
        // The rule is tested on the aligned size, as the plan's Meta allocator asks it (blocks are carved
        // aligned): on the raw size a 100-byte tensor would refuse the 512-byte block the plan reused.
        const std::size_t reuse_asked = align_up(bytes);
        // (E36: the program's first allocation after a load phase gives that phase's cached blocks back)
        if (pool.off_armed_count != 0 && pool.off_armed_for(std::this_thread::get_id()) &&
            foxburrow::plan::StageAllocationScope::current() != foxburrow::plan::StageAllocation::OffProgram)
            release_ended_off_phase_locked_(pool);
        // (the region is a fresh block of its own, never a cached one: `making` skips the reuse)
        for (auto it = making ? pool.cached_by_size.end() : pool.cached_by_size.lower_bound(reuse_asked);
             it != pool.cached_by_size.end();) {
            // (ascending: every block from here on is larger than the rule lets this request take)
            if (!foxburrow::plan::pool_block_serves(it->first, reuse_asked)) break;
            const auto found = pool_blocks_.find(it->second);
            if (found == pool_blocks_.end() || !found->second.cached ||
                found->second.span.bytes != it->first || found->second.pool != pool_id) {
                // The block left the cache (or the pool) since it was indexed.
                it = pool.cached_by_size.erase(it);
                continue;
            }
            auto& block = found->second;
            // (beside a stage's region, only a block of this allocation's class: block_serves, E42)
            if (block.live || block.quarantined || (!block.ready && block.stream != stream) ||
                (pool.region && !pool.region->block_serves(block.span.base, block.off_phase, t_pool_class))) {
                ++it;
                continue;
            }
            try {
                auto& uses = stream_uses_.at(block.span.base).streams;
                if (std::find(uses.begin(), uses.end(), stream) == uses.end())
                    uses.push_back(stream);
            } catch (...) {
                out.error = std::current_exception();
                return out;
            }
            pool.cached_by_size.erase(it);
            if (auto live = lane_live_.find(block.span.base); live != lane_live_.end())
                live->second.published = false;
            block.live = true;
            block.ready = false;
            block.cached = false;
            block.stream = stream;
            ++pool.live_blocks;
            if (pool.region) {
                // (work outside the traced program is no measured placement and no retry: the cursor's state stays;
                //  another thread's is neither either -- shadow_place_locked_ and the clear below test the thread)
                const bool off = std::this_thread::get_id() == pool.region->thread &&
                                 foxburrow::plan::StageAllocationScope::current() ==
                                     foxburrow::plan::StageAllocation::OffProgram;
                // (a reused block is filed already, to the class that carved it -- the only class it serves beside a
                //  served region; a shadow placement's reuse is still measured)
                if (!off) (void)shadow_place_locked_(*pool.region, pool.region, block.span.base);
                // (served: a later allocation of this size is a new one; only the stage thread's retry is marked)
                if (!off && std::this_thread::get_id() == pool.region->thread) pool.region->unserved = 0;
            }
            note_run_allocation_locked_(pool, reuse_asked, block.span, walked, false);
            // (E45: the reuse's ordinal in an execution pool, kept by the block for a growth that names it holder;
            //  its taker in any pool, for a holder's free: E40's traced growths name holders in any pool)
            if (pool.execution_workspace) block.ordinal = ++pool.allocations;
            block.taker = std::this_thread::get_id();
            out.fail = VmmSpace::Fail::ok;
            out.span = block.span;
            // (the pool trace's other half: a smaller request taking a block of the traced size is invisible to
            //  the growth record, and it is what makes the NEXT request of that size grow the pool. Logged once
            //  the reuse is complete; a record that fails is lost, never the allocation.)
            if (pool.execution_workspace && block.span.bytes > reuse_asked)
                if (const auto threshold = foxburrow::pool_growth_trace_bytes.load(std::memory_order_relaxed);
                    threshold && block.span.bytes >= threshold) {
                    try {
                        spdlog::info("[pool-reuse] side=stage asked={} block={} stack:\n{}", bytes, block.span.bytes,
                                     c10::get_backtrace(1, 40));
                    } catch (...) {}
                }
            return out;
        }
        // (an execution pool's growths past [training] pool_trace's threshold, or a size this pool was asked to
        //  trace, E40: once)
        const auto threshold = foxburrow::pool_growth_trace_bytes.load(std::memory_order_relaxed);
        // (one attempt per traced size, under the arena's lock, once its planned growths have passed: erased now,
        //  so a record that cannot be made is lost, and the segment's end names the traced sizes never said --
        //  Arena::traced_pool_growth. Reached by every attempt to grow (a reuse returned above; a graph pool has
        //  no region); an attempt that adds no block gives back what it took, TracedCountBack)
        bool traced = false;
        if (!pool.traced_growth.empty())
            if (const auto t = pool.traced_growth.find(align_up(bytes)); t != pool.traced_growth.end()) {
                traced_pool = pool_id;
                traced_size = t->first;
                traced_took_trace = t->second == 0;
                if (traced_took_trace) {
                    pool.traced_growth.erase(t);
                    traced = true;
                } else {
                    --t->second;
                }
            }
        const bool said = (pool.execution_workspace && threshold && bytes >= threshold) || traced;
        if ((pool.execution_workspace && !making) || said) {
            // E45's census: every block of the pool at least the request's size, by why it did not serve it -- the
            // cached ones the reuse walked, the live, those behind their events (which the reuse never sees) and
            // those too large for the reuse rule alike. One walk of the pool's blocks a growth, under the lock the
            // reuse held: a stage's pool grows about fifty times and its worst seen run 568 (12-25); the walk is a
            // hash lookup and the classifier's tests a block, small beside the carve that follows. An execution
            // pool counts it (at the carve, below); a traced growth in any pool lists it (E40: a training graph
            // session's too).
            std::string held;
            for (const auto base : pool.blocks) {
                const auto found = pool_blocks_.find(base);
                if (found == pool_blocks_.end() || found->second.pool != pool_id ||
                    found->second.span.bytes < reuse_asked)
                    continue;
                const auto state = fitting_block_state_locked_(pool, base, found->second, reuse_asked, stream);
                passed[static_cast<std::size_t>(state)] = true;
                held_any = true;
                // (the holder: an execution pool's growth (a region's own block, ordinal 0, never), or a said one in
                //  any pool -- a graph pool counts no ordinals, so its first smallest live block)
                if (const auto& b = found->second; state == BlockRefusal::live &&
                    (pool.execution_workspace ? b.ordinal != 0 : said) &&
                    (holder_base == 0 || b.span.bytes < holder_bytes ||
                     (b.span.bytes == holder_bytes && b.ordinal < holder_ordinal))) {
                    holder_base = base;
                    holder_ordinal = b.ordinal;
                    holder_bytes = b.span.bytes;
                }
                // (allocate is noexcept: a listing that fails is lost, never the allocation)
                if (said) try {
                        held += fmt::format(" {}:{}", found->second.span.bytes,
                                            kBlockRefusalNames[static_cast<std::size_t>(state)]);
                    } catch (...) {}
            }
            // (E40: a traced growth's holder logs its free's stack, once -- marked under this lock while it is live)
            if (traced && holder_base != 0)
                if (const auto h = pool_blocks_.find(holder_base); h != pool_blocks_.end()) h->second.trace_free = true;
            // (the stack names where the run asks a block the plan's simulation, the same rule, did not grow)
            if (said) try {
                    // (a region's own block skips the reuse, so a `cached` block beside it was not refused)
                    spdlog::info("[pool-growth] side=stage{}{} bytes={} fitting:{} holder={} stack:\n{}",
                                 traced ? " traced=1" : "", making ? " region=1" : "", bytes,
                                 held.empty() ? std::string(" none") : held,
                                 holder_base == 0 ? std::string("none")
                                 : holder_ordinal != 0 ? fmt::format("{}#{}", holder_bytes, holder_ordinal)
                                                       : fmt::format("{}@{:#x}", holder_bytes, holder_base),
                                 c10::get_backtrace(1, 40));
                } catch (...) {}
        }
        if (!pool.execution_workspace) lt = Lifetime::Pool;
    }

    if (lt == Lifetime::Weights || lt == Lifetime::Ring) {
        // Inside a streamed block, weights come from THE RING ENTRY for that
        // block index. Same index, same bytes, every cycle -- which is what
        // turns a streamed forward's ~283,000 alloc/free pairs into zero.
        if (t_ring_filling != 0) {
            for (auto& r : rings_) {
                if (r.owner() != t_ring_owner || r.key() != t_ring_filling ||
                    !r.filling() || r.retiring()) continue;
                if (auto s = r.bump(bytes)) { out.fail = VmmSpace::Fail::ok; out.span = s; return out; }
                // ENTRY EXHAUSTED MID-BLOCK: part of the block is in the ring
                // entry, the remainder would land outside with a different
                // lifetime, and the next cycle overwrites the ring half while
                // the outside half persists — a block assembled from two
                // different cycles, NaN at step 0, a black image at HTTP 200.
                // A caller bug every time (entry sized by a different
                // measurement than the walk consumes); say so audibly.
                static std::atomic<std::uint64_t> spills{0};
                const auto n = spills.fetch_add(1, std::memory_order_relaxed);
                if (n < 8 || (n & 0xFFu) == 0) {
                    spdlog::error("[fb-ring] dev={} key=0x{:x} ENTRY EXHAUSTED "
                                  "mid-block: wanted {} MiB, entry is {} MiB. "
                                  "Refusing the block because its declared "
                                  "ring storage does not cover the loader layout.",
                                  device_, r.key(), bytes >> 20,
                                  r.entry_bytes() >> 20);
                }
                out.error = std::make_exception_ptr(std::logic_error(
                    "streamed block exceeds its declared ring storage"));
                return out;
            }
        }
        // Inside a fill, weights come from THE SLOT, so the walk reproduces
        // the previous layout exactly and a swap costs no allocation. WEIGHTS
        // only: a Ring allocation is a rotating window and never gets a fixed
        // home (the Z-Image NaN class above), even inside an open fill.
        if (t_filling_key != 0 && lt == Lifetime::Weights) {
            // The exact slot commit_fill opened, by (key, base) — never
            // first-match-by-key, which now names a sibling.
            const int fi = slot_index_at_(t_filling_key, t_filling_base);
            if (fi >= 0) {
                if (auto s = slots_[static_cast<std::size_t>(fi)].bump(bytes)) {
                    out.fail = VmmSpace::Fail::ok; out.span = s; return out;
                }
            }
            // Slot too small for this member of its own class: fall through
            // rather than fail, and let the report say the layout grew.
        }
    }

    // GRANULE-LEVEL SEGREGATION, ROUTED BY LIFETIME. This was a placement
    // BIAS — "there are no fences and no per-lifetime capacity" — and a bias
    // is what the 2026-09-02 incident walked through. It is now a fence at
    // granule level: the two bands never share a granule, and the boundary
    // between them is a frontier that moves on demand (VmmSpace::Band).
    //
    // ROUTED BY LIFETIME, NEVER BY WHETHER A SLOT WAS OBTAINED. Several sites
    // above refuse a slot for correctness reasons — an unnamed tenant, a
    // second filler, a ring mid-write — each backed by a measured NaN or
    // black-frame incident, and each falls through to here with a multi-GiB
    // WEIGHTS allocation. Because the band comes from `lt` and not from the
    // slot outcome, those weights still land in durable memory. Not one of
    // those refusals had to be touched to get that.
    //
    //   durable   Weights, Ring, Pool. Pool is durable because a replayed
    //             graph reads those addresses long after the capturing stage
    //             ended (D37) — it is the one "transient-looking" lifetime
    //             that genuinely is not.
    //   workspace everything else.
    //
    // Pool placement supplies locality. Private-pool ownership below retains
    // the VMM allocation refs independently of DataPtr lifetime, which is the
    // actual exclusion from harvest while a graph can still replay.
    //
    // Job is gone from the predicate: NOTHING IS EVER TAGGED Job (see the
    // enum), so it was a branch on a value that cannot occur.
    //
    // Bootstrap is NOT routed durable, and that is deliberate against the
    // obvious reading of "Bootstrap must not land in a lane band that gets
    // reset underneath it". t_lifetime DEFAULTS to Bootstrap, so it is the
    // ambient tag of every allocation on every thread that never entered a
    // LifetimeScope — not a pre-carve marker. Routing it durable would make
    // every unscoped allocation in the process a permanent resident. The
    // hazard that comment names needs a workspace RESET to exist, and there
    // is none. The counter below is here to measure what actually arrives
    // this way before anybody acts on it.
    if (lt == Lifetime::Bootstrap && carved()) {
        static std::atomic<std::uint64_t> boot_after_carve{0};
        const auto k = boot_after_carve.fetch_add(1, std::memory_order_relaxed);
        if (k < 8 || (k & 0xFFFFu) == 0)
            spdlog::info("[fb-arena] dev={} Bootstrap-tagged allocation of {} "
                         "MiB AFTER carve (occurrence {}) — this is the ambient "
                         "default lifetime, so it means an allocation path with "
                         "no LifetimeScope. It is served from the WORKSPACE "
                         "band; routing it durable would make every unscoped "
                         "allocation a resident.",
                         device_, bytes >> 20, k + 1);
    }
    const auto band = band_for(lt);
    // DURABLE TRAFFIC THAT IS NOT A RESIDENT — the counter, and the whole
    // argument for it, is at Arena::durable_unslotted(). Reaching this line
    // with a durable band means the ring and slot fast paths above both
    // declined, so this allocation is about to become an ordinary span inside
    // the weight neighbourhood. For a real weight fill that is normal (the
    // first fill of a layout carves before it bumps); for the two video-path
    // sites named there it is per-step and per-job churn, and nothing else in
    // the process can currently see it.
    if (band == VmmSpace::Band::durable) {
        durable_unslotted_.fetch_add(1, std::memory_order_relaxed);
        durable_unslotted_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }

    const auto serve = [&]() -> VmmSpace::AllocResult {
        // Driver calls possible inside: never under mu_.
        lk.unlock();
        // (quiet: the reclaim ladder below retries a refusal; a final one is
        // reported where the allocation is given up, with the card's state)
        auto r = space_.alloc(bytes, band, lt == Lifetime::Weights ? WeightTenantScope::current() : std::string{},
                              /*quiet=*/true);
        lk.lock();
        return r;
    };

    auto got = serve();

    // On refusal, reap free slots (their spans are va_live but tenantless)
    // and retry — the same rung the banded ladder had, minus the geometry.
    //
    // map_failed is excluded like poisoned: a cuMemMap that refused with
    // the bytes in hand, already retried once on fresh VA inside the space.
    // The reap and the event waits below free bytes the card already has —
    // up to two more map attempts and 4 s of lane stall for a fault that is
    // neither capacity nor time-dependent. Straight back to the shim.
    const auto retriable = [](VmmSpace::Fail f) {
        return f != VmmSpace::Fail::ok && f != VmmSpace::Fail::poisoned &&
               f != VmmSpace::Fail::map_failed;
    };
    // RE-TEST abandoned_ under the re-acquired lock before any reap rung:
    // serve() dropped mu_ around space_.alloc, and abandon() can win that
    // window; a reap after it records vacate events on the dead context
    // (reap_free_slots() documents this exact contract).
    //
    // execution_plan is reaped too: a stage over its plan is granted an
    // overdraft whenever the card still honours every other commitment
    // (VmmSpace::execution_fits_locked_), so a refusal there means the card
    // is short, and reaping tenantless slots returns their funding.
    if (retriable(got.fail) && !abandoned_.load(std::memory_order_relaxed)) {
        if (reap_free_slots_locked_() > 0) got = serve();
    }

    // VA EXHAUSTION NEEDS THE HARD REAP, AND ONLY THE HARD REAP.
    //
    // The soft reap above VACATES a free slot: refs drop, the granules go
    // idle-harvestable, and the VA STAYS so reclaim_span can re-take it for
    // zero driver calls. That is the right trade for budget pressure and it
    // returns not one byte of address space — so against va_exhausted it is a
    // no-op that looks like a rung. The hard reap releases the span, which is
    // the only path in this file that gives VA back to a band's free list.
    //
    // plan_fill and ensure_ring have had this escalation since the split
    // (:998, :1274). Arena::allocate — the door every transient and every
    // library workspace comes through — did not, because va_exhausted was
    // structurally unreachable before the bands: one global free list over a
    // 4x reservation only ran out when the process genuinely had. A band can
    // now exhaust its OWN territory while the card is most of the way free, so
    // the condition is reachable on the busiest path in the allocator and the
    // ladder it lands in has to be able to answer it.
    if (got.fail == VmmSpace::Fail::va_exhausted && !abandoned_.load(std::memory_order_relaxed)) {
        if (reap_free_slots_locked_(/*hard=*/true) > 0) got = serve();
    }

    // Pending frees still belong to their producer streams. They are polled
    // at entry; allocation never parks behind another lane's completion.

    if (abandoned_.load(std::memory_order_relaxed)) {
        out.fail = VmmSpace::Fail::poisoned;
        out.reason = VmmSpace::Reason::poisoned;
        return out;
    }
    if (got.fail != VmmSpace::Fail::ok) {
        out.fail   = got.fail;
        out.reason = got.reason;
        return out;
    }

    const Span s = *got.span;
    try {
        auto [record, inserted] = stream_uses_.try_emplace(s.base);
        (void)inserted;
        record->second.streams.push_back(stream);
    } catch (...) {
        stream_uses_.erase(s.base);
        (void)space_.release_span(s);
        out.error = std::current_exception();
        return out;
    }
    if (pool_id != PoolId{}) {
        const auto pit = private_pools_.find(pool_id);
        if (pit == private_pools_.end() || pit->second.generation != pool_generation ||
            pit->second.use_count == 0 || (making && making->retired)) {
            // The routing owner closed during the unlocked VMM allocation (or, E23 step 9, the stage's offsets
            // were closed meanwhile: the region it was making is ended).
            // No tensor or stream has seen this span, so return it directly.
            (void)space_.release_span(s);
            stream_uses_.erase(s.base);
            return out;
        }
        auto& pool = pit->second;
        try {
            const auto self = std::this_thread::get_id();
            const bool load_phase = !making &&
                foxburrow::plan::StageAllocationScope::current() == foxburrow::plan::StageAllocation::OffProgram &&
                (!pool.region || self == pool.region->thread);
            // (designated: every other field its default -- live, nothing cached or held; E45's ordinal is set at
            //  the growth's commit, its taker here)
            pool_blocks_.emplace(s.base, PoolBlock{
                .pool = pool_id, .span = s, .stream = stream,
                .off_phase = load_phase ? foxburrow::plan::StageAllocationScope::off_phase() : 0,
                .off_thread = self, .taker = self});
            pool.blocks.insert(s.base);
            ++pool.live_blocks;
            if (load_phase) {
                pool.off_blocks.insert(s.base);
                pool.arm_off(self);
            }
            if (pool.region && !making) {
                const bool off = self == pool.region->thread &&
                                 foxburrow::plan::StageAllocationScope::current() ==
                                     foxburrow::plan::StageAllocation::OffProgram;
                if (off || !shadow_place_locked_(*pool.region, pool.region, s.base))
                    pool.region->note_pool_block(s.base, s.bytes, bytes, t_pool_class);
                else
                    pool.region->block_class.erase(s.base);   // (a measured placement's: no earlier block's class)
                // (served: a later allocation of this size is a new one; only the stage thread's retry is marked)
                if (!off && self == pool.region->thread) pool.region->unserved = 0;
            }
            // (a region's own block is no growth past the cache -- the count below skips it too -- so no `g`; its
            //  `a` line is numbered in the trace and not in PrivatePool::allocations: a served stage only, which
            //  pool_replay.py does not replay)
            note_run_allocation_locked_(pool, align_up(bytes), s, walked, !making);
        } catch (...) {
            // (a class filed for it goes with it: its carved bytes stay counted, overstated, never under)
            if (pool.region) pool.region->block_class.erase(s.base);
            pool_blocks_.erase(s.base);
            pool.blocks.erase(s.base);
            pool.off_blocks.erase(s.base);
            (void)space_.release_span(s);
            stream_uses_.erase(s.base);
            out.error = std::current_exception();
            return out;
        }
        if (pool.execution_workspace && spdlog::should_log(spdlog::level::debug)) {
            try {
                const auto& owner = ExecutionScope::current();
                spdlog::debug("[execution-pool] dev={} owner={} grow={} blocks={} live={} stream={}",
                    device_, owner ? *owner : std::string{}, s.bytes,
                    pool.blocks.size(), pool.live_blocks, static_cast<const void*>(stream));
            } catch (...) {}
        }
    }
    // THE LANE'S MEASURED WORKING SET — Transient AND Workspace.
    //
    // This counter is the ONLY input to lane_watermark(), which is the only
    // input to planner_note_stage_watermark(): it IS the per-family workspace
    // admission profile. What belongs in it is "what this lane concurrently
    // needed", and cuBLAS/cuBLASLt/cuDNN scratch is that by any reading.
    //
    // It used to arrive here tagged Transient, because raw_alloc_with_stream
    // inherited the ambient scope and the ambient scope during compute is
    // Transient. Forcing Lifetime::Workspace at that door was right and fixes
    // something worse than placement — see the note there — but it also, and
    // silently, moved a live term OUT of this measurement. The error runs in
    // the UNDER-measure direction, which is the dangerous one: a smaller
    // learned working set admits more co-resident work and the card runs short
    // mid-stage. Two standing rules say not to let that ship unremarked
    // (admission-ws-contamination, no-guessed-sizes-in-admission).
    //
    // So the predicate follows the MEASUREMENT, not the band label. Weights,
    // Ring and Pool stay out for the reason the ws-profile contamination fix
    // put them out: a whole-model weight load billed against the loading lane
    // is what inflated the sdxl ws p95 to 16.5 GiB. Library scratch is not that
    // — it is disposable per-stage working set, which is the thing being
    // profiled.
    if ((lt == Lifetime::Transient || lt == Lifetime::Workspace) &&
        lane < kMaxLanes) {
        try {
            lane_live_[s.base] =
                LaneLive{lane, s.bytes, /*logical_freed=*/false,
                         /*workspace=*/lt == Lifetime::Workspace};
        } catch (...) {
            // Execution workspace retains its original lifetime, so this
            // accounting insertion happens after pool registration. No tensor
            // has received the span yet: unwind every pool index before its
            // address can be issued again by the VMM allocator.
            if (auto block = pool_blocks_.find(s.base); block != pool_blocks_.end()) {
                auto& pool = private_pools_.at(block->second.pool);
                unnote_run_allocation_locked_(pool, s.base);
                pool.blocks.erase(s.base);
                pool.off_blocks.erase(s.base);
                --pool.live_blocks;
                pool_blocks_.erase(block);
            }
            shadow_forget_locked_(s.base, false, true);   // (a measurement kept for it goes with it, uncounted)
            stream_uses_.erase(s.base);
            (void)space_.release_span(s);
            out.error = std::current_exception();
            return out;
        }
        lane_logical_bytes_[lane] += s.bytes;
        // Peak of the LOGICAL series: true concurrent demand, not
        // allocation turnover under settle latency (see lane_watermark).
        lane_peak_[lane] = std::max(lane_peak_[lane], lane_logical_bytes_[lane]);
    }
    // (E45: a growth, counted once nothing unwinds it -- a refused, abandoned or unwound attempt the shim retries is
    //  none; the region's own fresh block is no growth past the cache. The states were read before serve() dropped
    //  the lock: a block another thread readied meanwhile is still named, a diagnostic's noise.)
    // (E40: the block is the pool's now -- a growth of it happened -- so nothing is given back; kept for a region
    //  whose first sub-span then fails: that allocation fails, no growth is counted for it, and its block goes with
    //  the failed region at its end -- the trace given back there, so the next growth of the size is traced)
    const auto traced_committed = traced_size;
    traced_size = 0;
    if (pool_id != PoolId{} && !making)
        if (const auto pit = private_pools_.find(pool_id); pit != private_pools_.end() &&
            pit->second.generation == pool_generation && pit->second.execution_workspace) {
            auto& pool = pit->second;
            const auto asked = align_up(bytes);
            ++pool.growths;
            pool.growth_bytes += asked;
            // (`cached` is not expected here: a block the reuse could take is taken, and the census names every
            //  other block by an earlier state -- fitting_block_state_locked_'s order. One counted would be a cached
            //  block missing from cached_by_size, which no path makes today: the count would show it.)
            for (std::size_t i = 0; i < kBlockRefusals; ++i)
                if (passed[i]) {
                    ++pool.refused_growths[i];
                    pool.refused_bytes[i] += asked;
                }
            if (!held_any) {
                ++pool.bare_growths;
                pool.bare_bytes += asked;
            }
            // (E45: the growth's ordinal among the pool's allocations, its bytes and its holder; the new block keeps
            //  its ordinal. A holder freed while serve() had dropped the lock is recorded freed here.)
            ++pool.allocations;
            // (its taker was set when it was registered: this thread)
            if (const auto made = pool_blocks_.find(s.base); made != pool_blocks_.end())
                made->second.ordinal = pool.allocations;
            try {
                pool.growth_at.push_back(PrivatePool::GrowthAt{pool.allocations, asked, holder_ordinal});
                if (holder_base != 0) {
                    const auto h = pool_blocks_.find(holder_base);
                    if (h != pool_blocks_.end() && h->second.pool == pool_id && h->second.live &&
                        h->second.ordinal == holder_ordinal)
                        h->second.holder = true;
                    else if (std::none_of(pool.holder_freed.begin(), pool.holder_freed.end(),
                                          [&](const PrivatePool::HolderFree& f) { return f.holder == holder_ordinal; }))
                        // (once: another thread's growth may have named it and recorded its free already)
                        pool.holder_freed.push_back(PrivatePool::HolderFree{holder_ordinal, pool.allocations, 'c'});
                }
            } catch (...) {
                pool.growth_at_lost = true;
            }
        }
    out.fail = VmmSpace::Fail::ok;
    out.span = s;
    if (making) {
        // (E23 step 9: the block just made is the stage's region; this call's allocation is its first sub-span.
        //  The block stays the pool's, live, until the region is released.)
        making->span = s;
        making->stream = stream;
        making->stream_set = true;
        try {
            const auto base = s.base + making_offset;
            region_spans_.emplace(base, RegionSpan{making, making_offset, making_bytes,
                                                        making->cursor->last_site(), false, false});
            try {
                making->live.emplace(making_offset,
                                     StageRegion::LiveRange{making_bytes, making->cursor->last_site(),
                                                            making->placements + 1, making->cursor->where()});
                ++making->placements;
            } catch (...) {
                region_spans_.erase(base);
                throw;
            }
            ++making->counts.matched;
            if (making_retry) {
                // (E62: the region made by its refused making's retry: the refusal's counts taken back -- its
                //  allocation is served in the region after all, nothing of the program went to the pool)
                --making->counts.region_refused;
                if (making->unserved_making_run_only) --making->counts.run_only;
                making->unserved_making_run_only = false;
            }
            out.span = Span{base, making_bytes};
        } catch (...) {
            // (the region is made but its first sub-span cannot be recorded: the region serves no more, and this
            //  allocation fails as an allocation that could not be recorded does; the block stays the failed region's,
            //  released with it at the region's end)
            making->failed = true;
            out.fail = VmmSpace::Fail::poisoned;
            out.span.reset();
            out.error = std::current_exception();
            traced_size = traced_committed;   // (E40: this allocation failed, no growth counted: given back)
        }
    }
    return out;
}

void Arena::record_use(std::uintptr_t base, cudaStream_t stream) noexcept {
    if (!carved()) return;
    ReportingLock lk(*this);   // (a stream's use may end a region's serving: its report)
    if (abandoned_.load(std::memory_order_relaxed) || quarantined_locked_(base)) return;
    ++sstats_.attempted;
    // (E23 step 9: a sub-span another stream uses is fenced at its free, and the region block's own release waits
    //  for that stream; one that cannot be recorded ends the region's serving)
    if (const auto shadowed = shadow_spans_.find(base); shadowed != shadow_spans_.end()) {
        // (a measured placement another stream uses: fenced at its free, as a served one is; the pool block's own
        //  record takes the stream below, as any block's does)
        if (stream != shadowed->second.region->stream) shadowed->second.other_stream = true;
    }
    if (const auto span = region_spans_.find(base); span != region_spans_.end()) {
        auto& r = *span->second.region;
        if (stream != r.stream) {
            span->second.other_stream = true;
            try {
                auto& v = stream_uses_[r.span.base].streams;
                if (std::find(v.begin(), v.end(), stream) == v.end()) v.push_back(stream);
            } catch (...) {
                // (the region's release could not wait for this stream: the block is quarantined, never reused or
                //  freed under that stream's work, and serves no more; said once a region)
                const bool said = r.quarantined;
                r.quarantined = true;
                r.failed = true;
                quarantine_locked_(r.span);
                if (const auto block = pool_blocks_.find(r.span.base); block != pool_blocks_.end())
                    block->second.quarantined = true;
                if (!said) try {
                    queue_region_report_locked_({fmt::format("[plan-offsets-run] dev={} family={} op={}: a stream "
                                                             "using the region could not be recorded: the region is "
                                                             "quarantined", device_, r.family, r.op), true});
                } catch (...) {}
            }
        }
        ++sstats_.recorded;
        return;
    }
    // Slot bytes are never handed back block-by-block, so a stream recorded
    // against one has nothing to defer -- the slot's whole span is reclaimed at
    // once, under a pin that already forbids doing so mid-use.
    //
    // Test the SLOTS, not just the bounding interval. in_slot_region_ is a
    // two-comparison filter over the union of every slot span, so it is also
    // true of the gaps BETWEEN slots -- and scratch does land there, because a
    // large request that misses its band takes the weight side as a last
    // resort. Skipping on the interval alone silently exempted those blocks
    // from deferral, which is the one thing this function exists to arrange.
    if (in_slot_region_(base)) {
        for (const auto& sl : slots_) {
            const auto lo = sl.span().base;
            if (base >= lo && base < lo + sl.span().bytes) return;
        }
    }
    for (auto& ring : rings_) {
        if (!ring.owns(base)) continue;
        ring.record_use(stream);
        ++sstats_.recorded;
        return;
    }
    auto& v = stream_uses_[base].streams;
    if (std::find(v.begin(), v.end(), stream) == v.end()) v.push_back(stream);
    ++sstats_.recorded;
}

Arena::StreamStats Arena::stream_stats() const noexcept {
    if (!carved()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    return sstats_;
}

cudaEvent_t Arena::take_event_locked_() noexcept {
    if (!event_pool_.empty()) {
        cudaEvent_t e = event_pool_.back();
        event_pool_.pop_back();
        return e;
    }
    cudaEvent_t e = nullptr;
    // Disable timing: we only ever query completion, and a timing event costs a
    // driver-side timestamp on every record.
    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return e;
}

// One event per LIVE LANE STREAM on this device, recorded now — the vacate
// fence's readiness set. Under mu_, like deallocate's per-stream records:
// the critical section holds a BOUNDED number of driver calls (<= kMaxLanes
// event records), which is the rule that separates this from the O(pending)
// serialisation class. Device-guarded for the same reason deallocate is —
// the reap runs on whichever thread needed room.
std::vector<cudaEvent_t> Arena::record_vacate_events_locked_(
        bool* degraded, const std::vector<cudaStream_t>* extra) noexcept {
    std::vector<cudaEvent_t> out;
    // Slot retirement includes every lane. Ring retirement additionally
    // supplies its recorded copy/compute uses, including private streams.
    std::vector<cudaStream_t> streams;
    if (g_lane_stream_lister != nullptr && !g_lane_stream_lister(device_, streams)) {
        if (degraded != nullptr) *degraded = true;   // (a stream unlisted: no partial fence)
        return out;
    }
    if (extra != nullptr) streams.insert(streams.end(), extra->begin(), extra->end());
    if (streams.empty()) return out;
    // Unsplit cards report the default stream once per lane — dedupe so the
    // fence carries one event per distinct stream.
    std::sort(streams.begin(), streams.end());
    streams.erase(std::unique(streams.begin(), streams.end()), streams.end());
    // Host cache eviction may run on a thread that never entered CUDA.
    // Query the driver context without asking the runtime for a current device.
    vmm::DeviceContextGuard context(device_);
    if (!context) {
        if (degraded != nullptr) *degraded = true;
        return out;
    }
    std::size_t failed = 0;
    for (cudaStream_t s : streams) {
        cudaEvent_t e = take_event_locked_();
        if (e == nullptr) { ++failed; continue; }
        if (cudaEventRecord(e, s) != cudaSuccess) {
            cudaGetLastError();
            // DESTROY, never pool. If the cudaSetDevice above failed, this
            // event was CREATED against the wrong context and every record
            // on this device's streams will fail forever — and the pool is
            // LIFO, so pooling it plants a poison pill: every later take
            // pops it first, fails, and pushes it back, turning every
            // future vacate fence into the total-failure keep-slot arm
            // (slots never vacate again for the process life). A healthy
            // event lost to a transient failure costs one cheap re-create.
            // RETIRE, never pool, never destroy here: the handle may be a
            // RECYCLED one (pool <- drain / fence sweep) that a waiter copied
            // out of pending_events_ and is polling outside mu_ (see
            // dead_events_). Clear the sticky error the failed record latched.
            dead_events_.push_back(e);
            cudaGetLastError();
            ++failed;
            continue;
        }
        out.push_back(e);
    }
    if (failed > 0) {
        if (degraded != nullptr) *degraded = true;
        // NEVER SILENT (audit r4): any failed record happens exactly in the
        // driver-distress regime the five prod context deaths occurred in,
        // and the operator must be able to see it.
        // Slot reaps keep the slot for a later retry. Ring release transfers
        // the span to the arena's durable quarantine because its owner is gone.
        // Rate-limited: this runs under mu_.
        static std::atomic<std::uint64_t> n{0};
        const auto k = n.fetch_add(1, std::memory_order_relaxed);
        if (k < 8 || (k & 0x3Fu) == 0)
            spdlog::warn("[fb-slot] dev={} vacate-fence event record "
                         "DEGRADED: {} of {} distinct streams recorded "
                         "(event create/record failed — driver distress or "
                         "dying context; occurrence {})",
                         device_, out.size(), streams.size(), k + 1);
    }
    return out;
}

// Host-async fence sweep: query, never wait. A fence whose events all fired
// lifts the space-side guard (arena→space is the one permitted lock
// direction) and returns its events to the pool. An ERRORED event is the
// D52 shape — a dying context, not a retired one — so the span is
// QUARANTINED, exactly what drain_pending does to a poisoned block: the
// granules leave the idle census (no phantom idle bytes advertised to the
// flush logic), stay excluded from every harvest, fail reclaim_span (the
// slot cold-reloads if the device somehow survives), and only abandon()
// reclaims them. Handles of an errored fence are dropped, never pooled —
// they live on the dying context.
//
// ACCEPTED RESIDUAL (audit r5 LOW): this arm does not FEED abandon. The
// D51 wire in main.cpp polls poisoned_bytes(), which only drain_pending's
// errored deferred-free arm bumps — bumping it here would double-count
// the same granules the space already reports as quarantined (the stats
// view sums both), and go_offline deserves exactly one evidence class per
// byte. A death whose ONLY errored events are vacate fences therefore
// quarantines bytes that stay withheld until a lane fault or a
// deferred-free error lands the announcement — safe meanwhile (nothing
// can unmap them and the card is faulting anyway), just not
// self-cleaning. Wiring this arm into the announcement is an owner call.
void Arena::sweep_slot_fences_locked_() noexcept {
    if (abandoned_.load(std::memory_order_relaxed)) return;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return;
    if (slot_fences_.empty()) return;
    for (auto it = slot_fences_.begin(); it != slot_fences_.end(); ) {
        SlotFence& f = it->second;
        bool errored = false;
        while (!f.events.empty()) {
            const cudaError_t st = cudaEventQuery(f.events.back());
            if (st == cudaSuccess) {
                event_pool_.push_back(f.events.back());
                f.events.pop_back();
                continue;
            }
            if (st == cudaErrorNotReady) break;
            cudaGetLastError();
            spdlog::error("[fb-slot] dev={} vacate-fence event errored ({}) "
                          "for span base {:#x} — span QUARANTINED: bytes "
                          "withheld until an abandon that only a "
                          "deferred-free error or restart triggers (this "
                          "signal does not tear the device down itself)",
                          device_, cudaGetErrorName(st), it->first);
            errored = true;
            f.events.clear();   // handles die with the context; never pooled
        }
        if (errored) {
            // Quarantine FIRST, then lift: the quarantine bit excludes the
            // granules from harvest on its own, so there is no instant of
            // unprotected harvestability between the two space calls.
            //
            // quarantine_IDLE, not the blind range quarantine (r3 audit
            // HIGH): a HARD-reaped span's VA went back to the free list at
            // release, so by the time its event errors another tenant may
            // legitimately hold this range — refs>0 granules are that
            // tenant's live span (already harvest-proof via refs) and must
            // not be poisoned for the process life.
            space_.quarantine_idle(f.span);
            space_.lift_vacate_fence(it->first);
            it = slot_fences_.erase(it);
            continue;
        }
        if (f.events.empty()) {
            space_.lift_vacate_fence(it->first);
            it = slot_fences_.erase(it);
        } else {
            ++it;
        }
    }
}

void Arena::sweep_slot_fences() noexcept {
    if (!carved()) return;
    if (abandoned_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu_);
    // Re-tested under mu_ for the same reason as reap_free_slots: abandon()
    // stores abandoned_ inside the lock, so the pre-lock load can lose the
    // race. Harmless here (abandon() already cleared slot_fences_, so the
    // locked sweep would no-op) but the pattern must be the same in both.
    if (abandoned_.load(std::memory_order_relaxed)) return;
    sweep_slot_fences_locked_();
}

// The terminal free: the bytes genuinely return to service HERE and nowhere
// else — the settle path (drain_pending) and the immediate tail both land
// on it. release_span is pure bookkeeping under lazy decommit (granule refs
// drop, granules STAY mapped), so calling it under mu_ is safe and issues
// zero driver calls.
void Arena::lane_forget_locked_(std::uintptr_t base) noexcept {
    logical_release_locked_(base);
    lane_live_.erase(base);
}

void Arena::logical_release_locked_(std::uintptr_t base) noexcept {
    space_.end_resource_lifetime(base);
    auto it = lane_live_.find(base);
    if (it == lane_live_.end() || it->second.logical_freed) return;
    it->second.logical_freed = true;
    const auto lane = it->second.lane;
    if (lane < kMaxLanes)
        lane_logical_bytes_[lane] -=
            std::min(lane_logical_bytes_[lane], it->second.bytes);
}

void Arena::release_immediate_locked_(std::uintptr_t base) noexcept {
    if (quarantined_locked_(base)) return;
    if (auto it = pool_blocks_.find(base); it != pool_blocks_.end()) {
        auto& block = it->second;
        if (!block.retiring) {
            block.ready = true;
            if (auto pool = private_pools_.find(block.pool); pool != private_pools_.end()) {
                index_cached_block_locked_(pool->second, block);
                note_off_cached_locked_(pool->second, base);   // (E36: cached once its events retired)
            }
            block.cached = true;
            return; // Pool ownership retains refs after the last tensor dies.
        }
        auto& owner_pool = private_pools_.at(block.pool);
        owner_pool.blocks.erase(base);
        owner_pool.off_blocks.erase(base);
        pool_blocks_.erase(it);
    }
    if (g_settle_notify != nullptr) g_settle_notify(device_, base);
    // A block that skipped the defer path (no stream uses) reaches the
    // logical decrement here; the flag makes the deallocate-then-settle
    // sequence decrement exactly once.
    lane_forget_locked_(base);
    stream_uses_.erase(base);
    (void)space_.release_span(Span{base, 0});
}

bool Arena::quarantined_locked_(std::uintptr_t base) const noexcept {
    if (auto record = stream_uses_.find(base); record != stream_uses_.end() &&
        record->second.quarantined) return true;
    auto it = quarantined_spans_.upper_bound(base);
    if (it == quarantined_spans_.begin()) return false;
    --it;
    return base - it->first < it->second;
}

void Arena::quarantine_locked_(Span span) noexcept {
    if (span.bytes == 0 || quarantined_locked_(span.base)) return;
    if (auto record = stream_uses_.find(span.base); record != stream_uses_.end())
        record->second.quarantined = true;
    else
        quarantined_spans_.emplace(span.base, span.bytes);
    poisoned_bytes_ += span.bytes;
    lane_forget_locked_(span.base);
    // Retaining the VMM allocation keeps all of its granule refs and its VA.
    // No free or reap can reach this span again before state-only abandon.
}

// Retire what the GPU has finished with, in O(retired) rather than O(pending).
//
// EVENTS ON A STREAM COMPLETE IN ORDER. That single property is what removes
// the scan: walk each stream's queue from the FRONT and stop at the first event
// that is not ready, because everything behind it was recorded later on the same
// stream and therefore cannot be ready either. A steady state where nothing has
// retired costs ONE cudaEventQuery per active stream, not one per pending block.
//
// This replaces an end-to-end scan of every pending block, with a query per
// event, run under the arena lock on every allocation. At one lane it was free
// (single-stream traffic retires immediately, so the list stayed near empty); at
// four lanes on one card it serialised the device -- GPUs at 0-9% utilisation
// while ~3-second SDXL denoises took 60-117 seconds, every lane blocked in the
// allocator rather than on the GPU.
//
// Same structure c10's CUDACachingAllocator::process_events uses, and the reason
// upstream's per-device mutex is not a bottleneck: what matters is not whether
// the lock is device-wide, it is that the critical section never contains an
// unbounded number of driver round trips.
std::size_t Arena::drain_pending_locked_(bool block) noexcept {
    if (abandoned_.load(std::memory_order_relaxed)) return 0;
    if (pending_blocks_.empty() && capture_deferred_head_ == 0 &&
        !deferred_ring_retirement_ && !pool_retirement_pending_) return 0;
    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return 0;
    while (capture_deferred_head_ != 0) {
        const auto base = capture_deferred_head_;
        auto& record = stream_uses_.at(base);
        capture_deferred_head_ = record.next_deferred;
        record.next_deferred = 0;
        record.capture_deferred = false;
        pending_sub_locked_(space_.live_bytes_at(base));
        (void)deallocate_locked_(base);
    }
    if (deferred_ring_retirement_) {
        deferred_ring_retirement_ = false;
        for (std::size_t i = 0; i < rings_.size();) {
            const auto before = rings_.size();
            (void)retire_ring_locked_(i);
            if (rings_.size() == before) ++i;
        }
    }
    std::size_t freed = 0;

    for (auto sit = pending_events_.begin(); sit != pending_events_.end(); ) {
        auto& q = sit->second;
        while (!q.empty()) {
            const auto [e, base] = q.front();
            if (e != nullptr) {
                const cudaError_t st =
                    block ? cudaEventSynchronize(e) : cudaEventQuery(e);
                // NOT READY STOPS THIS STREAM. Not "skip and keep looking" --
                // the rest of this queue is strictly later on the same stream.
                if (st == cudaErrorNotReady) break;
                // D52: any OTHER error is a POISONED CONTEXT, not a retired
                // event. "The event will never tell us anything useful" is
                // true — but the conclusion used to be "so release the
                // block", which recycles bytes a dying DMA may still be
                // writing: corruption at the exact moment the device is
                // least diagnosable. Quarantine instead — the block leaves
                // the pending flow but NEVER returns to a band; only
                // abandon_device reclaims it, by freeing the whole carve.
                // The event handle stays out of the pool for the same
                // reason: it lives on the dying context.
                if (st != cudaSuccess) {
                    cudaGetLastError();
                    q.pop_front();
                    auto pit = pending_blocks_.find(base);
                    if (pit != pending_blocks_.end()) {
                        quarantine_locked_(Span{pit->second.base, pit->second.bytes});
                        pending_sub_locked_(pit->second.bytes);
                        pending_blocks_.erase(pit);
                    }
                    spdlog::error(
                        "[fb-alloc] dev={} deferred-free event errored ({}): "
                        "block at 0x{:x} QUARANTINED, {} MiB poisoned total — "
                        "context is dying, bytes withheld from reuse",
                        device_, cudaGetErrorName(st), base,
                        poisoned_bytes_ >> 20);
                    continue;
                }
                event_pool_.push_back(e);
            }
            q.pop_front();

            auto bit = pending_blocks_.find(base);
            if (bit == pending_blocks_.end()) continue;   // already released
            if (--bit->second.event_count > 0) continue;  // other streams pending

            const auto pool_block = pool_blocks_.find(bit->second.base);
            const bool retained_by_pool = pool_block != pool_blocks_.end() &&
                                          !pool_block->second.retiring;
            release_immediate_locked_(bit->second.base);
            if (!retained_by_pool) freed += bit->second.bytes;
            pending_sub_locked_(bit->second.bytes);
            pending_blocks_.erase(bit);
        }
        // Drop stream queues that have emptied, so the outer loop stays
        // proportional to the streams actually in flight rather than to every
        // stream this arena has ever seen.
        if (q.empty()) sit = pending_events_.erase(sit);
        else           ++sit;
    }
    drain_pool_caches_locked_();
    return freed;
}

void Arena::pending_add_locked_(std::size_t bytes) noexcept {
    pending_bytes_ += bytes;
    space_.note_pending_free_bytes(pending_bytes_);
}

void Arena::pending_sub_locked_(std::size_t bytes) noexcept {
    pending_bytes_ -= std::min(pending_bytes_, bytes);
    space_.note_pending_free_bytes(pending_bytes_);
}

std::size_t Arena::pending_free_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return pending_bytes_;
}

std::size_t Arena::fenced_slot_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t total = 0;
    for (const auto& [base, f] : slot_fences_) {
        (void)base;
        total += f.span.bytes;
    }
    return total;
}

// preferred_band_span / owning_band_span are DELETED with the shadow A/B.

std::size_t Arena::poisoned_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return poisoned_bytes_;
}

Span Arena::abandon() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!carved_.load(std::memory_order_acquire) ||
        abandoned_.load(std::memory_order_acquire))
        return {};
    // Events are dropped, never queried, destroyed or pooled: on a poisoned
    // context a query can hang or lie, and the handles die with the context.
    // dead_events_ are dropped like the pool below: abandon() performs no
    // drain, so a waiter may still hold one, and on a poisoned context the
    // handles die with it. (On a healthy arena they are never destroyed --
    // a leak bounded by the number of failed records, i.e. driver distress.)
    dead_events_.clear();
    std::size_t events = event_pool_.size();
    for (const auto& [s, q] : pending_events_) events += q.size();
    for (const auto& [b, f] : slot_fences_) { (void)b; events += f.events.size(); }
    pending_events_.clear();
    pending_blocks_.clear();
    capture_deferred_head_ = 0;
    deferred_ring_retirement_ = false;
    pool_retirement_pending_ = false;
    pool_blocks_.clear();
    // Context-owned resource deleters may issue CUDA calls. Detach their
    // already allocated ownership nodes; dead-context teardown is state-only.
    for (auto& [id, pool] : private_pools_) {
        (void)id;
        pool.resources = nullptr;
    }
    private_pools_.clear();
    execution_pools_.clear();
    region_spans_.clear();
    offered_regions_.clear();
    shadow_spans_.clear();
    quarantined_spans_.clear();
    for (auto& [base, record] : stream_uses_) {
        (void)base;
        record.resources = nullptr;
    }
    stream_uses_.clear();
    filling_keys_.clear();
    filling_bases_.clear();
    slots_.clear();
    rings_.clear();
    band_pins_.clear();
    vacant_bytes_ = 0;
    recompute_slot_bounds_locked_();
    slot_fences_.clear();   // vacate-fence events dropped unqueried, same rule
    event_pool_.clear();
    const std::size_t parked = pending_bytes_ + poisoned_bytes_;
    pending_sub_locked_(pending_bytes_);   // (to nothing: all of it, by value, mirrored like every change)
    poisoned_bytes_ = 0;
    // PROPAGATE (audit CRITICAL): without this the space still answers
    // initialised-and-healthy, and plan_fill/ensure_ring — which only
    // checked carved() — would drive REAL cuMem calls into a dying context.
    // Under the banded design that same gap was inert (Band::alloc was pure
    // arithmetic); under VMM it is driver traffic on a dead device.
    space_.abandon();
    abandoned_.store(true, std::memory_order_release);
    spdlog::error("[fb-alloc] dev={} arena ABANDONED: {} event(s) discarded "
                  "unqueried, {} MiB parked bytes written off; span of {} MiB "
                  "is the owner's to free", device_, events, parked >> 20,
                  span_.bytes >> 20);
    return span_;
}

bool Arena::deallocate(std::uintptr_t base) noexcept {
    if (!carved()) return false;
    // Post-abandon, a late free of ARENA memory has nothing to do — the bytes
    // died with the context. Answer HANDLED so the caller never routes the
    // address to a band or double-frees it via cudaFree. Non-arena addresses
    // keep their normal answer (false → the caller's stock path decides).
    // Ownership is the SPACE's (all VA chunks, the whole va_multiple x budget
    // reservation), not span_ — span_ is only the first window's budget-
    // sized prefix, so the old range test answered "not ours" for ~3/4 of
    // the reservation (round-6 audit). VmmSpace::abandon keeps chunks_.
    if (abandoned_.load(std::memory_order_acquire))
        return space_.owns(base);
    // P6 binding v2: heap-served addresses take the SAME path as band
    // blocks from here — the cross-stream defer decision below parks them
    // behind stream events exactly like everything else, and both the
    // immediate tail and release_immediate_locked_ (the settle path) route
    // heap-first. v1 freed heap-side RIGHT HERE, before the defer check,
    // and the GPU was still reading the bytes the heap re-served: 4 NaN
    // latents and a tripwire inside 7 jobs. The discipline is not optional.
    ReportingLock lk(*this);   // (a region's last sub-span may go here)

    if (abandoned_.load(std::memory_order_relaxed)) return space_.owns(base);
    if (quarantined_locked_(base)) {
        // (E23 step 9: a sub-span of a quarantined region -- whichever the quarantine covers: the one at offset 0,
        //  which has the block's address, always -- is still let go of, so the region ends and reports; its block,
        //  quarantined, is never reused or freed)
        if (free_region_span_locked_(base)) return true;
        shadow_forget_locked_(base, true);   // (a measured placement's block, quarantined: its range fenced)
        // (the run trace still records the free: the block left its user, whatever happens to its span)
        if (const auto block = pool_blocks_.find(base); block != pool_blocks_.end())
            if (const auto pool = private_pools_.find(block->second.pool); pool != private_pools_.end())
                note_run_free_locked_(pool->second, base);
        return true;
    }
    // (E23 step 9: a sub-span of a stage's region, before the pool blocks: the one at offset 0 has the region
    //  block's own address, which only the arena frees)
    if (free_region_span_locked_(base)) return true;
    if (free_pool_block_locked_(base)) return true;

    // SLOT BYTES ARE NEVER RETURNED TO A BAND. This check must come first, and
    // getting it wrong is not a leak -- it is silent memory corruption.
    //
    // A slot's span is carved out of weights_ (or the middle) as ONE band block,
    // so the band owns that address range and the block's base is the slot's
    // base. The slot then bump-allocates tensors inside it, and the FIRST tensor
    // gets exactly that base. Route its free to the band and the band marks the
    // whole slot free -- 4,898 MiB of live UNet handed back to the free list --
    // after which scratch is allocated straight over resident weights. It showed
    // up as `live_peak=16817MiB` on a 9,728 MiB arena and a VAE decoding to NaN,
    // and the render was a flat grey or black frame that still returned HTTP 200.
    //
    // A slot is reclaimed wholesale by begin_fill (cursor reset) or release, so
    // an interior free has nothing to do: report it handled and drop it.
    if (in_slot_region_(base)) {
        for (const auto& sl : slots_) {
            const auto lo = sl.span().base;
            if (base >= lo && base < lo + sl.span().bytes) return true;
        }
    }
    // Ring bytes are reclaimed the same way slot bytes are: wholesale, by the
    // next begin_block resetting that entry's cursor. An individual free inside
    // a ring entry has nothing to do -- and routing it to a band would hand the
    // band a block it never issued.
    for (std::size_t i = 0; i < rings_.size(); ++i) {
        auto& r = rings_[i];
        if (!r.owns(base)) continue;
        r.release_storage();
        if (r.retiring() && r.storage_refs() == 0) (void)retire_ring_locked_(i);
        return true;
    }

    return deallocate_locked_(base);
}

bool Arena::deallocate_locked_(std::uintptr_t base) noexcept try {
    if (abandoned_.load(std::memory_order_relaxed) || quarantined_locked_(base)) return true;
    const auto record = stream_uses_.find(base);
    if (record != stream_uses_.end() && record->second.capture_deferred) return true;
    // ALREADY ON ITS WAY OUT (r-ws ACC-5): a second deallocate of a base
    // parked behind stream events used to fall through to the immediate
    // path and release a span whose DMA had not retired — and once the VA
    // was re-served, a late logical_release would debit the NEW occupant.
    // Handled means handled.
    if (pending_blocks_.count(base) > 0) return true;

    VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) {
        if (record == stream_uses_.end()) return true; // No issued ordinary allocation.
        record->second.capture_deferred = true;
        record->second.next_deferred = capture_deferred_head_;
        capture_deferred_head_ = base;
        pending_add_locked_(space_.live_bytes_at(base));
        logical_release_locked_(base);
        return true;
    }

    // DEFER if another stream has touched these bytes. The CPU being done with
    // a block says nothing about the copy stream that is still reading it.
    if (auto it = stream_uses_.find(base); it != stream_uses_.end()) {
        std::vector<cudaStream_t> streams = std::move(it->second.streams);
        if (streams.empty()) {
            release_immediate_locked_(base);
            return true;
        }

        // The stored extent, from the space — never the caller's idea of it.
        const std::size_t bytes = space_.live_bytes_at(base);

        // ONE EVENT PER STREAM, APPENDED TO THAT STREAM'S FIFO.
        //
        // The block is released when every stream that touched it has passed
        // its event, tracked as a count rather than a list to scan. Each queue
        // is in stream order, so the drain can stop at its first unready front
        // instead of examining everything.
        int outstanding = 0;
        // Record on the OWNING device. cudaEventRecord requires the current
        // device to match the stream's, and free runs on whatever thread let go
        // of the tensor -- which on a multi-GPU process is regularly the wrong
        // one. That mismatch is precisely why the free path cannot consult the
        // current device for anything.
        vmm::DeviceContextGuard context(device_);
        bool failed = !context;
        for (cudaStream_t s : streams) {
            if (failed) break;
            cudaEvent_t e = take_event_locked_();
            if (e == nullptr) { failed = true; break; }
            if (cudaEventRecord(e, s) != cudaSuccess) {
                cudaGetLastError();
                // DESTROY, never pool — the same poison-pill rule as
                // record_vacate_events_locked_: a wrong-context event (the
                // cudaSetDevice above failed) pooled here sits at the LIFO
                // back and fails every later record on this device, which
                // for THIS path silently turns every deferred free into an
                // immediate one (outstanding==0 → release_immediate) — the
                // stream fence the torn-weights class is held shut by.
                dead_events_.push_back(e);   // recycled handle may be under a waiter's poll: retire (see dead_events_)
                cudaGetLastError();
                failed = true;
                break;
            }
            pending_events_[s].emplace_back(e, base);
            ++outstanding;
        }
        if (failed) {
            quarantine_locked_(Span{base, bytes});
            spdlog::error("[fb-alloc] dev={} span {:#x} quarantined: "
                          "a required retirement fence could not be recorded",
                          device_, base);
            return true;
        }
        if (outstanding == 0) {            // nothing to wait on after all
            release_immediate_locked_(base);
            return true;
        }
        // The free is ISSUED here even though the bytes settle later: the
        // logical lane counter drops now, so the stage watermark measures
        // concurrent demand rather than turnover (the physical counter
        // drops at release_immediate, when the events retire).
        logical_release_locked_(base);
        pending_blocks_[base] = PendingBlock{base, bytes, outstanding};
        pending_add_locked_(bytes);
        ++sstats_.deferred;
        return true;
    }

    ++sstats_.immediate;
    release_immediate_locked_(base);
    return true;
} catch (...) {
    // A partially published event queue has no pending-block identity yet,
    // so sibling successes cannot release this allocation. Its preallocated
    // record can quarantine the complete span without allocating host memory.
    quarantine_locked_(Span{base, space_.live_bytes_at(base)});
    return true;
}

// Stage-boundary lane report (plan 2.3.e). The wholesale Band reset is gone —
// every transient returns to the space through its own free — so what remains
// at a boundary is precisely what UPSTREAM failed to free, which is what the
// >16 MiB residual tripwire in gpu_runner exists to catch. Residual blocks
// are left alone: they may still have cross-stream readers (the v3 lesson),
// and they return to service through their own deallocate/settle like any
// other block. The peak resets here so the next stage measures its own.
void Arena::publish_stage_output(std::uintptr_t storage_base) noexcept {
    std::lock_guard lock(mu_);
    // (E23 step 9: a stage's output in its region is a sub-span: published there; the region block's own record,
    //  which a sub-span at offset 0 shares the address of, is the region's capacity)
    if (const auto span = region_spans_.find(storage_base); span != region_spans_.end()) {
        span->second.published = true;
        return;
    }
    if (auto live = lane_live_.find(storage_base); live != lane_live_.end())
        live->second.published = true;
}

DrainReport Arena::drain_lane(std::uint32_t lane) noexcept {
    if (!carved()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    if (lane >= kMaxLanes) return {};
    DrainReport r;
    // (E23 step 9: each region block's live sub-spans, by the block's address)
    std::unordered_map<std::uintptr_t, DrainReport> region_holds;
    bool holds_known = true;
    try {
        for (const auto& [address, span] : region_spans_) {
            (void)address;
            auto& held = region_holds[span.region->span.base];
            if (span.published) {
                held.published_bytes += span.bytes;
                ++held.published_blocks;
            } else {
                held.residual_bytes += span.bytes;
                ++held.residual_blocks;
            }
        }
    } catch (...) {
        // (an index that cannot be made: every region block is read as any block, a whole residual -- over, never
        //  under)
        region_holds.clear();
        holds_known = false;
    }
    for (const auto& [base, info] : lane_live_) {
        (void)base;
        if (info.lane != lane) continue;
        // A pool owns its backing after the tensor's last handle is released.
        // Cached backing is reusable capacity, not a surviving tensor. Keep
        // physical pool accounting intact and inspect its actual live flag.
        const auto pooled = pool_blocks_.find(base);
        if (pooled != pool_blocks_.end() && !pooled->second.live) continue;
        // (E23 step 9: a stage's region block is the pool's capacity: what it retains is its live sub-spans,
        //  tensors of the stage still held, published or not -- found through the sub-spans, so a region held past
        //  its pool's end is read the same; one with none live is attached capacity, not a residual)
        if (const auto held = region_holds.find(base); held != region_holds.end()) {
            r.published_bytes += held->second.published_bytes;
            r.published_blocks += held->second.published_blocks;
            r.residual_bytes += held->second.residual_bytes;
            r.residual_blocks += held->second.residual_blocks;
            continue;
        }
        if (pooled != pool_blocks_.end()) {
            const auto pool = private_pools_.find(pooled->second.pool);
            if (holds_known && pool != private_pools_.end() && pool->second.region &&
                pool->second.region->span.base == base)
                continue;
        }
        // Ordinary freed-but-unsettled blocks are already on their way out.
        if (info.logical_freed) continue;
        // Library scratch is not a residual either — see LaneLive::workspace.
        // cuBLAS holds its workspace for the life of the (handle, stream), so
        // it is present at every boundary by design, not by leak.
        if (info.workspace) continue;
        if (info.published) {
            r.published_bytes += info.bytes;
            ++r.published_blocks;
            continue;
        }
        r.residual_bytes += info.bytes;
        r.residual_blocks += 1;
    }
    r.peak_bytes = lane_peak_[lane];
    r.heap_reset = (r.residual_blocks == 0);
    lane_peak_[lane] = lane_logical_bytes_[lane];
    return r;
}

std::size_t Arena::weights_live() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t n = 0;
    for (const auto& sl : slots_) if (sl.occupied()) n += sl.used();
    for (const auto& r : rings_) n += r.capacity();
    return n;
}

std::size_t Arena::free_middle() const noexcept {
    if (!carved()) return 0;
    // Debug-log use only (section 4): the budget minus committed-live.
    return space_.stats().available_bytes();
}

std::size_t Arena::admissible_from(const VmmSpace::Stats& st) const noexcept {
    return carved() ? st.available_bytes() : 0;
}

std::size_t Arena::admissible_bytes() const noexcept {
    return carved() ? space_.stats().available_bytes() : 0;
}

std::size_t Arena::admissible_after_fences() const noexcept {
    return carved() ? space_.stats().available_after_fences() : 0;
}

std::size_t Arena::max_contiguous_bytes() const noexcept {
    if (!carved()) return 0;
    // min(largest free VA run, servable physical) — NEVER the raw VA run
    // (section 4). The tile choosers and batch sizers keep their contract:
    // this is the biggest single buffer a request can actually be given.
    //
    // THE WORKSPACE BAND, because that is the band every caller of this
    // function will actually allocate from. Each one is sizing a TRANSIENT
    // buffer — pick_vae_tile_decode and pick_vae_tile_encode in
    // anima_pipeline.cpp and sdxl_helpers.cpp are the whole consumer list,
    // through Gpu::arena_max_contiguous. Answering with the better of the two
    // bands' runs (which is what the census term va_largest_free reports)
    // would hand a tile sizer a contiguous run that lives in durable territory
    // and that its allocation structurally cannot be given.
    return space_.servable_now(VmmSpace::Band::workspace);
}

std::size_t Arena::max_contiguous_bytes(Lifetime lt) const noexcept {
    if (!carved()) return 0;
    return space_.servable_now(band_for(lt));
}

std::size_t Arena::max_admissible_bytes() const noexcept {
    if (!carved()) return 0;
    // NOT band-scoped — the ceiling is a fungible-byte question against the
    // one shared physical budget (admissible_bytes() carries the argument;
    // contiguity, the one non-fungible term, lives in max_contiguous_bytes).
    std::lock_guard<std::mutex> lk(mu_);
    // The CEILING — "could this card ever run the job, once idle" — so it
    // subtracts POLICY pins only. Stage pins are transient waits, not
    // infeasibility (the two-lane 1536² regression this comment block used
    // to carry in full; the reasoning is unchanged under VMM).
    // ... and what a standing reservation holds beside its pinned residents
    // (set_standing_reservation): no idleness returns that either.
    std::size_t immovable = standing_reservation_.load(std::memory_order_acquire);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.policy_pins() > 0) immovable += sl.capacity();
    const auto budget = space_.budget();
    const auto cap = budget;
    const auto external = space_.external_bytes() + space_.failed_release_bytes();
    const auto available = cap - std::min(cap, external);
    return available > immovable ? available - immovable : 0;
}

VmmSpace::ExecutionCapacity Arena::execution_capacity() const {
    if (!carved() || failed_completion()) return {};
    return space_.execution_capacity();
}

Arena::Feasibility Arena::can_fit(std::size_t bytes) const {
    Feasibility f;
    if (!carved()) return f;
    {
        std::lock_guard<std::mutex> lk(mu_);
        f.capacity = span_.bytes;
        for (const auto& sl : slots_) {
            if (sl.pins() > 0) f.immovable_bytes += sl.capacity();
            // Skip slots the CEILING already excluded (occupied + policy-
            // pinned): a slot holding BOTH pin kinds (bgremover/upscaler
            // mid-run: pins=2, policy_pins=1) was subtracted twice from
            // structural = ceiling − stage_pinned, and under R2 that
            // under-report torches a card that actually had room
            // (verification chief's C6-residual spot-check).
            if (sl.pins() > sl.policy_pins()
                && !(sl.occupied() && sl.policy_pins() > 0))
                f.stage_pinned_bytes += sl.capacity();
        }
    }
    f.available_now = admissible_bytes();
    f.ceiling       = max_admissible_bytes();
    f.fits_now      = bytes <= f.available_now;
    f.fits_ever     = bytes <= f.ceiling;
    return f;
}

std::size_t Arena::scratch_capacity() const noexcept {
    if (!carved()) return 0;
    // The stable per-card budget B (section 4). No separate activation
    // region exists; module_load's resident-or-stream test is re-based to
    // activation <= 70% of (B - its own weight bytes) in Phase 4.
    return span_.bytes;
}

std::size_t Arena::headroom_bytes() const noexcept {
    if (!carved()) return 0;
    return space_.stats().available_bytes();
}

std::vector<Arena::SlotInfo> Arena::slot_inventory() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SlotInfo> out;
    out.reserve(slots_.size());
    for (const auto& sl : slots_) {
        SlotInfo si;
        si.tenant      = sl.tenant();
        si.base        = sl.span().base;
        si.capacity    = sl.capacity();
        si.used        = sl.used();
        si.pins        = sl.pins();
        si.generation  = sl.generation();
        si.middle_band = sl.home() == WeightSlot::Home::Middle;
        out.push_back(std::move(si));
    }
    return out;
}

std::string Arena::occupancy() const {
    const VmmSpace::Stats st = space_.stats();
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream os;
    os << "space[" << (st.va_live >> 20) << "/" << (st.budget >> 20)
       << "MiB live, committed " << (st.committed >> 20)
       << "MiB (idle " << (st.committed_idle >> 20)
       << "MiB), pool " << (st.pool_held >> 20)
       << "MiB, va_largest_free " << (st.va_largest_free >> 20)
       << "MiB, drv_calls " << st.driver_va_calls
       << (st.va_alarm ? ", VA-ALARM" : "") << "]";
    std::size_t slot_bytes = 0, slot_pinned = 0;
    for (const auto& sl : slots_) {
        slot_bytes += sl.capacity();
        if (sl.pins() > 0) slot_pinned += sl.capacity();
    }
    os << " slots=" << slots_.size() << " (" << (slot_bytes >> 20) << "MiB, "
       << (slot_pinned >> 20) << "MiB pinned)";
    if (!rings_.empty()) {
        std::size_t rb = 0;
        for (const auto& r : rings_) rb += r.capacity();
        os << " rings=" << rings_.size() << " (" << (rb >> 20) << "MiB)";
    }
    // Deferred frees are free in INTENT and not yet reusable. Omitted, they
    // read as a leak.
    if (pending_bytes_ > 0 || !pending_blocks_.empty())
        os << " pending-free=" << (pending_bytes_ >> 20) << "MiB in "
           << pending_blocks_.size() << " block(s)";
    if (poisoned_bytes_ > 0 || st.quarantined > 0)
        os << " POISONED=" << ((poisoned_bytes_ + st.quarantined) >> 20) << "MiB";
    // NAME the pinned occupants. "6,460 MiB pinned" says a reclaim found
    // nothing to take; only the names say whether that was correct.
    for (const auto& sl : slots_)
        if (sl.pins() > 0)
            os << " PIN{" << sl.tenant() << " x" << sl.pins()
               << (sl.policy_pins() > 0 ? " policy" : "") << "}";
    return os.str();
}

std::string Arena::describe() const {
    const VmmSpace::Stats st = space_.stats();
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream os;
    os << "dev=" << device_ << " base=0x" << std::hex << span_.base << std::dec
       << " budget=" << (span_.bytes >> 20) << "MiB"
       << " va=" << (st.va_reserved >> 20) << "MiB"
       << " committed=" << (st.committed >> 20) << "MiB"
       << " slots=" << slots_.size()
       << " rings=" << rings_.size();
    return os.str();
}

}  // namespace fb
