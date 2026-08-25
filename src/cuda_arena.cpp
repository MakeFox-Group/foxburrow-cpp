// cuda_arena.cpp — lifetimes, address routing, and the shadow-mode tracer.

#include "foxburrow/cuda_arena.hpp"

#include "foxburrow/stage_profiler.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace fb {

// >=1 GiB transients form the size class the elastic big region serves
// (and the class Band::place's low-side preference segregates).
constexpr std::size_t kBigTransientClass = std::size_t(1) << 30;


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

// FREE BYTES IN A BAND, SATURATING.
//
// `capacity() - live()` is a size_t subtraction, and every caller of it here
// feeds an admission gate. The moment live exceeds capacity by a single byte it
// wraps to ~1.8e19, and a wrapped value does not read as an error downstream --
// it reads as "this card has infinite room". The gate then admits everything
// and the failure surfaces as an OOM somewhere else entirely, with nothing
// pointing back here. Seen in the wild as `available=17592186044416 MiB` in an
// ensure_vram line logged moments before a device_free=60 MiB OOM.
//
// So saturate. And because live > capacity is itself a bookkeeping bug rather
// than a normal state, say so -- once per band, so a persistent drift cannot
// drown the log.
std::size_t band_free(std::size_t capacity, std::size_t live,
                      const char* what, int dev) noexcept {
    if (live <= capacity) return capacity - live;
    static std::atomic<std::uint32_t> moaned{0};
    if (moaned.fetch_add(1, std::memory_order_relaxed) < 8)
        spdlog::error("[fb-alloc] dev={} band '{}' accounting is INVERTED: live "
                      "{} MiB > capacity {} MiB. Reporting 0 free rather than "
                      "the {:.3g} that the subtraction would have wrapped to.",
                      dev, what, live >> 20, capacity >> 20,
                      static_cast<double>(capacity - live));
    return 0;
}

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
    for (int i = 0; i < n && count_ < kMaxDevices; ++i) {
        Arena* a = arenas[i];
        if (a == nullptr || !a->carved()) continue;
        entries_[count_++] = Entry{a->span().base, a->span().end(), a};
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
            LaneTrace& L = s.t.lane[it->second.lane];
            L.live_bytes -= std::min(L.live_bytes, it->second.bytes);
            ++L.frees;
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

int Band::bucket_of(std::size_t bytes) noexcept {
    // 4 KiB, 32 KiB, 256 KiB, 2 MiB, 16 MiB, 128 MiB, 1 GiB, everything else.
    if (bytes <=        4096ULL) return 0;
    if (bytes <=       32768ULL) return 1;
    if (bytes <=      262144ULL) return 2;
    if (bytes <=     2097152ULL) return 3;
    if (bytes <=    16777216ULL) return 4;
    if (bytes <=   134217728ULL) return 5;
    if (bytes <=  1073741824ULL) return 6;
    return 7;
}

std::string Band::free_census(std::size_t max_holes) const {
    std::map<std::size_t, std::size_t> live_by_mib;   // MiB -> count
    std::vector<std::size_t>           holes;
    for (const auto& b : blocks_) {
        if (b.bytes == 0) continue;                   // tombstone
        if (b.freed) holes.push_back(b.bytes);
        else         ++live_by_mib[b.bytes >> 20];
    }
    std::sort(holes.begin(), holes.end(), std::greater<std::size_t>());
    // WHERE the live bytes sit, not just how big they are. The size-bucketed
    // list below cannot distinguish "the small churn packed against the low
    // frontier" from "the small churn scattered evenly through the band", and
    // those are exactly the two states the low/high segregation is meant to
    // tell apart — so the first read of this census could not score its own
    // fix. Eight equal slices of the span, live MiB in each.
    std::array<std::size_t, 8> slice{};
    if (span_.bytes != 0) {
        for (const auto& b : blocks_) {
            if (b.bytes == 0 || b.freed) continue;
            const auto rel = b.base > span_.base ? b.base - span_.base : 0;
            auto idx = static_cast<std::size_t>((rel * 8) / span_.bytes);
            if (idx > 7) idx = 7;
            slice[idx] += b.bytes;
        }
    }
    std::ostringstream os;
    os << "byloc";
    for (const auto s : slice) os << ' ' << (s >> 20);
    os << "MiB | live";
    std::size_t shown = 0;
    for (auto it = live_by_mib.rbegin();
         it != live_by_mib.rend() && shown < 6; ++it, ++shown)
        os << ' ' << it->second << "x" << it->first << "MiB";
    if (live_by_mib.size() > shown) os << " +" << (live_by_mib.size() - shown) << " sizes";
    os << " | holes";
    for (std::size_t i = 0; i < holes.size() && i < max_holes; ++i)
        os << ' ' << (holes[i] >> 20) << "MiB";
    if (holes.size() > max_holes) os << " +" << (holes.size() - max_holes) << " more";
    return os.str();
}

std::size_t Band::largest_free_block() const noexcept {
    if (span_.bytes == 0) return 0;
    // The virgin frontier is one contiguous run by construction, and it is
    // usually the biggest thing available -- until it is exhausted, which is
    // exactly when this question starts mattering (virgin 0MiB on a band with
    // gigabytes "free" is the fragmented state).
    std::size_t best = bump_hi_ - bump_lo_;
    // Then the free list. Walked directly rather than through the buckets: a
    // bucket says "at least this size class", and the caller needs a real
    // maximum, not a lower bound.
    for (const auto& b : blocks_)
        if (b.freed && b.bytes > best) best = b.bytes;
    return best;
}

std::size_t Band::smallest_fitting_free(std::size_t want) const noexcept {
    // BEST FIT among the freed blocks only -- the virgin run is deliberately
    // excluded. The caller is asking "is there a HOLE this would fit in", and a
    // hole is what carving can consume without shortening the virgin frontier
    // that the biggest layout still needs.
    if (span_.bytes == 0 || want == 0) return 0;
    std::size_t best = 0;
    for (const auto& b : blocks_)
        if (b.freed && b.bytes >= want && (best == 0 || b.bytes < best))
            best = b.bytes;
    return best;
}

void Band::free_atoms(
    std::vector<std::pair<std::uintptr_t, std::size_t>>& out) const {
    if (span_.bytes == 0) return;
    // by_addr_ is address-sorted, so runs come out ordered without a sort.
    // No coalescing here: the window scan downstream treats touching atoms as
    // contiguous, so pre-merging would only duplicate that logic.
    for (const auto& [base, idx] : by_addr_) {
        const auto& b = blocks_[static_cast<std::size_t>(idx)];
        if (b.bytes == 0 || !b.freed) continue;   // tombstone / live
        out.emplace_back(base, b.bytes);
    }
    // The virgin frontier is free space too, and it sits above every block by
    // construction, so appending keeps the address order.
    if (bump_hi_ > bump_lo_)
        out.emplace_back(span_.base + bump_lo_, bump_hi_ - bump_lo_);
}

std::size_t Band::free_adjacent(std::uintptr_t base,
                                std::size_t bytes) const noexcept {
    if (span_.bytes == 0 || bytes == 0) return 0;
    std::size_t adj = 0;
    const std::uintptr_t end = base + bytes;
    for (const auto& [b_base, idx] : by_addr_) {
        const auto& blk = blocks_[static_cast<std::size_t>(idx)];
        if (!blk.freed || blk.bytes == 0) continue;
        if (b_base + blk.bytes == base || b_base == end) adj += blk.bytes;
    }
    // THE VIRGIN GAP IS DELIBERATELY NOT COUNTED.
    //
    // It is free space, but it is not FRAGMENTED space -- it is already one
    // contiguous run and merging with it recovers nothing. Counting it also
    // inverts the policy this feeds: a freshly carved slot sits against the
    // frontier, so virgin adjacency correlates with RECENCY, and the victim
    // choice then evicts the newest slot every time. Measured exactly that way
    // -- LRU correctness fell from 11/11 to 2/10, evicting the UNet loaded one
    // step earlier while a slot idle since stamp 25 survived untouched.
    (void)end;
    return adj;
}

void Band::append_map(const char* label, std::vector<std::string>& out) const {
    if (span_.bytes == 0) return;
    const auto fmt = [](std::size_t b) -> std::string {
        char buf[32];
        if (b >= (1ull << 30)) std::snprintf(buf, sizeof buf, "%.2fgb", b / double(1ull << 30));
        else if (b >= (1ull << 20)) std::snprintf(buf, sizeof buf, "%zumb", b >> 20);
        else std::snprintf(buf, sizeof buf, "%zukb", b >> 10);
        return buf;
    };
    // Address-ordered run-coalesce of live vs free blocks (by_addr_ is sorted).
    std::size_t run_bytes = 0, run_chunks = 0;
    bool run_freed = false, have = false;
    const auto flush = [&] {
        if (run_chunks == 0) return;
        std::string line = std::string("  ") + label + (run_freed ? " FREE " : " LIVE ")
                         + fmt(run_bytes);
        if (run_chunks > 1) line += " (" + std::to_string(run_chunks) + " blk)";
        out.push_back(std::move(line));
        run_bytes = 0; run_chunks = 0;
    };
    for (const auto& [base, idx] : by_addr_) {
        const auto& b = blocks_[static_cast<std::size_t>(idx)];
        if (b.bytes == 0) continue;                 // tombstone
        if (have && b.freed != run_freed) flush();
        run_freed = b.freed; run_bytes += b.bytes; ++run_chunks; have = true;
    }
    flush();
    if (bump_hi_ > bump_lo_)
        out.push_back(std::string("  ") + label + " VIRGIN " + fmt(bump_hi_ - bump_lo_));
}

Arena::LayoutView Arena::layout_view() const {
    LayoutView v;
    v.device = device_;
    if (!carved_.load(std::memory_order_acquire)) return v;
    std::lock_guard<std::mutex> lk(mu_);
    v.arena = span_;

    // The SAME two terms admissible_bytes() reports, so the map and the gate
    // can never tell different stories about one card.
    v.admissible   = band_free(middle_.capacity(),  middle_.live(),  "middle",  device_)
                   + band_free(weights_.capacity(), weights_.live(), "weights", device_);
    v.pending_free = pending_bytes_;
    v.poisoned     = poisoned_bytes_;

    const auto add = [&v](const Band& b, std::string name) {
        if (b.capacity() == 0) return;
        BandView bv;
        bv.name         = std::move(name);
        bv.base         = b.span().base;
        bv.capacity     = b.capacity();
        bv.live         = b.live();
        bv.peak         = b.peak();
        bv.virgin       = b.headroom();
        bv.largest_free = b.largest_free_block();
        bv.low_reserve  = b.low_reserve();
        b.append_map(bv.name.c_str(), bv.blocks);
        v.bands.push_back(std::move(bv));
    };
    add(weights_,   "weights");
    add(middle_,    "middle");
    add(workspace_, "workspace");
    add(job_,       "job");
    add(pool_,      "pool");
    for (std::size_t i = 0; i < lanes_.size(); ++i)
        add(lanes_[i], "lane" + std::to_string(i));

    // Reported separately from `admissible` because the DIFFERENCE between them
    // is fragmentation, and that is the number which explains a refusal that
    // free bytes alone makes look impossible.
    v.max_contiguous = std::max(weights_.largest_free_block(),
                                middle_.largest_free_block());

    v.slots.reserve(slots_.size());
    for (const auto& sl : slots_) {
        SlotView sv;
        sv.key      = sl.key();
        sv.base     = sl.span().base;
        sv.capacity = sl.capacity();
        sv.used     = sl.used();
        sv.tenant   = sl.tenant();
        sv.pins     = sl.pins();
        sv.from_weights_band = (sl.home() == WeightSlot::Home::Weights);
        sv.last_use = sl.last_use();
        v.slots.push_back(std::move(sv));
    }
    for (const auto& r : rings_) { ++v.rings; v.ring_bytes += r.span().bytes; }
    return v;
}

std::vector<std::string> Arena::transient_map_lines() const {
    std::lock_guard<std::mutex> lk(mu_);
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
    // The middle band's live/free layout: this is where big transient
    // activations spill and fragment. LIVE runs here ARE the activation blocks.
    middle_.append_map("middle", out);
    // Per-lane HEAP transients (the activation intermediates), aggregated so a
    // stage that mints thousands does not flood the log.
    struct LaneAgg { std::uint64_t count = 0, total = 0, largest = 0; };
    std::map<std::uint32_t, LaneAgg> per_lane;
    for (const auto& [base, info] : lane_heap_live_) {
        (void)base;
        auto& la = per_lane[info.first];
        la.count += 1; la.total += info.second;
        la.largest = std::max<std::uint64_t>(la.largest, info.second);
    }
    for (const auto& [lane, la] : per_lane)
        out.push_back("  lane" + std::to_string(lane) + " heap-transient live="
                      + fmt(la.total) + " (" + std::to_string(la.count) + " blk, largest "
                      + fmt(la.largest) + ")");
    return out;
}

std::optional<Span> Band::alloc(std::size_t bytes, Grow grow) noexcept {
    if (span_.bytes == 0) return std::nullopt;
    const std::size_t need = align_up(bytes);

    // Reuse first. 84.7% of frees are interior, so without this a band would
    // need its whole bump extent rather than its live set.
    for (int b = bucket_of(need); b < kBuckets; ++b) {
        int  prev = -1;
        int  i    = free_head_[b];
        int  best = -1, best_prev = -1;
        std::size_t best_slack = SIZE_MAX;
        while (i >= 0) {
            if (blocks_[static_cast<std::size_t>(i)].bytes >= need) {
                const std::size_t slack =
                    blocks_[static_cast<std::size_t>(i)].bytes - need;
                if (slack < best_slack) { best_slack = slack; best = i; best_prev = prev; }
                if (slack == 0) break;
            }
            prev = i;
            i    = blocks_[static_cast<std::size_t>(i)].next;
        }
        if (best < 0) continue;
        const auto bi  = static_cast<std::size_t>(best);
        if (best_prev < 0) free_head_[b] = blocks_[bi].next;
        else blocks_[static_cast<std::size_t>(best_prev)].next = blocks_[bi].next;
        blocks_[bi].next  = -1;
        blocks_[bi].freed = false;

        // SPLIT the remainder back into the free list. Without this a 1 MiB
        // request that reuses a 128 MiB block consumes all 128 MiB, and with
        // thousands of distinct sizes the band's bump cursor climbs until it is
        // full while most of it is dead slack. Measured before the split: 255k
        // fallbacks to stock and "middle 2 MiB free" on a 1,530 MiB middle.
        const std::size_t have = blocks_[bi].bytes;
        if (have >= need + kAlign * 2) {
            const std::size_t rem_bytes  = have - need;
            const std::uintptr_t rem_base = blocks_[bi].base + need;
            blocks_[bi].bytes = need;
            const int rb = bucket_of(rem_bytes);
            blocks_.push_back(Block{rem_base, rem_bytes, true, free_head_[rb]});
            free_head_[rb] = static_cast<int>(blocks_.size() - 1);
            by_addr_[rem_base] = static_cast<int>(blocks_.size() - 1);
        }
        live_ += blocks_[bi].bytes;
        peak_  = std::max(peak_, live_);
        const Span reused{blocks_[bi].base, blocks_[bi].bytes};
        if (g_arena_verify) verify_no_overlap_(reused);
        return reused;
    }

    // Virgin space, taken from the end this lifetime belongs to. The two
    // frontiers close on each other; when they meet the band is full and the
    // caller falls through to the next band in its ladder.
    if (need > bump_hi_ - bump_lo_) return std::nullopt;
    Span out{};
    if (grow == Grow::Low) {
        out = Span{span_.base + bump_lo_, need};
        bump_lo_ += need;
    } else {
        bump_hi_ -= need;
        out = Span{span_.base + bump_hi_, need};
    }
    blocks_.push_back(Block{out.base, need, false, -1});
    by_addr_[out.base] = static_cast<int>(blocks_.size() - 1);
    live_ += need;
    peak_  = std::max(peak_, live_);
    if (g_arena_verify) verify_no_overlap_(out);
    return out;
}


std::uintptr_t Band::place(std::size_t bytes, bool low) const noexcept {
    if (span_.bytes == 0) return 0;
    const std::size_t need = align_up(bytes);
    // History that still binds this function: an exhaustive best-position scan
    // went quadratic as churn accumulated freed blocks (run200: denoise 237 s
    // with idle GPUs, every allocation walking every chain under the arena
    // lock), and pure bucket-order first-fit fragmented the middle to a 450 MiB
    // largest run inside ten jobs (run202, 65 OOM throws). Bounded best-fit
    // (32 candidates) fixed both and is kept below as the guard path.
    //
    // ADDRESS-ORDERED, TWO-ENDED. Direction is not a bias any more, it is the
    // rule: a LOW alloc takes the LOWEST free space that fits, a HIGH alloc the
    // HIGHEST. Two stacks grow toward each other from the band's ends and the
    // free space stays ONE central run, shrinking as they grow and re-merging
    // as they free. This is what a multi-GiB contiguous ask needs and what
    // best-fit could not give: best-fit put a medium (high-class) block into
    // the smallest fitting hole WHEREVER it was — often a remnant down in the
    // low region — and when that hole's big neighbours freed, the medium block
    // was left as an isolated PIN splitting the run. Measured 2026-08-15 on H3
    // dit_sample: middle 7.3 GiB free in three ~2.1 GiB pieces held apart by a
    // 448 MiB and two 897 MiB pins, largest run 2244 MiB, and the 2393 MiB
    // attention intermediate refused every attempt. Stacked at their own end
    // those three blocks leave a ~6.8 GiB run.
    //
    // A strict partition (a hard address line each side may not cross) was
    // tried first and removed: it hard-refused a 897 MiB ask with 11.67 GiB
    // free on the far side. Address ordering keeps the segregation without the
    // wall — a side's own holes come first, then the virgin centre, and only
    // then the far side's holes, so nothing is ever refused while space exists.
    //
    // SOFT CLASS REGIONS (low_reserve_ != 0, the video card's middle). Address
    // ordering alone still interleaved the classes: within one forward, big
    // and medium blocks are allocated and freed in an arbitrary order, so once
    // the virgin centre is gone a medium block can land in a hole a big block
    // just vacated, and vice versa -- measured as medium pins scattered through
    // the low region again. What actually needs protecting is the >=1 GiB
    // class: H3's per-layer up+gate (2393 MiB), its activation (1196) and the
    // fused qkv (1818) are few, similar-sized, and allocated/freed LIFO, so a
    // region of their own is reused with ZERO fragmentation. low_reserve_ is
    // that region's size, [0, part): big (low) allocs PREFER holes below it,
    // medium/small (high) allocs PREFER holes above it, and either side may
    // spill into the other only as a last resort, at the position that pins
    // least (its top for a spilled medium, its bottom for a spilled big). A
    // preference, never a wall: the strict version of this refused a 897 MiB
    // ask with 11.67 GiB free on the far side.
    //
    // by_addr_ indexes every block, live and freed, so one ordered walk from
    // the relevant end finds the extreme fitting hole. Free() coalesces, so the
    // hole count is ~the number of live runs (tens), not the churn count; the
    // walk is bounded (kAddrScan) purely as a guard against the run-200 shape
    // (every alloc walking thousands of chains under the arena lock) — if it
    // trips, the old bounded best-fit below still serves the ask.
    constexpr int kAddrScan = 512;
    const std::size_t part = low_reserve_;
    // Own-side boundaries. Without regions a side owns everything up to its
    // own frontier; with regions it owns its region AND whatever it has already
    // grown into past the line (a hole just below the big frontier is a big
    // hole, whichever side of `part` it sits on).
    const std::size_t lo_limit = (part > 0) ? std::max(part, bump_lo_) : bump_lo_;
    const std::size_t hi_limit = (part > 0) ? std::min(part, bump_hi_) : bump_hi_;
    if (low) {
        std::uintptr_t beyond = 0;                    // lowest FAR-side hole that fits
        int seen = 0;
        for (auto it = by_addr_.begin(); it != by_addr_.end() && seen < kAddrScan; ++it, ++seen) {
            const auto& blk = blocks_[static_cast<std::size_t>(it->second)];
            if (!blk.freed || blk.bytes < need) continue;
            if (blk.base - span_.base < lo_limit) return blk.base;   // own side: lowest first
            beyond = blk.base;                                          // far side: last resort
            break;
        }
        if (bump_hi_ - bump_lo_ >= need) return span_.base + bump_lo_;  // virgin front
        if (beyond != 0) return beyond;
    } else {
        std::uintptr_t beyond = 0; std::size_t beyond_bytes = 0;      // highest FAR-side hole
        int seen = 0;
        for (auto it = by_addr_.rbegin(); it != by_addr_.rend() && seen < kAddrScan; ++it, ++seen) {
            const auto& blk = blocks_[static_cast<std::size_t>(it->second)];
            if (!blk.freed || blk.bytes < need) continue;
            if (blk.base - span_.base >= hi_limit)                       // own side: highest first,
                return blk.base + ((blk.bytes - need) / kAlign) * kAlign; // placed at the hole's top
            beyond = blk.base; beyond_bytes = blk.bytes;
            break;
        }
        // Virgin tail: own space if it stays above the line (or there is no
        // line); otherwise it is a spill into the big region and a far-side
        // hole at ITS top pins less, so try that first.
        const bool virgin_fits = bump_hi_ - bump_lo_ >= need;
        if (virgin_fits && (part == 0 || bump_hi_ - need >= part))
            return span_.base + bump_hi_ - need;
        if (beyond != 0) return beyond + ((beyond_bytes - need) / kAlign) * kAlign;
        if (virgin_fits) return span_.base + bump_hi_ - need;
    }

    // Guard path only (kAddrScan tripped without a decision): the bounded
    // best-fit that served before address ordering. It cannot refuse anything
    // the walk above would have found; it just may place it less well.
    int         best_i     = -1;
    std::size_t best_slack = SIZE_MAX;
    int         scanned    = 0;
    for (int b = bucket_of(need); b < kBuckets && scanned < 32; ++b)
        for (int i = free_head_[b]; i >= 0 && scanned < 32;
             i = blocks_[static_cast<std::size_t>(i)].next) {
            const auto& blk = blocks_[static_cast<std::size_t>(i)];
            if (blk.bytes < need) continue;
            ++scanned;
            const std::size_t slack = blk.bytes - need;
            if (slack < best_slack) {
                best_slack = slack;
                best_i     = i;
                if (slack == 0) break;
            }
        }
    if (best_i >= 0) {
        const auto& blk = blocks_[static_cast<std::size_t>(best_i)];
        return low ? blk.base
                   : blk.base + ((blk.bytes - need) / kAlign) * kAlign;
    }
    return 0;
}

std::optional<Span> Band::claim_at(std::uintptr_t base,
                                   std::size_t bytes) noexcept {
    if (span_.bytes == 0) return std::nullopt;
    const std::size_t need = align_up(bytes);
    const std::uintptr_t end = base + need;
    if (base < span_.base || end > span_.base + span_.bytes)
        return std::nullopt;

    // Case 1: the range lies inside a FREED region — one freed block, or a
    // RUN of adjacent freed blocks (the led coalesces frees across the
    // band's historical splits; run190 forensics showed hints landing on
    // exactly such runs). Adjacent freed neighbours are absorbed into the
    // containing block first, then the split proceeds as before.
    if (!by_addr_.empty()) {
        auto it = by_addr_.upper_bound(base);
        if (it != by_addr_.begin()) {
            --it;
            const int ci = it->second;
            Block& c = blocks_[static_cast<std::size_t>(ci)];
            if (c.freed && c.base <= base && c.base + c.bytes < end) {
                // Unlink c FIRST, at its ORIGINAL size — growing it while
                // it sits in the old-size bucket would leave a live block
                // on a free list after the success path's unlink walks the
                // new-size bucket and finds nothing.
                {
                    const int bkt = bucket_of(c.bytes);
                    for (int prev = -1, i = free_head_[bkt]; i >= 0;
                         prev = i,
                             i = blocks_[static_cast<std::size_t>(i)].next) {
                        if (i != ci) continue;
                        if (prev < 0) free_head_[bkt] = c.next;
                        else blocks_[static_cast<std::size_t>(prev)].next =
                            c.next;
                        break;
                    }
                    c.next = -1;
                }
                // Absorb forward while adjacent blocks are freed too.
                auto nx = by_addr_.upper_bound(c.base);
                while (c.base + c.bytes < end && nx != by_addr_.end()) {
                    const int ni = nx->second;
                    Block& n = blocks_[static_cast<std::size_t>(ni)];
                    if (!n.freed || n.base != c.base + c.bytes) break;
                    // Unlink n from its bucket list, then merge into c.
                    const int bkt = bucket_of(n.bytes);
                    for (int prev = -1, i = free_head_[bkt]; i >= 0;
                         prev = i,
                             i = blocks_[static_cast<std::size_t>(i)].next) {
                        if (i != ni) continue;
                        if (prev < 0) free_head_[bkt] = n.next;
                        else blocks_[static_cast<std::size_t>(prev)].next =
                            n.next;
                        break;
                    }
                    c.bytes += n.bytes;
                    n.bytes = 0;
                    n.freed = false;   // dead record
                    nx = by_addr_.erase(nx);
                }
                // c also needs re-bucketing: it grew. Unlink+relink happens
                // below only if the claim succeeds; if coverage still falls
                // short we re-file c under its new size now.
                if (c.base + c.bytes < end) {
                    // Could not cover: re-file the grown block and refuse.
                    const int ob = bucket_of(c.bytes);
                    // c may already sit in a smaller bucket's list — unlink
                    // wherever it is, then push under the correct bucket.
                    for (int b = 0; b < kBuckets; ++b) {
                        for (int prev = -1, i = free_head_[b]; i >= 0;
                             prev = i,
                                 i = blocks_[static_cast<std::size_t>(i)]
                                         .next) {
                            if (i != ci) continue;
                            if (prev < 0) free_head_[b] =
                                blocks_[static_cast<std::size_t>(ci)].next;
                            else blocks_[static_cast<std::size_t>(prev)]
                                     .next =
                                blocks_[static_cast<std::size_t>(ci)].next;
                            b = kBuckets;
                            break;
                        }
                    }
                    Block& cc = blocks_[static_cast<std::size_t>(ci)];
                    cc.next = free_head_[ob];
                    free_head_[ob] = ci;
                    return std::nullopt;
                }
            }
            if (c.freed && c.base <= base && c.base + c.bytes >= end) {
                // Unlink from its bucket list.
                const int bkt = bucket_of(c.bytes);
                for (int prev = -1, i = free_head_[bkt]; i >= 0;
                     prev = i, i = blocks_[static_cast<std::size_t>(i)].next) {
                    if (i != ci) continue;
                    if (prev < 0) free_head_[bkt] = c.next;
                    else blocks_[static_cast<std::size_t>(prev)].next = c.next;
                    break;
                }
                c.next = -1;
                const std::uintptr_t c_base  = c.base;
                const std::size_t    c_bytes = c.bytes;
                // The claimed block reuses the record.
                by_addr_.erase(c_base);
                c.base  = base;
                c.bytes = need;
                c.freed = false;
                by_addr_[base] = ci;
                if (base > c_base) {                       // prefix
                    const std::size_t pb = base - c_base;
                    const int rb = bucket_of(pb);
                    blocks_.push_back(Block{c_base, pb, true, free_head_[rb]});
                    free_head_[rb] = static_cast<int>(blocks_.size() - 1);
                    by_addr_[c_base] = static_cast<int>(blocks_.size() - 1);
                }
                if (c_base + c_bytes > end) {              // suffix
                    const std::size_t sb = c_base + c_bytes - end;
                    const int rb = bucket_of(sb);
                    blocks_.push_back(Block{end, sb, true, free_head_[rb]});
                    free_head_[rb] = static_cast<int>(blocks_.size() - 1);
                    by_addr_[end] = static_cast<int>(blocks_.size() - 1);
                }
                live_ += need;
                peak_  = std::max(peak_, live_);
                const Span out{base, need};
                if (g_arena_verify) verify_no_overlap_(out);
                return out;
            }
        }
    }

    // Case 2: the range lies in the virgin gap. Claim it low-side; the
    // skipped virgin prefix is filed as a freed block so nothing is lost.
    const std::uintptr_t v_lo = span_.base + bump_lo_;
    const std::uintptr_t v_hi = span_.base + bump_hi_;
    if (base >= v_lo && end <= v_hi) {
        if (base > v_lo) {
            const std::size_t pb = base - v_lo;
            const int rb = bucket_of(pb);
            blocks_.push_back(Block{v_lo, pb, true, free_head_[rb]});
            free_head_[rb] = static_cast<int>(blocks_.size() - 1);
            by_addr_[v_lo] = static_cast<int>(blocks_.size() - 1);
        }
        bump_lo_ = end - span_.base;
        blocks_.push_back(Block{base, need, false, -1});
        by_addr_[base] = static_cast<int>(blocks_.size() - 1);
        live_ += need;
        peak_  = std::max(peak_, live_);
        const Span out{base, need};
        if (g_arena_verify) verify_no_overlap_(out);
        return out;
    }
    return std::nullopt;
}

// Does `out` intersect any LIVE block other than itself? Address-indexed, so it
// is two map lookups rather than a scan.
//
// This is the invariant an allocator may not break, and the one its own
// accounting cannot see: hand the same bytes to two tensors and every counter
// stays consistent while one tensor's write lands in another's read. Read back
// as bf16 that is NaN, which is the exact shape of the streamed-DiT failure.
void Band::verify_no_overlap_(Span out) const noexcept {
    const std::uintptr_t lo = out.base, hi = out.base + out.bytes;
    auto report = [&](const Block& b) {
        spdlog::error("[fb-arena] OVERLAP in band '{}': handing out [{:#x},{:#x}) "
                      "which intersects LIVE block [{:#x},{:#x}) -- two tensors "
                      "would share these bytes",
                      name_, lo, hi, b.base, b.base + b.bytes);
    };
    auto it = by_addr_.lower_bound(lo);
    if (it != by_addr_.end()) {
        const auto& b = blocks_[static_cast<std::size_t>(it->second)];
        if (b.base != lo && !b.freed && b.bytes > 0 && b.base < hi) { report(b); return; }
    }
    if (it != by_addr_.begin()) {
        --it;
        const auto& b = blocks_[static_cast<std::size_t>(it->second)];
        if (b.base != lo && !b.freed && b.bytes > 0 && b.base + b.bytes > lo) report(b);
    }
}

std::size_t Band::block_bytes(std::uintptr_t base) const noexcept {
    auto it = by_addr_.find(base);
    if (it == by_addr_.end()) return 0;
    const auto idx = static_cast<std::size_t>(it->second);
    return blocks_[idx].freed ? 0 : blocks_[idx].bytes;
}

bool Band::free(std::uintptr_t base) noexcept {
    auto it = by_addr_.find(base);
    if (it == by_addr_.end()) return false;
    const auto idx = static_cast<std::size_t>(it->second);
    if (blocks_[idx].freed) return false;        // double free
    blocks_[idx].freed = true;
    live_ -= std::min(live_, blocks_[idx].bytes);

    // COALESCE with the immediate neighbours. Without this a band that splits
    // is strictly a fragmenter: every reuse carves a smaller piece off and
    // nothing ever puts two pieces back together, so over a long run the band
    // fills with rubble it cannot satisfy a medium request from. Measured
    // before coalescing: 506 allocator OOM throws in one stress run, climbing
    // as the run went on.
    // Coalescing crosses the class line. The strict partition forbade it (a
    // merged straddling block belonged to neither side and both refused it);
    // the SOFT regions in place() want the opposite -- a hole is claimed by the
    // side its START falls on, and a bigger merged run only ever helps the big
    // class find its contiguous ask. Kept as a hook (always true) so the merge
    // sites read the same as when there was a rule here.
    const auto same_side = [](std::uintptr_t, std::uintptr_t) { return true; };
    auto absorb_next = [&](std::size_t i) {
        auto nit = by_addr_.find(blocks_[i].base + blocks_[i].bytes);
        if (nit == by_addr_.end()) return false;
        const auto j = static_cast<std::size_t>(nit->second);
        if (!blocks_[j].freed) return false;
        if (!same_side(blocks_[i].base, blocks_[j].base)) return false;
        blocks_[i].bytes += blocks_[j].bytes;
        by_addr_.erase(nit);
        blocks_[j].bytes = 0;                    // tombstone; dropped at drain
        return true;
    };
    while (absorb_next(idx)) {}
    // Merge backwards too: find the block that ends where this one starts.
    std::size_t surv = idx;
    auto pit = by_addr_.lower_bound(base);
    if (pit != by_addr_.begin()) {
        --pit;
        const auto p = static_cast<std::size_t>(pit->second);
        if (blocks_[p].freed && blocks_[p].base + blocks_[p].bytes == blocks_[idx].base
            && same_side(blocks_[p].base, blocks_[idx].base)) {
            blocks_[p].bytes += blocks_[idx].bytes;
            by_addr_.erase(blocks_[idx].base);
            blocks_[idx].bytes = 0;
            surv = p;
        }
    }
    // FRONTIER RETRACTION: a freed run that touches the virgin gap rejoins it
    // instead of surviving as a hole. Without this the gap only ever shrinks
    // (the bump frontiers move toward each other and never back), so one
    // churny step permanently converts the band's largest contiguous
    // reservoir into a hole population: run269 refused a 3123 MiB ask with
    // ~9 GiB free spread across frontier-adjacent holes, virgin 0.
    // Coalescing above already merged every adjacent freed neighbour, so the
    // block now bordering the retracted frontier is live (or absent) and one
    // absorption per free suffices. `straddle` covers the empty-gap case
    // where a merged run crosses the point the frontiers met at.
    {
        Block&               sv   = blocks_[surv];
        const std::uintptr_t vlo  = span_.base + bump_lo_;
        const std::uintptr_t vhi  = span_.base + bump_hi_;
        const std::uintptr_t send = sv.base + sv.bytes;
        const bool touch_lo = send == vlo;
        const bool touch_hi = sv.base == vhi;
        const bool straddle = sv.base < vlo && send > vhi;
        if (touch_lo || touch_hi || straddle) {
            if (touch_lo || straddle) bump_lo_ = sv.base - span_.base;
            if (touch_hi || straddle) bump_hi_ = send - span_.base;
            by_addr_.erase(sv.base);
            sv.bytes = 0;
        }
    }
    rebuild_index_();
    return true;
}

// Rebuild the bucket free lists from scratch. Coalescing invalidates the
// intrusive links (a merged block changes bucket, and its partner becomes a
// tombstone), and keeping them correct incrementally is where the subtle bugs
// live. Rebuild is O(n) on the free path, which is fine: the hot path is alloc.
void Band::rebuild_index_() noexcept {
    // COMPACT when tombstones dominate. blocks_ only ever grew (tombstones
    // dropped at drain — which the middle never has), and this rebuild runs
    // per FREE at O(blocks_), so the population's growth was a quadratic
    // time bomb: run201 measured denoise at 568 s once claim-split traffic
    // had fed the vector for 2.5 h. Compaction is O(n) here too, but it
    // RESETS n; amortized cost stays constant.
    std::size_t dead = 0;
    for (const auto& b : blocks_)
        if (b.bytes == 0) ++dead;
    if (blocks_.size() > 1024 && dead > blocks_.size() / 2) {
        std::vector<Block> keep;
        keep.reserve(blocks_.size() - dead);
        for (auto& b : blocks_)
            if (b.bytes != 0) keep.push_back(b);
        blocks_.swap(keep);
        by_addr_.clear();
        for (std::size_t i = 0; i < blocks_.size(); ++i)
            by_addr_[blocks_[i].base] = static_cast<int>(i);
    }
    for (int i = 0; i < kBuckets; ++i) free_head_[i] = -1;
    for (std::size_t i = 0; i < blocks_.size(); ++i) {
        if (!blocks_[i].freed || blocks_[i].bytes == 0) continue;
        const int bk = bucket_of(blocks_[i].bytes);
        blocks_[i].next = free_head_[bk];
        free_head_[bk] = static_cast<int>(i);
    }
}


Band::DrainReport Band::drain() noexcept {
    DrainReport r;
    r.peak_bytes = peak_;

    // COMPACT, don't merely reset-if-clean.
    //
    // An all-or-nothing reset looks right and is a slow leak: measured on real
    // traffic, ~195 stage boundaries out of a stress run ended with 2-3 blocks
    // still live totalling under a megabyte. Refusing to reset on those means
    // blocks_ grows for the life of the process, the free-list scan in free()
    // gets steadily longer, and the bump cursor never comes back down -- the
    // band slowly becomes the thing it was built to avoid.
    //
    // Live blocks cannot move (their addresses are baked into tensors), so keep
    // exactly those, drop every dead one, rebuild the free lists, and pull the
    // bump cursor back to the end of the highest survivor. Everything above the
    // last live block is genuinely reclaimed even when the band is not empty.
    std::vector<Block> keep;
    keep.reserve(8);
    std::uintptr_t high = span_.base;
    for (const auto& b : blocks_) {
        if (b.freed || b.bytes == 0) continue;   // tombstones from coalescing
        r.residual_bytes += b.bytes;
        ++r.residual_blocks;
        high = std::max(high, b.base + b.bytes);
        keep.push_back(Block{b.base, b.bytes, false, -1});
    }

    blocks_.swap(keep);
    by_addr_.clear();
    for (int i = 0; i < kBuckets; ++i) free_head_[i] = -1;
    live_ = r.residual_bytes;
    // Virgin space restarts above the highest survivor. Anything BELOW it that
    // is no longer live becomes a free block in the loop just below rather than
    // virgin space -- including any region a high-side allocation had taken.
    // Capacity is not lost either way; it just lives in the free list, which is
    // address-agnostic and coalesces.
    bump_lo_ = high - span_.base;
    bump_hi_ = span_.bytes;

    // Any gap between a survivor and the one below it is free space we still
    // own; hand it back to the free list rather than stranding it.
    std::sort(blocks_.begin(), blocks_.end(),
              [](const Block& x, const Block& y) { return x.base < y.base; });
    std::uintptr_t cursor = span_.base;
    const std::size_t n_live = blocks_.size();
    for (std::size_t i = 0; i < n_live; ++i) {
        if (blocks_[i].base > cursor) {
            const std::size_t gap = blocks_[i].base - cursor;
            const int gb = bucket_of(gap);
            blocks_.push_back(Block{cursor, gap, true, free_head_[gb]});
            free_head_[gb] = static_cast<int>(blocks_.size() - 1);
            by_addr_[cursor] = static_cast<int>(blocks_.size() - 1);
        }
        by_addr_[blocks_[i].base] = static_cast<int>(i);
        cursor = blocks_[i].base + blocks_[i].bytes;
    }

    peak_ = 0;
    return r;
}


// ---------------------------------------------------------------------------
// WeightSlot
// ---------------------------------------------------------------------------

std::optional<Span> WeightSlot::bump(std::size_t bytes) noexcept {
    const std::size_t need = align_up(bytes);
    if (need > span_.bytes - bump_) return std::nullopt;
    Span out{span_.base + bump_, need};
    bump_ += need;
    return out;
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
    ++gen_;
    // The just-loaded bytes are unprotected until the consumer takes its first
    // pin (up in the load caller, a few instructions after end_fill drops
    // filling_keys_). Guard that window: plan_fill will refuse to refill this
    // slot until the pin lands. Cleared by WeightSlot::pin().
    fresh_unpinned_ = true;
    return refill;
}

bool WeightSlot::release() noexcept {
    if (pins_ > 0) return false;
    tenant_.clear();
    bump_ = 0;
    ++gen_;
    return true;
}

// ---------------------------------------------------------------------------
// Arena — weight slots
// ---------------------------------------------------------------------------

std::optional<Arena::FillPlan> Arena::plan_fill(LayoutKey key, std::size_t bytes,
                                                const std::string& tenant) {
    if (!carved()) return std::nullopt;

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

    std::lock_guard<std::mutex> lk(mu_);

    // ONE FILLER PER SLOT AT A TIME.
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
            spdlog::debug("[fb-slot] dev={} key=0x{:x} already being filled by "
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

    if (idx < 0) {
        const std::size_t want = align_up(bytes, kSlotAlign);

        // A SMALL LAYOUT MUST NOT EAT THE RUN A LARGE ONE NEEDS.
        //
        // Carving whenever the band can serve the ask is right for the layout
        // that dominates a card and wrong for the ones that do not: a 236 MiB
        // CLIP-L always fits, so it always carved, and the card accumulated
        // slots for models it could no longer run. Measured on the 5090 after
        // twenty switches -- EIGHTEEN clip_l slots against ONE resident UNet,
        // 17 of them belonging to models whose UNet was long gone, ~4.2 GiB of
        // 236 MiB orphans. Distinct payloads, so not duplication: just tenants
        // nothing can use, holding the space another 3206 MiB UNet wanted.
        //
        // So a slot SMALLER than the largest layout on this card may only carve
        // while doing so leaves a run for that largest layout. Otherwise it
        // reuses the least recently used slot of its own layout, which is the
        // same victim the pressure path would have picked -- just chosen before
        // the space is gone instead of after.
        //
        // Deliberately NOT a fixed cap per layout: the right number of CLIP-Ls
        // is however many fit beside the UNets, and that is a property of the
        // card and the family, not a constant to pick.
        if (lru_base != 0) {
            std::size_t biggest = 0;
            for (const auto& sl2 : slots_) biggest = std::max(biggest, sl2.capacity());
            if (want < biggest) {
                // A HOLE TOO SMALL FOR THE BIGGEST LAYOUT IS FREE TO USE.
                //
                // The first cut of this rule only asked whether the LARGEST run
                // could still seat the biggest layout after carving, so a slot
                // reused its LRU whenever space was tight -- and then nothing
                // ever refilled the holes that evicted slots left behind.
                // Measured on the 5090: two 1326 MiB holes (reaped clip_g
                // slots) stranded between live runs, 3920 MiB free in the
                // weights band with a largest run of 1326, permanently. A
                // 1326 MiB hole cannot hold a 3206 MiB UNet no matter who
                // waits, so spending it on a clip_g costs exactly nothing.
                const std::size_t hole =
                    std::max(weights_.smallest_fitting_free(want),
                             middle_.smallest_fitting_free(want));
                const bool free_hole = hole > 0 && hole < biggest;
                if (!free_hole) {
                    const std::size_t run = std::max(weights_.largest_free_block(),
                                                     middle_.largest_free_block());
                    // Safe to resolve here: no reap has run yet on this path.
                    if (run < want + biggest) idx = slot_index_at_(key, lru_base);
                }
            }
        }
    }

    if (idx < 0) {
        const std::size_t want = align_up(bytes, kSlotAlign);
        // Grow::Low into the middle: weights extend RIGHTWARD from the left
        // edge, so a weight band that is too small for the family simply
        // continues into the middle instead of scattering through it. On this
        // fleet that is the normal case, not the exception -- SDXL's 6,456 MiB
        // of components against a 1,164 MiB weight band.
        auto home = WeightSlot::Home::Weights;
        auto span = weights_.alloc(want);
        if (!span) {
            // Weights band is full for THIS slot -- but before accepting a
            // middle spill, reap the empty slots. On a shared video card the
            // fragmenter is a stale SDXL/anima weights slot left in the band
            // from a non-video window: no tenant wants it, but it splits the
            // contiguous run so an 11.95 GiB DiT can't land and spills into the
            // middle, crowding out its own 9.7 GiB activation (run259: H3
            // dit_sample OOM-bounced on exactly the attempts where the DiT slot
            // went Home::Middle). Reap FIRST so the DiT gets its band whenever
            // the band is merely stale rather than genuinely occupied; only
            // spill to the middle if a LIVE tenant truly holds the room.
            reap_free_slots_locked_();
            span = weights_.alloc(want);
        }
        if (!span) {
            span = middle_.alloc(want, Band::Grow::Low);
            home = WeightSlot::Home::Middle;
        }
        if (!span) {
            // THE CARD IS FULL FOR THIS LAYOUT. Now — and only now — evict.
            // When there is no evictable slot either (every one pinned by a
            // live stage) refuse, exactly as before: the caller falls back to a
            // band allocation, which is slower and correct.
            // RE-RESOLVE AFTER THE REAP — see lru_base above.
            idx = slot_index_at_(key, lru_base);
            if (idx < 0) return std::nullopt;

            // EVICT WHAT ACTUALLY YIELDS A RUN.
            //
            // Reaching here means the carve failed for want of CONTIGUOUS
            // space, which is a different problem from the card being out of
            // bytes — this arena runs at ~6.5% intra-band fragmentation, so the
            // free bytes usually exist and are simply not in one piece. Plain
            // LRU is blind to that: it can evict a slot walled in by live
            // neighbours, leaving another isolated hole and no usable run, and
            // then the next load fails the same way.
            //
            // So among the evictable slots of this layout, prefer the one whose
            // release COALESCES best — its own span plus any free space (or the
            // virgin gap) immediately either side. Ties, and the common case
            // where nothing is adjacent to anything, fall back to last_use, so
            // this changes the victim ONLY when fragmentation is the reason we
            // are evicting at all. Routine same-layout refills never reach this
            // branch and stay pure LRU.
            {
                std::size_t best_yield = 0;
                int         best_idx   = -1;
                std::uint64_t best_stamp = 0;
                for (std::size_t i = 0; i < slots_.size(); ++i) {
                    const WeightSlot& c = slots_[i];
                    if (c.key() != key || !c.occupied() || c.pins() != 0) continue;
                    const Band& home = (c.home() == WeightSlot::Home::Weights)
                                     ? weights_ : middle_;
                    const std::size_t yield =
                        c.capacity() + home.free_adjacent(c.span().base, c.capacity());
                    // Strictly better yield wins; equal yield falls to the
                    // colder slot, which keeps LRU as the tie-break rather than
                    // an afterthought.
                    if (yield > best_yield
                        || (yield == best_yield && best_idx >= 0
                            && c.last_use() < best_stamp)) {
                        best_yield = yield;
                        best_idx   = static_cast<int>(i);
                        best_stamp = c.last_use();
                    }
                }
                // OVERRIDE LRU ONLY WHEN LRU CANNOT DO THE JOB. If the coldest
                // slot already coalesces to enough, take it -- being colder is
                // the better reason when both would work. Deviate only when it
                // genuinely would not yield the ask and another would.
                const WeightSlot& lru = slots_[static_cast<std::size_t>(idx)];
                const Band& lru_home = (lru.home() == WeightSlot::Home::Weights)
                                     ? weights_ : middle_;
                const std::size_t lru_yield =
                    lru.capacity() + lru_home.free_adjacent(lru.span().base,
                                                            lru.capacity());
                if (lru_yield < want && best_idx >= 0 && best_yield >= want)
                    idx = best_idx;
            }
        } else {
            slots_.emplace_back(key, *span, home);
            idx = static_cast<int>(slots_.size()) - 1;
            // Widen the bound the free path tests against. A slot's bytes
            // belong to the SLOT from here on, never to the band they were
            // carved from.
            recompute_slot_bounds_locked_();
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
            // VAE is held by VAECache across stages and shared by every lane on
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
        if (g_slot_pinned_hook == nullptr) return std::nullopt;  // no authority: refuse
        const bool refuse = g_slot_pinned_hook(device_, sl.tenant());
        if (refuse != (sl.pins() > 0))
            spdlog::warn("[derive-ab] dev={} AUTHORITY DISAGREEMENT on '{}': "
                         "ledger={} slot_pins={}",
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
    p.resident   = false;
    p.refill     = sl.occupied();
    if (p.refill) p.must_evict = sl.tenant();
    return p;
}

bool Arena::ensure_ring(LayoutKey key, std::uint32_t depth, std::size_t entry_bytes,
                        const std::string& tenant) {
    if (!carved() || depth == 0 || entry_bytes == 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& r : rings_) {
        if (r.key() != key) continue;
        // Idempotent, but adopt a tenant if this call supplies one and the ring
        // is still anonymous. The ring is claimed lazily on the first block,
        // which can happen before the owner has a name to give.
        if (r.tenant().empty() && !tenant.empty()) r.set_tenant(tenant);
        return true;
    }

    const std::size_t want = align_up(entry_bytes, kSlotAlign) * depth;
    auto span = weights_.alloc(want, Band::Grow::Low);
    if (!span) span = middle_.alloc(want, Band::Grow::Low);
    if (!span) {
        reap_free_slots_locked_();
        span = weights_.alloc(want, Band::Grow::Low);
        if (!span) span = middle_.alloc(want, Band::Grow::Low);
    }
    if (!span) return false;
    rings_.emplace_back(key, *span, depth, align_up(entry_bytes, kSlotAlign));
    rings_.back().set_tenant(tenant);
    spdlog::info("[fb-ring] dev={} key=0x{:x} depth={} entry={} MiB total={} MiB "
                 "tenant={}",
                 device_, key, depth, entry_bytes >> 20, span->bytes >> 20,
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

void Arena::begin_ring_block(LayoutKey key, std::uint64_t block_index) noexcept {
    if (!carved()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& r : rings_)
        if (r.key() == key) {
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
            if (r.filling()) return;
            r.begin_block(block_index);
            t_ring_filling = key;
            return;
        }
}

void Arena::end_ring_block() noexcept {
    if (!carved()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& r : rings_) if (r.key() == t_ring_filling) r.end_block();
    t_ring_filling = 0;
}

std::size_t Arena::release_ring(LayoutKey key) noexcept {
    if (!carved() || key == 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (std::size_t i = 0; i < rings_.size(); ++i) {
        auto& r = rings_[i];
        if (r.key() != key) continue;
        // Mid-write is the one moment it is genuinely unsafe to take even from
        // the owner: the walk that is filling this entry is still running.
        if (r.filling()) return 0;
        const Span sp = r.span();
        if (g_settle_span != nullptr) g_settle_span(device_, sp.base, sp.bytes);
        const bool ok = weights_.owns(sp.base) ? weights_.free(sp.base)
                      : middle_.owns(sp.base)  ? middle_.free(sp.base)
                                               : false;
        if (!ok) return 0;
        rings_.erase(rings_.begin() + static_cast<std::ptrdiff_t>(i));
        spdlog::info("[fb-ring] dev={} key=0x{:x} released {} MiB (owner gone)",
                     device_, key, sp.bytes >> 20);
        return sp.bytes;
    }
    return 0;
}

std::size_t Arena::release_unused_rings() noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t freed = 0, w = 0;
    for (std::size_t i = 0; i < rings_.size(); ++i) {
        auto& r = rings_[i];
        // r.filling() ONLY. "Is some thread inside this ring's bracket" is
        // per-RING state and lives on the ring; the current key is per-THREAD
        // and would answer for the wrong thread here -- this runs from whoever
        // needs room, which is rarely the thread that is streaming.
        if (r.filling()) {
            if (w != i) rings_[w] = std::move(rings_[i]);
            ++w;
            continue;
        }
        const Span sp = r.span();
        if (g_settle_span != nullptr) g_settle_span(device_, sp.base, sp.bytes);
        // A ring is carved from weights_ or the middle, same as a slot, so try
        // both rather than record a home: a wrong guess here would strand the
        // span for the life of the process.
        const bool ok = weights_.owns(sp.base) ? weights_.free(sp.base)
                      : middle_.owns(sp.base)  ? middle_.free(sp.base)
                                               : false;
        if (!ok) { if (w != i) rings_[w] = std::move(rings_[i]); ++w; continue; }
        freed += sp.bytes;
    }
    rings_.resize(w);
    if (freed > 0)
        spdlog::info("[fb-ring] dev={} released {} MiB of unused ring span",
                     device_, freed >> 20);
    return freed;
}

bool Arena::ring_filling() const noexcept {
    // No lock: this is THIS thread's own bracket state. Taking mu_ here would
    // also deadlock the allocate path, which asks while already holding it.
    return carved() && t_ring_filling != 0;
}

std::size_t Arena::ring_bytes_for(LayoutKey key) const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& r : rings_) if (r.key() == key) return r.capacity();
    return 0;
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

void Arena::commit_fill(const FillPlan& plan, const std::string& tenant) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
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
    if (idx < 0) return;
    auto& sl = slots_[static_cast<std::size_t>(idx)];
    (void)sl.begin_fill(tenant);
    sl.touch(++slot_clock_);        // a fill is a use — seeds the LRU order
    t_filling_key  = plan.key;
    t_filling_base = plan.base;
    ++filling_keys_[plan.key];
}

void Arena::end_fill() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (t_filling_key != 0) {
        auto it = filling_keys_.find(t_filling_key);
        if (it != filling_keys_.end() && --it->second == 0) filling_keys_.erase(it);
    }
    t_filling_key  = 0;
    t_filling_base = 0;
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

std::size_t Arena::reap_free_slots_locked_() noexcept {
    std::size_t freed = 0;
    std::size_t w = 0;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        auto& sl = slots_[i];
        // Keep anything a tenant still occupies, anything a live stage has
        // pinned, and the slot currently being filled -- that one has no tenant
        // recorded yet at the moment its first tensor is allocated.
        // filling_keys_ (SHARED), not the thread-local: this runs on whichever
        // thread needs room, and "is ANY lane mid-fill on this slot" is the
        // question. Asking our own key would happily reap a slot another lane
        // is writing into.
        const bool keep = sl.occupied() || sl.pins() > 0
                       || filling_keys_.count(sl.key()) > 0;
        if (keep) {
            if (w != i) slots_[w] = std::move(slots_[i]);
            ++w;
            continue;
        }
        const Span sp = sl.span();
        if (g_settle_span != nullptr) g_settle_span(device_, sp.base, sp.bytes);
        // The span dies wholesale — tell the tracer, or its live map keeps a
        // ghost UNet per evicted slot and the OOM inventory reports phantom
        // unnamed weights.
        Tracer::instance().on_free_range(device_, sp.base, sp.end());
        // Back to the band it came from, which is why the slot records its home.
        const bool ok = (sl.home() == WeightSlot::Home::Weights)
                            ? weights_.free(sp.base)
                            : middle_.free(sp.base);
        if (!ok) {
            // The band no longer recognises this block. Dropping the slot anyway
            // would lose the region for the process's life, so keep the slot --
            // it is still a usable slot, just not reclaimable.
            if (w != i) slots_[w] = std::move(slots_[i]);
            ++w;
            continue;
        }
        freed += sp.bytes;
    }
    slots_.resize(w);
    if (freed > 0) recompute_slot_bounds_locked_();
    return freed;
}

std::size_t Arena::reap_free_slots() noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return reap_free_slots_locked_();
}

bool Arena::big_region_begin(std::size_t bytes) noexcept {
    if (!carved() || bytes == 0) return false;
    std::unique_lock<std::mutex> lk(mu_);
    if (big_region_.bytes != 0) return false;   // one region at a time
    // Clamp to what the middle can spare: the medium/small churn still needs
    // its share (measured ~40% peak at 44k tokens), and a region the middle
    // cannot place is served best by not existing.
    // Leave a MEDIUM RESERVE in the middle. The 95% cap this replaces bet
    // the whole medium class on weights-band spare -- true for nvfp4
    // (~8 GiB spare) and fatally false for w4a8, which keeps ~11 GiB live
    // in weights (dequant buffers + rings): run276 died on a 582 MiB medium
    // with 277 MiB of middle remainder and weights virgin 0.
    const std::size_t midspan = middle_.span().bytes;
    // A SHARE HELD BACK FOR THE MEDIUM CHURN, and it stays.
    //
    // Removing it (and letting the region serve every size class) was tried, to
    // stop sub-big asks starving beside a region that held the band. It made
    // the 12 GiB card CRASH: `c10::AcceleratorError: an illegal memory access
    // was encountered` out of a stream synchronize during h3_dit_sample, twice,
    // taking the daemon down and 217 of 278 jobs with it. With the region
    // holding the whole middle and the weights band sized to the streaming
    // window, there is no slack anywhere and the bump heap's recycling is being
    // asked for something it does not survive under that pressure.
    //
    // The starvation it was meant to fix is real but is the smaller problem;
    // whatever is wrong under full-band pressure has to be understood before
    // the reserve comes out.
    const std::size_t med_rsv = std::min(midspan / 2, std::size_t(2816) << 20);
    const std::size_t cap     = midspan - med_rsv;
    // TAKE THE WHOLE BAND, not just the caller's estimate.
    //
    // `bytes` is the job's predicted activation, and sizing the claim to it
    // leaves the remainder of the middle outside the region -- where it is
    // fragmented by the same churn the region exists to contain. Measured on
    // the 5070: a 5383 MiB claim out of a 7494 MiB middle, then an 1811 MiB ask
    // refused because the 2111 MiB left over had a 176 MiB largest hole.
    //
    // Taking everything is only correct because the region is no longer a
    // big-only allocator: it serves any size the bands refuse and recycles its
    // holes as their stream events retire, so a job's whole transient
    // population can live in it. `cap` is the band, and place() below still
    // decides what can actually be claimed.
    std::size_t want = std::min(align_up(bytes), cap);
    if (want < kBigTransientClass) return false;
    // Settle anything parked, then take the region from whichever band can
    // host the bigger one. In STREAMED-DiT mode the weights band is ~virgin at
    // open time (only the streamed resident remainder lives there), and taking
    // the region from it leaves the WHOLE middle for the medium churn and any
    // big spill -- measured at 40k tokens the bigs peak ~13.9 GiB, more than
    // any middle-only region can hold alongside the mediums.
    if (!pending_blocks_.empty()) (void)drain_pending_locked_(/*block=*/false);
    Band* home = nullptr;
    std::uintptr_t off = 0;
    // Size against what each band can ACTUALLY give. The halving ladder this
    // replaces stepped from a 17 GiB ask straight past the ~10.5 GiB run the
    // streamed-mode weights band held (17 -> 8.6), and an undersized region
    // exhausts mid-step -- the spilled bigs then fragment the bands exactly
    // as if there were no region. Measure each band's largest free run under
    // the lock we already hold, take the bigger offer (weights preferred on
    // ties: streamed mode leaves it near-virgin, and the whole middle then
    // serves the medium churn).
    {
        const std::size_t w_run = weights_.largest_free_block();
        const std::size_t m_run = middle_.largest_free_block();
        // Capped at the caller's estimate. Taking the band's whole free run
        // instead was tried and reverted with the medium reserve above -- see
        // that comment for the crash it caused.
        const std::size_t w_try =
            std::min(align_up(bytes), (w_run / kAlign) * kAlign);
        const std::size_t m_try =
            std::min({align_up(bytes), (m_run / kAlign) * kAlign, cap});
        const bool w_first = w_try >= m_try;
        if (w_first && w_try >= kBigTransientClass) {
            if (auto o = weights_.place(w_try, /*low=*/false)) {
                home = &weights_; off = o; want = w_try;
            }
        }
        if (home == nullptr && m_try >= kBigTransientClass) {
            if (auto o = middle_.place(m_try, /*low=*/true)) {
                home = &middle_; off = o; want = m_try;
            }
        }
        if (home == nullptr && !w_first && w_try >= kBigTransientClass) {
            if (auto o = weights_.place(w_try, /*low=*/false)) {
                home = &weights_; off = o; want = w_try;
            }
        }
    }
    // Halving backstop only if the measured placements all refused.
    for (std::size_t attempt_want = std::min(align_up(bytes),
                                             std::max(middle_.span().bytes,
                                                      weights_.span().bytes));
         home == nullptr && attempt_want >= kBigTransientClass;
         attempt_want = align_up(attempt_want / 2)) {
        if (auto o = weights_.place(attempt_want, /*low=*/false)) {
            home = &weights_; off = o; want = attempt_want; break;
        }
        if (auto o = middle_.place(attempt_want, /*low=*/true)) {
            home = &middle_; off = o; want = attempt_want; break;
        }
    }
    if (home == nullptr) return false;
    auto sp = home->claim_at(off, want);
    if (!sp) return false;
    big_region_band_ = home;
    big_region_ = *sp;
    big_region_lane_ = current_lane();
    big_region_closing_ = false;
    big_heap_.reset_region(sp->bytes);
    big_heap_live_.clear();
    spdlog::info("[big-region] dev={} open {} MiB in '{}' -- big transients "
                 "bump-allocate here for this job",
                 device_, sp->bytes >> 20, home->name());
    return true;
}

void Arena::big_region_end() noexcept {
    if (!carved()) return;
    std::unique_lock<std::mutex> lk(mu_);
    if (big_region_.bytes == 0) return;
    if (!pending_blocks_.empty()) (void)drain_pending_locked_(/*block=*/false);
    if (big_heap_live_.empty()) {
        (void)(big_region_band_ ? big_region_band_ : &middle_)->free(big_region_.base);
        spdlog::info("[big-region] dev={} closed, {} MiB returned to the middle",
                     device_, big_region_.bytes >> 20);
        big_region_ = Span{};
        big_region_lane_ = ~0u;
        big_region_closing_ = false;
        big_heap_.reset_region(0);
        return;
    }
    // Inner blocks still waiting on stream events: close the door to new
    // allocs and let the last settle return the backing block (see
    // release_immediate_locked_).
    big_region_closing_ = true;
    spdlog::info("[big-region] dev={} closing with {} inner block(s) parked "
                 "behind events -- backing block returns on the last settle",
                 device_, big_heap_live_.size());
}

std::size_t Arena::settle_pending() noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_blocks_.empty()) return 0;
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
    if (pending_blocks_.empty()) return 0;
    std::vector<cudaEvent_t> heads;
    heads.reserve(pending_events_.size());
    for (const auto& kv : pending_events_)
        if (!kv.second.empty() && kv.second.front().first != nullptr)
            heads.push_back(kv.second.front().first);
    if (!heads.empty()) {
        lk.unlock();
        for (cudaEvent_t e : heads)
            if (cudaEventSynchronize(e) != cudaSuccess) cudaGetLastError();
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

std::vector<Span> Arena::pending_spans() const noexcept {
    std::vector<Span> out;
    if (!carved()) return out;
    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(pending_blocks_.size());
    for (const auto& [base, pb] : pending_blocks_) {
        (void)base;
        out.push_back(Span{pb.base, pb.bytes});
    }
    return out;
}

std::vector<std::string> Arena::plan_reclaim(std::size_t bytes) const {
    std::vector<std::string> out;
    if (!carved()) return out;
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

std::vector<std::string> Arena::plan_hole_evictions(std::size_t bytes) const {
    std::vector<std::string> out;
    if (!carved() || bytes == 0) return out;
    std::lock_guard<std::mutex> lk(mu_);

    // The map this plans over: everything inside the middle band's span,
    // address-ordered, in three kinds. FREE runs (the band's freed blocks and
    // virgin frontier) cost nothing. An occupied slot's span stays in the
    // band's block index as a LIVE block (claim_at marks it freed=false), and
    // free_atoms filters on freed — so slot atoms and free atoms cannot
    // double-count the same bytes: an unpinned, occupied, not-mid-fill slot
    // is an atom that costs its capacity to claim; a FREE slot (span held, no
    // tenant) is a zero-cost atom, because the caller's reap_free_slots()
    // returns it to the band before the retry. Anything not covered by an
    // atom — a live transient block, a pinned or mid-fill slot — is a gap,
    // and a gap is a wall no window may cross.
    struct Atom {
        std::uintptr_t base  = 0;
        std::size_t    bytes = 0;
        const WeightSlot* evict = nullptr;   // null = free, costs nothing
    };
    const Span mid = middle_.span();
    if (mid.bytes == 0 || bytes > mid.bytes) return out;

    std::vector<Atom> atoms;
    {
        std::vector<std::pair<std::uintptr_t, std::size_t>> fr;
        middle_.free_atoms(fr);
        for (const auto& [b, s] : fr) atoms.push_back({b, s, nullptr});
    }
    for (const auto& sl : slots_) {
        const Span s = sl.span();
        if (s.base < mid.base || s.end() > mid.end()) continue;   // weights-band slot
        if (!sl.occupied())
            atoms.push_back({s.base, s.bytes, nullptr});          // reap recovers it
        else if (sl.pins() == 0 && filling_keys_.count(sl.key()) == 0 &&
                 !sl.fresh_unpinned())
            // fresh_unpinned: fill committed, consumer's first pin not yet
            // taken. plan_fill treats it as non-evictable for exactly the
            // load->pin aliasing race this arena has already paid for once;
            // an automatic eviction path gets no exemption from that rule.
            atoms.push_back({s.base, s.bytes, &sl});
        // pinned / mid-fill / fresh: no atom — an implicit wall.
    }
    if (atoms.empty()) return out;
    std::sort(atoms.begin(), atoms.end(),
              [](const Atom& a, const Atom& b) { return a.base < b.base; });

    // Minimal-window scan: for each start atom, the shortest contiguous run of
    // atoms whose sizes sum to the ask; over all such windows, keep the one
    // that EVICTS the fewest bytes. Every evicted byte is re-bought over PCIe
    // on that tenant's next request (plan_reclaim's D6 lesson), so cost is
    // evicted bytes, not tenant count. O(n) two-pointer; a break in address
    // contiguity resets the window — the bytes across the gap can never merge.
    const auto scan = [&atoms, bytes](std::uintptr_t clip_lo,
                                      std::uintptr_t clip_hi,
                                      std::size_t& best_lo,
                                      std::size_t& best_hi) -> std::size_t {
        std::size_t best_cost = SIZE_MAX;
        std::size_t sum = 0, cost = 0;
        for (std::size_t lo = 0, hi = 0; lo < atoms.size(); ++lo) {
            if (hi < lo) { hi = lo; sum = 0; cost = 0; }
            while (sum < bytes && hi < atoms.size()) {
                if (atoms[hi].base < clip_lo ||
                    atoms[hi].base + atoms[hi].bytes > clip_hi)
                    break;                                        // out of class
                if (hi > lo &&
                    atoms[hi - 1].base + atoms[hi - 1].bytes != atoms[hi].base)
                    break;                                        // wall
                sum += atoms[hi].bytes;
                if (atoms[hi].evict != nullptr) cost += atoms[hi].bytes;
                ++hi;
            }
            if (sum >= bytes && cost < best_cost) {
                best_cost = cost;
                best_lo = lo;
                best_hi = hi;
            }
            if (hi == lo) continue;   // wall immediately at lo (nothing consumed)
            sum -= atoms[lo].bytes;
            if (atoms[lo].evict != nullptr) cost -= atoms[lo].bytes;
        }
        return best_cost;
    };

    // CLASS-AWARE, mirroring Band::place(): when the middle carries the
    // big/medium soft partition (low_reserve, the video tuning), a hole must
    // open on the ask's OWN side first — [base, base+part) for the >=1 GiB
    // class, [base+part, end) otherwise. A globally-cheapest window that
    // lands a big hole in medium territory is usable (the partition is a
    // preference, not a wall) but re-interleaves the classes and reproduces
    // the fragmentation the partition exists to prevent. The whole span is
    // the fallback, exactly as place() spills as a last resort.
    std::size_t best_lo = 0, best_hi = 0;
    std::size_t best_cost = SIZE_MAX;
    const std::size_t part = middle_.low_reserve();
    if (part != 0) {
        const std::uintptr_t split = mid.base + part;
        if (bytes >= kBigTransientClass)
            best_cost = scan(mid.base, split, best_lo, best_hi);
        else
            best_cost = scan(split, mid.end(), best_lo, best_hi);
    }
    if (best_cost == SIZE_MAX)
        best_cost = scan(mid.base, mid.end(), best_lo, best_hi);

    // No window at all, or a zero-cost window: the second means the free bytes
    // already form (or reap alone would form) a fitting hole — this miss is
    // not a contiguity miss, and naming victims for it would evict for
    // nothing.
    if (best_cost == SIZE_MAX || best_cost == 0) return out;

    std::set<std::string> seen;
    for (std::size_t k = best_lo; k < best_hi; ++k)
        if (atoms[k].evict != nullptr &&
            seen.insert(atoms[k].evict->tenant()).second)
            out.push_back(atoms[k].evict->tenant());
    return out;
}

// NOT EVERY TENANT HAS A SLOT, and that is by design.
//
// A slot is what a component gets when it loads through allocate_storage_on.
// The families that hand-place their tensors -- LTX and H3, whose checkpoints
// are mixed fp8/NVFP4/bf16 and cannot be laid out by a uniform walk -- are
// BAND-backed instead. Their bytes are still weights, still named, and still
// protected: the pin lives on the residency row, and the evictable lister that
// feeds reclaim skips anything residency reports as pinned.
//
// So a pin on a band-backed tenant is not a lost pin. It is recorded here so
// the pin/unpin pair stays symmetric and the warning below can mean what it
// says -- previously EVERY LTX and H3 component logged "a pin taken under this
// name cannot be released" on the way out, which was false, and it was the
// loudest line in a video run. A diagnostic that cries wolf on the normal path
// costs more than no diagnostic: it sends the next person hunting a leak that
// is not there, past the real problem.
std::uint64_t Arena::tenant_generation(const std::string& tenant) const noexcept {
    if (!carved() || tenant.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) return sl.generation();
    return 0;
}

void Arena::pin_tenant(const std::string& tenant, bool policy) noexcept {
    if (!carved() || tenant.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == tenant) {
            sl.pin(policy);
            // A PIN IS A USE, and it is the only signal of one that reaches the
            // arena: a model can be read by many stages without any allocation
            // happening, so filling alone would order slots by LOAD time and
            // call a hot, constantly-pinned model "least recently used".
            sl.touch(++slot_clock_);
            spdlog::debug("[fb-pin] dev={} PIN {} -> {}", device_, tenant, sl.pins());
            return;
        }
    ++band_pins_[tenant];
    spdlog::debug("[fb-pin] dev={} PIN {} (band-backed) -> {}",
                  device_, tenant, band_pins_[tenant]);
}

void Arena::unpin_tenant(const std::string& tenant, bool policy) noexcept {
    if (!carved() || tenant.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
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
    if (auto it = band_pins_.find(from); it != band_pins_.end()) {
        band_pins_[to] += it->second;
        band_pins_.erase(it);
    }
    for (auto& sl : slots_)
        if (sl.occupied() && sl.tenant() == from) { sl.rename(to); return true; }
    return false;
}

bool Arena::evict_tenant(const std::string& tenant) noexcept {
    if (!carved()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& sl : slots_)
        if (sl.tenant() == tenant) return sl.release();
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
    std::lock_guard<std::mutex> lk(mu_);

    // Same denominator admissible_bytes() uses -- middle plus weight side. The
    // lane, job and workspace bands are not reachable by a weight or a large
    // activation, and counting them here is exactly how a caller concludes it
    // needs to evict nothing and then OOMs anyway.
    const std::size_t have = band_free(middle_.capacity(),  middle_.live(),  "middle",  device_)
                           + band_free(weights_.capacity(), weights_.live(), "weights", device_);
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

Arena::CarveReport Arena::carve(const CarveRequest& req, Span driver_span) {
    std::lock_guard<std::mutex> lk(mu_);
    CarveReport rep;
    if (carved_.load(std::memory_order_acquire)) {
        rep.error = "arena already carved";
        return rep;
    }
    span_ = driver_span;

    std::uintptr_t lo = align_up(driver_span.base);
    std::uintptr_t hi = driver_span.end() & ~(kAlign - 1);

    auto take_high = [&](std::size_t bytes, const char* what) -> Span {
        const std::size_t sz = align_up(bytes);
        if (sz == 0) return Span{hi, 0};
        if (hi < lo + sz) { rep.error = std::string("no room for ") + what; return {}; }
        hi -= sz;
        return Span{hi, sz};
    };

    // RIGHT edge, descending, outermost first. Workspace goes furthest right
    // because it is scratch AND reclaimable, so it is the first thing to give
    // back when the middle runs thin.
    Span ws = take_high(req.workspace, "workspace band");
    if (!rep.error.empty()) return rep;
    workspace_ = Band(ws, "workspace");

    lanes_.clear();
    for (std::uint32_t l = 0; l < req.lanes; ++l) {
        Span s = take_high(req.lane_band, "lane band");
        if (!rep.error.empty()) return rep;
        lanes_.emplace_back(s, "lane");
        rep.transient_bytes += s.bytes;
    }

    Span jb = take_high(req.job_band, "job band");
    if (!rep.error.empty()) return rep;
    job_ = Band(jb, "job");

    Span pb = take_high(req.pool_reserve, "pool reserve");
    if (!rep.error.empty()) return rep;
    pool_ = Band(pb, "pool");

    // LEFT edge: the weight side. Long-lived, ascending from base, so weights
    // never sit between two transient regions and cannot wedge them apart.
    // Sized as a share of what is left after the scratch side is carved; the
    // remainder is MIDDLE, which either side grows into.
    // Same reasoning as the bands above: a hint, not a budget. Weights that
    // exceed it spill into the middle, which is the shared pool.
    const std::size_t between   = hi - lo;
    // req.weights_band, when set, pins the weights side to an explicit size --
    // used on a VIDEO card to give the ~12-15 GiB DiT its OWN contiguous band
    // so the text-encoder's load/evict churn in the middle can't fragment away
    // the run its per-tensor load needs. Clamp so the middle can never vanish
    // (keep at least a quarter of the remainder for transient/activation work).
    std::size_t w_bytes = align_up(between / 8);
    if (req.weights_band != 0) {
        w_bytes = align_up(std::min(req.weights_band, between - between / 4));
    }
    weights_ = Band(Span{lo, w_bytes}, "weights");
    lo += w_bytes;

    // The middle: free, owned by nobody, available to ANY bounded-lifetime
    // request that overflows its preferred band -- and to weights, which is why
    // an under-sized weight side costs contiguity rather than a failed load.
    middle_ = Band(Span{lo, hi - lo}, "middle");
    // VIDEO CARD: SOFT CLASS REGIONS in the middle (see Band::place). The
    // >=1 GiB transient class -- H3's fused qkv, fp32 q/k/v, up+gate (2393 MiB
    // @ 44330 tokens) and their activations -- is similar-sized and reused
    // LIFO, so a region of its own at the bottom is reused with little
    // fragmentation; the medium/small churn prefers the rest. Larger
    // geometries spill, they are not refused. MEASURED with the [mid-place] trace at 44330 tokens: the
    // attention prep holds fused qkv (1795) + fp32 q,k,v (3 x 1196) + rope'd q,k
    // (2 x 1196) = ~7.8 GiB of bigs at once, with ~3-4 GiB of mediums beside
    // them; the FFN phase is 2393 + 1196 of bigs with ~5 GiB of mediums. So the
    // big class peaks near 55% of a ~14 GiB middle and the medium class near
    // 40% -- at different times, which is why both get a preferred region and
    // a spill rather than a wall. History, so nobody re-tries the failed shapes:
    //   * a STRICT 4/5 partition refused a 897 MiB ask with 11.67 GiB free on
    //     the far side (medium confined to a 2.5 GiB side it had filled);
    //   * NO regions, address-ordered only, left medium pins (897/448) inside
    //     the low run -- 7.3 GiB free in three ~2 GiB pieces, 2393 refused.
    // The regions are a preference with spill, never a wall.
    if (req.middle_class_regions) {
        const std::size_t midcap = hi - lo;
        middle_.set_low_reserve(align_up(midcap * 11 / 20));   // 55% big / 45% medium
    }

    rep.workspace_bytes = ws.bytes;
    rep.job_bytes       = jb.bytes;
    rep.pool_bytes      = pb.bytes;
    rep.middle_bytes    = hi - lo;
    rep.arena           = driver_span;
    rep.ok              = true;
    last_req_           = req;
    carved_.store(true, std::memory_order_release);
    return rep;
}

Arena::CarveRequest Arena::last_request() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return last_req_;
}

bool Arena::idle() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return carved_.load(std::memory_order_acquire) && weight_split_movable_locked_();
}

// ONLY the weights/middle boundary is movable, and that is not a shortcut --
// it is the only move that is SAFE.
//
// The right-edge bands (workspace, lanes, job, pool) hold things that outlive
// any one job: main.cpp warms a cuBLAS and a cuBLASLt workspace per lane at
// start-up and they are never released, so an arena-wide re-carve could never
// legally run -- and rebuilding those Bands anyway would hand their live
// addresses back to a fresh free list, so the next allocation would be served
// from bytes something is still using.
//
// weights_ and middle_ are adjacent and together span everything left of the
// right edge, so re-drawing the line between them touches nothing else. Both
// hold only per-job material, which the caller has just drained.
bool Arena::weight_split_movable_locked_() const noexcept {
    if (weights_.live() != 0 || middle_.live() != 0) return false;
    if (!slots_.empty()) return false;
    if (!pending_blocks_.empty()) return false;
    if (big_region_.bytes != 0) return false;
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
        rep.error = "weights/middle not empty";
        return rep;
    }
    // The pair's combined extent, taken from the bands themselves so this
    // cannot drift from whatever carve() decided the right edge was.
    const std::uintptr_t lo = weights_.span().base;
    const std::uintptr_t hi = middle_.span().end();
    if (hi <= lo) { rep.error = "no weight/middle extent"; return rep; }

    const std::size_t total = hi - lo;
    // Leave the middle at least as much as the weights ask is over-budget by:
    // a band that swallows the whole extent would leave no transient space and
    // every job would then fail on its activation instead of its weights.
    std::size_t w = align_up(req.weights_band);
    if (w > total - align_up(total / 8)) w = total - align_up(total / 8);
    w = (w / kAlign) * kAlign;

    weights_ = Band(Span{lo, w}, "weights");
    middle_  = Band(Span{lo + w, hi - (lo + w)}, "middle");
    if (last_req_.middle_class_regions)
        middle_.set_low_reserve(align_up((hi - (lo + w)) * 11 / 20));
    last_req_.weights_band = w;

    rep.ok           = true;
    rep.arena        = span_;
    rep.middle_bytes = hi - (lo + w);
    return rep;
}

std::optional<Span> Arena::allocate(std::size_t bytes, Lifetime lt,
                                    std::uint32_t lane) noexcept {
    if (!carved()) return std::nullopt;
    if (abandoned_.load(std::memory_order_acquire)) return std::nullopt;
    // unique_lock, not lock_guard: step 4 DROPS this lock to wait on a CUDA
    // event. See the comment there for why blocking while holding it is the
    // difference between a 4-second denoise and a 114-second one.
    std::unique_lock<std::mutex> lk(mu_);

    // 0. Reclaim deferred blocks whose streams have retired. Non-blocking: a
    //    cudaEventQuery per pending block, and only when there are any.
    if (!pending_blocks_.empty()) (void)drain_pending_locked_(/*block=*/false);

    // 1. Preferred band for this lifetime.
    Band* first = nullptr;
    switch (lt) {
        case Lifetime::Workspace: first = &workspace_; break;
        case Lifetime::Job:       first = &job_;       break;
        case Lifetime::Pool:      first = &pool_;      break;
        case Lifetime::Transient:
            // P6 §5.5, UNCONDITIONAL since the demolition: the LaneHeap is
            // the ONLY lane-transient path — reuse-first buckets, bump tail,
            // O(1) stage reset over the lane's carved span. The Band serve
            // it replaced is deleted (fb_alloc_source retired with it).
            // want_peak measured real demand at 1.0-1.5× band size, so the
            // heap refusing falls through to the very same middle-spill
            // ladder the band used — behavior identical at the edges.
            // Big-class asks ride the elastic region first (see big_heap_).
            // ANY lane may use it: holes only return to the heap through
            // release_immediate_locked_, i.e. AFTER their stream events have
            // retired, so reuse is ordered against every producer regardless
            // of which lane/stream asks next. (An opener-lane-only guard was
            // tried first and starved the region: H3's phases issue big asks
            // from several lane indices of the same job.)
            if (bytes >= kBigTransientClass && big_region_.bytes != 0
                && !big_region_closing_) {
                if (auto off = big_heap_.alloc(bytes)) {
                    const Span s{big_region_.base + *off, align_up(bytes)};
                    big_heap_live_[s.base] = BigLive{s.bytes, nullptr};
                    return s;
                }
                // Region "full" is usually event-parked corpses, not live
                // tensors: the sampling phases hand blocks across lanes, so
                // a block freed after a foreign-stream touch parks behind
                // its events and cannot re-serve until they retire — the
                // host runs a step ahead, so gigabytes sit parked at the
                // moment of the next big ask (run271: 3123 MiB spilled out
                // of a 13.5 GiB region into 2.9 GiB of band scraps and
                // died). Wait the queue out and retry ONCE before spilling.
                // Blocking under mu_ is deliberate: this device is running
                // one video job, and the alternative to the stall is a
                // stock OOM.
                if (!pending_blocks_.empty()) {
                    (void)drain_pending_locked_(/*block=*/true);
                    if (auto off = big_heap_.alloc(bytes)) {
                        const Span s{big_region_.base + *off, align_up(bytes)};
                        big_heap_live_[s.base] = BigLive{s.bytes, nullptr};
                        spdlog::info("[big-region] dev={} {} MiB served after "
                                     "waiting out parked frees",
                                     device_, bytes >> 20);
                        return s;
                    }
                }
                // Region full of LIVE blocks: spill to the ladder below --
                // never a wall.
            }
            if (lane < lanes_.size() && lane < kMaxLanes) {
                auto& lh = lane_heap_[lane];
                if (lh.capacity() == 0)
                    lh.reset_region(lanes_[lane].span().bytes);
                if (auto off = lh.alloc(bytes)) {
                    const Span s{lanes_[lane].span().base + *off,
                                 align_up(bytes)};
                    lane_heap_live_[s.base] = {lane, s.bytes};
                    return s;
                }
            }
            // fall through to the ladder (middle spill), as the band did
            break;
        case Lifetime::Weights:
        case Lifetime::Ring:
            // Inside a streamed block, weights come from THE RING ENTRY for that
            // block index. Same index, same bytes, every cycle -- which is what
            // turns a streamed forward's ~283,000 alloc/free pairs into zero.
            if (t_ring_filling != 0) {
                for (auto& r : rings_) {
                    if (r.key() != t_ring_filling || !r.filling()) continue;
                    // P6 ring binding: RingSlot::bump IS the RingModel now —
                    // the twin that scored 3072/0 against the old inline
                    // cursor is the only arithmetic left, so the parity
                    // probe retired with the cursor it was checking.
                    if (auto s = r.bump(bytes)) return s;
                    // ENTRY EXHAUSTED MID-BLOCK. Falling through to the bands
                    // here is not graceful degradation, it is a corruption
                    // trap, and it must be audible.
                    //
                    // By this point PART of the block is already in the ring
                    // entry. The remainder lands in a lane band with a
                    // different lifetime, so on the next cycle the ring half is
                    // overwritten in place while the band half persists, and
                    // the forward runs on a block assembled from two different
                    // cycles. That is nan at step 0 and a fully black image
                    // returned at HTTP 200 -- silent, deterministic, and it
                    // survives an md5 comparison.
                    //
                    // It only happens when the entry was sized by a different
                    // measurement than the walk consumes, which is a bug in the
                    // caller every time. Say so, with both numbers, rather than
                    // letting it present as a rendering fault three layers up.
                    static std::atomic<std::uint64_t> spills{0};
                    const auto n = spills.fetch_add(1, std::memory_order_relaxed);
                    if (n < 8 || (n & 0xFFu) == 0) {
                        spdlog::error("[fb-ring] dev={} key=0x{:x} ENTRY EXHAUSTED "
                                      "mid-block: wanted {} MiB, entry is {} MiB. "
                                      "The block is now SPLIT between its ring and "
                                      "the bands and will read torn weights next "
                                      "cycle. The ring was sized by a different "
                                      "measurement than the loader walks.",
                                      device_, r.key(), bytes >> 20,
                                      r.entry_bytes() >> 20);
                    }
                    break;
                }
            }
            // Inside a fill, weights come from THE SLOT, so the walk reproduces
            // the previous layout exactly and a swap costs no allocation.
            if (t_filling_key != 0) {
                // The exact slot commit_fill opened, by (key, base) — never
                // first-match-by-key, which now names a sibling.
                int fi = -1;
                for (std::size_t i = 0; i < slots_.size(); ++i)
                    if (slots_[i].key() == t_filling_key &&
                        slots_[i].span().base == t_filling_base) {
                        fi = static_cast<int>(i);
                        break;
                    }
                if (fi >= 0) {
                    if (auto s = slots_[static_cast<std::size_t>(fi)].bump(bytes))
                        return s;
                }
                // Slot too small for this member of its own class: fall through
                // rather than fail, and let the report say the layout grew.
            }
            first = &weights_;
            break;
        case Lifetime::Bootstrap:
            // Post-carve, Bootstrap means "nothing claimed a lifetime", not
            // "pre-carve". Serving it from the middle keeps ownership unified:
            // once we have carved, memory going to stock instead is memory the
            // card has but we cannot see.
            first = &middle_;
            break;
        default: break;
    }
    // Which END of the middle this lifetime extends from. Weights ascend from
    // the left so they stay packed against the weight band; everything else
    // descends from the right. The untouched gap is what remains between them,
    // which is what lets a single large scratch request find contiguous room
    // even after gigabytes of weights have landed in the same band.
    const bool is_weighty = (lt == Lifetime::Weights || lt == Lifetime::Ring);
    // SIZE-SEGREGATED TRANSIENTS. A big activation intermediate grows from the
    // LOW end of the middle, the small-tensor churn from the HIGH end, so the
    // small traffic physically cannot checkerboard the contiguous run a
    // multi-GiB tensor needs. (H3 dit_sample OOM, made visible in the transient
    // map: the "12.6 GiB free" middle was ~11 GiB of live sub-GiB blocks with
    // every gap < 1 GiB — no 2.4 GiB run, though the card had the room and the
    // blocks are live tensors that cannot be moved.) Weights also grow Low, but
    // the dedicated video weights band keeps them from overflowing into it.
    constexpr std::size_t kBigTransient = std::size_t(1) << 30;   // 1 GiB
    const bool big_transient = (lt == Lifetime::Transient && bytes >= kBigTransient);
    // ...AND THE SMALL END OF THE SAME PROBLEM. Everything below the big class
    // grew High together, so a long-lived 7 MiB per-layer block and a 367 MiB
    // activation competed for the same holes at the same end and interleaved.
    // Measured on lactose 2026-08-25, the middle at the moment of the refusal:
    //
    //   middle[322/3551MiB live, virgin 15MiB, largest_free 354MiB
    //          {live 1x112MiB 28x7MiB | holes 354 297 255 243 217 171 165 151 +19}]
    //
    // 28 blocks of 7 MiB — the LTX text encoder's per-layer set, escalated here
    // once the 618 MiB lane heap filled — shattering 3.2 GiB into 27 holes. The
    // ask was 367 MiB and the largest hole 354 MiB: short by 13 MiB, with the
    // card holding gigabytes.
    //
    // The two populations are 7 MiB and 367 MiB, so size separates them
    // cleanly. Send the small churn to the LOW end, where it packs against the
    // weights that already ascend, and leave the high end as one run for the
    // activations that need it.
    //
    // DIRECTION MATTERS AND IS NOT SYMMETRIC. An earlier attempt moved the
    // LARGE asks to the Low end instead (commit 7859506) and was catastrophic:
    // on a 12 GB image card that pulled every ~1.1 GiB SDXL VAE tile into the
    // weights' territory and drove stock OOMs from 3.6/min to 1400/min. This
    // moves ONLY blocks at or below a sixty-fourth of the middle, so every ask
    // large enough to have been measured keeps the placement it has today.
    // TWO GUARDS, both learned the hard way.
    //
    // A CEILING, because a fraction of a big band stops describing "churn".
    // The measured population is 7 MiB; middle/64 is 55 MiB on lactose but
    // 201 MiB on a 5090's 12.6 GiB middle, which would sweep real SDXL
    // activations into a rule written for per-layer scraps. 64 MiB is ~9x the
    // measured block and still far below anything that needs a contiguous run.
    //
    // AND NOT ON A CLASS-REGIONED MIDDLE. Where low_reserve_ is set (the video
    // tuning, capacity >= 24 GiB) the LOW end is not spare space — it is the
    // reserved region for the >=1 GiB class, H3's fused qkv and its
    // activations. Sending the small churn Low there would seed pins into
    // precisely the run that region exists to keep contiguous, which is the
    // fragmentation this whole change is trying to remove, moved to a worse
    // place. Those cards keep today's behaviour exactly.
    const std::size_t small_class =
        std::min<std::size_t>(middle_.span().bytes / 64, std::size_t(64) << 20);
    const bool small_transient = (lt == Lifetime::Transient && small_class != 0
                                  && middle_.low_reserve() == 0
                                  && bytes <= small_class);
    const bool low_side = is_weighty || big_transient || small_transient;
    const auto grow = low_side ? Band::Grow::Low : Band::Grow::High;

    // NO PREFERRED BAND IS NOT A REFUSAL. This used to `return std::nullopt`
    // here, which conceded the request without ever looking at the middle --
    // the exact "refuse something that fits somewhere" behaviour the placement
    // ladder below exists to delete. Caught with the middle holding 7,896 MiB
    // of VIRGIN space and a 741 MiB transient failing against it.
    //
    // Reachable whenever a lifetime has no band of its own: a Transient whose
    // lane index is past the configured lane count (a thread that never had
    // set_lane called for it), or any lifetime added later that nobody
    // remembers to give a case here. Falling through is the safe default in
    // both cases; refusing is silent capacity loss.
    if (first != nullptr) {
        // SETTLE_TRUTH_REBUILD step 2: the band answers position, the band
        // executes — one state, one lock, no miss window.
        if (const auto off = first->place(bytes, grow == Band::Grow::Low)) {
            if (auto s = first->claim_at(off, bytes)) return s;
        }
    }

    // 2. The middle. Bias, not fence: a band that fills does not fail while the
    //    card still has room. Only bounded-lifetime things get here -- Pool is
    //    deliberately excluded, because an unbounded-lifetime allocation parked
    //    mid-arena is the wedge that pins both frontiers apart.
    if (lt != Lifetime::Pool) {
        // 2d COMPLETE: middle and weight-side serves are Ledger placements
        // executed as claims — both searches deleted from the serve path.
        // Direction and order follow the two-ended geometry: weighty asks
        // try their HOME side first (weights window, ascending), then the
        // middle; scratch takes the middle descending, weight-side holes as
        // the bias-not-fence last resort. run187 fix-forward: the first cut
        // sent weighty asks only to the middle, high-direction — a 32 MiB
        // weights ask died beside 7.2 GiB of weights-side virgin.
        const auto claim_placed = [&](Band& b, bool low) -> std::optional<Span> {
            if (const auto off = b.place(bytes, low)) {
                // [place-ab] tripwire (SETTLE_TRUTH_REBUILD step 4): the
                // led's placement opinion, sampled 1-in-256, scored against
                // the band's — the evidence base for the day the led's free
                // model earns the placement seat.
                static std::atomic<std::uint64_t> tick{0};
                if (g_place_hint != nullptr &&
                    (tick.fetch_add(1, std::memory_order_relaxed) & 0xFF) ==
                        0) {
                    const auto led_off =
                        g_place_hint(device_, bytes, b.span(), low);
                    if (led_off != off)
                        spdlog::debug("[place-ab] dev={} band='{}' band=+0x{:x}"
                                      " led=+0x{:x} ask={} MiB",
                                      device_, b.name(), off - span().base,
                                      led_off ? led_off - span().base : 0,
                                      bytes >> 20);
                }
                if (auto s = b.claim_at(off, bytes)) {
                    // [mid-place] DIAGNOSTIC: the first N sizeable middle-band
                    // placements per process, with lifetime, direction and
                    // offset -- the sequence the [vram-tr] snapshots cannot
                    // show. Bounded so it costs nothing after warm-up.
                    // The >=256 MiB gate excludes exactly the traffic the
                    // low/high segregation was written for: the positional
                    // census shows a ~7 MiB long-lived set spread across all
                    // eight slices of the middle when it should be packed into
                    // the first one, and this trace is the only thing that can
                    // say whether those blocks reach the small-transient branch
                    // at all or arrive under some other lifetime. Trace a
                    // bounded prefix of the SMALL placements too, on its own
                    // counter so the big ones keep their budget.
                    static std::atomic<std::uint32_t> traced{0};
                    static std::atomic<std::uint32_t> traced_small{0};
                    const bool trace_small =
                        &b == &middle_ && bytes < (std::size_t(256) << 20)
                        && traced_small.fetch_add(1, std::memory_order_relaxed) < 250;
                    if (&b == &middle_ && (bytes >= (std::size_t(256) << 20)
                                           || trace_small)) {
                        const auto k = trace_small
                            ? 0u
                            : traced.fetch_add(1, std::memory_order_relaxed);
                        if (k < 600)
                            spdlog::info("[mid-place] dev={} lt={} {} MiB {} @+{} MiB "
                                         "(part {} MiB, lo {} hi {})",
                                         device_, lifetime_name(lt), bytes >> 20,
                                         low ? "LOW" : "HIGH",
                                         (off - middle_.span().base) >> 20,
                                         middle_.low_reserve() >> 20,
                                         middle_.bump() >> 20,
                                         (middle_.bump() + middle_.headroom()) >> 20);
                    }
                    return s;
                }
            }
            return std::nullopt;
        };
        if (is_weighty) {
            // REACHING HERE MEANS THIS WEIGHT LOAD HAS NO SLOT — a slot fill is
            // served from the slot's own bump far above, so the band ladder is
            // only ever the fallback path.
            //
            // Send that fallback to the MIDDLE first, not the weights band.
            // Per-tensor weight allocations scattered through the weights band
            // destroy the contiguity that is the band's entire purpose, and the
            // damage compounds: once no multi-GiB run remains, the NEXT slot
            // carve fails too, so the next load also falls back, and so on.
            // Measured on the 12 GiB 5070 — weights band holding LIVE 38mb
            // (50 blk), 3mb (9 blk) and 1kb singletons with largest_free 25 MiB
            // against 3322 MiB free, one slot on the card against the 5090's
            // four, and 17 allocations escaping to stock.
            //
            // Rings keep their band preference: a ring slot is carved whole,
            // like a weight slot, and is exactly the contiguous tenant the band
            // exists for.
            if (lt == Lifetime::Ring) {
                if (auto s = claim_placed(weights_, /*low=*/true)) return s;
                if (auto s = claim_placed(middle_,  /*low=*/true)) return s;
            } else {
                if (auto s = claim_placed(middle_,  /*low=*/true)) return s;
                if (auto s = claim_placed(weights_, /*low=*/true)) return s;
            }
        } else if (big_transient) {
            // Middle-first from the LOW end; weights band only if desperate (it
            // is the DiT's dedicated band and normally full).
            if (auto s = claim_placed(middle_,  /*low=*/true)) return s;
            if (auto s = claim_placed(weights_, /*low=*/true)) return s;
        } else if (small_transient) {
            // The small churn packs at the LOW end of the middle so it cannot
            // checkerboard the high end. Its spill into the weights band stays
            // HIGH, though: the weights band's whole purpose is a contiguous
            // run ascending from its base, and seeding small long-lived blocks
            // at that base is the one thing guaranteed to destroy it.
            if (auto s = claim_placed(middle_,  /*low=*/true))  return s;
            if (auto s = claim_placed(weights_, /*low=*/false)) return s;
        } else {
            if (auto s = claim_placed(middle_,  /*low=*/false)) return s;
            if (auto s = claim_placed(weights_, /*low=*/false)) return s;
        }
    }

    // 3. Reap slots nobody occupies and try the whole ladder again. A released
    //    slot keeps its span so that a refill of the same layout stays free, but
    //    holding it against a request the card cannot otherwise serve is the
    //    fragmentation this design exists to delete. No unload hooks run here --
    //    every slot reaped is already empty -- so it is safe under the lock.
    auto retry = [&]() -> std::optional<Span> {
        const auto claim_in = [&](Band& b, bool low) -> std::optional<Span> {
            if (const auto off = b.place(bytes, low))
                if (auto s = b.claim_at(off, bytes)) return s;
            return std::nullopt;
        };
        if (first != nullptr) {
            if (auto s = claim_in(*first, grow == Band::Grow::Low)) return s;
        }
        if (lt != Lifetime::Pool) {
            if (is_weighty) {
                if (auto s = claim_in(weights_, true)) return s;
                if (auto s = claim_in(middle_, true)) return s;
            } else if (big_transient) {
                if (auto s = claim_in(middle_, true)) return s;
                if (auto s = claim_in(weights_, true)) return s;
            } else if (small_transient) {
                if (auto s = claim_in(middle_, true)) return s;
                if (auto s = claim_in(weights_, false)) return s;
            } else {
                if (auto s = claim_in(middle_, false)) return s;
                if (auto s = claim_in(weights_, false)) return s;
            }
        }
        return std::nullopt;
    };

    if (reap_free_slots_locked_() > 0) {
        if (auto s = retry()) return s;
    }

    // 3b. RINGS ARE NOT RECLAIMED. This step used to free any ring nobody was
    //     FILLING, on the reasoning that a standing depth x entry reservation is
    //     idle memory and section 0.3 makes idle memory fair game -- three
    //     Z-Image rings came to 5,262 MiB and starved every other engine on a
    //     12 GiB card, which is a real problem and was a real motivation.
    //
    //     It is still wrong, because "nobody is FILLING it" is not "nobody is
    //     USING it". A ring's entries hold the live weights of a module that
    //     stays cached between jobs: the S3-DiT sits in the component store with
    //     its block tensors pointing into ring memory, and filling() is only
    //     true during the brief walk that writes a block. Free the span here and
    //     another family allocates over weights the next job will sample
    //     through.
    //
    //     MEASURED: Z-Image bf16 1024x1024 run alone, twice -- clean. The same
    //     job interleaved with SDXL 1536 and Anima -- nan partway down the step
    //     ladder and a 3,129-byte black PNG at HTTP 200, 3 times in 4. The
    //     interleave is what makes reclaim run; that is the whole difference.
    //
    //     A ring becomes reclaimable again once it carries a TENANT the way a
    //     slot does, so this path can ask residency whether anyone still holds
    //     it. Until then the reservation stands.
    if (false) {
        std::size_t freed = 0, w = 0;
        for (std::size_t i = 0; i < rings_.size(); ++i) {
            auto& r = rings_[i];
            if (r.filling()) {
                if (w != i) rings_[w] = std::move(rings_[i]);
                ++w;
                continue;
            }
            const Span sp = r.span();
            const bool ok = weights_.owns(sp.base) ? weights_.free(sp.base)
                          : middle_.owns(sp.base)  ? middle_.free(sp.base)
                                                   : false;
            if (!ok) { if (w != i) rings_[w] = std::move(rings_[i]); ++w; continue; }
            freed += sp.bytes;
        }
        rings_.resize(w);
        if (freed > 0) {
            if (auto s = retry()) return s;
        }
    }

    // 4. WAIT for the deferred blocks rather than concede.
    //
    // These bytes are ours and already released in intent -- only a stream event
    // stands between us and reusing them. Falling through to stock here would
    // hand the request to an allocator holding whatever fraction of the card we
    // did not take, while our own memory sat idle waiting on a copy that is
    // about to finish anyway. Blocking is the cheaper failure by a wide margin.
    // BUT NOT WHILE HOLDING mu_. The wait is on GPU work belonging to some
    // other lane, so its length has nothing to do with THIS request; holding
    // the device's arena lock across it stalls EVERY lane on the card behind a
    // cudaEventSynchronize none of them has a stake in.
    //
    // MEASURED, 4-lane 5090, sdxl_denoise_base with byte-identical work
    // (allocs=85483, edge=13084 both times): 3.2 s when the arena held the
    // stage's UNet, 114 s when it did not. A stage whose weights spilled to
    // stock runs its scratch in a ~230 MiB band (live_peak=221MiB against
    // extent=320959MiB, 1450x), so it exhausts that band on nearly every
    // allocation and arrives HERE -- and each visit froze the other three
    // lanes. The alloc counts prove the slow run did no extra work; it waited.
    //
    // Same rule the event-drain rewrite above states, applied to the blocking
    // case it missed: no unbounded driver wait inside the critical section.
    //
    // Snapshot the head event of each stream, drop the lock, wait, retake it.
    // Only the HEADS are needed -- events on one stream retire in order, so
    // waiting on the front is waiting on the oldest thing standing between us
    // and that stream's memory. An event may be recycled by another thread's
    // drain while we are unlocked; that costs at worst a wait on newer work on
    // the same stream, never a wrong answer, because the authoritative reap is
    // the non-blocking drain AFTER we retake the lock, which re-queries
    // readiness from scratch.
    if (!pending_blocks_.empty()) {
        std::vector<cudaEvent_t> heads;
        heads.reserve(pending_events_.size());
        for (const auto& kv : pending_events_)
            if (!kv.second.empty() && kv.second.front().first != nullptr)
                heads.push_back(kv.second.front().first);

        if (!heads.empty()) {
            lk.unlock();
            for (cudaEvent_t e : heads)
                if (cudaEventSynchronize(e) != cudaSuccess) cudaGetLastError();
            lk.lock();
        }

        // State may have moved while we were unlocked -- another lane may have
        // released exactly what we need, or taken it. Both are answered by
        // re-running the ladder against current state rather than reasoning
        // about what we saw before the wait.
        (void)drain_pending_locked_(/*block=*/false);
        if (auto s = retry()) return s;

        // ESCALATE before conceding: sync EVERY pending event, not just the
        // heads. The head-only pass frees each stream's oldest block; when the
        // deficit spans many blocks (measured on the OOM map: hundreds of MiB
        // in 20-40 MiB pending chunks while a 390 MiB transient missed), one
        // block per stream is not enough and the old behavior fell through to
        // a stock that cannot serve. Same unlock discipline; bounded by the
        // number of outstanding events, all of which retire at stream pace.
        if (!pending_blocks_.empty()) {
            std::vector<cudaEvent_t> all;
            for (const auto& kv : pending_events_)
                for (const auto& pe : kv.second)
                    if (pe.first != nullptr) all.push_back(pe.first);
            if (!all.empty()) {
                lk.unlock();
                for (cudaEvent_t e : all)
                    if (cudaEventSynchronize(e) != cudaSuccess) cudaGetLastError();
                lk.lock();
                (void)drain_pending_locked_(/*block=*/false);
                if (auto s = retry()) return s;
            }
        }
    }


    // LAST: THE OPEN REGION SERVES ANY SIZE, rather than let a request die
    // beside memory it is not allowed to ask for.
    //
    // The region is claimed for a job's large transients, and on a long clip it
    // holds most of the middle. Everything below kBigTransientClass is then
    // asking the leftovers: measured on a 20 s bf16 job, a 577 MiB transient
    // refused with `arena_largest_free=288 MiB` beside
    // `ledger_free_contig=10551 MiB`, fell through to stock, and died against
    // 11 MiB of driver memory -- while the region had 10 GiB free. The size
    // class is a preference about where a block is best placed; as a fence it
    // turns free memory into an OOM.
    //
    // This is NOT what crashed the 5070. That was the band re-carve and the
    // region taking the whole middle, both reverted. This only lets an EXISTING
    // region be asked: it moves no boundary, claims nothing new, and the block
    // is tracked in big_heap_live_ like any other so the region's close still
    // waits for it.
    //
    // Asked last, after the whole ladder including the event drains, so nothing
    // changes for a request the bands can already serve.
    if (big_region_.bytes != 0 && !big_region_closing_) {
        if (auto off = big_heap_.alloc(bytes)) {
            const Span s{big_region_.base + *off, align_up(bytes)};
            big_heap_live_[s.base] = BigLive{s.bytes, nullptr};
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            if (k < 16 || (k & 0x3FFu) == 0)
                spdlog::info("[big-region] dev={} served a {} MiB {} ask the bands "
                             "refused -- the region had room the size class would "
                             "have fenced it out of", device_, bytes >> 20,
                             lifetime_name(lt));
            return s;
        }
    }

    return std::nullopt;
}

void Arena::record_use(std::uintptr_t base, cudaStream_t stream) noexcept {
    // Elastic-region blocks remember their (single) using stream: a free whose
    // only toucher is that stream returns to the heap IMMEDIATELY -- in-order
    // execution makes same-stream reuse safe without an event, and event-gated
    // reuse is what made the region's live-set look like the SUM of a step's
    // bigs instead of the true concurrent peak (measured: a 13.5 GiB "demand"
    // whose real peak was ~8).
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = big_heap_live_.find(base); it != big_heap_live_.end())
            if (it->second.stream == nullptr) it->second.stream = stream;
    }

    if (!carved()) return;
    std::lock_guard<std::mutex> lk(mu_);
    ++sstats_.attempted;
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
    auto& v = stream_uses_[base];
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

void Arena::release_immediate_locked_(std::uintptr_t base) noexcept {
    if (g_settle_notify != nullptr) g_settle_notify(device_, base);
    // Elastic big-transient region blocks route to its heap; when the region
    // is closing and this was the last inner block, the backing block goes
    // home to the middle.
    if (auto bit = big_heap_live_.find(base); bit != big_heap_live_.end()) {
        big_heap_live_.erase(bit);
        (void)big_heap_.free(base - big_region_.base);
        if (big_region_closing_ && big_heap_live_.empty()) {
            (void)(big_region_band_ ? big_region_band_ : &middle_)->free(big_region_.base);
            spdlog::info("[big-region] dev={} closed (deferred), {} MiB "
                         "returned to the middle", device_,
                         big_region_.bytes >> 20);
            big_region_ = Span{};
            big_region_lane_ = ~0u;
            big_region_closing_ = false;
            big_heap_.reset_region(0);
        }
        return;
    }
    // P6 binding v2: settles of heap-served addresses reach the heap; a
    // post-reset settle inside a lane-band span is forgotten-by-design and
    // must not reach the Band (it did not issue the block).
    {
        if (auto it = lane_heap_live_.find(base);
            it != lane_heap_live_.end()) {
            const auto lane = it->second.first;
            lane_heap_live_.erase(it);
            if (lane < kMaxLanes && lane < lanes_.size())
                (void)lane_heap_[lane].free(base -
                                            lanes_[lane].span().base);
            return;
        }
        for (const auto& lb : lanes_) {
            const auto sp = lb.span();
            if (base >= sp.base && base < sp.base + sp.bytes) return;
        }
    }
    if (weights_.owns(base))   { (void)weights_.free(base);   return; }
    for (auto& l : lanes_) if (l.owns(base)) { (void)l.free(base); return; }
    if (workspace_.owns(base)) { (void)workspace_.free(base); return; }
    if (job_.owns(base))       { (void)job_.free(base);       return; }
    if (pool_.owns(base))      { (void)pool_.free(base);      return; }
    if (middle_.owns(base))    { (void)middle_.free(base);    return; }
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
    if (pending_blocks_.empty()) return 0;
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
                    if (pit != pending_blocks_.end() &&
                        --pit->second.event_count <= 0) {
                        poisoned_bytes_ += pit->second.bytes;
                        pending_bytes_  -=
                            std::min(pending_bytes_, pit->second.bytes);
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

            release_immediate_locked_(bit->second.base);
            freed += bit->second.bytes;
            pending_bytes_ -= std::min(pending_bytes_, bit->second.bytes);
            pending_blocks_.erase(bit);
        }
        // Drop stream queues that have emptied, so the outer loop stays
        // proportional to the streams actually in flight rather than to every
        // stream this arena has ever seen.
        if (q.empty()) sit = pending_events_.erase(sit);
        else           ++sit;
    }
    return freed;
}

std::size_t Arena::pending_free_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return pending_bytes_;
}

Span Arena::preferred_band_span(Lifetime lt,
                                std::uint32_t lane) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    switch (lt) {
        case Lifetime::Transient:
            if (lane < lanes_.size()) return lanes_[lane].span();
            return middle_.span();
        case Lifetime::Workspace: return workspace_.span();
        case Lifetime::Job:       return job_.span();
        case Lifetime::Pool:      return pool_.span();
        case Lifetime::Weights:
        case Lifetime::Ring:      return weights_.span();
        default:                  return middle_.span();
    }
}

Span Arena::owning_band_span(std::uintptr_t addr) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    // Lanes first: a transient served by the lane heap sits inside its lane's
    // span, and testing the shared bands first would still answer correctly but
    // costs more compares on the common path.
    for (const auto& l : lanes_) if (l.owns(addr)) return l.span();
    if (weights_.owns(addr))   return weights_.span();
    if (middle_.owns(addr))    return middle_.span();
    if (workspace_.owns(addr)) return workspace_.span();
    if (job_.owns(addr))       return job_.span();
    if (pool_.owns(addr))      return pool_.span();
    return {};
}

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
    std::size_t events = event_pool_.size();
    for (const auto& [s, q] : pending_events_) events += q.size();
    pending_events_.clear();
    pending_blocks_.clear();
    event_pool_.clear();
    const std::size_t parked = pending_bytes_ + poisoned_bytes_;
    pending_bytes_  = 0;
    poisoned_bytes_ = 0;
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
    if (abandoned_.load(std::memory_order_acquire))
        return base >= span_.base && base < span_.end();
    // P6 binding v2: heap-served addresses take the SAME path as band
    // blocks from here — the cross-stream defer decision below parks them
    // behind stream events exactly like everything else, and both the
    // immediate tail and release_immediate_locked_ (the settle path) route
    // heap-first. v1 freed heap-side RIGHT HERE, before the defer check,
    // and the GPU was still reading the bytes the heap re-served: 4 NaN
    // latents and a tripwire inside 7 jobs. The discipline is not optional.
    std::lock_guard<std::mutex> lk(mu_);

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
    for (const auto& r : rings_) if (r.owns(base)) return true;

    // ELASTIC-REGION FAST PATH: a region block touched by exactly its home
    // stream frees straight back to the heap -- no event. Reuse lands on the
    // same stream behind the old reader's kernels, so ordering is the fence.
    {
        auto bit = big_heap_live_.find(base);
        if (bit != big_heap_live_.end()) {
            auto su = stream_uses_.find(base);
            const bool single_home =
                su == stream_uses_.end()
                || (su->second.size() == 1
                    && bit->second.stream != nullptr
                    && su->second.front() == bit->second.stream);
            if (single_home) {
                if (su != stream_uses_.end()) stream_uses_.erase(su);
                release_immediate_locked_(base);
                return true;
            }
        }
    }
    // DEFER if another stream has touched these bytes. The CPU being done with
    // a block says nothing about the copy stream that is still reading it.
    if (auto it = stream_uses_.find(base); it != stream_uses_.end()) {
        std::vector<cudaStream_t> streams = std::move(it->second);
        stream_uses_.erase(it);

        std::size_t bytes = 0;
        if (auto hit = lane_heap_live_.find(base);
            hit != lane_heap_live_.end())
            bytes = hit->second.second;
        else if (weights_.owns(base))   bytes = weights_.block_bytes(base);
        else if (middle_.owns(base))    bytes = middle_.block_bytes(base);
        else if (workspace_.owns(base)) bytes = workspace_.block_bytes(base);
        else if (job_.owns(base))       bytes = job_.block_bytes(base);
        else if (pool_.owns(base))      bytes = pool_.block_bytes(base);
        else for (auto& l : lanes_) if (l.owns(base)) { bytes = l.block_bytes(base); break; }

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
        int prev = -1;
        if (cudaGetDevice(&prev) != cudaSuccess) { prev = -1; cudaGetLastError(); }
        if (prev != device_ && cudaSetDevice(device_) != cudaSuccess) cudaGetLastError();
        for (cudaStream_t s : streams) {
            cudaEvent_t e = take_event_locked_();
            if (e == nullptr) continue;
            if (cudaEventRecord(e, s) != cudaSuccess) {
                cudaGetLastError();
                event_pool_.push_back(e);
                continue;
            }
            pending_events_[s].emplace_back(e, base);
            ++outstanding;
        }
        if (prev >= 0 && prev != device_ && cudaSetDevice(prev) != cudaSuccess) cudaGetLastError();

        if (outstanding == 0) {            // nothing to wait on after all
            release_immediate_locked_(base);
            return true;
        }
        pending_bytes_ += bytes;
        pending_blocks_[base] = PendingBlock{base, bytes, outstanding};
        ++sstats_.deferred;
        return true;
    }

    ++sstats_.immediate;
    if (g_settle_notify != nullptr) g_settle_notify(device_, base);
    {
        if (auto it = lane_heap_live_.find(base);
            it != lane_heap_live_.end()) {
            const auto lane = it->second.first;
            lane_heap_live_.erase(it);
            if (lane < kMaxLanes && lane < lanes_.size())
                (void)lane_heap_[lane].free(base -
                                            lanes_[lane].span().base);
            return true;
        }
        // Late free after the stage-boundary reset: forgotten by design;
        // the Band never issued it and must never see it.
        for (const auto& lb : lanes_) {
            const auto sp = lb.span();
            if (base >= sp.base && base < sp.base + sp.bytes) return true;
        }
    }
    if (weights_.owns(base)) return weights_.free(base);
    for (auto& l : lanes_) if (l.owns(base)) return l.free(base);
    if (workspace_.owns(base)) return workspace_.free(base);
    if (job_.owns(base))       return job_.free(base);
    if (pool_.owns(base))      return pool_.free(base);
    if (middle_.owns(base))    return middle_.free(base);
    return false;
}

Band::DrainReport Arena::drain_lane(std::uint32_t lane) noexcept {
    if (!carved()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    if (lane >= lanes_.size()) return {};
    // P6 binding v3: reset ONLY when nothing is live. v2 blanket-reset here
    // and re-served bytes that residual cross-stream readers still held
    // (the fb-band 'left N MiB at boundary' class the Band never
    // force-forgets either) — a device-side assert in the next stage's
    // decode, context poisoned, terminate. With live blocks present the
    // heap simply keeps going: buckets still reuse interior frees, the
    // bump tail stays monotone until a genuinely clean boundary resets it.
    bool heap_reset = false;
    if (lane < kMaxLanes) {
        if (lane_heap_[lane].live() == 0) {
            lane_heap_[lane].reset();
            for (auto it = lane_heap_live_.begin();
                 it != lane_heap_live_.end();)
                it = (it->second.first == lane)
                         ? lane_heap_live_.erase(it)
                         : std::next(it);
            heap_reset = true;
        } else {
            spdlog::debug("[laneheap] dev={} lane={} boundary with {} MiB "
                          "live — reset skipped (residual readers)",
                          device_, lane, lane_heap_[lane].live() >> 20);
        }
    }
    auto r = lanes_[lane].drain();
    r.heap_reset = heap_reset;
    r.span_base  = lanes_[lane].span().base;
    r.span_bytes = lanes_[lane].span().bytes;
    return r;
}

std::size_t Arena::weights_live() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return weights_.live();
}

std::size_t Arena::free_middle() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return band_free(middle_.capacity(), middle_.live(), "middle", device_);
}

std::size_t Arena::admissible_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    // Middle + weight side only. The middle is the shared pool every lifetime
    // can spill into; the weight band is where a model actually lands. Lane,
    // job and workspace bands are reserved for traffic that is not what the
    // admission gate is sizing, so counting them is how a gate that believes
    // there is room hands out memory that is not reachable.
    const std::size_t mid = band_free(middle_.capacity(),  middle_.live(),  "middle",  device_);
    const std::size_t wts = band_free(weights_.capacity(), weights_.live(), "weights", device_);
    return mid + wts;
}

std::size_t Arena::seatable_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    // Free on the two bands a weight or a large activation can reach...
    std::size_t n = band_free(middle_.capacity(),  middle_.live(),  "middle",  device_)
                  + band_free(weights_.capacity(), weights_.live(), "weights", device_);
    // ...plus every slot no live stage is holding. A slot with pins == 0 is a
    // model nobody is reading: displacing it costs a reload and nothing else,
    // which is exactly what a card is supposed to do between jobs.
    for (const auto& sl : slots_)
        if (sl.occupied() && sl.pins() == 0) n += sl.capacity();
    // Rings nobody is filling belong to a component that can be dropped, and
    // dropping it returns the span (BlockPrefetcher's destructor).
    for (const auto& r : rings_)
        if (!r.filling()) n += r.capacity();
    return n;
}

std::size_t Arena::max_contiguous_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    // MAX, not sum: one request goes into one band.
    return std::max(middle_.largest_free_block(), weights_.largest_free_block());
}

std::size_t Arena::max_admissible_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);

    // Start from the whole arena and subtract only what genuinely cannot move.
    //
    // This is the CEILING -- "could this card ever run the job, once idle" --
    // not "is there room this instant". So it subtracts POLICY pins only.
    //
    // Subtracting stage pins too was the bug: with two lanes on a card, a peer
    // running a 1536² job had its weights stage-pinned, the ceiling dropped
    // below the next identical job, and admission answered cold_infeasible for
    // work that fits perfectly well the moment the peer finishes. The gate's own
    // comment already said "fits but not right NOW is a transient wait, NOT
    // infeasibility" -- the denominator just did not agree with it.
    //
    // The "right now" question has its own answer downstream: co-residency
    // admission charges each accepted job's peak against the physical card, and
    // reclaim refuses ANY pinned slot. Those two enforce the instant; this one
    // is only allowed to reject what is permanently impossible.
    //
    // Everything else is negotiable: an unpinned tenant can be displaced, a lane
    // band drains at the stage boundary, the workspace band is reclaimable via
    // clearCublasWorkspacesForStream, and the middle is free by definition.
    //
    // Pool regions are NOT subtracted even though they are refcounted: a graph
    // pool belongs to a capture that has to be torn down before the card can be
    // re-laid-out anyway, so counting it as immovable would under-report the
    // ceiling and reject jobs that would in fact fit.
    std::size_t immovable = 0;
    for (const auto& sl : slots_)
        if (sl.policy_pins() > 0) immovable += sl.capacity();

    return span_.bytes > immovable ? span_.bytes - immovable : 0;
}

Arena::Feasibility Arena::can_fit(std::size_t bytes) const {
    Feasibility f;
    if (!carved()) return f;
    {
        std::lock_guard<std::mutex> lk(mu_);
        f.capacity = span_.bytes;
        for (const auto& sl : slots_)
            if (sl.pins() > 0) f.immovable_bytes += sl.capacity();
    }
    f.available_now = admissible_bytes();
    f.ceiling       = max_admissible_bytes();
    f.fits_now      = bytes <= f.available_now;
    f.fits_ever     = bytes <= f.ceiling;
    return f;
}

std::size_t Arena::scratch_capacity() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return middle_.capacity();
}

std::size_t Arena::weights_capacity() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    return weights_.capacity();
}

std::size_t Arena::headroom_bytes() const noexcept {
    if (!carved()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t n = band_free(middle_.capacity(), middle_.live(), "middle", device_);
    for (const auto& l : lanes_) n += band_free(l.capacity(), l.live(), "lane", device_);
    n += band_free(workspace_.capacity(), workspace_.live(), "workspace", device_);
    n += job_.capacity()       - job_.live();
    n += pool_.capacity()      - pool_.live();
    return n;
}

std::string Arena::occupancy() const {
    std::lock_guard<std::mutex> lk(mu_);
    auto band = [](const Band& b) {
        std::ostringstream o;
        o << (b.live() >> 20) << "/" << (b.capacity() >> 20)
          << "MiB live, virgin " << (b.headroom() >> 20) << "MiB, largest_free "
          << (b.largest_free_block() >> 20) << "MiB";
        return o.str();
    };
    std::ostringstream os;
    // THE MIDDLE IS WHERE A SPILLED ASK ACTUALLY DIES, so it gets the census
    // too. The lane heap census answered its own question and in doing so
    // showed the heap was never the obstacle for a big ask — a 367 MiB
    // transient cannot fit a 618 MiB heap holding anything at all, so it
    // escalates CORRECTLY and the refusal happens one level down, here.
    os << "weights[" << band(weights_) << "] middle[" << band(middle_)
       << " {" << middle_.free_census() << "}"
       << "] ws[" << band(workspace_) << "] job[" << band(job_)
       << "] pool[" << band(pool_) << "]";
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        os << " lane" << i << "[" << band(lanes_[i]);
        // THE BAND'S VIEW OF A LANE IS BLIND. §5.5 serves lane transients from
        // the LaneHeap, straight out of the lane band's span, without going
        // through Band::claim_at — so a lane whose heap is completely full
        // still prints "0 MiB live, virgin <whole band>". Reading that line
        // during the lactose LTX failures (2026-08-25) it was impossible to
        // tell whether a 367 MiB escalation into the middle happened because
        // the heap was exhausted or because it was never consulted. Print the
        // heap's own numbers next to the band's so the line answers it.
        if (i < kMaxLanes) {
            const auto& lh = lane_heap_[i];
            os << ", heap " << (lh.live() >> 20) << "/" << (lh.capacity() >> 20)
               << "MiB live, bump " << (lh.extent() >> 20) << "MiB, peak "
               << (lh.peak() >> 20) << "MiB, largest_free "
               << (lh.largest_free() >> 20) << "MiB in " << lh.free_blocks()
               << " hole(s)";
            // And WHAT is pinning it. A size-keyed placement rule can only
            // separate the pins from the traffic if the two populations do not
            // overlap in size, so the distribution has to be read, not assumed.
            if (lh.free_blocks() > 1) os << " {" << lh.census() << "}";
        }
        os << "]";
    }
    std::size_t slot_bytes = 0, slot_pinned = 0;
    for (const auto& sl : slots_) {
        slot_bytes += sl.capacity();
        if (sl.pins() > 0) slot_pinned += sl.capacity();
    }
    os << " slots=" << slots_.size() << " (" << (slot_bytes >> 20) << "MiB, "
       << (slot_pinned >> 20) << "MiB pinned)";
    // Deferred frees are free in INTENT and not yet reusable. Omitted, they read
    // as a leak: the bands report the bytes live, nothing owns them, and the
    // only explanation visible is that we lost track of them.
    if (pending_bytes_ > 0 || !pending_blocks_.empty())
        os << " pending-free=" << (pending_bytes_ >> 20) << "MiB in "
           << pending_blocks_.size() << " block(s)";
    // NAME the pinned occupants. "6,460 MiB pinned" says a reclaim found nothing
    // to take; only the names say whether that was correct.
    for (const auto& sl : slots_)
        if (sl.pins() > 0)
            os << " PIN{" << sl.tenant() << " x" << sl.pins()
               << (sl.policy_pins() > 0 ? " policy" : "") << "}";
    return os.str();
}

std::string Arena::describe() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream os;
    os << "dev=" << device_ << " base=0x" << std::hex << span_.base << std::dec
       << " capacity=" << (span_.bytes >> 20) << "MiB"
       << " weights=" << (weights_.capacity() >> 20) << "MiB"
       << " middle=" << (middle_.capacity() >> 20) << "MiB"
       << " ws=" << (workspace_.capacity() >> 20) << "MiB"
       << " job=" << (job_.capacity() >> 20) << "MiB"
       << " pool=" << (pool_.capacity() >> 20) << "MiB"
       << " lanes=" << lanes_.size();
    if (!lanes_.empty()) os << "x" << (lanes_.front().capacity() >> 20) << "MiB";
    return os.str();
}

}  // namespace fb
