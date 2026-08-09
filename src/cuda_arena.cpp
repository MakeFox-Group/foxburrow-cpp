// cuda_arena.cpp — lifetimes, address routing, and the shadow-mode tracer.

#include "foxburrow/cuda_arena.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <mutex>
#include <sstream>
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

void          set_lane(std::uint32_t lane) noexcept { t_lane = lane; }
std::uint32_t current_lane() noexcept { return t_lane; }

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
};

struct DeviceState {
    mutable std::mutex                             mu;
    std::unordered_map<std::uintptr_t, LiveBlock>  live;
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
    s.live.emplace(p, LiveBlock{lane, lt, bytes, seq});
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
    if (!enabled()) return;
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

}  // namespace fb
