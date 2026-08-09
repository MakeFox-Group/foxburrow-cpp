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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace fb {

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
    Job,        // outlives its producing stage: StageBus payloads, graph static
                // I/O, at-output LoRA A/B factors.
    Transient,  // per-lane band. Reset to empty at the stage boundary.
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

// Explicit per-allocation override for the sites where scope is the wrong
// answer. Prefer this to nesting scopes: it names the ONE allocation it means.
template <typename Fn>
auto alloc_as(Lifetime lt, Fn&& fn) -> decltype(fn()) {
    LifetimeScope s(lt);
    return fn();
}

// ---------------------------------------------------------------------------
// Lanes
// ---------------------------------------------------------------------------
//
// parallel_stages puts N runner threads on one card, each on its own stream.
// Two concurrent pushers on one band would let lane A coalesce past lane B's
// live top, so bands are per LANE, not per card.

inline constexpr std::uint32_t kMaxLanes = 8;

void          set_lane(std::uint32_t lane) noexcept;
std::uint32_t current_lane() noexcept;

// ---------------------------------------------------------------------------
// Addresses
// ---------------------------------------------------------------------------

// 512 B matches what the caching allocator guaranteed, so nothing that was
// happy before can become unhappy. Under-aligning is not free: at::_scaled_mm
// TORCH_CHECKs outright and SageAttention's cp.async.cg.shared.global faults.
// Measured cost: 0.0009% on a 2,516-tensor checkpoint.
inline constexpr std::size_t kAlign = 512;

constexpr std::size_t align_up(std::size_t n, std::size_t a = kAlign) noexcept {
    return (n + a - 1) & ~(a - 1);
}

// A half-open address range.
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

inline constexpr int kMaxDevices = 16;

// ---------------------------------------------------------------------------
// Arena — one device's address space. Carved in step 4; in shadow mode it is
// never carved, so owner() finds nothing and every free forwards to stock.
// ---------------------------------------------------------------------------

class Arena {
public:
    Arena() = default;
    Arena(const Arena&)            = delete;
    Arena& operator=(const Arena&) = delete;

    [[nodiscard]] bool carved() const noexcept {
        return carved_.load(std::memory_order_acquire);
    }
    [[nodiscard]] int  device() const noexcept { return device_; }
    [[nodiscard]] Span span() const noexcept { return span_; }

    void bind_device(int d) noexcept { device_ = d; }

private:
    std::atomic<bool> carved_{false};
    int               device_ = -1;
    Span              span_{};
};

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
    Entry             entries_[kMaxDevices]{};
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

// Enabled only when [defaults] fb_allocator = shadow. Cheap enough to leave on
// (two relaxed atomics on the hot path) but not free, so it is a flag.
class Tracer {
public:
    static Tracer& instance() noexcept;

    void set_enabled(bool on) noexcept { enabled_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] bool enabled() const noexcept {
        return enabled_.load(std::memory_order_relaxed);
    }

    void on_alloc(int device, std::uint32_t lane, Lifetime lt,
                  std::uintptr_t p, std::size_t bytes) noexcept;
    void on_free(int device, std::uintptr_t p) noexcept;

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
