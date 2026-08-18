// cuda_allocator.hpp — the libtorch binding.
//
// A SHIM. All policy lives in cuda_arena.hpp; everything here either translates
// a torch call into an Arena call or answers a question torch asks about memory
// it does not own.
//
// Three verified facts about torch drive the shape of this file:
//
//  1. There is exactly ONE allocator object for the process. `allocate()` takes
//     no device argument, so it must resolve the device itself. This class
//     dispatches to a per-device Arena; it is NOT one-allocator-per-device.
//
//  2. SetAllocator does not take ownership and requires static lifetime
//     (c10/core/Allocator.h:277-279), and the deleter frozen into every DataPtr
//     is a bare void(*)(void*) (c10/util/UniqueVoidPtr.h:12) that is never
//     re-resolved. Pointers we mint keep calling our free function forever,
//     including from static destructors after main() returns -- so this object
//     must never be destroyed.
//
//  3. The free path cannot consult the current device: a DataPtr minted on
//     device 1 is routinely freed while device 0 is current. Ownership is
//     resolved by ADDRESS, through the frozen ArenaTable.

#pragma once

#include <c10/cuda/CUDACachingAllocator.h>

#include <array>
#include <chrono>
#include <thread>
#include <vector>
#include <string>

#include "foxburrow/cuda_arena.hpp"

namespace fb {

// cuBLAS / cuBLASLt workspace, pinned constant (see main.cpp). PyTorch's default;
// the carve sizes the video card's ws band from it (two per lane thread).
inline constexpr std::size_t kBlasWorkspaceBytes = std::size_t(32) << 20;

namespace tc = c10::cuda::CUDACachingAllocator;

enum class AllocatorMode {
    Off,     // never installed; stock torch owns everything
    Shadow,  // installed, every slot forwards to stock, traffic is traced
    Own,     // we carve an arena and serve Transient/Job/Workspace/Pool from
             // it. WEIGHTS STILL COME FROM STOCK in this step, which is what
             // keeps it small and keeps a working oracle to compare against.
};

class FbCudaAllocator final : public tc::CUDAAllocator {
public:
    static FbCudaAllocator& instance();

    // Install as the process allocator. Must run before the first device
    // allocation of any kind -- a mid-run swap strands allocations the stock
    // allocator still believes it owns. Idempotent.
    static void install(AllocatorMode mode);
    static void set_serve_weights(bool on) noexcept;
    static void set_use_slots(bool on) noexcept;
    [[nodiscard]] static bool use_slots() noexcept;
    [[nodiscard]] static AllocatorMode mode() noexcept;

    [[nodiscard]] Arena* arena(int device) noexcept;

    // abandon_device, the owner's half (design step 6 + entry point): runs
    // Arena::abandon() (events discarded unqueried, allocate refuses,
    // deallocate answers handled-dead) then best-effort cudaFrees the carve
    // span — errors swallowed, a dead context's teardown reclaims the memory
    // either way. Idempotent; returns whether this call did the teardown.
    // CALLER QUIESCES LANES FIRST (docs/redesign/ABANDON_DEVICE_QUIESCE.md
    // steps 1-3) — abandoning under live stages is the corruption D52 closed.
    bool abandon_device(int device) noexcept;

    // Tracer→Ledger step b A/B surface: the SHADOW Ledger's view of the
    // device rendered in the approved map vocabulary (name=size [lifetime],
    // free_space_hole, pending_free). Served additively next to the Tracer
    // map so the two accountants can be diffed from live data; the Tracer
    // map stays authoritative until the diff gate passes. Empty when the
    // shadow has not minted on the device.
    static std::vector<std::string> shadow_map_lines(int device);

    // Tracer→Ledger step c: the shadow's per-lane stage watermark. Returns
    // {live, peak} bytes; reset_peak collapses peak to live at a stage
    // boundary — the runner's bracket A/B-logs it against the Tracer's
    // live_peak on the same boundary.
    static std::pair<std::uint64_t, std::uint64_t>
    shadow_lane_watermark(int device, std::uint32_t lane, bool reset_peak);

    // P6 outcome metrics: cumulative stock fallthroughs (count, bytes) —
    // every one is a byte the carve failed to serve — and the shadow
    // Ledger's largest contiguous free run. The reaper's [alloc-outcomes]
    // line reads these; the authority-flip gate compares them across
    // sources under identical load.
    struct StockStats {
        std::uint64_t falls = 0, bytes = 0, ledger_would_fit = 0, oom = 0;
    };
    [[nodiscard]] StockStats stock_stats(int device) const noexcept {
        if (device < 0 || device >= kMaxDevices) return {};
        return {stock_falls_[device].load(std::memory_order_relaxed),
                stock_bytes_[device].load(std::memory_order_relaxed),
                stock_ledger_would_fit_[device].load(
                    std::memory_order_relaxed),
                stock_oom_[device].load(std::memory_order_relaxed)};
    }
    static std::uint64_t shadow_free_contiguous(int device);
    // Freed-but-unsettled bytes (DataPtr dead, stream events not yet
    // retired): the exact optimism in free_contiguous at this instant, and
    // the discount a Ledger-as-placer applies before admitting (MUST 1-2).
    static std::uint64_t shadow_unsettled_bytes(int device);
    // Derived-state prerequisite (P6): residency pins reach the shadow's
    // tenants (same tenant string keys both), so a Ledger-side pin check
    // can answer what the slot table's pins_ answers today. Owner-audited
    // on the Ledger side ("residency" is the owner).
    static void shadow_pin_tenant(int device, const std::string& tenant,
                                  bool pin);
    // The derived-state probe's read side: is this tenant pinned in the
    // Ledger's view? Unknown tenants answer false (never minted under a
    // scope = nothing the Ledger would protect).
    [[nodiscard]] static bool shadow_tenant_pinned(int device,
                                                   const std::string& tenant);
    [[nodiscard]] static std::uint64_t
    shadow_tenant_bytes(int device, const std::string& tenant);
    [[nodiscard]] static std::uint64_t
    shadow_tenant_generation(int device, const std::string& tenant);
    // Whether the slot-authority family (fb_slot_pins=ledger) is armed —
    // residency's generation read consults this to pick its source.
    [[nodiscard]] static bool slot_authority_ledger() noexcept {
        return slot_auth_ledger_;
    }
    static void set_slot_authority_ledger(bool on) noexcept {
        slot_auth_ledger_ = on;
    }
    // P6 §5.5 LaneHeap shadow score: {served, escalated} transient replays —
    // escalated = the heap (at today's lane-band size) would have needed a
    // Ledger re-grant. The binding's go/no-go number.
    static std::pair<std::uint64_t, std::uint64_t> shadow_heap_score(int device);
    // The largest region a lane WANTED (live+request at escalation, max over
    // lanes) — what the binding sizes regions from.
    static std::uint64_t shadow_heap_want_peak(int device);

    // Carve every enabled device. Must run AFTER the model inventory is known
    // (so band sizing is informed) and BEFORE any lane can capture a CUDA
    // graph: capture_begin with cudaStreamCaptureModeGlobal makes any later
    // driver allocation on any thread fatal.
    // Make room for `bytes` on `dev` BEFORE anything pins. Returns how many
    // tenants were evicted. Safe to call when it already fits (no-op) and not
    // re-entrant. See the definition for why the miss path alone is too late.
    static std::size_t make_room(int dev, std::size_t bytes);

    // P1 shadow: mirror a lane's transient-band drain (the wholesale cursor
    // reset has no per-block frees for the shadow to observe). Called by the
    // runner's stage bracket right after Arena::drain_lane.
    // Carries the arena's actual decision (heap_reset) and the lane's span:
    // the shadow mirrors a reset that happened, does nothing for one that
    // was skipped, and sweeps any ghost it still holds inside a span the
    // arena has just declared empty.
    static void shadow_note_lane_drain(int device, std::uint32_t lane,
                                       bool heap_reset,
                                       std::uintptr_t span_base,
                                       std::size_t span_bytes);
    // Mirror a slot occupant's rename (the in-place LoRA bake: same bytes,
    // same slot, new name). The Ledger keys tenants by id but every read
    // through residency resolves BY NAME, so a rename the Ledger never heard
    // of leaves the bytes filed under the old name and hands the new name a
    // fresh tenant -- whose generation is 1. That is the "PINNED TENANT WAS
    // REFILLED ... 1806 -> 1" report: the pin read the old name's counter,
    // the release read the new name's. Called right after Arena::rename_tenant.
    static void shadow_rename_tenant(int device, const std::string& from,
                                     const std::string& to);

    // The stock fallback allocator (null before install). Read-only access for
    // diagnostics — the OOM inventory prints its allocated/reserved figures.
    [[nodiscard]] tc::CUDAAllocator* stock() const noexcept { return fallback_; }

    static std::vector<CarveOutcome> carve_all(const Arena::CarveRequest& per_device,
                                               const std::vector<int>& devices);

    // --- c10::Allocator ---------------------------------------------------
    c10::DataPtr      allocate(size_t n) override;
    c10::DeleterFnPtr raw_deleter() const override;
    void copy_data(void* dest, const void* src, std::size_t count) const override;

    // --- c10::DeviceAllocator ---------------------------------------------
    bool initialized() override;
    void emptyCache(c10::MempoolId_t mempool_id = {0, 0}) override;
    void recordStream(const c10::DataPtr& ptr, c10::Stream stream) override;
    c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
        c10::DeviceIndex device) override;
    void resetAccumulatedStats(c10::DeviceIndex device) override;
    void resetPeakStats(c10::DeviceIndex device) override;

    // --- raw --------------------------------------------------------------
    void* raw_alloc(size_t nbytes) override;
    void* raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) override;
    void  raw_delete(void* ptr) override;
    void  init(int device_count) override;

    // --- capacity ---------------------------------------------------------
    double getMemoryFraction(c10::DeviceIndex device) override;
    void   setMemoryFraction(double fraction, c10::DeviceIndex device) override;
    std::vector<tc::StreamSegmentSize> getExpandableSegmentSizes(
        c10::DeviceIndex device) override;
    void enable(bool value) override;
    bool isEnabled() const override;

    // cuDNN treats this as a BUDGET GRANT: generate_and_filter_plans keeps the
    // largest plan whose workspace fits the answer and caches the choice for the
    // process lifetime. Answering "whatever is free" makes the selected
    // algorithm a function of unrelated activity on the card -- that is how a
    // 2048 decode came to commit 13,163 MiB against a 1,795 MiB live set.
    void cacheInfo(c10::DeviceIndex device, size_t* largestBlock) override;

    void* getBaseAllocation(void* ptr, size_t* size) override;
    void  recordStream(const c10::DataPtr& ptr, c10::cuda::CUDAStream stream) override;
    std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex device) override;

    tc::SnapshotInfo snapshot(c10::MempoolId_t mempool_id = {0, 0},
                              bool include_traces = true) override;

    // --- graph-capture pools ----------------------------------------------
    // NOT optional: at::cuda::MemPool constructs unconditionally and the tagger
    // builds one per tagger-capable device, so a "not supported" throw here is a
    // first-tag hard failure on every card -- one a quiet smoke test walks past.
    void beginAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t mempool_id,
                             std::function<bool(cudaStream_t)> filter) override;
    void endAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t mempool_id) override;
    void markCaptureBegin(c10::DeviceIndex device) override;
    void markCaptureEnd(c10::DeviceIndex device) override;
    void releasePool(c10::DeviceIndex device, c10::MempoolId_t mempool_id) override;
    int  getPoolUseCount(c10::DeviceIndex device, c10::MempoolId_t mempool_id) override;
    void createOrIncrefPool(c10::DeviceIndex device, c10::MempoolId_t mempool_id,
                            std::shared_ptr<tc::CUDAAllocator> allocator) override;
    void setUseOnOOM(c10::DeviceIndex device, c10::MempoolId_t mempool_id,
                     bool use_on_oom) override;
    void setNoSplit(c10::DeviceIndex device, c10::MempoolId_t mempool_id) override;
    bool checkPoolLiveAllocations(
        c10::DeviceIndex device, c10::MempoolId_t mempool_id,
        const std::unordered_set<void*>& expected_live_allocations) override;

    // --- IPC ---------------------------------------------------------------
    tc::ShareableHandle   shareIpcHandle(void* ptr) override;
    std::shared_ptr<void> getIpcDevPtr(std::string handle) override;

    // --- history / observers ------------------------------------------------
    bool isHistoryEnabled() override;
    std::shared_ptr<c10::GatheredContext> getContextForPointer(const void* ptr) override;
    void recordHistory(bool enabled, tc::CreateContextFn context_recorder,
                       size_t alloc_trace_max_entries, tc::RecordContext when,
                       bool clearHistory,
                       const std::vector<std::string>& skip_actions) override;
    void recordAnnotation(
        const std::vector<std::pair<std::string, std::string>>& md) override;
    void pushCompileContext(std::string& md) override;
    void popCompileContext() override;
    void setUserMetadata(const std::string& metadata) override;
    std::string getUserMetadata() override;
    void attachOutOfMemoryObserver(tc::OutOfMemoryObserver observer) override;
    void attachOomRejectionObserver(tc::OomRejectionObserver observer) override;
    void attachAllocatorTraceTracker(tc::AllocatorTraceTracker tracker) override;

    // --- copies / peer ------------------------------------------------------
    void enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex dev_to_access) override;
    cudaError_t memcpyAsync(void* dst, int dstDevice, const void* src, int srcDevice,
                            size_t count, cudaStream_t stream, bool p2p_enabled) override;

    // --- checkpointing -------------------------------------------------------
    std::shared_ptr<tc::AllocatorState> getCheckpointState(
        c10::DeviceIndex device, c10::MempoolId_t id) override;
    tc::CheckpointDelta setCheckpointPoolState(
        c10::DeviceIndex device, std::shared_ptr<tc::AllocatorState> pps) override;

    c10::DataPtr allocateWithAddress(size_t size, void* addr) override;
    std::string  name() override;

    // --- ours ----------------------------------------------------------------
    void set_workspace_grant(int device, std::size_t bytes) noexcept;
    [[nodiscard]] std::size_t workspace_grant(int device) const noexcept;

private:
    FbCudaAllocator() = default;

    // Free path. Static so its address is stable for the process lifetime and
    // safe to freeze into a DataPtr that outlives main().
    static void release(void* ctx);
    static void release_arena(void* p);

    std::array<Arena, kMaxDevices>       arenas_{};
    // P6 outcome metrics (see stock_stats).
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_falls_{};
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_bytes_{};
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_ledger_would_fit_{};
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_oom_{};
    static inline std::atomic<bool> slot_auth_ledger_{false};
    ArenaTable                           table_;
    tc::CUDAAllocator*                   fallback_ = nullptr;
    std::array<std::size_t, kMaxDevices> workspace_grant_{};
    bool                                 enabled_  = true;
};


// RAII for the elastic big-transient region (Arena::big_region_begin/end).
// Construct at video-job admission with the job's activation estimate; the
// destructor closes the region (the backing block returns to the middle when
// its last inner block settles). A begin that cannot place leaves behavior
// exactly as before -- the region is an optimization, never a requirement.
class BigTransientRegion {
public:
    BigTransientRegion(int device, std::size_t bytes) : device_(device) {
        if (auto* a = FbCudaAllocator::instance().arena(device_))
            active_ = a->big_region_begin(bytes);
    }
    ~BigTransientRegion() {
        if (active_)
            if (auto* a = FbCudaAllocator::instance().arena(device_))
                a->big_region_end();
    }
    BigTransientRegion(const BigTransientRegion&) = delete;
    BigTransientRegion& operator=(const BigTransientRegion&) = delete;
    [[nodiscard]] bool active() const noexcept { return active_; }
private:
    int  device_;
    bool active_ = false;
};

}  // namespace fb
