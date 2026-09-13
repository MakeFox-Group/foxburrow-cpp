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

    // THE SHADOW LEDGER IS DELETED (WORKING_PLAN 2.11.b). Its structural
    // tripwires (double-serve, unknown-free) are superseded by the VmmSpace
    // ledger's own asserts; its placement/occupancy authority reverted to
    // the slot table's own state, which derive-ab had measured identical.
    // Outcome metrics kept: cumulative stock fallthroughs (count, bytes) and
    // refusals thrown as OOM — every throw_oom, i.e. the ladder's end AND the
    // arena's map_failed early exit — on a carved device any nonzero value is
    // a bug report, because the stock fall-through is deleted with the shadow.
    // (The field is still named `oom`; the census prints it as arena_oom.)
    struct StockStats {
        std::uint64_t falls = 0, bytes = 0, oom = 0;
    };
    [[nodiscard]] StockStats stock_stats(int device) const noexcept {
        if (device < 0 || device >= kMaxDevices) return {};
        return {stock_falls_[device].load(std::memory_order_relaxed),
                stock_bytes_[device].load(std::memory_order_relaxed),
                stock_oom_[device].load(std::memory_order_relaxed)};
    }
    // Residency's generation reads go straight to the arena now.
    [[nodiscard]] static bool slot_authority_ledger() noexcept { return false; }

    // Carve every enabled device. Must run AFTER the model inventory is known
    // (so band sizing is informed) and BEFORE any lane can capture a CUDA
    // graph: capture_begin with cudaStreamCaptureModeGlobal makes any later
    // driver allocation on any thread fatal.
    // Make room for `bytes` on `dev` BEFORE anything pins. Returns how many
    // tenants were evicted. Safe to call when it already fits (no-op) and not
    // re-entrant. See the definition for why the miss path alone is too late.
    static std::size_t make_room(int dev, std::size_t bytes);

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
    // Drain ONLY the stock fallback's cache, leaving every carved arena's
    // lazy-decommit pool alone. This is what the per-op hygiene drains
    // (bgremove/upscale) actually wanted: the stock pool's monotonic
    // growth was their target, and routing them through full emptyCache
    // decommitted 15-17 GiB of arena idle FLEET-WIDE per call — the
    // granule whipsaw that starved every concurrent big transient
    // (glucose 06:55-07:00).
    void emptyStockCache();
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
    // Session cleanup runs after stream capture has ended and the graph has
    // reset. A retained warmup reference belongs to the caller, if present.
    bool abort_capture(c10::DeviceIndex device, c10::MempoolId_t id,
                       int retained_references = 0,
                       bool native_capture_marked = false) noexcept;
    void record_pool_use(c10::DeviceIndex device, c10::MempoolId_t id,
                         cudaStream_t stream);
    bool close_capture_routing(c10::DeviceIndex device, c10::MempoolId_t id,
                               bool native_scope_may_be_open = false) noexcept;
    // Balance capture marks without releasing any pool storage. Used when a
    // failed driver cleanup must quarantine the graph and its allocation owners.
    bool close_capture_marks(c10::DeviceIndex device, c10::MempoolId_t id,
                             bool native_capture_marked = false) noexcept;
    void retain_pool_resource(c10::DeviceIndex device, c10::MempoolId_t id,
                              std::shared_ptr<void> resource);
    void retain_allocation_resource(void* ptr, std::shared_ptr<void> resource);
    void retain_allocation_resource(c10::DataPtr& ptr, std::shared_ptr<void> resource);
    void settle_after_capture() noexcept;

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

    // Free path. Static so its address is stable for the process lifetime and
    // safe to freeze into a DataPtr that outlives main(). Public: the serve
    // helper freezes it into every arena DataPtr.
    static void release(void* ctx);
    static void release_arena(void* p);

private:
    FbCudaAllocator() = default;
    void settle_stock_pool_resources_() noexcept;
    void settle_stock_allocations_() noexcept;
    void request_stock_empty_(c10::MempoolId_t id);
    void settle_stock_empty_() noexcept;

    std::array<Arena, kMaxDevices>       arenas_{};
    // Outcome metrics (see stock_stats).
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_falls_{};
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_bytes_{};
    std::array<std::atomic<std::uint64_t>, kMaxDevices> stock_oom_{};
    ArenaTable                           table_;
    tc::CUDAAllocator*                   fallback_ = nullptr;
    std::array<std::size_t, kMaxDevices> workspace_grant_{};
    bool                                 enabled_  = true;
};


// The elastic big-transient region is DELETED with the bands (WORKING_PLAN
// 2.11.a): under the unified VMM space any transient the budget allows gets
// contiguous VA by construction, so there is no region to open. The RAII
// shell is kept as an inert no-op until the Phase 4 caller audit removes the
// construction sites (video-job admission paths).
class BigTransientRegion {
public:
    BigTransientRegion(int, std::size_t) {}
    BigTransientRegion(const BigTransientRegion&) = delete;
    BigTransientRegion& operator=(const BigTransientRegion&) = delete;
    [[nodiscard]] bool active() const noexcept { return false; }
};

}  // namespace fb
