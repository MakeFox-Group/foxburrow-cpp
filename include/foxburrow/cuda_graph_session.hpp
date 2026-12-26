#pragma once

#include <memory>
#include <functional>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace fb { struct TracedPoolGrowth; }

namespace foxburrow {

// Owns stream capture, allocator routing and the resulting graph as one
// lifecycle. An active capture stays on one thread and stream; a retained
// warmed or completed session may be reused by a later execution lane.
class CudaGraphSession final {
public:
    static std::unique_ptr<CudaGraphSession> try_create();
    ~CudaGraphSession();
    CudaGraphSession(const CudaGraphSession&) = delete;
    CudaGraphSession& operator=(const CudaGraphSession&) = delete;

    void on_capture_stream(const std::function<void()>& work);
    void synchronize();
    std::shared_ptr<void> stream_lifetime() const;
    void with_pool_warmup(const std::function<void()>& forward);
    bool warmed() const noexcept;
    std::size_t publish_storage(const std::string& resource,
                                const std::vector<std::uintptr_t>& io);
    // False means current contention. No native capture or pool mutation occurs.
    // After a completed capture this begins a further graph of the session,
    // in the same pool and on the same stream: storage the earlier graphs
    // freed serves the next, so the graphs must replay one at a time and none
    // may rely on a tensor of the pool that another's replay could write.
    [[nodiscard]] bool try_capture_begin();
    void capture_end();
    // The last completed graph, or the index'th in capture order.
    void replay();
    void replay(std::size_t index);
    std::size_t graph_count() const noexcept;
    // The blocks the session's pool holds. A capture cannot grow the pool
    // (the arena maps no memory while one is in progress), so work is ready
    // to be captured once running it in the pool leaves this unchanged.
    std::size_t pool_block_count() const noexcept;
    // Diagnostic: the sizes of those blocks (E40: the segment's real pool, against its plan's simulated one).
    std::vector<std::size_t> pool_block_sizes() const;
    // Diagnostic (E40): Arena::trace_pool_growth on the session's pool. False before the pool exists (the first
    // run_in_pool makes it).
    bool trace_pool_growth(const std::vector<std::pair<std::size_t, std::size_t>>& sizes);
    // Arena::traced_pool_growth on the session's pool: the armed sizes not yet said, the traced holders still live.
    fb::TracedPoolGrowth traced_pool_growth() const;
    // Runs `work` on the capture stream with this thread's allocations taken
    // from the session's pool: operator-by-operator work that shares storage
    // with the captured graphs, or tensors the graphs read that must live as
    // long as the pool. Not while a capture is in progress on another graph
    // of the session; a capture may begin and end inside `work`.
    void run_in_pool(const std::function<void()>& work);
    // What the completed graph cost outside the arena: the device's free
    // memory before its instantiation less after it (an instantiated graph
    // holds driver memory no arena block accounts for), and its node count.
    // Zero until capture_end.
    std::size_t driver_bytes() const noexcept;
    std::size_t node_count() const noexcept;
    // Destroys the graph, its driver handles and its pool now, on the calling
    // thread, instead of leaving them to deferred retirement. False when that
    // was not possible at this moment (another capture holds the gate); the
    // deferred retirement then does it when the session is destroyed.
    [[nodiscard]] bool retire_now() noexcept;
    // Nonblocking retirement progress, also called by the periodic reaper.
    static void settle_retirement() noexcept;
    // E40: the bytes the session stream's cuBLAS/cuBLASLt workspace grows its pool by. LibTorch makes a (handle,
    // stream)'s workspace at its first BLAS call; the session makes it as its pool's FIRST allocation (the first
    // run_in_pool or with_pool_warmup), held to its retirement (clearCublasWorkspacesForStream), so a plan that
    // simulates the session's pool makes one held allocation of these bytes first. MEASURED ONCE AT BOOT
    // (measure_library_workspace, the lanes' warm-up, before any plan is made), so every plan of the process -- and
    // of every process of the build, the measurement being deterministic -- carries the same bytes: a figure that
    // changed mid-process would set templates made before it against traces made after (R4) and churn the store.
    // Unmeasured (a tool, or a boot whose measurement could not be made, said at warning): LibTorch's rule -- with
    // workspace caching the cuBLASLt workspace shares the cuBLAS one (unified by default: PyTorch's
    // CublasHandlePool.cpp, unified_cublas_and_lt_workspaces), one allocation of the larger of the sizes main.cpp
    // pins (kBlasWorkspaceBytes). A later session whose pool grows otherwise is said at warning.
    static std::size_t library_workspace_bytes();
    // E40: the boot measurement: a throwaway session made, its stream's BLAS workspace made in its pool and the
    // growth kept, the session retired. Once a process (the first lane to warm up); never throws.
    static void measure_library_workspace() noexcept;

private:
    explicit CudaGraphSession(int device);
    struct Impl;
    struct RetireImpl { void operator()(Impl*) const noexcept; };
    std::unique_ptr<Impl, RetireImpl> impl_;
};

} // namespace foxburrow
