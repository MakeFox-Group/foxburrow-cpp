#include "foxburrow/cuda_graph_session.hpp"
#include "foxburrow/failure_throw.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/shared_module_guard.hpp"

#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <atomic>
#include <optional>
#include <thread>
#include <mutex>
#include <utility>

namespace foxburrow {
namespace {

class CaptureStream final : public fb::VmmSpace::DeferredRelease {
public:
    CaptureStream(fb::Arena& owner, c10::DeviceIndex index) : arena(owner), device(index) {
        dispose = [](fb::VmmSpace::DeferredRelease* node) noexcept {
            auto* stream = static_cast<CaptureStream*>(node);
            // The physical ledger dispatches this callback under its driver
            // claim, so context abandonment cannot overlap driver destruction.
            try {
                c10::cuda::CUDAGuard guard(stream->device);
                if (cudaStreamDestroy(stream->raw) == cudaSuccess) {
                    delete stream;
                    return;
                }
            } catch (...) {}
            poison_device(stream->device);
            stream->arena.mark_completion_failed();
            static std::atomic<CaptureStream*> retained{nullptr};
            auto* head = retained.load(std::memory_order_relaxed);
            do { stream->next_quarantined = head; }
            while (!retained.compare_exchange_weak(head, stream,
                std::memory_order_release, std::memory_order_relaxed));
        };
        const auto error = cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking);
        if (error != cudaSuccess)
            throw_cuda_error(error, "cannot create graph capture stream");
    }
    CaptureStream(const CaptureStream&) = delete;
    CaptureStream& operator=(const CaptureStream&) = delete;
    static void release(CaptureStream* stream) noexcept { stream->arena.defer_release(stream); }
    fb::Arena& arena;
    const c10::DeviceIndex device;
    cudaStream_t raw = nullptr;
private:
    ~CaptureStream() = default;
    CaptureStream* next_quarantined = nullptr;
};

// LibTorch 2.13 reset does not balance an incomplete capture and can leave a
// raw graph unowned when capture_end throws. Keep this dependency adaptation
// here; model code sees only the session lifecycle.
template<class Base>
class OwnedGraph final : public Base {
public:
    OwnedGraph() : Base(/*keep_graph=*/true) {}

    void detach_pool_cleanup() noexcept {
        // Pool cleanup belongs to the session, including incomplete captures.
        this->capture_ended_ = false;
        if (this->graph_ != nullptr) this->has_graph_ = true;
    }

    std::size_t nodes() const noexcept {
        std::size_t count = 0;
        if (this->graph_ == nullptr || cudaGraphGetNodes(this->graph_, nullptr, &count) != cudaSuccess) return 0;
        return count;
    }

    cudaError_t release_driver_handles() noexcept {
        if (this->graph_exec_ != nullptr) {
            const auto error = cudaGraphExecDestroy(this->graph_exec_);
            if (error != cudaSuccess) return error;
            this->graph_exec_ = nullptr;
            this->has_graph_exec_ = false;
        }
        if (this->graph_ != nullptr) {
            const auto error = cudaGraphDestroy(this->graph_);
            if (error != cudaSuccess) return error;
            this->graph_ = nullptr;
            this->has_graph_ = false;
        }
        return cudaSuccess;
    }
};

} // namespace

struct CudaGraphSession::Impl : fb::VmmSpace::DeferredRelease {
    fb::Arena& arena;
    // A graph keeps its own stream, so another graph cannot borrow a cuBLAS
    // workspace associated with it. The pool shares this owner until its
    // last tensor and final stream retirement records have been handed off.
    const std::shared_ptr<CaptureStream> stream_owner;
    const c10::cuda::CUDAStream stream = c10::cuda::getStreamFromExternal(
        stream_owner->raw, stream_owner->device);
    using Graph = OwnedGraph<at::cuda::CUDAGraph>;
    // The capture in progress or the last one completed, and the ones
    // completed before it, in capture order. They share the pool and the
    // stream: each is captured after the one before it has ended, so what one
    // freed is storage the next may use, and they replay one at a time.
    std::unique_ptr<Graph> graph = std::make_unique<Graph>();
    std::vector<std::unique_ptr<Graph>> earlier;
    const c10::DeviceIndex device = stream.device_index();
    const c10::MempoolId_t pool = at::cuda::graph_pool_handle();
    std::thread::id owner = std::this_thread::get_id();
    std::unique_ptr<fb::VmmSpace::CaptureBarrier> barrier;
    bool pool_prepared = false;
    bool workspace_made = false;   // (E40: the stream's BLAS workspace made in the pool, its first allocation)
    bool warmed = false;
    bool attempted = false;
    bool begin_completed = false;
    bool end_attempted = false;
    bool base_pool_owned = false;
    bool ended = false;
    bool closed = false;
    bool cleanup_failed = false;
    std::size_t driver_bytes = 0;
    std::size_t nodes = 0;
    cudaGraph_t discarded_graph = nullptr;
    Impl* next_retirement = nullptr;
    explicit Impl(fb::Arena& physical, c10::DeviceIndex index)
        : arena(physical), stream_owner(new CaptureStream(physical, index), &CaptureStream::release) {
        dispose = [](fb::VmmSpace::DeferredRelease* node) noexcept {
            auto* state = static_cast<Impl*>(node);
            try {
                c10::cuda::CUDAStreamGuard guard(state->stream);
                if (state->close()) { delete state; return; }
            } catch (...) { state->fail_cleanup(false); }
            quarantine(state);
        };
    }

    static void quarantine(Impl* state) noexcept {
        static std::atomic<Impl*> retained{nullptr};
        auto* head = retained.load(std::memory_order_relaxed);
        do { state->next_retirement = head; }
        while (!retained.compare_exchange_weak(head, state,
            std::memory_order_release, std::memory_order_relaxed));
    }

    static void retire(Impl* state) noexcept {
        if (!state) return;
        if (state->cleanup_failed) { quarantine(state); return; }
        // on_capture_stream closes every active capture before returning or
        // unwinding; retirement may therefore arrive on any runner/reaper.
        state->arena.defer_release(state);
    }

    void check_stream() const {
        if (owner != std::this_thread::get_id() || c10::cuda::current_device() != device ||
            c10::cuda::getCurrentCUDAStream(device) != stream)
            throw std::logic_error("capture session requires its creating thread and stream");
    }

    void leave_barrier() noexcept {
        barrier.reset();
    }

    bool fail_cleanup(bool native_mark) noexcept {
        cleanup_failed = true;
        auto& allocator = fb::FbCudaAllocator::instance();
        (void)allocator.close_capture_routing(device, pool,
            attempted && fb::FbCudaAllocator::mode() == fb::AllocatorMode::Off);
        (void)allocator.close_capture_marks(device, pool, native_mark);
        poison_device(device);
        if (auto* arena = allocator.arena(device)) arena->mark_completion_failed();
        leave_barrier();
        try { spdlog::error("CUDA graph cleanup on device {} failed; retaining graph and pool ownership", device); }
        catch (...) {}
        return false;
    }

    bool close() noexcept {
        if (cleanup_failed) return false;
        if (closed) return true;
        std::optional<fb::VmmSpace::CaptureSensitiveClaim> cleanup;
        if (!barrier || !static_cast<bool>(*barrier)) {
            cleanup.emplace();
            if (!*cleanup) return false;
        }
        if (!attempted && !pool_prepared) { closed = true; leave_barrier(); return true; }
        bool native_mark = false;
        try {
            if (attempted && !ended) {
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream.stream(), &status) != cudaSuccess)
                    return fail_cleanup(false);
                native_mark = fb::FbCudaAllocator::mode() == fb::AllocatorMode::Off &&
                    !end_attempted && (begin_completed || status != cudaStreamCaptureStatusNone);
                if (status != cudaStreamCaptureStatusNone) {
                    const auto error = cudaStreamEndCapture(stream.stream(), &discarded_graph);
                    if (error != cudaSuccess && error != cudaErrorStreamCaptureInvalidated)
                        return fail_cleanup(native_mark);
                }
            }
            auto& allocator = fb::FbCudaAllocator::instance();
            if (!allocator.close_capture_routing(device, pool,
                    attempted && fb::FbCudaAllocator::mode() == fb::AllocatorMode::Off))
                return fail_cleanup(native_mark);
            if (attempted && !ended) {
                try { at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool); }
                catch (const c10::Error& error) {
                    // LibTorch may already have balanced routing before a later
                    // capture-end operation failed. Its exact absence result is benign.
                    if (std::string(error.what()).find("not currently recording to mempool_id") == std::string::npos)
                        return fail_cleanup(native_mark);
                }
            }
            if (discarded_graph != nullptr) {
                if (cudaGraphDestroy(discarded_graph) != cudaSuccess)
                    return fail_cleanup(native_mark);
                discarded_graph = nullptr;
            }
            for (auto& completed : earlier) {
                completed->detach_pool_cleanup();
                if (completed->release_driver_handles() != cudaSuccess)
                    return fail_cleanup(native_mark);
                completed->reset();
            }
            graph->detach_pool_cleanup();
            if (graph->release_driver_handles() != cudaSuccess)
                return fail_cleanup(native_mark);
            graph->reset();
            at::cuda::clearCublasWorkspacesForStream(stream.stream());
            const bool marks_closed = allocator.close_capture_marks(device, pool, native_mark);
            native_mark = false;
            if (!marks_closed) return fail_cleanup(false);
            if (!allocator.abort_capture(device, pool, base_pool_owned ? 1 : 0))
                return fail_cleanup(false);
            if (base_pool_owned) {
                allocator.releasePool(device, pool);
                base_pool_owned = false;
            }
            allocator.emptyCache(pool);
            if (attempted) {
                try { at::getHostAllocator(at::kCUDA)->release_pool(pool); }
                catch (const std::out_of_range&) {
                    // Capture-begin can fail before creating a host pool.
                }
            }
            closed = true;
            leave_barrier();
            return true;
        } catch (...) { return fail_cleanup(native_mark); }
    }

};

void CudaGraphSession::RetireImpl::operator()(Impl* state) const noexcept { Impl::retire(state); }

namespace {
// (E40: the stream workspace's pool growth, measured at boot (measure_library_workspace); 0 until then, and for
//  good when the boot could not measure it -- only the boot's session stores it, so no plan of the process sees
//  the figure change; `measuring` is set on the boot's thread for its session alone)
std::atomic<std::size_t> measured_library_workspace{0};
thread_local bool measuring = false;
// (the boot's outcome, for a later session's warning to name: no boot yet, measured, grew nothing, could not)
enum class BootMeasure : int { none, measured, no_growth, failed };
std::atomic<BootMeasure> boot_measure{BootMeasure::none};
// (the boot's measuring failed: `failed` is recorded only while no outcome exists -- a kept measurement or
//  no-growth stands)
void note_boot_failed() noexcept {
    auto expected = BootMeasure::none;
    boot_measure.compare_exchange_strong(expected, BootMeasure::failed, std::memory_order_relaxed);
}
}  // namespace

std::size_t CudaGraphSession::library_workspace_bytes() {
    if (const auto measured = measured_library_workspace.load(std::memory_order_relaxed)) return measured;
    return fb::align_up(std::max(at::cuda::getChosenWorkspaceSize(), at::cuda::getCUDABlasLtWorkspaceSize()));
}

namespace {
// E40: the session stream's BLAS workspace made now, with the allocator routed to the session's pool and the
// session's stream current: before anything else of the session's, so it grows a block of its own where a plan
// simulates it, instead of taking whichever free block its first BLAS call finds (a GEGLU block, LoRA jobs
// 12-23..12-25). Once a session, into the session's empty pool (its first allocation: the growth is the
// workspace's alone -- the pool is routed to this thread only). The boot's session keeps its growth as the
// measurement; a later growth other than it is said at warning, never silent.
void make_library_workspace(CudaGraphSession& session, bool& made) {
    if (made) return;
    made = true;
    const auto sum = [](const std::vector<std::size_t>& sizes) {
        std::size_t total = 0;
        for (const auto size : sizes) total += size;
        return total;
    };
    const auto before = sum(session.pool_block_sizes());
    (void)at::cuda::getCurrentCUDABlasHandle();
    (void)at::cuda::getCUDABlasLtWorkspace();
    const auto grew = sum(session.pool_block_sizes()) - before;
    if (static std::atomic<bool> said_no_growth{false}; grew == 0) {
        // (once a process: every session after it would say the same)
        if (measuring) boot_measure.store(BootMeasure::no_growth, std::memory_order_relaxed);
        if (said_no_growth.exchange(true, std::memory_order_relaxed)) return;
        spdlog::warn("[graph-session] the stream's BLAS workspace did not grow the session's pool (it exists already, "
                     "or LibTorch's workspace caching is off): its plans simulate {} B the pool does not hold",
                     CudaGraphSession::library_workspace_bytes());
        return;
    }
    std::size_t measured = measured_library_workspace.load(std::memory_order_relaxed);
    if (measuring && measured == 0) {
        measured_library_workspace.store(grew, std::memory_order_relaxed);
        boot_measure.store(BootMeasure::measured, std::memory_order_relaxed);
        // (the boot's measurement: said beside LibTorch's rule, which an unmeasured process would use)
        const auto rule = fb::align_up(std::max(at::cuda::getChosenWorkspaceSize(),
                                                at::cuda::getCUDABlasLtWorkspaceSize()));
        spdlog::info("[graph-session] the stream's BLAS workspace measured: {} B (LibTorch's unified rule: {} B)",
                     grew, rule);
    } else if (static std::atomic<bool> said_mismatch{false}; grew != CudaGraphSession::library_workspace_bytes()) {
        // (once a process: the figure is fixed for it, so every later session would say the same)
        if (said_mismatch.exchange(true, std::memory_order_relaxed)) return;
        const auto boot = boot_measure.load(std::memory_order_relaxed);
        spdlog::warn("[graph-session] the stream's BLAS workspace grew the pool by {} B, its plans simulate {} B ({})",
                     grew, CudaGraphSession::library_workspace_bytes(),
                     boot == BootMeasure::measured    ? "the boot's measurement"
                     : boot == BootMeasure::no_growth ? "LibTorch's rule: the boot's session grew nothing"
                     : boot == BootMeasure::failed    ? "LibTorch's rule: the boot could not measure it"
                     : "LibTorch's rule: no boot outcome yet (a tool, or a session while the boot measures)");
    }
}
}  // namespace

void CudaGraphSession::measure_library_workspace() noexcept {
    // (one attempt a process, by the first lane to warm up: a failure is said here, by this one attempt, and the
    //  rule kept for good -- the other lanes do not retry, so the figure cannot appear later. A lane that arrives
    //  while the first is measuring goes on: no plan is asked before every runner is ready (SchedulerDriver waits
    //  on each runner's ready_, set after its warm-up), and nothing before the driver evaluates a plan that reads
    //  this figure -- the boot's pinned-model warm-up plans taggers only)
    static std::atomic<bool> attempted{false};
    if (attempted.exchange(true, std::memory_order_relaxed)) return;
    try {
        [] {
            // (a session needs the card's driver for a moment, as the training segment's does)
            std::unique_ptr<CudaGraphSession> session;
            for (int attempt = 0; attempt < 500 && !(session = try_create()); ++attempt)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (!session) {
                note_boot_failed();   // (no session made: no measurement was kept)
                spdlog::warn("[graph-session] the stream's BLAS workspace could not be measured (the card's driver "
                             "stayed busy): plans take LibTorch's rule, {} B", library_workspace_bytes());
                return;
            }
            measuring = true;
            const auto done = c10::make_scope_exit([] { measuring = false; });
            session->on_capture_stream([&] { session->run_in_pool([] {}); });
            // (false: another capture holds the gate, unlikely at boot; its deferred retirement frees the pool and
            //  the workspace then, held meanwhile through the boot's memory measurement. `measuring` stays set
            //  through the retirement, which allocates nothing in a pool)
            (void)session->retire_now();
        }();
    } catch (...) {
        // (a throw after the outcome was kept -- the session's own close, its retirement -- leaves it; a kept
        //  measurement is what plans take)
        note_boot_failed();
        const bool kept = measured_library_workspace.load(std::memory_order_relaxed) != 0;
        try {   // (all of the saying inside: a throw here is lost, never out of this noexcept function)
            std::string why = "not a standard exception";
            try {
                throw;
            } catch (const std::exception& e) {
                why = e.what();
            } catch (...) {}
            // (the session failed -- before its outcome, or in its close or retirement after it; `kept` names what
            //  plans take)
            spdlog::warn("[graph-session] the boot's measuring session failed ({}): plans take {}, {} B", why,
                         kept ? "its measurement" : "LibTorch's rule", library_workspace_bytes());
        } catch (...) {}
    }
}

CudaGraphSession::CudaGraphSession(int device)
    : impl_(new Impl(*fb::FbCudaAllocator::instance().arena(device),
                     static_cast<c10::DeviceIndex>(device))) {}
CudaGraphSession::~CudaGraphSession() = default;

std::unique_ptr<CudaGraphSession> CudaGraphSession::try_create() {
    const auto device = c10::cuda::current_device();
    auto* arena = fb::FbCudaAllocator::instance().arena(device);
    if (!arena) throw std::logic_error("graph session requires a managed physical arena");
    auto claim = arena->driver_claim();
    if (!claim) return {};
    return std::unique_ptr<CudaGraphSession>(new CudaGraphSession(device));
}

void CudaGraphSession::settle_retirement() noexcept {
    fb::FbCudaAllocator::instance().settle_after_capture();
}

void CudaGraphSession::on_capture_stream(const std::function<void()>& work) {
    auto& state = *impl_;
    if (state.closed || state.cleanup_failed || state.barrier)
        throw std::logic_error("capture stream is unavailable to this caller");
    auto device_claim = state.arena.device_claim();
    if (!device_claim) throw JobFailure(ErrorReason::CardUnavailable, "graph capture device is unavailable");
    // A deferred warmed session can be adopted by a later stage on a different
    // lane. Only an active capture is thread-affine, not the retained session.
    state.owner = std::this_thread::get_id();
    c10::cuda::CUDAStreamGuard guard(state.stream);
    try {
        work();
        if (state.barrier) {
            state.close();
            throw std::logic_error("graph capture must end inside its capture-stream operation");
        }
    } catch (...) { state.close(); throw; }
}

void CudaGraphSession::synchronize() {
    auto claim = impl_->arena.device_claim();
    if (!claim) throw JobFailure(ErrorReason::CardUnavailable, "graph synchronization device is unavailable");
    try { impl_->stream.synchronize(); }
    catch (...) {
        poison_device(impl_->device);
        impl_->arena.mark_completion_failed();
        throw;
    }
}
std::shared_ptr<void> CudaGraphSession::stream_lifetime() const { return impl_->stream_owner; }

void CudaGraphSession::with_pool_warmup(const std::function<void()>& forward) {
    auto& state = *impl_;
    state.check_stream();
    if (state.attempted || state.pool_prepared || state.closed)
        throw std::logic_error("capture pool warmup is single-use");
    auto& allocator = fb::FbCudaAllocator::instance();
    allocator.createOrIncrefPool(state.device, state.pool, nullptr);
    state.base_pool_owned = true;
    state.pool_prepared = true;
    try {
        allocator.retain_pool_resource(state.device, state.pool, state.stream_owner);
        allocator.record_pool_use(state.device, state.pool, state.stream.stream());
        allocator.beginAllocateToPool(state.device, state.pool,
            [owner = state.owner](cudaStream_t) { return std::this_thread::get_id() == owner; });
        make_library_workspace(*this, state.workspace_made);
        forward();
        allocator.endAllocateToPool(state.device, state.pool);
        allocator.releasePool(state.device, state.pool);
        // THE FLAG MUST FOLLOW THE REFCOUNT. releasePool just balanced the
        // incref above, so this session no longer holds the base reference.
        // Left true, capture_begin() -- the only thing ever called after a
        // successful warmup -- released it a second time, the arena refused
        // the underflow, and the throw disabled CUDA-graph capture for the
        // life of the DiT on the very first attempt. The feature could never
        // succeed through its one call site.
        state.base_pool_owned = false;
        state.warmed = true;
    } catch (...) {
        state.close();
        throw;
    }
}

std::size_t CudaGraphSession::publish_storage(const std::string& resource,
                                              const std::vector<std::uintptr_t>& io) {
    auto& state = *impl_;
    if (!state.ended || state.closed) throw std::logic_error("only a complete graph can publish reusable storage");
    return state.arena.publish_pool_resource(state.pool, io, resource);
}

bool CudaGraphSession::warmed() const noexcept { return impl_->warmed; }

bool CudaGraphSession::try_capture_begin() {
    auto& state = *impl_;
    state.check_stream();
    if (state.closed || state.barrier || (state.attempted && !state.ended))
        throw std::logic_error("capture session has a capture in progress or is closed");
    state.barrier = std::make_unique<fb::VmmSpace::CaptureBarrier>();
    if (!*state.barrier) { state.barrier.reset(); return false; }
    try {
        if (state.ended) {
            // A further graph of the same session, in the same pool.
            auto next = std::make_unique<Impl::Graph>();
            state.earlier.push_back(std::move(state.graph));
            state.graph = std::move(next);
            state.ended = false;
            state.begin_completed = false;
            state.end_attempted = false;
        }
        state.attempted = true;
        // Thread-local capture: only this thread is held to what a capture
        // permits. In the global mode (LibTorch's default) every thread of
        // the process is, and a stream synchronize on another card's lane
        // while a training step was being captured here failed with
        // CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, poisoned that card and took
        // the burrow down (glucose, 2026-10-07 05:05).
        state.graph->capture_begin(state.pool, cudaStreamCaptureModeThreadLocal);
        state.begin_completed = true;
        state.pool_prepared = true;
        if (state.base_pool_owned) {
            fb::FbCudaAllocator::instance().releasePool(state.device, state.pool);
            state.base_pool_owned = false;
        }
    } catch (...) {
        state.close();
        throw;
    }
    return true;
}

void CudaGraphSession::capture_end() {
    auto& state = *impl_;
    state.check_stream();
    if (!state.attempted || state.ended || state.closed)
        throw std::logic_error("capture session is not active");
    try {
        state.end_attempted = true;
        state.graph->capture_end();
        state.ended = true;
        state.nodes = state.graph->nodes();
        // The executable graph is driver memory outside the arena: measured
        // here so whoever holds the session can account for it.
        std::size_t free_before = 0, free_after = 0, total = 0;
        const bool measured = cudaMemGetInfo(&free_before, &total) == cudaSuccess;
        state.graph->instantiate();
        if (measured && cudaMemGetInfo(&free_after, &total) == cudaSuccess && free_before > free_after)
            state.driver_bytes = free_before - free_after;
        state.leave_barrier();
    } catch (...) {
        state.close();
        throw;
    }
}

std::size_t CudaGraphSession::driver_bytes() const noexcept { return impl_->driver_bytes; }
std::size_t CudaGraphSession::node_count() const noexcept { return impl_->nodes; }

bool CudaGraphSession::retire_now() noexcept {
    auto& state = *impl_;
    if (state.closed) return true;
    if (state.cleanup_failed || state.barrier) return false;
    try {
        auto device_claim = state.arena.device_claim();
        if (!device_claim) return false;
        c10::cuda::CUDAStreamGuard guard(state.stream);
        // Nothing of the graph may still be executing when its handles go.
        state.stream.synchronize();
        return state.close();
    } catch (...) { return false; }
}

std::size_t CudaGraphSession::pool_block_count() const noexcept {
    return impl_->arena.pool_block_count(impl_->pool);
}



std::vector<std::size_t> CudaGraphSession::pool_block_sizes() const {
    return impl_->arena.pool_block_sizes(impl_->pool);
}

bool CudaGraphSession::trace_pool_growth(const std::vector<std::pair<std::size_t, std::size_t>>& sizes) {
    return impl_->arena.trace_pool_growth(impl_->pool, sizes);
}

fb::TracedPoolGrowth CudaGraphSession::traced_pool_growth() const {
    return impl_->arena.traced_pool_growth(impl_->pool);
}

std::size_t CudaGraphSession::graph_count() const noexcept {
    return impl_->earlier.size() + (impl_->ended ? 1 : 0);
}

void CudaGraphSession::run_in_pool(const std::function<void()>& work) {
    auto& state = *impl_;
    state.check_stream();
    if (state.closed || state.cleanup_failed)
        throw std::logic_error("capture pool is closed");
    auto& allocator = fb::FbCudaAllocator::instance();
    try {
        if (!state.pool_prepared) {
            // The session's own reference, held until its first capture
            // takes one (try_capture_begin) or the session closes.
            allocator.createOrIncrefPool(state.device, state.pool, nullptr);
            state.base_pool_owned = true;
            state.pool_prepared = true;
            allocator.retain_pool_resource(state.device, state.pool, state.stream_owner);
        }
        allocator.record_pool_use(state.device, state.pool, state.stream.stream());
        allocator.beginAllocateToPool(state.device, state.pool,
            [owner = state.owner](cudaStream_t) { return std::this_thread::get_id() == owner; });
        make_library_workspace(*this, state.workspace_made);
        work();
        allocator.endAllocateToPool(state.device, state.pool);
        allocator.releasePool(state.device, state.pool);
    } catch (...) {
        state.close();
        throw;
    }
}

void CudaGraphSession::replay(std::size_t index) {
    auto& state = *impl_;
    if (state.closed || index >= graph_count())
        throw std::logic_error("capture session has no such completed graph");
    auto device_claim = state.arena.device_claim();
    if (!device_claim) throw JobFailure(ErrorReason::CardUnavailable, "graph replay device is unavailable");
    fb::FbCudaAllocator::instance().record_pool_use(
        state.device, state.pool, c10::cuda::getCurrentCUDAStream(state.device).stream());
    (index < state.earlier.size() ? *state.earlier[index] : *state.graph).replay();
}

void CudaGraphSession::replay() {
    auto& state = *impl_;
    if (!state.ended || state.closed)
        throw std::logic_error("capture session has no completed graph");
    auto device_claim = state.arena.device_claim();
    if (!device_claim) throw JobFailure(ErrorReason::CardUnavailable, "graph replay device is unavailable");
    // Register before launch so even a partially failed launch keeps the
    // pool fenced against every stream that could have submitted work.
    fb::FbCudaAllocator::instance().record_pool_use(
        state.device, state.pool, c10::cuda::getCurrentCUDAStream(state.device).stream());
    state.graph->replay();
}

} // namespace foxburrow
