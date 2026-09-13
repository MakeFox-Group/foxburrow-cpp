#include "foxburrow/cuda_graph_session.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/shared_module_guard.hpp"

#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <stdexcept>
#include <atomic>
#include <optional>
#include <thread>
#include <mutex>
#include <utility>

namespace foxburrow {
namespace {

class CaptureStream;
struct CaptureStreamRetirements {
    std::mutex mu;
    CaptureStream* head = nullptr;
};
auto* const capture_stream_retirements = new CaptureStreamRetirements();

class CaptureStream final {
public:
    CaptureStream() : device(c10::cuda::current_device()) {
        fb::VmmSpace::CaptureSensitiveClaim claim;
        if (!claim) throw std::runtime_error("graph stream creation deferred by capture");
        const auto error = cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking);
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("cannot create graph capture stream: ") +
                                     cudaGetErrorString(error));
    }
    CaptureStream(const CaptureStream&) = delete;
    CaptureStream& operator=(const CaptureStream&) = delete;
    const c10::DeviceIndex device;
    cudaStream_t raw = nullptr;

    static void release(CaptureStream* stream) noexcept {
        fb::VmmSpace::CaptureSensitiveClaim claim;
        if (claim) { destroy(stream); return; }
        auto& pending = retirements();
        std::lock_guard lock(pending.mu);
        stream->next_ = pending.head;
        pending.head = stream;
    }

    static void settle() noexcept {
        fb::VmmSpace::CaptureSensitiveClaim claim;
        if (!claim) return;
        auto& pending = retirements();
        CaptureStream* head;
        {
            std::lock_guard lock(pending.mu);
            head = std::exchange(pending.head, nullptr);
        }
        while (head != nullptr) {
            auto* stream = head;
            head = head->next_;
            destroy(stream);
        }
    }

private:
    static CaptureStreamRetirements& retirements() noexcept {
        return *capture_stream_retirements;
    }
    static void destroy(CaptureStream* stream) noexcept {
        // An abandoned context retains its resource nodes until process exit.
        // A failed driver call also leaves ownership quarantined, never retried
        // against a handle whose destruction may already have taken effect.
        if (auto* arena = fb::FbCudaAllocator::instance().arena(stream->device);
            arena != nullptr && arena->abandoned()) return;
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != stream->device && cudaSetDevice(stream->device) != cudaSuccess) return;
        const auto error = cudaStreamDestroy(stream->raw);
        if (previous != stream->device) (void)cudaSetDevice(previous);
        if (error == cudaSuccess) delete stream;
    }
    ~CaptureStream() = default;
    CaptureStream* next_ = nullptr;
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

struct CudaGraphSession::Impl {
    // A graph keeps its own stream, so another graph cannot borrow a cuBLAS
    // workspace associated with it. The pool shares this owner until its
    // last tensor and final stream retirement records have been handed off.
    const std::shared_ptr<CaptureStream> stream_owner{
        new CaptureStream(), &CaptureStream::release};
    const c10::cuda::CUDAStream stream = c10::cuda::getStreamFromExternal(
        stream_owner->raw, stream_owner->device);
    OwnedGraph<at::cuda::CUDAGraph> graph;
    const c10::DeviceIndex device = stream.device_index();
    const c10::MempoolId_t pool = at::cuda::graph_pool_handle();
    const std::thread::id owner = std::this_thread::get_id();
    std::unique_ptr<fb::VmmSpace::CaptureBarrier> barrier;
    bool pool_prepared = false;
    bool warmed = false;
    bool attempted = false;
    bool begin_completed = false;
    bool end_attempted = false;
    bool base_pool_owned = false;
    bool ended = false;
    bool closed = false;
    bool cleanup_failed = false;
    cudaGraph_t discarded_graph = nullptr;
    Impl* next_retirement = nullptr;
    static std::atomic<Impl*> retirements;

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
        try {
            // An incomplete capture must end on its creating thread. Completed
            // and warmed sessions may retire from a different thread/device.
            if (state->barrier && static_cast<bool>(*state->barrier)) {
                if (state->owner != std::this_thread::get_id()) std::terminate();
                c10::cuda::CUDAStreamGuard guard(state->stream);
                (void)state->close();
            }
            fb::VmmSpace::CaptureSensitiveClaim claim;
            if (claim) {
                c10::cuda::CUDAStreamGuard guard(state->stream);
                if (state->close()) { delete state; return; }
            }
        } catch (...) { state->fail_cleanup(false); }
        if (state->cleanup_failed) { quarantine(state); return; }
        auto* head = retirements.load(std::memory_order_relaxed);
        do { state->next_retirement = head; }
        while (!retirements.compare_exchange_weak(head, state,
            std::memory_order_release, std::memory_order_relaxed));
    }

    static void settle() noexcept {
        fb::VmmSpace::CaptureSensitiveClaim claim;
        if (!claim) return;
        auto* state = retirements.exchange(nullptr, std::memory_order_acquire);
        while (state) {
            auto* next = state->next_retirement;
            state->next_retirement = nullptr;
            retire(state);
            state = next;
        }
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
            graph.detach_pool_cleanup();
            if (graph.release_driver_handles() != cudaSuccess)
                return fail_cleanup(native_mark);
            graph.reset();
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

std::atomic<CudaGraphSession::Impl*> CudaGraphSession::Impl::retirements{nullptr};

void CudaGraphSession::RetireImpl::operator()(Impl* state) const noexcept { Impl::retire(state); }

CudaGraphSession::CudaGraphSession() : impl_(new Impl()) {}
CudaGraphSession::~CudaGraphSession() = default;

std::unique_ptr<CudaGraphSession> CudaGraphSession::try_create() {
    fb::VmmSpace::CaptureSensitiveClaim claim;
    if (!claim) return {};
    return std::unique_ptr<CudaGraphSession>(new CudaGraphSession());
}

void CudaGraphSession::settle_retirement() noexcept {
    Impl::settle();
    fb::FbCudaAllocator::instance().settle_after_capture();
    CaptureStream::settle();
}

void CudaGraphSession::on_capture_stream(const std::function<void()>& work) {
    auto& state = *impl_;
    if (state.owner != std::this_thread::get_id() || state.closed)
        throw std::logic_error("capture stream is unavailable to this caller");
    c10::cuda::CUDAStreamGuard guard(state.stream);
    try { work(); }
    catch (...) { state.close(); throw; }
}

void CudaGraphSession::synchronize() { impl_->stream.synchronize(); }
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

bool CudaGraphSession::warmed() const noexcept { return impl_->warmed; }

bool CudaGraphSession::try_capture_begin() {
    auto& state = *impl_;
    state.check_stream();
    if (state.attempted || state.closed)
        throw std::logic_error("capture session is single-use");
    state.barrier = std::make_unique<fb::VmmSpace::CaptureBarrier>();
    if (!*state.barrier) { state.barrier.reset(); return false; }
    state.attempted = true;
    try {
        state.graph.capture_begin(state.pool);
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
        state.graph.capture_end();
        state.ended = true;
        state.graph.instantiate();
        state.leave_barrier();
    } catch (...) {
        state.close();
        throw;
    }
}

void CudaGraphSession::replay() {
    auto& state = *impl_;
    if (!state.ended || state.closed)
        throw std::logic_error("capture session has no completed graph");
    // Register before launch so even a partially failed launch keeps the
    // pool fenced against every stream that could have submitted work.
    fb::FbCudaAllocator::instance().record_pool_use(
        state.device, state.pool, c10::cuda::getCurrentCUDAStream(state.device).stream());
    state.graph.replay();
}

} // namespace foxburrow
