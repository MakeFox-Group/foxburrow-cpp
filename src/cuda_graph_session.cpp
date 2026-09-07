#include "foxburrow/cuda_graph_session.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/vmm_space.hpp"

#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <stdexcept>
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
        // Pool cleanup is owned exactly once by the session, including before
        // capture_begin returns. Newer implementations track it separately.
        this->capture_ended_ = false;
        if constexpr (requires { this->allocated_pool_; })
            this->allocated_pool_ = false;
        if constexpr (requires { this->capturing_to_pool_; })
            this->capturing_to_pool_ = false;
        if (this->graph_ != nullptr) this->has_graph_ = true;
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
    bool attempted = false;
    bool begin_completed = false;
    bool end_attempted = false;
    bool base_pool_owned = false;
    bool ended = false;
    bool closed = false;

    void check_stream() const {
        if (owner != std::this_thread::get_id() || c10::cuda::current_device() != device ||
            c10::cuda::getCurrentCUDAStream(device) != stream)
            throw std::logic_error("capture session requires its creating thread and stream");
    }

    void leave_barrier() noexcept {
        barrier.reset();
        CudaGraphSession::settle_retirement();
    }

    void close() noexcept {
        if (closed) return;
        closed = true;
        if (!attempted && !base_pool_owned) { leave_barrier(); return; }
        // Abort occurs on the same thread while its stream guard is still
        // active. Completed graphs may be destroyed from an eviction thread.
        bool native_capture_marked = false;
        if (attempted && !ended) {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            const auto query = cudaStreamIsCapturing(stream.stream(), &status);
            native_capture_marked = fb::FbCudaAllocator::mode() == fb::AllocatorMode::Off &&
                !end_attempted && (begin_completed || (query == cudaSuccess &&
                    status != cudaStreamCaptureStatusNone));
            if (query != cudaSuccess || status != cudaStreamCaptureStatusNone) {
                cudaGraph_t discarded = nullptr;
                const auto error = cudaStreamEndCapture(stream.stream(), &discarded);
                if (discarded != nullptr) (void)cudaGraphDestroy(discarded);
                if (error != cudaSuccess && error != cudaErrorStreamCaptureInvalidated)
                    spdlog::warn("CUDA graph abort on device {}: {}", device, cudaGetErrorString(error));
            }
        }
        // Unique IDs make absence the only expected refusal. No shared
        // graph's host scope or reference can be removed here. Each cleanup
        // step runs even if an earlier device or library operation failed.
        fb::FbCudaAllocator::instance().close_capture_routing(device, pool,
            attempted && fb::FbCudaAllocator::mode() == fb::AllocatorMode::Off);
        try { at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool); } catch (...) {}
        graph.detach_pool_cleanup();
        try {
            at::cuda::clearCublasWorkspacesForStream(stream.stream());
        } catch (...) {
            spdlog::error("CUDA graph workspace cleanup on device {} failed", device);
        }
        try {
            graph.reset();
        } catch (const std::exception& error) {
            spdlog::error("CUDA graph cleanup on device {}: {}", device, error.what());
        } catch (...) {
            spdlog::error("CUDA graph cleanup on device {} failed", device);
        }
        auto& allocator = fb::FbCudaAllocator::instance();
        allocator.abort_capture(device, pool, base_pool_owned ? 1 : 0, native_capture_marked);
        if (base_pool_owned) {
            base_pool_owned = false;
            try { allocator.releasePool(device, pool); } catch (...) {}
        }
        // A retained warmup reference kept this pool non-freeable during
        // abort_capture; request its cache release after dropping that base.
        try { allocator.emptyCache(pool); } catch (...) {}
        try { at::getHostAllocator(at::kCUDA)->release_pool(pool); } catch (...) {}
        leave_barrier();
    }
};

CudaGraphSession::CudaGraphSession() : impl_(std::make_unique<Impl>()) {}
CudaGraphSession::~CudaGraphSession() { impl_->close(); }

void CudaGraphSession::settle_retirement() noexcept {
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
    if (state.attempted || state.base_pool_owned || state.closed)
        throw std::logic_error("capture pool warmup is single-use");
    auto& allocator = fb::FbCudaAllocator::instance();
    allocator.createOrIncrefPool(state.device, state.pool, nullptr);
    state.base_pool_owned = true;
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
    } catch (...) {
        state.close();
        throw;
    }
}

void CudaGraphSession::capture_begin() {
    auto& state = *impl_;
    state.check_stream();
    if (state.attempted || state.closed)
        throw std::logic_error("capture session is single-use");
    state.barrier = std::make_unique<fb::VmmSpace::CaptureBarrier>();
    state.attempted = true;
    try {
        state.graph.capture_begin(state.pool);
        state.begin_completed = true;
        if (state.base_pool_owned) {
            fb::FbCudaAllocator::instance().releasePool(state.device, state.pool);
            state.base_pool_owned = false;
        }
    } catch (...) {
        state.close();
        throw;
    }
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
