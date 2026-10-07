#pragma once

#include <memory>
#include <functional>
#include <cstdint>
#include <string>
#include <vector>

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
    [[nodiscard]] bool try_capture_begin();
    void capture_end();
    void replay();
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

private:
    explicit CudaGraphSession(int device);
    struct Impl;
    struct RetireImpl { void operator()(Impl*) const noexcept; };
    std::unique_ptr<Impl, RetireImpl> impl_;
};

} // namespace foxburrow
