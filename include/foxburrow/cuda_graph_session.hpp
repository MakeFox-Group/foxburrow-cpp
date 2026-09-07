#pragma once

#include <memory>
#include <functional>

namespace foxburrow {

// Owns stream capture, allocator routing and the resulting graph as one
// lifecycle. All capture operations run on the creating thread and stream.
class CudaGraphSession final {
public:
    CudaGraphSession();
    ~CudaGraphSession();
    CudaGraphSession(const CudaGraphSession&) = delete;
    CudaGraphSession& operator=(const CudaGraphSession&) = delete;

    void on_capture_stream(const std::function<void()>& work);
    void synchronize();
    std::shared_ptr<void> stream_lifetime() const;
    void with_pool_warmup(const std::function<void()>& forward);
    void capture_begin();
    void capture_end();
    void replay();
    // Nonblocking retirement progress, also called by the periodic reaper.
    static void settle_retirement() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace foxburrow
