#pragma once

#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <string_view>

namespace foxburrow {

// Process-owned CUDA/library state cannot survive a primary-context reset.
// A latched request closes admission and exits through the service supervisor.
// No CUDA calls, logging, locks or allocation: safe from retirement callbacks.
struct GpuRecovery {
    static constexpr int exit_status = 75;
    static inline std::atomic<int> requested_device{-1};
    static inline std::atomic<int> shutdown_seconds{120};
    static inline std::atomic<int> probe_attempts{3};
    static inline std::atomic<int> execution_failures{3};

    static inline std::array<std::atomic<std::int64_t>, 128> probe_deadlines{};
    static std::int64_t now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static void arm_probe(int device, int interval) noexcept {
        if (device < 0 || device >= static_cast<int>(probe_deadlines.size())) {
            request(device);
            return;
        }
        probe_deadlines[device].store(now_ms() + 1000LL * interval * (probe_attempts.load() + 1));
    }
    static void disarm_probe(int device) noexcept {
        if (device >= 0 && device < static_cast<int>(probe_deadlines.size()))
            probe_deadlines[device].store(0);
    }
    static void check_probes() noexcept {
        const auto now = now_ms();
        for (int device = 0; device < static_cast<int>(probe_deadlines.size()); ++device) {
            auto deadline = probe_deadlines[device].load();
            if (deadline > 0 && deadline <= now &&
                probe_deadlines[device].compare_exchange_strong(deadline, 0)) request(device);
        }
    }
    static void request(int device) noexcept {
        int empty = -1;
        requested_device.compare_exchange_strong(empty, device, std::memory_order_acq_rel);
    }
    static bool requested() noexcept {
        return requested_device.load(std::memory_order_acquire) >= 0;
    }
    static bool execution_error(std::string_view error) noexcept {
        return error.find("CUDNN_STATUS_EXECUTION_FAILED") != error.npos
            || error.find("CUBLAS_STATUS_EXECUTION_FAILED") != error.npos
            || error.find("CUDNN_STATUS_INTERNAL_ERROR") != error.npos
            || error.find("CUBLAS_STATUS_INTERNAL_ERROR") != error.npos
            || error.find("CUDA_ERROR_CONTEXT_IS_DESTROYED") != error.npos
            || error.find("CUDA_ERROR_INVALID_CONTEXT") != error.npos
            || error.find("CUDA_ERROR_UNKNOWN") != error.npos
            || error.find("CUDA_ERROR_LAUNCH_FAILED") != error.npos
            || error.find("CUDA error: unknown error") != error.npos;
    }
};

} // namespace foxburrow
