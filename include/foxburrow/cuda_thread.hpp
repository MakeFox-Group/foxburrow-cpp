#pragma once

#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <spdlog/spdlog.h>

#include <exception>

namespace foxburrow {

// A thread that has never entered CUDA has no current context, and the
// runtime's first "which device?" -- cudaGetDevice, which every CUDAGuard and
// c10::cuda::set_device asks before anything else -- makes the driver log
// "No CUDA context is current to the calling thread" and CUDA_ERROR_INVALID_
// CONTEXT from cuCtxGetDevice at error level, although the runtime then goes
// on. The driver's own query permits "none": when it says so, `device`'s
// primary context is made current with cudaSetDevice, which asks nothing
// first. A thread already in CUDA is left as it is.
// Returns false when the driver's query itself failed (nothing was attached).
inline bool attach_cuda_thread(int device) {
    if (device < 0) return true;
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS) return false;
    if (!context) C10_CUDA_CHECK(cudaSetDevice(device));
    return true;
}

// The same for a teardown path (a destructor, a retirement on whatever thread asked): never throws, and a failure --
// the driver's query failing, a lost card refusing cudaSetDevice -- is said at error with `where`, never swallowed.
// It makes A context current when the thread has none (this card's, then); a thread already in CUDA keeps its own --
// the destructors' device guards select their own card (E31 audit).
inline void attach_cuda_thread_or_say(int device, const char* where) noexcept {
    try {
        if (!attach_cuda_thread(device))
            spdlog::error("[cuda-thread] {}: cuda:{} -- the driver's context query failed; teardown runs without one",
                          where, device);
    } catch (const std::exception& e) {
        try {
            spdlog::error("[cuda-thread] {}: cuda:{} -- no context could be made current ({}); teardown runs "
                          "without one", where, device, e.what());
        } catch (...) {}
    } catch (...) {
        try {
            spdlog::error("[cuda-thread] {}: cuda:{} -- no context could be made current; teardown runs without one",
                          where, device);
        } catch (...) {}
    }
}

}  // namespace foxburrow
