#include "foxburrow/native_kernel_residency.hpp"

#include <cuda_runtime_api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

struct RegisteredKernel {
    void** module;
    const void* host;
    const char* name;
};

struct Registry {
    std::mutex mutex;
    std::vector<RegisteredKernel> kernels;
    std::atomic<bool> incomplete{false};
};

// Registration happens in dependency constructors before main and teardown
// happens after ordinary static destruction. Keep this registry alive through
// both boundaries, without depending on another translation unit's globals.
Registry& registry() {
    static Registry* const value = new Registry;
    return *value;
}

template<class Function>
Function runtime_symbol(const char* name) noexcept {
    auto* address = ::dlsym(RTLD_NEXT, name);
    if (!address) {
        std::fprintf(stderr, "native CUDA registration: cannot resolve %s\n", name);
        std::abort();
    }
    return reinterpret_cast<Function>(address);
}

using RegisterFunction = void (CUDARTAPI *)(void**, const char*, char*, const char*,
                                           int, uint3*, uint3*, dim3*, dim3*, int*);
using UnregisterModule = void (CUDARTAPI *)(void**);

void checked(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("native CUDA preload ") + operation + ": " +
                                 cudaGetErrorString(result));
}

} // namespace

// CUDA's generated host registration ABI is declared in crt/host_runtime.h.
// Forward every argument unchanged; only record the runtime's public host stub
// for the subsequent supported cudaFuncGetAttributes preload operation.
extern "C" __attribute__((visibility("default"), used))
void CUDARTAPI __cudaRegisterFunction(void** module, const char* host, char* device_function,
    const char* name, int thread_limit, uint3* tid, uint3* bid, dim3* block,
    dim3* grid, int* warp_size) {
    static const auto forward = runtime_symbol<RegisterFunction>("__cudaRegisterFunction");
    forward(module, host, device_function, name, thread_limit, tid, bid, block, grid, warp_size);
    auto& state = registry();
    try {
        std::lock_guard lock(state.mutex);
        state.kernels.push_back({module, host, name});
    } catch (...) {
        // Registration remains faithful even if recording fails. Startup then
        // refuses an incomplete inventory before its budget can be published.
        state.incomplete.store(true, std::memory_order_relaxed);
    }
}

extern "C" __attribute__((visibility("default"), used))
void CUDARTAPI __cudaUnregisterFatBinary(void** module) {
    static const auto forward = runtime_symbol<UnregisterModule>("__cudaUnregisterFatBinary");
    auto& state = registry();
    {
        std::lock_guard lock(state.mutex);
        std::erase_if(state.kernels, [module](const RegisteredKernel& kernel) {
            return kernel.module == module;
        });
    }
    forward(module);
}

namespace foxburrow {

void preload_registered_cuda_kernels(int device) {
    checked(cudaSetDevice(device), "device selection");
    auto& state = registry();
    std::unordered_set<const void*> visited;
    std::size_t loaded = 0, unsupported = 0;
    const auto started = std::chrono::steady_clock::now();
    auto reported = started;
    spdlog::info("[native-code] cuda:{} loading registered CUDA functions before budget seal", device);
    for (;;) {
        std::vector<RegisteredKernel> pending;
        {
            std::lock_guard lock(state.mutex);
            if (state.incomplete.load(std::memory_order_relaxed))
                throw std::runtime_error("native CUDA registration inventory is incomplete");
            pending.reserve(state.kernels.size() - std::min(state.kernels.size(), visited.size()));
            for (const auto& kernel : state.kernels)
                if (visited.insert(kernel.host).second) pending.push_back(kernel);
        }
        if (pending.empty()) break;
        for (const auto& kernel : pending) {
            cudaFuncAttributes attributes{};
            const auto result = cudaFuncGetAttributes(&attributes, kernel.host);
            if (result == cudaSuccess) {
                ++loaded;
            } else if (result == cudaErrorInvalidDeviceFunction || result == cudaErrorNoKernelImageForDevice) {
                // A linked library can register kernels for other supported
                // architectures. Such kernels cannot execute on this card.
                ++unsupported;
                (void)cudaGetLastError();
            } else {
                throw std::runtime_error("native CUDA preload failed on cuda:" + std::to_string(device) +
                    " for " + (kernel.name ? kernel.name : "unnamed kernel") + ": " +
                    cudaGetErrorString(result));
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - reported >= std::chrono::seconds(5)) {
                spdlog::info("[native-code] cuda:{} loaded={} unavailable-on-card={} discovered={}",
                             device, loaded, unsupported, visited.size());
                reported = now;
            }
        }
        // Library initialization may register more native functions while
        // resolving the first batch. Drain those before measuring capacity.
    }
    if (!loaded)
        throw std::runtime_error("native CUDA preload found no usable registered functions; registration interception failed");
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    spdlog::info("[native-code] cuda:{} resident-functions={} unavailable-on-card={} elapsed={:.3f}s; "
                 "physical code storage included in following boot measurement",
                 device, loaded, unsupported, elapsed);
}

} // namespace foxburrow
