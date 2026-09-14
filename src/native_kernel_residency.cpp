#include "foxburrow/native_kernel_residency.hpp"

#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cupti.h>
#include <cupti_driver_cbid.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <map>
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
    struct NativeModule { CUcontext context; CUlibrary library; std::uint64_t serial; };
    std::mutex mutex;
    std::vector<RegisteredKernel> kernels;
    std::map<CUmodule, NativeModule> modules;
    std::map<CUlibrary, std::uint64_t> libraries;
    std::map<CUcontext, int> context_devices;
    std::uint64_t next_serial = 1;
    std::uint64_t last_reported_serial = 0;
    std::uint64_t module_unloads = 0, library_unloads = 0;
    CUpti_SubscriberHandle subscriber = nullptr;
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

void checked(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* message = nullptr;
    (void)cuGetErrorString(result, &message);
    throw std::runtime_error(std::string("native CUDA preload ") + operation + ": " +
                             (message ? message : "unknown driver error"));
}

void checked(CUptiResult result, const char* operation) {
    if (result == CUPTI_SUCCESS) return;
    const char* message = nullptr;
    (void)cuptiGetResultString(result, &message);
    throw std::runtime_error(std::string("native CUDA inventory ") + operation + ": " +
                             (message ? message : "unknown callback error"));
}

void CUPTIAPI module_event(void* userdata, CUpti_CallbackDomain domain,
    CUpti_CallbackId id, const void* raw) noexcept {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
    const auto& call = *static_cast<const CUpti_CallbackData*>(raw);
    if (call.callbackSite != CUPTI_API_EXIT || !call.functionReturnValue ||
        *static_cast<const CUresult*>(call.functionReturnValue) != CUDA_SUCCESS) return;
    auto& state = *static_cast<Registry*>(userdata);
    try {
        // Copy only handles and scalar metadata. Callback argument storage
        // expires on return; CUDA APIs must never be called from this callback.
        std::lock_guard lock(state.mutex);
        CUmodule module = nullptr;
        CUlibrary library = nullptr;
        switch (id) {
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoad:
            module = *static_cast<const cuModuleLoad_params*>(call.functionParams)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData:
            module = *static_cast<const cuModuleLoadData_params*>(call.functionParams)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx:
            module = *static_cast<const cuModuleLoadDataEx_params*>(call.functionParams)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary:
            module = *static_cast<const cuModuleLoadFatBinary_params*>(call.functionParams)->module; break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule: {
            const auto& params = *static_cast<const cuLibraryGetModule_params*>(call.functionParams);
            module = *params.pMod; library = params.library;
            break;
        }
        case CUPTI_DRIVER_TRACE_CBID_cuModuleUnload:
            state.modules.erase(static_cast<const cuModuleUnload_params*>(call.functionParams)->hmod);
            ++state.module_unloads; ++state.next_serial;
            return;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData:
            library = *static_cast<const cuLibraryLoadData_params*>(call.functionParams)->library; break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile:
            library = *static_cast<const cuLibraryLoadFromFile_params*>(call.functionParams)->library; break;
        case CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload:
            library = static_cast<const cuLibraryUnload_params*>(call.functionParams)->library;
            state.libraries.erase(library);
            std::erase_if(state.modules, [library](const auto& entry) {
                return entry.second.library == library;
            });
            ++state.library_unloads; ++state.next_serial;
            return;
        default: return;
        }
        if (library && !state.libraries.contains(library))
            state.libraries.emplace(library, state.next_serial++);
        if (module) {
            const auto found = state.modules.find(module);
            if (found == state.modules.end())
                state.modules.emplace(module, Registry::NativeModule{call.context, library, state.next_serial++});
            else if (library) found->second.library = library;
        }
    } catch (...) {
        state.incomplete.store(true, std::memory_order_relaxed);
    }
}

void preload_driver_modules(int device) {
    auto& state = registry();
    CUcontext context = nullptr;
    checked(cuCtxGetCurrent(&context), "current context query");
    if (!context) throw std::runtime_error("native CUDA preload requires a current context");
    {
        std::lock_guard lock(state.mutex);
        state.context_devices[context] = device;
    }
    std::unordered_set<std::uint64_t> libraries_seen, modules_seen;
    std::unordered_set<CUfunction> functions_seen;
    std::size_t unavailable = 0;
    auto reported = std::chrono::steady_clock::now();
    const auto load_module = [&](CUmodule module) {
        unsigned count = 0;
        checked(cuModuleGetFunctionCount(&count, module), "module function count");
        std::vector<CUfunction> functions(count);
        if (count) checked(cuModuleEnumerateFunctions(functions.data(), count, module), "module function enumeration");
        for (const auto function : functions) {
            if (!functions_seen.insert(function).second) continue;
            const auto result = cuFuncLoad(function);
            if (result == CUDA_ERROR_NO_BINARY_FOR_GPU) ++unavailable;
            else checked(result, "driver function load");
            const auto now = std::chrono::steady_clock::now();
            if (now - reported >= std::chrono::seconds(5)) {
                spdlog::info("[native-code] cuda:{} driver-functions={} libraries={} modules={} loading",
                             device, functions_seen.size(), libraries_seen.size(), modules_seen.size());
                reported = now;
            }
        }
    };
    for (;;) {
        std::vector<CUlibrary> libraries;
        std::vector<CUmodule> modules;
        {
            std::lock_guard lock(state.mutex);
            if (!state.subscriber || state.incomplete.load(std::memory_order_relaxed))
                throw std::runtime_error("native CUDA module inventory is unavailable or incomplete");
            for (const auto& [library, serial] : state.libraries)
                if (libraries_seen.insert(serial).second) libraries.push_back(library);
            for (const auto& [module, info] : state.modules)
                if (info.context == context && modules_seen.insert(info.serial).second) modules.push_back(module);
        }
        if (libraries.empty() && modules.empty()) break;
        // Boot initialization is quiescent here and the native owning handles
        // remain alive. The registry lock is never held across driver calls.
        for (const auto library : libraries) {
            CUmodule module = nullptr;
            const auto result = cuLibraryGetModule(&module, library);
            if (result == CUDA_ERROR_NO_BINARY_FOR_GPU) { ++unavailable; continue; }
            checked(result, "library module loading");
            load_module(module);
        }
        for (const auto module : modules) load_module(module);
        // Resolving a library can reveal additional modules. Reach a fixed
        // point before the caller measures and publishes physical capacity.
    }
    spdlog::info("[native-code] cuda:{} driver-functions={} libraries={} context-modules={} "
                 "unavailable-on-card={} prepared before budget seal",
                 device, functions_seen.size(), libraries_seen.size(), modules_seen.size(), unavailable);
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

void report_native_module_inventory() noexcept try {
    struct ContextCount { int device; std::size_t live = 0, recent = 0; };
    std::map<CUcontext, ContextCount> contexts;
    std::size_t libraries = 0, recent_libraries = 0, modules = 0;
    std::uint64_t sequence = 0, module_unloads = 0, library_unloads = 0;
    bool incomplete = false;
    {
        auto& state = registry();
        std::lock_guard lock(state.mutex);
        sequence = state.next_serial - 1;
        if (sequence == state.last_reported_serial) return;
        libraries = state.libraries.size(); modules = state.modules.size();
        module_unloads = state.module_unloads; library_unloads = state.library_unloads;
        incomplete = state.incomplete.load(std::memory_order_relaxed);
        for (const auto& [library, serial] : state.libraries) {
            (void)library;
            if (serial > state.last_reported_serial) ++recent_libraries;
        }
        for (const auto& [module, info] : state.modules) {
            (void)module;
            auto [where, inserted] = contexts.try_emplace(info.context, ContextCount{-1});
            if (inserted)
                if (const auto known = state.context_devices.find(info.context); known != state.context_devices.end())
                    where->second.device = known->second;
            ++where->second.live;
            if (info.serial > state.last_reported_serial) ++where->second.recent;
        }
        state.last_reported_serial = sequence;
    }
    spdlog::info("[native-code] inventory sequence={} libraries={} new-libraries={} modules={} "
                 "module-unloads={} library-unloads={} incomplete={}",
                 sequence, libraries, recent_libraries, modules, module_unloads, library_unloads, incomplete);
    for (const auto& [context, count] : contexts) {
        (void)context;
        spdlog::info("[native-code] cuda:{} observed-modules={} new-modules={}",
                     count.device, count.live, count.recent);
    }
} catch (...) {
    // Diagnostics cannot affect registration, ownership or execution.
}

void install_native_module_inventory() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto& state = registry();
        checked(cuptiSubscribe(&state.subscriber, module_event, &state), "subscription");
        for (const auto id : {CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,
             CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx,
             CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary, CUPTI_DRIVER_TRACE_CBID_cuModuleUnload,
             CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile,
             CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule})
            checked(cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id), "callback enable");
    });
}

void preload_registered_cuda_kernels(int device) {
    checked(cudaSetDevice(device), "device selection");
    initialize_planning_blaslt(device);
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
    preload_driver_modules(device);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    spdlog::info("[native-code] cuda:{} resident-functions={} unavailable-on-card={} elapsed={:.3f}s; "
                 "physical code storage included in following boot measurement",
                 device, loaded, unsupported, elapsed);
}

} // namespace foxburrow
