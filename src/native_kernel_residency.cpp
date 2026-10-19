#include "foxburrow/native_kernel_residency.hpp"

#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cupti.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <execinfo.h>
#include <fstream>
#include <cstring>
#include <mutex>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <unwind.h>
#include <vector>

namespace {

struct RegisteredKernel {
    void** module;
    const void* host;
    const char* name;
};

// One boot preload probe's driver log lines (foxburrow::native_preload_capture),
// held until the probe's own result says what they were: a probe that found no
// code for this card (expected of a function built for other architectures
// only) writes them at debug; any other result, or none, at their own level.
struct ProbeLine {
    bool error;
    std::string text;
};
thread_local std::vector<ProbeLine>* probe_lines = nullptr;
class PreloadProbe {
public:
    PreloadProbe() noexcept : outer_(probe_lines) { probe_lines = &lines_; }
    ~PreloadProbe() { release(); }
    PreloadProbe(const PreloadProbe&) = delete;
    PreloadProbe& operator=(const PreloadProbe&) = delete;
    // The probe's result: `missing_image` when its call reported no code for
    // this card. Its lines go at debug only if the driver said so itself too
    // (its CUDA_ERROR_NO_BINARY_FOR_GPU among them, or no lines at all): a JIT
    // failure answered with a like runtime code keeps its account visible.
    void finish(bool missing_image) noexcept {
        missing_image_ = missing_image &&
            (lines_.empty() || std::any_of(lines_.begin(), lines_.end(), [](const ProbeLine& line) {
                 return line.text.find("CUDA_ERROR_NO_BINARY_FOR_GPU") != std::string::npos;
             }));
        release();
    }
private:
    void release() noexcept {
        // (an inner probe still open: released, with this verdict, when the
        // destructor runs after it)
        if (probe_lines != &lines_) return;
        probe_lines = outer_;
        try {
            // (the process's default logger: the one the driver log callback
            // writes through)
            for (const auto& line : lines_)
                spdlog::log(missing_image_ ? spdlog::level::debug : line.error ? spdlog::level::err : spdlog::level::warn,
                            "[cuda-driver] {}", line.text);
        } catch (...) {}
        lines_.clear();
    }
    std::vector<ProbeLine>* outer_;
    std::vector<ProbeLine> lines_;
    bool missing_image_ = false;
};

constexpr std::size_t kAllocationRecords = 8192;
constexpr std::size_t kAllocationFrames = 32;
struct NativeAllocationRecord {
    const char* api = nullptr; // CUPTI documents functionName as a global constant.
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUmemoryPool pool = nullptr;
    std::uint64_t sequence = 0, elapsed_ns = 0;
    std::uint64_t bytes = 0, pitch = 0, height = 0, pointer = 0;
    std::uint32_t context_uid = 0, correlation = 0;
    CUresult result = CUDA_SUCCESS;
    bool freeing = false, host = false, runtime = false;
    std::size_t frame_count = 0;
    std::array<std::uintptr_t, kAllocationFrames> frames{};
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
    // Module-producing calls by CUPTI callback id: a module count that grows
    // without bound has to say which API is minting them.
    std::map<CUpti_CallbackId, std::uint64_t> module_sources;
    std::uint64_t traced_loaders = 0;
    CUpti_SubscriberHandle subscriber = nullptr;
    std::atomic<bool> incomplete{false};
    // Public allocation APIs only. Arena VMM commits and kernel launches do
    // not enter this diagnostic path. Storage is allocated before CUDA boot.
    std::mutex allocation_mutex;
    std::unique_ptr<NativeAllocationRecord[]> allocation_records;
    std::size_t allocation_read = 0, allocation_count = 0;
    std::uint64_t allocation_sequence = 0, allocation_dropped = 0;
    std::uint64_t allocation_reported_drops = 0;
    std::chrono::steady_clock::time_point allocation_started;
};

// Registration happens in dependency constructors before main and teardown
// happens after ordinary static destruction. Keep this registry alive through
// both boundaries, without depending on another translation unit's globals.
Registry& registry() {
    static Registry* const value = new Registry;
    return *value;
}

constexpr std::size_t kProfileBuffers = 64;
constexpr std::size_t kProfileBufferBytes = 256 * 1024;
constexpr std::size_t kProfileKernelNames = 4096;
constexpr std::uint64_t kProfileRecords = 10000000;
struct KernelProfile {
    struct Interval {
        std::uint64_t start_ns, end_ns;
        std::uint32_t device, stream;
    };
    struct Totals {
        std::uint64_t count = 0, total_ns = 0, max_ns = 0;
        std::uint64_t first_ns = 0, last_ns = 0;
    };
    std::mutex mutex;
    std::unique_ptr<std::uint8_t[]> buffers;
    std::unique_ptr<Interval[]> intervals;
    std::array<bool, kProfileBuffers> busy{};
    std::map<std::pair<std::uint32_t, std::string>, Totals> kernels;
    std::ofstream output;
    std::ofstream interval_output;
    std::uint64_t records = 0, omitted = 0, incomplete = 0, refused_buffers = 0, parse_errors = 0;
    // Flush uses a separate lock: completion callbacks acquire mutex above.
    std::mutex flush_mutex;
    std::condition_variable_any flush_wakeup;
    std::jthread flusher;
    std::uint64_t flush_calls = 0, flush_errors = 0;
    bool active = false;
};
KernelProfile& kernel_profile() {
    // CUPTI may return buffers during library teardown; callback state outlives it.
    static auto* state = new KernelProfile;
    return *state;
}

void CUPTIAPI request_kernel_buffer(std::uint8_t** buffer, std::size_t* size,
                                    std::size_t* max_records, CUpti_BufferCallbackRequestInfo*) noexcept {
    *buffer = nullptr;
    *size = 0;
    *max_records = 0;
    auto& state = kernel_profile();
    std::lock_guard lock(state.mutex);
    for (std::size_t i = 0; i < kProfileBuffers; ++i) {
        if (state.busy[i]) continue;
        state.busy[i] = true;
        *buffer = state.buffers.get() + i * kProfileBufferBytes;
        *size = kProfileBufferBytes;
        return;
    }
    ++state.refused_buffers;
}

void CUPTIAPI complete_kernel_buffer(std::uint8_t* buffer, std::size_t,
                                     std::size_t valid, CUpti_BufferCallbackCompleteInfo*) noexcept {
    auto& state = kernel_profile();
    std::lock_guard lock(state.mutex);
    try {
        CUpti_Activity* record = nullptr;
        CUptiResult result;
        while ((result = cuptiActivityGetNextRecord_v2(registry().subscriber, buffer, valid, &record)) == CUPTI_SUCCESS) {
            if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
            const auto& kernel = *reinterpret_cast<const CUpti_ActivityKernel12*>(record);
            if (kernel.start == 0 || kernel.end <= kernel.start) { ++state.incomplete; continue; }
            if (state.records >= kProfileRecords) { ++state.omitted; continue; }
            const char* name = kernel.name ? kernel.name : "<unnamed>";
            // Bound storage even for generated kernels with arbitrary names.
            const auto name_size = ::strnlen(name, 2049);
            if (name_size > 2048) { ++state.omitted; continue; }
            auto key = std::make_pair(kernel.deviceId, std::string(name, name_size));
            auto found = state.kernels.find(key);
            if (found == state.kernels.end()) {
                if (state.kernels.size() >= kProfileKernelNames) { ++state.omitted; continue; }
                found = state.kernels.try_emplace(std::move(key)).first;
            }
            auto& total = found->second;
            const auto elapsed = kernel.end - kernel.start;
            ++total.count;
            total.total_ns += elapsed;
            total.max_ns = std::max(total.max_ns, elapsed);
            total.first_ns = total.first_ns ? std::min(total.first_ns, kernel.start) : kernel.start;
            total.last_ns = std::max(total.last_ns, kernel.end);
            state.intervals[state.records] = {kernel.start, kernel.end,
                kernel.deviceId, kernel.streamId};
            ++state.records;
        }
        if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) ++state.parse_errors;
    } catch (...) {
        ++state.parse_errors;
    }
    const auto offset = static_cast<std::size_t>(buffer - state.buffers.get());
    if (offset < kProfileBuffers * kProfileBufferBytes && offset % kProfileBufferBytes == 0)
        state.busy[offset / kProfileBufferBytes] = false;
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

_Unwind_Reason_Code allocation_frame(_Unwind_Context* context, void* opaque) noexcept {
    auto& record = *static_cast<NativeAllocationRecord*>(opaque);
    if (record.frame_count == record.frames.size()) return _URC_END_OF_STACK;
    const auto pc = static_cast<std::uintptr_t>(_Unwind_GetIP(context));
    if (pc) record.frames[record.frame_count++] = pc;
    return _URC_NO_REASON;
}

template<class Params>
void allocation_request(const CUpti_CallbackData& call, NativeAllocationRecord& record) {
    const auto& params = *static_cast<const Params*>(call.functionParams);
    record.bytes = params.bytesize;
    if (record.result == CUDA_SUCCESS && params.dptr) record.pointer = *params.dptr;
    if constexpr (requires { params.hStream; }) record.stream = params.hStream;
    if constexpr (requires { params.pool; }) record.pool = params.pool;
}

template<class Params>
void pitched_request(const CUpti_CallbackData& call, NativeAllocationRecord& record) {
    const auto& params = *static_cast<const Params*>(call.functionParams);
    record.bytes = static_cast<std::uint64_t>(params.WidthInBytes) * params.Height;
    record.height = params.Height;
    if (record.result == CUDA_SUCCESS) {
        if (params.dptr) record.pointer = *params.dptr;
        if (params.pPitch) record.pitch = *params.pPitch;
    }
}

template<class Params>
void free_request(const CUpti_CallbackData& call, NativeAllocationRecord& record) {
    const auto& params = *static_cast<const Params*>(call.functionParams);
    record.freeing = true;
    record.pointer = params.dptr;
    if constexpr (requires { params.hStream; }) record.stream = params.hStream;
}

template<class Params>
void host_allocation_request(const CUpti_CallbackData& call, NativeAllocationRecord& record) {
    const auto& params = *static_cast<const Params*>(call.functionParams);
    record.host = true;
    record.bytes = params.bytesize;
    if (record.result == CUDA_SUCCESS && params.pp)
        record.pointer = reinterpret_cast<std::uintptr_t>(*params.pp);
}

template<class Params>
void host_registration_request(const CUpti_CallbackData& call, NativeAllocationRecord& record) {
    const auto& params = *static_cast<const Params*>(call.functionParams);
    record.host = true;
    record.bytes = params.bytesize;
    record.pointer = reinterpret_cast<std::uintptr_t>(params.p);
}

void enqueue_allocation(Registry& state, const CUpti_CallbackData& call,
                        NativeAllocationRecord& record) {
    record.api = call.functionName;
    record.context = call.context;
    record.context_uid = call.contextUid;
    record.correlation = call.correlationId;
    record.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - state.allocation_started).count();
    // Capture raw return addresses only. Symbol lookup and logging occur after
    // the callback; unwinding is primed before subscription and CUDA startup.
    _Unwind_Backtrace(allocation_frame, &record);
    std::lock_guard lock(state.allocation_mutex);
    record.sequence = ++state.allocation_sequence;
    if (state.allocation_count == kAllocationRecords) {
        ++state.allocation_dropped;
        return;
    }
    state.allocation_records[(state.allocation_read + state.allocation_count) %
                             kAllocationRecords] = record;
    ++state.allocation_count;
}

bool allocation_event(Registry& state, CUpti_CallbackId id,
    const CUpti_CallbackData& call) {
    NativeAllocationRecord record{};
    record.result = *static_cast<const CUresult*>(call.functionReturnValue);
    switch (id) {
    case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc:
        allocation_request<cuMemAlloc_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2:
        allocation_request<cuMemAlloc_v2_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch:
        pitched_request<cuMemAllocPitch_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2:
        pitched_request<cuMemAllocPitch_v2_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged:
        allocation_request<cuMemAllocManaged_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync:
        allocation_request<cuMemAllocAsync_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz:
        allocation_request<cuMemAllocAsync_ptsz_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync:
        allocation_request<cuMemAllocFromPoolAsync_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz:
        allocation_request<cuMemAllocFromPoolAsync_ptsz_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemFree:
        free_request<cuMemFree_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2:
        free_request<cuMemFree_v2_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync:
        free_request<cuMemFreeAsync_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz:
        free_request<cuMemFreeAsync_ptsz_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost:
        host_allocation_request<cuMemAllocHost_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost_v2:
        host_allocation_request<cuMemAllocHost_v2_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemHostAlloc:
        host_allocation_request<cuMemHostAlloc_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister:
        host_registration_request<cuMemHostRegister_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister_v2:
        host_registration_request<cuMemHostRegister_v2_params>(call, record); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemFreeHost:
        record.host = record.freeing = true;
        record.pointer = reinterpret_cast<std::uintptr_t>(
            static_cast<const cuMemFreeHost_params*>(call.functionParams)->p); break;
    case CUPTI_DRIVER_TRACE_CBID_cuMemHostUnregister:
        record.host = record.freeing = true;
        record.pointer = reinterpret_cast<std::uintptr_t>(
            static_cast<const cuMemHostUnregister_params*>(call.functionParams)->p); break;
    default: return false;
    }
    // Successful public allocations are already owned and accounted by their
    // callers.  Stack-unwinding every success serialized the CUDA hot path and
    // produced enough diagnostic I/O to miss the workload deadline.  Retain
    // full call-site evidence only for failures, where it is actionable.
    if (record.result != CUDA_SUCCESS) enqueue_allocation(state, call, record);
    return true;
}

void runtime_host_event(Registry& state, CUpti_CallbackId id,
                        const CUpti_CallbackData& call) {
    NativeAllocationRecord record{};
    record.runtime = record.host = true;
    record.result = static_cast<CUresult>(*static_cast<const cudaError_t*>(call.functionReturnValue));
    switch (id) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020: {
        const auto& params = *static_cast<const cudaMallocHost_v3020_params*>(call.functionParams);
        record.bytes = params.size;
        if (record.result == CUDA_SUCCESS && params.ptr)
            record.pointer = reinterpret_cast<std::uintptr_t>(*params.ptr);
        break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020: {
        const auto& params = *static_cast<const cudaHostAlloc_v3020_params*>(call.functionParams);
        record.bytes = params.size;
        if (record.result == CUDA_SUCCESS && params.pHost)
            record.pointer = reinterpret_cast<std::uintptr_t>(*params.pHost);
        break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaHostRegister_v4000: {
        const auto& params = *static_cast<const cudaHostRegister_v4000_params*>(call.functionParams);
        record.bytes = params.size;
        record.pointer = reinterpret_cast<std::uintptr_t>(params.ptr);
        break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020:
        record.freeing = true;
        record.pointer = reinterpret_cast<std::uintptr_t>(
            static_cast<const cudaFreeHost_v3020_params*>(call.functionParams)->ptr); break;
    case CUPTI_RUNTIME_TRACE_CBID_cudaHostUnregister_v4000:
        record.freeing = true;
        record.pointer = reinterpret_cast<std::uintptr_t>(
            static_cast<const cudaHostUnregister_v4000_params*>(call.functionParams)->ptr); break;
    default: return;
    }
    if (record.result != CUDA_SUCCESS) enqueue_allocation(state, call, record);
}

void report_native_allocations() {
    auto& state = registry();
    std::array<NativeAllocationRecord, 64> records;
    std::size_t report_budget = kAllocationRecords;
    while (report_budget) {
        std::size_t count = 0;
        std::uint64_t dropped = 0;
        {
            std::lock_guard lock(state.allocation_mutex);
            count = std::min({records.size(), state.allocation_count, report_budget});
            for (std::size_t i = 0; i < count; ++i) {
                records[i] = state.allocation_records[state.allocation_read];
                state.allocation_read = (state.allocation_read + 1) % kAllocationRecords;
            }
            state.allocation_count -= count;
            dropped = state.allocation_dropped - state.allocation_reported_drops;
            state.allocation_reported_drops = state.allocation_dropped;
        }
        if (dropped) spdlog::warn("[native-allocation] lost {} events: bounded diagnostic buffer full", dropped);
        if (!count) break;
        report_budget -= count;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& record = records[i];
            int device = -1;
            {
                std::lock_guard lock(state.mutex);
                if (const auto found = state.context_devices.find(record.context);
                    found != state.context_devices.end()) device = found->second;
            }
            std::string callers;
            for (std::size_t frame = 0; frame < record.frame_count; ++frame) {
                Dl_info info{};
                const auto pc = record.frames[frame];
                if (::dladdr(reinterpret_cast<const void*>(pc), &info) && info.dli_fname) {
                    const std::string_view file(info.dli_fname);
                    if (file.find("libcupti") != std::string_view::npos ||
                        file.find("libcuda.so") != std::string_view::npos) continue;
                    // Ignore only this recorder's own first stack frame. Keep
                    // executable callers: they distinguish owned NVENC buffers.
                    if (frame == 0) continue;
                    callers += fmt::format("{}{}+0x{:x}({})", callers.empty() ? "" : " <- ",
                        file, pc - reinterpret_cast<std::uintptr_t>(info.dli_fbase),
                        info.dli_sname ? info.dli_sname : "?");
                } else callers += fmt::format("{}0x{:x}", callers.empty() ? "" : " <- ", pc);
            }
            spdlog::info("[native-allocation] seq={} elapsed-ns={} cuda:{} context={} uid={} correlation={} "
                         "domain={} api={} host={} free={} requested-bytes={} returned-pitch={} height={} pointer=0x{:x} "
                         "stream={} pool={} result={} callers=[{}]",
                         record.sequence, record.elapsed_ns, device,
                         static_cast<void*>(record.context), record.context_uid, record.correlation,
                         record.runtime ? "runtime" : "driver", record.api ? record.api : "?",
                         record.host, record.freeing, record.bytes, record.pitch,
                         record.height, record.pointer, static_cast<void*>(record.stream),
                         static_cast<void*>(record.pool), static_cast<int>(record.result), callers);
        }
    }
}

void CUPTIAPI module_event(void* userdata, CUpti_CallbackDomain domain,
    CUpti_CallbackId id, const void* raw) noexcept {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API && domain != CUPTI_CB_DOMAIN_RUNTIME_API) return;
    const auto& call = *static_cast<const CUpti_CallbackData*>(raw);
    if (call.callbackSite != CUPTI_API_EXIT || !call.functionReturnValue) return;
    auto& state = *static_cast<Registry*>(userdata);
    try {
        if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
            runtime_host_event(state, id, call);
            return;
        }
        if (allocation_event(state, id, call)) return;
        if (*static_cast<const CUresult*>(call.functionReturnValue) != CUDA_SUCCESS) return;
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
            if (found == state.modules.end()) {
                state.modules.emplace(module, Registry::NativeModule{call.context, library, state.next_serial++});
                ++state.module_sources[id];
                // Name the first few runtime (non-library) loaders once the
                // boot inventory is sealed: backtrace only, no CUDA calls.
                if (!library && state.modules.size() > 2000 && state.traced_loaders < 4) {
                    ++state.traced_loaders;
                    void* frames[40];
                    const int depth = ::backtrace(frames, 40);
                    char** names = ::backtrace_symbols(frames, depth);
                    std::string text;
                    for (int f = 0; names && f < depth; ++f) { text += "\n    "; text += names[f]; }
                    std::free(names);
                    spdlog::warn("[native-code] runtime module load cbid={} module#{}:{}", id, state.modules.size(), text);
                }
            }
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
    std::string unavailable_names;   // (the first few)
    std::size_t named = 0;
    auto reported = std::chrono::steady_clock::now();
    const auto load_module = [&](CUmodule module) {
        unsigned count = 0;
        checked(cuModuleGetFunctionCount(&count, module), "module function count");
        std::vector<CUfunction> functions(count);
        if (count) checked(cuModuleEnumerateFunctions(functions.data(), count, module), "module function enumeration");
        for (const auto function : functions) {
            if (!functions_seen.insert(function).second) continue;
            CUresult result;
            {
                PreloadProbe probe;
                result = cuFuncLoad(function);
                probe.finish(result == CUDA_ERROR_NO_BINARY_FOR_GPU);
            }
            if (result == CUDA_ERROR_NO_BINARY_FOR_GPU) {
                ++unavailable;
                const char* name = nullptr;
                if (named < 4 && cuFuncGetName(&name, function) == CUDA_SUCCESS && name) {
                    unavailable_names += (named++ ? "; " : "") + std::string(name);
                }
            } else {
                checked(result, "driver function load");
            }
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
            CUresult result;
            {
                PreloadProbe probe;
                result = cuLibraryGetModule(&module, library);
                probe.finish(result == CUDA_ERROR_NO_BINARY_FOR_GPU);
            }
            if (result == CUDA_ERROR_NO_BINARY_FOR_GPU) { ++unavailable; continue; }
            checked(result, "library module loading");
            load_module(module);
        }
        for (const auto module : modules) load_module(module);
        // Resolving a library can reveal additional modules. Reach a fixed
        // point before the caller measures and publishes physical capacity.
    }
    spdlog::info("[native-code] cuda:{} driver-functions={} libraries={} context-modules={} "
                 "unavailable-on-card={} unavailable-names=[{}] prepared before budget seal",
                 device, functions_seen.size(), libraries_seen.size(), modules_seen.size(), unavailable,
                 unavailable_names);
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
    report_native_allocations();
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
        std::string sources;
        for (const auto& [cbid, count] : state.module_sources) sources += " cbid" + std::to_string(cbid) + "=" + std::to_string(count);
        spdlog::info("[native-code] module sources:{}", sources);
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
        state.allocation_records = std::make_unique<NativeAllocationRecord[]>(kAllocationRecords);
        state.allocation_started = std::chrono::steady_clock::now();
        NativeAllocationRecord prime{};
        _Unwind_Backtrace(allocation_frame, &prime);
        spdlog::info("[native-allocation] installed bounded failed-allocation diagnostics: {} records, {} bytes; "
                     "successful allocation calls stay off the diagnostic hot path",
                     kAllocationRecords, kAllocationRecords * sizeof(NativeAllocationRecord));
        CUpti_SubscriberParams subscription{};
        subscription.structSize = CUpti_SubscriberParams_STRUCT_SIZE;
        subscription.subscriberName = "foxburrow native residency";
        subscription.allowMultipleSubscribers = 1;
        checked(cuptiSubscribe_v2(&state.subscriber, module_event, &state,
                                 &subscription), "subscription");
        for (const auto id : {CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,
             CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData, CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx,
             CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary, CUPTI_DRIVER_TRACE_CBID_cuModuleUnload,
             CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData, CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile,
             CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload, CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule})
            checked(cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id), "callback enable");
        for (const auto id : {CUPTI_DRIVER_TRACE_CBID_cuMemAlloc,
             CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch,
             CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2, CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged,
             CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync, CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz,
             CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync, CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz,
             CUPTI_DRIVER_TRACE_CBID_cuMemFree, CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2,
             CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync, CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz,
             CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost, CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost_v2,
             CUPTI_DRIVER_TRACE_CBID_cuMemHostAlloc, CUPTI_DRIVER_TRACE_CBID_cuMemFreeHost,
             CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister, CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister_v2,
             CUPTI_DRIVER_TRACE_CBID_cuMemHostUnregister})
            checked(cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id), "allocation callback enable");
        for (const auto id : {CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020,
             CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020, CUPTI_RUNTIME_TRACE_CBID_cudaHostRegister_v4000,
             CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020, CUPTI_RUNTIME_TRACE_CBID_cudaHostUnregister_v4000})
            checked(cuptiEnableCallback(1, state.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, id), "host allocation callback enable");
    });
}

void start_native_kernel_profile(const std::string& path) {
    if (path.empty()) return;
    auto& state = kernel_profile();
    if (state.active) throw std::runtime_error("native kernel profile already enabled");
    state.output.open(path, std::ios::out | std::ios::trunc);
    if (!state.output) throw std::runtime_error("cannot open native kernel profile: " + path);
    state.interval_output.open(path + ".intervals.tsv", std::ios::out | std::ios::trunc);
    if (!state.interval_output) throw std::runtime_error("cannot open native kernel intervals: " + path);
    // Allocate the bounded timeline before boot accounting. Callback collection
    // never grows it; the same record ceiling governs aggregates and intervals.
    // Preserve stream identity so offline analysis can merge overlapping kernel
    // intervals instead of mistaking summed device time for wall-clock work.
    state.intervals = std::make_unique<KernelProfile::Interval[]>(kProfileRecords);
    state.buffers = std::make_unique<std::uint8_t[]>(kProfileBuffers * kProfileBufferBytes);
    auto subscriber = registry().subscriber;
    // Preallocate the entire bounded device pool before the boot budget seal.
    // This prevents profiling buffers from becoming unaccounted runtime growth.
    std::size_t bytes = 4 * 1024 * 1024, count = 8, size = sizeof(std::size_t);
    checked(cuptiActivitySetAttribute_v2(subscriber, CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE, &size, &bytes), "profile buffer size");
    checked(cuptiActivitySetAttribute_v2(subscriber, CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT, &size, &count), "profile pool limit");
    checked(cuptiActivitySetAttribute_v2(subscriber, CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE, &size, &count), "profile preallocation");
    checked(cuptiActivityRegisterCallbacks_v2(subscriber, request_kernel_buffer, complete_kernel_buffer), "profile callbacks");
    checked(cuptiActivityEnable_v2(subscriber, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, nullptr), "profile concurrent kernels");
    try {
        state.flusher = std::jthread([&state](std::stop_token stop) {
            std::unique_lock wait_lock(state.flush_mutex);
            while (!stop.stop_requested()) {
                state.flush_wakeup.wait_for(wait_lock, stop, std::chrono::milliseconds(500), [] { return false; });
                if (stop.stop_requested()) break;
                wait_lock.unlock();
                // Non-forced flush delivers completed activity buffers without
                // synchronizing CUDA. Otherwise CUPTI can retain full buffers
                // until shutdown and exhaust this deliberately bounded pool.
                const auto result = cuptiActivityFlushAll(0);
                {
                    std::lock_guard lock(state.mutex);
                    ++state.flush_calls;
                    if (result != CUPTI_SUCCESS) ++state.flush_errors;
                }
                wait_lock.lock();
            }
        });
    } catch (...) {
        (void)cuptiActivityDisable_v2(subscriber, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, nullptr);
        (void)cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        throw;
    }
    state.active = true;
    spdlog::warn("[kernel-profile] enabled diagnostic collection with 500ms asynchronous flush; timing includes tracing overhead and boot kernels; output={}", path);
}

void finish_native_kernel_profile() noexcept {
    auto& state = kernel_profile();
    if (!state.active) return;
    state.active = false;
    try {
        // No periodic flush may race disable/final flush or output traversal.
        state.flusher.request_stop();
        if (state.flusher.joinable()) state.flusher.join();
        checked(cuptiActivityDisable_v2(registry().subscriber, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, nullptr), "profile disable");
        checked(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "profile flush");
        std::size_t dropped = 0;
        checked(cuptiActivityGetNumDroppedRecords_v2(registry().subscriber, nullptr, 0, &dropped), "profile dropped records");
        std::lock_guard lock(state.mutex);
        state.output << "# records=" << state.records << " dropped=" << dropped
                     << " omitted=" << state.omitted << " incomplete=" << state.incomplete
                     << " refused_buffers=" << state.refused_buffers << " parse_errors=" << state.parse_errors
                     << " flush_calls=" << state.flush_calls << " flush_errors=" << state.flush_errors << '\n';
        state.output << "device\tcount\ttotal_ns\tmax_ns\tfirst_ns\tlast_ns\tkernel\n";
        for (const auto& [key, total] : state.kernels) {
            auto name = key.second;
            for (auto& ch : name) if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
            state.output << key.first << '\t' << total.count << '\t' << total.total_ns << '\t'
                         << total.max_ns << '\t' << total.first_ns << '\t' << total.last_ns << '\t' << name << '\n';
        }
        state.output.flush();
        if (!state.output) throw std::runtime_error("native kernel profile write failed");
        state.interval_output << "device\tstream\tstart_ns\tend_ns\n";
        for (std::uint64_t i = 0; i < state.records; ++i) {
            const auto& interval = state.intervals[i];
            state.interval_output << interval.device << '\t' << interval.stream << '\t'
                << interval.start_ns << '\t' << interval.end_ns << '\n';
        }
        state.interval_output.flush();
        if (!state.interval_output) throw std::runtime_error("native kernel interval write failed");
        spdlog::info("[kernel-profile] wrote {} kernel records in {} groups; dropped={} omitted={} incomplete={} refused-buffers={} parse-errors={} periodic-flushes={} flush-errors={}",
                     state.records, state.kernels.size(), dropped, state.omitted, state.incomplete, state.refused_buffers, state.parse_errors,
                     state.flush_calls, state.flush_errors);
    } catch (const std::exception& error) {
        spdlog::error("[kernel-profile] could not finalize: {}", error.what());
    } catch (...) {
        spdlog::error("[kernel-profile] could not finalize");
    }
}

void preload_registered_cuda_kernels(int device) {
    checked(cudaSetDevice(device), "device selection");
    initialize_planning_blaslt(device);
    auto& state = registry();
    std::unordered_set<const void*> visited;
    std::size_t loaded = 0, unsupported = 0;
    std::vector<std::string> unsupported_names;   // (the first few, for the summary)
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
            cudaError_t result;
            {
                PreloadProbe probe;
                result = cudaFuncGetAttributes(&attributes, kernel.host);
                probe.finish(result == cudaErrorInvalidDeviceFunction || result == cudaErrorNoKernelImageForDevice);
            }
            if (result == cudaSuccess) {
                ++loaded;
            } else if (result == cudaErrorInvalidDeviceFunction || result == cudaErrorNoKernelImageForDevice) {
                // A linked library can register kernels for other supported
                // architectures. Such kernels cannot execute on this card.
                ++unsupported;
                if (unsupported_names.size() < 4 && kernel.name) unsupported_names.emplace_back(kernel.name);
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
    // (unavailable: functions built for other architectures only, e.g. the
    // compute_120a SageAttention3 kernels on a 4070; never launched here)
    std::string names;
    for (const auto& name : unsupported_names) names += (names.empty() ? "" : "; ") + name;
    spdlog::info("[native-code] cuda:{} resident-functions={} unavailable-on-card={} unavailable-names=[{}] "
                 "elapsed={:.3f}s; "
                 "physical code storage included in following boot measurement",
                 device, loaded, unsupported, names, elapsed);
}

bool native_preload_capture(bool error, std::string_view text) noexcept {
    if (!probe_lines) return false;
    try {
        probe_lines->push_back({error, std::string(text)});
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace foxburrow
