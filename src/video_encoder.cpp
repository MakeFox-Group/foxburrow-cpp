// GPU-resident H.264 encoder: torch CUDA tensor -> NVENC -> in-memory faststart MP4.
//
// Hard requirement: raw pixels never cross PCIe. The frames stay in VRAM, a CUDA
// kernel converts them to NV12 in place, NVENC reads that surface directly as a
// registered CUDA device pointer, and the only host-bound traffic is the encoded
// bitstream.
//
// Three things in here are subtle enough to be worth reading before touching:
//
//  1. CUDA CONTEXT. We hand NVENC the device's PRIMARY context obtained via
//     cuDevicePrimaryCtxRetain, NOT a fresh cuCtxCreate context like the NVIDIA
//     samples do. libtorch uses the CUDA *runtime* API, which always operates on
//     the primary context; a device pointer from a torch tensor is only meaningful
//     there. Give NVENC a different context and it happily encodes garbage.
//
//  2. COLOUR. We do RGB->NV12 ourselves (src/rgb_to_nv12.cu) in BT.709 LIMITED
//     range and tag the VUI to match. NVENC's own ABGR input path uses a fixed,
//     non-selectable matrix which disagrees with whatever we tag — that mismatch
//     is the classic washed-out NVENC output.
//
//  3. SESSION LIMIT. GeForce parts cap concurrent NVENC sessions per SYSTEM
//     (8 at the time of writing). Exhaustion surfaces as NV_ENC_ERR_OUT_OF_MEMORY,
//     which reads like a VRAM bug and sends you hunting in the wrong place. We
//     gate openings behind a process-wide counting semaphore and log the case
//     distinctly if it ever does slip through.

#include "foxburrow/failure_throw.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/size_class.hpp"
#include <climits>

#include <cassert>
#include <cuda_runtime.h>
#include "foxburrow/runtime_tuning.hpp"   // [defaults] nvenc_max_sessions (INI, not env)
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/native_kernel_residency.hpp"
#include "foxburrow/owned_tasks.hpp"
#include "foxburrow/scheduler_driver.hpp"

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// minimp4 is a single-header library; exactly one TU must instantiate it.
// It leaks a handful of short macros (ERR, ATOM, WRITE_4, ...) at file scope, so
// nothing below should reuse those names.
#define MINIMP4_IMPLEMENTATION
#include "minimp4.h"
#include <fdk-aac/aacenc_lib.h>
#include "nvEncodeAPI.h"

namespace foxburrow {

// Implemented in src/rgb_to_nv12.cu. Declared here rather than in a shared header
// so that the .cu stays free of any libtorch include.
enum RgbSrcDtype : int { kRgbU8 = 0, kRgbF16 = 1, kRgbBF16 = 2, kRgbF32 = 3 };
enum RgbLayout : int { kLayoutNHWC = 0, kLayoutNCHW = 1 };
int rgb_to_nv12_launch(const void* src,
                       int dtype,
                       int layout,
                       int width,
                       int height,
                       int surface_height,
                       void* nv12,
                       std::size_t pitch,
                       cudaStream_t stream);
int rgb_moments_launch(const void* src, int dtype, std::size_t count, double* state, cudaStream_t stream);

namespace {
// The least standard deviation (samples in [0,1]) a clip may have and be encoded: below it the clip is one flat
// colour (exactly constant is 0; the bound also takes a constant under rounding noise).
constexpr double kLeastClipDeviation = 0.002;

// ---------------------------------------------------------------------------
// CUDA driver API, resolved at runtime
// ---------------------------------------------------------------------------
//
// We need the driver API (primary-context retain, cuMemAlloc) but we do NOT
// want to add -lcuda to the link line: build hosts may only have the CUDA stub.
// libtorch_cuda already pulls libcuda.so.1 into the process, so RTLD_DEFAULT
// normally finds everything; we dlopen as a fallback.
//
// Note the explicit _v2 suffixes: cuda.h #defines the unsuffixed names onto the
// versioned entry points, and the v1 symbols that still live in libcuda have
// different (32-bit pointer) signatures. dlsym does no such rewriting.

struct DriverApi {
    CUresult (*Init)(unsigned int) = nullptr;
    CUresult (*DeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*PrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*PrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*CtxPushCurrent)(CUcontext) = nullptr;
    CUresult (*CtxPopCurrent)(CUcontext*) = nullptr;
    CUresult (*MemAlloc)(CUdeviceptr*, std::size_t) = nullptr;
    CUresult (*MemFree)(CUdeviceptr) = nullptr;
    CUresult (*GetErrorString)(CUresult, const char**) = nullptr;

    bool ok = false;
    std::string why;
};

template <typename Fn>
bool resolve(void* handle, const char* name, Fn& out) {
    void* sym = ::dlsym(RTLD_DEFAULT, name);
    if (!sym && handle) sym = ::dlsym(handle, name);
    out = reinterpret_cast<Fn>(sym);
    return out != nullptr;
}

const DriverApi& driver_api() {
    static const DriverApi api = [] {
        DriverApi a;
        void* h = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        const char* missing = nullptr;
        auto need = [&](const char* name, auto& slot) {
            if (!resolve(h, name, slot) && !missing) missing = name;
        };
        need("cuInit", a.Init);
        need("cuDeviceGet", a.DeviceGet);
        need("cuDevicePrimaryCtxRetain", a.PrimaryCtxRetain);
        need("cuDevicePrimaryCtxRelease_v2", a.PrimaryCtxRelease);
        need("cuCtxPushCurrent_v2", a.CtxPushCurrent);
        need("cuCtxPopCurrent_v2", a.CtxPopCurrent);
        need("cuMemAlloc_v2", a.MemAlloc);
        need("cuMemFree_v2", a.MemFree);
        // Error strings are nice-to-have, never fatal.
        resolve(h, "cuGetErrorString", a.GetErrorString);

        if (missing) {
            a.why = std::string("CUDA driver symbol not found: ") + missing;
            return a;
        }
        a.ok = true;
        return a;
    }();
    return api;
}

std::string cu_err(CUresult r) {
    const DriverApi& api = driver_api();
    const char* s = nullptr;
    if (api.GetErrorString) api.GetErrorString(r, &s);
    return s ? std::string(s) : ("CUresult " + std::to_string(static_cast<int>(r)));
}

// (a driver status is thrown with its code, as a runtime one is: the driver's codes share the runtime's numbers;
// the text is the driver's own)
void cu_check(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS)
        throw_cuda_error(static_cast<int>(r), std::string("video_encoder: ") + what + " failed", cu_err(r).c_str());
}

// ---------------------------------------------------------------------------
// NVENC entry points, resolved at runtime
// ---------------------------------------------------------------------------
//
// We never link -lnvidia-encode: it ships with the driver, not the toolkit, so a
// build box (or a CPU-only container) legitimately may not have it. Everything is
// dlopen'd and gated so callers can degrade instead of failing to start.

struct NvencApi {
    void* handle = nullptr;
    NV_ENCODE_API_FUNCTION_LIST fn{};
    bool ok = false;
    std::string why;
};

const NvencApi& nvenc_api() {
    static const NvencApi api = [] {
        NvencApi a;
        a.handle = ::dlopen("libnvidia-encode.so.1", RTLD_NOW);
        if (!a.handle) {
            a.why = std::string("dlopen(libnvidia-encode.so.1) failed: ") + (::dlerror() ? ::dlerror() : "?");
            spdlog::info("nvenc: unavailable — {}", a.why);
            return a;
        }

        using CreateInstanceFn = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
        using MaxVersionFn = NVENCSTATUS(NVENCAPI*)(uint32_t*);
        auto create = reinterpret_cast<CreateInstanceFn>(::dlsym(a.handle, "NvEncodeAPICreateInstance"));
        auto max_ver = reinterpret_cast<MaxVersionFn>(::dlsym(a.handle, "NvEncodeAPIGetMaxSupportedVersion"));
        if (!create || !max_ver) {
            a.why = "libnvidia-encode.so.1 is missing NvEncodeAPICreateInstance / "
                    "NvEncodeAPIGetMaxSupportedVersion";
            spdlog::warn("nvenc: {}", a.why);
            return a;
        }

        // Version gate. The driver packs the supported version as
        // (major << 4) | minor — a DIFFERENT packing from NVENCAPI_VERSION, which
        // is what trips people up here. Refuse to proceed against an older driver
        // rather than passing it structs whose layout it does not know.
        uint32_t driver_version = 0;
        const uint32_t header_version = (NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION;
        NVENCSTATUS st = max_ver(&driver_version);
        if (st != NV_ENC_SUCCESS) {
            a.why = "NvEncodeAPIGetMaxSupportedVersion failed";
            spdlog::warn("nvenc: {}", a.why);
            return a;
        }
        if (driver_version < header_version) {
            a.why = "driver NVENC API " + std::to_string(driver_version >> 4) + "." +
                    std::to_string(driver_version & 0xf) + " is older than the headers we were built " +
                    "against (" + std::to_string(NVENCAPI_MAJOR_VERSION) + "." +
                    std::to_string(NVENCAPI_MINOR_VERSION) + "); update the driver";
            spdlog::warn("nvenc: {}", a.why);
            return a;
        }

        a.fn.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        st = create(&a.fn);
        if (st != NV_ENC_SUCCESS) {
            a.why = "NvEncodeAPICreateInstance failed (status " + std::to_string(static_cast<int>(st)) + ")";
            spdlog::warn("nvenc: {}", a.why);
            return a;
        }

        if (!driver_api().ok) {
            a.why = driver_api().why;
            spdlog::warn("nvenc: {}", a.why);
            return a;
        }

        a.ok = true;
        spdlog::info("nvenc: ready (API {}.{}, driver max {}.{})",
                     NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION,
                     driver_version >> 4, driver_version & 0xf);
        return a;
    }();
    return api;
}

std::string nv_err(void* encoder, NVENCSTATUS st) {
    const NvencApi& api = nvenc_api();
    std::string msg = "NVENCSTATUS " + std::to_string(static_cast<int>(st));
    if (encoder && api.fn.nvEncGetLastErrorString) {
        const char* s = api.fn.nvEncGetLastErrorString(encoder);
        // SANITIZE. After a failed call the driver's last-error buffer can be
        // straight garbage (measured: a failed InitializeEncoder produced
        // binary junk that went verbatim into the log and over the wire to the
        // bot). Take printable ASCII only, bounded, and drop the rest.
        if (s != nullptr) {
            std::string clean;
            for (int i = 0; i < 256 && s[i] != '\0'; ++i) {
                const unsigned char c = static_cast<unsigned char>(s[i]);
                if (c >= 0x20 && c < 0x7F) clean += static_cast<char>(c);
                else break;   // first non-printable byte = end of trustworthy text
            }
            if (!clean.empty()) msg += ": " + clean;
        }
    }
    return msg;
}

const char* nv_status_name(NVENCSTATUS st) {
    switch (st) {
        case NV_ENC_ERR_NO_ENCODE_DEVICE: return "NV_ENC_ERR_NO_ENCODE_DEVICE";
        case NV_ENC_ERR_UNSUPPORTED_DEVICE: return "NV_ENC_ERR_UNSUPPORTED_DEVICE";
        case NV_ENC_ERR_INVALID_ENCODERDEVICE: return "NV_ENC_ERR_INVALID_ENCODERDEVICE";
        case NV_ENC_ERR_INVALID_DEVICE: return "NV_ENC_ERR_INVALID_DEVICE";
        case NV_ENC_ERR_DEVICE_NOT_EXIST: return "NV_ENC_ERR_DEVICE_NOT_EXIST";
        case NV_ENC_ERR_INVALID_PTR: return "NV_ENC_ERR_INVALID_PTR";
        case NV_ENC_ERR_INVALID_EVENT: return "NV_ENC_ERR_INVALID_EVENT";
        case NV_ENC_ERR_INVALID_PARAM: return "NV_ENC_ERR_INVALID_PARAM";
        case NV_ENC_ERR_INVALID_CALL: return "NV_ENC_ERR_INVALID_CALL";
        case NV_ENC_ERR_OUT_OF_MEMORY: return "NV_ENC_ERR_OUT_OF_MEMORY";
        case NV_ENC_ERR_ENCODER_NOT_INITIALIZED: return "NV_ENC_ERR_ENCODER_NOT_INITIALIZED";
        case NV_ENC_ERR_UNSUPPORTED_PARAM: return "NV_ENC_ERR_UNSUPPORTED_PARAM";
        case NV_ENC_ERR_LOCK_BUSY: return "NV_ENC_ERR_LOCK_BUSY";
        case NV_ENC_ERR_NOT_ENOUGH_BUFFER: return "NV_ENC_ERR_NOT_ENOUGH_BUFFER";
        case NV_ENC_ERR_INVALID_VERSION: return "NV_ENC_ERR_INVALID_VERSION";
        case NV_ENC_ERR_MAP_FAILED: return "NV_ENC_ERR_MAP_FAILED";
        case NV_ENC_ERR_NEED_MORE_INPUT: return "NV_ENC_ERR_NEED_MORE_INPUT";
        case NV_ENC_ERR_ENCODER_BUSY: return "NV_ENC_ERR_ENCODER_BUSY";
        case NV_ENC_ERR_EVENT_NOT_REGISTERD: return "NV_ENC_ERR_EVENT_NOT_REGISTERD";
        case NV_ENC_ERR_GENERIC: return "NV_ENC_ERR_GENERIC";
        case NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY: return "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY";
        case NV_ENC_ERR_UNIMPLEMENTED: return "NV_ENC_ERR_UNIMPLEMENTED";
        case NV_ENC_ERR_RESOURCE_REGISTER_FAILED: return "NV_ENC_ERR_RESOURCE_REGISTER_FAILED";
        case NV_ENC_ERR_RESOURCE_NOT_REGISTERED: return "NV_ENC_ERR_RESOURCE_NOT_REGISTERED";
        case NV_ENC_ERR_RESOURCE_NOT_MAPPED: return "NV_ENC_ERR_RESOURCE_NOT_MAPPED";
        case NV_ENC_ERR_NEED_MORE_OUTPUT: return "NV_ENC_ERR_NEED_MORE_OUTPUT";
        default: return "NV_ENC_ERR_UNKNOWN";
    }
}

// `video`, when given, is the user's video the call was made for ("1536x1280 at 24 fps"). NVENC's
// refusal of its settings (NV_ENC_ERR_INVALID_PARAM: a frame size below its minimum, measured on prod
// 2026-12-16) is said as such: VideoEncoderRefused, an invalid request,
// never retried (the same video is refused the same way on every attempt). Every other status keeps its
// plain form and is retried as before, UNSUPPORTED_PARAM and UNIMPLEMENTED included: those say what one
// card's NVENC generation lacks, and another card may have it.
void nv_check(void* encoder, NVENCSTATUS st, const char* what, const std::string& video = {}) {
    if (st == NV_ENC_SUCCESS) return;
    const bool refused = st == NV_ENC_ERR_INVALID_PARAM;
    const std::string detail = std::string(what) + ": " + nv_status_name(st) + ", " + nv_err(encoder, st);
    if (refused && !video.empty())
        throw JobFailure(ErrorReason::VideoEncoderRefused,
                         "video_encoder: the video encoder refused a video of " + video + " (" + detail + ")");
    throw LibraryFailure(Library::Nvenc, st, std::string("video_encoder: ") + what + " failed: " + nv_status_name(st)
                                                 + ", " + nv_err(encoder, st));
}

// ---------------------------------------------------------------------------
// Process-wide NVENC session gate
// ---------------------------------------------------------------------------
//
// GeForce silicon caps concurrent encode sessions per SYSTEM (8 today). Blowing
// through that returns NV_ENC_ERR_OUT_OF_MEMORY from NvEncOpenEncodeSessionEx,
// which looks exactly like a VRAM problem and is a great way to waste an
// afternoon. We keep our own count below the cap so the failure simply cannot
// happen during boot initialization. Runtime jobs borrow retained pool entries.
class SessionGate {
public:
    static SessionGate& instance() {
        static SessionGate g;
        return g;
    }

    void acquire() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!cv_.wait_for(lk, std::chrono::seconds(120), [&] { return in_use_ < limit_; })) {
            throw std::runtime_error("video_encoder: timed out waiting for a free NVENC session slot (limit " +
                                     std::to_string(limit_) + ")");
        }
        ++in_use_;
    }

    void release() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (in_use_ > 0) --in_use_;
        }
        cv_.notify_one();
    }

private:
    SessionGate() {
        // Default 6, two below the GeForce cap of 8, so other processes (or a
        // stray ffmpeg) still have room. Sourced from the INI ([defaults]
        // nvenc_max_sessions) — the daemon's config system, never an env var.
        limit_ = 6;
        {
            const int v = runtime_tuning().nvenc_max_sessions;
            if (v > 0 && v <= 32) limit_ = v;
        }
        spdlog::debug("nvenc: session gate limit = {}", limit_);
    }

    std::mutex mu_;
    std::condition_variable cv_;
    int limit_ = 6;
    int in_use_ = 0;

public:
    // For the watchdog's ctx-reserve ratchet: it must only sample the card's
    // driver-side footprint when no NVENC session's transient memory can
    // pollute the measurement.
    int sessions_in_use() {
        std::lock_guard<std::mutex> lk(mu_);
        return in_use_;
    }
};

struct SessionSlot {
    SessionSlot() { SessionGate::instance().acquire(); }
    ~SessionSlot() { SessionGate::instance().release(); }
    SessionSlot(const SessionSlot&) = delete;
    SessionSlot& operator=(const SessionSlot&) = delete;
};

// ---------------------------------------------------------------------------
// RAII wrappers — every NVENC/driver resource, so a throw anywhere in setup or
// in the encode loop cannot leak a session or a pitched allocation.
// ---------------------------------------------------------------------------

// Native teardown diagnostics must not change destructor failure behavior.
void native_teardown_boundary(const char* phase, const char* boundary, int device,
                              int status = 0) noexcept {
    try {
        const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        spdlog::info("[native-teardown] phase={} boundary={} cuda={} status={} wall_us={}",
                     phase, boundary, device, status, wall_us);
    } catch (...) {}
}

class PrimaryContext {
public:
    explicit PrimaryContext(int device_index) {
        const DriverApi& api = driver_api();
        cu_check(api.Init(0), "cuInit");
        cu_check(api.DeviceGet(&dev_, device_index), "cuDeviceGet");
        // THE zero-copy detail: the primary context is the one the CUDA runtime
        // (and therefore libtorch) allocates in. A cuCtxCreate context would make
        // every tensor pointer we hand NVENC invalid.
        cu_check(api.PrimaryCtxRetain(&ctx_, dev_), "cuDevicePrimaryCtxRetain");
        held_ = true;
    }
    ~PrimaryContext() {
        if (held_) {
            native_teardown_boundary("primary-context-release", "begin", dev_);
            const auto status = driver_api().PrimaryCtxRelease(dev_);
            native_teardown_boundary("primary-context-release", "end", dev_, status);
        }
    }
    PrimaryContext(const PrimaryContext&) = delete;
    PrimaryContext& operator=(const PrimaryContext&) = delete;

    CUcontext get() const { return ctx_; }

private:
    CUdevice dev_ = 0;
    CUcontext ctx_ = nullptr;
    bool held_ = false;
};

// Make the primary context current for the duration of a scope. It is almost
// always already current (torch put it there), but pushing is cheap and makes the
// driver-API calls below correct regardless of who called us.
class ContextScope {
public:
    explicit ContextScope(CUcontext ctx) {
        cu_check(driver_api().CtxPushCurrent(ctx), "cuCtxPushCurrent");
        pushed_ = true;
    }
    ~ContextScope() {
        if (pushed_) {
            CUcontext dummy = nullptr;
            driver_api().CtxPopCurrent(&dummy);
        }
    }
    ContextScope(const ContextScope&) = delete;
    ContextScope& operator=(const ContextScope&) = delete;

private:
    bool pushed_ = false;
};

constexpr int kEncoderSurfaceCount = 4;

struct SurfaceLayout {
    std::size_t pitch;
    std::size_t bytes;
};

SurfaceLayout surface_layout(int width, int height) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1))
        throw std::invalid_argument("NV12 surface requires positive even geometry");
    // NV_ENC_REGISTER_RESOURCE permits linear CUDA allocations with pitch
    // equal to the allocated row width, which must be a multiple of four.
    const auto pitch = (static_cast<std::size_t>(width) + 3) & ~std::size_t(3);
    const auto rows = static_cast<std::size_t>(height) + static_cast<std::size_t>(height) / 2;
    if (rows > SIZE_MAX / pitch) throw std::overflow_error("NV12 surface size overflow");
    return {pitch, pitch * rows};
}

// The NVENC API requires a driver allocation. Its explicit ledger charge
// prevents VMM commits from spending the same physical capacity.
class PitchedSurface {
public:
    PitchedSurface() = default;
    void initialize(int width, int height, int device) {
        device_ = device;
        const auto layout = surface_layout(width, height);
        pitch_ = layout.pitch;
        arena_ = fb::FbCudaAllocator::instance().arena(device);
        if (!arena_) throw std::logic_error("NVENC surface requires the physical arena");
        fb::VmmSpace::CaptureSensitiveClaim driver_claim;
        if (!driver_claim) throw std::runtime_error("NVENC allocation overlaps graph capture");
        const auto bytes = arena_->external_allocation_size(layout.bytes);
        auto owner = fb::current_alloc_owner().name;
        const auto execution = fb::ExecutionScope::current();
        if (!execution) throw std::logic_error("NVENC input allocation requires an execution owner");
        charge_ = arena_->claim_external(bytes, owner + ":nvenc-input", *execution);
        if (!charge_) throw std::runtime_error("NVENC input surface exceeds available physical capacity");
        const auto result = driver_api().MemAlloc(&ptr_, bytes);
        if (result != CUDA_SUCCESS) {
            arena_->release_external(charge_);
            charge_ = 0;
            cu_check(result, "cuMemAlloc NVENC input");
        }
    }
    ~PitchedSurface() { assert(ptr_ == 0); }
    void close() {
        if (!ptr_) return;
        fb::VmmSpace::CaptureSensitiveClaim driver_claim;
        if (!driver_claim) throw std::logic_error("NVENC release requires capture admission");
        cu_check(driver_api().MemFree(ptr_), "cuMemFree NVENC input");
        ptr_ = 0;
        arena_->release_external(charge_);
        charge_ = 0;
    }
    PitchedSurface(const PitchedSurface&) = delete;
    PitchedSurface& operator=(const PitchedSurface&) = delete;
    CUdeviceptr ptr() const { return ptr_; }
    std::size_t pitch() const { return pitch_; }
private:
    int device_ = -1;
    fb::Arena* arena_ = nullptr;
    std::uint64_t charge_ = 0;
    CUdeviceptr ptr_ = 0;
    std::size_t pitch_ = 0;
};

class Encoder {
public:
    Encoder() = default;
    void open(CUcontext ctx) {
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS p{};
        p.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        p.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        p.device = ctx;  // primary context — see the comment in PrimaryContext
        p.apiVersion = NVENCAPI_VERSION;

        NVENCSTATUS st = nvenc_api().fn.nvEncOpenEncodeSessionEx(&p, &enc_);
        nv_check(nullptr, st, "NvEncOpenEncodeSessionEx");
    }
    ~Encoder() { assert(enc_ == nullptr); }
    void close() {
        if (!enc_) return;
        nv_check(enc_, nvenc_api().fn.nvEncDestroyEncoder(enc_), "NvEncDestroyEncoder");
        enc_ = nullptr;
    }
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    void* get() const { return enc_; }

private:
    void* enc_ = nullptr;
};

class RegisteredResource {
public:
    RegisteredResource() = default;
    void initialize(void* enc, CUdeviceptr ptr, std::size_t pitch, int width, int height) {
        enc_ = enc;
        NV_ENC_REGISTER_RESOURCE r{};
        r.version = NV_ENC_REGISTER_RESOURCE_VER;
        r.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        r.width = static_cast<uint32_t>(width);
        r.height = static_cast<uint32_t>(height);
        r.pitch = static_cast<uint32_t>(pitch);
        r.resourceToRegister = reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr));
        r.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        r.bufferUsage = NV_ENC_INPUT_IMAGE;
        // Registration walks page tables and is genuinely expensive — it happens
        // exactly once per session, never per frame.
        const auto status = nvenc_api().fn.nvEncRegisterResource(enc_, &r);
        reg_ = r.registeredResource;
        nv_check(enc_, status, "NvEncRegisterResource");
    }
    ~RegisteredResource() { assert(reg_ == nullptr); }
    void close() {
        if (!reg_) return;
        nv_check(enc_, nvenc_api().fn.nvEncUnregisterResource(enc_, reg_), "NvEncUnregisterResource");
        reg_ = nullptr;
    }
    RegisteredResource(const RegisteredResource&) = delete;
    RegisteredResource& operator=(const RegisteredResource&) = delete;

    NV_ENC_REGISTERED_PTR get() const { return reg_; }

private:
    void* enc_ = nullptr;
    NV_ENC_REGISTERED_PTR reg_ = nullptr;
};

// Retained by the frame slot until its output has been locked successfully.
class MappedResource {
public:
    MappedResource() = default;
    void initialize(void* enc, NV_ENC_REGISTERED_PTR reg) {
        enc_ = enc;
        NV_ENC_MAP_INPUT_RESOURCE m{};
        m.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        m.registeredResource = reg;
        const auto status = nvenc_api().fn.nvEncMapInputResource(enc_, &m);
        mapped_ = m.mappedResource;
        fmt_ = m.mappedBufferFmt;
        nv_check(enc_, status, "NvEncMapInputResource");
    }
    ~MappedResource() { assert(mapped_ == nullptr); }
    MappedResource(const MappedResource&) = delete;
    MappedResource& operator=(const MappedResource&) = delete;

    void unmap() {
        if (!mapped_) return;
        nv_check(enc_, nvenc_api().fn.nvEncUnmapInputResource(enc_, mapped_), "NvEncUnmapInputResource");
        mapped_ = nullptr;
    }
    NV_ENC_INPUT_PTR get() const { return mapped_; }
    NV_ENC_BUFFER_FORMAT format() const { return fmt_; }

private:
    void* enc_ = nullptr;
    NV_ENC_INPUT_PTR mapped_ = nullptr;
    NV_ENC_BUFFER_FORMAT fmt_ = NV_ENC_BUFFER_FORMAT_NV12;
};

class BitstreamBuffer {
public:
    BitstreamBuffer() = default;
    void initialize(void* enc) {
        enc_ = enc;
        NV_ENC_CREATE_BITSTREAM_BUFFER b{};
        b.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        const auto status = nvenc_api().fn.nvEncCreateBitstreamBuffer(enc_, &b);
        buf_ = b.bitstreamBuffer;
        nv_check(enc_, status, "NvEncCreateBitstreamBuffer");
    }
    ~BitstreamBuffer() { assert(buf_ == nullptr); }
    void close() {
        if (!buf_) return;
        nv_check(enc_, nvenc_api().fn.nvEncDestroyBitstreamBuffer(enc_, buf_), "NvEncDestroyBitstreamBuffer");
        buf_ = nullptr;
    }
    BitstreamBuffer(BitstreamBuffer&& o) noexcept : enc_(o.enc_), buf_(o.buf_) { o.buf_ = nullptr; }
    BitstreamBuffer(const BitstreamBuffer&) = delete;
    BitstreamBuffer& operator=(const BitstreamBuffer&) = delete;

    NV_ENC_OUTPUT_PTR get() const { return buf_; }

private:
    void* enc_ = nullptr;
    NV_ENC_OUTPUT_PTR buf_ = nullptr;
};

// ---------------------------------------------------------------------------
// MP4 muxing (minimp4) into memory, plus a faststart pass
// ---------------------------------------------------------------------------

struct MuxSink {
    std::vector<std::uint8_t> buf;
};

int mux_write(int64_t offset, const void* buffer, std::size_t size, void* token) {
    auto* sink = static_cast<MuxSink*>(token);
    if (offset < 0) return MP4E_STATUS_FILE_WRITE_ERROR;
    const std::size_t end = static_cast<std::size_t>(offset) + size;
    // minimp4 seeks back to patch the mdat header and leaves an 8-byte hole after
    // ftyp, so the sink must behave like a sparse file, not an append-only stream.
    if (sink->buf.size() < end) sink->buf.resize(end, 0);
    std::memcpy(sink->buf.data() + offset, buffer, size);
    return MP4E_STATUS_OK;
}

class Muxer {
public:
    Muxer(int width, int height) {
        // sequential_mode_flag=0: sample payloads stream out as they arrive and
        // the index (moov) lands at the end — which is why we need the faststart
        // pass below. enable_fragmentation=0: we want a plain, widely-playable MP4.
        mux_ = MP4E_open(/*sequential_mode_flag=*/0, /*enable_fragmentation=*/0, &sink_, mux_write);
        if (!mux_) throw std::runtime_error("video_encoder: MP4E_open failed");
        if (mp4_h26x_write_init(&writer_, mux_, width, height, /*is_hevc=*/0) != MP4E_STATUS_OK) {
            MP4E_close(mux_);
            mux_ = nullptr;
            throw std::runtime_error("video_encoder: mp4_h26x_write_init failed");
        }
        writer_open_ = true;
    }
    ~Muxer() {
        if (writer_open_) mp4_h26x_write_close(&writer_);
        if (mux_) MP4E_close(mux_);
    }
    Muxer(const Muxer&) = delete;
    Muxer& operator=(const Muxer&) = delete;

    // Hands one Annex-B NAL (start code included) to minimp4, which converts it to
    // AVCC and either stashes it as SPS/PPS for the avcC box or emits a sample.
    void write_nal(const std::uint8_t* nal, int len, unsigned duration_90k) {
        const int rc = mp4_h26x_write_nal(&writer_, nal, len, duration_90k);
        if (rc != MP4E_STATUS_OK) {
            throw std::runtime_error("video_encoder: mp4_h26x_write_nal failed (" + std::to_string(rc) + ")");
        }
    }

    // Add an AAC-LC audio track alongside the video one.
    //
    // `dsi` is the AudioSpecificConfig the encoder hands back — 2 bytes for
    // plain AAC-LC. It is NOT optional decoration: without it a player has no
    // sample rate or channel configuration and the track is silent or refused.
    //
    // The timescale is the SAMPLE RATE, so a sample's duration is its frame
    // length in samples (1024 for AAC-LC) rather than anything in 90 kHz units.
    // Mixing the video track's 90 kHz clock in here drifts audio against video
    // by a factor of ~2.8 at 32 kHz.
    void add_audio_aac(int sample_rate, int channels, const std::uint8_t* dsi,
                       int dsi_bytes) {
        MP4E_track_t t{};
        t.object_type_indication = MP4_OBJECT_TYPE_AUDIO_ISO_IEC_14496_3;
        t.track_media_kind       = e_audio;
        t.language[0] = 'u'; t.language[1] = 'n'; t.language[2] = 'd';
        t.time_scale             = static_cast<unsigned>(sample_rate);
        t.u.a.channelcount       = static_cast<unsigned>(channels);
        audio_track_ = MP4E_add_track(mux_, &t);
        if (audio_track_ < 0)
            throw std::runtime_error("video_encoder: MP4E_add_track(audio) failed");
        if (MP4E_set_dsi(mux_, audio_track_, dsi, dsi_bytes) != MP4E_STATUS_OK)
            throw std::runtime_error("video_encoder: MP4E_set_dsi(audio) failed");
    }

    void write_audio(const std::uint8_t* data, int len, unsigned duration_samples) {
        if (audio_track_ < 0) return;
        const int rc = MP4E_put_sample(mux_, audio_track_, data, len, duration_samples,
                                       MP4E_SAMPLE_RANDOM_ACCESS);
        if (rc != MP4E_STATUS_OK)
            throw std::runtime_error("video_encoder: MP4E_put_sample(audio) failed (" +
                                     std::to_string(rc) + ")");
    }

    bool has_audio() const { return audio_track_ >= 0; }

    std::vector<std::uint8_t> finish() {
        mp4_h26x_write_close(&writer_);
        writer_open_ = false;
        const int rc = MP4E_close(mux_);
        mux_ = nullptr;
        if (rc != MP4E_STATUS_OK) {
            throw std::runtime_error("video_encoder: MP4E_close failed (" + std::to_string(rc) + ")");
        }
        return std::move(sink_.buf);
    }

private:
    MuxSink sink_;
    MP4E_mux_t* mux_ = nullptr;
    mp4_h26x_writer_t writer_{};
    bool writer_open_ = false;
    int  audio_track_ = -1;
};

// --- faststart -------------------------------------------------------------
//
// minimp4 writes ftyp | free | mdat | moov. Telegram (and every progressive
// player) wants the index up front, so we relocate moov ahead of mdat and fix up
// the chunk-offset tables, which store ABSOLUTE file offsets.

std::uint32_t read_u32be(const std::uint8_t* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

std::uint64_t read_u64be(const std::uint8_t* p) {
    return (static_cast<std::uint64_t>(read_u32be(p)) << 32) | read_u32be(p + 4);
}

void write_u32be(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v >> 24);
    p[1] = static_cast<std::uint8_t>(v >> 16);
    p[2] = static_cast<std::uint8_t>(v >> 8);
    p[3] = static_cast<std::uint8_t>(v);
}

void write_u64be(std::uint8_t* p, std::uint64_t v) {
    write_u32be(p, static_cast<std::uint32_t>(v >> 32));
    write_u32be(p + 4, static_cast<std::uint32_t>(v & 0xffffffffu));
}

bool box_type_is(const std::uint8_t* p, const char* fourcc) {
    return std::memcmp(p + 4, fourcc, 4) == 0;
}

// Total box size and the offset of its payload, handling the 64-bit largesize
// form and the "extends to EOF" form.
bool parse_box(const std::uint8_t* data, std::size_t avail, std::uint64_t& size, std::size_t& header) {
    if (avail < 8) return false;
    const std::uint32_t s32 = read_u32be(data);
    if (s32 == 1) {
        if (avail < 16) return false;
        size = read_u64be(data + 8);
        header = 16;
    } else if (s32 == 0) {
        size = avail;
        header = 8;
    } else {
        size = s32;
        header = 8;
    }
    return size >= header && size <= avail;
}

// Walk moov -> trak -> mdia -> minf -> stbl and add `delta` to every chunk offset.
void patch_chunk_offsets(std::uint8_t* box, std::size_t box_len, std::uint64_t delta) {
    std::size_t pos = 0;
    while (pos + 8 <= box_len) {
        std::uint64_t size = 0;
        std::size_t header = 0;
        if (!parse_box(box + pos, box_len - pos, size, header)) break;

        std::uint8_t* body = box + pos + header;
        const std::size_t body_len = static_cast<std::size_t>(size) - header;

        if (box_type_is(box + pos, "moov") || box_type_is(box + pos, "trak") ||
            box_type_is(box + pos, "mdia") || box_type_is(box + pos, "minf") ||
            box_type_is(box + pos, "stbl")) {
            patch_chunk_offsets(body, body_len, delta);
        } else if (box_type_is(box + pos, "stco")) {
            if (body_len < 8) throw std::runtime_error("video_encoder: faststart: truncated stco box");
            const std::uint32_t count = read_u32be(body + 4);
            if (static_cast<std::uint64_t>(count) * 4u + 8u > body_len) {
                throw std::runtime_error("video_encoder: faststart: stco entry count exceeds box size");
            }
            for (std::uint32_t i = 0; i < count; ++i) {
                std::uint8_t* e = body + 8 + i * 4;
                const std::uint64_t v = static_cast<std::uint64_t>(read_u32be(e)) + delta;
                if (v > 0xffffffffull) {
                    // Refuse rather than silently wrapping: a wrapped offset yields
                    // a file that looks fine and decodes to garbage. Rewriting stco
                    // as co64 in place is not possible (the box would grow), so this
                    // is a hard error. Only reachable for >4 GiB outputs.
                    throw std::runtime_error("video_encoder: faststart: chunk offset would exceed 32 bits "
                                             "(file needs co64); refusing to corrupt the MP4");
                }
                write_u32be(e, static_cast<std::uint32_t>(v));
            }
        } else if (box_type_is(box + pos, "co64")) {
            if (body_len < 8) throw std::runtime_error("video_encoder: faststart: truncated co64 box");
            const std::uint32_t count = read_u32be(body + 4);
            if (static_cast<std::uint64_t>(count) * 8u + 8u > body_len) {
                throw std::runtime_error("video_encoder: faststart: co64 entry count exceeds box size");
            }
            for (std::uint32_t i = 0; i < count; ++i) {
                std::uint8_t* e = body + 8 + i * 8;
                write_u64be(e, read_u64be(e) + delta);
            }
        }

        pos += static_cast<std::size_t>(size);
    }
}

std::vector<std::uint8_t> make_faststart(const std::vector<std::uint8_t>& in) {
    std::size_t moov_off = 0, moov_len = 0, mdat_off = 0;
    bool have_moov = false, have_mdat = false;

    std::size_t pos = 0;
    while (pos + 8 <= in.size()) {
        std::uint64_t size = 0;
        std::size_t header = 0;
        if (!parse_box(in.data() + pos, in.size() - pos, size, header)) {
            throw std::runtime_error("video_encoder: faststart: malformed top-level box at offset " +
                                     std::to_string(pos));
        }
        if (box_type_is(in.data() + pos, "moov")) {
            moov_off = pos;
            moov_len = static_cast<std::size_t>(size);
            have_moov = true;
        } else if (box_type_is(in.data() + pos, "mdat") && !have_mdat) {
            mdat_off = pos;
            have_mdat = true;
        }
        pos += static_cast<std::size_t>(size);
    }

    if (!have_moov) throw std::runtime_error("video_encoder: faststart: no moov box in muxer output");
    if (!have_mdat || moov_off < mdat_off) return in;  // already faststart

    // Everything from mdat onwards slides right by exactly the size of moov.
    const std::uint64_t delta = moov_len;

    std::vector<std::uint8_t> out;
    out.reserve(in.size());
    out.insert(out.end(), in.begin(), in.begin() + mdat_off);                        // ftyp, free, ...
    const std::size_t moov_dst = out.size();
    out.insert(out.end(), in.begin() + moov_off, in.begin() + moov_off + moov_len);  // moov, relocated
    out.insert(out.end(), in.begin() + mdat_off, in.begin() + moov_off);             // mdat
    out.insert(out.end(), in.begin() + moov_off + moov_len, in.end());               // anything trailing

    patch_chunk_offsets(out.data() + moov_dst, moov_len, delta);
    return out;
}

// --- Annex-B splitting -----------------------------------------------------

// Offsets of each 3- or 4-byte start code in an Annex-B buffer.
std::vector<std::size_t> find_start_codes(const std::uint8_t* p, std::size_t n) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i + 3 <= n; ++i) {
        if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) {
            out.push_back(i > 0 && p[i - 1] == 0 ? i - 1 : i);
            i += 2;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tensor inspection
// ---------------------------------------------------------------------------

int dtype_code(const torch::Tensor& t) {
    switch (t.scalar_type()) {
        case torch::kUInt8: return kRgbU8;
        case torch::kHalf: return kRgbF16;
        case torch::kBFloat16: return kRgbBF16;
        case torch::kFloat: return kRgbF32;
        default:
            throw std::runtime_error("video_encoder: unsupported frame dtype; expected uint8, float16, "
                                     "bfloat16 or float32");
    }
}

// Validate a frame tensor and recover its layout + spatial dims. Shared by the
// streaming session and the one-shot wrapper so the two cannot drift apart.
void inspect_frames(const torch::Tensor& frames, int& layout, int64_t& height, int64_t& width) {
    if (!frames.defined()) throw std::runtime_error("video_encoder: frames tensor is undefined");
    if (!frames.is_cuda()) {
        throw std::logic_error("video_encoder: frames must live on a CUDA device (the whole point of this "
                                 "encoder is that pixels never cross PCIe)");
    }
    if (frames.dim() != 4) {
        throw std::logic_error("video_encoder: frames must be 4-D [T,H,W,3] or [T,3,H,W], got " +
                                 std::to_string(frames.dim()) + "-D");
    }
    if (frames.size(3) == 3) {
        layout = kLayoutNHWC;
        height = frames.size(1);
        width = frames.size(2);
    } else if (frames.size(1) == 3) {
        layout = kLayoutNCHW;
        height = frames.size(2);
        width = frames.size(3);
    } else {
        throw std::runtime_error("video_encoder: frames must have 3 channels in dim 1 (NCHW) or dim 3 (NHWC)");
    }
    if (frames.size(0) <= 0) throw std::runtime_error("video_encoder: frames tensor has no frames");
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

bool nvenc_available() { return nvenc_api().ok; }

std::size_t nvenc_sessions_in_use() {
    return static_cast<std::size_t>(SessionGate::instance().sessions_in_use());
}

// ---------------------------------------------------------------------------
// VideoEncoderSession — streaming encode
// ---------------------------------------------------------------------------
//
// Everything the old one-shot function did in a single stack frame now lives on
// this object: the session slot, primary context, encoder, frame surface/output
// ring, and muxer. The only
// state that had to become incremental is the frame counter (frameIdx / timestamp /
// "is this the IDR?"); nothing else was ever derived from the total frame count, so
// the MP4 index — including the stco offsets patched by the faststart pass — is
// still built purely from what has actually been written when finish() runs.

std::size_t video_encoder_surface_bytes(int width, int height, int device) {
    const auto layout = surface_layout(width, height);
    const auto* arena = fb::FbCudaAllocator::instance().arena(device);
    if (!arena) throw std::logic_error("NVENC sizing requires the physical arena");
    const auto one = arena->external_allocation_size(layout.bytes);
    if (one > SIZE_MAX / kEncoderSurfaceCount)
        throw std::overflow_error("NVENC surface ring size overflow");
    return one * kEncoderSurfaceCount;
}

struct VideoEncoderSession::Impl : fb::VmmSpace::DeferredRelease {
    // Four output buffers, submit at most three frames ahead of the lock. With
    // frameIntervalP = 1 (no B-frames, no lookahead) this only exists to keep the
    // engine busy while we copy the previous packet out.
    static constexpr int kNumBitstreamBuffers = kEncoderSurfaceCount;
    static constexpr std::size_t kSubmitAhead = 3;

    VideoEncodeParams p;
    int device_index = 0;
    fb::Arena* retirement_arena = nullptr;
    int w = 0;
    int h = 0;
    int max_width = 0, max_height = 0;
    bool pooled = false, leased = false;
    // Marked to be closed (VideoEncoderPool::close_idle); a video that reuses
    // it before its close begins cancels the mark. tearing_down: its card's
    // closer is closing it now; still listed, and counted toward the card's
    // sessions, until that close ends. Both under the pool's mutex.
    bool closing = false, tearing_down = false;
    // discard: its job's setup (begin_job) failed, which leaves the encoder in a state NVENC does not
    // promise; never leased again, only closed (marked closing, and no video cancels that mark).
    // Under the pool's mutex.
    bool discard = false;
    // The earmark that holds it (VideoEncoderPool::earmarks): promised to one encode, as the session it
    // will lease or as the idle one it will close to open its own. Neither closed nor taken by another
    // video meanwhile. Under the pool's mutex.
    std::uint64_t earmark = 0;
    std::atomic<bool> healthy{true};
    // The arena's standing charge for what the driver allocated for this
    // session beyond its input surfaces (VmmSpace::charge_standing), given back
    // when the session is closed.
    std::uint64_t standing = 0;
    NV_ENC_CONFIG configuration{};
    NV_ENC_INITIALIZE_PARAMS initialization{};
    unsigned duration_90k = 0;

    // The stream NVENC's I/O was bound to at init. It cannot be re-bound per call,
    // so the session owns it for its whole life; submit() orders any other caller
    // stream against it explicitly.
    c10::cuda::CUDAStream stream;
    CUstream cu_stream = nullptr;  // address is handed to nvEncSetIOCudaStreams — must outlive init

    struct Frame {
        PitchedSurface surface;
        RegisteredResource registration;
        BitstreamBuffer output;
        std::unique_ptr<MappedResource> mapping;
        NV_ENC_LOCK_BITSTREAM locked{};
        bool output_locked = false;
        bool completion_proven = false;
        void initialize(void* enc, int width, int height, int device) {
            surface.initialize(width, height, device);
            registration.initialize(enc, surface.ptr(), surface.pitch(), width, height);
            output.initialize(enc);
        }
        void close() {
            if (mapping) { mapping->unmap(); mapping.reset(); }
            if (output_locked) throw std::logic_error("NVENC output remains locked during release");
            output.close();
            registration.close();
            surface.close();
        }
    };
    // Allocate the ownership bundle before opening the session. Failed completion
    // can transfer it to quarantine without allocating or releasing any resource.
    struct Resources {
        std::unique_ptr<SessionSlot> slot;
        PrimaryContext primary;
        std::unique_ptr<Encoder> encoder;
        std::array<std::unique_ptr<Frame>, kNumBitstreamBuffers> frames;
        Resources* next_quarantined = nullptr;
        explicit Resources(int dev) : slot(std::make_unique<SessionSlot>()), primary(dev) {}
    };
    std::unique_ptr<Resources> owned;
    std::unique_ptr<Muxer> muxer;
    // Interleaved int16 PCM waiting to be AAC-encoded at finish(). Held rather
    // than encoded on arrival because the audio track cannot be added to the
    // muxer until its AudioSpecificConfig exists, and that comes out of the
    // encoder's own initialisation.
    std::vector<std::int16_t> audio_pcm;
    int audio_rate = 0;
    int audio_channels = 0;
    void mux_audio();

    // Fixed storage: recording an accepted submission must never allocate.
    std::array<int, kNumBitstreamBuffers> pending{};
    std::size_t pending_head = 0;
    std::size_t pending_count = 0;
    int next_buffer = 0;
    std::int64_t frame_index = 0;
    // The clip's moments so far (sum and sum of squares of every normalised sample, two doubles on the card;
    // made at the clip's first chunk, read once by finish(), gone when the clip is): what finish() judges a
    // clip of one flat colour by. `clip_moments_stream` is the stream its last kernel ran on.
    torch::Tensor clip_moments;
    std::optional<c10::cuda::CUDAStream> clip_moments_stream;
    std::int64_t clip_samples = 0;
    bool initialized = false;
    bool eos_sent = false;
    bool eos_attempted = false;
    bool uncertain_submission = false;
    bool finished = false;
    Impl(const VideoEncodeParams& params, int dev);
    ~Impl();

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void submit(const torch::Tensor& frames);
    std::vector<std::uint8_t> finish();
    void prime();
    void begin_job(const VideoEncodeParams& params);
    bool retire_job() noexcept;

private:
    friend struct VideoEncoderPool;
    void encode_one(const void* frame_ptr, int dtype, int layout);
    void collect_one(bool write_packet = true);
    void release_front();
    void quarantine() noexcept;
    void send_eos();
    // Completion is mandatory before releasing any input or output resource.
    bool teardown() noexcept;
};

// SESSIONS SIZED BY THE VIDEO (owner, 2026-11-23 / 12-08: "create it sized on
// the job. If the next job is the same size or smaller, reuse it. Bigger,
// destroy it and recreate it." -- and it stays open "until such time the
// scheduler decides it's going to work on jobs of a different type"). Nothing
// is opened at boot. A video borrows an idle session of its card that is at
// least its size, else one is opened at exactly its size (an idle smaller one
// closed first when the card is at its session count). What a session's driver
// allocations take beyond its input surfaces is charged to the arena while it
// lives (VmmSpace::charge_standing) and given back when it is closed:
// close_idle_video_encoders, when the card goes to other work.
// EVERY ENCODE COMES THROUGH AN EARMARK (design 1.1, 2026-12-18): the card promises the session (or the
// slot to open one) to the encode's execution before the encode's memory is claimed, so the number of
// jobs in their encode on a card is its session count and none waits for a session inside its claim.
// acquire leases what the earmark of the current execution names; there is no other way in.
struct VideoEncoderPool {
    using Impl = VideoEncoderSession::Impl;
    struct Limits { int max_width = 0, max_height = 0, count = 0, opening = 0; };
    std::mutex mutex;
    std::vector<Impl*> sessions;
    std::map<int, Limits> limits;   // by device
    bool stopping = false;
    // Each card's closer: one thread at a time per card, started by a mark
    // (close_idle) and ending when no marked session of its card is left.
    // closers is started from only under `mutex`, and joined by shutdown once
    // `stopping` is set. (Nothing waits for a session: an encode holds its own
    // by earmark before it runs, earmark_video_encoder.)
    std::map<int, bool> closer_running;   // by device
    struct Earmark {
        int device = -1;
        std::string execution;      // the hold's owner name (fb::ExecutionScope::current() at acquire)
        Impl* session = nullptr;    // reuse: the idle session it will lease
        Impl* replaced = nullptr;   // open at the card's count: the idle smaller session closed first
        int width = 0, height = 0;
    };
    std::map<std::uint64_t, Earmark> earmarks;
    std::uint64_t next_earmark = 0;
    // An open session no video and no earmark holds, that its card's closer is not closing.
    static bool idle_locked_(const Impl* session, int device) {
        return session->device_index == device && session->healthy.load(std::memory_order_acquire)
            && !session->leased && !session->tearing_down && !session->earmark;
    }
    static bool holds_(const Impl* session, int width, int height) {
        return session->max_width >= width && session->max_height >= height;
    }
    // The earmark `execution` holds on the card, or null.
    Earmark* earmark_of_locked_(int device, const std::string& execution, std::uint64_t* id = nullptr) {
        for (auto& [key, earmark] : earmarks)
            if (earmark.device == device && earmark.execution == execution) {
                if (id) *id = key;
                return &earmark;
            }
        return nullptr;
    }
    OwnedTasks closers;
    static VideoEncoderPool& instance() { static auto* pool = new VideoEncoderPool; return *pool; }
    // Leases what the current execution's earmark names. Never null, never waits.
    static Impl* acquire(const VideoEncodeParams& params, int device);
    static void release(Impl* session) noexcept;
    static void return_completed(Impl* session) noexcept;
    static void initialize(int device, int width, int height, int count);
    static bool supports(int device, int width, int height);
    static bool has_idle(int device, int width, int height);
    // Marks for closing the card's idle sessions that hold none of `videos`
    // (width, height); an empty list marks them all. The card's closer closes
    // them, never the caller.
    static std::size_t close_idle(int device, const std::vector<std::pair<int, int>>& videos) noexcept;
    static bool shutdown() noexcept;
    // (the earmark's release wakes it too, under the pool's mutex as every caller is)
    static void wake_closer_locked(int device);
private:
    static Impl* open(const VideoEncodeParams& params, int device);
    // `listed`: the session is still in `sessions` (the closer's): it leaves
    // the list only once its close has ended.
    static bool close(Impl* session, bool listed = false) noexcept;
    static void run_closer(int device) noexcept;
};

VideoEncoderSession::Impl::Impl(const VideoEncodeParams& params, int dev)
    : p(params),
      device_index(dev),
      w(params.width),
      h(params.height),
      max_width(params.width), max_height(params.height),
      stream(at::cuda::getStreamFromPool(false, dev)),
      owned(std::make_unique<Resources>(dev)) {
    retirement_arena = fb::FbCudaAllocator::instance().arena(dev);
    if (!retirement_arena) throw std::logic_error("NVENC session requires a managed physical arena");
    dispose = [](fb::VmmSpace::DeferredRelease* owned) noexcept {
        auto* session = static_cast<Impl*>(owned);
        if (session->pooled) VideoEncoderPool::return_completed(session);
        else delete session;
    };
    const NvencApi& api = nvenc_api();

    cu_stream = reinterpret_cast<CUstream>(stream.stream());
    duration_90k = static_cast<unsigned>(90000ll * p.fps_den / p.fps_num);

    const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index));
    ContextScope ctx_scope(owned->primary.get());

    try {
        owned->encoder = std::make_unique<Encoder>();
        owned->encoder->open(owned->primary.get());
        void* enc = owned->encoder->get();

        // Preset config first, then override only what we care about. P-presets
        // REQUIRE going through GetEncodePresetConfigEx; a zeroed NV_ENC_CONFIG will
        // not do.
        NV_ENC_PRESET_CONFIG preset{};
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        nv_check(enc,
                 api.fn.nvEncGetEncodePresetConfigEx(enc, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P5_GUID,
                                                     NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset),
                 "NvEncGetEncodePresetConfigEx");

        NV_ENC_CONFIG cfg = preset.presetCfg;
        cfg.version = NV_ENC_CONFIG_VER;
        cfg.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
        // Single IDR at frame 0: these clips are short and always played from the
        // start, so extra keyframes are pure bitrate.
        cfg.gopLength = NVENC_INFINITE_GOPLENGTH;
        // frameIntervalP = 1 means IPPP... with NO B-frames. Deliberate: as soon as
        // B-frames (frameIntervalP > 1) or lookahead are enabled, nvEncEncodePicture
        // starts returning NV_ENC_ERR_NEED_MORE_INPUT, which is NOT an error but
        // "nothing to collect yet". The submit loop below already handles that case
        // (see the pending frame ring), so enabling B-frames is a one-line change here
        // plus raising kNumBitstreamBuffers to cover the extra reorder depth.
        cfg.frameIntervalP = 1;

        NV_ENC_RC_PARAMS& rc = cfg.rcParams;
        rc.rateControlMode = NV_ENC_PARAMS_RC_VBR;
        rc.targetQuality = static_cast<uint8_t>(p.cq);
        rc.targetQualityLSB = 0;
        rc.averageBitRate = 0;  // let target-quality drive; maxBitRate is just a ceiling
        {
            // ~0.25 bit/pixel ceiling, clamped to something sane. This only caps
            // pathological scenes; targetQuality does the real work.
            const std::uint64_t pixel_rate = static_cast<std::uint64_t>(w) * h *
                                             static_cast<std::uint64_t>(p.fps_num) / p.fps_den;
            std::uint64_t max_br = pixel_rate / 4;
            max_br = std::clamp<std::uint64_t>(max_br, 2000000ull, 60000000ull);
            rc.maxBitRate = static_cast<uint32_t>(max_br);
            // 0 = let NVENC size the VBV itself. A hand-picked buffer here fights the
            // quality target and produces visible pumping on high-motion frames.
            rc.vbvBufferSize = 0;
            rc.vbvInitialDelay = 0;
        }
        rc.enableLookahead = 0;  // lookahead also triggers NEED_MORE_INPUT — see above
        rc.lookaheadDepth = 0;
        rc.enableAQ = 1;

        NV_ENC_CONFIG_H264& h264 = cfg.encodeCodecConfig.h264Config;
        h264.idrPeriod = NVENC_INFINITE_GOPLENGTH;
        h264.outputAUD = 0;      // access unit delimiters add nothing inside MP4
        h264.repeatSPSPPS = 0;   // SPS/PPS live in the avcC box, not in the samples
        h264.disableSPSPPS = 0;  // ...but we still need them emitted once, up front
        h264.outputBufferingPeriodSEI = 0;
        h264.outputPictureTimingSEI = 0;
        h264.outputRecoveryPointSEI = 0;
        h264.outputFramePackingSEI = 0;
        h264.entropyCodingMode = NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        h264.chromaFormatIDC = 1;  // 4:2:0
        h264.inputBitDepth = NV_ENC_BIT_DEPTH_8;
        h264.outputBitDepth = NV_ENC_BIT_DEPTH_8;
        h264.sliceMode = 3;      // "slices per picture"
        h264.sliceModeData = 1;  // exactly one — keeps one NAL == one MP4 sample

        // VUI must describe the pixels our kernel actually produced: BT.709
        // primaries, BT.709 transfer, BT.709 matrix, LIMITED range. Get this wrong
        // (or omit it) and players guess BT.601, which is the washed-out/greenish-
        // skin failure.
        NV_ENC_CONFIG_H264_VUI_PARAMETERS& vui = h264.h264VUIParameters;
        vui.videoSignalTypePresentFlag = 1;
        vui.videoFullRangeFlag = 0;  // limited (studio) range
        vui.colourDescriptionPresentFlag = 1;
        vui.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;                  // 1
        vui.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;  // 1
        vui.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;                       // 1
        vui.timingInfoPresentFlag = 1;
        vui.numUnitInTicks = static_cast<uint32_t>(p.fps_den);
        vui.timeScale = static_cast<uint32_t>(2 * p.fps_num);  // H.264 ticks are half-frames

        NV_ENC_INITIALIZE_PARAMS init{};
        init.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = NV_ENC_CODEC_H264_GUID;
        init.presetGUID = NV_ENC_PRESET_P5_GUID;
        init.encodeWidth = static_cast<uint32_t>(w);
        init.encodeHeight = static_cast<uint32_t>(h);
        init.darWidth = static_cast<uint32_t>(w);
        init.darHeight = static_cast<uint32_t>(h);
        init.frameRateNum = static_cast<uint32_t>(p.fps_num);
        init.frameRateDen = static_cast<uint32_t>(p.fps_den);
        // Async encode is a Windows-only feature (it needs Win32 events). On Linux
        // the driver rejects enableEncodeAsync=1; we use blocking nvEncLockBitstream
        // and keep the engine busy by submitting ahead of the lock instead.
        init.enableEncodeAsync = 0;
        init.enablePTD = 1;  // let NVENC decide picture types
        init.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
        init.maxEncodeWidth = static_cast<uint32_t>(max_width);
        init.maxEncodeHeight = static_cast<uint32_t>(max_height);
        configuration = cfg;
        initialization = init;
        initialization.encodeConfig = &configuration;
        init.encodeConfig = &configuration;

        nv_check(enc, api.fn.nvEncInitializeEncoder(enc, &init), "NvEncInitializeEncoder",
                 std::to_string(init.encodeWidth) + "x" + std::to_string(init.encodeHeight) + " at "
                     + std::to_string(init.frameRateNum) + "/" + std::to_string(init.frameRateDen) + " fps");
        initialized = true;

        // Conversion and encoder I/O share this session stream. Each pending
        // frame still owns a separate mapped surface until LockBitstream succeeds.
        nv_check(enc, api.fn.nvEncSetIOCudaStreams(enc, reinterpret_cast<NV_ENC_CUSTREAM_PTR>(&cu_stream),
                                                   reinterpret_cast<NV_ENC_CUSTREAM_PTR>(&cu_stream)),
                 "NvEncSetIOCudaStreams");
        for (auto& frame : owned->frames) {
            // Install the owner before any driver resource is created. Partial
            // initialization follows the same checked teardown as a live frame.
            frame = std::make_unique<Frame>();
            frame->initialize(enc, w, h, device_index);
        }

        muxer = std::make_unique<Muxer>(w, h);
    } catch (...) {
        // Unwind while the primary context is still pushed, so the NVENC destroy
        // calls run in the context they were created in.
        teardown();
        throw;
    }

    spdlog::debug("nvenc: session opened {}x{} @ {}/{} fps (cq {}) on cuda:{}", w, h, p.fps_num, p.fps_den,
                  p.cq, device_index);
}

void VideoEncoderSession::Impl::prime() {
    const c10::cuda::CUDAGuard guard(device_index);
    ContextScope context(owned->primary.get());
    for (auto& frame : owned->frames) {
        const auto bytes = surface_layout(max_width, max_height).bytes;
        const auto status = cudaMemsetAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(frame->surface.ptr())),
            128, bytes, stream.stream());
        if (status != cudaSuccess) throw_cuda_error(status, "NVENC boot input initialization failed");
    }
    // Warm the actual conversion and validation kernels before the final
    // context-footprint measurement. Their source buffers are declared boot
    // workspace; the persistent registered destinations are already owned.
    {
        const c10::cuda::CUDAStreamGuard stream_guard(stream);
        auto sample = torch::zeros({1, 3, 2, 2}, torch::TensorOptions().device(torch::Device(torch::kCUDA, device_index)).dtype(torch::kUInt8));
        const auto status = rgb_to_nv12_launch(sample.const_data_ptr(), kRgbU8, kLayoutNCHW,
            2, 2, max_height, reinterpret_cast<void*>(static_cast<std::uintptr_t>(owned->frames.front()->surface.ptr())),
            owned->frames.front()->surface.pitch(), stream.stream());
        if (status != cudaSuccess) throw_cuda_error(status, "NVENC boot conversion initialization failed");
        sample = torch::Tensor{};
        for (const auto dtype : {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
            auto pixels = torch::zeros({1, 3, 2, 2}, torch::TensorOptions().device(torch::Device(torch::kCUDA, device_index)).dtype(dtype));
            auto flag = torch::full({1}, INT_MAX, pixels.options().dtype(torch::kInt32));
            fp8::nan_flag_first(pixels, 0, flag);
            const int representation = dtype == torch::kFloat32 ? kRgbF32 : dtype == torch::kFloat16 ? kRgbF16 : kRgbBF16;
            const auto converted = rgb_to_nv12_launch(pixels.const_data_ptr(), representation, kLayoutNCHW,
                2, 2, max_height, reinterpret_cast<void*>(static_cast<std::uintptr_t>(owned->frames.front()->surface.ptr())),
                owned->frames.front()->surface.pitch(), stream.stream());
            if (converted != cudaSuccess)
                throw_cuda_error(converted, "NVENC boot floating conversion initialization failed");
        }
    }
    for (int frame = 0; frame < kNumBitstreamBuffers * 2; ++frame)
        encode_one(nullptr, kRgbU8, kLayoutNHWC);
    send_eos();
    while (pending_count) collect_one(false);
    stream.synchronize();
    muxer.reset();
    finished = true;
}

void VideoEncoderSession::Impl::begin_job(const VideoEncodeParams& params) {
    TORCH_CHECK(owned && owned->encoder && params.width <= max_width && params.height <= max_height,
                "NVENC request exceeds its initialized geometry envelope");
    TORCH_CHECK(pending_count == 0 && !uncertain_submission, "NVENC pool entry still has pending work");
    const c10::cuda::CUDAGuard guard(device_index);
    ContextScope context(owned->primary.get());
    p = params; w = p.width; h = p.height;
    duration_90k = static_cast<unsigned>(90000ll * p.fps_den / p.fps_num);
    configuration.rcParams.targetQuality = static_cast<std::uint8_t>(p.cq);
    const auto pixel_rate = static_cast<std::uint64_t>(w) * h * p.fps_num / p.fps_den;
    configuration.rcParams.maxBitRate = static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>(pixel_rate / 4, 2000000ull, 60000000ull));
    auto& vui = configuration.encodeCodecConfig.h264Config.h264VUIParameters;
    vui.numUnitInTicks = p.fps_den; vui.timeScale = 2 * p.fps_num;
    initialization.encodeWidth = initialization.darWidth = w;
    initialization.encodeHeight = initialization.darHeight = h;
    initialization.frameRateNum = p.fps_num; initialization.frameRateDen = p.fps_den;
    initialization.encodeConfig = &configuration;
    NV_ENC_RECONFIGURE_PARAMS reconfigure{};
    reconfigure.version = NV_ENC_RECONFIGURE_PARAMS_VER;
    reconfigure.reInitEncodeParams = initialization;
    reconfigure.resetEncoder = 1; reconfigure.forceIDR = 1;
    nv_check(owned->encoder->get(), nvenc_api().fn.nvEncReconfigureEncoder(owned->encoder->get(), &reconfigure),
             "NvEncReconfigureEncoder",
             std::to_string(w) + "x" + std::to_string(h) + " at " + std::to_string(p.fps_num) + "/"
                 + std::to_string(p.fps_den) + " fps");
    eos_sent = false; eos_attempted = false; finished = false;
    frame_index = 0; next_buffer = 0; pending_head = 0;
    clip_moments = torch::Tensor{}; clip_moments_stream.reset(); clip_samples = 0;
    audio_pcm.clear(); audio_rate = 0; audio_channels = 0;
    muxer = std::make_unique<Muxer>(w, h);
}

bool VideoEncoderSession::Impl::retire_job() noexcept {
    // (a clip given up before finish(): its moments go with it, inside the stage that made them)
    clip_moments = torch::Tensor{}; clip_moments_stream.reset(); clip_samples = 0;
    if (!owned) return false;
    try {
        const c10::cuda::CUDAGuard guard(device_index);
        ContextScope context(owned->primary.get());
        if (uncertain_submission) throw std::runtime_error("NVENC submission completion is unknown");
        send_eos();
        while (pending_count) collect_one(false);
        stream.synchronize();
        muxer.reset(); audio_pcm.clear(); finished = true;
        return true;
    } catch (const std::exception& error) {
        quarantine();
        try { spdlog::error("NVENC retained pool entry failed on cuda:{}: {}", device_index, error.what()); }
        catch (...) {}
        return false;
    } catch (...) {
        quarantine();
        return false;
    }
}

void VideoEncoderPool::initialize(int device, int width, int height, int count) {
    TORCH_CHECK(count > 0, "NVENC session count must be positive");
    TORCH_CHECK(width > 0 && height > 0, "NVENC geometry cap must be positive");
    auto& pool = instance();
    std::lock_guard lock(pool.mutex);
    pool.limits[device] = Limits{width, height, count, 0};
    spdlog::info("NVENC cuda:{}: up to {} session(s), each opened at its video's size (at most {}x{})",
                 device, count, width, height);
}

VideoEncoderPool::Impl* VideoEncoderPool::open(const VideoEncodeParams& params, int device) {
    auto* arena = fb::FbCudaAllocator::instance().arena(device);
    TORCH_CHECK(arena, "NVENC session requires the physical arena");
    // What the session's driver allocations take beyond its surfaces (which
    // charge themselves as external), read around the opening and the warm-up
    // encode that makes the codec allocate its internals.
    const auto before = native_untracked_bytes(device);
    std::unique_ptr<Impl> session(new Impl(params, device));
    session->prime();
    const auto after = native_untracked_bytes(device);
    std::size_t bytes = 0;
    if (before && after && *after > *before) bytes = *after - *before;
    else if (const auto per_mpx = native_measure(device, "nvenc_session_bytes_per_mpx"))
        bytes = static_cast<std::size_t>(*per_mpx * (static_cast<double>(params.width) * params.height / 1e6));
    if (bytes) session->standing = arena->charge_standing(bytes, "nvenc:" + std::to_string(params.width) + "x" +
                                                                       std::to_string(params.height),
                                                          fb::ExecutionScope::current());
    // (the figure and the line are not worth a session: nothing after the
    // charge may throw, or the charge would outlive it)
    try {
        if (before && after && *after > *before)
            record_native_measure(device, "nvenc_session_bytes_per_mpx",
                static_cast<std::size_t>(static_cast<double>(bytes) * 1e6 / (static_cast<double>(params.width) * params.height)));
        spdlog::info("NVENC cuda:{} session opened at {}x{}: {:.1f} MiB beyond its input surfaces", device,
                     params.width, params.height, bytes / 1048576.0);
    } catch (...) {}
    session->pooled = true;
    return session.release();
}

bool VideoEncoderPool::close(Impl* session, bool listed) noexcept {
    auto* arena = session->retirement_arena;
    auto claim = arena->driver_claim();
    if (!claim) return false;
    session->pooled = false;
    const auto width = session->max_width, height = session->max_height, device = session->device_index;
    const auto standing = session->standing;
    const bool closed = session->teardown();
    if (listed) {
        // (ended, either way: closed, or quarantined, which is never reused)
        auto& pool = instance();
        std::lock_guard lock(pool.mutex);
        std::erase(pool.sessions, session);
    }
    if (!closed) return false;   // (quarantined: its memory stays charged)
    delete session;
    arena->release_standing(standing);
    try { spdlog::info("NVENC cuda:{} session {}x{} closed", device, width, height); } catch (...) {}
    return true;
}

VideoEncoderPool::Impl* VideoEncoderPool::acquire(const VideoEncodeParams& params, int device) {
    auto& pool = instance();
    Impl* selected = nullptr;
    Impl* replaced = nullptr;
    {
        std::unique_lock lock(pool.mutex);
        TORCH_CHECK(!pool.stopping, "NVENC pool is shutting down");
        const auto limit = pool.limits.find(device);
        TORCH_CHECK(limit != pool.limits.end(), "NVENC is not configured on cuda:", device);
        const auto& execution = fb::ExecutionScope::current();
        std::uint64_t id = 0;
        auto* earmark = execution ? pool.earmark_of_locked_(device, *execution, &id) : nullptr;
        TORCH_CHECK(earmark, "NVENC session acquired without an earmark on cuda:", device,
                    " (every encode is claimed through an encode hold)");
        TORCH_CHECK(params.width <= earmark->width && params.height <= earmark->height,
                    "the video is larger than the NVENC session earmarked for it on cuda:", device);
        if (earmark->session) {
            selected = earmark->session;
            selected->earmark = 0;
            selected->leased = true;
            selected->closing = false;   // (wanted again before its close began)
        } else {
            if ((replaced = earmark->replaced)) {
                replaced->earmark = 0;
                std::erase(pool.sessions, replaced);
            }
            ++limit->second.opening;
        }
        pool.earmarks.erase(id);
    }
    if (selected) {
        try { selected->begin_job(params); }
        catch (...) {
            // (a failed reconfigure: back from its lease, then closed by its card's closer, never reused --
            // a later video is not refused for what this one left behind)
            {
                std::lock_guard lock(pool.mutex);
                selected->discard = true;
            }
            release(selected);
            {
                std::lock_guard lock(pool.mutex);
                selected->closing = true;
                try { wake_closer_locked(device); }
                catch (...) {}   // (a closer that could not be started: the next mark tries again)
            }
            throw;
        }
        return selected;
    }
    const auto opened = [&] {
        std::lock_guard lock(pool.mutex);
        --pool.limits[device].opening;
    };
    if (replaced && !close(replaced)) {
        // (still open: back to the pool, unless it was quarantined)
        if (replaced->pooled && replaced->healthy.load(std::memory_order_acquire)) {
            std::lock_guard lock(pool.mutex);
            pool.sessions.push_back(replaced);
        }
        opened();
        TORCH_CHECK(false, "NVENC could not close a smaller idle session on cuda:", device);
    }
    Impl* session = nullptr;
    try {
        session = open(params, device);
        session->leased = true;
        session->begin_job(params);
    } catch (...) {
        if (session) {
            session->leased = false;
            // (not closed now -- a capture in progress: kept, idle, for the
            // next video or the next close; a quarantined one is not reused)
            if (!close(session) && session->pooled && session->healthy.load(std::memory_order_acquire)) {
                std::lock_guard lock(pool.mutex);
                // (its setup failed: only ever closed, never leased)
                session->discard = true;
                session->closing = true;
                pool.sessions.push_back(session);
                try { wake_closer_locked(device); }
                catch (...) {}
            }
        }
        opened();
        throw;
    }
    std::lock_guard lock(pool.mutex);
    --pool.limits[device].opening;
    pool.sessions.push_back(session);
    return session;
}
void VideoEncoderPool::release(Impl* session) noexcept {
    if (!session) return;
    auto claim = session->retirement_arena->driver_claim();
    if (!claim) { session->retirement_arena->defer_release(session); return; }
    return_completed(session);
}
void VideoEncoderPool::return_completed(Impl* session) noexcept {
    const bool reusable = session->retire_job();
    auto& pool = instance();
    // (one not reusable stays leased for good: quarantined, its slot lost until process recovery, which
    // earmark_video_encoder says of a card that has no other)
    std::lock_guard lock(pool.mutex);
    if (reusable) session->leased = false;
}
bool VideoEncoderPool::supports(int device, int width, int height) {
    auto& pool = instance();
    std::lock_guard lock(pool.mutex);
    if (pool.stopping) return false;
    const auto limit = pool.limits.find(device);
    return limit != pool.limits.end() && width <= limit->second.max_width && height <= limit->second.max_height;
}
bool VideoEncoderPool::has_idle(int device, int width, int height) {
    auto& pool = instance();
    std::lock_guard lock(pool.mutex);
    // (a marked session counts: a video reuses it and cancels the mark; one
    // being closed, or earmarked for another encode, does not)
    for (const auto* session : pool.sessions)
        if (idle_locked_(session, device) && !session->discard && holds_(session, width, height)) return true;
    return false;
}
std::optional<NvencEarmark> earmark_video_encoder(int device, int width, int height, const std::string& execution,
                                                  std::string& reason) {
    auto& pool = VideoEncoderPool::instance();
    std::lock_guard lock(pool.mutex);
    const auto where = "cuda:" + std::to_string(device);
    if (pool.stopping) { reason = "the NVENC pool is shutting down"; return std::nullopt; }
    const auto limit = pool.limits.find(device);
    if (limit == pool.limits.end()) { reason = "NVENC is not configured on " + where; return std::nullopt; }
    if (width > limit->second.max_width || height > limit->second.max_height) {
        reason = "the video exceeds the NVENC cap on " + where;
        return std::nullopt;
    }
    if (pool.earmark_of_locked_(device, execution)) {
        reason = "the execution already holds an NVENC earmark on " + where;
        return std::nullopt;
    }
    VideoEncoderPool::Earmark made;
    made.device = device; made.execution = execution; made.width = width; made.height = height;
    // The smallest idle session that holds the video.
    for (auto* session : pool.sessions)
        if (VideoEncoderPool::idle_locked_(session, device) && !session->discard
            && VideoEncoderPool::holds_(session, width, height)
            && (!made.session || static_cast<long long>(session->max_width) * session->max_height
                                 < static_cast<long long>(made.session->max_width) * made.session->max_height))
            made.session = session;
    if (!made.session) {
        // (a session being closed still counts: its NVENC slot and memory are not given back until its
        // close has ended; an earmark that opens without replacing one takes a slot too)
        std::size_t taken = static_cast<std::size_t>(limit->second.opening), lost = 0;
        bool being_closed = false;
        for (const auto* session : pool.sessions)
            if (session->device_index == device) {
                ++taken;
                being_closed = being_closed || session->tearing_down;
                // (quarantined in use: never given back, VideoEncoderPool::return_completed)
                if (session->leased && !session->healthy.load(std::memory_order_acquire)) ++lost;
            }
        for (const auto& [key, other] : pool.earmarks) {
            (void)key;
            if (other.device == device && !other.session && !other.replaced) ++taken;
        }
        if (taken >= static_cast<std::size_t>(limit->second.count)) {
            // At the card's count: an idle session too small for this video is closed and one of its
            // size opened in its place.
            for (auto* session : pool.sessions)
                if (VideoEncoderPool::idle_locked_(session, device)) { made.replaced = session; break; }
            if (!made.replaced) {
                // Every session lost to an encoder fault: nothing here ever comes free, so this is no
                // refusal to wait out. It fails the encode that asks, as the old "no free session" did.
                if (lost >= static_cast<std::size_t>(limit->second.count))
                    throw NvencSessionsLost("every NVENC session of " + where + " (" + std::to_string(lost)
                        + ") was lost to an encoder fault and is held for process recovery: no video can be "
                          "encoded on this card until the daemon restarts");
                reason = "all " + std::to_string(limit->second.count) + " NVENC session(s) of " + where
                    + (being_closed ? " are leased, earmarked or being closed" : " are leased or earmarked")
                    + (lost ? " (" + std::to_string(lost) + " lost to an encoder fault)" : "");
                return std::nullopt;
            }
        }
    }
    const auto id = ++pool.next_earmark;
    if (made.session) { made.session->earmark = id; made.session->closing = false; }
    // (a replaced session keeps its mark for closing: it is only ever closed, by the encode that takes
    // this earmark or, the earmark released unused, by the card's closer)
    if (made.replaced) made.replaced->earmark = id;
    NvencEarmark result;
    result.id = id;
    result.reuse = made.session != nullptr; result.replaces = made.replaced != nullptr;
    pool.earmarks.emplace(id, std::move(made));
    return result;
}
void release_video_encoder_earmark(std::uint64_t id) noexcept {
    if (!id) return;
    auto& pool = VideoEncoderPool::instance();
    std::lock_guard lock(pool.mutex);
    const auto found = pool.earmarks.find(id);
    if (found == pool.earmarks.end()) return;   // (leased by acquire, released before, or the pool shut down)
    if (found->second.session && found->second.session->earmark == id) found->second.session->earmark = 0;
    if (found->second.replaced && found->second.replaced->earmark == id) found->second.replaced->earmark = 0;
    const int device = found->second.device;
    pool.earmarks.erase(found);
    // (a session marked for closing that the earmark kept from the closer is the closer's again)
    try { VideoEncoderPool::wake_closer_locked(device); } catch (...) {}
}
// ONLY MARKED HERE, NEVER CLOSED: the caller is the scheduler, and a close
// frees the session's frames, which waits for everything queued on its card.
// A large LTX decode on the 5080 held the scheduler in that free for its whole
// 58-89 s, five times in an afternoon (glucose, 2026-12-15). The mark wakes the
// card's own closer (run_closer); until a session's close has ended it still
// counts toward the card's sessions, and until it begins a video may reuse it.
std::size_t VideoEncoderPool::close_idle(int device, const std::vector<std::pair<int, int>>& videos) noexcept {
    auto& pool = instance();
    std::lock_guard lock(pool.mutex);
    std::size_t marked = 0;
    for (auto* session : pool.sessions)
        if (session->device_index == device && session->healthy.load(std::memory_order_acquire) && !session->leased
            && !session->closing && !session->earmark
            && std::none_of(videos.begin(), videos.end(), [&](const auto& video) {
                   return session->max_width >= video.first && session->max_height >= video.second;
               })) {
            session->closing = true;
            ++marked;
        }
    // (also for a mark left from a close that could not begin: a capture was in
    // progress then)
    try { wake_closer_locked(device); }
    catch (...) {}   // (a closer that could not be started: the next mark tries again)
    return marked;
}
void VideoEncoderPool::wake_closer_locked(int device) {
    auto& pool = instance();
    if (pool.stopping || pool.closer_running[device]) return;
    // (a card whose arena has failed can never be claimed: no closer for it,
    // or every pass would start one that fails at once)
    auto* arena = fb::FbCudaAllocator::instance().arena(device);
    if (!arena || arena->failed_completion()) return;
    if (std::none_of(pool.sessions.begin(), pool.sessions.end(), [device](const Impl* session) {
            return session->device_index == device && session->closing && !session->leased && !session->tearing_down
                && !session->earmark;
        })) return;
    pool.closer_running[device] = true;
    try {
        pool.closers.start([device] { run_closer(device); });
    } catch (...) {
        pool.closer_running[device] = false;
        throw;
    }
}
void VideoEncoderPool::run_closer(int device) noexcept {
    auto& pool = instance();
    bool any_closed = false;
    for (;;) {
        Impl* session = nullptr;
        {
            std::lock_guard lock(pool.mutex);
            if (!pool.stopping)   // (shutdown closes what is left)
                for (auto* candidate : pool.sessions)
                    if (candidate->device_index == device && candidate->closing && !candidate->leased
                        && !candidate->tearing_down && !candidate->earmark) { session = candidate; break; }
            if (!session) { pool.closer_running[device] = false; break; }
            session->tearing_down = true;
        }
        const bool closed = close(session, /*listed=*/true);   // (deletes it when closed)
        bool blocked = false;
        if (!closed) {
            // Quarantined (no longer listed, never reused), or not begun: a
            // capture was in progress. That one stays listed and marked, for
            // the next mark to start a closer again. The closer ends in the
            // same section, so a mark made after it finds no closer running.
            std::lock_guard lock(pool.mutex);
            if (std::find(pool.sessions.begin(), pool.sessions.end(), session) != pool.sessions.end()) {
                session->tearing_down = false;
                pool.closer_running[device] = false;
                blocked = true;
            }
        }
        any_closed = any_closed || closed;
        if (blocked) break;
    }
    // The memory a close gave back is placed at once, not at the next event.
    if (any_closed)
        if (auto* driver = scheduler_driver_instance()) driver->request_pass();
}
bool VideoEncoderPool::shutdown() noexcept {
    auto& pool = instance();
    std::vector<Impl*> sessions;
    {
        std::lock_guard lock(pool.mutex);
        pool.stopping = true;   // (no closer is started from here on)
    }
    // A closer ends after the close it is in; what it did not reach is closed here.
    pool.closers.join();
    {
        std::lock_guard lock(pool.mutex);
        sessions.swap(pool.sessions);
        // (the sessions are deleted below: no earmark may name one after this. A hold let go later, at the
        // cards' own teardown, finds no earmark and gives back only its memory)
        pool.earmarks.clear();
        for (auto* session : sessions) session->earmark = 0;
    }
    bool released = true;
    for (auto* session : sessions) {
        // Unknown completion must retain every native object. Process recovery
        // releases it; calling SDK teardown after abandonment is unsafe.
        if (session->leased || !session->healthy.load(std::memory_order_acquire)) {
            released = false;
            continue;
        }
        auto claim = session->retirement_arena->driver_claim();
        if (!claim) {
            session->quarantine();
            released = false;
            continue;
        }
        session->pooled = false;
        const auto standing = session->standing;
        auto* arena = session->retirement_arena;
        const bool closed = session->teardown();
        released = closed && released;
        delete session;
        if (closed) arena->release_standing(standing);
    }
    return released;
}
void initialize_video_encoder_pool(int device, int max_width, int max_height, int count) {
    VideoEncoderPool::initialize(device, max_width, max_height, count);
}
std::size_t video_encoder_session_capacity(int device) {
    auto& pool = VideoEncoderPool::instance();
    std::lock_guard lock(pool.mutex);
    if (pool.stopping) return 0;
    const auto limit = pool.limits.find(device);
    return limit == pool.limits.end() ? 0 : static_cast<std::size_t>(limit->second.count);
}
std::size_t close_idle_video_encoders(int device) noexcept {
    return VideoEncoderPool::close_idle(device, {});
}
std::size_t close_idle_video_encoders_fitting_none(int device,
                                                   const std::vector<std::pair<int, int>>& videos) noexcept {
    return VideoEncoderPool::close_idle(device, videos);
}
bool shutdown_video_encoder_pool() noexcept {
    return VideoEncoderPool::shutdown();
}
std::pair<int, int> video_encoder_frame_size(const std::vector<torch::Tensor>& inputs) {
    TORCH_CHECK(!inputs.empty() && inputs.front().defined(), "video encoder plan requires decoded frames");
    const auto& frames = inputs.front();
    TORCH_CHECK(frames.dim() == 4 && frames.size(0) > 0 && (frames.size(1) == 3 || frames.size(3) == 3),
                "video encoder plan expects nonempty NCHW or NHWC RGB frames");
    (void)dtype_code(frames);
    const auto height = frames.size(3) == 3 ? frames.size(1) : frames.size(2);
    const auto width = frames.size(3) == 3 ? frames.size(2) : frames.size(3);
    TORCH_CHECK(width > 0 && height > 0 && width <= INT_MAX && height <= INT_MAX && !(width & 1) && !(height & 1),
                "video encoder requires positive even geometry in the native dimension range");
    return {static_cast<int>(width), static_cast<int>(height)};
}
StageResourcePlan video_encoder_resource_plan(const std::vector<torch::Tensor>& inputs, int device) {
    const auto [width, height] = video_encoder_frame_size(inputs);
    const auto& frames = inputs.front();
    TORCH_CHECK(VideoEncoderPool::supports(device, width, height), "video geometry exceeds the NVENC cap");
    StageResourcePlan plan; plan.representation = "nvenc-h264";
    // (the frames it holds: Stage::resource_plans_for_inputs adds every input, retained on the card or copied
    // to it, as for every stage; counted here too, they were counted twice)
    // (the clip's two moment totals, held from the first chunk to finish(); beside them, a float chunk's
    // non-finite flag)
    plan.activation_bytes = aligned_device_tensor_bytes(2 * sizeof(double));
    if (frames.scalar_type() != torch::kUInt8)
        plan.activation_bytes = checked_resource_add(plan.activation_bytes,
                                                     aligned_device_tensor_bytes(sizeof(std::int32_t)));
    if (!frames.is_contiguous()) plan.activation_bytes = checked_resource_add(plan.activation_bytes,
        aligned_device_tensor_bytes(frames.nbytes()));
    // set_audio() transfers a possibly strided CUDA waveform to CPU. ATen may
    // materialize a contiguous device source before the D2H copy, so reserve
    // that exact input-sized scratch rather than discovering it in _to_copy.
    for (std::size_t index = 1; index < inputs.size(); ++index)
        if (inputs[index].defined() && inputs[index].is_cuda())
            plan.activation_bytes = checked_resource_add(plan.activation_bytes,
                aligned_device_tensor_bytes(inputs[index].nbytes()));
    // A session opened for this video allocates its surface ring at this exact
    // geometry. Declare the driver allocation against the stage instead of
    // discovering it after the 2 MiB VMM granule has already been committed.
    plan.external_bytes = video_encoder_surface_bytes(static_cast<int>(width),
                                                       static_cast<int>(height), device);
    // No idle session holds this video: one is opened at its size, and the
    // codec's own allocations come with it (measured per million pixels on
    // this card model when a session was opened before: native_measure).
    // Planned inside an encode hold (the execution holds an earmark here), the earmark says which: a
    // reused session and its surfaces exist and are charged already, so nothing external is new; a
    // session to open brings its surfaces and its codec. With no earmark (placement's estimate for a
    // card that holds none) an idle session no other encode is promised counts as reusable.
    std::optional<bool> earmarked_reuse;
    if (const auto& execution = fb::ExecutionScope::current()) {
        auto& pool = VideoEncoderPool::instance();
        std::lock_guard lock(pool.mutex);
        if (const auto* earmark = pool.earmark_of_locked_(device, *execution))
            earmarked_reuse = earmark->session != nullptr;
    }
    if (earmarked_reuse && *earmarked_reuse) plan.external_bytes = 0;
    else if (earmarked_reuse || !VideoEncoderPool::has_idle(device, static_cast<int>(width), static_cast<int>(height)))
        if (const auto per_mpx = native_measure(device, "nvenc_session_bytes_per_mpx"))
            plan.external_bytes = checked_resource_add(plan.external_bytes, static_cast<std::size_t>(
                *per_mpx * (static_cast<double>(width) * static_cast<double>(height) / 1e6)));
    plan.operator_invocations = frames.size(0);
    plan.compute_operations = static_cast<double>(frames.numel());
    plan.complete = true;
    return plan;
}

VideoEncoderSession::Impl::~Impl() {
    teardown();
}

void VideoEncoderSession::Impl::quarantine() noexcept {
    healthy.store(false, std::memory_order_release);
    // No CUDA/NVENC destructors run here: neither a failed flush nor a failed
    // CUDA wait proves that the driver has stopped using these resources.
    // Retain the session permit too. This context requires process recovery;
    // it must not resume allocating while ownership remains unresolved.
    static std::atomic<Resources*> retained{nullptr};
    auto* resources = owned.release();
    if (!resources) return;
    auto* head = retained.load(std::memory_order_relaxed);
    do { resources->next_quarantined = head; }
    while (!retained.compare_exchange_weak(head, resources, std::memory_order_release,
                                           std::memory_order_relaxed));
    poison_device(device_index);
    if (auto* arena = fb::FbCudaAllocator::instance().arena(device_index))
        arena->mark_completion_failed();
}

bool VideoEncoderSession::Impl::teardown() noexcept {
    if (!owned) return true;
    fb::VmmSpace::CaptureSensitiveClaim driver_claim;
    // finish() may leave ownership for the deferred destructor while another
    // card captures. The destructor itself is dispatched under this claim.
    if (!driver_claim) return true;
    try {
        const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index));
        ContextScope ctx_scope(owned->primary.get());
        if (uncertain_submission)
            throw std::runtime_error("NVENC submission completion is unknown");
        if (owned->encoder && initialized) {
            send_eos();
            while (pending_count) collect_one(false);
        }
        // Also covers a conversion whose subsequent map/submit threw.
        native_teardown_boundary("nvenc-stream-settle", "begin", device_index);
        stream.synchronize();
        native_teardown_boundary("nvenc-stream-settle", "end", device_index);
        native_teardown_boundary("nvenc-frame-release", "begin", device_index);
        for (auto& frame : owned->frames)
            if (frame) frame->close();
        owned->frames = {};
        native_teardown_boundary("nvenc-frame-release", "end", device_index);
        native_teardown_boundary("nvenc-encoder-release", "begin", device_index);
        if (owned->encoder) owned->encoder->close();
        owned->encoder.reset();
        native_teardown_boundary("nvenc-encoder-release", "end", device_index);
        initialized = false;
    } catch (const std::exception& error) {
        quarantine();
        try { spdlog::error("nvenc: quarantined session on cuda:{}: {}", device_index, error.what()); }
        catch (...) {}
        return false;
    } catch (...) {
        quarantine();
        return false;
    }
    muxer.reset();
    owned.reset();
    return true;
}

void VideoEncoderSession::Impl::send_eos() {
    if (eos_sent || !owned || !owned->encoder || !initialized) return;
    if (eos_attempted) throw std::runtime_error("NVENC flush completion is unknown");
    eos_attempted = true;
    NV_ENC_PIC_PARAMS eos{};
    eos.version = NV_ENC_PIC_PARAMS_VER;
    eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    nv_check(owned->encoder->get(), nvenc_api().fn.nvEncEncodePicture(owned->encoder->get(), &eos),
             "NvEncEncodePicture(EOS)");
    eos_sent = true;
}

void VideoEncoderSession::Impl::release_front() {
    auto& frame = *owned->frames[pending[pending_head]];
    void* enc = owned->encoder->get();
    if (frame.output_locked) {
        nv_check(enc, nvenc_api().fn.nvEncUnlockBitstream(enc, frame.output.get()), "NvEncUnlockBitstream");
        frame.output_locked = false;
    }
    frame.mapping->unmap();
    frame.mapping.reset();
    frame.completion_proven = false;
    pending_head = (pending_head + 1) % pending.size();
    --pending_count;
}

// Pull one finished packet out of NVENC and push its NALs into the muxer.
void VideoEncoderSession::Impl::collect_one(bool write_packet) {
    if (!pending_count) return;
    void* enc = owned->encoder->get();
    auto& frame = *owned->frames[pending[pending_head]];
    auto& lock = frame.locked;
    if (!frame.completion_proven) {
        lock = {};
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = frame.output.get();
        lock.doNotWait = 0;
        nv_check(enc, nvenc_api().fn.nvEncLockBitstream(enc, &lock), "NvEncLockBitstream");
        frame.output_locked = true;
        frame.completion_proven = true;
    }
    if (!write_packet) { release_front(); return; }
    if (!frame.output_locked)
        throw std::logic_error("NVENC packet already released after failed cleanup");

    try {
        const auto* bytes = static_cast<const std::uint8_t*>(lock.bitstreamBufferPtr);
        const std::size_t len = lock.bitstreamSizeInBytes;
        const std::vector<std::size_t> starts = find_start_codes(bytes, len);
        for (std::size_t i = 0; i < starts.size(); ++i) {
            const std::size_t begin = starts[i];
            const std::size_t end = (i + 1 < starts.size()) ? starts[i + 1] : len;
            // NAL header byte sits right after the (3- or 4-byte) start code.
            std::size_t payload = begin;
            while (payload + 3 <= end &&
                   !(bytes[payload] == 0 && bytes[payload + 1] == 0 && bytes[payload + 2] == 1)) {
                ++payload;
            }
            payload += 3;
            if (payload >= end) continue;
            const int nal_type = bytes[payload] & 0x1f;
            // Drop SEI (6), AUD (9) and filler (12). minimp4 would turn an SEI into
            // its own MP4 sample, which silently doubles the frame count and halves
            // the playback speed.
            if (nal_type == 6 || nal_type == 9 || nal_type == 12) continue;
            muxer->write_nal(bytes + begin, static_cast<int>(end - begin), duration_90k);
        }
    } catch (...) {
        release_front();
        throw;
    }
    release_front();
}

// Convert into an idle frame slot. The slot stays mapped until output completion.
void VideoEncoderSession::Impl::encode_one(const void* frame_ptr, int dtype, int layout) {
    void* enc = owned->encoder->get();

    while (pending_count >= kSubmitAhead) collect_one();
    const int idx = next_buffer;
    auto& frame = *owned->frames[idx];
    if (frame.mapping || frame.output_locked)
        throw std::logic_error("NVENC frame slot reused before completion");
    const int cuda_err = frame_ptr ? rgb_to_nv12_launch(frame_ptr, dtype, layout, w, h, max_height,
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(frame.surface.ptr())),
        frame.surface.pitch(), reinterpret_cast<cudaStream_t>(cu_stream)) : 0;
    if (cuda_err != 0) throw_cuda_error(cuda_err, "video_encoder: rgb_to_nv12 launch failed");
    frame.mapping = std::make_unique<MappedResource>();
    frame.mapping->initialize(enc, frame.registration.get());

    NV_ENC_PIC_PARAMS pic{};
    pic.version = NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth = static_cast<uint32_t>(w);
    pic.inputHeight = static_cast<uint32_t>(h);
    pic.inputPitch = static_cast<uint32_t>(frame.surface.pitch());
    pic.inputBuffer = frame.mapping->get();
    pic.bufferFmt = frame.mapping->format();
    pic.outputBitstream = frame.output.get();
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.frameIdx = static_cast<uint32_t>(frame_index);
    pic.inputTimeStamp = static_cast<uint64_t>(frame_index);
    pic.inputDuration = 1;
    if (frame_index == 0)
        pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;

    // Publish ownership before calling the driver; nothing after acceptance can
    // fail to record it because of host allocation failure.
    pending[(pending_head + pending_count) % pending.size()] = idx;
    ++pending_count;
    uncertain_submission = true;
    const NVENCSTATUS st = nvenc_api().fn.nvEncEncodePicture(enc, &pic);
    if (st != NV_ENC_SUCCESS && st != NV_ENC_ERR_NEED_MORE_INPUT)
        nv_check(enc, st, "NvEncEncodePicture");
    uncertain_submission = false;
    next_buffer = (next_buffer + 1) % kNumBitstreamBuffers;
    ++frame_index;
}

void VideoEncoderSession::Impl::submit(const torch::Tensor& frames) {
    if (finished) throw std::runtime_error("video_encoder: submit() called after finish()");
    if (!owned || !owned->encoder) throw std::runtime_error("video_encoder: submit() on a torn-down session");

    int layout = kLayoutNHWC;
    int64_t fh = 0, fw = 0;
    inspect_frames(frames, layout, fh, fw);

    if (static_cast<int>(fw) != w || static_cast<int>(fh) != h) {
        throw std::runtime_error("video_encoder: submitted frames are " + std::to_string(fw) + "x" +
                                 std::to_string(fh) + " but the session was opened at " + std::to_string(w) +
                                 "x" + std::to_string(h));
    }
    if (frames.device().index() != device_index) {
        throw std::logic_error("video_encoder: submitted frames live on cuda:" +
                                 std::to_string(static_cast<int>(frames.device().index())) +
                                 " but the session encodes on cuda:" + std::to_string(device_index) +
                                 " (moving them would put pixels on the PCIe bus, which this encoder exists "
                                 "to avoid)");
    }

    const int dtype = dtype_code(frames);
    const torch::Tensor src = frames.contiguous();
    const int64_t count = src.size(0);

    const c10::cuda::CUDAGuard device_guard(src.device());
    ContextScope ctx_scope(owned->primary.get());

    // NVENC's I/O streams were bound once, at init, to whatever stream was current
    // then; they cannot be re-bound per call. If the caller produced these frames on
    // a different stream, order the two explicitly instead of racing.
    const c10::cuda::CUDAStream current = at::cuda::getCurrentCUDAStream(device_index);
    if (current.stream() != stream.stream()) {
        at::cuda::CUDAEvent ready;
        ready.record(current);
        ready.block(stream);
    }
    // The caching allocator frees a block on its ALLOCATING stream. We read it on the
    // session stream, so tell the allocator that — otherwise the caller dropping the
    // chunk right after submit() can hand this memory to someone else while the
    // conversion kernel is still reading it.
    c10::cuda::CUDACachingAllocator::recordStream(src.storage().data_ptr(), stream);

    if (src.scalar_type() != torch::kUInt8) {
        auto first_bad = torch::full({1}, INT_MAX, src.options().dtype(torch::kInt32));
        fp8::nan_flag_first(src, 0, first_bad);
        FB_CHECK_REASON(transfer_prepared_scalar<int>(first_bad) == INT_MAX, ErrorReason::OutputNonFinite,
                        "video encoder input contains non-finite pixels");
    }
    // The clip's moments, for finish()'s refusal of a clip of one flat colour (owner incident 2026-08-11: an
    // all-green clip was delivered). One kernel over the chunk where it lies, on the caller's current stream
    // (the one the session stream was ordered after, above): no copy of the chunk, and nothing read back here
    // (finish() reads the two totals once). Chunks of different representations add on one scale, so a constant clip sent as uint8
    // and as float is still seen constant.
    {
        if (!clip_moments.defined()) clip_moments = torch::zeros({2}, src.options().dtype(torch::kFloat64));
        // (a chunk sent on another stream than the last adds after it: the totals are one tensor)
        if (clip_moments_stream && clip_moments_stream->stream() != current.stream()) {
            at::cuda::CUDAEvent added;
            added.record(*clip_moments_stream);
            added.block(current);
        }
        const auto samples = src.numel();
        const int launched = rgb_moments_launch(src.const_data_ptr(), dtype, static_cast<std::size_t>(samples),
                                                clip_moments.data_ptr<double>(), current.stream());
        if (launched != 0) throw_cuda_error(launched, "video_encoder: rgb_moments launch failed");
        clip_moments_stream = current;
        clip_samples += samples;
    }

    const std::size_t elem_size = src.element_size();
    const std::size_t frame_elems = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
    const auto* base = static_cast<const std::uint8_t*>(src.data_ptr());

    for (int64_t i = 0; i < count; ++i) {
        encode_one(base + static_cast<std::size_t>(i) * frame_elems * elem_size, dtype, layout);
    }
}

// ---------------------------------------------------------------------------
// AAC-LC audio track (fdk-aac)
//
// THE ONLY PART OF THIS FILE THAT RUNS ON THE CPU, and unavoidably so: there is
// no NVENC-equivalent for audio. The cost is bounded and tiny next to the video
// path — a 5-second stereo clip is ~320 KiB of PCM and encodes in single-digit
// milliseconds — whereas the video never leaves VRAM until it is already H.264.
// ---------------------------------------------------------------------------
void VideoEncoderSession::Impl::mux_audio() {
    HANDLE_AACENCODER enc = nullptr;
    if (aacEncOpen(&enc, 0, static_cast<unsigned>(audio_channels)) != AACENC_OK)
        throw std::runtime_error("video_encoder: aacEncOpen failed");
    struct EncGuard {
        HANDLE_AACENCODER h;
        ~EncGuard() { if (h) aacEncClose(&h); }
    } guard{enc};

    auto setp = [&](AACENC_PARAM p, unsigned v) {
        if (aacEncoder_SetParam(enc, p, v) != AACENC_OK)
            throw std::runtime_error("video_encoder: aacEncoder_SetParam failed");
    };
    setp(AACENC_AOT, 2);                                  // AAC-LC
    setp(AACENC_SAMPLERATE, static_cast<unsigned>(audio_rate));
    setp(AACENC_CHANNELMODE, static_cast<unsigned>(audio_channels));   // 1 = mono, 2 = stereo
    setp(AACENC_CHANNELORDER, 1);                         // WAVE order (L, R)
    setp(AACENC_BITRATE, static_cast<unsigned>(96000 * audio_channels));
    // RAW: the samples go into MP4 as-is, with the config carried in the esds
    // box. An ADTS header per frame here would make every sample start with 7
    // bytes of garbage as far as the MP4 demuxer is concerned.
    setp(AACENC_TRANSMUX, 0);
    setp(AACENC_AFTERBURNER, 1);

    if (aacEncEncode(enc, nullptr, nullptr, nullptr, nullptr) != AACENC_OK)
        throw std::runtime_error("video_encoder: aacEncEncode(init) failed");

    AACENC_InfoStruct info{};
    if (aacEncInfo(enc, &info) != AACENC_OK)
        throw std::runtime_error("video_encoder: aacEncInfo failed");

    muxer->add_audio_aac(audio_rate, audio_channels, info.confBuf,
                         static_cast<int>(info.confSize));

    const int frame_samples = static_cast<int>(info.frameLength);   // per channel
    const int chunk = frame_samples * audio_channels;
    std::vector<std::uint8_t> out(std::max<std::size_t>(1024, info.maxOutBufBytes));

    std::size_t pos = 0;
    const std::size_t total = audio_pcm.size();
    // Feed one AAC frame at a time, zero-padding the tail so the last partial
    // frame is still emitted rather than swallowed by the encoder's lookahead.
    while (pos < total) {
        std::vector<std::int16_t> in(static_cast<std::size_t>(chunk), 0);
        const std::size_t n = std::min<std::size_t>(chunk, total - pos);
        std::memcpy(in.data(), audio_pcm.data() + pos, n * sizeof(std::int16_t));
        pos += n;

        void* in_bufs[1] = { in.data() };
        INT in_ids[1] = { IN_AUDIO_DATA };
        INT in_sizes[1] = { static_cast<INT>(in.size() * sizeof(std::int16_t)) };
        INT in_el[1] = { static_cast<INT>(sizeof(std::int16_t)) };
        AACENC_BufDesc in_desc{1, in_bufs, in_ids, in_sizes, in_el};

        void* out_bufs[1] = { out.data() };
        INT out_ids[1] = { OUT_BITSTREAM_DATA };
        INT out_sizes[1] = { static_cast<INT>(out.size()) };
        INT out_el[1] = { 1 };
        AACENC_BufDesc out_desc{1, out_bufs, out_ids, out_sizes, out_el};

        AACENC_InArgs in_args{};
        in_args.numInSamples = static_cast<INT>(in.size());
        AACENC_OutArgs out_args{};

        const AACENC_ERROR rc = aacEncEncode(enc, &in_desc, &out_desc, &in_args, &out_args);
        if (rc != AACENC_OK && rc != AACENC_ENCODE_EOF)
            throw std::runtime_error("video_encoder: aacEncEncode failed (" +
                                     std::to_string(static_cast<int>(rc)) + ")");
        if (out_args.numOutBytes > 0)
            muxer->write_audio(out.data(), out_args.numOutBytes,
                               static_cast<unsigned>(frame_samples));
    }
    // Drain the encoder's internal delay.
    for (;;) {
        void* out_bufs[1] = { out.data() };
        INT out_ids[1] = { OUT_BITSTREAM_DATA };
        INT out_sizes[1] = { static_cast<INT>(out.size()) };
        INT out_el[1] = { 1 };
        AACENC_BufDesc out_desc{1, out_bufs, out_ids, out_sizes, out_el};
        AACENC_BufDesc in_desc{0, nullptr, nullptr, nullptr, nullptr};
        AACENC_InArgs in_args{};
        in_args.numInSamples = -1;      // flush
        AACENC_OutArgs out_args{};
        const AACENC_ERROR rc = aacEncEncode(enc, &in_desc, &out_desc, &in_args, &out_args);
        // Error FIRST: with the break test ahead of it, a genuine encode
        // failure (numOutBytes == 0) read as end-of-stream and silently
        // truncated the audio track.
        if (rc != AACENC_OK && rc != AACENC_ENCODE_EOF)
            throw std::runtime_error("video_encoder: aacEncEncode(flush) failed");
        if (rc == AACENC_ENCODE_EOF || out_args.numOutBytes <= 0) break;
        muxer->write_audio(out.data(), out_args.numOutBytes,
                           static_cast<unsigned>(frame_samples));
    }
}

std::vector<std::uint8_t> VideoEncoderSession::Impl::finish() {
    if (finished) throw std::runtime_error("video_encoder: finish() called twice on the same session");
    if (!owned || !owned->encoder || !muxer) throw std::runtime_error("video_encoder: finish() on a torn-down session");
    if (frame_index == 0) throw std::runtime_error("video_encoder: finish() with no frames submitted");

    // A clip of one flat colour is never a render (a degenerate latent, or the conversion of garbage): the
    // encode fails, and with it the stage and the job, so nothing broken is delivered (the engine does not
    // run the job again: what follows a failed job is the bot's). Judged once, over the whole clip, as
    // 3d7f2d49 left it.
    {
        double sum = 0.0, squares = 0.0;
        if (clip_moments.defined()) {
            const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index));
            ContextScope ctx_scope(owned->primary.get());
            // (the totals are read on this thread's stream: after the last kernel that added to them, which
            // submit() ordered after every one before it)
            const auto reading = at::cuda::getCurrentCUDAStream(device_index);
            if (clip_moments_stream && clip_moments_stream->stream() != reading.stream()) {
                at::cuda::CUDAEvent added;
                added.record(*clip_moments_stream);
                added.block(reading);
            }
            const auto totals = transfer_prepared_tensor(clip_moments, torch::Device(torch::kCPU));
            sum = totals[0].item<double>();
            squares = totals[1].item<double>();
            clip_moments = torch::Tensor{}; clip_moments_stream.reset();
        }
        const double samples = static_cast<double>(clip_samples);
        const double mean = clip_samples > 0 ? sum / samples : 0.0;
        const double deviation = clip_samples > 0 ? std::sqrt(std::max(0.0, squares / samples - mean * mean)) : 0.0;
        spdlog::info("[video-stats] clip samples={} mean={:.4f} std={:.4f} normalized",
                     static_cast<long long>(clip_samples), mean, deviation);
        if (!(deviation >= kLeastClipDeviation)) {
            spdlog::error("[tripwire] DEGENERATE VIDEO OUTPUT on cuda:{}: mean={:.4f} std={:.6f}, a constant clip; "
                          "failing the encode so it is not delivered", device_index, mean, deviation);
            throw std::runtime_error("degenerate video output (constant frames): the encode is failed so a broken "
                                     "clip is not delivered");
        }
    }

    std::vector<std::uint8_t> mp4;
    {
        const c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device_index));
        ContextScope ctx_scope(owned->primary.get());

        send_eos();
        while (pending_count) collect_one();

        // Audio last, on the SAME muxer. minimp4 is in non-sequential mode, so
        // it records each sample's offset as it goes and writes moov at close —
        // the two tracks do not have to be interleaved in submission order for
        // the file to play interleaved.
        if (!audio_pcm.empty()) mux_audio();

        mp4 = muxer->finish();
        finished = true;
        // The registered surfaces and codec remain owned by the boot pool.
        stream.synchronize();
        muxer.reset();
    }

    // moov currently trails mdat; relocate it and fix the absolute chunk offsets. The
    // sample count only became known a few lines ago, which is fine: this pass reads
    // the tables minimp4 actually wrote.
    std::vector<std::uint8_t> out = make_faststart(mp4);

    spdlog::debug("nvenc: encoded {} frames {}x{} @ {}/{} fps -> {} bytes ({} KiB)", frame_index, w, h,
                  p.fps_num, p.fps_den, out.size(), out.size() / 1024);
    return out;
}

// ---------------------------------------------------------------------------
// VideoEncoderSession — public shell
// ---------------------------------------------------------------------------

VideoEncoderSession::VideoEncoderSession(const VideoEncodeParams& p, int device_index) {
    // Validate before Impl's member initialisers run, so a bad request never even
    // takes an NVENC session slot.
    const NvencApi& api = nvenc_api();
    if (!api.ok) {
        throw std::runtime_error("video_encoder: NVENC unavailable — " +
                                 (api.why.empty() ? std::string("unknown reason") : api.why));
    }
    if (device_index < 0 || device_index >= static_cast<int>(c10::cuda::device_count())) {
        throw std::logic_error("video_encoder: invalid CUDA device index " + std::to_string(device_index));
    }
    if (p.width <= 0 || p.height <= 0) {
        throw std::runtime_error("video_encoder: a streaming session needs params.width/height up front "
                                 "(no frames exist yet to infer them from)");
    }
    // 4:2:0 chroma subsampling: a 2x2 luma quad must always be whole.
    if ((p.width & 1) || (p.height & 1)) {
        throw std::runtime_error("video_encoder: width and height must both be even for H.264 4:2:0 (got " +
                                 std::to_string(p.width) + "x" + std::to_string(p.height) + ")");
    }
    if (p.fps_num <= 0 || p.fps_den <= 0) {
        throw std::runtime_error("video_encoder: fps_num and fps_den must both be positive");
    }
    if (p.cq < 0 || p.cq > 51) {
        throw std::logic_error("video_encoder: cq must be in [0,51], got " + std::to_string(p.cq));
    }

    auto* arena = fb::FbCudaAllocator::instance().arena(device_index);
    if (!arena) throw std::logic_error("NVENC initialization requires a managed physical arena");
    // (no wait for a slot: the encode's hold earmarked its session, or the slot to open one, before this
    // stage was claimed)
    auto driver_claim = arena->driver_claim();
    if (!driver_claim)
        throw JobFailure(ErrorReason::CardUnavailable,
                         "NVENC initialization device is unavailable or capture is active");
    impl_.reset(VideoEncoderPool::acquire(p, device_index));
}

void VideoEncoderSession::ImplDeleter::operator()(Impl* owned) const noexcept {
    if (owned) VideoEncoderPool::release(owned);
}

VideoEncoderSession::~VideoEncoderSession() = default;

VideoEncoderSession::VideoEncoderSession(VideoEncoderSession&&) noexcept = default;
VideoEncoderSession& VideoEncoderSession::operator=(VideoEncoderSession&&) noexcept = default;

void VideoEncoderSession::submit(const torch::Tensor& frames) {
    if (!impl_) throw std::runtime_error("video_encoder: submit() on a moved-from session");
    auto claim = impl_->retirement_arena->device_claim();
    if (!claim) throw JobFailure(ErrorReason::CardUnavailable, "NVENC submission device is unavailable");
    impl_->submit(frames);
}

std::vector<std::uint8_t> VideoEncoderSession::finish() {
    if (!impl_) throw std::runtime_error("video_encoder: finish() on a moved-from session");
    auto claim = impl_->retirement_arena->device_claim();
    if (!claim) throw JobFailure(ErrorReason::CardUnavailable, "NVENC completion device is unavailable");
    auto result = impl_->finish();
    submitted_ = impl_->frame_index;
    impl_.reset();
    return result;
}

std::int64_t VideoEncoderSession::frames_submitted() const noexcept {
    return impl_ ? impl_->frame_index : submitted_;
}

void VideoEncoderSession::set_audio(const torch::Tensor& waveform, int sample_rate) {
    if (!impl_) throw std::runtime_error("video_encoder: set_audio() on a moved-from session");
    if (!waveform.defined() || waveform.numel() == 0) return;
    // [C, L] float in [-1, 1] -> interleaved int16, on the host. The waveform is
    // ~1 MiB for a 5-second stereo clip, so the D2H is noise next to the video.
    auto w = waveform.dim() == 1 ? waveform.unsqueeze(0) : waveform;
    const int64_t C = w.size(0);
    auto pcm = (w.to(torch::kCPU).to(torch::kFloat32).clamp(-1.0, 1.0) * 32767.0)
                   .round().to(torch::kInt16)
                   .transpose(0, 1).contiguous();          // [L, C] interleaved
    impl_->audio_pcm.assign(pcm.data_ptr<std::int16_t>(),
                            pcm.data_ptr<std::int16_t>() + pcm.numel());
    impl_->audio_rate = sample_rate;
    impl_->audio_channels = static_cast<int>(C);
}

std::vector<std::uint8_t> encode_video_h264_with_audio(const torch::Tensor& frames,
                                                       const torch::Tensor& waveform,
                                                       int sample_rate,
                                                       const VideoEncodeParams& p) {
    int layout = kLayoutNHWC;
    int64_t height = 0, width = 0;
    inspect_frames(frames, layout, height, width);

    VideoEncodeParams q = p;
    q.width  = static_cast<int>(width);
    q.height = static_cast<int>(height);

    VideoEncoderSession enc(q, static_cast<int>(frames.device().index()));
    // Chunked submission, so the whole clip is never duplicated in VRAM — the
    // frames are already there and NVENC reads them in place.
    constexpr int64_t kChunk = 16;
    for (int64_t i = 0; i < frames.size(0); i += kChunk)
        enc.submit(frames.narrow(0, i, std::min(kChunk, frames.size(0) - i)));
    enc.set_audio(waveform, sample_rate);
    return enc.finish();
}

// ---------------------------------------------------------------------------
// One-shot convenience wrapper
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> encode_video_h264(const torch::Tensor& frames, const VideoEncodeParams& p) {
    int layout = kLayoutNHWC;
    int64_t height = 0, width = 0;
    inspect_frames(frames, layout, height, width);

    if (p.width > 0 && p.width != static_cast<int>(width)) {
        throw std::runtime_error("video_encoder: params.width " + std::to_string(p.width) +
                                 " != tensor width " + std::to_string(width));
    }
    if (p.height > 0 && p.height != static_cast<int>(height)) {
        throw std::runtime_error("video_encoder: params.height " + std::to_string(p.height) +
                                 " != tensor height " + std::to_string(height));
    }

    VideoEncodeParams q = p;
    q.width = static_cast<int>(width);
    q.height = static_cast<int>(height);

    VideoEncoderSession session(q, static_cast<int>(frames.device().index()));
    session.submit(frames);
    return session.finish();
}

}  // namespace foxburrow
