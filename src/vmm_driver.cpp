// vmm_driver.cpp — see the header. dlsym-resolved, never linked.

#include "foxburrow/vmm_driver.hpp"

#include <dlfcn.h>

#include <array>
#include <atomic>
#include <mutex>

namespace fb::vmm {

namespace {

template <typename Fn>
bool resolve(void* handle, const char* name, Fn& out) {
    void* sym = ::dlsym(RTLD_DEFAULT, name);
    if (!sym && handle) sym = ::dlsym(handle, name);
    out = reinterpret_cast<Fn>(sym);
    return out != nullptr;
}

Api build() {
    Api a;
    void* h = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    const auto need = [&](const char* n, auto& fn) {
        if (!resolve(h, n, fn) && a.why.empty()) a.why = n;
    };
    need("cuGetErrorString", a.GetErrorString);
    need("cuCtxGetCurrent", a.CtxGetCurrent);
    need("cuCtxPushCurrent_v2", a.CtxPushCurrent);
    need("cuCtxPopCurrent_v2", a.CtxPopCurrent);
    need("cuDevicePrimaryCtxRetain", a.DevicePrimaryCtxRetain);
    need("cuMemGetAllocationGranularity", a.MemGetAllocationGranularity);
    need("cuMemAddressReserve", a.MemAddressReserve);
    need("cuMemAddressFree", a.MemAddressFree);
    need("cuMemCreate", a.MemCreate);
    need("cuMemRelease", a.MemRelease);
    need("cuMemMap", a.MemMap);
    need("cuMemUnmap", a.MemUnmap);
    need("cuMemSetAccess", a.MemSetAccess);
    a.ok = a.why.empty();
    return a;
}

}  // namespace

const Api& api() noexcept {
    static const Api a = build();
    return a;
}

namespace {
constexpr std::size_t kMaxDevices = 64;

// One retained primary context per device. Arenas retain their VA and physical
// handles for process lifetime (and deliberately leak them after a poisoned
// context), so a process-lifetime context reference is the matching ownership
// model. The fast path is one atomic load; the mutex is paid once per card.
std::array<std::atomic<CUcontext>, kMaxDevices> g_primary{};
std::mutex g_primary_mu;

CUcontext primary_context(int device, CUresult& result) noexcept {
    result = CUDA_ERROR_INVALID_DEVICE;
    if (device < 0 || device >= static_cast<int>(g_primary.size())) return nullptr;
    auto& slot = g_primary[static_cast<std::size_t>(device)];
    if (auto* cached = slot.load(std::memory_order_acquire)) {
        result = CUDA_SUCCESS;
        return cached;
    }
    std::lock_guard<std::mutex> lock(g_primary_mu);
    if (auto* cached = slot.load(std::memory_order_relaxed)) {
        result = CUDA_SUCCESS;
        return cached;
    }
    const auto& a = api();
    if (!a.ok) {
        result = CUDA_ERROR_NOT_INITIALIZED;
        return nullptr;
    }
    CUcontext retained = nullptr;
    result = a.DevicePrimaryCtxRetain(&retained, static_cast<CUdevice>(device));
    if (result != CUDA_SUCCESS || retained == nullptr) return nullptr;
    slot.store(retained, std::memory_order_release);
    return retained;
}

// Per-device granularity cache. 0 = not yet asked, ~0 = asked and unusable.
constexpr std::size_t kUnusable = ~static_cast<std::size_t>(0);
std::array<std::size_t, kMaxDevices> g_gran{};
std::mutex                  g_gran_mu;
}  // namespace

DeviceContextGuard::DeviceContextGuard(int device, CUcontext expected) noexcept {
    const Api& a = api();
    if (!a.ok) {
        result_ = CUDA_ERROR_NOT_INITIALIZED;
        return;
    }
    CUresult retained = CUDA_SUCCESS;
    context_ = expected != nullptr ? expected : primary_context(device, retained);
    if (context_ == nullptr || retained != CUDA_SUCCESS) {
        result_ = retained;
        context_ = nullptr;
        return;
    }
    CUcontext current = nullptr;
    result_ = a.CtxGetCurrent(&current);
    if (result_ != CUDA_SUCCESS) {
        context_ = nullptr;
        return;
    }
    if (current == context_) return;
    result_ = a.CtxPushCurrent(context_);
    if (result_ != CUDA_SUCCESS) {
        context_ = nullptr;
        return;
    }
    pushed_ = true;
}

DeviceContextGuard::~DeviceContextGuard() noexcept { release(); }

void DeviceContextGuard::release() noexcept {
    if (!pushed_) return;
    pushed_ = false;
    CUcontext popped = nullptr;
    const auto rc = api().CtxPopCurrent(&popped);
    if (rc != CUDA_SUCCESS || popped != context_) result_ = rc != CUDA_SUCCESS
        ? rc : CUDA_ERROR_INVALID_CONTEXT;
}

std::size_t granularity(int device) noexcept {
    if (device < 0 || device >= static_cast<int>(g_gran.size())) return 0;
    {
        std::lock_guard<std::mutex> lk(g_gran_mu);
        const std::size_t cached = g_gran[static_cast<std::size_t>(device)];
        if (cached == kUnusable) return 0;
        if (cached != 0) return cached;
    }
    const Api& a = api();
    if (!a.ok) {
        std::lock_guard<std::mutex> lk(g_gran_mu);
        g_gran[static_cast<std::size_t>(device)] = kUnusable;
        return 0;
    }
    DeviceContextGuard context(device);
    if (!context) {
        std::lock_guard<std::mutex> lk(g_gran_mu);
        g_gran[static_cast<std::size_t>(device)] = kUnusable;
        return 0;
    }
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    std::size_t g = 0;
    const CUresult r = a.MemGetAllocationGranularity(
        &g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    std::lock_guard<std::mutex> lk(g_gran_mu);
    g_gran[static_cast<std::size_t>(device)] =
        (r == CUDA_SUCCESS && g != 0) ? g : kUnusable;
    return (r == CUDA_SUCCESS && g != 0) ? g : 0;
}

bool usable(int device) noexcept { return granularity(device) != 0; }

std::string error_string(CUresult r) {
    const Api& a = api();
    if (a.ok && a.GetErrorString != nullptr) {
        const char* s = nullptr;
        if (a.GetErrorString(r, &s) == CUDA_SUCCESS && s != nullptr) return s;
    }
    return "CUresult " + std::to_string(static_cast<int>(r));
}

}  // namespace fb::vmm
