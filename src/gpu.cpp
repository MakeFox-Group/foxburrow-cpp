#include "foxburrow/gpu.hpp"

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/vram_registry.hpp"

#include <cuda_runtime.h>
#include <nvml.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace foxburrow {

std::string_view to_string(GpuArch a) {
    switch (a) {
        case GpuArch::Pascal:    return "Pascal";
        case GpuArch::Volta:     return "Volta";
        case GpuArch::Turing:    return "Turing";
        case GpuArch::Ampere:    return "Ampere";
        case GpuArch::Ada:       return "Ada";
        case GpuArch::Hopper:    return "Hopper";
        case GpuArch::Blackwell: return "Blackwell";
        default:                 return "Unknown";
    }
}

GpuArch Gpu::arch_from_cc(int major, int minor) {
    int cc = major * 10 + minor;
    if (cc >= 120) return GpuArch::Blackwell;
    if (cc >= 90)  return GpuArch::Hopper;
    if (cc == 89)  return GpuArch::Ada;
    if (cc >= 80)  return GpuArch::Ampere;
    if (cc == 75)  return GpuArch::Turing;
    if (cc >= 70)  return GpuArch::Volta;
    if (cc >= 60)  return GpuArch::Pascal;
    return GpuArch::Unknown;
}

int Gpu::read_numa_node(int cuda_index) {
    // /sys/bus/pci/devices/<bus_id>/numa_node
    // bus_id from cudaDeviceGetPCIBusId is "0000:65:00.0"
    char busid[32]{};
    if (cudaDeviceGetPCIBusId(busid, sizeof(busid), cuda_index)
        != cudaSuccess) {
        return -1;
    }

    // Lowercase the bus id (sysfs paths use lowercase).
    for (auto* p = busid; *p; ++p) {
        if (*p >= 'A' && *p <= 'Z') *p = static_cast<char>(*p - 'A' + 'a');
    }

    std::string path = "/sys/bus/pci/devices/" + std::string(busid) + "/numa_node";
    std::ifstream f(path);
    if (!f) return -1;
    int node = -1;
    f >> node;
    // Linux returns -1 for devices on single-node systems. Map to 0 so
    // the scheduler treats it as "the only node" rather than "unknown".
    return node < 0 ? 0 : node;
}

Gpu::Gpu(int index, std::string uuid, std::string name,
         cudaDeviceProp props, EventBus* bus)
    : index_(index),
      uuid_(std::move(uuid)),
      name_(std::move(name)),
      props_(props),
      arch_(arch_from_cc(props.major, props.minor)),
      cc_(props.major * 10 + props.minor),
      numa_node_(read_numa_node(index)),
      bus_(bus) {}

Gpu::Gpu(Gpu&& other) noexcept
    : index_(other.index_),
      uuid_(std::move(other.uuid_)),
      name_(std::move(other.name_)),
      props_(other.props_),
      arch_(other.arch_),
      cc_(other.cc_),
      numa_node_(other.numa_node_),
      bus_(other.bus_),
      power_(other.power_.load()),
      busy_(other.busy_.load()),
      error_count_(other.error_count_.load()) {
    std::lock_guard<std::mutex> lk(other.state_mu_);
    offline_reason_ = std::move(other.offline_reason_);
    last_error_at_  = other.last_error_at_;
}

Gpu& Gpu::operator=(Gpu&& other) noexcept {
    if (this == &other) return *this;
    index_     = other.index_;
    uuid_      = std::move(other.uuid_);
    name_      = std::move(other.name_);
    props_     = other.props_;
    arch_      = other.arch_;
    cc_        = other.cc_;
    numa_node_ = other.numa_node_;
    bus_       = other.bus_;
    power_.store(other.power_.load());
    busy_.store(other.busy_.load());
    error_count_.store(other.error_count_.load());
    std::lock_guard<std::mutex> lk(other.state_mu_);
    offline_reason_ = std::move(other.offline_reason_);
    last_error_at_  = other.last_error_at_;
    return *this;
}

Gpu::~Gpu() {
    nvml_stop_.store(true, std::memory_order_release);
    if (nvml_probe_thread_.joinable()) nvml_probe_thread_.join();
}

std::string Gpu::offline_reason() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return offline_reason_;
}

std::chrono::steady_clock::time_point Gpu::last_error_at() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return last_error_at_;
}

std::size_t Gpu::total_vram_bytes() const {
    return static_cast<std::size_t>(props_.totalGlobalMem);
}

std::size_t Gpu::free_vram_bytes() const {
    c10::cuda::CUDAGuard guard(static_cast<int8_t>(index_));
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

std::size_t Gpu::reserved_vram_bytes() const {
    // Sum of cuDNN workspace budget + measured CUDA context overhead.
    // Both populated by Dispatcher::start once it has the per-card
    // INI knobs and an empty cudaMemGetInfo baseline.
    return cudnn_ws_bytes_.load(std::memory_order_acquire)
         + cuda_ctx_bytes_.load(std::memory_order_acquire);
}

void Gpu::set_reserved_overhead(std::size_t cudnn_ws_bytes,
                                std::size_t cuda_ctx_bytes) {
    cudnn_ws_bytes_.store(cudnn_ws_bytes, std::memory_order_release);
    cuda_ctx_bytes_.store(cuda_ctx_bytes, std::memory_order_release);
}

std::size_t Gpu::resident_model_bytes() const {
    auto* reg = vram_registry_for(device());
    return reg ? reg->bytes_resident() : 0;
}

void Gpu::go_offline(std::string reason) {
    Power prev = power_.exchange(Power::Offline, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        offline_reason_ = std::move(reason);
        last_error_at_  = std::chrono::steady_clock::now();
    }
    error_count_.fetch_add(1, std::memory_order_acq_rel);
    if (prev != Power::Offline && bus_) {
        bus_->publish(GpuOffline{index_, offline_reason()});
    }
}

void Gpu::go_online() {
    Power prev = power_.exchange(Power::Online, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        offline_reason_.clear();
    }
    if (prev != Power::Online && bus_) {
        bus_->publish(GpuOnline{index_});
    }
}

void Gpu::set_busy() {
    Busy prev = busy_.exchange(Busy::Busy, std::memory_order_acq_rel);
    if (prev != Busy::Busy && bus_) {
        bus_->publish(GpuBusy{index_});
    }
}

void Gpu::set_ready() {
    Busy prev = busy_.exchange(Busy::Ready, std::memory_order_acq_rel);
    if (prev != Busy::Ready && bus_) {
        bus_->publish(GpuReady{index_});
    }
}

void Gpu::record_error() {
    error_count_.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> lk(state_mu_);
    last_error_at_ = std::chrono::steady_clock::now();
}

void Gpu::set_throttling(bool throttling, int temperature_c) {
    temperature_c_.store(temperature_c, std::memory_order_release);
    const bool prev = throttled_.exchange(throttling, std::memory_order_acq_rel);
    if (prev != throttling && bus_) {
        bus_->publish(GpuThrottle{index_, temperature_c, throttling});
    }
}

namespace {

// One-shot lazy NVML init. Driver-loaded library, ref-counted by NVML
// itself, so calling nvmlInit_v2 + nvmlShutdown per Gpu is safe; we
// just init once at first use for simplicity.
std::once_flag g_nvml_init_flag;
std::atomic<bool> g_nvml_ok{false};

void ensure_nvml_init() {
    std::call_once(g_nvml_init_flag, []{
        if (nvmlInit_v2() == NVML_SUCCESS) {
            g_nvml_ok.store(true, std::memory_order_release);
        } else {
            spdlog::warn("nvml: init failed; GpuThrottle producer disabled");
        }
    });
}

}  // namespace

void Gpu::start_nvml_probe() {
    if (nvml_probe_thread_.joinable()) return;
    ensure_nvml_init();
    if (!g_nvml_ok.load(std::memory_order_acquire)) return;
    nvml_probe_thread_ = std::thread([this]{
        nvmlDevice_t dev{};
        if (nvmlDeviceGetHandleByIndex_v2(static_cast<unsigned>(index_), &dev)
                != NVML_SUCCESS) {
            spdlog::warn("nvml: GetHandleByIndex({}) failed", index_);
            return;
        }
        while (!nvml_stop_.load(std::memory_order_acquire)) {
            unsigned int temp = 0;
            unsigned long long throttle_reasons = 0;
            unsigned int power_mw = 0;
            nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
            nvmlDeviceGetCurrentClocksThrottleReasons(dev, &throttle_reasons);
            nvmlDeviceGetPowerUsage(dev, &power_mw);
            // The "non-throttling" mask: GpuIdle + Applications Clocks
            // Setting. Anything else is a real throttle reason.
            constexpr unsigned long long kNonThrottle =
                nvmlClocksThrottleReasonGpuIdle
              | nvmlClocksThrottleReasonApplicationsClocksSetting
              | nvmlClocksThrottleReasonNone;
            const bool throttling =
                (throttle_reasons & ~kNonThrottle) != 0;
            set_throttling(throttling, static_cast<int>(temp));
            power_draw_w_.store(static_cast<int>(power_mw / 1000),
                                std::memory_order_release);
            for (int i = 0; i < 50 && !nvml_stop_.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    });
}

}  // namespace foxburrow
