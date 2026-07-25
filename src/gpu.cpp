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
#include <exception>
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

Gpu::Gpu(int index, int cuda_index, int split_slot, int split_count,
         std::string uuid, std::string name,
         cudaDeviceProp props, EventBus* bus)
    : index_(index),
      cuda_index_(cuda_index),
      split_slot_(split_slot),
      split_count_(split_count > 1 ? split_count : 1),
      uuid_(std::move(uuid)),
      name_(std::move(name)),
      props_(props),
      arch_(arch_from_cc(props.major, props.minor)),
      cc_(props.major * 10 + props.minor),
      numa_node_(read_numa_node(cuda_index)),   // NUMA is a PHYSICAL-device property
      bus_(bus) {
    // Split lanes each get a distinct pool stream on the physical device so their
    // kernels overlap; a non-split card keeps the default stream (identical
    // scheduling to pre-split). getStreamFromPool touches the device, so guard it.
    if (split_count_ > 1) {
        c10::cuda::CUDAGuard g(static_cast<int8_t>(cuda_index_));
        stream_ = c10::cuda::getStreamFromPool(/*isHighPriority=*/false,
                                               static_cast<c10::DeviceIndex>(cuda_index_));
    }
}

c10::cuda::CUDAStream Gpu::stream() const {
    return stream_ ? *stream_
                   : c10::cuda::getDefaultCUDAStream(static_cast<c10::DeviceIndex>(cuda_index_));
}

// audit: move ctor/assignment DELETED (gpu.hpp) — they abandoned the running probe threads
// (UAF on the moved-from `this`) and mutated fields under a live thread. Gpu is pinned once
// probes start (stored as unique_ptr<Gpu>), so the definitions are removed.

Gpu::~Gpu() {
    nvml_stop_.store(true, std::memory_order_release);
    if (nvml_probe_thread_.joinable()) nvml_probe_thread_.join();
    recovery_probe_stop_.store(true, std::memory_order_release);
    if (recovery_probe_thread_.joinable()) recovery_probe_thread_.join();
}

std::string Gpu::offline_reason() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return offline_reason_;
}

std::chrono::steady_clock::time_point Gpu::last_error_at() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return last_error_at_;
}

std::chrono::steady_clock::time_point Gpu::last_teardown_at() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return last_teardown_at_;
}

void Gpu::record_teardown() {
    std::lock_guard<std::mutex> lk(state_mu_);
    last_teardown_at_ = std::chrono::steady_clock::now();
}

std::size_t Gpu::total_vram_bytes() const {
    return static_cast<std::size_t>(props_.totalGlobalMem);
}

std::size_t Gpu::free_vram_bytes() const {
    c10::cuda::CUDAGuard guard(static_cast<int8_t>(cuda_index_));   // PHYSICAL device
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

void Gpu::go_offline(std::string reason, bool announce) {
    Power prev = power_.exchange(Power::Offline, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        // First reason wins: only the transition INTO Offline records the root
        // cause. A later/concurrent go_offline (prev already Offline) is a
        // cascade — overwriting offline_reason_ here would lose the meaningful
        // original. error_count_/last_error_at_ still track every call.
        if (prev != Power::Offline) {
            offline_reason_ = std::move(reason);
        }
        last_error_at_  = std::chrono::steady_clock::now();
    }
    error_count_.fetch_add(1, std::memory_order_acq_rel);
    // announce=false → a LOCAL sticky-fault card exclusion: the card is Offline (scheduler_driver skips
    // non-Online) but we do NOT publish GpuOffline, which the bot would treat as a whole-burrow-down
    // (MarkBurrowDown + re-queue every job on the burrow's healthy cards). The bot instead picks up the
    // reduced capacity on the next status_update. (audit B3 — a sticky context fault bricks ONE card.)
    if (prev != Power::Offline && bus_ && announce) {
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

void Gpu::bump_pending(std::ptrdiff_t delta) {
    if (delta >= 0) {
        pending_work_.fetch_add(static_cast<std::size_t>(delta),
                                std::memory_order_acq_rel);
    } else {
        const auto sub = static_cast<std::size_t>(-delta);
        std::size_t cur = pending_work_.load(std::memory_order_acquire);
        while (cur > 0
               && !pending_work_.compare_exchange_weak(
                      cur, cur > sub ? cur - sub : 0,
                      std::memory_order_acq_rel)) {
            // CAS retry.
        }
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

void Gpu::set_active_model(std::string label) {
    std::lock_guard<std::mutex> lk(active_mu_);
    active_model_ = std::move(label);
    active_since_ = std::chrono::steady_clock::now();
}

void Gpu::clear_active_model() {
    std::lock_guard<std::mutex> lk(active_mu_);
    active_model_.clear();
    current_op_.clear();
    active_since_ = {};
}

std::string Gpu::active_model() const {
    std::lock_guard<std::mutex> lk(active_mu_);
    return active_model_;
}

double Gpu::active_model_age_s() const {
    std::lock_guard<std::mutex> lk(active_mu_);
    if (active_model_.empty()) return 0.0;
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - active_since_).count();
}

void Gpu::set_current_op(std::string op) {
    std::lock_guard<std::mutex> lk(active_mu_);
    current_op_ = std::move(op);
}

std::string Gpu::current_op() const {
    std::lock_guard<std::mutex> lk(active_mu_);
    return current_op_;
}

double Gpu::current_op_running_ms() const {   // §S.3.1 wall-ms the running stage has consumed
    std::lock_guard<std::mutex> lk(active_mu_);
    if (current_op_.empty() || active_since_.time_since_epoch().count() == 0) return 0.0;
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - active_since_).count();
}

void Gpu::set_throttling(bool throttling, int temperature_c, std::string reason) {
    temperature_c_.store(temperature_c, std::memory_order_release);
    const bool prev = throttled_.exchange(throttling, std::memory_order_acq_rel);
    if (prev != throttling) {
        spdlog::info("[cuda:{}] {} @ {}°C{}", index_,
                     throttling ? "THROTTLING" : "throttle cleared",
                     temperature_c,
                     throttling && !reason.empty() ? " [" + reason + "]" : "");
        if (bus_) {
            bus_->publish(GpuThrottle{index_, temperature_c, throttling,
                                      std::move(reason)});
        }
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

// Decode the active NVML clock-throttle reason bits into a comma-joined
// human string (e.g. "hw_thermal", "sw_power_cap,hw_power_brake"). 86°C with
// "hw_thermal" is a real heat problem; 58°C with "sw_power_cap" is just the
// card hitting its power limit — same boolean, very different meaning, which
// is exactly why the specific reason is worth recording.
std::string decode_throttle_reasons(unsigned long long bits) {
    struct R { unsigned long long bit; const char* name; };
    static const R kReasons[] = {
        { nvmlClocksThrottleReasonSwPowerCap,           "sw_power_cap"   },
        { nvmlClocksThrottleReasonHwSlowdown,           "hw_slowdown"    },
        { nvmlClocksThrottleReasonHwThermalSlowdown,    "hw_thermal"     },
        { nvmlClocksThrottleReasonSwThermalSlowdown,    "sw_thermal"     },
        { nvmlClocksThrottleReasonHwPowerBrakeSlowdown, "hw_power_brake" },
        { nvmlClocksThrottleReasonSyncBoost,            "sync_boost"     },
        { nvmlClocksThrottleReasonDisplayClockSetting,  "display_clock"  },
    };
    std::string out;
    for (const auto& r : kReasons) {
        if (bits & r.bit) { if (!out.empty()) out += ","; out += r.name; }
    }
    if (out.empty() && bits != 0) out = "unknown";   // a bit we don't name
    return out;
}

}  // namespace

void Gpu::start_recovery_probe(int probe_interval_s) {
    // Idempotent — already running, don't start again.
    bool expected = false;
    if (!recovery_probe_running_.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel)) {
        return;
    }
    recovery_probe_stop_.store(false, std::memory_order_release);
    // Join any prior probe thread that already exited (rare; CAS above
    // prevents two-running, but a previous run that returned voluntarily
    // leaves the thread joinable).
    if (recovery_probe_thread_.joinable()) recovery_probe_thread_.join();

    const int idx = cuda_index_;   // recovery probe targets the PHYSICAL device
    const int interval = std::max(1, probe_interval_s);
    recovery_probe_thread_ = std::thread([this, idx, interval]{
      try {
        spdlog::info("[cuda:{}] recovery probe: started (interval={}s)",
                     idx, interval);
        while (!recovery_probe_stop_.load(std::memory_order_acquire)) {
            // Sleep first so we don't probe the moment the OOM fired.
            for (int s = 0; s < interval && !recovery_probe_stop_.load(); ++s) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
            if (recovery_probe_stop_.load()) break;
            // Already online? (External admin recovery, maybe.)
            if (power_status() == Power::Online) {
                recovery_probe_running_.store(false, std::memory_order_release);
                spdlog::info("[cuda:{}] recovery probe: already online; exiting",
                             idx);
                return;
            }
            // Small allocation test on the device. Drain PyTorch's
            // caching allocator FIRST — the OOM cascade exhausted
            // recovery, but PyTorch may still be holding allocator
            // pool memory it hasn't returned to the driver. emptyCache
            // hands those blocks back. If the driver can then satisfy
            // 16 MiB the card has effectively recovered.
            void* p = nullptr;
            cudaError_t err = cudaSuccess;
            {
                c10::cuda::CUDAGuard g(static_cast<int8_t>(idx));
                c10::cuda::CUDACachingAllocator::emptyCache();
                err = cudaMalloc(&p, 16ULL * 1024 * 1024);
                if (err == cudaSuccess && p) cudaFree(p);
            }
            if (err == cudaSuccess) {
                spdlog::warn("[cuda:{}] recovery probe: 16 MiB alloc passed — "
                             "bringing GPU back ONLINE",
                             idx);
                go_online();
                recovery_probe_running_.store(false, std::memory_order_release);
                return;
            }
            spdlog::info("[cuda:{}] recovery probe: 16 MiB alloc failed ({}); "
                         "retrying in {}s",
                         idx, cudaGetErrorString(err), interval);
        }
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::info("[cuda:{}] recovery probe: stop requested; exiting", idx);
      } catch (const std::exception& e) {
        // A probe failure (e.g. CUDAGuard/emptyCache throwing, or a Boost
        // system_error) must NEVER escape the thread body — an uncaught
        // exception here would call std::terminate and abort the whole
        // daemon. Log and swallow so the card just stays offline.
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::error("[cuda:{}] recovery probe: aborted by exception ({}); "
                      "probe stopped", idx, e.what());
      } catch (...) {
        recovery_probe_running_.store(false, std::memory_order_release);
        spdlog::error("[cuda:{}] recovery probe: aborted by unknown exception; "
                      "probe stopped", idx);
      }
    });
}

void Gpu::start_nvml_probe() {
    if (nvml_probe_thread_.joinable()) return;
    ensure_nvml_init();
    if (!g_nvml_ok.load(std::memory_order_acquire)) return;
    nvml_probe_thread_ = std::thread([this]{
        nvmlDevice_t dev{};
        // Resolve the NVML handle by UUID, NOT by index: NVML enumerates by PCI
        // bus order while CUDA uses its own order (and CUDA_VISIBLE_DEVICES
        // remaps CUDA indices entirely), so the NVML index ≠ this->index_. Using
        // the index read temperature/power/throttle off the WRONG card. The UUID
        // is the same string on both sides (CUDA cudaGetDeviceProperties →
        // canonical "GPU-..."; NVML resolves it directly), so it's unambiguous.
        if (nvmlDeviceGetHandleByUUID(uuid_.c_str(), &dev) != NVML_SUCCESS) {
            spdlog::warn("nvml: GetHandleByUUID({}) failed for cuda:{}", uuid_, index_);
            return;
        }
        while (!nvml_stop_.load(std::memory_order_acquire)) {
            unsigned int temp = 0;
            unsigned long long throttle_reasons = 0;
            unsigned int power_mw = 0;
            // These two are deprecated in newer NVML headers in favor of the
            // *V / *EventReasons variants, which aren't uniformly available
            // across the driver versions the fleet runs. The legacy calls work
            // identically; suppress the deprecation locally rather than change
            // telemetry behavior across the fleet.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
            nvmlDeviceGetCurrentClocksThrottleReasons(dev, &throttle_reasons);
#pragma GCC diagnostic pop
            nvmlDeviceGetPowerUsage(dev, &power_mw);
            // The "non-throttling" mask: GpuIdle + Applications Clocks
            // Setting. Anything else is a real throttle reason.
            constexpr unsigned long long kNonThrottle =
                nvmlClocksThrottleReasonGpuIdle
              | nvmlClocksThrottleReasonApplicationsClocksSetting
              | nvmlClocksThrottleReasonNone;
            const unsigned long long real = throttle_reasons & ~kNonThrottle;
            const bool throttling = real != 0;
            set_throttling(throttling, static_cast<int>(temp),
                           throttling ? decode_throttle_reasons(real)
                                      : std::string{});
            power_draw_w_.store(static_cast<int>(power_mw / 1000),
                                std::memory_order_release);
            for (int i = 0; i < 50 && !nvml_stop_.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    });
}

}  // namespace foxburrow
