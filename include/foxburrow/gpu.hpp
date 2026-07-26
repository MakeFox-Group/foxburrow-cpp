// Gpu — first-class object representing one CUDA device.
//
// One instance per enabled CUDA device, owned by Gpus (see gpus.hpp).
// Replaces the ad-hoc `Dispatcher::Worker` struct's "what is this device?"
// surface. State is observable (Online/Offline + Busy/Ready), and every
// transition publishes an event on the supplied EventBus.
//
// Step 0 scope: identity + status + memory accounting + NUMA detection +
// thermal/power stubs. The execution surface (run(Job&), run(Stage&)) and
// the residency surface (load/evict, registry) land in Step 1.
//
// Thread-safety:
//   - power_status / busy_status / offline_reason / error_count
//       lock-free reads of atomics.
//   - go_online / go_offline / set_busy / set_ready
//       safe from any thread; serialised by an internal mutex.
//   - free_vram_bytes / temperature_c / power_draw_watts
//       direct CUDA/NVML calls; thread-safe.

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <cuda_runtime.h>
#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>

namespace foxburrow {

class EventBus;

// Coarse architecture family for kernel-registry dispatch.
// (Specific compute capability is still available via Gpu::compute_capability.)
enum class GpuArch : std::uint8_t {
    Unknown   = 0,
    Pascal    = 60,  // sm_60..62
    Volta     = 70,  // sm_70
    Turing    = 75,  // sm_75
    Ampere    = 80,  // sm_80..86
    Ada       = 89,  // sm_89 (RTX 40-series)
    Hopper    = 90,  // sm_90
    Blackwell = 120, // sm_120 (RTX 50-series)
};

std::string_view to_string(GpuArch a);

class Gpu {
public:
    enum class Power : std::uint8_t { Online, Offline };
    enum class Busy  : std::uint8_t { Ready,  Busy };

    // Constructed by Gpus during init. Not for direct use.
    // `index`      logical scheduler slot (runners_/active_job_/events key on this).
    // `cuda_index` physical CUDA device ordinal (ALL CUDA calls target this). With
    //              GPU-split (parallel_stages>1) several logical Gpus share one
    //              cuda_index — they are N independent lanes on one physical card.
    // `split_slot`/`split_count` this logical Gpu's position within its physical
    //              card's split, and the split width (1 = not split).
    Gpu(int index, int cuda_index, int split_slot, int split_count,
        std::string uuid, std::string name,
        cudaDeviceProp props, EventBus* bus);

    // audit: Gpu owns running probe threads that capture `this`; the old move ops copied the data
    // members without moving/joining the threads → a moved-from object's threads ran with a dangling
    // `this` (UAF) and move-assign mutated fields under a live thread. Gpu is pinned once probes start
    // (stored as unique_ptr<Gpu>), so the move ops are DELETED rather than made thread-safe.
    Gpu(Gpu&&) = delete;
    Gpu& operator=(Gpu&&) = delete;
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    ~Gpu();

    // ------- Identity -------
    int                 index()                  const { return index_; }        // logical scheduler slot
    int                 cuda_index()             const { return cuda_index_; }   // physical CUDA device ordinal
    int                 split_slot()             const { return split_slot_; }   // 0..split_count-1 within the card
    int                 split_count()            const { return split_count_; }  // 1 = not split
    bool                is_split()               const { return split_count_ > 1; }
    const std::string&  uuid()                   const { return uuid_; }
    const std::string&  name()                   const { return name_; }
    torch::Device       device()                 const { return torch::Device(torch::kCUDA, cuda_index_); }
    // The CUDA stream this logical lane executes on. Distinct per split sibling so
    // concurrent lanes on one physical card overlap on the GPU; the physical
    // device's DEFAULT stream when not split (byte-identical to pre-split behaviour).
    c10::cuda::CUDAStream stream() const;
    GpuArch             arch()                   const { return arch_; }
    int                 compute_capability()     const { return cc_; }  // 89, 120, ...
    const cudaDeviceProp& properties()           const { return props_; }

    // ------- Status -------
    Power               power_status()           const { return power_.load(std::memory_order_acquire); }
    Busy                busy_status()            const { return busy_.load(std::memory_order_acquire); }
    // Scheduler queue depth: count of work units (Jobs or Stages)
    // sitting in this card's GpuRunner inbox WAITING for execution.
    // Updated by GpuRunner on push/pop. Used by the placement scorer's
    // load_penalty to actually reflect wait time — busy_status alone
    // bounces between in-flight stages and undercounts the true queue.
    std::size_t         pending_work()           const { return pending_work_.load(std::memory_order_acquire); }
    void                bump_pending(std::ptrdiff_t delta);
    std::string         offline_reason()         const;
    std::int64_t        error_count()            const { return error_count_.load(std::memory_order_acquire); }
    std::chrono::steady_clock::time_point last_error_at() const;

    // Cross-job quarantine learning (EXPECTATIONS implicit §17): the
    // last time this GPU went through a hard_teardown. The scheduler's
    // teardown_penalty consults this so the next job placement biases
    // away briefly (60 s decay window) — gives the caching allocator
    // headroom + lets driver-side metadata settle. NOT an error; a
    // recently-torndown GPU is healthy, just freshly drained.
    std::chrono::steady_clock::time_point last_teardown_at() const;
    void                record_teardown();

    // Cached default-pool fragmentation ratio, written by the owning GpuRunner's
    // job-boundary probe (sample_fragmentation). The scheduler reads it lock-free
    // for the fragmentation_penalty placement term — NO allocator syscall on the
    // hot path. 0.0 = perfectly packed.
    double              frag_ratio_cached() const { return frag_ratio_.load(std::memory_order_relaxed); }
    void                set_frag_ratio(double r) { frag_ratio_.store(r, std::memory_order_relaxed); }

    // HEALTHY transient unavailability for a fragmentation teardown+rebuild.
    // Distinct from go_offline (which is a FAULT: it bumps error_count + emits
    // GpuOffline to the bot). While set, the scheduler excludes this card from
    // auto-routed placement so work moves elsewhere instead of waiting on the
    // teardown — but it is NOT an error and needs no bot round-trip (the local
    // scheduler reroutes; the window is sub-second + anti-thrash-bounded).
    bool                defragging() const { return defragging_.load(std::memory_order_acquire); }
    void                set_defragging(bool on) { defragging_.store(on, std::memory_order_release); }

    // ------- Memory (true values via CUDA APIs) -------
    std::size_t         total_vram_bytes()       const;
    std::size_t         free_vram_bytes()        const;
    std::size_t         reserved_vram_bytes()    const;  // cuDNN ws + ctx
    // Sum of bytes for every model currently resident on this device,
    // sourced from the per-device VRAMRegistry. EXPECTATIONS §1.14
    // "trivially observable which models AND which Jobs/Stages are
    // loaded on a given GPU and how much memory each consumes."
    std::size_t         resident_model_bytes()   const;

    // Per-card runtime overhead the daemon reserves before any model
    // load. cuDNN workspace comes from the INI's [defaults]
    // cudnn_workspace_mib; CUDA context overhead is measured at
    // dispatcher init (touch a tiny tensor + read free delta).
    // ComponentManager + reserved_vram_bytes() consume the sum.
    void                set_reserved_overhead(std::size_t cudnn_ws_bytes,
                                              std::size_t cuda_ctx_bytes);

    // ------- NUMA -------
    int                 cpu_numa_node()          const { return numa_node_; }

    // ------- Thermal / power (Step 2: NVML; for now: stubs) -------
    int                 temperature_c()          const { return temperature_c_.load(std::memory_order_acquire); }
    int                 power_draw_watts()       const { return power_draw_w_.load(std::memory_order_acquire); }
    // Degrees of margin remaining to the card's memory-junction / core limits
    // (-1 = the driver does not expose it). Small and shrinking under load is the
    // degraded thermal-interface signature that precedes an Xid 79 bus drop.
    int                 mem_margin_c()           const { return mem_margin_c_.load(std::memory_order_relaxed); }
    int                 gpu_margin_c()           const { return gpu_margin_c_.load(std::memory_order_relaxed); }
    bool                throttled_now()          const { return throttled_.load(std::memory_order_acquire); }

    // Producer for GpuThrottle event. Idempotent on same value — only
    // publishes on a real transition. Watchdog (NVML probe / fallback
    // log scan) wires later; explicit setter today lets tests and any
    // future probe drive the catalog event.
    void                set_throttling(bool throttling, int temperature_c,
                                        std::string reason = {});

    // Start a 5-second NVML poll thread that calls set_throttling with
    // the real driver-reported state. Joined by destructor. Safe to call
    // once per Gpu instance. No-op if NVML init fails (driver mismatch,
    // missing dev node, etc.) so non-Linux/non-NVIDIA builds work.
    void                start_nvml_probe();

    // EXPECTATIONS §8: "self-corrects … advertises online when probe
    // passes." Spawns a recovery probe thread (1 thread per Gpu max,
    // idempotent) that periodically attempts a small cudaMalloc on the
    // device while it's in the Offline state. On success it calls
    // go_online() and the thread exits. Joined by the destructor or
    // by go_online (whichever fires first). Called by oom_recovery
    // when the recovery cascade exhausts.
    void                start_recovery_probe(int probe_interval_s = 10);

    // ------- Active job model (for cold-load visibility) -------
    // Label of the checkpoint the current Job/Stage is working on, set by the
    // GpuRunner while a unit of work runs ("" when idle). Combined with the
    // resident-model set in the status frame, the bot derives "this GPU is
    // LOADING model M" = active_model == M AND M is not yet resident — so it can
    // count in-flight cold loads and avoid redundantly loading the same model
    // on another GPU. seconds-since-start drives a load ETA / wait estimate.
    void                set_active_model(std::string label);
    void                clear_active_model();
    std::string         active_model() const;
    double              active_model_age_s() const;  // 0 when idle

    // §S.3.1 look-ahead foundation: the op_tag of the stage currently executing ("" idle), and how
    // long it has been running. predicted_free_ms(expected) = max(0, expected − running_ms): the
    // scheduler passes TrafficStats::predicted_op_runtime_ms(current_op()) as `expected`. Default-off
    // until wired into value() by the [scheduler] use_predicted_free_ms knob.
    std::string         current_op() const;
    void                set_current_op(std::string op);
    double              current_op_running_ms() const;   // 0 when idle

    // ------- Lifecycle (publishes events) -------
    // announce=true (default): publish GpuOffline → the bot MarkBurrowDowns the whole burrow (correct for
    // a genuine HARDWARE fault). announce=false: mark the card Offline locally (the scheduler stops placing
    // on it) WITHOUT the broadcast — for a sticky context-corrupting fault on one card of a healthy burrow,
    // so the bot fails just the one job (via the ParamInvalid result) and the burrow stays up (audit B3).
    void                go_offline(std::string reason, bool announce = true);
    void                go_online();
    void                set_busy();
    void                set_ready();

    // Bump the per-GPU error counter without changing power state.
    void                record_error();

private:
    int                 index_;                     // logical scheduler slot
    int                 cuda_index_;                // physical CUDA device ordinal
    int                 split_slot_  = 0;           // position within the physical card's split
    int                 split_count_ = 1;           // split width (1 = not split)
    std::optional<c10::cuda::CUDAStream> stream_;   // per-lane stream; nullopt = physical default stream
    std::string         uuid_;
    std::string         name_;
    cudaDeviceProp      props_{};
    GpuArch             arch_ = GpuArch::Unknown;
    int                 cc_   = 0;
    int                 numa_node_ = -1;

    EventBus*           bus_ = nullptr;  // nullable for tests; not owned

    mutable std::mutex  active_mu_;
    std::string         active_model_;                 // current job's checkpoint label ("" idle)
    std::string         current_op_;                   // §S.3.1 op_tag of the running stage ("" idle)
    std::chrono::steady_clock::time_point active_since_{};

    std::atomic<Power>  power_{Power::Online};
    std::atomic<Busy>   busy_{Busy::Ready};
    std::atomic<std::size_t> pending_work_{0};
    std::atomic<std::int64_t> error_count_{0};
    std::atomic<bool>   throttled_{false};
    std::atomic<int>    temperature_c_{0};
    std::atomic<int>    power_draw_w_{0};
    std::atomic<std::size_t> cudnn_ws_bytes_{0};
    std::atomic<std::size_t> cuda_ctx_bytes_{0};
    std::atomic<double> frag_ratio_{0.0};   // default-pool frag ratio (scheduler signal)
    std::atomic<bool>   defragging_{false}; // healthy transient: out of placement for a teardown
    std::atomic<bool>   nvml_stop_{false};
    // Thermal margins to the card's own limits (degrees remaining), -1 = unavailable.
    // Consumer cards do not expose a raw hotspot reading; these margins are what a
    // degrading thermal interface actually eats into, and they move long before core
    // temperature looks alarming. Sampled by the NVML probe.
    std::atomic<int>    mem_margin_c_{-1};   // memory-junction margin
    std::atomic<int>    gpu_margin_c_{-1};   // core-max margin
    std::chrono::steady_clock::time_point last_thermal_warn_{};
    // Append one telemetry sample to the on-disk trace. MUST hit disk: an Xid 79 /
    // node-condemn event takes every in-memory sample with it, so a trace that only
    // lives in RAM is worthless for exactly the failure it exists to diagnose.
    void append_thermal_trace(int core_c, int mem_margin_c, int gpu_margin_c,
                              int slowdown_margin_c, int watts, bool throttling);
    std::thread         nvml_probe_thread_;
    std::atomic<bool>   recovery_probe_running_{false};
    std::atomic<bool>   recovery_probe_stop_{false};
    std::thread         recovery_probe_thread_;

    mutable std::mutex  state_mu_;
    std::string         offline_reason_;
    std::chrono::steady_clock::time_point last_error_at_{};
    std::chrono::steady_clock::time_point last_teardown_at_{};

    static GpuArch arch_from_cc(int major, int minor);
    static int     read_numa_node(int cuda_index);
};

}  // namespace foxburrow
