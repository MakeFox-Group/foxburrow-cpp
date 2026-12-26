#include "foxburrow/ascii_case.hpp"
#include "foxburrow/log_sink.hpp"   // log::open: the segments, before anything else logs
#include "foxburrow/gpu_recovery.hpp"
#include "foxburrow/pixel_ceiling.hpp"
#include "foxburrow/llm_service.hpp"
#include "foxburrow/stage_output_fingerprint.hpp"
#include "foxburrow/video_encoder.hpp"
#include "foxburrow/host_tensor_allocation.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/native_kernel_residency.hpp"
#include "foxburrow/plan_cache.hpp"   // plan::configure_binding_history
#include "foxburrow/plan_offsets.hpp"   // plan::set_kept_offsets_bytes
#include "foxburrow/plan_store.hpp"
#include "foxburrow/stage_resource_plan.hpp"
// foxburrow-cpp daemon entry point.
//
//   foxburrowd [--config PATH]
//
// Models and LoRAs are enumerated on startup; SHA-256 + safetensors header
// inspection runs on a background thread pool. The daemon is ready to serve
// requests as soon as listening begins; per-model hashing finishes
// in the background. Requests that hit a still-hashing model block until
// it's done.

#include "foxburrow/weights.hpp"
#include "foxburrow/int8_convrot.hpp"   // make_card_constants: a card's rotation, made at boot (E35)
#include "foxburrow/module_load.hpp"     // begin_weight_fill: the card constants' named weight slot
#include "foxburrow/size_class.hpp"
#include "foxburrow/shared_module_guard.hpp"   // poison_device from the D52 reaper
#include "foxburrow/ltx_tae.hpp"
#include "foxburrow/ltx_vae.hpp"
#include "foxburrow/ltx_dit.hpp"
#include "foxburrow/cuda_graph_session.hpp"
#include "foxburrow/gemma3_tokenizer.hpp"
#include "foxburrow/gemma3_encoder.hpp"
#include "foxburrow/ltx_text.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/broker.hpp"
#include "foxburrow/header_cache.hpp"
#include "foxburrow/config.hpp"
#include "foxburrow/fp8_quant.hpp"
#include "foxburrow/fp8_calib_cache.hpp"
#include "foxburrow/fp8_weight_cache.hpp"
#include "foxburrow/kernel_tuning.hpp"
#include "foxburrow/sdxl_fp8_gemm.hpp"
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/train_adapter.hpp"
#include "foxburrow/train_autograd.hpp"
#include "foxburrow/train_state.hpp"
#include "foxburrow/train_job.hpp"
#include "foxburrow/tagger_kind.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/dit_fit_record.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/sdxl_checkpoint_loader.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/host_monitor.hpp"
#include "foxburrow/http_server.hpp"
#include "foxburrow/stage_profiler.hpp"
#include "foxburrow/image_io.hpp"      // set_max_input_edge_limit()
#include "foxburrow/vae_kind.hpp"
#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/owned_tasks.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/pcie_topology.hpp"   // §7.6.1 per-GPU PCIe leaf + switch map
#include "foxburrow/tuning_manifest.hpp" // §D/§18 operator-knob manifest + lints

#include <nvml.h>

// Terminate diagnostics (see the std::set_terminate handler at the top of main).
#include "foxburrow/crash_context.hpp"
#include <cxxabi.h>      // __cxa_current_exception_type / __cxa_demangle
#include <execinfo.h>    // backtrace / backtrace_symbols_fd
#include <unistd.h>      // _exit, STDERR_FILENO
#include <exception>
#include <typeinfo>
#include <cstdio>
#include <cstdlib>
#include "foxburrow/family_traits.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/stage_decomposers.hpp"
#include "foxburrow/scheduler_driver.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/runtime_tuning.hpp"   // process-global INI-backed tunables (formerly env vars)

#include <set>
#include <spdlog/spdlog.h>
#include "foxburrow/meta_allocation_trace.hpp"
#include <torch/torch.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <chrono>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <unistd.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <system_error>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

class ShutdownSignals {
public:
    ShutdownSignals() {
        descriptor_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        if (descriptor_ < 0) throw std::system_error(errno, std::generic_category(), "shutdown eventfd");
        descriptor.store(descriptor_, std::memory_order_release);
        struct sigaction action{};
        action.sa_sigaction = notify;
        action.sa_flags = SA_SIGINFO;
        ::sigemptyset(&action.sa_mask);
        if (::sigaction(SIGTERM, &action, &previous_term_) != 0 ||
            ::sigaction(SIGINT, &action, &previous_int_) != 0)
            throw std::system_error(errno, std::generic_category(), "shutdown signal handler");
    }
    ~ShutdownSignals() {
        ::sigaction(SIGTERM, &previous_term_, nullptr);
        ::sigaction(SIGINT, &previous_int_, nullptr);
        descriptor.store(-1, std::memory_order_release);
        ::close(descriptor_);
    }
    void watch(foxburrow::HttpServer& server, std::stop_token stop) const {
        bool rebuilding = false;
        std::chrono::steady_clock::time_point deadline;
        while (!stop.stop_requested()) {
            foxburrow::GpuRecovery::check_probes();
            // A card that has stopped answering is found from here, and not
            // from the scheduler's pass: this thread calls nothing on a card
            // (check_pulse only reads the pulse's clocks, and has what it
            // decides done on another thread), so it goes on when one hangs
            // whatever else is stuck behind it.
            if (!rebuilding && foxburrow::Gpus::initialised()) {
                try {
                    for (auto* card : foxburrow::Gpus::instance().all()) card->check_pulse();
                } catch (const std::exception& error) {
                    spdlog::error("pulse check failed: {}", error.what());
                }
            }
            if (foxburrow::GpuRecovery::requested()) {
                if (!rebuilding) {
                    rebuilding = true;
                    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(
                        foxburrow::GpuRecovery::shutdown_seconds.load());
                    spdlog::error("[gpu-recovery] cuda:{} cannot recover; closing admission and "
                                  "rebuilding process-owned GPU contexts through supervisor restart",
                                  foxburrow::GpuRecovery::requested_device.load());
                    foxburrow::WorkQueue::instance().set_accepting(false);
                    server.request_stop();
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    // No library exit handlers: they may be waiting on the dead device.
                    // Write directly so a wedged logger cannot defeat the deadline.
                    constexpr char message[] = "[gpu-recovery] teardown deadline exceeded; exiting 75\n";
                    (void)::write(STDERR_FILENO, message, sizeof(message) - 1);
                    std::_Exit(foxburrow::GpuRecovery::exit_status);
                }
            }
            struct pollfd event{descriptor_, POLLIN, 0};
            const auto ready = ::poll(&event, 1, 250);
            if (ready < 0 && errno == EINTR) continue;
            if (ready < 0 || (event.revents & (POLLERR | POLLHUP | POLLNVAL))) {
                spdlog::error("shutdown signal notifier failed; stopping service");
                server.request_stop();
                return;
            }
            if (!(event.revents & POLLIN)) continue;
            // Keep the recovery deadline alive through both server and GPU teardown.
            if (rebuilding) {
                std::uint64_t count;
                (void)::read(descriptor_, &count, sizeof(count));
                continue;
            }
            const int signal = requested_signal.load(std::memory_order_acquire);
            spdlog::info("shutdown requested by {} from pid {} uid {}; closing admission and draining work",
                foxburrow::crash::signame(signal), sender_pid.load(std::memory_order_relaxed),
                sender_uid.load(std::memory_order_relaxed));
            server.request_stop();
            return;
        }
    }
private:
    static_assert(std::atomic<int>::is_always_lock_free);
    static inline std::atomic<int> descriptor{-1};
    static inline std::atomic<int> requested_signal{0};
    static inline std::atomic<int> sender_pid{0};
    static inline std::atomic<int> sender_uid{0};
    static void notify(int signal, siginfo_t* information, void*) noexcept {
        const int saved_errno = errno;
        sender_pid.store(information ? information->si_pid : 0, std::memory_order_relaxed);
        sender_uid.store(information ? static_cast<int>(information->si_uid) : 0, std::memory_order_relaxed);
        requested_signal.store(signal, std::memory_order_release);
        const int fd = descriptor.load(std::memory_order_acquire);
        const std::uint64_t wake = 1;
        if (fd >= 0) (void)!::write(fd, &wake, sizeof(wake));
        errno = saved_errno;
    }
    int descriptor_ = -1;
    struct sigaction previous_term_{};
    struct sigaction previous_int_{};
};

void usage() {
    std::cerr << "foxburrowd [--config PATH]\n"
                 "All settings are read from the INI or API/WebSocket.\n";
}

void quiesce_device(int device) {
    try {
        using namespace std::chrono;
        const auto deadline = steady_clock::now() + seconds(120);
        auto& gpus = foxburrow::Gpus::instance();
        for (;;) {
            bool busy = false;
            for (std::size_t lane = 0; lane < gpus.lane_count(); ++lane) {
                const auto& current = gpus.lane(static_cast<int>(lane));
                if (current.card().device().index() == device
                    && current.busy_status() == foxburrow::Gpu::Busy::Busy) {
                    busy = true;
                    break;
                }
            }
            // (and the card's tagger lane: a tag job runs there, beside the
            // scheduler's slots)
            if (const auto* tagger = gpus.tagger_lane(device);
                tagger && tagger->busy_status() == foxburrow::Gpu::Busy::Busy)
                busy = true;
            if (!busy) break;
            if (steady_clock::now() > deadline) {
                spdlog::error("[fb-alloc] dev={} quiesce deadline: a lane never reached its boundary — abandoning DIRTY", device);
                break;
            }
            std::this_thread::sleep_for(milliseconds(500));
        }
        (void)fb::FbCudaAllocator::instance().abandon_device(device);
        // Hook-free retirement: never enqueue unload work on the dead context.
        (void)foxburrow::residency_of(device).abandon_all();
    } catch (const std::exception& e) {
        spdlog::error("[fb-alloc] dev={} quiesce/abandon failed; card remains offline: {}", device, e.what());
    } catch (...) {
        spdlog::error("[fb-alloc] dev={} quiesce/abandon failed; card remains offline", device);
    }
}

}

namespace {
// A configuration error, once prefixed: some of the loader's messages carry "config: " already.
void say_config_error(const std::exception& e) {
    const std::string_view why = e.what();
    spdlog::error("{}{}", why.starts_with("config: ") ? "" : "config: ", why);
}
}  // namespace

int main(int argc, char** argv) {
    // The notifier is installed before worker threads start. Its handler only
    // writes an eventfd; normal control flow owns cancellation and retirement.
    ShutdownSignals shutdown_signals;
    // Reject runtime overrides before initializing library state. Configuration
    // comes from INI/API; a process environment must not change GPU selection,
    // logging, allocator policy, execution ordering, or thread counts.
    {
        extern char** environ;
        for (char** entry = environ; entry && *entry; ++entry) {
            const std::string_view raw(*entry);
            const auto name = raw.substr(0, raw.find('='));
            const bool library_policy =
                name.starts_with("PYTORCH_") || name.starts_with("TORCH_") ||
                name.starts_with("CUBLAS_") || name.starts_with("CUBLASLT_") ||
                name.starts_with("CUDNN_") ||
                name.starts_with("NCCL_") || name == "CUDA_VISIBLE_DEVICES" ||
                name == "CUDA_DEVICE_ORDER" || name == "CUDA_MODULE_LOADING" ||
                name == "CUDA_LAUNCH_BLOCKING" || name == "OMP_NUM_THREADS" ||
                name == "MKL_NUM_THREADS";
            if (name.starts_with("FOXBURROW_") || library_policy) {
                spdlog::critical("unsupported environment setting '{}'; configure the INI instead",
                                 std::string(name));
                return 2;
            }
        }
    }
    // The command line, then the log, before anything else: every later line (and every raw write to stderr)
    // goes to the log's segment (log_sink.hpp). A usage error RETURNS from main, never std::exit (round-6
    // audit: worker threads started later are joined by RAII guards in this scope).
    std::string config_path = "./foxburrow.ini";
    {
        struct UsageError {};
        try {
            for (int i = 1; i < argc; ++i) {
                std::string a = argv[i];
                auto need = [&](const char* opt) {
                    if (i + 1 >= argc) { spdlog::error("{} needs an arg", opt); usage(); throw UsageError{}; }
                    return std::string(argv[++i]);
                };
                if (a == "--config") config_path = need("--config");
                else if (a == "-h" || a == "--help") { usage(); return 0; }
                else { spdlog::error("unknown arg: {}", a); usage(); return 2; }
            }
        } catch (const UsageError&) {
            return 2;
        }
    }
    // No fallback to the inherited output: a log that cannot be opened stops the daemon, its reason on the
    // inherited stdout (the journal under systemd: every failure in log::open comes before fds 1 and 2 move).
    try {
        foxburrow::log::open(config_path);
    } catch (const std::exception& e) {
        spdlog::critical("log: {}", e.what());
        return 2;
    }
    foxburrow::install_native_module_inventory();
    c10::cuda::CUDACachingAllocator::setAllocatorSettings(
        "max_split_size_mb:512,expandable_segments:False");

    // Initialize the configured ATen runtime before preparation workers start.
    // LoRA workers apply nested parallelism limits only to their own threads.
    at::init_num_threads();

    // StageProfile journal (redesign P1): every stage execution persists its
    // measured working set to data/profiles/, which is what the Planner's
    // cost model reads instead of static constants. Relative to the launch
    // directory on purpose — the daemon is always launched from the repo
    // root (restart_burrow.sh cd's there), same convention as models/.
    foxburrow::StageProfiler::instance().set_directory("data/profiles");
    // Host-domain telemetry into the same journal (P1 §5.7): budget,
    // refault and swap pressure as measured inputs, not surprises.
    foxburrow::start_host_monitor();
    // The monitor owns a GLOBAL std::thread that nothing stopped on ANY exit
    // path: destroying it joinable at static destruction is std::terminate, so
    // every normal return from main -- --help, a bad INI, server disabled --
    // ended in the FATAL terminate report (exit code 134).
    // RAII covers every return from main.
    struct HostMonitorGuard { ~HostMonitorGuard() { foxburrow::stop_host_monitor(); } } host_monitor_guard;

    // Wire the vmm commit-ladder's idle-wait sleeps into the per-stage
    // vram-wait meter (dead 2026-08-26 → 2026-08-31: 54,017 silent 500 ms
    // sleeps in one maltose boot billed as compute). The hook keeps
    // vmm_space torch-free for the standalone tools.
    fb::set_idle_wait_notify(&foxburrow::add_stage_vram_wait_ms);
    // R1: the ladder's starvation rung evicts residency IMMEDIATELY instead
    // of sleeping for a peer's step boundary. Guarded inside the hook by
    // Gpus::initialised(), so wiring it this early is safe.
    fb::set_reclaim_hook(&foxburrow::vmm_immediate_reclaim);
    // Round-6: the rung terminals sweep vacate fences BEFORE they decide
    // whether an eviction could serve the ask (fence_blocked classification
    // ahead of reclaim_now). Arena-null-safe inside the hook.
    fb::set_fence_sweep_hook(&foxburrow::vmm_fence_sweep);

    // EVENT REAPER (P4, bridge form): a dedicated thread sweeps every carved
    // device's pending-free queue on a short cadence, so bytes freed behind
    // stream events return to the bands CONTINUOUSLY instead of only when an
    // allocation misses (step 0/4) or a pipeline reaches an unload boundary.
    // Non-blocking sweeps only — cudaEventQuery per stream front, never a
    // synchronize — so it can never stall a lane. The measured disease it
    // retires: multi-GiB pending pools sitting "free in every sense except
    // the event has retired" while requests fell through to stock.
    static std::atomic<bool> g_reaper_stop{false};
    std::atomic<bool> allocator_retirement_ready{false};
    // The reaper is the sole task producer. Declare its children first so
    // every early-return path joins the producer before draining children.
    std::array<std::atomic<bool>, fb::kMaxDevices> external_cleanup_running{};
    std::atomic<bool> graph_cleanup_running{false};
    foxburrow::OwnedTasks external_cleanup_tasks;
    foxburrow::OwnedTasks quiesce_tasks;
    // RAII: main() has many early returns (--help, bad INI, no CUDA...); a
    // joinable std::thread destroyed on any of them is std::terminate.
    struct ReaperGuard {
        std::thread t;
        ~ReaperGuard() { g_reaper_stop.store(true, std::memory_order_relaxed); if (t.joinable()) t.join(); }
    } event_reaper_guard;
    event_reaper_guard.t = std::thread([&quiesce_tasks, &allocator_retirement_ready,
                                      &external_cleanup_running, &external_cleanup_tasks,
                                      &graph_cleanup_running] {
        unsigned tick = 0;
        std::array<bool, fb::kMaxDevices> quiesce_started{};
        while (!g_reaper_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if (allocator_retirement_ready.load(std::memory_order_acquire) &&
                !graph_cleanup_running.exchange(true, std::memory_order_acq_rel)) {
                try {
                    external_cleanup_tasks.start([&graph_cleanup_running] {
                        foxburrow::CudaGraphSession::settle_retirement();
                        graph_cleanup_running.store(false, std::memory_order_release);
                    });
                } catch (...) {
                    graph_cleanup_running.store(false, std::memory_order_release);
                }
            }
            ++tick;
            if (tick % 20 == 0) foxburrow::report_native_module_inventory();
            const bool ab_tick = (tick % 240) == 0;   // ~60 s
            // ONCE PER TICK, not once per device: stats() builds a vector
            // covering every ring, so calling it inside the device loop threw
            // away N-1 of every N it constructed.
            const auto ring_stats = ab_tick
                ? foxburrow::PinnedStagingRing::instance().stats()
                : std::vector<foxburrow::PinnedStagingRing::RingStats>{};
            for (int d = 0; d < fb::kMaxDevices; ++d) {
                if (auto* a = fb::FbCudaAllocator::instance().arena(d);
                    a != nullptr && a->carved()) {
                    // External cleanup may flush an encoder. Run it on an
                    // owned task per device so neither allocation nor the
                    // event reaper waits for a different card's GPU work.
                    if (a->has_deferred_releases() && !a->failed_completion() &&
                        !fb::VmmSpace::capture_gate_up() &&
                        !external_cleanup_running[d].exchange(true, std::memory_order_acq_rel)) {
                        try {
                            external_cleanup_tasks.start([a, d, &external_cleanup_running] {
                                a->settle_deferred_releases();
                                external_cleanup_running[d].store(false, std::memory_order_release);
                            });
                        } catch (...) {
                            external_cleanup_running[d].store(false, std::memory_order_release);
                        }
                    }
                    // SLOT-INVARIANT DETECTOR, on the minute tick (an error
                    // line per 250 ms would be spam; a violation is a
                    // permanent state, not a transient). Duplicate tenant
                    // names and orphaned stage pins are both bug reports —
                    // the pin-by-base + rename-refusal fixes close them at
                    // the source, and this says so if they ever leak. The
                    // reaper thread has no exception handler, so nothing
                    // may escape here.
                    if (ab_tick) {
                        try {
                            (void)a->audit_slot_invariants(
                                [d](const std::string& n) {
                                    return foxburrow::residency_of(d)
                                        .has_live_row(n);
                                });
                        } catch (const std::exception& e) {
                            spdlog::error("[fb-slot] dev={} invariant audit "
                                          "threw: {}", d, e.what());
                        } catch (...) {}
                    }
                    if (ab_tick && !a->abandoned()) {
                        // Outcome metrics, one line per device per minute.
                        // On a carved device ANY stock_falls delta is now a
                        // bug report — the stock fall-through is deleted —
                        // and oom counts genuine budget refusals. The space
                        // ledger terms beside them say why.
                        static std::array<std::uint64_t, fb::kMaxDevices>
                            prev_falls{}, prev_bytes{}, prev_oom{};
                        const auto ss =
                            fb::FbCudaAllocator::instance().stock_stats(d);
                        const auto st = a->space_stats();
                        // Private pools held: near the number of stages
                        // running. A figure that climbs with uptime is pools
                        // never erased, which every pool free then walks
                        // (2026-10-08: 62 s images on maltose).
                        spdlog::info("[alloc-pools] dev={} pools={}", d, a->pool_count());
                        spdlog::info(
                            "[alloc-outcomes] dev={} stock_falls=+{} "
                            "arena_oom=+{} stock_bytes=+{}MiB "
                            // servable_WS, not servable_now: max_contiguous_bytes()
                            // with no lifetime answers for the WORKSPACE band
                            // (its tile-sizer callers), and this line has no
                            // lifetime to scope it by. Labelling it generically
                            // invited reading it as a card-wide figure on the
                            // one census line an operator watches.
                            "servable_ws={}MiB committed={}MiB (idle {}MiB) "
                            "pool={}MiB external={}MiB (granted {}MiB) "
                            "pending_free={}MiB "
                            // BAND CENSUS. dur/ws/gap are committed(idle) per
                            // band, and they SUM TO committed — the gap is a
                            // real third row, because a frontier contraction
                            // hands granules over still mapped. gap_va is the
                            // unassigned VA either band may still claim.
                            // xband counts CROSSINGS THAT TOOK SOMETHING, not
                            // allocations: harvest_peer_locked_ increments once
                            // per call that returned a granule, and a rung
                            // entry makes up to TWO such calls (a Tier A
                            // crossing and a Tier B crossing are separate
                            // since the card-wide-Tier-A reorder). There is NO
                            // fixed per-allocation ceiling — an earlier
                            // version claimed 4, which was wrong even then:
                            // trim_attempts is shared across both rungs, but
                            // theft refunds hand back up to 4 attempts and a
                            // productive immediate-reclaim resets the count to
                            // 0, so a tight-card alloc can legally re-enter
                            // the rungs many times. Sanity-check xband against
                            // rung= in this same line, never against allocs=.
                            // (trim and yield_to_driver visit both bands by
                            // design and are deliberately not counted at all.)
                            //
                            // "IT MUST BE ~FLAT IN STEADY STATE, AND A CLIMBING
                            // ONE MEANS THE FRONTIER IS MIS-PLACED" IS THE WRONG
                            // READING ON A VIDEO CARD, and acting on it would
                            // send an operator to move a frontier that has
                            // nothing to do with the number.
                            //
                            // MEASURED, glucose (one 5090, 3 lanes, h3 + ltx +
                            // sdxl, 2026-09-02 22:04-22:08), per 60 s interval:
                            //
                            //   xband      106 -> 1549 -> 1550 -> 1583
                            //   frontier   261 ->  611 ->  611 ->  611
                            //   committed 30546 -> 12982 -> 30546 -> 30546 MiB
                            //
                            // It is BURSTY, not flat, and the burst is an
                            // eviction: the interval where committed collapsed
                            // to 12982 MiB is the interval that took 1,443 of
                            // the 1,477 crossings and 350 of the 350 frontier
                            // moves. Between bursts it is genuinely flat (1549
                            // -> 1550 across a whole quiet minute).
                            //
                            // That is the design working, not failing. Physical
                            // is ONE shared ledger while bands partition VA and
                            // granule OWNERSHIP, so when a 12 GiB DiT is evicted
                            // its granules must reach the band that now needs
                            // them, and the escape is the only mechanism that
                            // moves them — the frontier moves for VA pressure,
                            // and workspace has ~60-90 GiB of unassigned gap to
                            // extend into, so it rarely has to ask durable for
                            // VA at all. Nothing live is touched on the way:
                            // Tier A takes granules that back nothing, Tier B
                            // takes vacancies whole.
                            //
                            // So read xband against the EVICTION/SWAP rate. The
                            // real signal is xband climbing on a card that is
                            // NOT swapping models; there the frontier genuinely
                            // is in the wrong place.
                            //
                            // dur_ns = durable-band allocations that got NO ring
                            // entry and NO slot bump — traffic living in the
                            // weights band that is not a weight slot. Same
                            // window, same intervals:
                            //
                            //   dur_ns  23217x3395 -> 27901x28987 ->
                            //           27901x28987 -> 29657x29146 (MiB)
                            //
                            // ONE 60 s INTERVAL PUT 25.5 GiB THROUGH THE DURABLE
                            // BAND that never touched a slot, then two quiet
                            // intervals added 159 MiB between them. That burst
                            // shape and that magnitude are the video sampling
                            // run: fbcache's per-step residual clones (~535 MiB
                            // a step at H3 shapes, rotating depth 3) and h3's
                            // per-job setup scope (rope tables ~1.1 GiB at 44k
                            // tokens). See Arena::durable_unslotted() for why
                            // they carry a Weights tag and why retagging them is
                            // a video-path behaviour change rather than a
                            // rider. This is the measurement that decision was
                            // waiting on.
                            //
                            // A FIRST, COLDER SAMPLE (21:54-21:57, ~180 MiB a
                            // minute at a ~93 KiB average) was committed here
                            // and read as "NOT dominated by the two big
                            // video-path sites". It was a cold-start window
                            // before any h3 sampling run and it undersold the
                            // steady figure by ~50x. Corrected rather than
                            // quietly replaced, because that comment was already
                            // being cited. CUMULATIVE — delta two lines.
                            //
                            "dur={}({})MiB ws={}({})MiB gap={}({})MiB "
                            "gap_va={}MiB frontier={} xband={} "
                            "lent={}x{}MiB lent_carves={} lent_returns={} lent_unrecorded={} "
                            "dur_ns={}x{}MiB "
                            "drv_calls={} allocs={} zero_call={} "
                            "rung={} rings={}x{}MiB",
                            d, ss.falls - prev_falls[d],
                            ss.oom - prev_oom[d],
                            (ss.bytes - prev_bytes[d]) >> 20,
                            a->max_contiguous_bytes() >> 20,
                            st.committed >> 20, st.committed_idle >> 20,
                            st.pool_held >> 20, st.external >> 20,
                            // granted = high water of physical the driver has
                            // served this space. TELEMETRY: it saturates within
                            // the first minute of a boot, so it is NOT a
                            // measure of the permanent deficit — it is here to
                            // show when a card genuinely cannot be filled.
                            st.phys_granted_hw >> 20,
                            a->pending_free_bytes() >> 20,
                            st.committed_durable >> 20, st.idle_durable >> 20,
                            st.committed_workspace >> 20,
                            st.idle_workspace >> 20,
                            st.committed_gap >> 20, st.idle_gap >> 20,
                            st.va_unassigned >> 20,
                            st.frontier_moves, st.cross_band_takes,
                            // (E64: runs lent now; carves and returns cumulative)
                            st.lent_runs, st.lent_bytes >> 20, st.lent_carves, st.lent_returns,
                            st.lent_unrecorded,
                            a->durable_unslotted().first,
                            a->durable_unslotted().second >> 20,
                            // CUMULATIVE, like drv_calls — delta two lines to
                            // get rates. zero_call/allocs is the reuse hit
                            // rate; rung/interval is the self-trim churn the
                            // reuse path exists to remove.
                            st.driver_va_calls, st.allocs, st.allocs_zero_call,
                            st.rung_entries,
                            a->ring_summary().first,
                            a->ring_summary().second >> 20);
                        prev_falls[d] = ss.falls;
                        prev_bytes[d] = ss.bytes;
                        prev_oom[d]   = ss.oom;

                        // The transport owns every pinned byte from boot onward.
                        static std::array<std::uint64_t, fb::kMaxDevices> previous_bytes{};
                        for (const auto& rs : ring_stats) {
                            if (rs.device != static_cast<int>(d)) continue;
                            const auto transferred = rs.bytes_staged - previous_bytes[d];
                            if (transferred)
                                spdlog::info("[h2d] dev={} staged=+{}MiB lifetime={}MiB transfers={}",
                                    d, transferred >> 20, rs.bytes_staged >> 20, rs.transfers);
                            previous_bytes[d] = rs.bytes_staged;
                        }
                    }
                    // D51 wire: quarantined deferred frees (D52) are the one
                    // unambiguous device-is-dying signal — a deferred-free
                    // event on this context errored, so bytes are already
                    // being withheld from reuse. Announce the death through
                    // the existing offline authority so clients stop being
                    // routed at a poisoned card. Guarded on power so the
                    // 250 ms cadence cannot spam error_count with cascades.
                    if (a->failed_completion()) {
                        foxburrow::GpuRecovery::request(d);
                        auto& card = foxburrow::Gpus::instance().card(d);
                        if (card.power_status() == foxburrow::Gpu::Power::Online) {
                            // Tell the shared-module guard FIRST: its event
                            // quarantine is keyed on this flag, this reaper
                            // is the observer that measurably sees a death
                            // before any fence does (49 ms on glucose
                            // 09-03), and no fence may ever run on this
                            // card again to latch it itself. The events at
                            // risk are slots that expired BEFORE the death
                            // (shed/evicted components) and get destroyed
                            // by the guard's sweep from any thread. Note
                            // the fb_simulate_poison_device test hook now
                            // also quarantines that card's events for the
                            // process life — expected in a test config.
                            foxburrow::poison_device(d);
                            card.go_offline(
                                "producer completion failed, " +
                                    std::to_string(a->poisoned_bytes() >> 20) +
                                    " MiB quarantined (D52)",
                                /*announce=*/true, /*restart=*/false);
                        }
                        if (!quiesce_started[d]) {
                            // QUIESCE THEN TEARDOWN (design steps 2 + 4-6,
                            // docs/redesign/ABANDON_DEVICE_QUIESCE.md).
                            // Owned background work keeps the reaper sweeping
                            // healthy devices. Offline already stops new
                            // placements; this waits for every lane of the
                            // dying card to reach a stage boundary — bounded,
                            // because a wedged kernel on a poisoned context
                            // never returns — then abandons the carve.
                            // A failed spawn leaves this latch unset so the
                            // next sweep retries with the card still offline.
                            try {
                                quiesce_tasks.start([d] { quiesce_device(d); });
                                quiesce_started[d] = true;
                            } catch (const std::exception& e) {
                                spdlog::error("[fb-alloc] dev={} could not start quiesce task; retrying next sweep: {}", d, e.what());
                            }
                        }
                    }
                }
            }
        }
    });

    // ---- SIGPIPE: ignore, process-wide -----------------------------------
    // A network daemon must NEVER take the default SIGPIPE action, which is to
    // terminate — with no core, no message, and no handler invoked. Ignoring it
    // turns a write to a closed peer into a plain EPIPE return that the caller
    // (Beast/Asio, spdlog, whatever) already knows how to handle.
    //
    // This is not theoretical. Maltose died silently at 2026-07-19 23:45:37
    // mid-generation: no core, no terminate message, no shutdown line, nothing in
    // the kernel log. It was launched as `foxburrowd | tee foxburrowd.log` from a
    // tmux pane, and when the tee went away the next stdout write killed the
    // daemon outright. Every log line the process writes was a loaded gun.
    //
    // The socket path is the same bug and matters more: the bot's WS session, an
    // HTTP client that hangs up mid-response, a /status subscriber that
    // disconnects while we push a frame — any of those can raise SIGPIPE on
    // write. That would look exactly like this: an instant, silent, coreless
    // death with a log that simply stops.
    //
    // Installed FIRST, before any socket or logging exists, so there is no window.
    std::signal(SIGPIPE, SIG_IGN);

    // ---- Terminate diagnostics -------------------------------------------
    // Prod has SIGABRT'd repeatedly (2026-05-26, 05-30, 06-29 x2, 07-19) leaving
    // nothing to work with: nine bare "terminate called recursively" lines, no
    // "terminate called after throwing an instance of X", and a truncated core
    // with a corrupted shared-library list that gdb cannot walk. That is the
    // signature of a THROW OUT OF A DESTRUCTOR (or any noexcept violation): the
    // exception never becomes active, so libstdc++ has no type to print, and when
    // it happens mid-unwind on several runner threads at once every one of them
    // re-enters the handler.
    //
    // This makes the next occurrence self-diagnosing: name the active exception if
    // there is one, say so explicitly if there ISN'T (which itself identifies the
    // destructor/noexcept class), and dump a backtrace. Re-entrancy is latched so
    // this handler can never be the thing that recurses.
    std::set_terminate([] {
        static std::atomic<bool> in_handler{false};
        if (in_handler.exchange(true)) {
            // A SECOND thread reached terminate while the first is still writing
            // its report. It must NOT _exit here: that kills the process out from
            // under the reporter mid-sentence. That is not hypothetical — a real
            // production crash printed exactly
            //     FATAL terminate: active exception type: c10::Error
            // and nothing more. No what(), no backtrace, no in-flight dump: the
            // race truncated the report between the first line and the second,
            // discarding the only two fields that identify the bug.
            //
            // So park instead. The first thread ends with _exit(134), which tears
            // down every thread including this one, so this loop is bounded by
            // the reporter finishing. The timeout is a backstop in case the
            // reporter itself wedges (e.g. a backtrace over a corrupt stack) —
            // dying late is better than hanging forever, but only after giving
            // the report a real chance to land.
            for (int i = 0; i < 10000; ++i) ::usleep(1000);   // ≤10 s
            _exit(134);
        }

        // EVERY line goes through crash::raw so it lands in the crash LOG FILE as
        // well as stderr. This handler used to fprintf straight to stderr, and on
        // a box where the daemon runs inside tmux that is a volatile buffer: a
        // real overnight c10::Error was lost because the pane had scrolled past
        // it by morning, leaving only the crash file — which at the time received
        // the in-flight dump and nothing else. The exception type, what() and
        // backtrace are precisely the parts worth keeping, so they are precisely
        // the parts that must not go only to a terminal.
        char buf[1024];
        auto say = [&](const char* s) { foxburrow::crash::raw(STDERR_FILENO, s); };

        say("\n================ FATAL: foxburrowd terminate ================\n");
        if (const std::type_info* t = abi::__cxa_current_exception_type()) {
            int st = 0;
            char* dem = abi::__cxa_demangle(t->name(), nullptr, nullptr, &st);
            std::snprintf(buf, sizeof buf, "active exception type: %s\n",
                          (st == 0 && dem) ? dem : t->name());
            say(buf);
            std::free(dem);
            try {
                if (auto ep = std::current_exception()) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                // what() on a c10::Error carries the file:line and the whole
                // torch-side stack — the single most useful string in the dump.
                std::snprintf(buf, sizeof buf, "what(): %s\n", e.what());
                say(buf);
            } catch (...) {
                say("non-std exception\n");
            }
        } else {
            say("NO active exception — this is a throw out of a destructor or a "
                "noexcept violation, not an uncaught throw.\n");
        }

        std::fflush(stderr);
        foxburrow::crash::dump(STDERR_FILENO);   // which GPU was doing what

        void* frames[64];
        const int n = ::backtrace(frames, 64);
        std::snprintf(buf, sizeof buf, "--- backtrace (%d frames) ---\n", n);
        say(buf);
        std::fflush(stderr);
        // backtrace_symbols_fd writes to ONE fd, so emit it to the crash file too.
        ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
        if (const int cf = foxburrow::crash::crash_fd().load(std::memory_order_acquire);
            cf >= 0)
            ::backtrace_symbols_fd(frames, n, cf);
        say("============================================================\n");
        std::fflush(stderr);
        _exit(134);
    });

    // Second net: SIGSEGV / SIGBUS / SIGILL / SIGFPE / SIGABRT never reach the
    // terminate handler above, so they get their own — on an alternate stack so a
    // stack-overflow segfault can still report itself. Both nets print the same
    // per-GPU in-flight snapshot.
    // Post-mortems go to the log's segment (stderr) and to the crash log beside it, which log::open opened: that
    // file is never rotated or reaped, so a report outlives the log's kept history.
    foxburrow::crash::install_fatal_signal_handlers();

    // cuDNN tuning. By default cuDNN's benchmark mode tries every algorithm
    // for each unique conv shape and picks the fastest — but "fastest" can
    // require multi-GB workspace scratch that doesn't show up in our memory
    // accounting. At hires resolutions with full residency (UNet + CLIPs +
    // VAE + upscaler), this causes OOM on the conv even when the *output*
    // tensor is small. Disabling benchmark forces cuDNN's heuristic
    // algorithm choice, which picks lower-workspace tactics. The perf cost
    // is small (a few % on conv-heavy stages) and the predictability is
    // worth it for production stability.
    at::globalContext().setBenchmarkCuDNN(false);

    // FP32 ACCUMULATION IN THE SDPA MATH FALLBACK.
    //
    // This is where the fp8 multilane NaN is born, and the trace named it:
    // execution #309 of 630, 'output_blocks.0.1...attn1.to_out.0', input
    // ALREADY NaN. to_out's input is the attention output, and to_q/to_k/to_v
    // (executions #306-308) go through the same flagged path and were NOT
    // flagged -- so q, k and v were finite and scaled_dot_product_attention
    // turned them into NaN.
    //
    // SDPA picks a backend by shape and available memory: flash first, then
    // mem-efficient, then MATH. The first two accumulate in fp32 internally.
    // The math fallback does not, unless told: with reduced-precision reduction
    // enabled (the libtorch default) it runs the softmax accumulation in fp16,
    // whose range ends at 65504, and a large enough logit row overflows and
    // becomes NaN.
    //
    // That explains every property this bug has that nothing else did. It needs
    // MULTILANE because co-tenancy changes free VRAM, which changes which
    // backend SDPA selects; it RECOVERS ON RETRY because the retry may select a
    // different one; it is born in ATTENTION-BEARING BLOCKS ONLY because that is
    // where SDPA runs; and it needs FP8 because the promoted q/k/v GEMMs shift
    // the logit magnitudes enough to reach the cliff.
    //
    // Costs nothing when flash or mem-efficient is chosen, since this only
    // affects the math path. Not a dtype change: everything still computes in
    // fp16, the softmax accumulator does not.
    at::globalContext().setAllowFP16BF16ReductionMathSDP(false);

    std::vector<std::string> models_dirs;
    std::vector<std::string> loras_dirs;
    std::vector<std::string> zimage_dirs;
    std::vector<std::string> flux2_dirs;
    std::vector<std::string> anima_dirs;
    std::vector<std::string> ltx_dirs;
    std::vector<std::string> h3_dirs;
    std::vector<std::string> moss_dirs;
    std::string t5_tokenizer_dir;
    std::vector<std::string> upscalers_dirs;
    std::vector<std::string> taggers_dirs;
    std::vector<std::string> bgremovers_dirs;
    std::vector<std::string> embedders_dirs;
    int port = 15888;
    int io_threads = 4;
    int hasher_threads = 4;
    std::string vaes_dir;
    std::filesystem::path embeddings_dir;
    std::string vae_sdxl_default;
    std::string vae_sd15_default;
    std::string vae_zimage_default;
    std::string vae_standalone_dtype = "bf16";
    std::string vae_embedded_dtype   = "bf16";
    std::string assets_dir = "/home/makefoxbot/foxburrow-cpp/assets/tokenizer";
    std::string qwen3_tokenizer_dir = "/home/makefoxbot/foxburrow-cpp/assets/qwen3_tokenizer";


    // ----------------------------------------------------------------------
    // Load the required INI configuration.
    // ----------------------------------------------------------------------
    foxburrow::Config ini;   // (a missing file already stopped log::open, which reads it first)
    // Install before any device allocation; every execution path needs accounting.
    const auto install_allocator = [&]() -> int {
        const std::string& m = ini.defaults.fb_allocator;
        if (m == "off") {
            // OFF CANNOT WORK ANY MORE, so say so instead of limping.
            //
            // Gpu::available_bytes() answers SIZE_MAX when a card has no
            // arena -- a deliberate "unknown, do not gate" sentinel that is
            // correct for one transient card and catastrophic as a steady
            // state. With the allocator off EVERY card answers it, so the
            // admission gate believes each one has unlimited room and admits
            // without bound. Measured on glucose: `available=17592186044416
            // MiB` in the ensure_vram line (that is SIZE_MAX bytes rendered
            // as MiB) and then every SDXL job failing at device_free=60 MiB.
            //
            // The planner, the residency ledger and the working-set gate all
            // read the arena now; `off` predates all three. Refusing is the
            // honest answer -- a mode that cannot succeed must not start
            // quietly and fail as an OOM storm an hour later. Use `shadow`
            // for the "stock does the allocating" comparison; it installs
            // the arena for accounting and forwards every allocation.
            spdlog::error("[defaults] fb_allocator = 'off' is no longer a "
                          "supportable mode: the admission gate, planner and "
                          "residency ledger all read the arena, and without "
                          "one every card reports unlimited free VRAM and the "
                          "burrow over-commits until it OOMs. Use 'shadow' "
                          "(stock allocates, arena accounts) or 'own'.");
            return 2;
        } else if (m == "shadow") {
            fb::FbCudaAllocator::install(fb::AllocatorMode::Shadow);
        } else if (m == "own") {
            fb::FbCudaAllocator::install(fb::AllocatorMode::Own);
        } else {
            spdlog::error("[defaults] fb_allocator = '{}' is not a known mode "
                          "(off | shadow | own) — refusing to start rather than "
                          "silently running a different allocator than asked", m);
            return 2;
        }
        allocator_retirement_ready.store(true, std::memory_order_release);
        return 0;
    };

    {
        spdlog::info("loading config from {}", config_path);
        try {
            ini = foxburrow::load_config_from_ini(config_path);
        } catch (const std::exception& e) {
            say_config_error(e);
            return 2;
        }
        foxburrow::GpuRecovery::shutdown_seconds.store(ini.defaults.gpu_recovery_shutdown_seconds);
        foxburrow::GpuRecovery::probe_attempts.store(ini.defaults.gpu_recovery_probe_attempts);
        foxburrow::GpuRecovery::execution_failures.store(ini.defaults.gpu_recovery_execution_failures);
        foxburrow::start_native_kernel_profile(ini.server.kernel_profile_path);
        // Retain the log sink for the process lifetime: CUDA may report errors
        // from background threads and during static resource teardown. The
        // callback makes no CUDA calls and cannot propagate an exception.
        auto* driver_logger = new std::shared_ptr<spdlog::logger>(spdlog::default_logger());
        const auto driver_log_status = cuLogsRegisterCallback(
            [](void* data, CUlogLevel level, char* message, std::size_t length) noexcept {
                try {
                    auto& logger = *static_cast<std::shared_ptr<spdlog::logger>*>(data);
                    while (length && (message[length - 1] == '\0' || message[length - 1] == '\n')) --length;
                    const std::string_view text(message, length);
                    logger->log(level == CU_LOG_LEVEL_ERROR ? spdlog::level::err : spdlog::level::warn,
                                "[cuda-driver] {}", text);
                    // The driver reports context probes made inside libraries,
                    // too. Preserve the caller stack before deciding whether a
                    // failed probe is an initialization fallback or a real bug.
                    // Bound diagnostics across all threads and avoid reentry;
                    // the callback must never issue another CUDA operation.
                    static std::atomic<unsigned> context_traces{0};
                    static thread_local bool tracing = false;
                    if (!tracing && level == CU_LOG_LEVEL_ERROR &&
                        text.find("cuCtxGetDevice") != std::string_view::npos &&
                        context_traces.fetch_add(1, std::memory_order_relaxed) < 16) {
                        tracing = true;
                        void* frames[48];
                        const int count = ::backtrace(frames, 48);
                        ::backtrace_symbols_fd(frames, count, STDERR_FILENO);
                        tracing = false;
                    }
                } catch (...) {}
            }, driver_logger, nullptr);
        if (driver_log_status != CUDA_SUCCESS) {
            delete driver_logger;
            spdlog::warn("[cuda-driver] error log registration failed: {}", static_cast<int>(driver_log_status));
        }

        // Apply the INI policy through the allocator API before device work.
        if (!ini.defaults.cuda_alloc_conf.empty()) {
            // HARD GUARD (D58): the two settings documented above as
            // corruption-on-this-workload are refused no matter what the INI
            // says. expandable_segments backs allocations with the VMM API
            // (the cross-GPU black-image class, :114-121) and cudaMallocAsync
            // bypasses the interposer entirely. Refusing beats warning: an
            // operator can plausibly copy a PyTorch forum suggestion into the
            // INI without knowing this codebase's history with it.
            const std::string& conf = ini.defaults.cuda_alloc_conf;
            if (conf.find("expandable_segments:True") != std::string::npos ||
                conf.find("cudaMallocAsync") != std::string::npos) {
                spdlog::error("[alloc] REFUSING [defaults] cuda_alloc_conf='{}': "
                              "expandable_segments:True and backend:cudaMallocAsync "
                              "are forbidden on this workload (documented corruption; "
                              "see src/main.cpp:114-121). Keeping the built-in "
                              "defaults instead.", conf);
            } else {
                c10::cuda::CUDACachingAllocator::setAllocatorSettings(conf);
                spdlog::info("[alloc] CUDA caching allocator (from INI): {}", conf);
            }
        }
        // Install foxburrow's own CUDAAllocator, if enabled. This MUST happen
        // before the first device allocation of any kind -- the prewarm below
        // is the first, so this is the last safe moment. A mid-run swap would
        // strand every allocation stock already handed out: torch freezes the
        // deleter into each DataPtr as a bare function pointer and never
        // re-resolves it, so a pointer minted by stock must keep being freed by
        // stock. Installing here means the fallback we capture is stock itself,
        // and both paths stay coherent for the whole process lifetime.
        if (const int rc = install_allocator(); rc != 0) return rc;
        foxburrow::install_managed_convolutions();
        foxburrow::install_meta_operator_planning();
        foxburrow::train::install_training_operators();
        foxburrow::initialize_lora_preparation_planner();
        foxburrow::install_host_tensor_allocator();

        if (!ini.server.enabled) {
            spdlog::error("{}: [server] enabled=false — refusing to start. Set "
                          "`enabled = true` once you've reviewed the file.", config_path);
            return 2;
        }
        port = ini.server.port;
        io_threads = ini.server.io_threads;
        hasher_threads = ini.server.hasher_threads;
        // Populate the process-global runtime tuning from the INI (the single home for what used
        // to be env vars: Anima Sage/fp8/CFG-interval/FBCache knobs + the prefetch/test overrides).
        {
            auto& training = foxburrow::training_tuning();
            training.segment_steps = ini.training.segment_steps;
            training.segment_target_seconds = ini.training.segment_target_seconds;
            training.commit_seconds = ini.training.commit_seconds;
            training.kernel_selftest = ini.training.kernel_selftest;
            training.max_images = ini.training.max_images;
            training.dataset_max_bytes = static_cast<std::size_t>(ini.training.dataset_max_mib) << 20;
            training.retention_hours = ini.training.retention_hours;
            training.cuda_graph = ini.training.cuda_graph;
            training.cuda_graph_shapes = ini.training.cuda_graph_shapes;
            training.cuda_graph_unmeasured_bytes =
                static_cast<std::size_t>(ini.training.cuda_graph_unmeasured_mib) << 20;
            training.plan_only = ini.training.plan_only;
            training.cuda_graph_lifetime = ini.training.cuda_graph_lifetime;
            training.pool_trace = ini.training.pool_trace;
            foxburrow::train::set_pool_probe(ini.training.pool_trace);
            foxburrow::pool_growth_trace_bytes.store(
                ini.training.pool_trace ? static_cast<std::size_t>(ini.training.pool_trace_mib) << 20 : 0);
            training.kernel_check = ini.training.kernel_check;   // (armed at each job's first segment)
            foxburrow::train::set_group_norm_cooperative(ini.training.group_norm_cooperative);
            foxburrow::train::set_adapter_kernel(ini.training.adapter_kernel);
            foxburrow::train::set_fused_residual(ini.training.fused_residual);
            training.optimizer_kernel = ini.training.optimizer_kernel;
            training.step_digest = ini.training.step_digest;
            foxburrow::train::set_optimizer_checks(ini.training.optimizer_check);
            foxburrow::set_train_data_root(ini.training.dir.empty()
                ? ini.dirs.cache / "train" : ini.training.dir);
            // No job survives a restart, so nothing is live: whatever the last
            // process left unreleased goes once it is past retention.
            try {
                const auto swept = foxburrow::sweep_train_data(
                    std::chrono::hours(training.retention_hours), {}, {});
                if (swept) spdlog::info("[train] retention sweep removed {} file(s) at startup", swept);
            } catch (const std::exception& error) {
                spdlog::warn("[train] retention sweep failed: {}", error.what());
            }
        }
        {
            auto& rt = foxburrow::runtime_tuning();
            rt.anima.sage_enabled           = ini.anima.sage;
            rt.anima.fused_kernels          = ini.anima.fused_kernels;
            rt.anima.fused_kernels_check    = ini.anima.fused_kernels_check;
            rt.anima.fp8_enabled            = ini.anima.fp8;
            rt.anima.fp8_per_channel        = ini.anima.fp8_per_channel;
            rt.anima.fp8_protect_ffn_down   = ini.anima.fp8_protect_ffn_down;
            rt.anima.fp8_act_headroom       = static_cast<float>(ini.anima.fp8_act_headroom);
            rt.anima.fp8_dynamic_act        = ini.anima.fp8_dynamic_act;
            rt.anima.fp8_calib_forwards     = ini.anima.fp8_calib_forwards;
            rt.sdxl.fp8_enabled             = ini.sdxl.fp8;
            rt.sdxl.fp8_per_channel         = ini.sdxl.fp8_per_channel;
            rt.sdxl.fp8_protect_ffn_down    = ini.sdxl.fp8_protect_ffn_down;
            rt.sdxl.fp8_act_headroom        = static_cast<float>(ini.sdxl.fp8_act_headroom);
            rt.sdxl.fp8_dynamic_act         = ini.sdxl.fp8_dynamic_act;
            rt.sdxl.fp8_calib_forwards      = ini.sdxl.fp8_calib_forwards;
            rt.sdxl.fp8_geglu_interleave    = ini.sdxl.fp8_handwritten;
            rt.sdxl.sage_enabled            = ini.sdxl.sage;
            rt.sdxl.fp8_conv                = ini.sdxl.fp8_conv;
            rt.sdxl.fp8_conv_int8           = ini.sdxl.fp8_conv_int8;   // (config.cpp: implies fp8_conv)
            rt.sdxl.fp8_conv_probe          = ini.sdxl.fp8_conv_probe;
            rt.sdxl.linear_int8             = ini.sdxl.linear_int8;
            foxburrow::sdxl_fp8::configure(ini.sdxl.fp8_handwritten, ini.sdxl.fp8_kernel_table);
            rt.safetensors_read_threads     = ini.defaults.safetensors_read_threads;
            rt.safetensors_read_chunk_mib   = ini.defaults.safetensors_read_chunk_mib;
            rt.checkpoints_dir              = ini.dirs.checkpoints.string();
            // Where persisted fp8 calibration lives. Default is a `cache` sibling of the
            // checkpoints directory, so a burrow that never sets [dirs] cache still gets
            // persistence rather than silently recalibrating forever.
            {
                std::filesystem::path cdir = ini.dirs.cache;
                if (cdir.empty() && !ini.dirs.checkpoints.empty())
                    cdir = ini.dirs.checkpoints.parent_path() / "cache";
                if (!cdir.empty()) {
                    std::error_code _ec;
                    std::filesystem::create_directories(cdir, _ec);
                    foxburrow::fp8::set_calib_cache_dir(cdir);
                    spdlog::info("[fp8] calibration cache: {}", cdir.string());
                    // The promoted WEIGHTS, beside the activation scales they
                    // were calibrated with. Same directory for the same reason:
                    // both are things measured once from a checkpoint's content
                    // that should not be recomputed on every restart.
                    foxburrow::fp8w::cache().set_dir(cdir);
                    // OFF unless this burrow asked for it -- one entry is the
                    // whole fp8 UNet (~3.2 GiB) and there is one per checkpoint,
                    // so the size of this cache is a per-host decision about
                    // spare disk. See [caches] fp8_disk_cache_gib.
                    {
                        const int g = ini.caches.fp8_disk_cache_gib;
                        const bool on = g >= 0;
                        const std::size_t cap =
                            (g > 0) ? static_cast<std::size_t>(g) << 30 : 0;
                        foxburrow::fp8w::cache().configure(on, cap);
                        const auto [used, n] = foxburrow::fp8w::cache().usage();
                        if (!on) {
                            spdlog::info("[fp8] weight cache: DISABLED "
                                         "([caches] fp8_disk_cache_gib unset)");
                        } else {
                            spdlog::info("[fp8] weight cache: {} — {}, holding {} "
                                         "entr{} / {} MiB",
                                         cdir.string(),
                                         cap ? fmt::format("cap {} GiB", g)
                                             : std::string("NO LIMIT"),
                                         n, n == 1 ? "y" : "ies", used >> 20);
                        }
                    }
                    // The MOSS DiT masters with a LoRA stack merged in: the same
                    // cache, the same directory, its own budget ([caches]
                    // moss_bake_disk_cache_gib; OFF unless asked for, like the one
                    // above).
                    {
                        const int g = ini.caches.moss_bake_disk_cache_gib;
                        const bool on = g >= 0;
                        const std::size_t cap = (g > 0) ? static_cast<std::size_t>(g) << 30 : 0;
                        auto& bakes = foxburrow::moss_bake_cache();
                        bakes.set_dir(cdir);
                        bakes.configure(on, cap);
                        if (!on) {
                            spdlog::info("[mossbake] disk cache: DISABLED ([caches] moss_bake_disk_cache_gib "
                                         "unset): merged LoRA stacks live in RAM only");
                        } else {
                            const auto [used, n] = bakes.usage();
                            spdlog::info("[mossbake] disk cache: {} — {}, holding {} entr{} / {} MiB",
                                         cdir.string(), cap ? fmt::format("cap {} GiB", g) : std::string("NO LIMIT"),
                                         n, n == 1 ? "y" : "ies", used >> 20);
                        }
                    }
                    // (The band-hint directory registration that lived here is
                    // deleted with the persisted-hint machinery, WORKING_PLAN
                    // 2.11.c. Old hint files in this cache dir are simply
                    // never read again; they stay on disk untouched until the
                    // fleet-wide success cleanup.)
                }
                // EVERY CHECKPOINT HEADER, RESIDENT FOR THE PROCESS (owner,
                // 2026-08-20). A header answers every sizing question the
                // daemon has — component footprints, what a model switch costs
                // — and measures 22.1 MB across the 53 checkpoints here, mean
                // 407 KB, with NO file descriptors retained (open_header closes
                // before returning). Held outside the model pool deliberately:
                // an LRU that evicts a header evicts it exactly when something
                // is trying to decide whether the weights fit.
                //
                // LoRAs are EXCLUDED — ~60k of them on the big burrows, each
                // tiny and rarely re-asked, so the arithmetic that justifies
                // checkpoints inverts. Register the exclusion BEFORE warming so
                // nothing can slip in.
                foxburrow::header_cache_exclude(ini.dirs.loras);
                foxburrow::warm_header_cache(ini.dirs.checkpoints);
                foxburrow::warm_header_cache(ini.dirs.vaes);
                // Measured kernel choices live beside the other measurements
                // made once per host and kept across restarts.
                foxburrow::kernel_tuning::configure(ini.kernel_tuning.enabled, ini.kernel_tuning.measure,
                    ini.kernel_tuning.table, cdir.empty() ? std::filesystem::path{} : cdir / "kernel_tuning.tsv");
                // The code each op's first run loaded, per card model (lazy
                // native code: native_kernel_residency.hpp).
                foxburrow::configure_native_code_table(cdir.empty() ? std::filesystem::path{} : cdir / "native_code.tsv");
                // Each card model's measured stage compute (placement's runtime per card).
                foxburrow::configure_compute_fits(cdir.empty() ? std::filesystem::path{} : cdir / "compute_fits.tsv");
                // The sizes jobs ask of each templated op (plan_cache.hpp: what coverage probes trace first).
                foxburrow::plan::configure_binding_history(
                    cdir.empty() ? std::filesystem::path{} : cdir / "plan_bindings.tsv");
                // Plan templates, per build (plan_store.hpp).
                foxburrow::plan::store::configure(cdir, ini.caches.plan_disk_cache_gib);
                // Static offsets kept for the keys that run (plan_offsets.hpp, E23 step 9).
                foxburrow::plan::set_kept_offsets_bytes(static_cast<std::size_t>(ini.caches.plan_offsets_keep_mib) *
                                                        1024 * 1024);
            }
            rt.anima.cfg_interval_enabled   = ini.anima.cfg_interval;
            rt.anima.fbcache_enabled        = ini.anima.fbcache;
            rt.anima.fbcache_threshold      = static_cast<float>(ini.anima.fbcache_threshold);
            rt.anima.fbcache_warmup         = ini.anima.fbcache_warmup;
            rt.anima.fbcache_max_consec_skips = ini.anima.fbcache_max_consec_skips;
            rt.anima.fbcache_taylor_order   = ini.anima.fbcache_taylor_order;
            rt.prefetch_depth_override      = ini.defaults.prefetch_depth_override;
            rt.block_probe                  = ini.defaults.block_probe;
            rt.arena_verify                 = ini.defaults.arena_verify;
            rt.video_model_sticky_jobs      = ini.defaults.video_model_sticky_jobs;
            rt.video_model_sticky_ms        = ini.defaults.video_model_sticky_ms;
            rt.nvenc_max_sessions           = ini.defaults.nvenc_max_sessions;
            rt.nvenc_max_width = ini.defaults.nvenc_max_width;
            rt.nvenc_max_height = ini.defaults.nvenc_max_height;
            rt.nvenc_min_width = ini.defaults.nvenc_min_width;
            rt.nvenc_min_height = ini.defaults.nvenc_min_height;
            rt.thermal_trace_path           = ini.defaults.thermal_trace;
            rt.always_stream                = ini.defaults.always_stream;
            rt.h3_text_encoder              = ini.minimax_h3.text_encoder;
            rt.h3_sage                      = ini.minimax_h3.sage;
            rt.h3_sage3                     = ini.minimax_h3.sage3;
            rt.h3_vdn                       = ini.minimax_h3.vdn;
            rt.h3_vdn_dir                   = ini.minimax_h3.vdn_dir;
            rt.h3_vdn_fp8_out               = ini.minimax_h3.vdn_fp8_out;
            rt.h3_vdn_split_window          = ini.minimax_h3.vdn_split_window;
            rt.h3_vdn_fused_window          = ini.minimax_h3.vdn_fused_window;
            rt.h3_vdn_min_frames            = ini.minimax_h3.vdn_min_frames;
            rt.h3_veda_models               = ini.minimax_h3.veda_models;
            rt.h3_veda_predictor            = ini.minimax_h3.veda_predictor;
            rt.h3_upscaler                  = ini.minimax_h3.upscaler;
            rt.h3_refine_steps              = ini.minimax_h3.refine_steps;
            rt.h3_refine_sigma              = ini.minimax_h3.refine_sigma;
            rt.h3_two_pass_above_pixels     = ini.minimax_h3.two_pass_above_pixels;
            rt.ltx_sage                     = ini.ltx.sage;
            rt.ltx_eta                      = ini.ltx.eta;
            rt.ltx_audio                    = ini.ltx.audio;
            rt.ltx_fbcache                  = ini.ltx.fbcache;
            rt.ltx_fbcache_threshold        = ini.ltx.fbcache_threshold;
            rt.ltx_fbcache_warmup           = ini.ltx.fbcache_warmup;
            rt.ltx_fbcache_max_consec_skips = ini.ltx.fbcache_max_consec_skips;
            rt.ltx_fbcache_taylor_order     = ini.ltx.fbcache_taylor_order;
            rt.ltx_sched_base_shift         = ini.ltx.sched_base_shift;
            rt.ltx_sched_max_shift          = ini.ltx.sched_max_shift;
            rt.ltx_sched_terminal           = ini.ltx.sched_terminal;
            rt.ltx_upsampler                = ini.ltx.upsampler;
            rt.ltx_sched_stretch            = ini.ltx.sched_stretch;
            rt.h3_text_cache_entries        = ini.minimax_h3.text_cache_entries;
            rt.h3_stream_text_encoder       = ini.minimax_h3.stream_text_encoder;
            rt.h3_text_prefetch_depth       = ini.minimax_h3.text_prefetch_depth;
            rt.h3_attn_profile              = ini.minimax_h3.attn_profile;
            rt.h3_attn_profile_block        = ini.minimax_h3.attn_profile_block;
            rt.h3_attn_window               = ini.minimax_h3.attn_window;
            rt.h3_fbcache                   = ini.minimax_h3.fbcache;
            rt.h3_fbcache_threshold         = ini.minimax_h3.fbcache_threshold;
            rt.h3_fbcache_warmup            = ini.minimax_h3.fbcache_warmup;
            rt.h3_fbcache_max_consec_skips  = ini.minimax_h3.fbcache_max_consec_skips;
            rt.h3_fbcache_taylor_order      = ini.minimax_h3.fbcache_taylor_order;
            spdlog::info("[anima] sage={} fp8={} cfg_interval={} fbcache={} (thr={:.3f} warmup={} "
                         "maxskip={} taylor={})",
                         rt.anima.sage_enabled, rt.anima.fp8_enabled, rt.anima.cfg_interval_enabled,
                         rt.anima.fbcache_enabled, rt.anima.fbcache_threshold, rt.anima.fbcache_warmup,
                         rt.anima.fbcache_max_consec_skips, rt.anima.fbcache_taylor_order);
        }
        // Dirs from INI.
        if (!ini.dirs.checkpoints.empty()) models_dirs.push_back(ini.dirs.checkpoints.string());
        if (!ini.dirs.loras.empty())       loras_dirs.push_back(ini.dirs.loras.string());
        embeddings_dir = ini.dirs.embeddings;
        if (!ini.dirs.zimage.empty())      zimage_dirs.push_back(ini.dirs.zimage.string());
        if (!ini.dirs.flux2.empty())       flux2_dirs.push_back(ini.dirs.flux2.string());
        if (!ini.dirs.anima.empty())       anima_dirs.push_back(ini.dirs.anima.string());
        if (!ini.dirs.ltx.empty())       { ltx_dirs.push_back(ini.dirs.ltx.string());
                                           foxburrow::set_ltx_dir(ini.dirs.ltx); }
        foxburrow::ltx_set_cuda_graph(ini.ltx.cuda_graph);
        if (!ini.dirs.h3.empty())        { h3_dirs.push_back(ini.dirs.h3.string());
                                           foxburrow::set_h3_dir(ini.dirs.h3); }
        if (!ini.dirs.moss.empty()) {
            moss_dirs.push_back(ini.dirs.moss.string());
            foxburrow::MossSettings moss;
            moss.dir = ini.dirs.moss;
            moss.text_encoder = ini.moss.text_encoder;
            moss.vae = ini.moss.vae;
            moss.tokenizer = ini.moss.tokenizer;
            moss.distill_dir = ini.moss.distill_dir;
            moss.distill_suffix = ini.moss.distill_suffix;
            moss.edit_adapter = ini.moss.edit_adapter;
            moss.edit_layout = ini.moss.edit_layout;
            moss.uncond_skip_layers = ini.moss.uncond_skip_layers;
            moss.edit_uncond_skip_layers = ini.moss.edit_uncond_skip_layers;
            moss.cfg_interval_low = ini.moss.cfg_interval_low;
            moss.cfg_interval_high = ini.moss.cfg_interval_high;
            moss.sage = ini.moss.sage;
            moss.fbcache = ini.moss.fbcache;
            moss.fbcache_threshold = ini.moss.fbcache_threshold;
            moss.fbcache_warmup = ini.moss.fbcache_warmup;
            moss.fbcache_max_consec_skips = ini.moss.fbcache_max_consec_skips;
            moss.fbcache_taylor_order = ini.moss.fbcache_taylor_order;
            for (const auto& [dit, source] : ini.moss.full_precision)
                moss.full_precision.emplace(dit, foxburrow::MossSettings::FullPrecision{source.weights, source.loras});
            foxburrow::set_moss_settings(std::move(moss));
            try {
                foxburrow::check_moss_full_precision();
            } catch (const std::exception& e) {
                say_config_error(e);
                return 2;
            }
        }
        if (!ini.dirs.upscalers.empty())   upscalers_dirs.push_back(ini.dirs.upscalers.string());
        if (!ini.dirs.taggers.empty())     taggers_dirs.push_back(ini.dirs.taggers.string());
        if (!ini.dirs.bgremovers.empty())  bgremovers_dirs.push_back(ini.dirs.bgremovers.string());
        if (!ini.dirs.embedders.empty())   embedders_dirs.push_back(ini.dirs.embedders.string());
        if (!ini.dirs.vaes.empty())        vaes_dir = ini.dirs.vaes.string();
        if (!ini.tokenizers.clip.empty())  assets_dir = ini.tokenizers.clip.string();
        if (!ini.tokenizers.qwen3.empty()) qwen3_tokenizer_dir = ini.tokenizers.qwen3.string();
        if (!ini.tokenizers.t5.empty())    t5_tokenizer_dir    = ini.tokenizers.t5.string();
        vae_sdxl_default   = ini.vae.sdxl;
        vae_sd15_default   = ini.vae.sd15;
        vae_zimage_default = ini.vae.zimage;
        vae_standalone_dtype = ini.vae.standalone_dtype;
        vae_embedded_dtype   = ini.vae.embedded_dtype;

        // Configure the global model-disk-loader concurrency gate before
        // any caches are touched. Caps how many DIFFERENT-key cold reads
        // can stream from disk at once (default 3); same-key dedup is
        // handled separately by each cache's single-flight latch.
        foxburrow::model_loader_gate().set_permits(ini.caches.max_parallel_loads);
        spdlog::info("model loader gate: max {} concurrent disk loads",
                     foxburrow::model_loader_gate().permits());

        // Phase-2 (parallel dtype convert) worker count for SDXL loads.
        foxburrow::set_materialise_threads(ini.caches.materialise_threads);
        const int eff = foxburrow::materialise_threads();
        if (eff > 0) {
            spdlog::info("sdxl loader: materialise phase using {} worker threads", eff);
        } else {
            spdlog::info("sdxl loader: materialise phase using auto (min(8, hw_threads))");
        }
    }

    // Sensible defaults if no dirs given — but ONLY if they exist, exactly as
    // the zimage/flux2 defaults just below already do.
    //
    // These two pushed their path unconditionally, so a host that deliberately
    // omits the key got a fabricated one instead of nothing. carbohydrate is
    // tag/upscale/bgremove only and its INI says so in as many words ("every
    // other dir key ... is INTENTIONALLY OMITTED ... so the registry never
    // scans for weights this box does not have"); it nevertheless logged
    //   registry: configured model directory does not exist ... models/sdxl
    //   registry: configured model directory does not exist ... models/loras
    // at [error] on every single boot, for directories nobody configured and
    // no capability on that host needs. An error that fires on a correct
    // configuration trains people to ignore the error class.
    //
    // Absent key + absent directory now means what carbohydrate's config says
    // it means: don't scan. An absent key whose conventional directory DOES
    // exist still auto-discovers, so nothing that relied on the default to
    // find real models changes.
    if (models_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/sdxl";
        if (std::filesystem::is_directory(def)) models_dirs.push_back(def.string());
    }
    if (loras_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/loras";
        if (std::filesystem::is_directory(def)) loras_dirs.push_back(def.string());
    }
    // The private LoRA directory exists on every burrow that has a LoRA
    // directory, and before the registry starts, so its first walk watches it.
    // (Only inside a LoRA directory that is there: a mistyped one is reported
    // by the registry, not created here.)
    if (!loras_dirs.empty() && std::filesystem::is_directory(loras_dirs.front())) {
        const auto private_dir = std::filesystem::path(loras_dirs.front())
            / foxburrow::ModelRegistry::kPrivateLoraDirName;
        std::error_code ec;
        std::filesystem::create_directory(private_dir, ec);
        if (ec)
            spdlog::error("cannot create the private LoRA directory {}: {} — trained LoRAs "
                          "will not be installed on this burrow", private_dir.string(), ec.message());
        else
            foxburrow::set_private_lora_root(loras_dirs.front());
    }
    if (zimage_dirs.empty()) {
        // Default: only auto-discover if the directory actually exists, so
        // people without Z-Image installed don't get warnings.
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/zimage";
        if (std::filesystem::is_directory(def)) {
            zimage_dirs.push_back(def.string());
        }
    }
    if (flux2_dirs.empty()) {
        // Conventional install location: ~/dev/foxburrow-cpp/models/flux2/
        // also covered by canonical /home/makefoxbot/foxburrow-cpp path.
        for (const auto& p : {"/home/makefoxbot/dev/foxburrow-cpp/models/flux2",
                              "/home/makefoxbot/foxburrow-cpp/models/flux2"}) {
            if (std::filesystem::is_directory(p)) {
                flux2_dirs.push_back(p);
                break;
            }
        }
    }
    if (upscalers_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/upscalers";
        if (std::filesystem::is_directory(def)) {
            upscalers_dirs.push_back(def.string());
        }
    }
    if (taggers_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/taggers";
        if (std::filesystem::is_directory(def)) {
            taggers_dirs.push_back(def.string());
        }
    }
    if (bgremovers_dirs.empty()) {
        const std::filesystem::path def = "/home/makefoxbot/foxburrow-cpp/models/bgremovers";
        if (std::filesystem::is_directory(def)) {
            bgremovers_dirs.push_back(def.string());
        }
    }

    std::vector<torch::Device> devices;
    std::vector<foxburrow::GpuConfig> per_gpu;
    // GPU-split: physical-device UUID -> parallel_stages. Passed to Gpus::init so
    // it expands each card into N logical lanes in the SAME cuda order the
    // devices/per_gpu vectors are expanded below (they must stay index-aligned:
    // runners_ index by logical Gpu, dispatcher by per_gpu[i]).
    std::unordered_map<std::string, int> split_by_uuid;
    std::unordered_map<int, std::uint32_t> lanes_by_dev;   // cuda index -> parallel_stages (per-card carve)
    std::optional<foxburrow::LlmService::Settings> llm_card;

    // Discover native CUDA indices, then match enabled cards by UUID below.
    // Never construct or accept an environment-based visibility mask.

    if (!torch::cuda::is_available()) {
        spdlog::error("no CUDA devices available");
        return 1;
    }
    const int n_cuda = static_cast<int>(torch::cuda::device_count());

    {
        // INI is authoritative — only enable cards whose UUID matches a
        // [GPU-...] section AND has enabled=true.
        std::unordered_map<std::string, const foxburrow::GpuConfig*> by_uuid;
        for (const auto& g : ini.gpus) by_uuid[g.uuid] = &g;
        for (int i = 0; i < n_cuda; ++i) {
            std::string uuid;
            try { uuid = foxburrow::cuda_device_uuid(i); }
            catch (const std::exception& e) {
                spdlog::warn("device {}: {} — skipping", i, e.what()); continue;
            }
            auto it = by_uuid.find(uuid);
            if (it == by_uuid.end()) {
                spdlog::info("device {} ({}): not in config, skipping", i, uuid);
                continue;
            }
            if (!it->second->enabled) {
                spdlog::info("device {} ({}): [GPU-...] enabled=false, skipping", i, uuid);
                continue;
            }
            // An LLM card runs nothing else (LLM_DESIGN §4.1): it is held out
            // of the image scheduler and owned by the LLM service.
            if (!ini.llm.name.empty() && it->second->pinned_models.count(ini.llm.name)) {
                if (llm_card) {
                    spdlog::error("device {} ({}): a second card pins '{}'; one LLM card per burrow for now",
                                  i, uuid, ini.llm.name);
                    return 1;
                }
                llm_card = foxburrow::LlmService::Settings{ini.llm.name, ini.llm.dir, ini.llm.api_key, i,
                                                           it->second->llm_slots, it->second->llm_context,
                                                           ini.llm.step_tokens, ini.llm.kv_dtype, ini.llm.speculate};
                spdlog::info("device {} ({}): LLM card for '{}'", i, uuid, ini.llm.name);
                continue;
            }
            // Expand into parallel_stages logical lanes (default 1). N torch::Device
            // + N GpuConfig entries per physical card, matching the N logical Gpu
            // siblings Gpus::init builds for this cuda_index.
            const int splits = std::max(1, it->second->parallel_stages);
            split_by_uuid[uuid] = splits;
            lanes_by_dev[i] = static_cast<std::uint32_t>(splits);
            for (int s = 0; s < splits; ++s) {
                devices.emplace_back(torch::Device(torch::kCUDA, i));
                per_gpu.push_back(*it->second);
            }
        }
        if (devices.empty()) {
            spdlog::error("no enabled GPUs from config — exiting");
            return 1;
        }
    }

    // One process per card (hold_card), taken here, before anything below makes a context: a second daemon
    // or a tool on these cards stops now, without touching them, rather than OOMing this one's stages.
    try {
        for (const auto& dev : devices) foxburrow::hold_card(dev.index());
        if (llm_card) foxburrow::hold_card(llm_card->cuda_index);
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 2;
    }

    spdlog::info("devices: {}", [&]{
        std::string s;
        for (size_t i = 0; i < devices.size(); ++i) { if (i) s += ", "; s += devices[i].str(); }
        return s;
    }());

    // Finding E's negative-GiB flooring went with the knobs it guarded: the
    // file-cache budgets no longer exist, and [cache-N] size_gib is floored at
    // its own parse boundary.

    foxburrow::Dispatcher::Config cfg;
    for (const auto& d : models_dirs)    cfg.checkpoint_dirs.emplace_back(d);
    for (const auto& d : loras_dirs)     cfg.lora_dirs.emplace_back(d);
    for (const auto& d : zimage_dirs)    cfg.zimage_dirs.emplace_back(d);
    for (const auto& d : flux2_dirs)     cfg.flux2_dirs.emplace_back(d);
    for (const auto& d : anima_dirs)     cfg.anima_dirs.emplace_back(d);
    for (const auto& d : ltx_dirs)       cfg.ltx_dirs.emplace_back(d);
    for (const auto& d : h3_dirs)        cfg.h3_dirs.emplace_back(d);
    for (const auto& d : moss_dirs)      cfg.moss_dirs.emplace_back(d);
    for (const auto& d : upscalers_dirs) cfg.upscaler_dirs.emplace_back(d);
    for (const auto& d : taggers_dirs)   cfg.tagger_dirs.emplace_back(d);
    for (const auto& d : bgremovers_dirs) cfg.bgremover_dirs.emplace_back(d);
    for (const auto& d : embedders_dirs) cfg.embedder_dirs.emplace_back(d);
    if (!vaes_dir.empty()) cfg.vaes_dir = vaes_dir;
    cfg.embeddings_dir = embeddings_dir;
    cfg.vae_sdxl_default   = vae_sdxl_default;
    cfg.vae_sd15_default   = vae_sd15_default;
    cfg.vae_zimage_default = vae_zimage_default;
    // (a request's `vae_dtype` overrides either)
    cfg.vae_standalone_dtype = foxburrow::compute_dtype_from_string(vae_standalone_dtype, c10::kFloat);
    cfg.vae_embedded_dtype   = foxburrow::compute_dtype_from_string(vae_embedded_dtype,   c10::kFloat);
    cfg.hasher_threads = hasher_threads;
    cfg.reconcile_minutes = ini.dirs.reconcile_minutes;
    cfg.per_gpu = std::move(per_gpu);
    cfg.defaults = ini.defaults;
    cfg.overprovision_slots = ini.scheduler.overprovision_slots;
    cfg.cold_claim_refuse   = ini.scheduler.cold_claim_refuse;
    cfg.devices = std::move(devices);
    cfg.inference_dtype = c10::kHalf;
    cfg.tokenizer_vocab  = std::filesystem::path(assets_dir) / "vocab.json";
    cfg.tokenizer_merges = std::filesystem::path(assets_dir) / "merges.txt";
    // PRE-VALIDATE, like the qwen3/t5 tokenizers below already do. Without
    // this the CLIP tokenizer's absence surfaces as a throw out of the
    // Dispatcher constructor, which escapes main into std::terminate — an
    // ordinary "you pointed me at the wrong assets dir" reported as a crash
    // dump and exit 134. The config-less mode main documents as supported uses
    // a BUILT-IN default assets path, so a fresh checkout hits exactly this.
    if (!std::filesystem::exists(cfg.tokenizer_vocab)
        || !std::filesystem::exists(cfg.tokenizer_merges)) {
        spdlog::error("CLIP tokenizer not found at '{}' — need both vocab.json and "
                      "merges.txt. Set [tokenizers] clip in the INI, or pass "
                      "--assets <dir>.", assets_dir);
        return 1;
    }
    auto qwen_tok_path = std::filesystem::path(qwen3_tokenizer_dir) / "tokenizer.json";
    if (std::filesystem::exists(qwen_tok_path)) {
        cfg.qwen3_tokenizer_json = qwen_tok_path;
    }
    // T5 tokenizer for Anima. Explicit [tokenizers] t5 dir, else default to a
    // `t5_tokenizer` sibling of the qwen3 tokenizer dir (assets/t5_tokenizer/).
    std::filesystem::path t5_tok_path =
        !t5_tokenizer_dir.empty()
            ? std::filesystem::path(t5_tokenizer_dir) / "tokenizer.json"
            : std::filesystem::path(qwen3_tokenizer_dir).parent_path()
                  / "t5_tokenizer" / "tokenizer.json";
    if (std::filesystem::exists(t5_tok_path)) {
        cfg.t5_tokenizer_json = t5_tok_path;
    }

    // Per-device VRAM budget anchor: free_post.
    //
    // "Start CUDA, then ask the driver how much VRAM is left." We force our
    // primary context to come up, wait for the card to go quiescent (a
    // gracefully-restarting predecessor may still be releasing memory), then
    // read cudaMemGetInfo.free. That number — free_post — already excludes the
    // CUDA context AND anything another process holds, so the budget is
    // anchored to reality instead of (total − a-guessed-overhead). Every prior
    // negative-budget regression came from the latter: cudaMemGetInfo is
    // system-wide on Linux, so subtracting a modeled context from total folds
    // in foreign occupants and a constant can't track them. free_post sidesteps
    // both. ctx is still measured, but only for telemetry.
    //
    // The CONTEXT is the one byte count below the PyTorch caching allocator
    // (getDeviceStats can't see it). free_post captures it for free; everything
    // above the context — tensors, cuBLAS/cuDNN workspace, every load — flows
    // through the allocator and gets exact per-allocation attribution.
    std::vector<std::size_t> per_device_free_post(cfg.devices.size(), 0);
    std::vector<std::size_t> per_device_ctx_bytes(cfg.devices.size(), 0);
    // Capture the CUDA device index for each ENABLED position now, while
    // cfg.devices is still alive (it is std::move'd into the Dispatcher below).
    // On a partially-enabled box cfg.devices is a SUBSET of all CUDA devices, so
    // the enabled-position index i (which also keys per_device_* and
    // dispatcher.vram_registry(i)) is NOT the same as the position in the
    // Gpus collection — Gpus::init enumerates ALL CUDA devices. This vector lets
    // the per-card wiring loop below resolve the matching Gpu by UUID (the shared
    // identity), never by raw position. Identical to i when every card is enabled.
    std::vector<int> enabled_cuda_index(cfg.devices.size(), -1);
    for (std::size_t i = 0; i < cfg.devices.size(); ++i)
        enabled_cuda_index[i] = cfg.devices[i].index();
    for (std::size_t i = 0; i < cfg.devices.size(); ++i) {
        const auto& dev = cfg.devices[i];
        if (!dev.is_cuda()) continue;
        if (cudaError_t e = cudaSetDevice(dev.index()); e != cudaSuccess) {
            // audit: an unchecked failure leaves the PREVIOUS device current and anchors THIS
            // device's budget to the wrong card's free memory — a silent mis-budget. Skip + warn.
            spdlog::warn("[main] cudaSetDevice({}) failed ({}) — skipping its VRAM anchor",
                         dev.index(), cudaGetErrorString(e));
            continue;
        }

        std::size_t card_total = 0;
        auto free_now = [&]() -> std::size_t {
            std::size_t f = 0, t = 0;
            if (cudaMemGetInfo(&f, &t) != cudaSuccess) return 0;
            card_total = t;
            return f;
        };

        // Anchor immediately — no quiescence wait.
        //
        // There was a 20 s poll here that waited for the card to be both stable
        // and >= 85% free before anchoring, to avoid picking up a budget while a
        // PREDECESSOR foxburrowd was mid-shutdown (tensors freed, CUDA context
        // not yet torn down). It is gone for two reasons.
        //
        // It could never be SATISFIED on a card with a long-lived co-tenant —
        // Plex, a game, a notebook, any number of unrelated CUDA processes — so
        // on those boxes it burned its full 20 s cap on every single launch and
        // then anchored conservatively anyway.
        //
        // And it is now redundant for a better reason than the re-anchor tick
        // that used to justify it (that tick is deleted -- it re-armed the
        // allocator fence 90 times a minute and caused far more OOMs than it
        // prevented). The budget is card_total − safety, a STATIC figure that
        // does not depend on what was free at startup at all, and
        // available_bytes() folds a fresh cudaMemGetInfo on every call. A
        // still-draining predecessor therefore depresses only the live reading,
        // which recovers by itself the instant it exits -- no anchor to be stuck
        // at, so nothing for a quiescence wait to protect.
        //
        // The call populates card_total for the telemetry below.
        (void)free_now();

        // Runner threads initialize their own library handles and streams
        // after the managed arena exists, before the final boot budget seal.
        const std::size_t free_before = free_now();
        void* probe = nullptr;
        const cudaError_t e = cudaMalloc(&probe, 1);   // forces primary context
        const std::size_t free_after = free_now();
        if (probe) cudaFree(probe);

        // free_post = free with our context up. Use free_after (probe still
        // counted) → a few-MiB-conservative anchor, which is safe.
        (void)e;
        per_device_free_post[i] = (free_after > 0) ? free_after : free_before;
        // Telemetry: bytes the card is NOT giving us = context (+ any foreign
        // occupant). On a single-tenant card this is the real CUDA context.
        // (The cudaMalloc(1) probe delta is unreliable for this — the context
        // is usually already up by now, so the delta reads ~0; total − free_post
        // is the honest number.)
        per_device_ctx_bytes[i] = (card_total > per_device_free_post[i])
            ? (card_total - per_device_free_post[i]) : 0;

        spdlog::info("gpu[{}] free_post={:.0f} MiB (CUDA context up; budget anchor); "
                     "context+foreign held {:.0f} MiB (telemetry)",
                     i, per_device_free_post[i] / (1024.0 * 1024.0),
                     per_device_ctx_bytes[i] / (1024.0 * 1024.0));
    }

    // Initialize the PyTorch caching allocator for ALL visible devices now.
    // The per-device GpuLedger's set_ceiling() calls
    // CUDACachingAllocator::setMemoryFraction() to fence the pool at the budget;
    // that throws "Allocator not initialized for device" if nothing has yet
    // allocated a tensor on the device (the allocator is lazy-initialised on
    // first use). On a worker with an eager pinned-tagger load the load happens
    // to initialise it first, but a box with NO taggers (e.g. the 9-GPU Maltose
    // worker) never touches the allocator before set_ceiling → hard crash at
    // startup. init() is idempotent and only sizes the per-device structures.
    {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            c10::cuda::CUDACachingAllocator::init(dev_count);
        }
    }

    // In-allocator OOM telemetry net (Honest Ledger §2 layer 5). These fire
    // from inside the allocator at the exact moment it can't satisfy a malloc —
    // BEFORE the c10::OutOfMemoryError propagates. With the allocator-true
    // admission denominator + verified-freed eviction in place, the steady
    // state should NEVER trip these; if one fires it is the authoritative
    // signal of a residual cold-shape/interior-malloc undershoot, logged with
    // the exact device + size + free so the drift dashboard (step 11) and the
    // operator can see precisely what near-OOMed. Pure logging — no locks, so
    // no risk of the allocator-lock ↔ registry-lock inversion the design's
    // FreeMemoryCallback analysis warned about (that active-eviction callback
    // is deliberately deferred; the runner hard-evict+retry backstop covers
    // the recovery half). Registered once, globally on the allocator.
    // Arg semantics depend on WHICH allocator fires the observer: arg2 is
    // always the FAILED ASK, but args 3/4 are (va_live, committed) when the
    // arena's throw_oom fires it, and (setMemoryFraction ceiling, real
    // cudaMemGetInfo free) when torch's native path does (Shadow mode /
    // uncarved devices). The old "device_total/device_free" labels asserted
    // the native meaning universally and printed free > total on maltose
    // (committed > va_live under lazy decommit), sending the triage toward
    // a phantom 10 GiB card. The one number that is trustworthy on BOTH
    // paths is the driver query made right here (log-path telemetry, not
    // policy) — lead with it, print args 3/4 under path-qualified names.
    c10::cuda::CUDACachingAllocator::attachOutOfMemoryObserver(
        [](int64_t device, std::size_t ask, std::size_t obs_a3,
           std::size_t obs_a4) {
            std::size_t drv_free = 0, drv_total = 0;
            if (cudaMemGetInfo(&drv_free, &drv_total) != cudaSuccess) {
                drv_free = drv_total = 0;
                (void)cudaGetLastError();
            }
            spdlog::error("[cuda:{}] ALLOCATOR OOM about to throw — failed "
                          "ask={:.0f} MiB, driver free={:.0f} of {:.0f} MiB; "
                          "observer args a3={:.0f} a4={:.0f} MiB (arena path: "
                          "va_live/committed; native path: capped-total/"
                          "driver-free). Admission/eviction failed to keep "
                          "this card under budget; runner backstop will "
                          "hard-evict + retry.",
                          device, ask / (1024.0 * 1024.0),
                          drv_free / (1024.0 * 1024.0),
                          drv_total / (1024.0 * 1024.0),
                          obs_a3 / (1024.0 * 1024.0),
                          obs_a4 / (1024.0 * 1024.0));
        });
    // OomRejectionObserver's signature is
    // (device, alloc_size, total_allocated, device_total) — the last two were
    // named device_total/device_free here and PRINTED under those names, so the
    // line reported our own allocated bytes as the card's capacity and the
    // card's capacity as free memory. It also described itself as firing "at the
    // memory fence", which is the wrong mechanism: this observer belongs to the
    // throw_on_cudamalloc_oom policy (default off, and nothing in this tree
    // enables it), while the fence this daemon actually arms is
    // setMemoryFraction, whose rejections surface through the correctly-labelled
    // attachOutOfMemoryObserver above.
    c10::cuda::CUDACachingAllocator::attachOomRejectionObserver(
        [](int64_t device, std::size_t alloc_size, std::size_t total_allocated,
           std::size_t device_total) {
            spdlog::warn("[cuda:{}] allocator rejected a {:.0f} MiB alloc "
                         "(allocated={:.0f}, device_total={:.0f} MiB) — "
                         "throw_on_cudamalloc_oom policy, caught as "
                         "c10::OutOfMemoryError rather than a driver OOM",
                         device, alloc_size / (1024.0 * 1024.0),
                         total_allocated / (1024.0 * 1024.0),
                         device_total / (1024.0 * 1024.0));
        });

    // Pinned staging ring — the ONLY pinned host memory in the process when
    // pin_model_cache is off. A fixed handful of page-locked buffers allocated
    // once here; cached (pageable) models stream to the GPUs through them. Init
    // unconditionally: it's the H2D path for the unpinned default and harmless
    // (a small fixed reservation) when legacy pinning is on.
    {
        const std::size_t cnt = std::max<int>(2, ini.caches.staging_ring_count);
        const std::size_t bb  = static_cast<std::size_t>(std::max<int>(32, ini.caches.staging_buffer_mib))
                                * 1024 * 1024;
        const std::size_t copy_threads = static_cast<std::size_t>(ini.caches.staging_copy_threads);
        const std::size_t copy_chunk = static_cast<std::size_t>(ini.caches.staging_copy_chunk_mib)
                                     * 1024 * 1024;
        foxburrow::PinnedStagingRing::instance().configure(cnt, bb, copy_threads, copy_chunk);
    }

    // Model masters remain pageable. Only the fixed transport rings acquire
    // CUDA host mappings, and all rings are initialized before the boot seal.

    // -------- foxburrow event bus must outlive Dispatcher so that its
    // ModelRegistry can attach before scanning. ----------------------
    foxburrow::EventBus bus;

    spdlog::info("VAE dtypes: standalone={} embedded={}",
                 vae_standalone_dtype, vae_embedded_dtype);

    // Workers borrow each card's ledger. Enabled lanes and worker configuration
    // are both ordered by native CUDA ordinal and then by lane within that card.
    foxburrow::Gpus::init(bus, split_by_uuid);

    {
        auto& gp = foxburrow::Gpus::instance();
        bool aligned = (gp.lane_count() == cfg.devices.size());
        for (std::size_t i = 0; aligned && i < cfg.devices.size(); ++i)
            aligned = (gp.lane(static_cast<int>(i)).card().cuda_index()
                       == cfg.devices[i].index());
        if (!aligned) {
            std::string lanes, want;
            for (std::size_t i = 0; i < gp.lane_count(); ++i)
                lanes += (i ? ", " : "") + std::to_string(
                    gp.lane(static_cast<int>(i)).card().cuda_index());
            for (std::size_t i = 0; i < cfg.devices.size(); ++i)
                want += (i ? ", " : "") + std::to_string(cfg.devices[i].index());
            spdlog::error("FATAL: lane/config device mismatch — Gpus lanes map to "
                          "cuda [{}] but the configured devices are cuda [{}]. Every "
                          "downstream index is a LANE index, so this would place work "
                          "on the wrong card. Check enabled GPU UUIDs and parallel_stages "
                          "in the INI.", lanes, want);
            return 1;
        }
    }

    // Build the [cache-N] pools BEFORE the Dispatcher, because the Dispatcher's
    // constructor eager-loads pinned/preload upscalers, taggers and bgremovers
    // THROUGH these pools. This used to run ~300 lines later, so on any burrow
    // that pins one, every eager load at startup failed — silently, since the
    // lazy path reloads it on first use and the only symptom is a cold first
    // request on a model the operator explicitly asked to be hot.
    //
    // Safe to hoist: it depends only on ini.caches (fully parsed far above) and
    // on nothing the Dispatcher creates, and the pool-eviction path it feeds
    // guards on Gpus::initialised(), which is true by here.
    //
    // Validation already happened at config parse (unknown type, a type claimed
    // twice, any producible type nobody claims — all fatal there, naming the
    // section), so this only wires what was accepted. A config with no
    // [cache-N] sections leaves the cache empty and the per-kind caches in force.
    foxburrow::ModelCache::init(ini.caches);
    foxburrow::initialize_stage_output_fingerprints(
        ini.server.stage_output_fingerprints, foxburrow::Gpus::instance().lane_count());

    foxburrow::Dispatcher dispatcher(std::move(cfg));
    dispatcher.registry().attach(bus);
    // Expand allow_models / deny_models group aliases. This first pass is
    // deliberately PREMATURE: the Dispatcher ctor's registry start() does the
    // synchronous stat-scan and then spawns hashers without a barrier, and a
    // group only expands over entries whose status is Ready. On a box with no
    // .fpcache every entry is still Pending here, so every group expands to
    // nothing. Run it anyway so gates are never wider than configured in the
    // startup window, with warnings off (every real token would look unknown),
    // then refresh on each registry settle below.
    dispatcher.finalize_model_gates(/*warn=*/false);
    // The refresh. Fires when the discovery walk completes (a warm box hashes
    // nothing, so this is the only settle it ever sees), when the hash queue
    // drains — the cold-start scan and every hot-drop batch — and on live
    // removal. Registering after a walk that already finished delivers that
    // settle immediately. Without it a group alias
    // resolved once, against an empty catalog, and stayed wrong until restart:
    // `allow_models = sdxl_checkpoints` denied every model on the card, and a
    // hot-dropped model was never added to an existing allow set.
    // (one LoRA this burrow wrote changes only the loras group: nothing to redo for gates that do not
    // name it)
    dispatcher.registry().set_on_inventory_settled([&dispatcher](foxburrow::InventoryChange cause) {
        if (cause == foxburrow::InventoryChange::LoraAdopted && !dispatcher.gates_name_group(foxburrow::kGroupLoras))
            return;
        dispatcher.finalize_model_gates();
    });

    // Start NVML thermal/power probe per GPU. Drives the GpuThrottle
    // event (EXPECTATIONS.md §4 line 181). Silently no-ops on hosts
    // where NVML init fails.
    //
    // Also populate per-card reserved_vram_bytes from (a) the INI's
    // cuDNN workspace budget and (b) the pre-measured CUDA context
    // overhead. SdxlComponentOwner already has its own cuDNN budget;
    // this exposes the same numbers at the Gpu level for
    // EvictionPlanner + status callers.
    // Iterate the ENABLED positions (the index i that also keys per_device_* and
    // dispatcher.vram_registry(i)) and resolve the matching Gpu by UUID — NOT by
    // positional index into the Gpus collection, which enumerates ALL CUDA
    // devices and so is mis-aligned on a partially-enabled box. On a fully-enabled
    // box enabled_cuda_index[i] == i == the Gpus position, so this is unchanged.
    // Collected during the loop, logged after it: the PCIe grouping is only
    // correct once EVERY card has registered its chain (see the deferral note at
    // the register_chain call below).
    struct PcieTopoLogEntry { int cuda_idx; std::string bdf; int width; int gen; };
    std::vector<PcieTopoLogEntry> pcie_topo_log;
    for (std::size_t i = 0; i < enabled_cuda_index.size(); ++i) {
        std::string g_uuid;
        try { g_uuid = foxburrow::cuda_device_uuid(enabled_cuda_index[i]); }
        catch (const std::exception& e) {
            spdlog::warn("per-card wiring: cuda_device_uuid({}) failed: {} — skipping",
                         enabled_cuda_index[i], e.what());
            continue;
        }
        // by_uuid resolves the CARD, which is what per-card wiring wants. This
        // used to need a positional workaround because Gpu was per-lane: every
        // split sibling shared a uuid, so by_uuid always returned lane 0 and
        // lanes >=1 never got set_reserved_overhead (their reserved_vram_bytes
        // stayed 0, over-stating the activation budget). With one Gpu per card
        // there is exactly one object per uuid and the ambiguity is gone.
        foxburrow::Gpu* gp = foxburrow::Gpus::initialised()
            ? foxburrow::Gpus::instance().by_uuid(g_uuid) : nullptr;
        if (!gp) {
            spdlog::warn("per-card wiring: enabled device cuda:{} ({}) not found in "
                         "Gpus collection — skipping", enabled_cuda_index[i], g_uuid);
            continue;
        }
        auto& g = *gp;
        // Host-wide, idempotent: the CPU meter starts with the first card's
        // probe and stops with the probes.
        foxburrow::CpuMeter::instance().start();

        // §7.6.1 PCIe topology: per-GPU leaf width/gen (NVML, by canonical UUID) +
        // switch grouping (NUMA node = shared-upstream proxy; GPUs on one node
        // contend on one bandwidth ledger). Seeds the per-switch ledger; the real
        // throughput samples from component loads (§7.6.4) calibrate it thereafter.
        {
            int width = 16, gen = 3;
            std::string bdf;
            nvmlDevice_t ndev{};
            if (nvmlDeviceGetHandleByUUID(g.uuid().c_str(), &ndev) == NVML_SUCCESS) {
                unsigned int w = 0, ge = 0;
                if (nvmlDeviceGetMaxPcieLinkWidth(ndev, &w) == NVML_SUCCESS && w) width = static_cast<int>(w);
                if (nvmlDeviceGetMaxPcieLinkGeneration(ndev, &ge) == NVML_SUCCESS && ge) gen = static_cast<int>(ge);
                nvmlPciInfo_t pci{};
                if (nvmlDeviceGetPciInfo(ndev, &pci) == NVML_SUCCESS) {
                    bdf = pci.busIdLegacy;   // "0000:86:00.0" — matches sysfs (lowercase)
                    bdf = foxburrow::ascii_lower(bdf);
                }
            }
            // §P.2.1 / GPU-id-resolution: register under the GPU's CUDA DEVICE index
            // (g.device().index()) — the SAME key every switch_of()/leaf_ceiling_bpms()
            // query uses — NOT the enumeration position i. On a partially-enabled box the
            // Gpus collection position i != the device index, so keying by i silently lost
            // the topology. Identical to i when every card is enabled.
            const int cuda_idx = g.device().index();
            const int sw = g.cpu_numa_node() >= 0 ? g.cpu_numa_node() : cuda_idx;
            // Seed the legacy leaf + NUMA proxy (fallback), then walk the FULL sysfs PCIe
            // chain — every bridge/switch hop up to the root complex — so a narrow shared
            // switch uplink (prod: 3-4 GPUs behind one x8) becomes the real CPU↔GPU
            // bottleneck + a contention group, not the GPU's x16 leaf link.
            auto& topo = foxburrow::PcieTopology::instance();
            topo.register_gpu(cuda_idx, width, gen, sw);
            if (!bdf.empty()) topo.register_chain(cuda_idx, bdf);
            // Logging is DEFERRED to after every card has registered — see the
            // pcie_topo_log pass below. switch_of()/contention_group_size() are
            // derived from the set of chains registered SO FAR, so logging here
            // reported a partial view: on Maltose cuda:0 and cuda:3 both hang off
            // switch 88:00.0, but cuda:0 registered first, saw no peer, and logged
            // "switch=0 contention=1" while cuda:3 logged "contention=2" for the
            // same uplink. The stored grouping was always right (every register
            // rebuilds it from all chains) — only the line was stale.
            pcie_topo_log.push_back({cuda_idx, bdf, width, gen});
        }
        // PER-CARD, not the fleet default. `cudnn_workspace_mib` is settable
        // under [GPU-<uuid>] and the DISPATCHER already honours the override
        // when it caps cuDNN's workspace (dispatcher.cpp) — but this, the
        // ledger's matching RESERVATION, read [defaults] only. So a card raised
        // to 512 would let cuDNN take 512 while the ledger held back 256 and
        // handed the difference out as activation budget: admission over-promises
        // by exactly the override, on precisely the card an operator raised
        // because it was already tight. Both sides now resolve through the same
        // eff_ helper.
        const foxburrow::GpuConfig* gcfg = nullptr;
        for (const auto& c : ini.gpus) {
            if (c.uuid == g_uuid) { gcfg = &c; break; }
        }
        // Per-job-type lane caps, [defaults] merged under [GPU-...]. A type with
        // no entry stays uncapped and inherits parallel_stages.
        g.set_max_parallel(gcfg ? foxburrow::eff_max_parallel(*gcfg, ini.defaults)
                                : ini.defaults.max_parallel);
        const int ws_mib = gcfg ? foxburrow::eff_cudnn_workspace_mib(*gcfg, ini.defaults)
                                : ini.defaults.cudnn_workspace_mib;
        const std::size_t cudnn_ws_bytes =
            static_cast<std::size_t>(ws_mib) * 1024ULL * 1024ULL;
        // This is the PRE-warm figure; the post-warm re-anchor below the carve
        // raises it to whatever startup actually cost driver-side.
        const std::size_t ctx_bytes = (i < per_device_ctx_bytes.size())
            ? per_device_ctx_bytes[i] : 0;
        g.set_reserved_overhead(cudnn_ws_bytes, ctx_bytes);
        spdlog::info("gpu[{}] reserved overhead: cuDNN={:.0f} MiB, CUDA ctx={:.0f} MiB",
                     i, cudnn_ws_bytes / (1024.0 * 1024.0),
                     ctx_bytes / (1024.0 * 1024.0));

        // Per-card OUTPUT-EDGE policy, resolved from this card's own [GPU-<uuid>]
        // section (falling back to [defaults]). Nothing read the per-card value
        // before: the submit ceiling installed only the fleet-wide MAXIMUM, so a
        // card configured smaller than its widest peer had no protection at all,
        // while three comments asserted it "gates placement". With no INI there is
        // no section to resolve and the gate stays off, matching the submit path.
        for (const auto& gc : ini.gpus) {
            if (gc.uuid != g_uuid) continue;
            const int edge = foxburrow::eff_max_output_edge(gc, ini.defaults);
            g.set_max_output_edge(edge);
            spdlog::info("gpu[{}] max_output_edge: {} px", i, edge);
            break;
        }

        // The per-card budget seeding that used to close this loop is gone.
        //
        // It anchored a ledger budget to free_post (real free VRAM measured just
        // after our context came up on a quiescent card), subtracted an INI
        // safety margin for caching-allocator fragmentation, and armed the
        // allocator fence at the result. Three separate footguns lived in it: a
        // card that missed the call kept BudgetState::Unset and then admitted
        // EVERYTHING with a zero reservation; the lookup had to be by UUID
        // because positional `lane(i)` diverges from cfg.devices whenever a
        // visible device is not INI-enabled; and with GPU-split the budget had
        // to be the whole card rather than free_post/N, or one lane's ordinary
        // working set threw over-budget against a fence set at 1/N.
        //
        // None of it has a successor. The arena takes its span from the driver
        // below (see carve_all) and that span IS the budget -- measured, not
        // modelled, per physical card by construction, and impossible to leave
        // unset because a card with no arena serves nothing at all.
    }
    // PCIe topology, logged only now that EVERY enabled card has registered its
    // chain. switch_of()/contention_group_size() answer against the full set from
    // here on, so two GPUs sharing an uplink report the SAME switch id and the
    // SAME contention count — which is what makes the line usable for diagnosing
    // a shared-switch bottleneck.
    {
        auto& topo = foxburrow::PcieTopology::instance();
        for (const auto& e : pcie_topo_log) {
            const auto chain = topo.chain(e.cuda_idx);
            if (!chain.detected) {
                spdlog::info("[pcie-topo] cuda:{} sysfs walk unavailable (bdf='{}') — using "
                             "NVML leaf x{} gen{} switch={}",
                             e.cuda_idx, e.bdf, e.width, e.gen, topo.switch_of(e.cuda_idx));
                continue;
            }
            std::string hops;
            for (const auto& h : chain.hops) {
                if (!hops.empty()) hops += " -> ";
                hops += (h.is_bridge ? "sw:" : "gpu:") + h.bdf
                      + " x" + std::to_string(h.width) + "/gen" + std::to_string(h.gen);
            }
            const int  grp    = topo.contention_group_size(e.cuda_idx);
            const auto shared = topo.shared_uplink_bdf(e.cuda_idx);
            spdlog::info("[pcie-topo] cuda:{} [{}] bottleneck x{} gen{} ({:.2f} GB/s) "
                         "uplink={} contention={}{}",
                         e.cuda_idx, hops, chain.bottleneck_width, chain.bottleneck_gen,
                         chain.bottleneck_width * foxburrow::pcie_lane_gbps(chain.bottleneck_gen),
                         shared.empty() ? std::string("private") : shared, grp,
                         grp > 1 ? " — SHARED, this uplink splits under concurrent load" : "");
        }
    }
    // Carve the VRAM arena, if we own allocation. This must run:
    //   AFTER  Gpus::init, so we know which cards are enabled and how many
    //          lanes each carries;
    //   BEFORE the GpuRunners start, because capture_begin() with
    //          cudaStreamCaptureModeGlobal makes ANY later driver allocation on
    //          ANY thread fatal, and a lane can capture as soon as it runs.
    //
    // In this step the arena serves scratch only -- Transient/Job/Workspace/Pool
    // -- while weights still come from stock. So the carve deliberately does NOT
    // take the whole card: it takes fb_arena_mib and leaves the rest to stock,
    // which keeps a working oracle to compare against and means a sizing mistake
    // degrades to stock rather than failing the job.
    if (fb::FbCudaAllocator::mode() == fb::AllocatorMode::Own) {
        std::vector<int> devs;
        const auto ncards = foxburrow::Gpus::instance().card_count();
        for (std::size_t i = 0; i < ncards; ++i) {
            const auto& card = foxburrow::Gpus::instance().card(static_cast<int>(i));
            if (!card.lane_indices().empty()) devs.push_back(card.cuda_index());
        }
        std::sort(devs.begin(), devs.end());
        devs.erase(std::unique(devs.begin(), devs.end()), devs.end());

        // Auto-size per card. Weights still come from stock in this step, so
        // the arena must leave room for them: it is a fraction of what is free
        // NOW, not a fraction of the card. An explicit fb_arena_mib overrides.
        std::size_t arena_bytes = 0;
        std::size_t auto_reserve_bytes = 0;   // the per-card reserve when auto-sizing (may legitimately be 0)
        bool        auto_size_per_card = false;   // the DECISION, carried on its own: a 0 reserve is not "no auto-size"
        if (ini.defaults.fb_arena_mib > 0) {
            arena_bytes = static_cast<std::size_t>(ini.defaults.fb_arena_mib) << 20;
        } else {
            std::size_t smallest_free = SIZE_MAX, smallest_total = SIZE_MAX;
            for (const int d : devs) {
                std::size_t fr = 0, tot = 0;
                c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(d));
                if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                    smallest_free = std::min(smallest_free, fr);
                    smallest_total = std::min(smallest_total, tot);
                }
                cudaGetLastError();
            }
            if (smallest_free == SIZE_MAX) smallest_free = std::size_t(4) << 30;
            if (smallest_total == SIZE_MAX) smallest_total = smallest_free;
            // What we leave behind depends on WHAT we serve.
            //
            // Serving scratch only, stock still has to hold every checkpoint's
            // weights, so it needs most of the card -- taking 85% there starves
            // it exactly as a fixed 8 GiB carve did, which turned a 24-job churn
            // into 24 failures. That case stays a fraction.
            //
            // Holding weights too, the arena is the only thing placing memory,
            // and what must remain outside it is a roughly CONSTANT set (CUDA
            // context, warmed cuBLAS/cuDNN handles, NVENC sessions) -- so the
            // reserve is an amount, not a fraction. The fraction stranded 15%
            // of every card: 1.9 GiB here, 7.2 GiB on a 48 GiB card, for the
            // same few hundred MiB of real need. Stranded bytes are not free
            // either -- they come straight off the honest pixel ceiling, so the
            // burrow rejects work the card could have run.
            if (ini.defaults.fb_arena_weights) {
                // 0 = PER CARD, sized inside carve_all from that card's own
                // free. The fleet minimum computed above is deliberately not
                // used: it is only correct on a uniform box, and on this one --
                // a 12 GiB 4070S beside a 32 GiB 5090 -- it gave the 5090 a
                // 10,496 MiB arena and stranded 21 GiB, which is why LTX came
                // back cold_infeasible on a card that can hold it several times
                // over. An arena is a property of a card, not of the fleet.
                const std::size_t reserve =
                    static_cast<std::size_t>(std::max(0, ini.defaults.fb_arena_reserve_mib)) << 20;
                // Kept ONLY to size the bands, which are fleet-wide by nature
                // (a band is sized for a typical stage). The arena itself is
                // carved per card inside carve_all -- see auto_reserve.
                // TOTAL-based, matching the per-card carve below: the bands must be sized from
                // the arena the card will ACTUALLY get, and that is now (total - reserve). Sizing
                // them from FREE meant a card sharing its GPU with another process got bands
                // scaled to whatever that process happened to be holding at boot.
                arena_bytes = smallest_total > reserve ? smallest_total - reserve : 0;
                if (arena_bytes > smallest_free) arena_bytes = smallest_free;
                arena_bytes &= ~((std::size_t(256) << 20) - 1);
                auto_reserve_bytes = reserve;
                auto_size_per_card = true;
                spdlog::info("[fb-carve] auto-size: PER CARD (own total - {} MiB reserve, capped "
                             "by own free); bands sized from the fleet minimum total {} MiB "
                             "(free {} MiB)",
                             reserve >> 20, smallest_total >> 20, smallest_free >> 20);
            } else {
                // [defaults] fb_arena_pct -- documented and parsed, but this path
                // had a hardcoded 30 and never read it.
                const int pct = std::clamp(ini.defaults.fb_arena_pct, 1, 100);
                arena_bytes = (smallest_free / 100) * static_cast<std::size_t>(pct);
                arena_bytes &= ~((std::size_t(256) << 20) - 1);
                spdlog::info("[fb-carve] auto-size: smallest free {} MiB x {}% => {} MiB/card "
                             "(scratch-only; stock still holds the weights)",
                             smallest_free >> 20, pct, arena_bytes >> 20);
            }
        }
        if (arena_bytes < (std::size_t(512) << 20)) arena_bytes = std::size_t(512) << 20;

        fb::Arena::CarveRequest req;
        // 0 hands the sizing to carve_all, which asks each card for its own
        // free. Bands below still use arena_bytes, which is the fleet figure.
        // Keyed on the decision, not on the reserve: fb_arena_reserve_mib = 0 is a
        // valid per-card auto-size and used to fall back to the fleet-minimum carve
        // while the log line above still claimed PER CARD.
        req.capacity     = auto_size_per_card ? 0 : arena_bytes;
        req.auto_reserve = auto_reserve_bytes;
        // Bands are LOCALITY HINTS, not budgets. The middle carries the bulk.
        //
        // This follows directly from placement being a bias rather than a
        // fence: anything that overflows its band takes from the middle, so a
        // large middle makes the arena behave as ONE shared pool -- which is
        // what stock does, and what a card with 6.6 GiB of weights and ~3 GiB
        // of scratch on 11.6 GiB physically requires. Sizing the bands
        // generously instead partitions the card and reproduces the failure it
        // was meant to avoid: an early attempt gave weights 2,967 MiB, which an
        // SDXL checkpoint overflows immediately.
        //
        // Each band is sized to the COMMON case so the hot path usually hits it
        // and stays contiguous; the tail spills to the middle and still lands.
        // Deliberately SMALL. Every byte in a band is a byte only one kind of
        // traffic can use; every byte in the middle is a byte anything can use.
        // On a card that is genuinely tight -- 11.6 GiB holding 6.6 GiB of
        // weights and a ~3 GiB 2048^2 decode -- partitioning is what turns
        // "fits" into "OOM", and it is why stock survives loads the arena did
        // not: stock has one pool. Bands exist to keep the COMMON case
        // contiguous, not to reserve capacity, so they are sized for a typical
        // stage and everything else lives in the shared middle.
        // ONE TRANSIENT BAND PER LANE THAT ACTUALLY EXISTS.
        //
        // This was hardcoded to 2 while the fleet runs four. A lane with no band
        // is not a slow lane -- Arena::allocate's Transient case is
        // `if (lane < lanes_.size())`, so lanes 2 and 3 matched nothing, missed
        // the arena entirely and fell through to the STOCK allocator for every
        // scratch allocation they ever made. Half the card's lanes were never
        // using the arena at all, which is also where the OOMs were being thrown
        // from: "96 MiB did NOT fit the arena -- falling through to stock",
        // then CUDACachingAllocator failing against 28 MiB of driver memory on a
        // card whose arena had room.
        //
        // Taken from the configured splits, so it follows the machine rather
        // than a constant somebody has to remember to change. Max across cards:
        // the carve request is shared, and a band too many costs a few hundred
        // MiB of locality hint while a band too few costs correctness.
        {
            std::uint32_t max_splits = 1;
            for (const auto& [uuid, n] : split_by_uuid) {
                (void)uuid;
                max_splits = std::max(max_splits, static_cast<std::uint32_t>(std::max(1, n)));
            }
            req.lanes = max_splits;
            req.lanes_by_device = lanes_by_dev;   // the per-card carve narrows to its own count
        }
        // Lane band cap raised 384 → 1536 MiB. The 384 cap made video decode
        // structurally impossible on the big card: tiled LTX decode allocates
        // 300–1200 MiB per tile, the 5090's four 384 MiB bands could never
        // hold one, every tile fell through to the ~600 MiB stock remainder
        // and OOMed against a carve that had room. arena/24 self-scales
        // (5090 → ~1.3 GiB per lane, 4070S → ~460 MiB); the cap only bounds
        // pathological cards. The Ledger's elastic regions (P3) replace this
        // static split outright.
        req.lane_band    = std::min<std::size_t>(arena_bytes / 24, 1536ull << 20);
        req.job_band     = std::min<std::size_t>(arena_bytes / 48, 192ull << 20);
        req.pool_reserve = std::min<std::size_t>(arena_bytes / 96, 128ull << 20);
        req.workspace    = std::min<std::size_t>(arena_bytes / 96, 128ull << 20);
        // Cards whose pool/weights bands must hold a pinned tagger — see the
        // carve_all floors. The dispatcher knows which pins name a tagger.
        req.tagger_devices = dispatcher.devices_with_pinned_tagger();
        // The hires floor applies only where hires may run.
        req.hires_devices = dispatcher.devices_allowing_op(
            foxburrow::StageOp{foxburrow::ModelFamily::SDXL, foxburrow::StageStep::DenoiseHires});

        // Pin cacheInfo to a CONSTANT before the first conv runs.
        //
        // cuDNN reads cacheInfo as a budget grant and keeps the largest plan
        // that fits, caching the choice for the process lifetime. Forwarding it
        // to stock means the answer is stock's free pool -- so carving the arena
        // shrinks that pool, cuDNN picks a smaller-workspace algorithm, and the
        // SAME prompt+seed renders slightly different pixels. Observed exactly
        // that: identical composition, differing IDAT, purely because the free
        // pool moved. A constant makes the plan choice independent of arena
        // size, of peer lanes, and of anything else happening on the card.
        // PER CARD (round-6 audit): the ledger reservation above resolves
        // cudnn_workspace_mib through eff_ (a [GPU-<uuid>] override), and
        // this grant is the ONLY figure cuDNN ever sees — handing every
        // card the fleet default let a lowered card's plan exceed its
        // reservation by the override and a raised card strand the
        // difference. Same uuid match as the wiring loop.
        {
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t ci = 0; ci < gpus.card_count(); ++ci) {
                const auto& card = gpus.card(static_cast<int>(ci));
                if (card.lane_indices().empty()) continue;
                const foxburrow::GpuConfig* gcfg = nullptr;
                for (const auto& c : ini.gpus)
                    if (c.uuid == card.uuid()) { gcfg = &c; break; }
                const int ws_mib = gcfg
                    ? foxburrow::eff_cudnn_workspace_mib(*gcfg, ini.defaults)
                    : ini.defaults.cudnn_workspace_mib;
                fb::FbCudaAllocator::instance().set_workspace_grant(
                    card.cuda_index(),
                    static_cast<std::size_t>(std::max(1, ws_mib)) << 20);
                if (ws_mib != ini.defaults.cudnn_workspace_mib)
                    spdlog::info("[fb-alloc] cuDNN workspace grant on cuda:{} = {} MiB "
                                 "(per-card override)", card.cuda_index(), ws_mib);
            }
        }

        // cacheInfo pins cuDNN only. cuBLAS and cuBLASLt take their workspace
        // from a SEPARATE pair of setters, read by getNewWorkspace() /
        // getNewCUDABlasLtWorkspace() immediately before they allocate. Leave
        // these unpinned and GEMM kernel choice still moves with whatever else
        // is on the card -- which showed up as the same prompt+seed rendering
        // bit-differently while a peer lane ran an H3 job. Both levers have to
        // be constant for a render to be reproducible.
        {
            // A CONSTANT is what reproducibility needs, not a LARGE one. cuBLAS
            // and cuBLASLt were pinned to cudnn_workspace_mib (256 MiB) each,
            // and every lane thread holds both for the process lifetime: 2 GiB
            // on a four-lane video card. PyTorch's own default is 32 MiB, and
            // that is what LLM-scale GEMMs run on everywhere else. Pinning to
            // fb::kBlasWorkspaceBytes keeps kernel choice constant across jobs
            // and peers (the reproducibility argument, intact) while the carve
            // sizes the ws band from the same constant -- which is what lets the
            // lane heaps stay 512 MiB: with 128 MiB heaps every SDXL transient
            // overflowed into the event-gated middle and each miss blocked in
            // cudaEventSynchronize (measured: 4-lane 5090 at 25% util, 12 s
            // denoises against prod's 3-5 s). cuDNN keeps cudnn_workspace_mib.
            const auto ws = fb::kBlasWorkspaceBytes;
            at::cuda::setChosenWorkspaceSize(ws);
            at::cuda::setCUDABlasLtWorkspaceSize(ws);
            spdlog::info("[fb-alloc] workspace grants pinned: cuDNN = {} MiB, "
                         "cuBLAS/cuBLASLt = {} MiB each (constant, not live occupancy)",
                         std::max(1, ini.defaults.cudnn_workspace_mib), ws >> 20);
        }

        fb::FbCudaAllocator::set_serve_weights(ini.defaults.fb_arena_weights);
        fb::FbCudaAllocator::set_use_slots(ini.defaults.fb_arena_slots);
        // P6 steps d + D18, UNCONDITIONAL since the demolition: the map
        // serves from the shadow Ledger and the Tracer's per-op accounting
        // mutexes are retired (fb_map_source / fb_tracer deleted with the
        // branches they gated).
        fb::Tracer::instance().set_enabled(false);

        // Keep slot tenancy and ledger residency ONE fact.
        //
        // A slot refill physically overwrites its previous tenant, but the
        // ledger owns residency and never saw an eviction -- so without this it
        // keeps reporting the displaced checkpoint as resident, skips its next
        // load, and runs the job on whatever now occupies those bytes. That is
        // a fully black render, and it is byte-identical every time, so an md5
        // check passes it.
        //
        // A function pointer rather than a std::function so cuda_arena.cpp stays
        // free of foxburrow and libtorch types. This whole bridge disappears
        // when the ledger does: then the slot IS residency.
        // Everything resident and unpinned, so the allocator can evict by NEED
        // rather than by which loader happened to give a component a slot.
        // Policy pins (a config-pinned tagger) are excluded because nothing
        // releases them; a stage pin is excluded because a live forward is
        // reading those bytes right now. Nothing else is protected -- not the
        // family, not the engine, not which cache is holding it.
        fb::set_evictable_lister([](int device,
                                    std::vector<std::pair<std::string, std::size_t>>& out) {
            if (!foxburrow::Gpus::initialised()) return;
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t i = 0; i < gpus.card_count(); ++i) {
                auto& card = gpus.card(static_cast<int>(i));
                if (card.cuda_index() != device) continue;
                for (const auto& e : card.residency_snapshot()) {
                    if (e.pinned || e.policy_pinned) continue;
                    // Ownership checks in the retirement hook protect handoffs
                    // and active users. Recent use is a retention preference.
                    // TENANT, not label. retire_tenant matches on the tenant,
                    // and a label is not unique -- an SDXL checkpoint's three
                    // components share one. Passing the label matched nothing
                    // and every band-backed component stayed resident: reclaim
                    // only ever freed SDXL's slots, which is precisely the
                    // blindness this hook exists to remove.
                    if (e.tenant.empty()) continue;
                    // PRICE THE RINGS TOO. Evicting a component drops its
                    // module, which destroys its BlockPrefetcher, which hands
                    // back every ring it claimed -- so what this eviction is
                    // WORTH is the residency bytes plus that span, and the
                    // rings are the larger half for a streamed DiT (measured:
                    // 3,744 MiB across four rings on an 11.8 GiB card).
                    //
                    // Reported as one number because reclaim sorts victims by
                    // it and stops once the target is met. Under-reporting made
                    // it take several components when one would have done.
                    std::size_t bytes = e.bytes;
                    if (auto* a = card.arena())
                        bytes += a->ring_bytes_for_tenant(e.tenant);
                    out.emplace_back(e.tenant, bytes);
                }
                return;
            }
        });
        // Vacate-fence stream source: every lane stream on the device, so a
        // vacated slot's granules stay unharvestable until the kernels those
        // streams had enqueued at vacate time have retired (the slot-span
        // unmap-under-kernels context-death class). Duplicates are fine —
        // the arena dedupes; an unsplit card's lanes all report the default
        // stream.
        fb::set_lane_stream_lister([](int device,
                                      std::vector<cudaStream_t>& out) -> bool {
            if (!foxburrow::Gpus::initialised()) return true;
            auto& gpus = foxburrow::Gpus::instance();
            try {
                for (std::size_t i = 0; i < gpus.lane_count(); ++i) {
                    auto& lane = gpus.lane(static_cast<int>(i));
                    if (lane.card().cuda_index() != device) continue;
                    out.push_back(lane.stream().stream());
                }
                // (and the card's tagger lane, which runs on a stream of its own)
                if (auto* tagger = gpus.tagger_lane(device)) out.push_back(tagger->stream().stream());
            } catch (...) {
                return false;   // (host memory: the fence degraded, never partial)
            }
            // (E53: and the card's fill streams, which write slots: a fill abandoned mid-copy is fenced too)
            return foxburrow::PinnedStagingRing::instance().fill_streams(device, out);
        });
        // (E53) the committing lane's fill stream (the lane whose stream is current), for commit_fill to order a
        // slot's prior users onto -- one per lane, so the ring keeps no stream per stray handle; a stream no lane
        // owns (an external or graph stream) gets none: its commit is refused (the band path)
        fb::set_fill_stream_of([](int device, cudaStream_t* lane) -> cudaStream_t {
            *lane = at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream();
            if (!foxburrow::Gpus::initialised()) return nullptr;
            auto& gpus = foxburrow::Gpus::instance();
            bool owned = false;
            for (std::size_t i = 0; i < gpus.lane_count() && !owned; ++i) {
                auto& each = gpus.lane(static_cast<int>(i));
                owned = each.card().cuda_index() == device && each.stream().stream() == *lane;
            }
            if (auto* tagger = gpus.tagger_lane(device); !owned && tagger) owned = tagger->stream().stream() == *lane;
            return owned ? foxburrow::PinnedStagingRing::instance().fill_stream(device, *lane) : nullptr;
        });
        fb::set_arena_verify(ini.defaults.arena_verify);
        // The NaN birthplace trace. Off by default: it is a reproducer's tool,
        // not something to charge real traffic for. See config.hpp.
        foxburrow::fp8::set_nan_trace(ini.defaults.fp8_nan_trace,
                                      ini.defaults.fp8_nan_trace_amax);
        if (ini.defaults.fp8_nan_trace)
            spdlog::warn("[fp8-trace] fp8_nan_trace is ON — every promoted linear "
                         "pays whole-tensor reductions for the NaN birthplace trace{}",
                         ini.defaults.fp8_nan_trace_amax
                             ? " (plus per-layer output amax)" : "");
        if (ini.defaults.arena_verify)
            spdlog::warn("[fb-arena] arena_verify is ON but currently a NO-OP: "
                         "the band overlap verify died with the bands and the "
                         "VMM ledger cross-check that replaces it has not been "
                         "written yet (audit finding, WORKING_PLAN log). Do "
                         "not rely on it during the soak.");
        fb::set_slot_evict_hook([](int device, const std::string& tenant) -> bool {
            if (!foxburrow::Gpus::initialised()) return false;
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t i = 0; i < gpus.card_count(); ++i) {
                auto& card = gpus.card(static_cast<int>(i));
                if (card.cuda_index() != device) continue;
                // DECLINED and ABSENT are NOT the same thing (root-cause D3).
                // Declined = a live module still points into the bytes; the
                // caller must not touch them. Absent = nothing in the process
                // has any record of them — no tenancy, no unload hook,
                // nothing forwarding — and vetoing that case made an orphaned
                // slot unreclaimable by EVERY rung (plan_reclaim exists
                // precisely to find these; this hook was killing its answer)
                // for the life of the process.
                switch (card.release_tenant_row(tenant)) {
                case foxburrow::Gpu::RowRelease::gone:
                    spdlog::debug("[fb-slot] dev={} retired residency row for "
                                  "displaced tenant {}", device, tenant);
                    return true;
                case foxburrow::Gpu::RowRelease::absent:
                    // ORPHANED SLOT. Nothing holds these bytes; let the caller
                    // reclaim. The slot's own pin count and fresh_unpinned()
                    // guards still apply inside plan_reclaim and evict_tenant
                    // — this does not bypass them. Fix 3 should make this
                    // line NEVER fire; if it does, Fix 3 has a hole and this
                    // names it.
                    spdlog::warn("[fb-slot] dev={} ORPHAN slot tenant '{}' has "
                                 "no residency row — reclaiming",
                                 device, tenant);
                    return true;
                case foxburrow::Gpu::RowRelease::declined:
                    return false;
                }
                return false;
            }
            return false;
        });
        const auto outcomes = fb::FbCudaAllocator::carve_all(req, devs);
        bool carve_failed = false;
        for (const auto& oc : outcomes) {
            if (!oc.ok) {
                // NOT a benign fallback (round-6 audit). An uncarved card has
                // no arena: Gpu::available_bytes() answers SIZE_MAX ("unknown,
                // do not gate"), has_residency() is false so the structural
                // feasibility check is skipped, and the load metric reads it
                // as EMPTY — placement PREFERS the broken card and admits
                // without bound on it, an OOM storm beside healthy siblings.
                // The same condition when configured (fb_allocator=off) is a
                // refused boot above; a runtime carve failure gets the same
                // answer.
                spdlog::error("[fb-carve] device {} FAILED: {} — an uncarved "
                              "card cannot be placed on (admission would be "
                              "unbounded); refusing to start",
                              oc.device, oc.detail);
                carve_failed = true;
            }
        }
        if (carve_failed) {
            // Same teardown as the lint-failure exit: probes are already
            // running and publish into `bus`, an automatic in this scope.
            if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
            foxburrow::CpuMeter::instance().stop();
            return 2;
        }
        // Slot authority reverted to the slot table's own state with the
        // shadow ledger's deletion (WORKING_PLAN 2.11.b): pins land on the
        // slots via residency's pin_tenant propagation, occupancy is
        // occupied(), generation is the slot's own counter. derive-ab had
        // measured the two views identical before the shadow ever took the
        // seat, so this is a return, not a change.

    }

    // Preallocate the per-GPU pinned staging rings — each on its GPU's NUMA
    // node — now that Gpus are initialised (nodes known) and before the
    // SchedulerDriver starts the GpuRunners. These fixed buffers are the only
    // pinned host memory in the process; the hot H2D path indexes them
    // lock-free. (The pinned-tagger warm now runs AFTER this block — see
    // warm_pinned_models below — so its load uses the rings too. The
    // diffusion checkpoints that the node-affinity scheduler actually
    // routes are loaded later on the node-bound GpuRunner threads.)
    {
        // Index by PHYSICAL cuda_index, not by logical-lane position: ring_for() is
        // called with real CUDA device indices, and with GPU-split there are more
        // lanes than devices — sizing by lane count made preallocate CUDAGuard a
        // non-existent ordinal (uncaught c10::Error -> std::terminate at startup) and
        // mis-keyed every later ring lookup. Slots for absent devices stay -1 (skipped);
        // split siblings share their card's single ring.
        std::vector<int> device_nodes;
        const auto ngpu = foxburrow::Gpus::instance().card_count();
        for (std::size_t i = 0; i < ngpu; ++i) {
            auto& g = foxburrow::Gpus::instance().card(static_cast<int>(i));
            if (g.lane_indices().empty()) continue;
            const int ci = g.cuda_index();
            if (ci < 0) continue;
            if (static_cast<std::size_t>(ci) >= device_nodes.size())
                device_nodes.resize(static_cast<std::size_t>(ci) + 1, -1);
            // Clamp to >=0: a present device must never look like the -1 "absent"
            // sentinel (cpu_numa_node() returns -1 when sysfs is unreadable, which
            // would otherwise silently skip a real card's ring). 0 = "the only node".
            device_nodes[static_cast<std::size_t>(ci)] = std::max(0, g.cpu_numa_node());
        }
        // The LLM card is no Gpu of the scheduler's, but its KV pages move to
        // and from RAM through a ring of its own (the CPU KV tier, LLM_DESIGN
        // §6A.3: that card has no other traffic). Two buffers (a quarter of
        // an image card's ring's pinned RAM): its copies are a page (640 KiB
        // of bf16, 320 of fp8, [llm] kv_dtype) at a time, a write-back's and a
        // restore's, from one free list (two
        // restores may hold both; a copy waits for a buffer, never fails).
        std::vector<std::size_t> device_buffers;
        if (llm_card) {
            const auto ci = static_cast<std::size_t>(llm_card->cuda_index);
            if (ci >= device_nodes.size()) device_nodes.resize(ci + 1, -1);
            device_nodes[ci] = std::max(0, foxburrow::Gpu::read_numa_node(llm_card->cuda_index));
            device_buffers.assign(device_nodes.size(), 0);
            device_buffers[ci] = 2;
        }
        foxburrow::PinnedStagingRing::instance().preallocate(device_nodes, device_buffers);
    }

    // THE TAGGING CARDS. A card whose GPU section pins a tagger runs that
    // tagger as an entity of its own (Gpu, "THE CARD'S TAGGER"): marked here,
    // given its tagger lane before the runners are built, and seated below
    // once the cards' budgets are sealed.
    for (const auto& [device, model] : dispatcher.pinned_taggers()) {
        auto& card = foxburrow::Gpus::instance().card(device);
        if (card.lane_indices().empty()) continue;
        card.mark_tagger(model);
        (void)foxburrow::Gpus::instance().add_tagger_lane(device);
    }

    // Prepare the pinned/preload upscaler and background-remover sources NOW,
    // after the carve and the staging rings, before anything can submit work.
    dispatcher.warm_pinned_models();

    // THE CARDS' PROCESS CONSTANTS (E35): made once a card here, before any stage, each in a named weight slot of
    // its card -- never a stage's work, never a block of a stage's pool held for the process (the ConvRot
    // rotation was made by the first stage that dequantised an embedding: moss_text_encode's undeclared 0.25 MiB).
    // Each slot is POLICY-pinned for the process (a configured residency nothing releases: every reclaim, refill
    // and eviction refuses a pinned slot, and the admission ceiling counts it immovable) -- its safety never rests
    // on the fresh-fill guard. With slots off ([defaults] fb_arena_slots = false) the constant is a durable band
    // block instead, which nothing evicts (said). A card that runs stages without its constant where it belongs
    // fails the boot, by the carve failure's own teardown.
    std::string constants_failed;
    for (auto* card : foxburrow::Gpus::instance().all()) {
        if (card->lane_indices().empty()) continue;
        const int dev = card->cuda_index();
        auto* arena = fb::FbCudaAllocator::instance().arena(dev);
        if (!arena || !arena->carved()) {
            constants_failed = "cuda:" + std::to_string(dev) + " runs stages on no carved arena";
            break;
        }
        try {
            c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
            const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(dev));
            const std::string tenant =
                std::string(fb::kCardConstantTenantPrefix) + "int8cr-hadamard:cuda" + std::to_string(dev);
            const bool slotted = fb::FbCudaAllocator::use_slots();
            // (made on the card's first lane's stream, as every slot fill is made on a lane's (E53: a fill commits
            //  only from a lane's stream, its copies on that lane's fill stream), then that stream synchronised: every
            //  lane of the card reads the constant from the first stage on)
            auto& first_lane = foxburrow::Gpus::instance().lane(card->lane_indices().front());
            const c10::cuda::CUDAStreamGuard on_lane(first_lane.stream());
            {
                const fb::LifetimeScope weights(fb::Lifetime::Weights);
                const fb::WeightTenantScope named(tenant);
                const auto bytes =
                    static_cast<std::size_t>(foxburrow::int8cr::kGroupSize * foxburrow::int8cr::kGroupSize) *
                    sizeof(float);
                const auto fill = foxburrow::begin_weight_fill(device, foxburrow::weight_fill_key(tenant),
                                                               foxburrow::aligned_device_tensor_bytes(bytes));
                if (slotted && fill.a == nullptr)
                    throw std::runtime_error("the weight slot of '" + tenant + "' could not be opened");
                foxburrow::int8cr::make_card_constants(device);
            }
            first_lane.stream().synchronize();
            if (!slotted) {
                spdlog::info("cuda:{} '{}': weight slots are off (fb_arena_slots = false): a durable band block",
                             dev, tenant);
                continue;
            }
            // (the slot holds the constant itself -- named at begin_fill, so a name alone proves nothing, and a bump
            //  only that something was placed: the cached matrix's storage lies inside the slot's span -- and is
            //  pinned for the process)
            const auto at = reinterpret_cast<std::uintptr_t>(
                foxburrow::int8cr::hadamard_regular(foxburrow::int8cr::kGroupSize, device, torch::kFloat32)
                    .data_ptr());
            bool held = false;
            for (const auto& slot : arena->slot_inventory())
                if (slot.tenant == tenant && at >= slot.base && at < slot.base + slot.capacity) held = true;
            if (!held) throw std::runtime_error("'" + tenant + "' is not in its weight slot");
            if (arena->pin_tenant(tenant, /*policy=*/true) == 0)
                throw std::runtime_error("'" + tenant + "' could not be pinned");
        } catch (const std::exception& e) {
            constants_failed = "cuda:" + std::to_string(dev) + ": " + e.what();
            break;
        } catch (...) {
            constants_failed = "cuda:" + std::to_string(dev) + ": a non-standard exception";
            break;
        }
    }
    if (!constants_failed.empty()) {
        spdlog::critical("the cards' process constants could not be made ({}): refusing to start", constants_failed);
        if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
        foxburrow::CpuMeter::instance().stop();
        return 2;
    }

    // §D/§18 tuning manifest: validate the cross-knob ordering lints at startup so
    // a jointly-invalid operator config (e.g. k_soft >= k_hard, keeper_top_n >
    // prewarm_top_n) is caught here, not as a silent perf cliff at runtime.
    if (auto bad = foxburrow::tuning_manifest().lint()) {
        spdlog::error("[tuning] manifest lint FAILED: {} — refusing to start", *bad);
        // Stop any registered probes before their event bus is destroyed.
        // publish into `bus`, an automatic in this scope.
        if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
        foxburrow::CpuMeter::instance().stop();
        return EXIT_FAILURE;
    }
    spdlog::info("[tuning] manifest lints OK (keeper_top_n={} prewarm_top_n={} "
                 "k_soft={:.0f}ms k_hard={:.0f}ms fused_max={})",
                 foxburrow::tuning_manifest().keeper_top_n.get(),
                 foxburrow::tuning_manifest().prewarm_top_n.get(),
                 foxburrow::tuning_manifest().k_soft_ms.get(),
                 foxburrow::tuning_manifest().k_hard_ms.get(),
                 foxburrow::tuning_manifest().max_fused_width.get());

    // Fail here, loudly, rather than as capacity drift later: a family missing
    // its defining stage cannot have its lanes counted, and one missing a keep
    // estimate makes every residency decision about it blind. Both are silent
    // at runtime — the symptom is jobs that never get placed.
    foxburrow::FamilyRegistry::instance().validate();

    // (ModelCache::init moved ABOVE the Dispatcher — see there. It used to run
    //  here, ~300 lines after the constructor that eager-loads through it.)
    // Pools exist now: hook the checkpoint-eviction -> pipeline-drop path that
    // the dispatcher could not wire in its own constructor.
    dispatcher.wire_pool_eviction();

    foxburrow::register_all_stage_decomposers();
    foxburrow::DemandTracker::instance().attach(bus);

    foxburrow::WorkQueue::instance().attach(bus);
    // Residency events (ModelLoaded / ModelEvicted) still publish; the object
    // that raises them is the arena's slot table rather than a ledger.
    foxburrow::set_residency_event_bus(&bus);

    // THE RESIDENCY POLICY BLOCK IS GONE, and with it eleven INI knobs.
    //
    // Every one of them tuned a subsystem that no longer exists:
    // defrag_fragmentation_threshold / frag_enabled / frag_min_inactive_mib /
    // frag_min_teardown_interval_s drove the teardown escalation;
    // vram_emptycache_min_reclaim_mib gated a pool reclaim that has nothing to
    // reclaim; vram_prefetch_reserve_mib held back headroom for a prefetch that
    // now allocates from a band; and vram_admission_reject / _defer /
    // _max_defers / _mode configured the admission ladder.
    //
    // They are not carried forward as fields, because a knob that silently does
    // nothing is worse than one that is gone: the operator who sets it believes
    // it took effect. The config parser names each as retired (config.cpp).
    // Scheduler deny_ops enforcement (auto-route + pin): the per-card gpu_allows_op.
    foxburrow::install_gpu_op_allowed([&dispatcher](int idx, const foxburrow::StageOp& op) -> bool {
        // FAIL CLOSED. gpu_config throws out_of_range for an index outside the
        // worker set, and returning true there means "allow every op on a card
        // we cannot identify" — the opposite of what a deny gate is for, and
        // silent. A gate that cannot evaluate must refuse, and say so once.
        try { return foxburrow::gpu_allows_op(dispatcher.gpu_config(idx), op); }
        catch (const std::exception& e) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true))
                spdlog::error("op gate: cannot resolve GPU config for lane {} ({}) — "
                              "denying '{}' and every later unresolvable op. This means "
                              "a lane index escaped the worker set; placement is not "
                              "trustworthy until it is fixed.", idx, e.what(), foxburrow::op_tag(op));
            return false;
        }
    });
    foxburrow::install_gpu_model_allowed([&dispatcher](int lane, const std::string& model) {
        try { return foxburrow::gpu_allows_model(dispatcher.gpu_config(lane), model); }
        catch (...) { return false; }
    });
    foxburrow::install_gpu_placement_preference([&dispatcher](
        int lane, const foxburrow::StageOp& op, const foxburrow::ModelRef& model) {
        return foxburrow::gpu_placement_preference(dispatcher.gpu_config(lane), op,
            std::string(foxburrow::family_to_string(model.family)), model.label);
    });
    foxburrow::set_dispatcher_for_generate(&dispatcher);
    // Shared StageBus for stage handoffs (uses the existing
    // foxburrow::StageBus type from include/foxburrow/stage.hpp).
    foxburrow::StageBus stage_bus;
    foxburrow::WorkQueue::instance().attach_stage_bus(stage_bus);
    // SDXL per-job base context (CPU latents + hires host RGB) is freed by
    // FinalizeStage on success; subscribe the terminal failure/cancel paths
    // so OOM / error / cancel free it too (else one context leaks per failed
    // SDXL job). release() no-ops for non-SDXL / already-freed ids.
    bus.subscribe<foxburrow::JobFailed>([](const foxburrow::JobFailed& ev) {
        foxburrow::sdxl_release_base_context(ev.attempt_id);
    });
    bus.subscribe<foxburrow::JobCancelled>([](const foxburrow::JobCancelled& ev) {
        foxburrow::sdxl_release_base_context(ev.attempt_id);
    });
    // Wire StageBus to the event bus so cross-GPU handoffs publish
    // TransferDone (events.hpp).
    foxburrow::set_stage_bus_event_bus(&bus);
    foxburrow::set_bake_backend(foxburrow::parse_bake_backend(ini.scheduler.bake_backend));
    foxburrow::PlanStructureScope::set_trace_directory(ini.scheduler.plan_trace_dir);
    foxburrow::stage_run_trace_directory = ini.scheduler.plan_trace_dir;   // (E23's run trace, beside the plan's)
    {
        // (::backtrace's first call loads its unwinder (libgcc_s, under the loader's lock): made here, never under the
        //  arena's lock -- the run trace's caller lines, 9.6 (c10'), and every undeclared off-program peak's, E35)
        std::array<void*, 4> frames{};
        (void)::backtrace(frames.data(), static_cast<int>(frames.size()));
    }
    spdlog::info("[lora] bake backend: {}", foxburrow::bake_backend() == foxburrow::BakeBackend::Gpu
        ? "GPU (rows merged on an admitted card, baked master kept in host RAM)"
        : "CPU (host bake on the cpu_bake lane)");
    foxburrow::SchedulerDriver driver(
        bus, stage_bus,
        std::chrono::seconds(ini.scheduler.metadata_ttl_seconds),
        std::chrono::seconds(ini.scheduler.job_stall_deadline_seconds),
        ini.scheduler.cpu_bake_slots,
        ini.scheduler.cpu_load_slots);
    // NVENC limits per card: sessions are opened at each video's size when
    // needed, not here (video_encoder.hpp), and charged to the card's arena
    // while open. A card's session count is also how many jobs may be in their
    // encode on it at once: every encode runs under a hold that earmarks one of
    // the card's sessions before its memory is claimed (Gpu::reserve_encode),
    // and the earmark refuses beyond the count.
    if (foxburrow::nvenc_available()) {
        std::vector<std::pair<int, int>> encoder_cards;
        std::size_t encoder_lanes = 0;
        for (auto* card : foxburrow::Gpus::instance().all()) {
            int count = 0;
            for (const int lane : card->lane_indices())
                if (foxburrow::gpu_op_allowed(lane, {foxburrow::ModelFamily::MinimaxH3,
                                                     foxburrow::StageStep::EncodeVideo}) ||
                    foxburrow::gpu_op_allowed(lane, {foxburrow::ModelFamily::LTX, foxburrow::StageStep::EncodeVideo}))
                    ++count;
            const int video_limit =
                card->max_parallel_for(foxburrow::ParallelKey::group_of(foxburrow::ParallelGroup::Video));
            if (video_limit >= 0) count = std::min(count, video_limit);
            if (count) encoder_cards.emplace_back(card->cuda_index(), count);
            encoder_lanes += count;
        }
        if (encoder_lanes > static_cast<std::size_t>(ini.defaults.nvenc_max_sessions))
            throw std::runtime_error("[defaults] nvenc_max_sessions is smaller than the configured physical-card video concurrency");
        for (const auto& [device, count] : encoder_cards)
            foxburrow::initialize_video_encoder_pool(device,
                ini.defaults.nvenc_max_width, ini.defaults.nvenc_max_height, count);
    }
    // Runner construction waits for every execution thread's library handles
    // and workspace allocations. This is the final boot measurement, before
    // driver.start() and before the network listener accepts any work.
    fb::FbCudaAllocator::instance().emptyStockCache();
    for (auto* card : foxburrow::Gpus::instance().all()) {
        if (card->lane_indices().empty()) continue;
        const int dev = card->cuda_index();
        auto* arena = fb::FbCudaAllocator::instance().arena(dev);
        if (!arena || !arena->carved()) continue;
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        // Initialize cuDNN sub-libraries before measuring their native storage.
        // These supported entry points preload library dependencies; later
        // runtime-compiled engines still need their own preparation/accounting.
        C10_CUDA_CHECK(cudaSetDevice(dev));
        const auto initialize_cudnn = [dev](cudnnStatus_t status, const char* name) {
            if (status != CUDNN_STATUS_SUCCESS)
                throw std::runtime_error(std::string("cuda:") + std::to_string(dev) +
                    " cuDNN boot initialization " + name + ": " + cudnnGetErrorString(status));
        };
        initialize_cudnn(cudnnCnnVersionCheck(), "cnn");
        initialize_cudnn(cudnnOpsVersionCheck(), "ops");
        initialize_cudnn(cudnnGraphVersionCheck(), "graph");
        // Kernels load when a stage first launches them (lazy native code:
        // native_kernel_residency.hpp); only the planning handle is made here.
        foxburrow::initialize_planning_blaslt(dev);
        if (!ini.server.kernel_profile_path.empty()) {
            // Force the profiler's preallocated context buffers to materialize
            // before the seal even when ordinary model/library prewarming is off.
            auto probe = torch::ones({256}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA, dev));
            (void)probe.sum().item<float>();
        }
    }
    // Initialize actual DMA and completion-event state for every retained host
    // buffer before any card's physical budget is measured.
    foxburrow::PinnedStagingRing::instance().initialize_transfers();
    // Native libraries and transfer setup can initialize process-wide
    // state. Finish them on every card before measuring any context, so later
    // boot preparation cannot consume an already-sealed budget.
    for (auto* card : foxburrow::Gpus::instance().all()) {
        if (card->lane_indices().empty()) continue;
        const int dev = card->cuda_index();
        auto* arena = fb::FbCudaAllocator::instance().arena(dev);
        if (!arena || !arena->carved()) continue;
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
        std::size_t free_bytes = 0, total_bytes = 0;
        C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const auto physical = arena->space_stats();
        const auto owned = foxburrow::checked_resource_add(physical.physical, physical.external);
        // Preserve the configured driver fence in addition to the native
        // footprint already present at this exact boot measurement. The carve
        // applied this fence against total memory, but a larger measured CUDA
        // context made the later `free + owned` seal the tighter ceiling and
        // accidentally refunded the entire fence. That let VMM consume the
        // last physical MiB, after which lazy cuBLAS/cuDNN plans and driver
        // function materialization failed despite successful stage admission.
        const auto driver_fence = std::max<std::size_t>(
            static_cast<std::size_t>(std::max(0, ini.defaults.fb_arena_reserve_mib)) << 20,
            fb::kDriverFenceFloor);
        const auto measured = free_bytes + owned;
        const auto capacity = measured > driver_fence
            ? std::min(total_bytes, measured - driver_fence)
            : std::size_t{0};
        arena->seal_boot_budget(capacity);
        foxburrow::seal_native_code_baseline(dev);
        card->raise_ctx_overhead(total_bytes - capacity);
        spdlog::info("[boot-memory] cuda:{} owned={} MiB total-excluded={} MiB driver-fence={} MiB budget={} MiB",
                     dev, owned >> 20, (total_bytes - capacity) >> 20, driver_fence >> 20,
                     arena->space_stats().budget >> 20);
    }
    foxburrow::report_native_module_inventory();
    for (auto* card : foxburrow::Gpus::instance().all())
        if (!card->lane_indices().empty()) {
            card->start_nvml_probe();
            card->start_pulse(ini.defaults.gpu_hang_seconds);
        }
    foxburrow::set_use_predicted_free_ms(ini.scheduler.use_predicted_free_ms);   // §S.3.1 (default off)
    // §U.7 SLA force budgets → urgency broker (no premium > 2 min, no free > 5 min by default).
    foxburrow::broker_instance().set_urgency_budgets(ini.scheduler.urgency_premium_budget_ms,
                                                     ini.scheduler.urgency_free_budget_ms);
    // Point TrafficStats' in_flight/queue_depth columns at the WorkQueue's live
    // job map. Its incremental counters were never wired (on_submit/on_assigned/
    // on_cancelled have no callers), so those fields read a permanent 0 on
    // /capacity, /status and every status_update.
    foxburrow::install_live_occupancy_provider([] {
        std::array<std::pair<std::size_t, std::size_t>, foxburrow::kTrafficKindCount> out{};
        const auto live = foxburrow::WorkQueue::instance().live_kind_counts();
        auto put = [&](foxburrow::JobKind k, std::size_t idx) {
            if (auto it = live.find(k); it != live.end())
                out[idx] = {it->second.queued, it->second.in_flight};
        };
        // Index order must match TrafficKind (traffic_stats.hpp).
        put(foxburrow::JobKind::Generate, 0);
        put(foxburrow::JobKind::Upscale,  1);
        put(foxburrow::JobKind::Tag,      2);
        put(foxburrow::JobKind::Bgremove, 3);
        put(foxburrow::JobKind::Embed,    4);
        return out;
    });
    // Request-validation ceiling = the LARGEST max_output_edge any enabled card
    // allows. Anything bigger cannot be produced anywhere on this burrow, so it
    // is rejected at submit; the per-card value gates placement (Scheduler skips
    // a card whose configured edge is smaller than the stage's product). Until
    // this, nothing read the key at all and every request was checked against a
    // hardcoded 8192.
    //
    {
        int widest = 0, widest_in = 0;
        for (const auto& g : ini.gpus) {
            if (!g.enabled) continue;
            widest = std::max(widest, foxburrow::eff_max_output_edge(g, ini.defaults));
            widest_in = std::max(widest_in, foxburrow::eff_max_input_edge(g, ini.defaults));
        }
        if (widest == 0)    widest    = ini.defaults.max_output_edge;   // no enabled cards
        if (widest_in == 0) widest_in = ini.defaults.max_input_edge;
        foxburrow::set_max_output_edge_limit(widest);
        // `max_input_edge` had the same shape of bug as max_output_edge did:
        // documented, parsed from [defaults] and every per-GPU section, with an
        // eff_* resolver — and NO reader anywhere, so decoded uploads had no
        // dimension ceiling at all. Enforced in decode_image_bytes, the single
        // boundary every uploaded image crosses.
        foxburrow::set_max_input_edge_limit(widest_in);
        spdlog::info("http: request input-edge ceiling set to {} px (largest "
                     "max_input_edge across enabled cards)", widest_in);
    }
    // THE TAGGERS ARE LOADED NOW: after every card's budget is sealed (their
    // standing reservations are claims against the sealed budget), after the
    // input-edge ceiling is known (a seat is sized for the largest input),
    // and before the scheduler places anything or a listener accepts work.
    driver.seat_taggers();
    driver.start();
    foxburrow::set_scheduler_driver_instance(&driver);   // §S.6.2 expose pool demand to credit builder
    // (and none once this scope ends, before the driver is destroyed: the server's stop() has
    // already cleared it on the normal path; this covers the paths that never reach it)
    struct ForgetDriver {
        ~ForgetDriver() { foxburrow::set_scheduler_driver_instance(nullptr); }
    } forget_driver;
    spdlog::info("WorkQueue + SchedulerDriver wired");
    // Escalation ladder (verifiable at startup): force budgets (stage evicts to run locally) + the stall
    // watchdog (absolute force-fail ceiling). Logged so the applied INI values are confirmable at a glance.
    spdlog::info("[escalation] force budgets: premium={}ms free={}ms | stall-deadline={}s",
                 ini.scheduler.urgency_premium_budget_ms, ini.scheduler.urgency_free_budget_ms,
                 ini.scheduler.job_stall_deadline_seconds);

    // Real hot-reload handler — POST /admin/reload_config invokes this.
    // Re-reads the INI from the original path and applies runtime-safe
    // knobs: PinnedHostCache caps + mirror threshold, scheduler scoring
    // weights. Returns the list of applied keys so the HTTP response
    // can echo them; publishes ConfigReloaded with the same list.
    {
        const std::string ini_path = config_path;
        foxburrow::register_reload_handler([ini_path, &driver, &dispatcher]() {
            (void)driver;
            std::vector<std::string> applied;
            try {
                auto new_ini = foxburrow::load_config_from_ini(ini_path);
                // The four fragmentation knobs that used to be re-applied here
                // are gone with the subsystem they tuned. Nothing about the
                // arena is runtime-tunable by design: its geometry is fixed at
                // carve, and a mid-flight change to a frontier would move
                // addresses that live tensors are already using.
                // The claim-time host-cache gate IS runtime-safe: one atomic
                // read per claim, so an operator can flip the cold policy on a
                // live burrow without a restart.
                if (new_ini.scheduler.cold_claim_refuse != dispatcher.cold_claim_refuse()) {
                    dispatcher.set_cold_policy(new_ini.scheduler.cold_claim_refuse);
                    applied.push_back("scheduler.cold_claim_refuse");
                    spdlog::info("[scheduler] cold_claim_refuse={} (reloaded)",
                                 new_ini.scheduler.cold_claim_refuse);
                }
                // The loader gate's permit count IS runtime-safe: set_permits takes the
                // gate's own mutex and wakes waiters when the cap grows; a shrink only
                // stops NEW acquires until in-flight loads drain. It matters live because
                // a single-permit host never runs a map prefetch or a hint read (a
                // forecast never takes the last permit), so raising it is how the bot's
                // cache map reaches such a host without a restart and its cold storm.
                // The welcome.features advert (hint/cold_model need >= 2) is re-read at
                // the bot's next connect, not here.
                if (new_ini.caches.max_parallel_loads != foxburrow::model_loader_gate().permits()) {
                    foxburrow::model_loader_gate().set_permits(new_ini.caches.max_parallel_loads);
                    applied.push_back("caches.max_parallel_loads");
                    spdlog::info("model loader gate: max {} concurrent disk loads (reloaded)",
                                 foxburrow::model_loader_gate().permits());
                }
                // Placement policy is consulted under each worker's gpu_mu,
                // while family/group limits live on the physical card under
                // its stage-claim mutex. Replace both from one validated INI
                // snapshot so bans, preferences and video:1 take effect
                // together and the next status frame advertises the same law.
                dispatcher.reload_gpu_policy(new_ini);
                applied.push_back("gpu.policy");
                applied.push_back("gpu.max_parallel");
                // (what was learned of which video DiTs never fit which card
                // was learned under the old policy)
                foxburrow::forget_dit_fits();
                spdlog::info("config reload from '{}': {} key(s) applied",
                             ini_path, applied.size());
            } catch (const std::exception& e) {
                // RETHROW. Swallowing this to a warning made
                // POST /admin/reload_config answer {"status":"ok"} for a config
                // that failed to parse — the operator's only signal that their
                // edit was rejected was a line in a log they were not reading.
                spdlog::warn("config reload failed: {}", e.what());
                throw;
            }
            return applied;
        });
    }

    // THE END-OF-MAIN TEARDOWN, shared by the normal return and the
    // HTTP-server-failed exit below (round-6 audit): driver.start() has
    // already run, so a failed bind must unwind everything the normal path
    // does or static destruction runs over live threads.
    bool native_exit_safe = true;
    const auto teardown = [&]() {
        const auto native_phase = [](const char* phase, const char* boundary, int device = -1) noexcept {
            try {
                const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                spdlog::info("[native-teardown] phase={} boundary={} cuda={} wall_us={}",
                             phase, boundary, device, wall_us);
            } catch (...) {}
        };
        foxburrow::register_reload_handler({});
        // (after the server's threads have stopped: a status frame reads the
        // LLM engine with no lock, safe only while it lives)
        foxburrow::LlmService::stop();
        driver.stop();
        // Background fp8 weight-cache writes outlive the stage that started
        // them -- 3.2 GB takes a second or two -- and driver.stop() only
        // drains the stages, not their grandchildren. Without this, main()
        // can return and run static destruction over spdlog and the cache's
        // own function-local statics while a writer thread is still using
        // both.
        foxburrow::fp8w::cache().drain();
        foxburrow::moss_bake_cache().drain();
        // The Gpus collection is a function-local STATIC holding raw pointers
        // to the EventBus, and its per-card NVML/recovery probe threads
        // publish into it on a 5 s tick. Static destruction runs long after
        // this scope, and every static created after Gpus is torn down first
        // — so without this the probes would keep publishing into a
        // destroyed bus for the whole of that. Joined here, with the other
        // bus detaches.
        native_phase("probes", "begin");
        if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().stop_probes();
        native_phase("probes", "end");
        // The event reaper dereferences Gpus / the arena / spdlog every
        // 250 ms; a detached copy kept doing so through static destruction.
        // Stop and join it HERE, before the objects it reads go away (the
        // guard's destructor would otherwise do it at scope exit, later).
        g_reaper_stop.store(true, std::memory_order_relaxed);
        if (event_reaper_guard.t.joinable()) event_reaper_guard.t.join();
        external_cleanup_tasks.join();
        quiesce_tasks.join();
        // (the seat records' prepared taggers, freed now while CUDA lives and before the deferred releases settle)
        if (foxburrow::Gpus::initialised()) foxburrow::Gpus::instance().release_tagger_records();
        native_phase("graph-retirement", "begin");
        foxburrow::CudaGraphSession::settle_retirement();
        native_phase("graph-retirement", "end");
        // A runner can defer its encoder return after the reaper's last poll.
        // All producers and capture owners have joined now; drain the final
        // healthy-device ownership queue before host sources are retired.
        for (int device = 0; device < fb::kMaxDevices; ++device) {
            auto* arena = fb::FbCudaAllocator::instance().arena(device);
            if (arena && !arena->failed_completion()) {
                native_phase("deferred-releases", "begin", device);
                arena->settle_deferred_releases();
                native_phase("deferred-releases", "end", device);
            }
        }
        native_phase("nvenc-pool", "begin");
        native_exit_safe = foxburrow::shutdown_video_encoder_pool();
        native_phase("nvenc-pool", "end");
        foxburrow::finish_native_kernel_profile();
        foxburrow::CpuMeter::instance().stop();
        foxburrow::DemandTracker::instance().detach();
        foxburrow::set_residency_event_bus(nullptr);
        foxburrow::set_stage_bus_event_bus(nullptr);
        foxburrow::WorkQueue::instance().detach_stage_bus();
        foxburrow::WorkQueue::instance().detach();
    };

    // A bad [server] address or a port held by a LIVE process throws out of
    // the constructor (std::runtime_error / boost::system_error); uncaught
    // that was a FATAL terminate report and exit 134 for a config problem.
    // The LLM card loads in the background; its routes answer "loading" until then.
    if (llm_card) {
        if (llm_card->api_key.empty()) {
            spdlog::warn("llm: [llm] api_key is empty, so '{}' is NOT served (the /api/v1/llm routes need a key)",
                         llm_card->name);
            llm_card.reset();
        } else {
            foxburrow::LlmService::start(*llm_card);
        }
    }
    std::optional<foxburrow::HttpServer> server_opt;
    try {
        server_opt.emplace(dispatcher, bus,
                           static_cast<uint16_t>(port), io_threads,
                           ini.server.api_token,
                           ini.server.address,
                           llm_card ? llm_card->slots : 0);
    } catch (const std::exception& e) {
        spdlog::error("HTTP server failed to start on {}:{}: {}",
                      ini.server.address, port, e.what());
        teardown();
        if (!native_exit_safe) {
            spdlog::error("shutdown retains quarantined native resources; skipping library exit handlers");
            spdlog::shutdown();
            std::_Exit(2);
        }
        return 2;
    }
    foxburrow::HttpServer& server = *server_opt;
    if (ini.server.api_token.empty()) {
        spdlog::warn("foxburrow is running UNAUTHENTICATED — set [server] api_token = "
                     "<secret> in foxburrow.ini to require Bearer / ?apikey= on /api/v1");
    } else {
        spdlog::info("API authentication enabled (token configured)");
    }

    std::jthread shutdown_watcher([&](std::stop_token stop) { shutdown_signals.watch(server, stop); });
        // Test hook AFTER runner/server initialization: fake the
        // D52 dying-device signal on one card so the poison→offline
        // announcement (and later the quiesce sequence) can be demonstrated
        // without killing real hardware. The reaper picks the counter up
        // within 250 ms and drives go_offline exactly as it would for a
        // genuine deferred-free event error.
        if (const int pd = ini.defaults.fb_simulate_poison_device; pd >= 0) {
            if (auto* a = fb::FbCudaAllocator::instance().arena(pd)) {
                a->debug_poison(1u << 20);
                spdlog::warn("[debug] fb_simulate_poison_device={}: injected "
                             "1 MiB fake quarantine — this card WILL go "
                             "offline; test configs only", pd);
            } else {
                spdlog::warn("[debug] fb_simulate_poison_device={}: no carved "
                             "arena on that device, nothing injected", pd);
            }
        }
    server.run();
    // (the pulses end here, before anything is torn down: a card busy
    // unwinding is not a card that has stopped answering)
    if (foxburrow::Gpus::initialised())
        for (auto* card : foxburrow::Gpus::instance().all()) card->stop_pulse();
    // (the picture ceilings' background thread reads the cards and the
    // dispatcher's tokenizer: ended before either goes)
    foxburrow::stop_pixel_ceilings();
    teardown();   // Keep the recovery watchdog alive while CUDA owners unwind.
    shutdown_watcher.request_stop();
    shutdown_watcher.join();
    spdlog::info("shutdown complete");
    if (foxburrow::GpuRecovery::requested()) {
        spdlog::error("[gpu-recovery] teardown complete; exiting 75 for fresh GPU contexts");
        spdlog::shutdown();
        std::_Exit(foxburrow::GpuRecovery::exit_status);
    }
    if (!native_exit_safe) {
        spdlog::error("shutdown retains quarantined native resources; skipping library exit handlers");
        spdlog::shutdown();
        std::_Exit(2);
    }
    // A pulse action stuck on a card that has stopped answering still holds
    // its card object: the exit handlers would destroy it under that thread.
    if (foxburrow::Gpus::initialised()) {
        for (const auto* card : foxburrow::Gpus::instance().all()) {
            if (!card->pulse_acting()) continue;
            spdlog::error("shutdown: cuda:{} never answered its being taken offline; skipping library exit handlers",
                          card->cuda_index());
            spdlog::shutdown();
            std::_Exit(2);
        }
    }
    return 0;
}
