#include "foxburrow/residency.hpp"
#include "foxburrow/gpu_runner.hpp"

#include "foxburrow/progress.hpp"   // ThreadStageHooks: per-stage progress + cancel

#include "foxburrow/runtime_tuning.hpp"   // INI test_fault_inject (was FOXBURROW_TEST_INJECT)
#include "foxburrow/numa.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/stage_bus.hpp"      // set/clear_stage_load_context (loading <component> events)
#include "foxburrow/work_queue.hpp"
#include "foxburrow/events.hpp"       // classify_error / ErrorClass::GpuFault (#66 hardware-fault offline)
#include "foxburrow/shared_module_guard.hpp"   // poison_device at the offline gate
#include "foxburrow/gpus.hpp"              // lane->ordinal mapping (audit F3)
#include "foxburrow/torch.hpp"             // R2 terminal: torch_card
#include "foxburrow/torch_ledger.hpp"      // R2 terminal: progress-stamped grants
#include "foxburrow/video_preemption.hpp"  // a video stage that OOM'd takes the card
#include "foxburrow/model_family.hpp"      // family_is_video
#include "foxburrow/planner_shadow.hpp"    // planner_note_stage_watermark

#include "foxburrow/fp8_quant.hpp"         // quantize_dynamic: warm the per-thread scratch

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>         // getCurrentCUDABlas{,Lt}Handle: aliasing check

#include <c10/cuda/CUDACachingAllocator.h>
#include "foxburrow/crash_context.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/model_family.hpp"
#include "foxburrow/stage_profiler.hpp"
#include <torch/torch.h>

#include <fstream>   // /proc snapshot in the host_capacity (bad_alloc) handler
#include <sstream>

#ifdef FOX_DEBUG
#include <cstdlib>   // FOX_DEBUG opt-in fault-injection harness (getenv/atoi)
#include <atomic>
#endif

namespace foxburrow {

namespace {

// is_expendable_peer / clear_card_for_video (VIDEO PREEMPTION steps 2-4) are
// DELETED: the card-state machine means a video stage never OOMs against
// image peers — there are none on its card. The genuinely wedged case is the
// R2 torch terminal (TorchLedger-guarded), and DRAINING's stall backstop
// lives in SchedulerDriver::reconcile_video_states.

}  // namespace

GpuRunner::GpuRunner(Lane& lane, foxburrow::StageBus& bus)
    // LAST-RESORT NET on the thread entry. loop() guards the work it executes,
    // but it also runs CUDA outside that guard (the fragmentation sample at the
    // job boundary) and calls throwing CUDA from inside its own OOM handler —
    // and a throw from a catch block is NOT caught by a sibling catch. Anything
    // that escapes loop() would otherwise escape the thread entry, which is an
    // unconditional std::terminate for the whole daemon: nine GPUs' worth of
    // in-flight work destroyed by one card's transient fault.
    //
    // Log it, take the card offline, and let the rest of the fleet carry on. A
    // dead runner is recoverable; a dead process is not.
    : lane_(lane), bus_(bus), thread_([this] {
          try {
              loop();
          } catch (const foxburrow::CancelledSignal&) {
              shutdown();   // close inbox admission before announcing the dead runner
              // Ordinary cancellation is absorbed per work item in loop(). An
              // escaped cancellation ends this runner, so its card must stop
              // advertising execution capacity even though it is not poisoned.
              spdlog::error("[gpu-{}] runner: cancel escaped to the thread entry; runner unavailable", lane_.index());
              try { lane_.card().go_offline("runner thread exited after escaped cancellation"); } catch (...) {}
          } catch (const std::exception& e) {
              shutdown();
              spdlog::critical("[gpu-{}] runner thread died with an unhandled "
                               "exception (card going offline, daemon survives): {}",
                               lane_.index(), e.what());
              try { lane_.card().go_offline("runner thread died"); } catch (...) {}
          } catch (...) {
              shutdown();
              spdlog::critical("[gpu-{}] runner thread died with a non-std exception "
                               "(card going offline, daemon survives)", lane_.index());
              try { lane_.card().go_offline("runner thread died"); } catch (...) {}
          }
          stop_.store(true, std::memory_order_release);
      }) {}

GpuRunner::~GpuRunner() {
    shutdown();
    if (thread_.joinable()) thread_.join();
}

bool GpuRunner::try_push(Work w) noexcept {
    try {
        std::lock_guard lk(mu_);
        if (stop_.load(std::memory_order_acquire)) return false;
        inbox_.push_back(std::move(w));
        // Assignment itself cannot precede the allocating operation. If it
        // fails, erase exactly the newly appended item before releasing mu_.
        bool assigned = false;
        try {
            assigned = std::visit([](const auto& item) {
                if (!item) return false;
                using Item = typename std::decay_t<decltype(item)>::element_type;
                if constexpr (std::is_same_v<Item, Job>)
                    return item->set_state(JobState::Assigned);
                else
                    return item->set_state(StageState::Assigned);
            }, inbox_.back());
        } catch (...) {
            inbox_.pop_back();
            return false;
        }
        if (!assigned) {
            inbox_.pop_back();
            return false;
        }
        // bump_pending(+1) MUST happen INSIDE the lock, before the item becomes poppable. If it
        // ran after the unlock, the runner could pop the item and run bump_pending(-1) while the
        // counter is still 0 — and bump_pending clamps decrements at 0 (pending_work_ is unsigned),
        // so that -1 is SILENTLY DROPPED and the later +1 sticks forever: phantom pending_work_=1
        // with an empty inbox and busy=false, which makes one-task-per-GPU defer ALL placement
        // ("all capable GPUs have queued work") until a restart re-zeroes it. Atomic enqueue+inc.
        lane_.bump_pending(+1);
    } catch (...) {
        return false;
    }
    cv_.notify_one();
    return true;
}

void GpuRunner::shutdown() {
    {
        std::lock_guard lk(mu_);
        stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

std::size_t GpuRunner::inbox_depth() const {
    std::lock_guard lk(mu_);
    return inbox_.size();
}

void GpuRunner::loop() {
    // Pin this runner to its GPU's NUMA node for life. One runner == one GPU,
    // and ALL of this GPU's host-side load work runs on this thread: the
    // SafetensorsFile resident malloc+pread, the post-math dtype conversion,
    // and the pinned-staging memcpy. Binding here means every one of those
    // first-touches on the GPU's local node (Linux first-touch policy) — the
    // model's host cache homes on this node and the H2D staging stays
    // node-local — with no per-allocation binding anywhere downstream. We
    // never unbind: the runner serves this one GPU until shutdown.
    const int node = lane_.card().cpu_numa_node();
    if (node >= 0 && numa::bind_thread_to_node(node)) {
        spdlog::info("[gpu-{}] runner thread bound to NUMA node {}",
                     lane_.index(), node);
    }

    // WARM cuBLAS FOR THIS THREAD+STREAM, SERIALLY, BEFORE ANY WORK.
    //
    // getCurrentCUDABlasHandle() takes a THREAD-LOCAL handle, then looks the
    // (handle, stream) pair up in a PROCESS-GLOBAL std::map of workspaces and
    // INSERTS on a miss — with no lock. One runner thread per device made that
    // safe by construction. GPU-split did not: two runner threads share a device
    // and each brings its own handle, so the first GEMM on each lane races the
    // other inserting into the same map. Concurrent std::map insertion is
    // undefined behaviour, and the benign-looking outcome is two streams handed
    // the SAME workspace pointer — two lanes' GEMMs scribbling on one scratch
    // buffer.
    //
    // Measured, and this is what sent me here: repeating step 0 of the DiT with
    // identical inputs and bit-identical weights returns a DIFFERENT tensor when
    // a peer lane is running (maxabsdiff 4.9 and 13.3) and a bit-exact one when
    // solo (0.0). The forward itself is pure — every tensor in it is local,
    // build_rope caches nothing, the module has no writable buffers — so the
    // divergence has to come from state underneath it.
    //
    // Doing one tiny matmul per (thread, stream) under a process-wide lock makes
    // every entry this runner will ever need exist before any lane is running
    // work. After that the map is only ever read, and concurrent reads of a
    // std::map are safe. The default stream is warmed too: not every op inside a
    // stage honours the lane's stream guard.
    {
        static std::mutex blas_warm_mu;
        std::lock_guard<std::mutex> lk(blas_warm_mu);
        const int dev = lane_.card().cuda_index();
        try {
            c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(dev));
            // NAME the warm-up's allocations: these were the map's
            // "unknown [bootstrap]" (one cuBLAS workspace per lane thread ×
            // stream). Nothing in VRAM goes unnamed.
            fb::AllocOwnerScope _own(std::string("cublas_workspace lane ") +
                                     std::to_string(lane_.index()));
            // ROUTE THEM TO THE WORKSPACE BAND. cuBLAS and cuBLASLt each keep the
            // workspace they allocate here for the life of the (handle, stream) --
            // 2 x workspace_grant per lane, 2 GiB across a video card's four
            // lanes. This warm-up runs before any stage, outside every scope, so
            // those allocations carried no lifetime and fell through the ladder
            // into the MIDDLE: measured as a persistent 2.02 GiB block at the top
            // of the activation space, which is exactly what left H3's medium
            // transients too little room and spilled them into the big class's
            // region as pins. The carve sizes the ws band for every lane's pair;
            // this scope is what makes the allocations land there.
            fb::LifetimeScope _lt(fb::Lifetime::Workspace);
            auto opts = torch::TensorOptions()
                            .dtype(torch::kBFloat16)
                            .device(torch::Device(torch::kCUDA, dev));
            auto a = torch::ones({16, 16}, opts);
            for (int pass = 0; pass < 2; ++pass) {
                // pass 0: this lane's stream. pass 1: the device default stream.
                std::optional<c10::cuda::CUDAStreamGuard> sg;
                if (pass == 0) sg.emplace(lane_.stream());
                auto c = a.matmul(a);
                c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev));
                torch::cuda::synchronize(dev);
            }
            spdlog::info("[gpu-{}] cuBLAS workspace warmed for this thread "
                         "(lane stream + default stream)", lane_.index());
            // WARM THE fp8 DYNAMIC-QUANTISE SCRATCH TOO, for exactly the reason
            // the cuBLAS map above is warmed here.
            //
            // quantize_dynamic keeps a thread_local scratch -- gmax, inv, and a
            // 16-slot ring of scale buffers -- lazily built on its first call.
            // That is 18 allocations in a tight loop, and left alone they fire
            // on this lane's FIRST forward, unserialized, alongside every other
            // lane doing the same. Step 0 of the first forward is precisely
            // where the residual fp8 multilane NaN lives, so concentrating an
            // allocation burst there works against the thing it was meant to
            // fix. Under this lock it happens once, before any lane runs work.
            //
            // Its own try: a card without the e4m3 conversion path should log
            // that and carry on, not read as a cuBLAS failure.
            try {
                c10::cuda::CUDAStreamGuard sg(lane_.stream());
                auto warm = torch::ones({8}, opts);
                (void)foxburrow::fp8::quantize_dynamic(warm);
                torch::cuda::synchronize(dev);
                spdlog::info("[gpu-{}] fp8 dynamic-quantise scratch warmed "
                             "(gmax + inv + {}-slot scale ring)",
                             lane_.index(), 16);
            } catch (const std::exception& e) {
                spdlog::warn("[gpu-{}] fp8 quantise warm-up failed: {}",
                             lane_.index(), e.what());
            }

            // HANDLE ALIASING: the half of the cuBLAS question that was only
            // ever eyeballed.
            //
            // The workspace hypothesis above was settled by a probe that
            // compared workspace POINTERS across lanes automatically. That same
            // probe also logged the two HANDLES, but nothing ever compared them
            // -- a human was expected to read two log lines from two lanes and
            // notice. The probe has since been deleted, and the residual fp8
            // multilane NaN is still open, so the question is answered here
            // instead of left to a future investigator to re-instrument.
            //
            // If two lanes on ONE device are handed the same cuBLAS or cuBLASLt
            // handle, one lane reconfiguring it (stream, math mode, workspace)
            // while the other is mid-call is a host-side race that reads exactly
            // like the NaN being chased. Permanent, always on, and costs one map
            // insert per lane at startup -- not per GEMM.
            {
                static std::mutex h_mu;
                static std::map<std::pair<int, const void*>, std::uint32_t> h_seen;
                const void* blh = static_cast<const void*>(at::cuda::getCurrentCUDABlasHandle());
                const void* lth = static_cast<const void*>(at::cuda::getCurrentCUDABlasLtHandle());
                std::lock_guard<std::mutex> hk(h_mu);
                for (const auto& [k, owner] : {std::pair{std::pair{dev, blh}, "cuBLAS"},
                                               std::pair{std::pair{dev, lth}, "cuBLASLt"}}) {
                    const auto me = static_cast<std::uint32_t>(lane_.index());
                    auto [it, fresh] = h_seen.emplace(k, me);
                    if (!fresh && it->second != me) {
                        spdlog::error("[gpu-{}] {} HANDLE ALIASED with lane {} on "
                                      "device {} (handle {}). Two lanes sharing one "
                                      "handle can reconfigure it under each other "
                                      "mid-call — this is a host-side race and a "
                                      "candidate for the fp8 multilane NaN.",
                                      lane_.index(), owner, it->second, dev, k.second);
                    }
                }
            }
        } catch (const std::exception& e) {
            spdlog::warn("[gpu-{}] cuBLAS warm-up failed: {}", lane_.index(), e.what());
        }
    }

    while (true) {
        Work w;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [this] {
                return !inbox_.empty()
                    || stop_.load(std::memory_order_acquire);
            });
            if (inbox_.empty()
                && stop_.load(std::memory_order_acquire)) return;
            w = std::move(inbox_.front());
            inbox_.pop_front();
            // Symmetric to push(): decrement INSIDE the lock, right after the pop. The matching
            // +1 was applied under this same lock before the item became poppable, so the counter
            // is guaranteed >= 1 here — the clamp-at-0 in bump_pending can never mask this -1.
            lane_.bump_pending(-1);
        }
        lane_.set_busy();
        foxburrow::StageCtx stage_ctx_storage;   // R2: outlives the block below
        // Record the checkpoint this unit of work is on so the status frame can
        // expose "GPU is loading model M" (active_model + not-yet-resident) to
        // the bot's cold-load scheduler. Cleared in finally below.
        {
            std::string m, op;
            std::string load_job_id, load_stage_id;
            std::uint64_t load_attempt_id = 0;
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                m = (*jp)->primary_model().label;
                load_job_id = (*jp)->id();
                load_attempt_id = (*jp)->attempt_id();
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                m = (*sp)->model_ref().label;
                op = std::string((*sp)->op_tag());   // §S.3.1 predicted_free_ms key
                load_stage_id = (*sp)->id();
                load_job_id   = (*sp)->job_id();
                if (auto owner = WorkQueue::instance().get_job_for_stage(load_stage_id))
                    load_attempt_id = owner->attempt_id();
            }
            lane_.set_active_model(m);
            lane_.set_current_op(std::move(op));
            // Tag any model loads this stage triggers (checkpoint disk read / component H2D) with the
            // active job, so they surface as "loading <component>" job_events. Cleared in the finally.
            set_stage_load_context(load_job_id, load_stage_id, lane_.index(), load_attempt_id);
            // R2: publish this stage's identity + attempt stamps so
            // reserve_stage_run's structural-refusal terminal can request a
            // progress-guarded torch. Cleared with the load context below.
            if (auto* scp = std::get_if<std::shared_ptr<Stage>>(&w);
                scp && *scp) {
                stage_ctx_storage = foxburrow::StageCtx{
                    (*scp)->job_id(), (*scp)->id(),
                    std::string((*scp)->op_tag()), scp->get()};
                foxburrow::set_current_stage_ctx(&stage_ctx_storage);
            }
            // Default this stage's model label to its gen model (checkpoint / z-image / flux2
            // model). get_vae sets the separate VAE-KIND-scoped override (set_stage_vae_model),
            // applied by stage_compute_model_or only to VAE-kind compute rows — never to this
            // general slot, which get_vae's old set_stage_model call contaminated (job 31956731).
            set_stage_model(m);
        }
        // Inference-only — every Job/Stage runs without autograd. Z-Image
        // and Flux2 paths added NoGradGuard internally; SDXL did not, and
        // the missing guard turned tile=96 batch=4 SDXL VAE decodes
        // (predicted peak 2.8 GiB) into 14+ GiB autograd-graph blowups
        // that OOM'd 16 GiB cards. Guarding at the runner means every
        // family + every helper (ESRGAN, bgremove, tagging, ...) inherits
        // no-grad mode without each call site having to remember.
        torch::NoGradGuard no_grad;

        // Fire the start transition exactly once (NOT inside the retryable
        // body below — re-firing on_*_started would double-count in WorkQueue).
        if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
            // #6: a bot cancel can flip this job to Cancelled (under WorkQueue mu_) between placement and
            // this run-start. Do NOT overwrite Cancelled->Running — that loses the cancel (on_job_complete
            // would then observe Running, not Cancelled, and publish a spurious JobDone). If it already
            // went Cancelled, leave the terminal state intact and skip the start transition; on_job_complete
            // already guards Done behind a non-Cancelled check, so the (now-moot) result is not published.
            // Honour set_state's RETURN, exactly as the Stage branch below does.
            // The old `state() != Cancelled` pre-test only caught one of the
            // three terminals: an already-FAILED job (GpuOffline, or a peer
            // stage's failure cascading) passed the test, set_state then refused
            // the transition anyway — and on_job_started still ran, publishing
            // JobAssigned AFTER JobFailed and permanently re-adding a g_job_gpus
            // entry that the terminal had just removed. Testing the return
            // covers every terminal and cannot drift from set_state's own rule.
            if ((*jp)->set_state(JobState::Running)) {
                WorkQueue::instance().on_job_started(**jp, lane_.index());
            } else {
                spdlog::info("[gpu-{}] job {} went terminal before run-start "
                             "— skipping", lane_.index(), (*jp)->id());
                // ACTUALLY skip it -- the Stage branch below does, this one
                // logged "skipping" and then ran the terminal job anyway.
                // Same teardown as the loop tail so the card is not left Busy.
                lane_.clear_active_model();
                clear_stage_load_context();
                foxburrow::set_current_stage_ctx(nullptr);
                lane_.set_ready();
                continue;
            }
        } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
            // Same hazard as the Job branch above: a cancel or a stall-reap can
            // make this stage terminal between placement and run-start. Honour
            // the refusal — running it anyway would execute moot work and
            // publish outputs for a job nobody is waiting on, and would leave
            // WorkQueue counting a start that never legitimately happened.
            if (!(*sp)->set_state(StageState::Running)) {
                spdlog::info("[gpu-{}] stage {} went terminal before run-start "
                             "— skipping", lane_.index(), (*sp)->id());
                // Run the SAME teardown as the loop tail before short-circuiting:
                // set_busy() and the context fields were already applied above,
                // and set_ready() is the loop's last line, so a bare `continue`
                // would leave this card Busy forever and strand it.
                lane_.clear_active_model();
                clear_stage_load_context();
        foxburrow::set_current_stage_ctx(nullptr);
                lane_.set_ready();
                continue;
            }
            WorkQueue::instance().on_stage_started((*sp)->id(), lane_.index());
        }

        // Black box for the crash handlers. If the daemon dies during this stage,
        // the terminate/signal handler prints exactly which GPU was running which
        // op on which model for which job — enough to replay it. Lock-free, fixed
        // buffer, cleared on the way out below.
        if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
            foxburrow::crash::note(lane_.index(), "job",
                                   (*jp)->primary_model().label.c_str(), (*jp)->id().c_str());
        } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
            foxburrow::crash::note(lane_.index(), (*sp)->op_tag().c_str(),
                                   (*sp)->model_ref().label.c_str(), (*sp)->job_id().c_str());
        }

        // The actual run + completion. Retryable: a stage is functional
        // (inputs → outputs), so on an OOM we can free the card and run it
        // again from scratch.
        auto run_and_finish = [&]() {
#ifdef FOX_DEBUG
            // ===== TEST INJECTION (FOX_DEBUG) — opt-in one-shot fault injector =====
            // FOXBURROW_TEST_INJECT: 1=sticky-context fault, 2=hardware fault, 3=stage failure, 4=OOM.
            // Fires on the FIRST stage/job after start (exchange→0), then clears. Compiled out unless the
            // build defines FOX_DEBUG (cmake -DFOX_DEBUG=ON). Proves the round-3 fault paths at runtime
            // (B3 sticky-local-offline, E#66 hardware-offline+probe, B2 re-decompose, OOM backstop).
            {
                static std::atomic<int> g_inject{ runtime_tuning().test_fault_inject };
                if (int inj = g_inject.exchange(0)) {
                    if (inj == 1) throw std::runtime_error("CUDA error: an illegal memory access was encountered [TEST]");
                    if (inj == 2) throw std::runtime_error("CUDA error: device-lost [TEST]");
                    if (inj == 3) throw std::runtime_error("simulated stage failure [TEST]");
                    if (inj == 4) throw std::runtime_error("CUDA out of memory [TEST]");
                }
            }
            // ===== END TEST INJECTION =====
#endif
            // GPU-split: pin this lane's work to its own CUDA stream so concurrent
            // lanes on the same physical card overlap on the hardware. When not split
            // this is the physical device's DEFAULT stream — identical scheduling to
            // pre-split. CUDAStreamGuard also sets the current device to the physical
            // card (cuda_index) for the duration of the work.
            c10::cuda::CUDAStreamGuard fox_stream_guard(lane_.stream());
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                auto& job = **jp;
                // Non-sharable scratch names its job in the memory map.
                fb::AllocOwnerScope _fb_owner(std::string("job ") + job.id());
                Gpu::Occupancy _occupancy(lane_.card(), job.id());
                job.run(lane_);
                WorkQueue::instance().on_job_complete(
                    job, JobResult{job.result()});
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                auto& stage = **sp;
                const std::int64_t t0_wall = foxburrow::now_utc_ms();
                const auto t0 = std::chrono::steady_clock::now();
                // Load baseline PER INVOCATION: the thread-local load total
                // is reset once per work item, but run_and_finish is
                // re-invoked in place on the OOM-retry paths — the audit
                // caught load_ms accumulating across attempts until it
                // exceeded the attempt's own wall. The delta from here is
                // this attempt's load and nothing else's.
                const std::int64_t load_ms0 = foxburrow::stage_load_total_ms();
                const std::int64_t vram_wait_ms0 = foxburrow::stage_vram_wait_ms();
                const std::int64_t alloc_ms0 = foxburrow::stage_alloc_ms();

                // ---- one-task-per-GPU audit ----------------------------------
                // Placement rejects a card that is Busy or has pending_work, but
                // that is checked ~200ms before occupancy is taken, so two stages
                // can be placed onto the same "idle" card in the same instant.
                // The loser is not queued -- it RUNS, and its kernels serialise
                // behind the winner's on the hardware. Measured on prod: a
                // TEXT_ENCODE billed 13.0s on a card simultaneously running
                // another model's UNet load + denoise, of which ~12.5s was purely
                // waiting for the other job's kernels.
                //
                // Counted here because it is the only place that knows a stage is
                // actually executing. `overlap` is billed out of pure compute
                // below: contention is real latency but it is not this stage's
                // work, and charging it here is what makes two identical jobs
                // report 12.9s and 27.4s.
                // Occupancy is a property of the CARD, not of this runner.
                //
                // This used to count a private GpuRunner member. loop() pops one
                // Work item at a time and calls run_and_finish synchronously on
                // the single runner thread, so that counter was always exactly 1
                // — the CONTENTION warn could never fire and overlap_ms was
                // always 0, meaning the wait_ms subtraction below never removed
                // any contention from billed compute. Worse, the two situations
                // that genuinely overlap on one card are precisely the ones a
                // per-runner counter cannot see: split lanes each own their own
                // GpuRunner, and the WS tagger runs off the asio pool entirely
                // outside GpuRunner. Both register against the card's ledger,
                // which is what inflight_stages() reads.
                //
                // Sampled BEFORE this stage takes its own reservation, so it
                // counts other holders rather than itself.
                Gpu& occupancy_card = lane_.card();
                const int others_before = occupancy_card.inflight_stages();
                // Card-wide contention CLOCK, not a wall-span stamp. The old
                // code stamped a start time here and, if any other reservation
                // existed at EITHER sample point, billed the entire stage span
                // as contention — so a 50 ms pinned tagger arriving at the end
                // of a 13 s stage subtracted all 13 s, clamped compute to 0 and
                // emitted a zero-duration queue_stages row. The delta of this
                // counter is the time two or more reservations were ACTUALLY
                // live together, which is what "not this stage's work" means.
                const std::int64_t contended_ms0 = occupancy_card.contended_ms();
                // Only a violation on a card that promised one task at a time.
                //
                // The message predates GPU-split, when a second live reservation
                // meant something had escaped the one-task-per-GPU rule. With
                // parallel_stages > 1 the card is DECLARED to run several stages
                // at once, so co-residency is the configuration working, not a
                // fault — and warning per stage buried the real warnings under
                // noise on every multi-lane box.
                //
                // The contention CLOCK below is unaffected: overlap is still
                // measured and still billed out of this stage's compute, because
                // sharing the hardware costs latency whether or not it was asked
                // for. Only the per-stage warn is conditional.
                if (others_before > 0 && lane_.split_count() <= 1) {
                    spdlog::warn("[gpu-{}] CONTENTION: stage {} (job {}) started while {} other "
                                 "stage(s) already running on this card — one-task-per-GPU violated; "
                                 "both will serialise on the hardware",
                                 lane_.index(), stage.op_tag(), stage.job_id(), others_before);
                }

                // INSTALL THE PER-STAGE THREAD HOOKS for the duration of run().
                //
                // These were declared in progress.hpp from the start but NEVER
                // installed anywhere, so report_step() forwarded to a null hook
                // on every engine -- which is why per-step progress never moved --
                // and nothing existed for a running stage to poll for cancel.
                //
                // The cancel hook reads the stage's own state, which is what
                // WorkQueue::cancel() sets, so `Stage::set_state(Cancelled)`
                // becomes a real stop rather than bookkeeping.
                foxburrow::ThreadStageHooks _hooks(
                    [&stage](int step, int total) {
                        if (total > 0)
                            stage.set_progress(100.0 * static_cast<double>(step)
                                                     / static_cast<double>(total));
                    },
                    [](c10::Device, foxburrow::PipelineStage) { },
                    [&stage] {
                        const auto s = stage.state();
                        // Failed too: a torch/preempt fails the JOB, which marks
                        // its stages Failed (work_queue.cpp on_job_failed) — the
                        // pins this stage holds are exactly the memory the kill
                        // promised, so it stops at the next boundary like a
                        // user cancel.
                        return s == StageState::Cancelled
                            || s == StageState::Failed;
                    });

                // Refuse to start work already cancelled between claim and here.
                foxburrow::throw_if_cancelled();

                // Announce the stage to the profiler BEFORE the trace bracket
                // opens: Tracer::stage_end closes the bracket with the measured
                // numbers, and the journal row marries them to this metadata.
                {
                    foxburrow::StageProfileMeta pm;
                    pm.stage  = stage.op_tag();
                    pm.model  = stage.model_ref().label;
                    pm.family = std::string(
                        foxburrow::family_to_string(stage.model_ref().family));
                    pm.pixels = stage.footprint_pixels();
                    pm.edge   = stage.footprint_edge();
                    foxburrow::StageProfiler::instance().begin_stage(
                        lane_.card().device().index(),
                        static_cast<std::uint32_t>(lane_.split_slot()),
                        std::move(pm));
                }

                // Allocator trace bracket. `split_slot` -- not `index` -- is the
                // band identity: index is the logical lane across the fleet,
                // while a transient band is per concurrent-stage-slot ON THIS
                // CARD. RAII so a throwing stage (OOM, cancel) still closes the
                // bracket and still reports what it left live.
                struct TraceBracket {
                    int dev;
                    std::uint32_t lane;
                    // Carried so the watermark can be ATTRIBUTED. A peak with
                    // no family is only a number; the gate needs to know whose
                    // working set it measured.
                    std::string family;
                    std::size_t pixels;
                    TraceBracket(int d, std::uint32_t l, const std::string& tag,
                                 std::string fam, std::size_t px)
                        : dev(d), lane(l), family(std::move(fam)), pixels(px) {
                        fb::set_lane(l);
                        // NEW STAGE => the transient band was reset, so every
                        // device tensor cached across calls is now pointing at
                        // bytes the arena may have given to someone else. See
                        // fb::stage_epoch.
                        fb::bump_stage_epoch();
                        // Start this stage's weight attribution empty. Same
                        // thread as the pins it will collect and the read in
                        // the destructor -- see stage_attrib_reset.
                        foxburrow::stage_attrib_reset();
                        // Record what this lane is running, so a NaN on ANOTHER
                        // lane can name it. See fb::set_lane_activity.
                        fb::set_lane_activity(d, l, tag);
                        fb::Tracer::instance().stage_begin(d, l, tag);
                    }
                    ~TraceBracket() { try {
                        // The stage watermark comes from the ARENA's own
                        // lane-transient accounting now (transients only —
                        // the shadow's lane watermark counted whole-model
                        // weight loads against the loading lane, which is
                        // the documented ws-profile contamination). Peak
                        // resets at drain_lane, i.e. the same boundary.
                        std::pair<std::size_t, std::size_t> wm{0, 0};
                        if (auto* a =
                                fb::FbCudaAllocator::instance().arena(dev))
                            wm = a->lane_watermark(lane);
                        const auto slive = wm.first;
                        const auto speak = wm.second;
                        foxburrow::StageProfiler::instance().stash_carve_peak(
                            dev, lane, speak);
                        // THE MEASURED WORKING SET. Both figures are the
                        // lane's LOGICAL transient counters (frees count the
                        // moment they are issued, not when they settle), so
                        // `speak - slive` is the concurrent workspace this
                        // stage actually needed — not its allocation
                        // turnover under settle latency, which is what the
                        // physical counters measure and what inflated the
                        // sdxl ws p95 to 16.5 GiB and refused every
                        // second distinct model per card. Fed to the planner
                        // rather than through the journal: the journal is
                        // disabled when [dirs] profiles is unset, and a gate
                        // that silently reverts to a hardcoded constant when
                        // logging is off is exactly the failure mode being
                        // removed here.
                        foxburrow::planner_note_stage_watermark(
                            dev, family.c_str(), nullptr, pixels, slive, speak,
                            foxburrow::stage_attrib_bytes());
                        fb::set_lane_activity(dev, lane, "idle");
                        fb::Tracer::instance().stage_end(dev, lane);
                        // Info, not debug: the A/B evidence must land in the
                        // default log the soak reads, or step c's gate can
                        // never accumulate. One short line per stage — the
                        // fb-trace line above is already per-stage.
                        spdlog::info("[shadow-peak] dev={} lane={} "
                                     "live={}MiB peak={}MiB",
                                     dev, lane, slive >> 20, speak >> 20);
                        // SYNCHRONISE BEFORE RECLAIMING. The drain below decides
                        // what is dead from CPU-side liveness -- refcounts --
                        // and a refcount says nothing about whether the GPU has
                        // finished with the bytes. A stage's kernels are still
                        // in flight when its last C++ handle goes out of scope,
                        // so reclaiming here handed live-on-device memory to the
                        // next stage, which wrote its own activations over work
                        // that had not landed yet.
                        //
                        // Z-Image is where it showed: the DiT sample logs a
                        // healthy x_final (std 0.80, no NaN), the block stack is
                        // clean across 288 probes, the arena never hands out
                        // overlapping spans -- and the very next stage reads that
                        // same latent as all-NaN. It is a Heisenbug by nature:
                        // adding a probe that calls .item<>() between the two
                        // stages inserts a sync and the frame comes out correct.
                        //
                        // One sync per stage boundary, ON THE LANE'S OWN STREAM
                        // -- which is what this comment always said and what the
                        // code did NOT do.
                        //
                        // torch::cuda::synchronize(dev) waits for EVERY stream on
                        // the card. At one lane per device that is the same
                        // thing. At four it means a stage cannot finish until
                        // every OTHER lane's in-flight work finishes too, and
                        // the tail sets the pace for all of them.
                        //
                        // MEASURED in production: sdxl_denoise_base "done in
                        // 119051ms" on a card where that stage's own work is
                        // ~2700ms, sitting behind a 186-second LTX dit_sample on
                        // another lane. Users saw 7-12s of GPU time bill out as
                        // minutes of wall clock, on a burrow that was not
                        // overloaded -- it was serialised by its own barrier.
                        //
                        // The invariant here is narrow and it is per-lane: THIS
                        // lane's kernels must have landed before the drain below
                        // resets THIS lane's transient band. Other lanes own
                        // other bands and are none of our business.
                        //
                        // component_model.hpp already learned this ("CURRENT
                        // STREAM, NOT THE DEVICE" -- a 15x H2D gap that was peer
                        // waiting, not bandwidth). The runner never did.
                        // NEVER THROW FROM THIS DESTRUCTOR. It runs while the
                        // stage's own exception is unwinding, and on a
                        // sticky-faulted context cudaStreamSynchronize returns
                        // that fault again: C10_CUDA_CHECK turned it into a
                        // throw from a noexcept destructor, i.e.
                        // __cxa_call_terminate for the whole daemon
                        // (foxburrowd.crash.log block at :27458 —
                        // AcceleratorError "illegal memory access",
                        // GpuRunner::loop+0x12df, sdxl_denoise_base in flight;
                        // ZERO "fault — taking GPU offline" lines fleet-wide
                        // in 3 days because the process died first). Raw
                        // runtime calls, rc logged; cudaGetLastError cannot
                        // clear a sticky error and is not expected to. The
                        // arena's vacate fences keep the drain below correct
                        // when the sync is skipped. The libtorch DataPtr
                        // deleters reachable from Stage::clear_input_cache
                        // are the other noexcept free class (round-9 R9-2,
                        // fixed at StageBus::take).
                        if (dev >= 0) {
                            int prev = -1;
                            if (cudaGetDevice(&prev) != cudaSuccess) { prev = -1; (void)cudaGetLastError(); }
                            if (cudaSetDevice(dev) == cudaSuccess) {
                                const cudaError_t rc = cudaStreamSynchronize(
                                    at::cuda::getCurrentCUDAStream(dev).stream());
                                if (rc != cudaSuccess) {
                                    (void)cudaGetLastError();
                                    spdlog::error("[gpu] dev={} lane={} stage-boundary stream "
                                                  "sync failed ({}) — context dying; boundary "
                                                  "teardown continues without it",
                                                  dev, lane, cudaGetErrorName(rc));
                                }
                            } else {
                                const cudaError_t rc = cudaGetLastError();
                                spdlog::error("[gpu] dev={} lane={} stage-boundary "
                                              "cudaSetDevice failed ({}) — boundary sync "
                                              "SKIPPED; context dying",
                                              dev, lane, cudaGetErrorName(rc));
                            }
                            if (prev >= 0 && prev != dev && cudaSetDevice(prev) != cudaSuccess)
                                (void)cudaGetLastError();
                        }
                        // The lane's stage boundary. READ THE drain_lane NOTE
                        // BELOW BEFORE REASONING ABOUT THIS SITE — a comment
                        // here used to claim the transient band "ceases to
                        // exist and is re-created, so whatever interior holes a
                        // stage left cannot outlive it". That was true of the
                        // pre-VMM banded arena and false since; the correcting
                        // note ten lines down was added when it cost a NaN
                        // investigation a whole refuted hypothesis, but the
                        // wrong sentence above it was never deleted and a
                        // reader hits it first. Deleted now.
                        if (auto* a = fb::FbCudaAllocator::instance().arena(dev)) {
                            if (foxburrow::runtime_tuning().block_probe) {
                                const auto s = a->stream_stats();
                                spdlog::info("[fb-stream] dev={} attempted={} recorded={} "
                                             "deferred={} immediate={} pending={} MiB",
                                             dev, s.attempted, s.recorded, s.deferred,
                                             s.immediate, a->pending_free_bytes() >> 20);
                            }
                            const auto r = a->drain_lane(lane);
                            // WHAT drain_lane ACTUALLY DOES: it walks lane_live_,
                            // counts the lane's live blocks, and resets
                            // lane_peak_. IT FREES NOTHING. The previous comment
                            // here said it "keeps exactly those, reclaims
                            // everything else, and pulls the bump cursor back" —
                            // true of the pre-VMM banded arena, false since, and
                            // it cost a NaN investigation on 2026-08-30 a whole
                            // refuted hypothesis (that the 4.9 GiB UNet load was
                            // overwriting a reclaimed conditioning tensor).
                            // Blocks crossing this boundary die with their
                            // DataPtr deleters, not here.
                            //
                            // So this line is a TRIPWIRE, not a reclaim: a large
                            // residual means a stage left more live on the lane
                            // than it should have. It does not mean anything was
                            // freed, and a residual is not a leak by itself.
                            constexpr std::size_t kResidualWarnBytes = 16ull << 20;
                            if (r.residual_bytes > kResidualWarnBytes) {
                                spdlog::warn("[fb-band] dev={} lane={} left {} MiB in "
                                             "{} blocks at the stage boundary (peak {} MiB) "
                                             "— something is Transient that should not be, "
                                             "OR a requeued/parked stage retains its "
                                             "take_or_cached inputs (expected under "
                                             "universal retry — not a leak)",
                                             dev, lane, r.residual_bytes >> 20,
                                             r.residual_blocks, r.peak_bytes >> 20);
                            }
                        }
                    } catch (const std::exception& e) {
                        // Belt for everything else in this destructor
                        // (arena watermark, profiler, planner, tracer,
                        // drain_lane, spdlog): a throw here is a process
                        // terminate, never a recoverable error. The log call
                        // itself can throw (sink/format under memory pressure),
                        // so it sits in its own net -- shared_module_guard's
                        // fence_release does the same.
                        try {
                            spdlog::error("[gpu] dev={} lane={} stage-boundary teardown threw — "
                                          "swallowed (a throw here is a process terminate): {}",
                                          dev, lane, e.what());
                        } catch (...) {}
                    } catch (...) {
                        try {
                            spdlog::error("[gpu] dev={} lane={} stage-boundary teardown threw a "
                                          "non-std exception — swallowed", dev, lane);
                        } catch (...) {}
                    } }
                } _fb_trace(lane_.card().device().index(),
                            static_cast<std::uint32_t>(lane_.split_slot()),
                            // Job id rides the lane's stage tag so anything
                            // NON-SHARABLE (scratch attributed by fallback
                            // when no owner object is in scope) still names
                            // the job it belongs to in the memory map.
                            std::string(stage.op_tag()) + "[job " +
                                stage.job_id() + "]",
                            std::string(foxburrow::family_to_string(
                                stage.model_ref().family)),
                            stage.footprint_pixels());

                // Transient is the default for everything a stage allocates.
                // Sites that outlive the stage (StageBus publishes, graph static
                // I/O, LoRA A/B factors) override per allocation, never by
                // nesting a scope -- see cuda_arena.hpp.
                fb::LifetimeScope _fb_lt(fb::Lifetime::Transient);

                // OWNER OBJECT: scratch minted while this stage runs points
                // back at the STAGE, so the memory map names it and eviction
                // policy can dyncast to Stage and read progress. Component
                // loads override with their own master object deeper in.
                // BRACES, NOT PARENTHESES. `_fb_owner(std::weak_ptr<const
                // fb::AllocOwner>(*sp))` is the most vexing parse: `*sp` reads
                // as a declarator, so the whole line was a FUNCTION DECLARATION
                // -- `_fb_owner` taking a weak_ptr* named sp -- and the RAII
                // scope was never constructed. Every stage ran with no owner in
                // scope, so all stage scratch fell to the fallback attribution.
                //
                // That symptom was noticed and worked around rather than
                // diagnosed: the comment on the trace bracket above explains
                // that the job id rides the lane's stage tag "so anything
                // NON-SHARABLE (scratch attributed by fallback when no owner
                // object is in scope) still names the job it belongs to". The
                // fallback was not one case among many, it was every case.
                //
                // gcc says so with -Wvexing-parse; it was the only such site in
                // the tree.
                fb::AllocOwnerScope _fb_owner{
                    std::weak_ptr<const fb::AllocOwner>(*sp)};

                // Occupancy for the contention clock and the energy meter --
                // held across run() including its throw paths. Taken AFTER
                // the others_before / contended_ms0 samples above, so this
                // stage counts everyone else and not itself.
                Gpu::Occupancy _occupancy(lane_.card(), stage.id());

                try {
                    stage.run(lane_, bus_);
                } catch (const foxburrow::CancelledSignal&) {
                    // RELEASE THE WORKSPACE, KEEP THE MODELS.
                    //
                    // clear_input_cache() drops the retry cache, which
                    // DELIBERATELY retains this stage's input tensors so an OOM
                    // can re-run in place. On a cancel there is no retry coming,
                    // so holding them just pins latents and activations that
                    // nothing will read -- the same call the success path makes
                    // below, for the same reason.
                    //
                    // Everything else unwinds on its own and SHOULD: the VRAM
                    // reservation is RAII, and the intermediate tensors are
                    // locals whose blocks return to the caching pool where the
                    // next job reuses them.
                    //
                    // Deliberately NOT touching the component stores. The loaded
                    // DiT/VAE/text encoder are content-addressed and shared; the
                    // next job almost certainly wants the very same weights, and
                    // evicting them here would turn a cancel into a multi-second
                    // reload penalty for an unrelated job. Cancelling frees the
                    // WORK, not the MODEL.
                    stage.clear_input_cache();
                    throw;
                }
                // This stage's own reservation is released by the time run()
                // returns, so what remains is other holders.
                // Sampled AFTER run() returns, at which point this stage's own
                // reservation is already released — so the delta covers exactly
                // the windows in which it shared the card with someone else.
                const std::int64_t overlap_ms =
                    std::max<std::int64_t>(0, occupancy_card.contended_ms() - contended_ms0);
                // Success: the stage published its outputs and no longer needs its
                // inputs — release the take_or_cached() retry cache now so the retained
                // input tensors are freed (an OOM BEFORE this point leaves the cache
                // intact so the in-place retry can reuse it). No-op for stages that
                // never cached (non-retriable stages take the bus directly).
                stage.clear_input_cache();
                const auto t1 = std::chrono::steady_clock::now();
                const std::int64_t t1_wall = foxburrow::now_utc_ms();
                const double dur_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                spdlog::info("[gpu-{}] stage {} done in {:.0f}ms",
                             lane_.index(), stage.op_tag(), dur_ms);
                global_traffic_stats().on_stage_complete(stage.op_tag(), dur_ms);
                // queue_stages timing FIRST — BEFORE on_stage_complete, which may complete the job and
                // publish JobDone; the bot drops a stage_timing whose job already went terminal, so the
                // finalize row would be lost if ordered after. PURE compute = stage wall time minus the
                // component-load time that ran inside it (loads publish their own LOAD_* rows via
                // ComponentLoadScope). Clamp so an OOM-retried stage (loads counted twice) can't go < 0.
                const std::int64_t wall_ms = std::max<std::int64_t>(0, t1_wall - t0_wall);
                // THIS ATTEMPT's load only (delta from the invocation
                // baseline), clamped to the wall it ran inside.
                std::int64_t load_ms = std::min<std::int64_t>(
                    std::max<std::int64_t>(
                        0, foxburrow::stage_load_total_ms() - load_ms0),
                    wall_ms);
                // COMPUTE = WALL − LOAD, and nothing else. The old arithmetic
                // also subtracted a "contention/vram-wait" term, and the
                // 2026-08-26 audit showed both halves of that label were
                // wrong AT THE TIME: stage_vram_wait_ms() was then a dead
                // meter (zero callers fed it — R1 re-fed it; the live feeder
                // list is at the vram-wait overlay below, where the meter now
                // reports), and the contention half is Gpu::contended_ms — a
                // CARD-WIDE co-residency clock that runs whenever two lanes
                // share the card. On a 3-lane card under normal load that
                // clock overlaps essentially every stage's entire wall, so
                // compute clamped to 0 on perfectly healthy stages, the
                // published timing row collapsed to zero width, and the
                // energy lookup attributed nothing to work that genuinely
                // burned power. Sharing a card is a normal execution
                // condition, not lost time; it is reported as an OVERLAY
                // below, never subtracted.
                const std::int64_t comp_ms =
                    std::max<std::int64_t>(0, wall_ms - load_ms);
                // vram-wait is an OVERLAY like co-resident, never subtracted.
                // Feeders (all via foxburrow::add_stage_vram_wait_ms): the
                // ladder's immediate-reclaim wall (vmm_space.cpp reclaim_now —
                // R1 deleted the old wait_for_idle sleeps, whose 54,017 silent
                // 500 ms naps in one maltose boot billed as compute; a 43 s
                // warm text_encode left no trace), the peer-commit naps, the
                // capture-gate wait, and the arena's pending-free event waits.
                // This field is the number that was unmeasurable.
                const std::int64_t vram_wait_ms = std::min<std::int64_t>(
                    std::max<std::int64_t>(
                        0, foxburrow::stage_vram_wait_ms() - vram_wait_ms0),
                    wall_ms);
                // Allocator-time overlay, same contract as vram-wait: per-
                // attempt delta, clamped, NEVER subtracted (it already lives
                // inside load_ms). This is the number that went 10 ms ->
                // 100,866 ms in the maltose churn collapse while the PCIe
                // copy stayed ~450 ms — previously invisible.
                const std::int64_t alloc_ms = std::min<std::int64_t>(
                    std::max<std::int64_t>(
                        0, foxburrow::stage_alloc_ms() - alloc_ms0),
                    wall_ms);
                if (load_ms > 0 || overlap_ms > 0 || vram_wait_ms > 0 ||
                    alloc_ms > 0) {
                    spdlog::info("[gpu-{}] stage {} billed {:.0f}ms wall = "
                                 "{}ms compute + {}ms load ({}ms co-resident, "
                                 "{}ms vram-wait, {}ms alloc)",
                                 lane_.index(), stage.op_tag(), dur_ms,
                                 comp_ms, load_ms,
                                 std::min<std::int64_t>(overlap_ms, wall_ms),
                                 vram_wait_ms, alloc_ms);
                }
                {
                    const foxburrow::StageKind row_kind = foxburrow::stage_kind_or(
                        foxburrow::stage_kind_from_op_tag(stage.op_tag()));
                    // stage_compute_model_or: the VAE-name override applies ONLY to VAE-kind rows
                    // (get_vae also runs inside non-VAE stages — img2img init encode during a
                    // denoise — and the old general override mislabeled DENOISE_BASE/LOAD_UNET
                    // rows with the VAE name; job 31956731).
                    foxburrow::StageTimingRecord rec{
                        stage.id(), stage.job_id(), lane_.index(), row_kind,
                        foxburrow::stage_compute_model_or(row_kind, stage.model_ref().label),
                        t1_wall - comp_ms, t1_wall};
                    // The overlays that previously lived only in the [gpu-N] "billed" log line,
                    // plus the TRUE wall start (started_at_ms above is the synthetic end−compute).
                    rec.wall_started_at_ms = t0_wall;
                    rec.load_ms            = load_ms;
                    rec.overlap_ms         = std::min<std::int64_t>(overlap_ms, wall_ms);
                    rec.vram_wait_ms       = vram_wait_ms;
                    rec.alloc_ms           = alloc_ms;
                    foxburrow::publish_stage_timing(rec);
                }
                // Mark THIS card free BEFORE signalling the next stage ready. on_stage_complete() below
                // publishes StageReady, which the driver places SYNCHRONOUSLY — if this card is still
                // Busy then, the consumer (e.g. VAE after denoise, or the next denoise after text_encode)
                // flees to an idle COLD sibling and reloads its model there. Freeing the card here lets
                // the consumer be placed back onto it, where its model + latent already live. The post-
                // stage frag check + any defrag run below; defrag takes the card out of rotation
                // separately (set_defragging), and the set_ready() at the loop tail then no-ops.
                lane_.set_ready();
                WorkQueue::instance().on_stage_complete(stage.id());
                // Per-card completed-job counter, attributed to the lane that ran
                // the job's LAST stage. It is exported as gpus[].jobs_done and
                // /api/v1/gpus.jobs_completed, and it read a permanent 0: the only
                // increments were generate_direct (reachable solely for SD15,
                // which ships no pipeline) and generate_batch_direct (behind
                // fusion, off by default). The live stage path never touched it.
                // Checked AFTER on_stage_complete, which is what may flip the job
                // terminal.
                if (auto j = WorkQueue::instance().get_job_for_stage(stage.id());
                    j && j->state() == JobState::Done)
                    lane_.note_job_completed();
            }
        };

        // Is a thrown error a CUDA out-of-memory? (c10::OutOfMemoryError, or any
        // c10::Error whose message carries the allocator's OOM text.)
        // A BYTE-GATE refusal: the arena's throw_oom tags every refusal with
        // its class, and "byte-gate" means the card demonstrably had the
        // bytes (admissible >= ask, driver free beyond the rescue quantum)
        // and the ladder still could not reach them — a cuMemMap that failed
        // with the memory in hand, a peer-busy wait, a fence. No eviction and
        // no torch can fix that; the owner rule from the torch-cascade canary
        // (byte-gate refusals must NEVER torch) had no implementation on this
        // path until this tag. Such a refusal still takes the ordinary
        // evict+retry (cheap, and it may clear a peer window) but is barred
        // from the R2 torch terminal below and goes to requeue instead.
        auto is_byte_gate = [](const std::exception& e) {
            const std::string m = e.what();
            return m.find("[fb-class=byte-gate]") != std::string::npos;
        };
        auto is_oom = [](const std::exception& e) {
            const std::string m = e.what();
            return m.find("out of memory") != std::string::npos
                || m.find("CUDA out of memory") != std::string::npos
                // cuBLAS/cuDNN handle/workspace alloc failures are VRAM pressure
                // too (the prod cublasCreate flood) — drive them through the
                // hard-evict-and-retry backstop instead of hard-failing the job.
                || m.find("CUBLAS_STATUS_ALLOC_FAILED") != std::string::npos
                || m.find("CUDNN_STATUS_ALLOC_FAILED") != std::string::npos
                || m.find("cublasCreate") != std::string::npos
                // NVENC resource failures are VRAM pressure in the FOREIGN
                // region (sessions/surfaces allocate driver-side, outside the
                // carve). The backstop's hard-evict + emptyCache returns
                // stock-held segments to the driver — exactly the pool NVENC
                // draws from — so the retry genuinely can succeed. This is the
                // open-path phrasing; the init path says "out of memory" and
                // is caught by the first pattern.
                || m.find("out of VRAM headroom") != std::string::npos;
        };

        // VIDEO-MODE STICKINESS: stamp the card the moment a video stage runs on
        // it, so the class exclusion keeps image off through the post-video dwell
        // (video_mode_dwell_ms) even if no image job happens to probe admission
        // in that gap. Authoritative signal — the exclusion also stamps on
        // committed-video, but only when something checks the card.
        if (auto* vsp = std::get_if<std::shared_ptr<Stage>>(&w);
            vsp && *vsp && family_is_video((*vsp)->model_ref().family))
            lane_.card().mark_video_active();

        try {
            run_and_finish();
        } catch (const foxburrow::CancelledSignal&) {
            // ORDERLY STOP, not a failure. A running stage polled
            // throw_if_cancelled() and bailed at a clean boundary. Its state is
            // already Cancelled (WorkQueue::cancel set it, which is what the poll
            // observed), so there is nothing to terminalise -- the point is that
            // we unwind NOW and release the lane instead of finishing 20 steps of
            // work nobody wants.
            spdlog::info("[gpu-{}] stage CANCELLED mid-run — unwinding, lane released",
                         lane_.index());
            // FALL THROUGH -- do NOT rethrow.
            //
            // There is no outer frame to catch this. The sibling catch(...) below
            // cannot see a throw from a catch block (the ctor comment says so
            // itself), so a rethrow escaped the try, escaped the while loop,
            // escaped loop(), and hit the thread-entry net -- which cannot tell a
            // user pressing cancel from a card fault and took the GPU OFFLINE.
            // Every subsequent job then sat PENDING with nothing to run it, and
            // the card only came back on a daemon restart.
            //
            // Falling through instead runs the per-iteration teardown after this
            // try -- crash::clear, the fragmentation sample, set_ready -- which is
            // exactly the "lane/bookkeeping teardown" the rethrow was reaching
            // for, and then continues to the next work item. Nothing needs to be
            // terminalised here: WorkQueue::cancel already marked the job
            // Cancelled, and that is what the stage's poll observed.
        } catch (const std::bad_alloc&) {
            // D45: HOST capacity, not VRAM. bad_alloc's what() is
            // "std::bad_alloc" — it matches none of the is_oom() strings, so
            // it used to fall through to the generic handler and fail the job
            // as an anonymous error while the actual cause (the machine is
            // out of host RAM, the disease §5.7 documents) went unnamed.
            // Deliberately NOT routed into the VRAM hard-evict/preempt
            // machinery: destroying peers' device work frees no host memory.
            // The HostLedger's own eviction response is P3; this phase's job
            // is the honest name.
            std::uint64_t avail_kb = 0, rss_kb = 0;
            {
                std::ifstream mi("/proc/meminfo");
                std::string line;
                while (std::getline(mi, line)) {
                    if (line.rfind("MemAvailable:", 0) == 0) {
                        std::istringstream(line.substr(13)) >> avail_kb;
                        break;
                    }
                }
                std::ifstream st("/proc/self/status");
                while (std::getline(st, line)) {
                    if (line.rfind("VmRSS:", 0) == 0) {
                        std::istringstream(line.substr(6)) >> rss_kb;
                        break;
                    }
                }
            }
            spdlog::error("[gpu-{}] HOST ALLOCATION FAILED (std::bad_alloc) — "
                          "host_capacity, not VRAM. MemAvailable {} MiB, daemon "
                          "RSS {} MiB. Failing this work with the honest cause; "
                          "no card recovery is run because none would help.",
                          lane_.index(), avail_kb >> 10, rss_kb >> 10);
            const char* reason = "host_capacity: host memory exhausted (std::bad_alloc)";
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                WorkQueue::instance().on_job_failed(**jp, reason);
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                WorkQueue::instance().on_stage_failed((*sp)->id(), reason);
            }
            // No record_error(): host exhaustion is machine-wide pressure,
            // not evidence against this card's health score.
        } catch (const std::exception& e) {
            // NEVER-OOM BACKSTOP. The ledger admitted this work but the card
            // couldn't physically hold it — caching-pool churn across many
            // models, or live bytes the ledger's resident count drifted from.
            // EVICT AS HARD AS POSSIBLE: drop every evictable registry entry on
            // this device + return the caching pool to the driver, then RETRY
            // the work once on the cleared card. Evicting the (large, tracked)
            // resident components frees plenty even when some bytes are
            // untracked, so the retry fits. Only if the retry ALSO fails do we
            // surface the failure.
            bool recovered = false;
            // A cancel that lands during an OOM RETRY. The retries below catch
            // std::exception, which CancelledSignal is, so it cannot escape --
            // but without this it would be logged as "work failed even after
            // hard evict + retry" and terminalised as a FAILURE, turning a user
            // pressing cancel into a spurious job error.
            bool cancelled_in_retry = false;
            // Refusal class of the LAST failure (re-assigned from e2 in the
            // retry handlers) — the torch gate reads these, never `e`.
            bool cls_oom       = is_oom(e);
            bool cls_byte_gate = is_byte_gate(e);
            // And the LAST failure's text, for every decision below that
            // used to read `e`: the sticky-fault offline gate, fail_msg, and
            // the non-OOM log. A first OOM followed by a retry that died
            // with an illegal-address fault left the card Online because
            // the offline gate tested the first exception (round-5 audit).
            std::string cls_msg = e.what();
            // A DEAD-CARD refusal (Arena::allocate's typed abandoned_ guard →
            // "memory is poisoned (dying context)"). Not an OOM by text, so
            // it skipped the OOM recovery and the local re-queue and failed
            // the whole job as Retryable — a visible user error for a card
            // that main.cpp is already taking offline. (Every poisoned exit
            // through the SHIM — entry guard, both mid-ladder re-checks and
            // throw_oom's head — carries this text; raw_alloc_with_stream
            // callers see a nullptr instead and fail on their own terms.)
            // Routed to the CAPACITY BOUNCE
            // below — never a local re-queue, see the branch there.
            auto is_dead_card = [](const std::string& m) {
                return m.find("memory is poisoned (dying context)") != std::string::npos;
            };
            bool cls_dead = is_dead_card(cls_msg);
            // A CARD THAT WAS ALREADY OFFLINE WHEN THIS FAILURE ARRIVED is a
            // dead card for this work, whatever the text says: a peer lane's
            // sticky fault, the D52 reaper or a hardware fault took it down
            // and this lane's stage merely died on the poisoned context
            // after that. The text test above cannot see it (the failure may
            // read as an OOM, a byte-gate refusal, "unknown error" or the
            // PEER's sticky text) and every branch below then misfires: the
            // evict+retry ladder and the R2 torch run against a dead card, a
            // non-fault last failure re-queues the stage LOCALLY with cached
            // inputs on the poisoned context (the round-7 hazard through a
            // door the text cannot close), and a peer's sticky text is kept
            // as this job's own fault — ParamInvalid on the wire, a terminal
            // error at a user whose job did nothing wrong. Only CUDA-class
            // or refusal-class failures are overridden: a validation error
            // thrown before any CUDA op still fails once, as itself.
            // ATTRIBUTION IS BEST-EFFORT on multi-lane cards: a sticky error
            // is context-wide and whichever lane's next runtime call lands
            // first reaches this handler first, so the true offender can
            // arrive second and be bounced as capacity — one extra hop,
            // bounded by the bot's capacity-retry ceiling (round-9 audit).
            auto cuda_text = [](const std::string& m) {
                return m.find("CUDA error") != std::string::npos
                    || m.find("CUDA_ERROR") != std::string::npos
                    || m.find("cudaError") != std::string::npos
                    || m.find("cudaMalloc") != std::string::npos
                    || m.find("CUBLAS_STATUS") != std::string::npos
                    || m.find("cuBLAS") != std::string::npos
                    || m.find("cuDNN") != std::string::npos
                    || m.find("CUDNN_STATUS") != std::string::npos
                    || m.find("unknown error") != std::string::npos
                    || foxburrow::is_sticky_gpu_fault(m);
            };
            const bool card_was_offline =
                lane_.card().power_status() == Gpu::Power::Offline;
            if (card_was_offline && !cls_dead &&
                (cls_oom || cls_byte_gate || cuda_text(cls_msg))) {
                spdlog::warn("[gpu-{}] work failed on a card that was ALREADY offline "
                             "({}) — treated as a dead-card bounce, not as this "
                             "job's own fault: {}",
                             lane_.index(), lane_.card().offline_reason(),
                             cls_msg.substr(0, std::min<std::size_t>(cls_msg.size(), 200)));
                cls_dead = true;
            }
            // Was the ORIGINAL failure an OOM? The re-queue below must not
            // hinge on the LAST failure's class: a post-torch retry that dies
            // with a device fault flips cls_oom false, and gating the re-queue
            // on it alone terminalised a job that was one re-queue from
            // succeeding on a sibling card (round-7 audit). The offline gate
            // still reads cls_msg, so the bricked card is not re-picked.
            const bool oom_origin = cls_oom;
            if (is_oom(e) && !card_was_offline) {
                // THE INVENTORY (owner-requested): every OOM prints what is
                // actually on the card — named components with sizes, the
                // unnamed rollup, arena bands, stock, driver — so "that VAE
                // was 30 GB?!" is readable at the failure, not reconstructed
                // afterwards. Rate-limited inside.
                // In its own net: this runs INSIDE the OOM catch, before the
                // protective try further down, and a sticky-context throw from
                // the inventory probe escaped loop() and killed the runner thread.
                try {
                    foxburrow::log_vram_inventory(lane_.card().device().index(),
                                                  "stage OOM");
                } catch (const std::exception& pe) {
                    spdlog::warn("[gpu] OOM inventory probe threw — skipped: {}", pe.what());
                } catch (...) {}
                // VIDEO PREEMPTION (arm/grace/destroy) is DELETED: under the
                // card-state machine a video stage has no image peers to
                // preempt — its card drained before it was accepted. A video
                // OOM takes the ordinary evict + in-place retry below, then
                // the R2 torch terminal.
                std::size_t freed = 0;
                if (lane_.card().has_residency()) {
                    // Active-set fix (all four design verdicts flagged the old
                    // hard_teardown({})): protect THIS work's own model
                    // components so the teardown doesn't evict the very tensors
                    // the retry needs — evicting them would force a needless
                    // PCIe reload and, worse, can't help when the model itself
                    // is the footprint. Derive the current model's tokens from
                    // the registry snapshot by label and keep them; evict
                    // everything else non-pinned + emptyCache.
                    //
                    // KEEP BY DECLARATION, NOT BY LABEL EQUALITY.
                    //
                    // This matched `s.label == stage->model_ref().label`, which
                    // is the REQUEST model name ("sulphur-2-ltx-2.3-distill-
                    // nvfp4"). LTX registers its ledger entries under LITERAL
                    // component labels -- "LTX-DiT", "LTX-Gemma3", "LTX-VAE",
                    // "LTX-Connector" -- so the comparison matched NOTHING and
                    // `keep` came out EMPTY for every LTX stage. The teardown
                    // then freed the running stage's own components: measured at
                    // 01:21:48 mid ltx_dit_sample, "hard_teardown freed 13845.2
                    // MiB across 4/6 entries (declined 2, PINNED 0)". The stage
                    // carried on against what was left and returned rainbow
                    // noise -- no error, no crash.
                    //
                    // Exactly the label-vs-content mismatch 8fad16d fixed for
                    // keep_tokens(); this call site was missed because it lives
                    // in the OOM handler and only runs when a card is already in
                    // trouble, which is the least-exercised path there is.
                    //
                    // Stage::keep_set() + tokens_for() is the answer the plan
                    // built for precisely this question: it matches by CONTENT
                    // when the key carries a payload and by REFERENCE (family,
                    // subkind, label) when it does not, so it cannot be defeated
                    // by a family that names its components differently from the
                    // model the request asked for.
                    // The protective try opens HERE, not after the keep-set
                    // build: tokens_for / keep_set / residency_snapshot are
                    // themselves throw sites (sticky context), and a throw from
                    // them sat outside the net and escaped loop().
                    try {
                    std::unordered_set<TenantId> keep;
                    if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                        for (auto t : lane_.card().tokens_for((*sp)->keep_set(lane_.card())))
                            if (t != kNoTenant) keep.insert(t);
                    }
                    // UNION with the label sweep, never a replacement.
                    //
                    // Replacing it would NARROW the keep set for every engine
                    // whose declaration is tighter than "everything registered
                    // under this checkpoint label" -- sdxl_denoise declares
                    // {UNet} where the sweep kept CLIP-L + CLIP-G + UNet + VAE.
                    // Narrower is not merely slower here: if any stage
                    // under-declares a component it is actually using, the
                    // teardown frees it mid-forward and that engine gets the
                    // exact corruption this change exists to remove.
                    //
                    // A union cannot regress anything: every engine keeps at
                    // least what it kept before, and LTX gains the components
                    // its literal labels hid from the sweep. Keeping too much
                    // only costs a reload the next job would have paid anyway.
                    std::string cur;
                    if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w))
                        cur = (*sp)->model_ref().label;
                    else if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w))
                        cur = (*jp)->primary_model().label;
                    if (!cur.empty()) {
                        for (const auto& s : lane_.card().residency_snapshot())
                            if (s.label == cur) keep.insert(s.token);
                    }
                    // WE ARE INSIDE A CATCH HANDLER. A throw from here is NOT
                    // caught by the sibling catch — it propagates straight out of
                    // loop() and, before the thread-entry net was added, out of the
                    // thread entry into std::terminate. And this is recovery code
                    // reached BECAUSE the device is already unhappy, so hard_teardown
                    // (registry unloads + emptyCache, i.e. cudaFree) is exactly where
                    // a sticky context reports itself. Recovery failing must degrade
                    // to "could not free anything", never to killing the daemon.
                    // (The try that guards all of this opened above the keep-set build.)
                        lane_.card().log_breakdown("OOM-pre-teardown");
                        // Retire every unpinned tenant. This is what
                        // hard_teardown did, minus the part that made it
                        // dangerous: it no longer has to decide what to protect,
                        // because a pinned slot refuses displacement on its own.
                        // The keep set the caller built by union-ing labels and
                        // content keys was compensating for the fact that the
                        // teardown could otherwise free a component mid-forward.
                        for (const auto& s : lane_.card().residency_snapshot()) {
                            if (s.pinned || keep.count(s.token) != 0) continue;
                            freed += lane_.card().unload_model(s.token);
                        }
                        lane_.card().log_breakdown("OOM-post-teardown");
                    } catch (const std::exception& te) {
                        spdlog::error("[gpu-{}] OOM teardown itself failed (device may be "
                                      "in a sticky error state): {}", lane_.index(), te.what());
                        freed = 0;
                    }
                }
                // STOCK + BOUNDED YIELD on BOTH branches, never the full
                // sweep. The full sweep here was the fleet-wide amplifier
                // (3M driver calls/min, 19-32 s decodes, 2026-08-27) — but
                // stock-only alone starves the DRIVER-side failures this
                // backstop also catches (cuBLAS/cuDNN internal cudaMallocs,
                // cubin loads, NVENC-init phrases in is_oom — audit findings
                // C3/C4/C8). The teardown branch above frees ARENA room
                // (retired tenants become idle granules) but hands the
                // driver nothing, so a driver-side failure retried after
                // teardown-only still hit the same wall (verify audit:
                // "the quantum is never yielded on the failing path").
                // Hoisted out of the else so the retry below is funded on
                // every path; bounded, this card only.
                try {
                    fb::FbCudaAllocator::instance().emptyStockCache();
                    // Yield ONLY when the driver is actually starved (r-w1
                    // SQ-2, matching the other three yield sites): this is
                    // the one path that runs because the ARENA is tight —
                    // an unconditional yield here donated arena bytes (and,
                    // now that yields raise the squeeze, taxed the ceiling)
                    // for driver pressure that may not exist. Re-measure
                    // after the flush; a roomy driver means the wall is
                    // arena-side and the retry ladder owns it.
                    // ON THIS LANE'S DEVICE (r-w1b B1): the runner thread's
                    // ambient device is cuda:0 — reading it decided cuda:N's
                    // yield with the wrong card's free count on every
                    // multi-GPU host. And the ask is the DEFICIT, like the
                    // other three rescue sites, not the full quantum.
                    c10::cuda::CUDAGuard yg(static_cast<c10::DeviceIndex>(
                        lane_.card().cuda_index()));
                    std::size_t free_post = 0, tot_post = 0;
                    if (cudaMemGetInfo(&free_post, &tot_post) != cudaSuccess) {
                        free_post = 0;
                        cudaGetLastError();
                    }
                    if (free_post < fb::kDriverRescueBytes)
                        if (auto* ar = fb::FbCudaAllocator::instance().arena(
                                lane_.card().cuda_index()))
                            (void)ar->yield_to_driver(
                                fb::kDriverRescueBytes - free_post);
                } catch (const std::exception& te) {
                    spdlog::error("[gpu-{}] OOM stock+yield drain failed: {}",
                                  lane_.index(), te.what());
                }
                // In-place retry after the hard-evict. Safe for atomic Jobs (their
                // run() is self-contained/idempotent) AND for stages: every stage
                // takes its inputs via take_or_cached(), which stashed the tensors on
                // the first attempt, so the re-run reuses the cache instead of re-taking
                // a now-consumed bus slot. This retries JUST this stage on the cleared
                // card rather than failing the whole job + re-running every producer.
                // Retriability is universal (owner ruling: no job can be
                // non-retryable); only the attempt budget bounds it.
                constexpr int kStageOomRetryCap = 2;
                // THE TORCH DECISION IS MADE ON THE LAST FAILURE, NOT THE
                // FIRST. The retries below catch their failures as e2 and
                // used to discard them, so the torch gate classified the
                // ORIGINAL exception: a first refusal tagged capacity under a
                // transient foreign peak, then a retry refused for a byte-
                // gate reason after the peak passed, still torched (round-4
                // audit, HIGH). cls_oom / cls_byte_gate are declared beside
                // cancelled_in_retry (the scope the torch gate shares) and
                // re-assigned from e2 in both retry handlers below.
                std::shared_ptr<Stage>* sp = std::get_if<std::shared_ptr<Stage>>(&w);
                if (std::get_if<std::shared_ptr<Job>>(&w) != nullptr) {
                    spdlog::warn("[gpu-{}] OOM — hard-evicted everything except the "
                                 "current model ({:.0f} MiB freed) and retrying",
                                 lane_.index(), freed / (1024.0 * 1024.0));
                    try {
                        run_and_finish();
                        recovered = true;
                    } catch (const foxburrow::CancelledSignal&) {
                        cancelled_in_retry = true;
                        spdlog::info("[gpu-{}] cancelled during OOM retry — unwinding",
                                     lane_.index());
                    } catch (const std::exception& e2) {
                        cls_oom       = is_oom(e2);
                        cls_byte_gate = is_byte_gate(e2);
                        cls_msg       = e2.what();
                        cls_dead      = is_dead_card(cls_msg);
                        spdlog::error("[gpu-{}] runner: work failed even after hard "
                                      "evict + retry: {}", lane_.index(), e2.what());
                    }
                } else if (sp && *sp
                           && (*sp)->oom_attempts() < kStageOomRetryCap) {
                    // The VIDEO OOM timer-drain ladder that lived here is GONE
                    // (card-state machine): image and video never co-reside, so
                    // a video OOM has no image to wait out — it takes the same
                    // plain evict + in-place retry as every other stage, then
                    // the torch terminal below.
                    (*sp)->note_oom_attempt();
                    spdlog::warn("[gpu-{}] OOM on stage {} — hard-evicted "
                                 "({:.0f} MiB freed), retrying IN PLACE with cached "
                                 "inputs (attempt {}/{}); the job is NOT re-run",
                                 lane_.index(), (*sp)->op_tag(), freed / (1024.0 * 1024.0),
                                 (*sp)->oom_attempts(), kStageOomRetryCap);
                    try {
                        run_and_finish();
                        recovered = true;
                    } catch (const foxburrow::CancelledSignal&) {
                        cancelled_in_retry = true;
                        spdlog::info("[gpu-{}] stage {} cancelled during OOM retry — "
                                     "unwinding", lane_.index(), (*sp)->op_tag());
                    } catch (const std::exception& e2) {
                        cls_oom       = is_oom(e2);
                        cls_byte_gate = is_byte_gate(e2);
                        cls_msg       = e2.what();
                        cls_dead      = is_dead_card(cls_msg);
                        spdlog::warn("[gpu-{}] stage {} retry attempt {} failed: {} — "
                                     "escalating (torch → re-queue → bounce)",
                                     lane_.index(), (*sp)->op_tag(),
                                     (*sp)->oom_attempts(), e2.what());
                    }
                } else {
                    // In-place budget exhausted (attempts == cap) — fall through
                    // to the torch ladder, then cross-card requeue, then the
                    // capacity bounce. Retriability is universal; only the
                    // BUDGET ends here.
                    spdlog::warn("[gpu-{}] OOM on stage {} — in-place retry budget "
                                 "spent (attempts={}/{}) after hard-evict ({:.0f} MiB "
                                 "freed); escalating (torch → re-queue → bounce)",
                                 lane_.index(), sp ? (*sp)->op_tag() : std::string("<job>"),
                                 sp ? (*sp)->oom_attempts() : -1, kStageOomRetryCap,
                                 freed / (1024.0 * 1024.0));
                }
            }
            // R2 TERMINAL (owner ruling 2026-08-31): the evict+retry above met
            // a card it could not clear — pinned peers or policy pins hold it.
            // Torch once (progress-guarded by the ledger: same job/stage stamp
            // twice = the last torch bought nothing, provably futile), retry
            // once more on the cleared card. Only a denied grant or a failed
            // post-torch retry reaches the requeue/reassign below, which is
            // now the honest "physics" exit, not the first resort.
            // BYTE-GATE REFUSALS DO NOT TORCH. See is_byte_gate: the card had
            // the bytes and the ladder could not reach them. Torching strips
            // peers for a fault that is not capacity — maltose dev=8 killed 4
            // peer jobs, dropped 0 MiB, and the post-torch retry failed on
            // 5 MiB. Those go straight to the requeue/reassign exit below.
            if (!recovered && !cancelled_in_retry && cls_oom && cls_byte_gate && !card_was_offline) {
                // HEAD plus the tag, never the tail: the arena's refusal is a
                // c10::Error whose what() carries the full backtrace AFTER
                // the tag, so "the last 220 chars" was 220 chars of frame
                // lines and the one useful part (the head, with the reason)
                // was dropped. The last failure's text, not the first's.
                // Cut at the END of the tag: the arena's text is ~186 chars
                // and the tag is its last token, so a fixed 220-char head ran
                // into the backtrace (which begins with a newline) and then
                // printed the tag a second time. One record, one line.
                const std::string& m = cls_msg;
                const auto tagp = m.find("[fb-class=");
                const auto tage = tagp != std::string::npos ? m.find(']', tagp)
                                                           : std::string::npos;
                const std::size_t cut = tage != std::string::npos
                    ? tage + 1 : std::min<std::size_t>(m.size(), 220);
                spdlog::warn("[gpu-{}] OOM was a BYTE-GATE refusal (card had "
                             "the bytes) — torch terminal SKIPPED, "
                             "re-queueing instead: {}{}",
                             lane_.index(), m.substr(0, cut),
                             cut < m.size() ? " ..." : "");
            }
            if (!recovered && !cancelled_in_retry && cls_oom && !cls_byte_gate && !card_was_offline) {
                auto* sp = std::get_if<std::shared_ptr<Stage>>(&w);
                auto* jp = std::get_if<std::shared_ptr<Job>>(&w);
                // Universal R2: a Stage torches with its own progress stamp; an
                // atomic Job torches with a synthetic stage id + its single
                // evict-retry as the stamp (the ledger's same-stamp-twice
                // futility proof works identically — a second identical request
                // proves the last torch bought nothing).
                const bool torch_granted =
                    (sp && *sp
                     && foxburrow::TorchLedger::instance().request(
                            lane_.card().cuda_index(), (*sp)->job_id(),
                            (*sp)->id(),
                            {(*sp)->oom_attempts(), (*sp)->requeue_count()}))
                 || (jp && *jp
                     && foxburrow::TorchLedger::instance().request(
                            lane_.card().cuda_index(), (*jp)->id(),
                            (*jp)->id() + "#atomic",
                            {1, 0}));
                if (torch_granted) {
                    struct TorchGuard {   // disarm the fence on every exit
                        int dev;
                        ~TorchGuard() {
                            foxburrow::VideoPreemption::instance().disarm(dev);
                        }
                    } _tg{lane_.card().cuda_index()};
                    bool torch_denied = false;
                    (void)foxburrow::torch_card(lane_.card().cuda_index(),
                                                sp ? (*sp)->job_id() : (*jp)->id(),
                                                sp ? std::string((*sp)->op_tag())
                                                   : std::string("atomic_job"),
                                                &torch_denied);
                    // A cooldown denial must not burn this work's futility
                    // stamp — no torch ran, so its NEXT request at the same
                    // progress must still be grantable (gate #5 re-check).
                    if (torch_denied) {
                        if (sp && *sp)
                            foxburrow::TorchLedger::instance().cancel(
                                lane_.card().cuda_index(), (*sp)->job_id(),
                                (*sp)->id(),
                                {(*sp)->oom_attempts(), (*sp)->requeue_count()});
                        else if (jp && *jp)
                            foxburrow::TorchLedger::instance().cancel(
                                lane_.card().cuda_index(), (*jp)->id(),
                                (*jp)->id() + "#atomic", {1, 0});
                    }
                    // Disarm BEFORE the retry (audit C10): while the fence is
                    // armed the dispatcher zeroes BurrowFreeSlots burrow-wide,
                    // and the retry below can run for minutes on a video
                    // stage. The guard remains as the exception backstop.
                    foxburrow::VideoPreemption::instance().disarm(
                        lane_.card().cuda_index());
                    try {
                        run_and_finish();
                        recovered = true;
                    } catch (const foxburrow::CancelledSignal&) {
                        cancelled_in_retry = true;
                    } catch (const std::exception& e3) {
                        // THE THIRD ARM. The post-torch retry is the one most
                        // likely to surface a device fault (the card was just
                        // reset), and it was the one arm that did not update
                        // the last-failure class — so a sticky fault after a
                        // torch left cls_oom true, the offline gate silent,
                        // and the stage re-queued onto a bricked card.
                        cls_oom       = is_oom(e3);
                        cls_byte_gate = is_byte_gate(e3);
                        cls_msg       = e3.what();
                        cls_dead      = is_dead_card(cls_msg);
                        // Truthful on denial (gate #5 B3): a cooldown-denied
                        // torch left the card exactly as the ladder found it,
                        // and logging it as TORCHED sent the last two
                        // investigations chasing a reset that never ran.
                        spdlog::error("[gpu-{}] stage {} failed after the "
                                      "torch terminal ({}): {} — genuine "
                                      "capacity, reassigning",
                                      lane_.index(),
                                      sp ? std::string((*sp)->op_tag())
                                         : std::string("<atomic job>"),
                                      torch_denied
                                          ? "torch DENIED by cooldown; card "
                                            "NOT reset"
                                          : "card was torched",
                                      e3.what());
                    }
                }
            }
            // A cancel is not a failure: WorkQueue::cancel already marked the
            // work Cancelled, so terminalising it here would overwrite that with
            // an error the user did not cause.
            if (!recovered && !cancelled_in_retry) {
                if (!cls_oom) {
                    spdlog::error("[gpu-{}] runner: work failed: {}",
                                  lane_.index(), cls_msg);
                    // CUDA-CLASS FAILURES ONLY. The first cut fired on every
                    // non-OOM exception and printed cudaMalloc advice under a
                    // plain user-input validation error ("invalid sampler
                    // 'er_sde'", 08:31 the same morning) — a forensics line
                    // that misleads is worse than none. A validation error's
                    // memory state is noise; a CUDA/cuBLAS/cuDNN error's is
                    // the whole point.
                    // MATCH ERROR SIGNATURES, NOT THE WORD "cuda". The first
                    // narrowing tested for the bare substrings "CUDA"/"cuda",
                    // which matches the DEVICE NAME every message carries:
                    // "gate admission timeout: no admission grant within 2s on
                    // cuda:0" (2026-08-25, glucose) printed the full cudaMalloc
                    // forensics and asserted the GEMM had died on an internal
                    // allocation, when nothing had reached a GEMM at all and
                    // driver-free was a healthy 491 MiB. That is the same
                    // misleading-forensics failure the narrowing was added to
                    // stop, just one level further in. Name the signatures a
                    // real CUDA/cuBLAS/cuDNN fault actually carries.
                    const std::string_view what{cls_msg};
                    const auto has = [&](std::string_view needle) {
                        return what.find(needle) != std::string_view::npos;
                    };
                    const bool cuda_class =
                        has("CUDA error") || has("CUDA_ERROR") ||
                        has("cudaError") || has("cudaMalloc") ||
                        has("CUBLAS_STATUS") || has("cuBLAS") ||
                        has("cuDNN") || has("CUDNN_STATUS") ||
                        has("device-side assert") ||
                        has("illegal memory access") ||
                        has("misaligned address") ||
                        has("unknown error");
                    if (cuda_class) {
                    // FAILURE-INSTANT FORENSICS (2026-08-24 cublas bursts).
                    // CUBLAS_STATUS_INTERNAL_ERROR / "unknown error" from a
                    // GEMM is very often a DRIVER-side cudaMalloc failing
                    // inside libtorch (workspace, plan) — invisible in the
                    // exception, but perfectly visible in the memory state at
                    // this instant. Snapshot it here instead of reconstructing
                    // it from surrounding log lines afterwards. Never throws:
                    // a sticky context can fail these queries too, and that
                    // fact is itself worth printing.
                    try {
                        const int d = lane_.card().device().index();
                        c10::cuda::CUDAGuard g(static_cast<int8_t>(d));
                        std::size_t fb = 0, tb = 0;
                        const cudaError_t me = cudaMemGetInfo(&fb, &tb);
                        // TRUE stock stats, not the installed allocator's
                        // (deep-audit H2): cca::getDeviceStats routes to
                        // FbCudaAllocator and printed the ARENA's committed
                        // bytes labelled "stock reserved" — 31 GiB — which
                        // sent a whole investigation at a 32 MiB allocator.
                        // Same fix log_vram_inventory already carries.
                        std::size_t s_resv = 0, s_live = 0;
                        bool stock_ok = false;
                        if (auto* fa = fb::FbCudaAllocator::instance().stock()) {
                            const auto st = fa->getDeviceStats(
                                static_cast<c10::DeviceIndex>(d));
                            s_resv = static_cast<std::size_t>(
                                st.reserved_bytes[0].current);
                            s_live = static_cast<std::size_t>(
                                st.allocated_bytes[0].current);
                            stock_ok = true;
                        } else {
                            // install() bailed — c10's installed allocator
                            // IS the stock one (same branch gpu.cpp:2074
                            // carries); never print stock=0 as fact
                            // (r-w1 FOR-1).
                            namespace cca = c10::cuda::CUDACachingAllocator;
                            const auto st = cca::getDeviceStats(d);
                            s_resv = static_cast<std::size_t>(
                                st.reserved_bytes[0].current);
                            s_live = static_cast<std::size_t>(
                                st.allocated_bytes[0].current);
                            stock_ok = true;
                        }
                        (void)stock_ok;
                        std::size_t a_committed = 0;
                        if (auto* ar =
                                fb::FbCudaAllocator::instance().arena(d))
                            a_committed = ar->space_stats().committed;
                        // The verdict clause is CONDITIONAL now — the old
                        // line asserted "died on an INTERNAL cudaMalloc"
                        // unconditionally, at driver-free values up to
                        // 2.7 GiB.
                        spdlog::error(
                            "[gpu-{}] [fail-forensics] driver-free={} MiB / "
                            "{} MiB (query {}), stock reserved={} MiB "
                            "live={} MiB, arena committed={} MiB{}",
                            lane_.index(), fb >> 20, tb >> 20,
                            me == cudaSuccess ? "ok"
                                              : cudaGetErrorName(me),
                            s_resv >> 20, s_live >> 20, a_committed >> 20,
                            (me == cudaSuccess && (fb >> 20) < 512)
                                ? " — driver-free near 0: an out-of-arena "
                                  "consumer (workspace/plan/launch pool) "
                                  "likely starved"
                                : "");
                    } catch (const std::exception& fe) {
                        spdlog::error("[gpu-{}] [fail-forensics] state query "
                                      "itself failed: {}",
                                      lane_.index(), fe.what());
                    }
                    }   // cuda_class
                }
                // UNRECOVERABLE OOM on a STAGE: re-pool it rather than cascade-failing the
                // job. In-place retry (and with_oom_recovery's drain/evict/teardown ladder)
                // has already failed on THIS card, but the stage's working set very likely
                // fits a card that isn't in this state — and its inputs are still held in the
                // take_or_cached cache, so another GPU can run it without re-running any
                // producer. Only when the requeue budget is spent does the job fail out to
                // the bot, exactly as before. Jobs (atomic) have no pool to return to.
                bool requeued = false;
                // RE-SAMPLED HERE, after the retry ladder: a card that flipped
                // Offline DURING this lane's retries (a peer's sticky fault
                // landing mid-ladder) would otherwise keep the peer's text as
                // this job's own fault. The solo offender is unaffected — its
                // own offline gate runs below this point (round-9 audit).
                if (!cls_dead &&
                    lane_.card().power_status() == Gpu::Power::Offline &&
                    (cls_oom || cls_byte_gate || cuda_text(cls_msg))) {
                    spdlog::warn("[gpu-{}] card went offline during this work's "
                                 "retries ({}) — treated as a dead-card bounce: {}",
                                 lane_.index(), lane_.card().offline_reason(),
                                 cls_msg.substr(0, std::min<std::size_t>(cls_msg.size(), 200)));
                    cls_dead = true;
                }
                std::string fail_msg = cls_msg;
                // A stage whose LAST failure was a device fault is in the
                // same position as a dead-card stage: its cached inputs sit
                // on a card whose context is poisoned, and migrating them
                // would fault the next card too. Same rule: bounce, never
                // re-queue locally. The offline gate below still runs.
                const bool cls_fault = !cls_oom && !cls_dead &&
                    (foxburrow::classify_error(cls_msg) == foxburrow::ErrorClass::GpuFault
                     || foxburrow::is_sticky_gpu_fault(cls_msg));
                if (oom_origin || cls_oom || cls_dead) {
                    // A DEAD CARD'S STAGE IS NEVER RE-QUEUED LOCALLY. Its
                    // cached inputs are tensors on the dying device, and
                    // take_or_cached on the next card synchronises that
                    // device's stream to migrate them — a sticky fault on a
                    // HEALTHY card, which the offline gate then bricks too
                    // (round-7 audit). It bounces as capacity below, so the
                    // bot re-routes the whole job with fresh inputs.
                    if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w);
                        sp && !cls_dead && !cls_fault) {
                        // Every stage caches its consumed inputs (take_or_cached), so a
                        // re-queue to ANOTHER card is always safe — the cache migrates
                        // via a host round-trip (pageable; no P2P on the fleet, and
                        // take_or_cached's migration path is not the pinned ring). Remember the
                        // card that starved us so the retry does not come straight back
                        // here: this card is the warmest one for the stage (it just
                        // loaded the model), so the placer would re-pick it, OOM again,
                        // and burn the whole budget on one card in seconds.
                        (*sp)->note_oom_device(lane_.card().cuda_index());
                        requeued = WorkQueue::instance().requeue_stage((*sp)->id());
                        if (!requeued)
                            spdlog::error("[gpu-{}] OOM: stage {} exhausted its re-queue budget "
                                          "({} attempts) — reassigning the job (capacity)",
                                          lane_.index(), (*sp)->id(), Stage::kMaxRequeues);
                    }
                    // RUNTIME OOM the local ladder could not seat. The admission gate
                    // admitted this job, so it is NOT structurally over-size (that is
                    // caught earlier and classified oom_hard) — the OOM is transient
                    // co-residency/fragmentation on THIS card right now. Bounce the
                    // whole job back to the bot as CAPACITY so it re-routes fresh
                    // (fresh inputs, another card or a moment later), instead of
                    // terminalising a job the user would never see finish. This is the
                    // "reject, never lose the work" rule applied to the OOM path — the
                    // co-residency deaths (run228/230) become reassignments.
                    if (!requeued)
                    {
                        // ONLY A CAPACITY CONDITION IS REWRITTEN AS CAPACITY. A
                        // dead card (context abandoned, nothing job-attributable)
                        // and a genuine OOM both re-route cleanly. A sticky or
                        // hardware FAULT keeps its own text: on the wire that is
                        // ParamInvalid (one job dies, burrow stays up) or
                        // GpuFault (burrow-down) — and the runner's own offline
                        // gate documents why: labelling a job-attributable fault
                        // as capacity gave it a cap-exempt walk across the fleet,
                        // bricking one card per hop (round-8 audit). Likewise any
                        // other terminal class raised during the retry keeps its
                        // class instead of fifteen capacity re-routes.
                        if (cls_dead)
                            fail_msg = "capacity: this card's CUDA context died "
                                       "(arena abandoned) — reassign to another burrow";
                        else if (cls_oom)
                            fail_msg = "capacity: card could not seat this stage now "
                                       "(transient co-residency/fragmentation) — "
                                       "reassign to another burrow";
                        // else: cls_msg stands (fault / terminal), true class.
                    }
                }
                if (!requeued) {
                    if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                        WorkQueue::instance().on_job_failed(**jp, fail_msg);
                    } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                        WorkQueue::instance().on_stage_failed((*sp)->id(), fail_msg);
                    }
                }
                lane_.card().record_error();
                // The drop-all-pipelines backstop is gone. It existed because
                // the failing work's own model stayed resident -- the recovery
                // keep-set protected it -- and might BE the footprint, so the
                // re-queued job would OOM identically and the card could wedge.
                //
                // That was a consequence of protection being a POLICY the
                // teardown had to be argued out of. It is a fact now: the model
                // is pinned while its stage runs and unpinned the moment the
                // stage ends, so by the time this handler is reached nothing is
                // protecting it any more and the ordinary path can displace it.
                if (cls_oom) {
                    // No "ALLOCATOR failure" verdict here any more: this
                    // handler cannot see whether reserve actually observed
                    // room (reserve_stage_run now refuses when it does not),
                    // and the old wording sent the 2026-08-31 pin-leak
                    // investigation chasing the event-retirement machinery
                    // when the bytes were simply pinned. State the facts.
                    spdlog::warn("[gpu-{}] OOM mid-stage; the re-queued run "
                                 "will displace whatever is left unpinned",
                                 lane_.index());
                }
                // #66 + B3: take THIS card offline when the fault means the card itself is bad. Two cases:
                //   • a genuine HARDWARE fault (device-lost / ECC / Xid / driver / PCIe → classify_error
                //     == GpuFault): the bot also MarkBurrowDowns the whole burrow on the GpuFault result.
                //   • a STICKY context-corrupting CUDA fault (illegal memory access / device-side assert /
                //     misaligned / unspecified launch failure / launch timeout → is_sticky_gpu_fault):
                //     classify_error reports these as ParamInvalid on the WIRE, so the bot fails just the
                //     one job and leaves the burrow UP (no MarkBurrowDown, no cap-exempt re-queue that
                //     would WALK a deterministically-faulting input across the fleet, offlining card after
                //     card). But the card's primary context is now poisoned, so if we DON'T offline it here
                //     it stays Online, idle-preferred, and terminally eats every subsequent job (the
                //     blackhole, audit B3).
                // HARDWARE → go_offline ANNOUNCED (publishes GpuOffline → the bot MarkBurrowDowns the whole
                // burrow; also redundantly triggered by the GpuFault result) + a recovery probe (a transient
                // hardware glitch can re-online via a passing 16 MiB alloc test). STICKY context fault →
                // go_offline LOCAL-ONLY (announce=false): the bot already fails just the one job via the
                // ParamInvalid result, so we must NOT down/flap the whole burrow or cap-exempt-re-queue
                // (which would WALK a deterministically-faulting input across the fleet) — only exclude the
                // bricked card from the local scheduler so it stops eating jobs (the blackhole). No probe
                // for sticky: a poisoned primary context can't recover in-process (a cudaDeviceReset /
                // worker-recycle is the noted follow-on), so probing is futile; a rare false-positive sticky
                // offline simply recovers on the next daemon restart. Never on OOM (its own evict-retry path
                // above) or an unclassified error.
                // ON THE LAST FAILURE (cls_msg), never the first `e`: a first
                // OOM whose hard-evict retry died with an illegal-address
                // fault left the card Online and idle-preferred, because this
                // gate tested the OOM and never saw the fault.
                if (!cls_oom
                    && (foxburrow::classify_error(cls_msg) == foxburrow::ErrorClass::GpuFault
                        || foxburrow::is_sticky_gpu_fault(cls_msg))) {
                    const bool hardware =
                        (foxburrow::classify_error(cls_msg) == foxburrow::ErrorClass::GpuFault);
                    spdlog::error("[gpu-{}] {} fault — taking GPU offline{}: {}",
                                  lane_.index(), hardware ? "HARDWARE" : "sticky-context",
                                  hardware ? " (announced + recovery probe)" : " (local-only, no broadcast)",
                                  cls_msg);
                    // Same latch the fences set themselves, taken here
                    // because this lane may have thrown from outside any
                    // guard: expired slots (shed/evicted components) holding
                    // this card's events would otherwise be destroyed
                    // unparked by the guard's sweep from any thread. The
                    // recovery probe's go_online clears it on the hardware
                    // path (round-9 audit).
                    foxburrow::poison_device(lane_.card().cuda_index());
                    lane_.card().go_offline(std::string("lane_fault: ") + cls_msg, /*announce=*/hardware);
                    if (hardware) {
                        lane_.card().start_recovery_probe(/*probe_interval_s=*/30);
                    } else {
                        // E#66 (operator clarity): a sticky context fault poisons the device's primary CUDA
                        // context, which CANNOT be cleared in-process (cudaDeviceReset would corrupt
                        // libtorch's caching allocator). The card therefore stays OFFLINE until foxburrowd is
                        // restarted, which fully recovers it; the burrow keeps serving on its other GPUs.
                        spdlog::error("[gpu-{}] OPERATOR ACTION: this GPU is offline until foxburrowd is "
                                      "restarted (a sticky CUDA context fault can't be cleared in-process).",
                                      lane_.index());
                        // NO last-card _Exit here (r-dc audit N1/N5): on a
                        // one-card host that made ANY sticky offline an
                        // immediate whole-burrow exit, and _Exit skips the
                        // SIGTERM job-requeue path — the bot's
                        // WORKER_UNAVAILABLE loop is unbounded (no retry
                        // charge, no armed breaker). A wedged one-card
                        // burrow is the operator's call, loudly logged.
                    }
                }
            }
        } catch (...) {
            spdlog::error("[gpu-{}] runner: work failed with unknown exception",
                          lane_.index());
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                WorkQueue::instance().on_job_failed(**jp, "unknown");
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                WorkQueue::instance().on_stage_failed((*sp)->id(), "unknown");
            }
            lane_.card().record_error();
        }
        // Work is done (or failed) — this GPU is no longer executing it, so stop
        // the crash handlers attributing a later death to a finished stage.
        foxburrow::crash::clear(lane_.index());
        // Torch ownership ends with the work, success and failure alike — the
        // ledger's mutual-torch protection only guards a LIVE beneficiary.
        // Both variants: atomic Jobs hold grants too (RT-2 — the Job-side
        // grant previously leaked until the ≤5s sweep).
        if (auto* spt = std::get_if<std::shared_ptr<Stage>>(&w); spt && *spt)
            foxburrow::TorchLedger::instance().release(
                lane_.card().cuda_index(), (*spt)->job_id());
        else if (auto* jpt = std::get_if<std::shared_ptr<Job>>(&w); jpt && *jpt)
            foxburrow::TorchLedger::instance().release(
                lane_.card().cuda_index(), (*jpt)->id());

        // FRAGMENTATION CONTROL REMOVED (allocator rewrite, G10).
        //
        // This block used to walk the default pool at every job boundary,
        // publish AllocatorFragmented on a high trapped-vs-releasable ratio,
        // and escalate to a full hard_teardown of the card. All three rest on a
        // premise that stops being true the moment foxburrow owns the arena:
        // that memory we cannot get back is evidence of fragmentation.
        //
        // Under one carved arena the walk INVERTS. A segment with
        // 0 < allocated < total contributes its whole remainder to `trapped`
        // and only a fully-free segment counts as `releasable`, so a single
        // always-partially-allocated arena reports trapped = the entire free
        // arena and releasable = 0 permanently. That pins the ratio near 1.0
        // and schedules a hard_teardown at EVERY job boundary on a perfectly
        // healthy card -- a destructive running system rather than a compile
        // break, which is why this deletion is sequenced with the carve and not
        // after it.
        //
        // Nothing replaces it. Fragmentation is now handled by construction:
        // one driver allocation that is never returned (no segments to strand),
        // scratch and weights that cannot interleave, and lane bands reset to
        // empty at every stage boundary so nothing accumulates across stages.
        lane_.clear_active_model();
        clear_stage_load_context();
        foxburrow::set_current_stage_ctx(nullptr);
        lane_.set_ready();
    }
}

}  // namespace foxburrow
