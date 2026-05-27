#include "foxburrow/gpu_runner.hpp"

#include "foxburrow/numa.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/vram_registry.hpp"
#include "foxburrow/work_queue.hpp"

#include <chrono>

#include <spdlog/spdlog.h>
#include <torch/torch.h>

namespace foxburrow {

GpuRunner::GpuRunner(Gpu& gpu, foxburrow::StageBus& bus)
    : gpu_(gpu), bus_(bus), thread_([this] { loop(); }) {}

GpuRunner::~GpuRunner() {
    shutdown();
    if (thread_.joinable()) thread_.join();
}

void GpuRunner::push(Work w) {
    {
        std::lock_guard lk(mu_);
        inbox_.push(std::move(w));
    }
    gpu_.bump_pending(+1);
    cv_.notify_one();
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
    const int node = gpu_.cpu_numa_node();
    if (node >= 0 && numa::bind_thread_to_node(node)) {
        spdlog::info("[gpu-{}] runner thread bound to NUMA node {}",
                     gpu_.index(), node);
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
            inbox_.pop();
        }
        gpu_.bump_pending(-1);
        gpu_.set_busy();
        // Record the checkpoint this unit of work is on so the status frame can
        // expose "GPU is loading model M" (active_model + not-yet-resident) to
        // the bot's cold-load scheduler. Cleared in finally below.
        {
            std::string m;
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w))
                m = (*jp)->primary_model().label;
            else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w))
                m = (*sp)->model_ref().label;
            gpu_.set_active_model(std::move(m));
        }
        // Inference-only — every Job/Stage runs without autograd. Z-Image
        // and Flux2 paths added NoGradGuard internally; SDXL did not, and
        // the missing guard turned tile=96 batch=4 SDXL VAE decodes
        // (predicted peak 2.8 GiB) into 14+ GiB autograd-graph blowups
        // that OOM'd 16 GiB cards. Guarding at the runner means every
        // family + every helper (ESRGAN, bgremove, tagging, ...) inherits
        // no-grad mode without each call site having to remember.
        torch::NoGradGuard no_grad;
        try {
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                auto& job = **jp;
                job.set_state(JobState::Running);
                WorkQueue::instance().on_job_started(job.id(), gpu_.index());
                job.run(gpu_);
                // run() populates JobResult and (typically) sets state
                // to Done. Always route through WorkQueue::on_job_complete
                // so the JobDone event is published exactly once,
                // regardless of whether run() pre-marked Done.
                WorkQueue::instance().on_job_complete(
                    job.id(), JobResult{job.result()});
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                auto& stage = **sp;
                stage.set_state(StageState::Running);
                WorkQueue::instance().on_stage_started(stage.id(), gpu_.index());
                const auto t0 = std::chrono::steady_clock::now();
                stage.run(gpu_, bus_);
                const auto t1 = std::chrono::steady_clock::now();
                const double dur_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                // Per-stage timing histogram (TrafficStats op_tag series)
                // — drives /api/v1/status's per-op p50/p95/p99 breakdown
                // (PLAN.md Step 2.L).
                spdlog::info("[gpu-{}] stage {} done in {:.0f}ms",
                             gpu_.index(), stage.op_tag(), dur_ms);
                global_traffic_stats().on_stage_complete(stage.op_tag(), dur_ms);
                WorkQueue::instance().on_stage_complete(stage.id());
            }
        } catch (const std::exception& e) {
            spdlog::error("[gpu-{}] runner: work failed: {}",
                          gpu_.index(), e.what());
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                WorkQueue::instance().on_job_failed(
                    (*jp)->id(), e.what());
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                WorkQueue::instance().on_stage_failed(
                    (*sp)->id(), e.what());
            }
            gpu_.record_error();
        } catch (...) {
            spdlog::error("[gpu-{}] runner: work failed with unknown exception",
                          gpu_.index());
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                WorkQueue::instance().on_job_failed((*jp)->id(), "unknown");
            } else if (auto* sp = std::get_if<std::shared_ptr<Stage>>(&w)) {
                WorkQueue::instance().on_stage_failed((*sp)->id(), "unknown");
            }
            gpu_.record_error();
        }
        // After each unit of work, probe the caching allocator for
        // accumulated fragmentation. This is the producer for the
        // AllocatorFragmented event (events.hpp). The probe is cheap
        // (one DeviceStats read); only publishes when the ratio crosses
        // the threshold. Subscribers in http_server forward to the
        // gpus/status WS topics for operator visibility; the actual
        // hard_teardown reaction is already handled lazily by the
        // existing with_oom_recovery path next time pressure is felt.
        if (auto* reg = vram_registry_for(gpu_.device())) {
            reg->check_and_publish_fragmentation();
        }
        gpu_.clear_active_model();
        gpu_.set_ready();
    }
}

}  // namespace foxburrow
