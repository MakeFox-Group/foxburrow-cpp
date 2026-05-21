#include "foxburrow/v2/gpu_runner.hpp"

#include "foxburrow/v2/work_queue.hpp"

#include <spdlog/spdlog.h>

namespace foxburrow::v2 {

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
        gpu_.set_busy();
        try {
            if (auto* jp = std::get_if<std::shared_ptr<Job>>(&w)) {
                auto& job = **jp;
                job.set_state(JobState::Running);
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
                stage.run(gpu_, bus_);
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
        gpu_.set_ready();
    }
}

}  // namespace foxburrow::v2
