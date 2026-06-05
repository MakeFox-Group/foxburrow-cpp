#include "foxburrow/scheduler_driver.hpp"

#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/work_queue.hpp"

#include <spdlog/spdlog.h>

#include <variant>

namespace foxburrow {

SchedulerDriver::SchedulerDriver(EventBus& events, foxburrow::StageBus& bus,
                                 std::chrono::seconds reap_ttl)
    : events_(events), bus_(bus), reap_ttl_(reap_ttl)
{
    if (Gpus::initialised()) {
        for (std::size_t i = 0; i < Gpus::instance().count(); ++i) {
            runners_.push_back(std::make_unique<GpuRunner>(
                Gpus::instance()[static_cast<int>(i)], bus_));
        }
    }
}

SchedulerDriver::~SchedulerDriver() {
    stop();
}

void SchedulerDriver::start() {
    auto wake_now = [this](const auto&) { wake(); };
    sub_job_submitted_ = events_.subscribe<JobSubmitted>(wake_now);
    sub_stage_ready_   = events_.subscribe<StageReady>(wake_now);
    sub_gpu_ready_     = events_.subscribe<GpuReady>(wake_now);
    sub_gpu_online_    = events_.subscribe<GpuOnline>(wake_now);
    thread_ = std::thread([this] { loop(); });
    spdlog::info("scheduler driver: started ({} runners)", runners_.size());
}

void SchedulerDriver::stop() {
    stop_.store(true, std::memory_order_release);
    wake();
    if (thread_.joinable()) thread_.join();
    if (sub_job_submitted_) events_.unsubscribe(sub_job_submitted_);
    if (sub_stage_ready_)   events_.unsubscribe(sub_stage_ready_);
    if (sub_gpu_ready_)     events_.unsubscribe(sub_gpu_ready_);
    if (sub_gpu_online_)    events_.unsubscribe(sub_gpu_online_);
    // Drain any dispatch already queued with our [this] wake callback so it
    // cannot run after `this` is destroyed (queued lambdas snapshot the
    // callback before unsubscribe and run regardless of later detach).
    events_.flush();
    sub_job_submitted_ = sub_stage_ready_ = sub_gpu_ready_ = sub_gpu_online_ = 0;
    runners_.clear();   // joins each runner thread
}

void SchedulerDriver::wake() {
    wake_pending_.store(true, std::memory_order_release);
    cv_.notify_one();
}

void SchedulerDriver::loop() {
    // Wake at least this often even with no events so reap_terminal() runs
    // on a steady cadence; real work still wakes us immediately via wake().
    constexpr std::chrono::seconds kReapInterval{5};
    while (!stop_.load(std::memory_order_acquire)) {
        {
            std::unique_lock lk(mu_);
            cv_.wait_for(lk, kReapInterval, [this] {
                return wake_pending_.exchange(false, std::memory_order_acq_rel)
                    || stop_.load(std::memory_order_acquire);
            });
            if (stop_.load(std::memory_order_acquire)) break;
        }

        auto& wq = WorkQueue::instance();

        // Composite Jobs that need decomposition into a Stage DAG.
        // Per ARCHITECTURE.md §1.7 + §1.8: when a Generate (composite)
        // Job is submitted, the scheduler calls the family's
        // StageDecomposer::decompose() and admits the resulting DAG to the
        // queue, then individual Stages become Ready and place() as
        // their inputs satisfy.
        for (auto& j : wq.jobs_needing_decomposition()) {
            std::shared_ptr<StageDecomposer> pipe;
            auto* gj = dynamic_cast<GenerateJob*>(j.get());
            if (gj) {
                pipe = StageDecomposerRegistry::instance().for_family(gj->family());
            }
            if (!pipe) {
                wq.on_job_failed(j->id(),
                    "no StageDecomposer registered for the job's family");
                continue;
            }
            try {
                StageDecomposerCtx ctx{j->id(), j->sched_class()};
                auto stages = pipe->decompose(*j, ctx);
                wq.admit_stage_dag(j->id(), std::move(stages));
                // Job moves from Queued to Running once stages are
                // admitted; the JobDone event fires when the final
                // stage marks the Job done.
                j->set_state(JobState::Running);
            } catch (const std::exception& e) {
                wq.on_job_failed(j->id(),
                    std::string("decompose failed: ") + e.what());
            }
        }

        // Atomic Jobs that need placement.
        for (auto& j : wq.jobs_needing_placement()) {
            auto decision = scheduler_.place(*j);
            if (auto* p = std::get_if<Placement>(&decision)) {
                j->set_state(JobState::Assigned);
                events_.publish(JobAssigned{j->id(), p->gpu_index});
                if (p->gpu_index >= 0
                    && p->gpu_index < static_cast<int>(runners_.size())) {
                    runners_[p->gpu_index]->push(j);
                } else {
                    wq.on_job_failed(j->id(),
                        "no runner for gpu " + std::to_string(p->gpu_index));
                }
            } else if (auto* r = std::get_if<RejectReason>(&decision)) {
                // Not placeable on this burrow. FAIL it immediately (no
                // delay, no silent drop) so makefoxsrv is told and can
                // re-route to a different burrow. on_job_failed publishes
                // JobFailed{error_class} which the bot consumes to re-queue.
                spdlog::warn("scheduler: job {} not placeable: {}",
                              j->id(), r->text);
                wq.on_job_failed(j->id(), r->text);
            }
        }

        // Stages whose inputs are satisfied.
        for (auto& s : wq.ready_stages()) {
            auto decision = scheduler_.place(*s);
            if (auto* p = std::get_if<Placement>(&decision)) {
                s->set_state(StageState::Assigned);
                events_.publish(StageAssigned{
                    s->id(), s->job_id(), p->gpu_index});
                if (p->gpu_index >= 0
                    && p->gpu_index < static_cast<int>(runners_.size())) {
                    runners_[p->gpu_index]->push(s);
                } else {
                    wq.on_stage_failed(s->id(),
                        "no runner for gpu " + std::to_string(p->gpu_index));
                }
            } else if (auto* r = std::get_if<RejectReason>(&decision)) {
                // Not placeable on this burrow. Fail the stage immediately;
                // on_stage_failed cascades to JobFailed so makefoxsrv re-routes
                // the whole job to a different burrow (no delay, no hang).
                spdlog::warn("scheduler driver: stage {} not placeable: {}",
                              s->id(), r->text);
                wq.on_stage_failed(s->id(), r->text);
            }
        }

        // Reclaim terminal jobs + their stages + StageBus slots once they
        // have aged past the metadata TTL (bounds jobs_/stages_/slots_).
        wq.reap_terminal(reap_ttl_);
        // Drop demand labels whose window has fully expired (bounds q_).
        DemandTracker::instance().prune_all();
    }
    spdlog::info("scheduler driver: stopped");
}

}  // namespace foxburrow
