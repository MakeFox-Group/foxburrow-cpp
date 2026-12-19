#include "foxburrow/card_lock.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/lane.hpp"
#include <cuda_runtime.h>
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/owned_tasks.hpp"
#include "foxburrow/scheduler_driver.hpp"
#include <boost/property_tree/ini_parser.hpp>
#include <barrier>
#include <future>
#include <iostream>

using namespace foxburrow;
using namespace std::chrono_literals;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
class ProbeJob final : public Job {
public:
    explicit ProbeJob(std::string id) : Job(std::move(id), JobKind::Tag, SchedulingClass::Tag) {}
    ModelRef primary_model() const override { return {}; }
    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx&) override { return {}; }
};
class ProbeStage final : public Stage {
public:
    explicit ProbeStage(const JobId& job, bool dependent = false)
        : Stage(job, "completion_probe", SchedulingClass::Tag, {}) {
        if (dependent) declare_after({0, 0, {}});
    }
    std::vector<ContentKey> keep_set(const Gpu&) const override { return {}; }
    void run(Lane&, StageBus&) override {}
};

int main(int argc, char** argv) {
    if (argc != 3 || std::string(argv[1]) != "--config") return 2;
    try {
        boost::property_tree::ptree config;
        boost::property_tree::read_ini(argv[2], config);
        const auto hold = std::chrono::milliseconds(config.get<int>("lifetime.hold_ms"));
        const int rounds = config.get<int>("lifetime.rounds");
        check(hold.count() > 0 && rounds > 0, "test configuration must be positive");
        // Two execution lanes for the migration case: a lane is a slot of a real card (lane.hpp), so the
        // check takes card 0 as the ownership check does.
        foxburrow::hold_card_for_tool(0);   // (one process per card, before anything here touches it)
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, 0) == cudaSuccess, "CUDA device 0 enumerable");
        EventBus bus;
        Gpu card(0, "job-lifetime-check-0", props.name, props, &bus);
        Lane lane7(7, card, 0, 1), lane8(8, card, 0, 1);
        auto& queue = WorkQueue::instance();
        queue.set_accepting(true);
        auto old = std::make_shared<ProbeJob>("reused");
        queue.submit(old);
        auto old_stage = std::make_shared<ProbeStage>(old->id());
        check(queue.admit_stage_dag(*old, {old_stage}), "old DAG admitted");
        old_stage->set_job_result(JobResult{{1}, "image/png", {}, 0, {}});
        check(queue.cancel(*old), "old attempt cancelled");
        auto replacement = std::make_shared<ProbeJob>(old->id());
        queue.submit(replacement);
        check(!queue.cancel(*old), "old cancellation cannot mutate replacement");
        queue.on_stage_complete(old_stage->id());
        queue.on_job_complete(*old, JobResult{{2}, "image/png", {}, 0, {}});
        queue.on_job_failed(*old, {foxburrow::ErrorReason::Invariant, "late old error"});
        check(queue.get_job_for_stage(old_stage->id()) == nullptr, "old stage cannot resolve replacement");
        check(replacement->state() == JobState::Queued && replacement->result().bytes.empty(),
              "old completion cannot mutate replacement");

        auto first = std::make_shared<ProbeStage>(replacement->id());
        auto final = std::make_shared<ProbeStage>(replacement->id(), true);
        check(queue.admit_stage_dag(*replacement, {first, final}), "replacement DAG admitted");
        first->set_state(StageState::Running);
        check(final->state() == StageState::Pending, "consumer waits for committed producer");
        queue.on_stage_complete(first->id());
        check(final->state() == StageState::Ready, "producer completion releases consumer");
        final->set_state(StageState::Running);
        final->set_job_result(JobResult{{5}, "image/png", {}, 0, {}});
        check(final->state() == StageState::Running && replacement->result().bytes.empty(),
              "prepared payload does not publish premature success");
        queue.on_stage_complete(final->id());
        check(final->state() == StageState::Done && replacement->state() == JobState::Done,
              "completion commits final stage and payload");
        const auto result = replacement->result();
        check(result.bytes == std::vector<std::uint8_t>{5}, "deferred result delivered");
        queue.on_stage_complete(final->id());
        check(replacement->result().revision == result.revision, "duplicate completion cannot replace result");
        check(!queue.release_result(replacement->id(), 0), "zero revision refused");
        check(queue.release_result(replacement->id(), result.revision), "exact result acknowledgement releases payload");
        check(!queue.release_result(replacement->id(), result.revision), "repeated acknowledgement refused");

        auto migrating = std::make_shared<ProbeJob>("offline-migration");
        queue.submit(migrating);
        auto source = std::make_shared<ProbeStage>(migrating->id());
        auto destination = std::make_shared<ProbeStage>(migrating->id(), true);
        check(queue.admit_stage_dag(*migrating, {source, destination}), "migration DAG admitted");
        check(queue.assign_stage(*source, lane7, 1), "source inbox assigned");
        const auto old_placement = queue.jobs_on_execution_lane(7);
        check(old_placement.size() == 1 && old_placement.front() == migrating,
              "offline snapshot includes assigned work before start event");
        source->set_state(StageState::Running);
        queue.on_stage_complete(source->id());
        check(queue.assign_stage(*destination, lane8, 2), "destination inbox assigned");
        check(queue.jobs_on_execution_lane(7).empty(), "completed stage no longer owns old lane");
        check(!queue.cancel(*old_placement.front(), 7), "old lane cannot cancel migrated work");
        check(queue.cancel(*migrating, 8), "current lane cancels its actual attempt");

        auto cancelled = std::make_shared<ProbeJob>("cancel-before-barrier");
        queue.submit(cancelled);
        auto cancelled_stage = std::make_shared<ProbeStage>(cancelled->id());
        check(queue.admit_stage_dag(*cancelled, {cancelled_stage}), "cancellation DAG admitted");
        cancelled_stage->set_state(StageState::Running);
        cancelled_stage->set_job_result(JobResult{{7}, "image/png", {}, 0, {}});
        check(queue.cancel(*cancelled), "active attempt cancelled");
        queue.on_stage_complete(cancelled_stage->id());
        check(cancelled->state() == JobState::Cancelled && cancelled->result().bytes.empty(),
              "cancellation before completion suppresses prepared result");

        auto failed = std::make_shared<ProbeJob>("failed-barrier");
        queue.submit(failed);
        auto failed_stage = std::make_shared<ProbeStage>(failed->id());
        check(queue.admit_stage_dag(*failed, {failed_stage}), "failure DAG admitted");
        failed_stage->set_state(StageState::Running);
        failed_stage->set_job_result(JobResult{{8}, "image/png", {}, 0, {}});
        queue.on_stage_failed(failed_stage->id(),
                              {foxburrow::ErrorReason::Invariant, "producer completion failed"});
        queue.on_stage_complete(failed_stage->id());
        check(failed->state() == JobState::Failed && failed->result().bytes.empty(),
              "failed completion suppresses prepared result");

        for (int index = 0; index < rounds; ++index) {
            ProbeJob job("terminal-race");
            job.set_state(JobState::Running);
            auto held = std::make_shared<int>(1);
            job.add_hold(held);
            std::barrier start(4);
            std::thread done([&] { start.arrive_and_wait(); job.set_state(JobState::Done); });
            std::thread cancel([&] { start.arrive_and_wait(); job.set_state(JobState::Cancelled); });
            std::thread fail([&] { start.arrive_and_wait(); job.set_state(JobState::Failed); });
            start.arrive_and_wait();
            done.join(); cancel.join(); fail.join();
            const auto stamp = job.timings().completed_at;
            check(held.use_count() == 1, "terminal transition releases holds");
            check(!job.set_state(JobState::Running), "terminal job cannot restart");
            job.set_state(JobState::Done);
            check(job.timings().completed_at == stamp, "terminal timestamp remains stable");
        }
        std::promise<void> started, release;
        auto ready = release.get_future().share();
        auto tasks = std::make_unique<OwnedTasks>();
        tasks->start([&] { started.set_value(); ready.wait(); });
        started.get_future().wait();
        auto destroying = std::async(std::launch::async, [&] { tasks.reset(); });
        const bool waited = destroying.wait_for(hold) == std::future_status::timeout;
        release.set_value();
        destroying.get();
        check(waited, "owned task destruction waits for completion");
        EventBus events;
        StageBus stage_bus;
        SchedulerDriver driver(events, stage_bus);
        check(driver.try_begin_warm(true), "warm permit granted");
        auto stopping = std::async(std::launch::async, [&] { driver.stop(); });
        const bool warm_waited = stopping.wait_for(hold) == std::future_status::timeout;
        driver.end_warm();
        stopping.get();
        check(warm_waited, "driver shutdown waits for a granted warm");
        check(!driver.try_begin_warm(true), "shutdown closes warm admission");
        std::cout << "job lifetime checks: PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
