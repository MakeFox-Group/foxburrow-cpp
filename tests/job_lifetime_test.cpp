using namespace foxburrow;
using namespace std::chrono_literals;

class ProbeJob final : public Job {
public:
    explicit ProbeJob(std::string id) : Job(std::move(id), JobKind::Tag, SchedulingClass::Tag) {}
    ModelRef primary_model() const override { return {}; }
    std::size_t expected_vram_cost(const Gpu&) const override { return 0; }
    bool decomposes() const override { return false; }
};

int main() {
    // A blocked old runner resumes after cancellation and an actual submit of
    // a replacement. Its successful and failed callbacks must both be ignored.
    EventBus events;
    WorkQueue queue;
    queue.bus_ = &events;
    auto old = std::make_shared<ProbeJob>("reused");
    queue.submit(old);
    std::barrier barrier(2);
    std::thread runner([&] {
        barrier.arrive_and_wait();
        barrier.arrive_and_wait();
        queue.on_job_complete(*old, JobResult{{1, 2, 3}, "image/png"});
        queue.on_job_failed(*old, "old failure");
    });
    barrier.arrive_and_wait();
    old->set_state(JobState::Cancelled);
    auto replacement = std::make_shared<ProbeJob>("reused");
    queue.submit(replacement);
    assert(replacement->attempt_id() != old->attempt_id());
    barrier.arrive_and_wait();
    runner.join();
    assert(queue.jobs_.at("reused") == replacement);
    assert(replacement->state() == JobState::Queued);
    assert(replacement->result().bytes.empty());
    assert(replacement->error_message().empty());
    assert(events.done.empty() && events.failed.empty());

    // An old stage must not resolve the replacement even before its new DAG
    // is admitted. The stage completion helper repeats identity validation.
    queue.stages_["reused#0"] = {std::make_shared<Stage>(), old};
    assert(!queue.get_job_for_stage("reused#0"));
    queue.on_stage_job_complete("reused#0", JobResult{{4}, "image/png"});
    assert(replacement->state() == JobState::Queued);
    queue.stages_["reused~1#0"] = {std::make_shared<Stage>(), replacement};
    assert(queue.get_job_for_stage("reused~1#0") == replacement);
    queue.on_stage_job_complete("reused~1#0", JobResult{{5}, "image/png"});
    assert(replacement->state() == JobState::Done);
    assert(events.done == std::vector<std::uint64_t>{replacement->attempt_id()});

    // Result versions survive delayed/repeated acknowledgements across ID
    // reuse. A live job's bytes also cannot be released before completion.
    auto first_result = replacement->result();
    assert(first_result.revision != 0);
    assert(!queue.release_result("reused", 0));
    assert(queue.release_result("reused", first_result.revision));
    assert(!queue.release_result("reused", first_result.revision));
    auto retry = std::make_shared<ProbeJob>("reused");
    queue.submit(retry);
    retry->set_result(JobResult{{9, 8}, "image/png", first_result.revision});
    auto live_result = retry->result();
    assert(live_result.revision != first_result.revision);
    assert(!queue.release_result("reused", live_result.revision));
    queue.on_job_complete(*retry, retry->result());
    const auto new_result = retry->result();
    assert(new_result.revision != live_result.revision);
    assert(!queue.release_result("reused", first_result.revision));
    assert(!queue.release_result("reused", live_result.revision));
    assert(retry->result().bytes == new_result.bytes);
    assert(queue.release_result("reused", new_result.revision));
    assert(retry->result_meta().content_type == "image/png");
    assert(events.released.back() == retry->attempt_id());

    // Competing terminal writers and reaper-like readers use the actual Job
    // methods. The winning timestamp never changes after terminal publication.
    for (int i = 0; i < 300; ++i) {
        ProbeJob job("state");
        job.set_state(JobState::Running);
        auto hold = std::make_shared<int>(1);
        job.add_hold(hold);
        assert(hold.use_count() == 2);
        std::barrier start(4);
        std::atomic<bool> writers_done{false};
        std::thread done([&] { start.arrive_and_wait(); job.set_state(JobState::Done); });
        std::thread cancel([&] { start.arrive_and_wait(); job.set_state(JobState::Cancelled); });
        std::thread fail([&] { start.arrive_and_wait(); job.set_state(JobState::Failed); });
        std::thread reader([&] {
            while (!writers_done.load()) {
                auto state = job.state();
                auto t = job.timings();
                if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
                    assert(t.completed_at >= t.started_at && t.completed_at.time_since_epoch().count() != 0);
            }
        });
        start.arrive_and_wait();
        done.join(); cancel.join(); fail.join();
        writers_done.store(true); reader.join();
        const auto completed = job.timings().completed_at;
        assert(hold.use_count() == 1);
        assert(!job.set_state(JobState::Running));
        job.set_state(JobState::Done);
        job.set_state(JobState::Failed);
        job.set_state(JobState::Cancelled);
        assert(job.timings().completed_at == completed);
        job.add_hold(hold);
        assert(hold.use_count() == 1);
    }

    // Destruction must remain blocked until a held preparation task has
    // finished every access to its owner's storage. No timeout permits escape.
    std::promise<void> started, release, joining;
    auto released = release.get_future().share();
    std::atomic<bool> touched{false};
    auto tasks = std::make_unique<OwnedTasks>();
    tasks->start([&] { started.set_value(); released.wait(); touched.store(true); });
    started.get_future().wait();
    auto destroy = std::async(std::launch::async, [&] {
        joining.set_value();
        tasks.reset();
    });
    joining.get_future().wait();
    assert(destroy.wait_for(100ms) == std::future_status::timeout);
    assert(!touched.load());
    release.set_value();
    destroy.get();
    assert(touched.load());

    // Exercise the actual driver stop implementation, including a preparation
    // held beyond the retired 30-second timeout when the slow probe is enabled.
    std::promise<void> prep_started, prep_release, stop_started;
    auto prep_ready = prep_release.get_future().share();
    auto driver = std::make_unique<SchedulerDriver>();
    driver->runners_.push_back(7);
    auto* held_driver = driver.get();
    driver->prep_tasks_.start([&] {
        prep_started.set_value();
        prep_ready.wait();
        assert(held_driver->runners_.at(0) == 7);
        held_driver->wake();
    });
    prep_started.get_future().wait();
    auto driver_destroy = std::async(std::launch::async, [&] {
        stop_started.set_value();
        driver.reset();
    });
    stop_started.get_future().wait();
    const char* hold_env = std::getenv("FOXBURROW_LIFETIME_HOLD_MS");
    const auto hold_ms = std::chrono::milliseconds(hold_env ? std::stoll(hold_env) : 100);
    assert(driver_destroy.wait_for(hold_ms) == std::future_status::timeout);
    prep_release.set_value();
    driver_destroy.get();

    // A granted warm keeps the driver alive; stopping closes admission and
    // waits for the original permit even after an external lookup is cleared.
    SchedulerDriver warming;
    assert(warming.try_begin_warm(true));
    auto stop_warming = std::async(std::launch::async, [&] { warming.stop(); });
    while (!warming.stop_.load()) std::this_thread::yield();
    assert(!warming.try_begin_warm(true));
    assert(stop_warming.wait_for(100ms) == std::future_status::timeout);
    warming.end_warm();
    stop_warming.get();
    assert(warming.warm_in_flight_ == 0);

    // Rapid completions repeatedly exercise the finished-thread reap path.
    OwnedTasks repeated;
    std::atomic<int> completed{0};
    for (int i = 0; i < 100; ++i) repeated.start([&] { ++completed; });
    repeated.join();
    assert(completed == 100);
}
