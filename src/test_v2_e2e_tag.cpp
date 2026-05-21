// test_v2_e2e_tag — end-to-end proof of life for the v2 architecture.
//
// Stands up the FULL v2 plumbing (EventBus + Gpus + Models +
// DemandTracker + PinnedHostCache + WorkQueue + SchedulerDriver +
// per-GPU runners), submits a TagJob carrying a real image, and
// waits for its JobResult to be populated. Prints the resulting
// tag JSON.
//
// Usage:
//   ./test_v2_e2e_tag <image_path> [tagger_name=JTP-3]
//
// What this proves:
//   - WorkQueue::submit publishes JobSubmitted on the bus.
//   - SchedulerDriver wakes, calls Scheduler::place(*job), gets a
//     Placement back, pushes the job onto the chosen runner's inbox.
//   - GpuRunner pops the job, sets Gpu busy, calls Job::run(gpu),
//     marks Done, calls WorkQueue::on_job_complete.
//   - TagJob::run delegates to the legacy run_tag() entry point —
//     same load path the v1 daemon uses today, now reached through
//     the v2 scheduler.
//   - The JobResult is populated with content_type="application/json"
//     and bytes = the tag JSON.

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/event_bus.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/models.hpp"
#include "foxburrow/models/aux_models.hpp"
#include "foxburrow/pinned_host_cache.hpp"
#include "foxburrow/pinned_slot_pool.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/scheduler_driver.hpp"
#include "foxburrow/v2/work_queue.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "usage: %s <image_path> [tagger_name=JTP-3]\n", argv[0]);
        return 2;
    }
    const std::string image_path  = argv[1];
    const std::string tagger_name = argc >= 3 ? argv[2] : "JTP-3";

    // Load image bytes
    std::ifstream f(image_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", image_path.c_str());
        return 3;
    }
    std::vector<std::uint8_t> img(
        (std::istreambuf_iterator<char>(f)),
        std::istreambuf_iterator<char>());
    if (img.empty()) {
        std::fprintf(stderr, "image empty\n");
        return 3;
    }
    spdlog::info("e2e: loaded {} bytes from {}", img.size(), image_path);

    // Pinned pool init (TaggerCache loads via the pool).
    foxburrow::init_global_pinned_pools(
        /*large_slot*/  8ull * 1024 * 1024 * 1024, /*large_num*/ 1,
        /*medium_slot*/ 2ull * 1024 * 1024 * 1024, /*medium_num*/ 2);

    // Tagger dirs.
    foxburrow::global_tagger_cache().set_dirs({
        "/home/makefoxbot/dev/foxburrow-cpp/models/taggers"});

    // EventBus, Gpus, Models.
    foxburrow::EventBus bus;
    foxburrow::Gpus::init(bus);
    foxburrow::Models::init();
    foxburrow::TaggerModel::register_factory();

    // DemandTracker + PinnedHostCache.
    foxburrow::DemandTracker::instance().attach(bus);
    foxburrow::PinnedHostCache::instance().attach(
        bus, &foxburrow::DemandTracker::instance());

    // WorkQueue + driver.
    foxburrow::v2::WorkQueue::instance().attach(bus);
    foxburrow::StageBus stage_bus;
    foxburrow::v2::SchedulerDriver driver(bus, stage_bus);
    driver.start();

    // Submit job.
    foxburrow::ModelRef tagger_ref{
        foxburrow::ModelFamily::Unknown,
        foxburrow::ModelSubkind::Tagger,
        tagger_name};
    auto job = std::make_shared<foxburrow::v2::TagJob>(
        "e2e-tag-1", tagger_ref, img, /*threshold*/ 0.2, /*top_k*/ 50);

    foxburrow::v2::WorkQueue::instance().submit(job);
    bus.flush();
    spdlog::info("e2e: submitted job {} (kind=tag)", job->id());

    // Poll for completion. Tagger load can take 1-2 s on cold cache;
    // forward is sub-second.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto st = job->state();
        if (st == foxburrow::v2::JobState::Done ||
            st == foxburrow::v2::JobState::Failed ||
            st == foxburrow::v2::JobState::Cancelled) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    const auto st = job->state();
    if (st == foxburrow::v2::JobState::Done) {
        const auto& r = job->result();
        std::printf("\n=== v2 TagJob DONE ===\n");
        std::printf("content_type: %s\n", r.content_type.c_str());
        std::printf("body (%zu bytes):\n%s\n",
                    r.bytes.size(),
                    std::string(r.bytes.begin(), r.bytes.end()).c_str());
        driver.stop();
        foxburrow::PinnedHostCache::instance().detach();
        foxburrow::DemandTracker::instance().detach();
        foxburrow::v2::WorkQueue::instance().detach();
        return 0;
    }
    if (st == foxburrow::v2::JobState::Failed) {
        std::fprintf(stderr, "v2 TagJob FAILED: %s\n",
                     job->error_message().c_str());
        driver.stop();
        return 1;
    }
    std::fprintf(stderr, "v2 TagJob TIMEOUT (state=%d)\n", static_cast<int>(st));
    driver.stop();
    return 1;
}
