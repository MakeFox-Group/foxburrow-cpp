// test_v2_scheduler — placement decisions on a real Gpus singleton.

#include "foxburrow/event_bus.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/scheduler.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <variant>

namespace {

int failures = 0;
#define EXPECT(cond)                                                        \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d  %s\n",                        \
                         __FILE__, __LINE__, #cond);                        \
        }                                                                   \
    } while (0)

bool has_cuda() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

using namespace foxburrow;
using namespace foxburrow::v2;

void test_place_atomic_job_picks_a_gpu() {
    EventBus bus;
    Gpus::reset_for_tests();
    Gpus::init(bus);

    Scheduler s;
    auto j = std::make_shared<TagJob>(
        "t1",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    auto d = s.place(*j);
    auto* p = std::get_if<Placement>(&d);
    EXPECT(p != nullptr);
    if (p) EXPECT(p->gpu_index >= 0);
}

void test_place_respects_pinned_gpu() {
    EventBus bus;
    Gpus::reset_for_tests();
    Gpus::init(bus);

    Scheduler s;
    auto j = std::make_shared<TagJob>(
        "t2",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    j->set_pinned_gpu(0);
    auto d = s.place(*j);
    auto* p = std::get_if<Placement>(&d);
    EXPECT(p != nullptr);
    if (p) EXPECT(p->gpu_index == 0);
}

void test_place_rejects_invalid_pin() {
    EventBus bus;
    Gpus::reset_for_tests();
    Gpus::init(bus);
    Scheduler s;
    auto j = std::make_shared<TagJob>(
        "t3",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    j->set_pinned_gpu(999);
    auto d = s.place(*j);
    auto* r = std::get_if<RejectReason>(&d);
    EXPECT(r != nullptr);
}

void test_place_rejects_when_offline() {
    EventBus bus;
    Gpus::reset_for_tests();
    Gpus::init(bus);
    // Knock both GPUs offline.
    for (std::size_t i = 0; i < Gpus::instance().count(); ++i) {
        Gpus::instance()[static_cast<int>(i)].go_offline("test");
    }
    bus.flush();
    Scheduler s;
    auto j = std::make_shared<TagJob>(
        "t4",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    auto d = s.place(*j);
    auto* r = std::get_if<RejectReason>(&d);
    EXPECT(r != nullptr);
}

void test_weights_round_trip() {
    Scheduler s;
    ScoringWeights w;
    w.w_transfer = 42.0;
    w.w_evict    = 17.0;
    s.set_weights(w);
    EXPECT(s.weights().w_transfer == 42.0);
    EXPECT(s.weights().w_evict    == 17.0);
}

void test_lower_score_wins_with_two_gpus() {
    EventBus bus;
    Gpus::reset_for_tests();
    Gpus::init(bus);
    if (Gpus::instance().count() < 2) {
        std::printf("test_lower_score_wins_with_two_gpus: SKIP\n");
        return;
    }
    // Make GPU 0 "less healthy" via record_error; score should
    // prefer GPU 1.
    Gpus::instance()[0].record_error();
    Gpus::instance()[0].record_error();
    Scheduler s;
    auto j = std::make_shared<TagJob>(
        "t5",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    auto d = s.place(*j);
    auto* p = std::get_if<Placement>(&d);
    EXPECT(p != nullptr);
    if (p) EXPECT(p->gpu_index == 1);
}

}  // namespace

int main() {
    if (!has_cuda()) {
        std::printf("test_v2_scheduler: SKIP no CUDA device\n");
        return 0;
    }
    test_place_atomic_job_picks_a_gpu();
    test_place_respects_pinned_gpu();
    test_place_rejects_invalid_pin();
    test_place_rejects_when_offline();
    test_weights_round_trip();
    test_lower_score_wins_with_two_gpus();

    foxburrow::Gpus::reset_for_tests();

    if (failures == 0) {
        std::printf("test_v2_scheduler: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_v2_scheduler: %d failure(s)\n", failures);
    return 1;
}
