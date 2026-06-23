// test_workqueue — Job + Stage + WorkQueue + Pipeline contract.
// Pure logic; no CUDA, no model files.

#include "foxburrow/job.hpp"
#include "foxburrow/stage_decomposer.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/work_queue.hpp"

#include <cstdio>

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

using namespace foxburrow;
using namespace foxburrow;

class FakeStage : public Stage {
public:
    // id is NOT passed — it's minted positionally by admit_stage_dag (job_id + "#" + index).
    FakeStage(JobId job, OpTag op,
              std::vector<OutputRef> ins = {},
              std::vector<OutputDecl> outs = {})
        : Stage(std::move(job), std::move(op),
                SchedulingClass::Generate,
                ModelRef{ModelFamily::SDXL,
                         ModelSubkind::SdxlUnet, "fake"}) {
        for (auto& i : ins) declare_input(std::move(i));
        for (auto& o : outs) declare_output(std::move(o));
    }
    std::size_t expected_vram_cost(const Gpu&) const override { return 1024 * 1024; }
    void run(Gpu&, foxburrow::StageBus&) override {
        // No-op for tests; the WorkQueue advances state via
        // on_stage_complete in our test harness.
    }
};

class FakePipeline : public StageDecomposer {
public:
    ModelFamily family() const override { return ModelFamily::SDXL; }
    std::vector<std::shared_ptr<Stage>>
        decompose(const Job& job, const StageDecomposerCtx&) override {
        std::vector<std::shared_ptr<Stage>> out;
        out.push_back(std::make_shared<FakeStage>(
            job.id(), "a",
            std::vector<OutputRef>{},
            std::vector<OutputDecl>{{0, 1}}));
        out.push_back(std::make_shared<FakeStage>(
            job.id(), "b",
            std::vector<OutputRef>{{/*producer_index=*/0, /*slot=*/0}},
            std::vector<OutputDecl>{{0, 0}}));
        return out;
    }
};

void test_job_state_transitions() {
    WorkQueue::reset_for_tests();
    auto j = std::make_shared<UpscaleJob>(
        "u1",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler, "fake"},
        std::vector<std::uint8_t>{1, 2, 3});
    EXPECT(j->state() == JobState::Queued);
    j->set_state(JobState::Running);
    EXPECT(j->state() == JobState::Running);
    EXPECT(j->kind() == JobKind::Upscale);
    EXPECT(j->sched_class() == SchedulingClass::Upscale);
    EXPECT(j->primary_model().label == "fake");
    EXPECT(j->expected_vram_cost(*reinterpret_cast<Gpu*>(0x1)) > 0);
}

void test_submit_and_retrieve() {
    WorkQueue::reset_for_tests();
    auto j = std::make_shared<TagJob>(
        "t1",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    auto& q = WorkQueue::instance();
    q.submit(j);
    EXPECT(q.job_count() == 1);
    auto fetched = q.get_job("t1");
    EXPECT(fetched.get() == j.get());
}

void test_admit_stage_dag_promotes_input_less() {
    WorkQueue::reset_for_tests();
    auto& q = WorkQueue::instance();

    auto sA = std::make_shared<FakeStage>(
        "j1", "a",
        std::vector<OutputRef>{},
        std::vector<OutputDecl>{{0, 1}});
    auto sB = std::make_shared<FakeStage>(
        "j1", "b",
        std::vector<OutputRef>{{/*producer_index=*/0, 0}},
        std::vector<OutputDecl>{});

    q.admit_stage_dag("j1", {sA, sB});

    EXPECT(sA->state() == StageState::Ready);
    EXPECT(sB->state() == StageState::Pending);

    auto ready = q.ready_stages();
    EXPECT(ready.size() == 1);
    EXPECT(ready[0]->id() == "j1#0");
}

void test_on_stage_complete_promotes_downstream() {
    WorkQueue::reset_for_tests();
    auto& q = WorkQueue::instance();

    auto sA = std::make_shared<FakeStage>(
        "j2", "a",
        std::vector<OutputRef>{}, std::vector<OutputDecl>{{0, 1}});
    auto sB = std::make_shared<FakeStage>(
        "j2", "b",
        std::vector<OutputRef>{{/*producer_index=*/0, 0}}, std::vector<OutputDecl>{});
    q.admit_stage_dag("j2", {sA, sB});

    q.on_stage_complete("j2#0");
    EXPECT(sA->state() == StageState::Done);
    EXPECT(sB->state() == StageState::Ready);
}

void test_on_stage_failed_cascades() {
    WorkQueue::reset_for_tests();
    auto& q = WorkQueue::instance();
    auto j = std::make_shared<GenerateJob>(
        "g1", ModelFamily::SDXL, GenerateParams{});
    q.submit(j);

    auto sA = std::make_shared<FakeStage>(
        "g1", "a", std::vector<OutputRef>{},
        std::vector<OutputDecl>{{0, 1}});
    auto sB = std::make_shared<FakeStage>(
        "g1", "b",
        std::vector<OutputRef>{{/*producer_index=*/0, 0}}, std::vector<OutputDecl>{});
    q.admit_stage_dag("g1", {sA, sB});

    q.on_stage_failed("g1#0", "boom");
    EXPECT(sA->state() == StageState::Failed);
    EXPECT(sB->state() == StageState::Failed);
    EXPECT(j->state() == JobState::Failed);
    EXPECT(j->error_message().find("boom") != std::string::npos);
}

void test_pipeline_registry_dispatch() {
    StageDecomposerRegistry::reset_for_tests();
    WorkQueue::reset_for_tests();
    auto& reg = StageDecomposerRegistry::instance();
    reg.register_pipeline(std::make_shared<FakePipeline>());

    auto g = std::make_shared<GenerateJob>(
        "g2", ModelFamily::SDXL, GenerateParams{});
    StageDecomposerCtx ctx{g->id(), g->sched_class()};
    auto stages = g->decompose(ctx);
    EXPECT(stages.size() == 2);
    // ids are minted positionally at admit, not at decompose — verify the output by op_tag instead.
    EXPECT(stages[0]->op_tag() == "a");
    EXPECT(stages[1]->op_tag() == "b");
}

void test_generate_job_throws_without_pipeline() {
    StageDecomposerRegistry::reset_for_tests();
    auto g = std::make_shared<GenerateJob>(
        "g3", ModelFamily::SDXL, GenerateParams{});
    StageDecomposerCtx ctx{g->id(), g->sched_class()};
    bool threw = false;
    try { g->decompose(ctx); }
    catch (const std::runtime_error&) { threw = true; }
    EXPECT(threw);
}

void test_cancel_marks_job_and_stages() {
    WorkQueue::reset_for_tests();
    auto& q = WorkQueue::instance();
    auto j = std::make_shared<GenerateJob>(
        "g4", ModelFamily::SDXL, GenerateParams{});
    q.submit(j);

    auto sA = std::make_shared<FakeStage>(
        "g4", "a", std::vector<OutputRef>{},
        std::vector<OutputDecl>{{0, 1}});
    q.admit_stage_dag("g4", {sA});
    q.cancel("g4");

    EXPECT(j->state() == JobState::Cancelled);
    EXPECT(sA->state() == StageState::Cancelled);
}

void test_atomic_job_decompose_throws() {
    auto t = std::make_shared<TagJob>(
        "t9",
        ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, "JTP-3"},
        std::vector<std::uint8_t>{});
    StageDecomposerCtx ctx{t->id(), t->sched_class()};
    bool threw = false;
    try { t->decompose(ctx); }
    catch (const std::logic_error&) { threw = true; }
    EXPECT(threw);
}

void test_generate_job_decomposes() {
    // GenerateJob is composite — every shipping family (SDXL, ZImage,
    // Flux2) decomposes into a real Stage DAG. SD15 falls through to
    // atomic run() because no SD15Pipeline ships today.
    auto sdxl = std::make_shared<GenerateJob>(
        "g_sdxl", ModelFamily::SDXL, GenerateParams{});
    auto zi   = std::make_shared<GenerateJob>(
        "g_zi", ModelFamily::ZImage, GenerateParams{});
    auto f2   = std::make_shared<GenerateJob>(
        "g_f2", ModelFamily::Flux2, GenerateParams{});
    EXPECT(sdxl->decomposes());
    EXPECT(zi->decomposes());
    EXPECT(f2->decomposes());
}

void test_generate_run_throws_without_dispatcher() {
    // Without set_dispatcher_for_generate(...) being called,
    // GenerateJob::run reports "no Dispatcher set".
    set_dispatcher_for_generate(nullptr);
    auto g = std::make_shared<GenerateJob>(
        "g_run9", ModelFamily::SDXL, GenerateParams{});
    bool threw = false;
    try { g->run(*reinterpret_cast<Gpu*>(0x1)); }
    catch (const std::runtime_error&) { threw = true; }
    EXPECT(threw);
}

}  // namespace

int main() {
    test_job_state_transitions();
    test_submit_and_retrieve();
    test_admit_stage_dag_promotes_input_less();
    test_on_stage_complete_promotes_downstream();
    test_on_stage_failed_cascades();
    test_pipeline_registry_dispatch();
    test_generate_job_throws_without_pipeline();
    test_cancel_marks_job_and_stages();
    test_atomic_job_decompose_throws();
    test_generate_job_decomposes();
    test_generate_run_throws_without_dispatcher();

    foxburrow::WorkQueue::reset_for_tests();
    foxburrow::StageDecomposerRegistry::reset_for_tests();

    if (failures == 0) {
        std::printf("test_workqueue: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_workqueue: %d failure(s)\n", failures);
    return 1;
}
