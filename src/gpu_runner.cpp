#include "foxburrow/stage_output_fingerprint.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/gpu_runner.hpp"
#include "foxburrow/cuda_graph_session.hpp"

#include "foxburrow/progress.hpp"   // ThreadStageHooks: per-stage progress + cancel

#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/numa.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/stage_bus.hpp"      // set/clear_stage_load_context (loading <component> events)
#include "foxburrow/work_queue.hpp"
#include "foxburrow/scheduler.hpp"
#include "foxburrow/stage_failure.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/model_cache.hpp"  // HostCapacityUnavailable (host pool full mid-stage)
#include "foxburrow/shared_module_guard.hpp"   // poison_device at the offline gate
#include "foxburrow/gpus.hpp"              // lane->ordinal mapping (audit F3)
#include "foxburrow/torch.hpp"             // R2 terminal: torch_card
#include "foxburrow/torch_ledger.hpp"      // R2 terminal: progress-stamped grants
#include "foxburrow/video_preemption.hpp"  // a video stage that OOM'd takes the card
#include "foxburrow/model_family.hpp"      // family_is_video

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

#include <ATen/cudnn/Handle.h>
#include <ATen/cuda/CUDAContext.h>         // getCurrentCUDABlas{,Lt}Handle: aliasing check

#include <c10/cuda/CUDACachingAllocator.h>
#include "foxburrow/crash_context.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/plan_cache.hpp"   // settle_run_verification (E38)
#include "foxburrow/model_family.hpp"
#include "foxburrow/stage_profiler.hpp"
#include "foxburrow/plan_access.hpp"
#include <torch/torch.h>

#include <fstream>   // /proc snapshot in the host_capacity (bad_alloc) handler
#include <sstream>

#include <unordered_map>

namespace foxburrow {
namespace {
// E23 step 9 (the design file's 9.4 (1)): a stage run's static offsets from its committed plan's source
// (plan_offsets.hpp), made on the stage's thread before its first allocation -- never under the arena's lock -- and
// offered to its execution pool; the thread's cursor while the stage runs. A plan with an execution pool and no
// source is counted `unnamed`, one whose workspace figure is not its source's `changed`; offsets that cannot be
// made are the source's to say. Anything thrown here leaves the stage on the pool, said. At the stage's end the
// thread's cursor is cleared and the owner's offsets closed (Arena::close_stage_offsets: a pool that outlives the
// stage serves no later one from them).
class StageOffsetsRun {
public:
    StageOffsetsRun(fb::Arena* arena, const std::string& op_tag) noexcept {
        try {
            const auto plan = StageResourcePlanScope::current();
            const auto& owner = fb::ExecutionScope::current();
            if (!arena || !owner) return;
            arena_ = arena;
            owner_ = owner;
            if (!plan || plan->workspace_reuse_bytes == 0) return;
            // (E45: the execution's overdraft before this stage -- a standing claim (the tagger's) outlives its
            //  stages and keeps its overdraft, so only what THIS stage drew past its plan says its plan's growths.
            //  Taken before anything of this stage can draw on the claim: its allocations come after this
            //  constructor (before it run only the scopes that name the stage, its plan and its trace's operator
            //  names, none allocating; a member added here that allocates must come after this read). The claim is
            //  found by its owner's name: one replaced mid-stage, or a standing claim another thread draws on at once,
            //  would misplace the delta -- no stage path does either today.)
            overdraft_before_ = arena->execution_overdraft(*owner);
            const auto& source = plan->offsets;
            if (!source) {
                foxburrow::plan::record_stage_run({}, op_tag, foxburrow::plan::StageRunCounts{.unnamed = 1});
                return;
            }
            if (source->workspace_reuse_bytes != plan->workspace_reuse_bytes) {
                foxburrow::plan::record_stage_run(source->family, source->op,
                                                  foxburrow::plan::StageRunCounts{.changed = 1});
                return;
            }
            cursor_ = source->cursor();
            if (!cursor_) return;
            foxburrow::plan::set_stage_cursor(cursor_);
            // (measured in shadow -- 9.6 found that a run diverging from its plan used the region and the pool at
            //  once and overdrew its plan by a GiB -- unless its variant is proven at this answer and admission
            //  funded region + residual + kept: 9f (B), plan_cache's serve_proven)
            arena->offer_stage_offsets(*owner, cursor_, source->family, source->op, !source->serve);
        } catch (...) {
            cursor_.reset();
            foxburrow::plan::set_stage_cursor({});
            try {
                spdlog::error("[plan-offsets-run] op={}: the stage's offsets could not be taken: it runs on the pool",
                              op_tag);
            } catch (...) {}
        }
    }
    ~StageOffsetsRun() {
        if (cursor_) foxburrow::plan::set_stage_cursor({});
        if (arena_ && owner_) arena_->close_stage_offsets(*owner_, succeeded_);
        // (E38: after the close -- its regions released, their verdicts on the cursor -- the run's verdict on an
        //  answer that left R3's gap to it, once: completed only when the stage succeeded at its one attempt -- a
        //  failure, a cancel or an in-place retry, all handled inside the runner, completed nothing it can vouch for)
        if (cursor_ && cursor_->run_verify())
            foxburrow::plan::settle_run_verification(*cursor_, succeeded_ && attempts_ == 1);
        // (E45: a stage that overdrew says its plan's growths beside its pool's -- before its claim is released,
        //  at the stage's retirement (claim_completion, destroyed after this), so its overdraft still reads)
        if (cursor_ && arena_ && owner_) {
            try {
                if (arena_->execution_overdraft(*owner_) > overdraft_before_)
                    foxburrow::plan::say_plan_growths(*cursor_, *owner_);
            } catch (...) {}   // (the overdraft's read takes a mutex: a diagnostic lost, never the destructor)
        }
    }
    // E38: each attempt of the stage on these offsets (run_and_finish: the first, then any in-place retry), and
    // its success (run_work's success path, no member failed): note_attempt only from run_and_finish, note_success
    // only from run_work's end.
    void note_attempt() noexcept { ++attempts_; }
    void note_success() noexcept { succeeded_ = true; }
    // (9.6 (c11): the run trace names its allocations' operators while the stage runs -- only with a trace
    //  directory set)
    fb::Arena::RunOpNamesScope op_names_;
    StageOffsetsRun(const StageOffsetsRun&) = delete;
    StageOffsetsRun& operator=(const StageOffsetsRun&) = delete;

private:
    std::shared_ptr<foxburrow::plan::StageCursor> cursor_;
    int attempts_ = 0;
    bool succeeded_ = false;
    fb::Arena* arena_ = nullptr;
    std::shared_ptr<const std::string> owner_;
    std::size_t overdraft_before_ = 0;
};
}  // namespace

namespace {
std::mutex g_test_fault_mu;
// (job id -> when it was armed)
std::unordered_map<std::string, std::chrono::steady_clock::time_point> g_test_faults;
// (how many are armed: the stage path reads this and nothing else when none is)
std::atomic<int> g_test_fault_count{0};
constexpr auto kTestFaultKept = std::chrono::minutes(10);
}  // namespace

void arm_test_fault(const std::string& job_id) {
    std::lock_guard lock(g_test_fault_mu);
    const auto now = std::chrono::steady_clock::now();
    std::erase_if(g_test_faults, [&](const auto& entry) { return now - entry.second > kTestFaultKept; });
    g_test_faults[job_id] = now;
    g_test_fault_count.store(static_cast<int>(g_test_faults.size()), std::memory_order_release);
    spdlog::warn("[test-fault] armed for job {}: its next stage on a card fails, once", job_id);
}

bool disarm_test_fault(const std::string& job_id) {
    std::lock_guard lock(g_test_fault_mu);
    const bool was = g_test_faults.erase(job_id) > 0;
    g_test_fault_count.store(static_cast<int>(g_test_faults.size()), std::memory_order_release);
    if (was) spdlog::warn("[test-fault] disarmed for job {}", job_id);
    return was;
}

// Throws the failure armed for the stage's job, if there is one. See gpu_runner.hpp.
static void throw_armed_test_fault(const Stage& stage) {
    if (g_test_fault_count.load(std::memory_order_acquire) == 0) return;
    // (a batch fails as one: it is left alone unless every job in it is the named one)
    for (const auto& member : stage.composite_members())
        if (member->job_id() != stage.job_id()) return;
    {
        std::lock_guard lock(g_test_fault_mu);
        const auto found = g_test_faults.find(stage.job_id());
        if (found == g_test_faults.end()) return;
        const bool stale = std::chrono::steady_clock::now() - found->second > kTestFaultKept;
        g_test_faults.erase(found);
        g_test_fault_count.store(static_cast<int>(g_test_faults.size()), std::memory_order_release);
        if (stale) return;
    }
    spdlog::warn("[test-fault] failing stage {} of job {} on purpose", stage.id(), stage.job_id());
    throw std::runtime_error("simulated stage failure [TEST]");
}
}  // namespace foxburrow

namespace foxburrow {

namespace {

void fail_execution_members(const std::shared_ptr<Stage>& stage, const Failure& reason) {
    if (!stage) return;
    const auto members = stage->composite_members();
    if (members.empty()) {
        WorkQueue::instance().on_stage_failed(stage->id(), reason);
        return;
    }
    for (const auto& member : members)
        if (member && member->state() != StageState::Done
            && member->state() != StageState::Failed
            && member->state() != StageState::Cancelled) {
            const auto owner = WorkQueue::instance().get_job_for_stage(member->id());
            if (owner && owner->state() != JobState::Done
                && owner->state() != JobState::Failed
                && owner->state() != JobState::Cancelled)
                WorkQueue::instance().on_stage_failed(member->id(), reason);
        }
}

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
              startup_failed(std::current_exception());
              shutdown();   // close inbox admission before announcing the dead runner
              // Ordinary cancellation is absorbed per work item in loop(). An
              // escaped cancellation ends this runner, so its card must stop
              // advertising execution capacity even though it is not poisoned.
              spdlog::error("[gpu-{}] runner: cancel escaped to the thread entry; runner unavailable", lane_.index());
              try { lane_.card().mark_runner_unavailable("runner thread exited after escaped cancellation"); } catch (...) {}
              fail_pending("GPU execution thread exited before queued work could start");
          } catch (const std::exception& e) {
              startup_failed(std::current_exception());
              shutdown();
              spdlog::critical("[gpu-{}] runner thread died with an unhandled "
                               "exception (card going offline, daemon survives): {}",
                               lane_.index(), e.what());
              try { lane_.card().mark_runner_unavailable("runner thread died"); } catch (...) {}
              fail_pending("GPU execution thread exited before queued work could start");
          } catch (...) {
              startup_failed(std::current_exception());
              shutdown();
              spdlog::critical("[gpu-{}] runner thread died with a non-std exception "
                               "(card going offline, daemon survives)", lane_.index());
              try { lane_.card().mark_runner_unavailable("runner thread died"); } catch (...) {}
              fail_pending("GPU execution thread exited before queued work could start");
          }
          stop_.store(true, std::memory_order_release);
      }) {}

GpuRunner::~GpuRunner() {
    shutdown();
    if (thread_.joinable()) thread_.join();
}

bool GpuRunner::try_push(Work w, std::uint64_t claim_epoch) noexcept {
    try {
        std::lock_guard lk(mu_);
        if (!ready_ || startup_error_ || stop_.load(std::memory_order_acquire)) return false;
        if (!w || !lane_.card().stage_claimed(w->id())
            || !gpu_stage_allowed(lane_.index(), *w)
            || lane_.card().power_status() != Gpu::Power::Online) return false;
        inbox_.push_back(std::move(w));
        // Assignment itself cannot precede the allocating operation. If it
        // fails, erase exactly the newly appended item before releasing mu_.
        bool assigned = false;
        try {
            const auto& item = inbox_.back();
            if (item) {
                const auto members = item->composite_members();
                assigned = members.empty()
                    ? WorkQueue::instance().assign_stage(*item, lane_, claim_epoch)
                    : WorkQueue::instance().assign_stage_cohort(
                        members, lane_, item->composite_claim_epochs());
                if (assigned && !members.empty()) item->set_state(StageState::Assigned);
            }
        } catch (...) {
            if (inbox_.back()) inbox_.back()->set_state(StageState::Ready);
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

bool GpuRunner::run_task(std::function<void()> task) {
    if (!task) return false;
    {
        std::lock_guard lk(mu_);
        if (!ready_ || startup_error_ || stop_.load(std::memory_order_acquire)) return false;
        tasks_.push_back(std::move(task));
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

void GpuRunner::fail_pending(const char* reason) noexcept {
    for (;;) {
        Work stage;
        {
            std::lock_guard lock(mu_);
            if (inbox_.empty()) return;
            stage = std::move(inbox_.front());
            inbox_.pop_front();
            lane_.bump_pending(-1);
        }
        if (!stage) continue;
        // These items never entered loop's execution scope or submitted CUDA
        // work. Retire their exact attempt after dropping the inbox lock;
        // cancellation alone cannot release a dead runner's physical claims.
        // (the card's runner is gone: the job goes to a card that has one)
        try { fail_execution_members(stage, {ErrorReason::CardUnavailable, reason}); } catch (...) {}
        try {
            lane_.card().mark_job_reservation_terminal(stage->job_id(), stage->attempt_id());
            lane_.card().release_stage_claim(stage->id());
            stage->clear_resource_plan();
        } catch (...) {
            try { spdlog::error("[gpu-{}] unable to retire unstarted stage {}",
                               lane_.index(), stage->id()); } catch (...) {}
        }
    }
}

std::size_t GpuRunner::inbox_depth() const {
    std::lock_guard lk(mu_);
    return inbox_.size();
}

void GpuRunner::wait_ready() {
    std::unique_lock lk(mu_);
    cv_.wait(lk, [this] { return ready_; });
    if (startup_error_) std::rethrow_exception(startup_error_);
}

void GpuRunner::startup_failed(std::exception_ptr error) {
    {
        std::lock_guard lk(mu_);
        if (ready_) return;
        startup_error_ = std::move(error);
        ready_ = true;
    }
    cv_.notify_all();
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

    // Handles are thread-local. Initialize each execution stream before the
    // scheduler's startup barrier and the final boot memory measurement.
    // The installed library protects its workspace maps with shared_mutex;
    // independent lanes do not need a host-wide initialization lock.
    {
        const int dev = lane_.card().cuda_index();
        // Establish this thread's primary context before CUDAGuard queries the
        // prior device; otherwise the library probes an absent context.
        C10_CUDA_CHECK(cudaSetDevice(dev));
        c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(dev));
        fb::AllocOwnerScope owner("library_workspace lane " + std::to_string(lane_.index()));
        fb::LifetimeScope lifetime(fb::Lifetime::Workspace);
        for (const auto stream : {lane_.stream(), c10::cuda::getDefaultCUDAStream(dev)}) {
            c10::cuda::CUDAStreamGuard stream_guard(stream);
            (void)at::cuda::getCurrentCUDABlasHandle();
            (void)at::cuda::getCUDABlasLtWorkspace();
            (void)at::native::getCudnnHandle();
            // Produce and consume on the same stream. Allocating a on the
            // default stream and reading it on a nonblocking lane races its fill.
            for (const auto dtype : {torch::kHalf, torch::kBFloat16}) {
                const auto options = torch::TensorOptions().dtype(dtype)
                    .device(torch::Device(torch::kCUDA, dev));
                auto a = torch::ones({16, 16}, options);
                auto c = fb::matmul(a, a);
                auto x = torch::ones({1, 8, 16, 16}, options);
                auto w = torch::ones({8, 8, 3, 3}, options);
                auto y = torch::conv2d(x, w, {}, 1, 1);
                stream.synchronize();
            }
        }
        if (at::cuda::getCurrentDeviceProperties()->major * 10 +
            at::cuda::getCurrentDeviceProperties()->minor >= 89) {
            c10::cuda::CUDAStreamGuard stream_guard(lane_.stream());
            auto a = torch::ones({8}, torch::TensorOptions().dtype(torch::kBFloat16)
                                       .device(torch::Device(torch::kCUDA, dev)));
            (void)foxburrow::fp8::quantize_dynamic(a);
            lane_.stream().synchronize();
        }
        spdlog::info("[gpu-{}] library resources ready on cuda:{} (lane and default streams)",
                     lane_.index(), dev);
        // (E40: the graph session stream's BLAS workspace measured, once a process, before any plan is made)
        foxburrow::CudaGraphSession::measure_library_workspace();
    }
    {
        std::lock_guard lk(mu_);
        ready_ = true;
    }
    cv_.notify_all();

    while (true) {
        Work w;
        std::function<void()> task;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [this] {
                return !inbox_.empty() || !tasks_.empty()
                    || stop_.load(std::memory_order_acquire);
            });
            if (stop_.load(std::memory_order_acquire)) {
                // (a task still queued is dropped unrun: see run_task)
                tasks_.clear();
                if (inbox_.empty()) return;
            }
            if (!tasks_.empty()) {
                task = std::move(tasks_.front());
                tasks_.pop_front();
            }
        }
        if (task) {
            // The lane's own work between stages (run_task). It has the
            // lane's device, like a stage; everything else it sets itself.
            try {
                C10_CUDA_CHECK(cudaSetDevice(lane_.card().cuda_index()));
                c10::cuda::CUDAGuard device_guard(
                    static_cast<c10::DeviceIndex>(lane_.card().cuda_index()));
                fb::set_lane(static_cast<std::uint32_t>(lane_.split_slot()));
                task();
            } catch (const std::exception& error) {
                spdlog::error("[gpu-{}] runner task failed: {}", lane_.index(), error.what());
            } catch (...) {
                spdlog::error("[gpu-{}] runner task failed with an unknown exception", lane_.index());
            }
            continue;
        }
        {
            std::unique_lock lk(mu_);
            if (inbox_.empty()) continue;
            w = std::move(inbox_.front());
            inbox_.pop_front();
            // Symmetric to push(): decrement INSIDE the lock, right after the pop. The matching
            // +1 was applied under this same lock before the item became poppable, so the counter
            // is guaranteed >= 1 here — the clamp-at-0 in bump_pending can never mask this -1.
            lane_.bump_pending(-1);
        }
        // Hold the claim through every success, failure, cancellation and
        // retry exit. A failed completion keeps it charged on the offline card.
        struct ClaimCompletion {
            Lane& lane;
            const Work& stage;
            std::vector<std::shared_ptr<PreparedHostStorage>> host_preparations{};
            bool success = false;
            bool retry = false;
            Failure retry_error{};
            double observed_compute_ms = 0.0;
            ~ClaimCompletion() noexcept {
                try {
                    const auto* arena = lane.card().arena();
                    if (arena && arena->failed_completion())
                        throw std::runtime_error("stage completion already failed");
                    const auto completion_start = std::chrono::steady_clock::now();
                    lane.stream().synchronize();
                    observed_compute_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - completion_start).count();
                    const auto owner = WorkQueue::instance().get_job_for_stage(stage->id());
                    const auto plan = stage->committed_resource_plan(lane.card().cuda_index());
                    const auto members = stage->composite_members();
                    const bool observable = owner && owner->state() == JobState::Running;
                    if (success && !retry && (observable || !members.empty())
                        && stage->state() == StageState::Running && plan) {
                        try { observe_stage_resource_cost(lane.card().cuda_index(), *plan,
                            observed_compute_ms); } catch (...) {}
                    }
                    lane.card().release_stage_claim(stage->id());
                    stage->clear_resource_plan();
                } catch (...) {
                    for (auto& host_preparation : host_preparations)
                        if (host_preparation)
                            host_preparation->quarantine(host_preparation);
                    if (auto* arena = lane.card().arena()) arena->mark_completion_failed();
                    foxburrow::poison_device(lane.card().cuda_index());
                    try { lane.card().go_offline("stage claim completion failed", false, false); } catch (...) {}
                    success = false;
                    retry = false;
                    try { fail_execution_members(stage, {ErrorReason::CardContextDead,
                        "GPU completion failed; resource ownership retained"}); } catch (...) {}
                }
                lane.set_ready();
                if (retry) {
                    try {
                        const auto members = stage->composite_members();
                        if (members.empty()) {
                            if (!WorkQueue::instance().requeue_stage(stage->id()))
                                WorkQueue::instance().on_stage_failed(stage->id(), retry_error);
                        } else {
                            for (const auto& member : members)
                                if (!WorkQueue::instance().requeue_stage(member->id()))
                                    WorkQueue::instance().on_stage_failed(member->id(), retry_error);
                        }
                    } catch (...) {
                        try { fail_execution_members(stage, {ErrorReason::Invariant,
                            "stage requeue publication failed after completion"}); } catch (...) {}
                    }
                }
                if (success) {
                    try {
                        const auto owner = WorkQueue::instance().get_job_for_stage(stage->id());
                        const auto members = stage->composite_members();
                        if (members.empty()) WorkQueue::instance().on_stage_complete(stage->id());
                        else for (const auto& member : members) {
                            const auto member_owner =
                                WorkQueue::instance().get_job_for_stage(member->id());
                            WorkQueue::instance().on_stage_complete(member->id());
                            if (member_owner && member_owner->state() == JobState::Done)
                                lane.note_job_completed();
                        }
                        if (owner && owner->state() == JobState::Done)
                            lane.note_job_completed();
                    } catch (const std::exception& error) {
                        try { spdlog::error("[gpu-{}] stage completion publication failed: {}",
                                           lane.index(), error.what()); } catch (...) {}
                    } catch (...) {
                    }
                }
            }
        } claim_completion{lane_, w, w->retain_host_preparations()};
        fb::ExecutionScope execution_scope(lane_.card().stage_execution_owner(w->id()));
        StageResourcePlanScope resource_plan_scope(
            w->committed_resource_plan(lane_.card().cuda_index()), w->op_tag());
        // E23 step 9: the stage's static offsets, taken now -- before its first allocation, outside the arena's lock
        // -- offered to its execution pool, the cursor this thread's for the stage's run.
        StageOffsetsRun stage_offsets(lane_.card().arena(), w->op_tag());
        lane_.set_busy();
        foxburrow::StageCtx stage_ctx_storage;   // R2: outlives the block below
        // Record the checkpoint this unit of work is on so the status frame can
        // expose "GPU is loading model M" (active_model + not-yet-resident) to
        // the bot's cold-load scheduler. Cleared in finally below.
        {
            std::string m, op;
            std::string load_job_id, load_stage_id;
            std::uint64_t load_attempt_id = 0;
            if (auto* sp = &w) {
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
            if (auto* scp = &w;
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
        if (auto* sp = &w) {
            // Same hazard as the Job branch above: a cancel or a stall-reap can
            // make this stage terminal between placement and run-start. Honour
            // the refusal — running it anyway would execute moot work and
            // publish outputs for a job nobody is waiting on, and would leave
            // WorkQueue counting a start that never legitimately happened.
            const auto members = (*sp)->composite_members();
            bool started = members.empty()
                ? (*sp)->set_state(StageState::Running)
                : WorkQueue::instance().start_stage_cohort(members, lane_.index());
            if (started && !members.empty()) (*sp)->set_state(StageState::Running);
            if (!started) {
                spdlog::info("[gpu-{}] stage {} went terminal before run-start "
                             "— skipping", lane_.index(), (*sp)->id());
                // Run the SAME teardown as the loop tail before short-circuiting:
                // set_busy() and the context fields were already applied above,
                // and set_ready() is the loop's last line, so a bare `continue`
                // would leave this card Busy forever and strand it.
                lane_.clear_active_model();
                clear_stage_load_context();
        foxburrow::set_current_stage_ctx(nullptr);
                continue;
            }
            if (members.empty())
                WorkQueue::instance().on_stage_started((*sp)->id(), lane_.index());
        }

        // Black box for the crash handlers. If the daemon dies during this stage,
        // the terminate/signal handler prints exactly which GPU was running which
        // op on which model for which job — enough to replay it. Lock-free, fixed
        // buffer, cleared on the way out below.
        if (auto* sp = &w) {
            foxburrow::crash::note(lane_.crash_slot(), lane_.index(), lane_.card().cuda_index(),
                                   lane_.tagger(), (*sp)->op_tag().c_str(),
                                   (*sp)->model_ref().label.c_str(), (*sp)->job_id().c_str());
        }

        // The actual run + completion. Retryable: a stage is functional
        // (inputs → outputs), so on an OOM we can free the card and run it
        // again from scratch.
        // (whether the armed test failure has been looked for in this pass over the stage: on its
        // first run only, never on the runner's second try of it in place after an out-of-memory.
        // A stage put back in the queue is a pass of its own; the arming was used up by the first.)
        bool test_fault_looked_for = false;
        // RELEASE THE WORKSPACE, KEEP THE MODELS: what every cancel of running work does, wherever in this
        // loop it is recognised (the stage's own poll, a withdrawn job's failure taken as its cancel, a
        // cancel during a retry). The retry cache DELIBERATELY retains the stage's input tensors so an OOM
        // can re-run in place; on a cancel no retry is coming, so holding them just pins latents and
        // activations nothing will read (idempotent with WorkQueue::cancel's own clear). Everything else
        // unwinds by itself and SHOULD: the VRAM reservation is RAII and the intermediates are locals.
        // Deliberately NOT the component stores: the loaded DiT/VAE/text encoder are content-addressed and
        // shared, the next job almost certainly wants the same weights, and evicting them would turn a
        // cancel into a multi-second reload for an unrelated job.
        const auto drop_retry_cache = [&] {
            if (!w) return;
            const auto members = w->composite_members();
            if (members.empty()) w->clear_input_cache();
            else for (const auto& member : members) member->clear_input_cache();
        };
        auto run_work = [&]() {
            // GPU-split: pin this lane's work to its own CUDA stream so concurrent
            // lanes on the same physical card overlap on the hardware. When not split
            // this is the physical device's DEFAULT stream — identical scheduling to
            // pre-split. CUDAStreamGuard also sets the current device to the physical
            // card (cuda_index) for the duration of the work.
            c10::cuda::CUDAStreamGuard fox_stream_guard(lane_.stream());
            if (auto* sp = &w) {
                auto& stage = **sp;
                // (a training run's stages are watched for gaps between them:
                // a no-op for every other job)
                const foxburrow::TrainCoverScope train_cover(stage.job_id(), stage.op_tag());
                // (a failure armed on purpose for this very job: gpu_runner.hpp, arm_test_fault)
                if (!std::exchange(test_fault_looked_for, true)) foxburrow::throw_armed_test_fault(stage);
                // Keep the execution registered through CUDA unwind and accounting.
                // The tagger has its own lane but participates in the card's energy split.
                struct TaggerRun {
                    Gpu* card;
                    explicit TaggerRun(Lane& lane) : card(lane.tagger() ? &lane.card() : nullptr) {
                        if (card) card->note_tagger_run(true);
                    }
                    ~TaggerRun() { if (card) card->note_tagger_run(false); }
                } _tagger_run(lane_);
                Gpu::Occupancy _occupancy(lane_.card(), stage.id());

                std::vector<std::pair<std::string, std::string>> accounting_members;
                for (const auto& member : stage.composite_members())
                    accounting_members.emplace_back(member->id(), member->job_id());
                set_stage_timing_members(std::move(accounting_members));
                StageTimingScope accounting(stage.id(), stage.job_id(), lane_.index(),
                    stage_kind_or(stage.op().kind()), stage.model_ref().label);
                const std::int64_t t0_wall = foxburrow::now_utc_ms();
                const auto t0 = std::chrono::steady_clock::now();
                // Load baseline PER INVOCATION: the thread-local load total
                // is reset once per work item, but run_and_finish is
                // re-invoked in place on the OOM-retry paths — the audit
                // caught load_ms accumulating across attempts until it
                // exceeded the attempt's own wall. The delta from here is
                // this attempt's load and nothing else's.
                const std::int64_t load_ms0 = foxburrow::stage_load_total_ms();
                const double transfer_ms0 = foxburrow::stage_transfer_total_ms();
                const std::int64_t vram_wait_ms0 = foxburrow::stage_vram_wait_ms();
                const std::int64_t alloc_ms0 = foxburrow::stage_alloc_ms();

                // Co-residency is an overlay, never a deduction from work time.
                // This attempt is already registered, so exclude it from others_before.
                Gpu& occupancy_card = lane_.card();
                // (The tagger's runs are sampled on both sides of the card's
                // occupants and the larger taken: a tag job counts itself as
                // the tagger before it counts as an occupant and for longer,
                // so one that starts or ends between the samples is in the
                // larger of the two whenever it is among the occupants. It is
                // never an occupant that is not the tagger. See the warning
                // below.)
                const int tagger_first = occupancy_card.tagger_running();
                const int others_before = std::max(0, occupancy_card.inflight_stages() - 1);
                const int tagger_before = std::max(0, std::max(tagger_first, occupancy_card.tagger_running()) - (lane_.tagger() ? 1 : 0));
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
                // The contention clock remains an overlay: sharing the hardware
                // can change latency whether or not it was asked
                // for. Only the per-stage warn is conditional.
                //
                // NOR THE TAGGER. It is not one of the card's scheduler slots:
                // it runs beside them by design, on its own lane, so a tag
                // job is never the second stage this warns about, on either
                // side.
                if (others_before > tagger_before && lane_.split_count() <= 1 && !lane_.tagger()) {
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
                // (when the step hook last told the bus where the stage is: see StageProgress. From
                // the stage's start: StageStarted has just said where the bar stands.)
                auto progress_published = std::chrono::steady_clock::now();
                const int progress_lane = static_cast<int>(lane_.index());
                foxburrow::ThreadStageHooks _hooks(
                    [&stage, &progress_published, progress_lane](int step, int total) {
                        if (total <= 0) return;
                        const double progress = 100.0 * static_cast<double>(step)
                                                       / static_cast<double>(total);
                        const auto members = stage.composite_members();
                        if (members.empty()) stage.set_progress(progress);
                        else for (const auto& member : members)
                            member->set_progress(progress);
                        // The job's subscribers hear of it every two seconds, not every step (an
                        // SDXL step is a tenth of a second).
                        const auto now = std::chrono::steady_clock::now();
                        if (now - progress_published < std::chrono::seconds(2)) return;
                        progress_published = now;
                        // (a sampling loop's steps only, and only while the stage is running: one
                        // that was cancelled or put back in the queue from another thread is still
                        // here until its next cancel check, and its job has been told otherwise)
                        const auto tell = [&](const foxburrow::Stage& s) {
                            if (!s.op().sampling() || s.state() != foxburrow::StageState::Running) return;
                            foxburrow::publish_stage_progress(foxburrow::StageProgress{
                                s.id(), s.job_id(), s.attempt_id(), progress_lane, s.op(), step, total});
                        };
                        if (members.empty()) tell(stage);
                        else for (const auto& member : members) tell(*member);
                    },
                    [](c10::Device, foxburrow::PipelineStage) { },
                    [&stage] { return work_withdrawn(stage); });

                // Refuse to start work already cancelled between claim and here.
                foxburrow::throw_if_cancelled();

                // (native code accounting counts only stages that ran)
                lane_.card().mark_stage_started(stage.id());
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
                    std::string family;
                    std::size_t pixels;
                    c10::cuda::CUDAStream stream;
                    bool completed = false;
                    TraceBracket(int d, std::uint32_t l, const std::string& tag,
                                 std::string fam, std::size_t px)
                        : dev(d), lane(l), family(std::move(fam)), pixels(px),
                          stream(c10::cuda::getCurrentCUDAStream(d)) {
                        fb::set_lane(l);
                        fb::bump_stage_epoch();
                        foxburrow::stage_attrib_reset();
                        fb::set_lane_activity(d, l, tag);
                        fb::Tracer::instance().stage_begin(d, l, tag);
                    }
                    void complete() {
                        auto* arena = fb::FbCudaAllocator::instance().arena(dev);
                        if (arena && arena->failed_completion())
                            throw JobFailure(ErrorReason::CardContextDead,
                                "fb: device memory is poisoned (dying context): producer completion failed");
                        try {
                            stream.synchronize();
                        } catch (...) {
                            if (arena) arena->mark_completion_failed();
                            foxburrow::poison_device(dev);
                            throw;
                        }
                        completed = true;
                    }
                    ~TraceBracket() {
                        // On success the throwing barrier has already passed.
                        // On unwind retain the original exception and quarantine
                        // unknown completion; never publish success from here.
                        if (!completed) {
                            try { complete(); }
                            catch (...) {
                                try { spdlog::error("[gpu] dev={} lane={} completion failed during stage unwind", dev, lane); }
                                catch (...) {}
                            }
                        }
                        try {
                            auto* arena = fb::FbCudaAllocator::instance().arena(dev);
                            const auto watermark = arena ? arena->lane_watermark(lane)
                                : std::pair<std::size_t, std::size_t>{0, 0};
                            const auto [live, peak] = watermark;
                            foxburrow::StageProfiler::instance().stash_carve_peak(dev, lane, peak);
                            fb::set_lane_activity(dev, lane, "idle");
                            fb::Tracer::instance().stage_end(dev, lane);
                            spdlog::info("[shadow-peak] dev={} lane={} live={}MiB peak={}MiB", dev, lane, live >> 20, peak >> 20);
                            if (arena) {
                                if (foxburrow::runtime_tuning().block_probe) {
                                    const auto stats = arena->stream_stats();
                                    spdlog::info("[fb-stream] dev={} attempted={} recorded={} deferred={} immediate={} pending={} MiB",
                                                 dev, stats.attempted, stats.recorded, stats.deferred,
                                                 stats.immediate, arena->pending_free_bytes() >> 20);
                                }
                                // Accounting only: drain_lane frees no storage.
                                const auto residual = arena->drain_lane(lane);
                                if (residual.published_blocks)
                                    spdlog::info("[fb-retained] dev={} lane={} published={} MiB blocks={}",
                                                dev, lane, residual.published_bytes >> 20,
                                                residual.published_blocks);
                                if (residual.residual_bytes > (16ull << 20))
                                    spdlog::warn("[fb-band] dev={} lane={} retains {} MiB in {} blocks at stage boundary (peak {} MiB)",
                                                 dev, lane, residual.residual_bytes >> 20,
                                                 residual.residual_blocks, residual.peak_bytes >> 20);
                            }
                        } catch (...) {
                            try { spdlog::error("[gpu] dev={} lane={} stage accounting cleanup failed", dev, lane); }
                            catch (...) {}
                        }
                    }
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


                try {
                    StageOutputFingerprintScope fingerprint_scope(stage, lane_);
                    stage.run(lane_, bus_);
                    _fb_trace.complete();
                } catch (const foxburrow::CancelledSignal&) {
                    // (here, before this frame's guards unwind: the stage-boundary accounting must not
                    // find the cancelled stage's cached inputs still alive; the success path below clears
                    // them at the same point. The loop's handlers call it again for the cancels that are
                    // recognised only there, a withdrawn job's failure among them.)
                    drop_retry_cache();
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
                const auto members = stage.composite_members();
                if (members.empty()) stage.clear_input_cache();
                else for (const auto& member : members) member->clear_input_cache();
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
                claim_completion.observed_compute_ms = std::max(0.0, dur_ms - load_ms -
                    std::max(0.0, foxburrow::stage_transfer_total_ms() - transfer_ms0));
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
                // The accounting scope closes after stage-local cleanup on both
                // paths. A member may already be terminal when that work is recorded.
                // ClaimCompletion skips failed members and completes finite survivors.
                bool members_failed = false;   // (E38: a member that failed vouches for no part of the run)
                for (auto& [member_id, failure] : stage.take_execution_member_failures()) {
                    members_failed = true;
                    try {
                        WorkQueue::instance().on_stage_failed(member_id, std::move(failure));
                    } catch (const std::exception& publication_error) {
                        try { spdlog::error(
                            "[gpu-{}] member {} failure publication failed after timing: {}",
                            lane_.index(), member_id, publication_error.what()); } catch (...) {}
                    } catch (...) {
                        try { spdlog::error(
                            "[gpu-{}] member {} failure publication failed after timing",
                            lane_.index(), member_id); } catch (...) {}
                    }
                }
                // Publication waits until every stage-local guard is destroyed,
                // CUDA completion is established, the physical claim is released,
                // and this lane is eligible for the dependent stage.
                claim_completion.success = true;
                if (!members_failed) stage_offsets.note_success();
                lane_.card().record_execution_success();
            }
        };
        // A stage whose job was withdrawn while it ran can fail for that very
        // reason before it reaches a cancel poll: maltose 2026-12-15 14:42, an
        // enhance's hires VAE encode started 6 ms before the user's cancel, the
        // cancel unwound the job's SDXL preparation, and the encode threw
        // "SDXL GPU execution preceded CPU preparation". The runner logged a
        // GPU failure and charged the card's health with it. Such an error is
        // the cancel. A failure the card or a library on it reported
        // (device_failure: a CUDA or library status, a dying context) still
        // says something about the card, so it keeps its own path: the offline
        // gate, the dead-card bounce and the health score need it.
        auto run_and_finish = [&]() {
            stage_offsets.note_attempt();
            try {
                run_work();
            } catch (const foxburrow::CancelledSignal&) {
                throw;
            } catch (const std::exception& e) {   // (c10::Error too: a withdrawn job's OOM is one)
                if (withdrawn_failure(w.get(), foxburrow::failure_of(e).reason) != WithdrawnFailure::Cancel) throw;
                spdlog::info("[gpu-{}] stage {} of withdrawn job {} ({}) ended with \"{}\": taken as its cancel",
                             lane_.index(), w->op_tag(), w->job_id(), withdrawn_state(*w), failure_head(e.what()));
                throw foxburrow::CancelledSignal{};
            }
        };

        // EVERY DECISION BELOW IS THE FAILURE'S REASON (failure.hpp: the one
        // table), never its words. An out-of-memory is the reasons whose runner
        // action is EvictAndRetry: DeviceOom (a torch or library OOM, NVENC's)
        // and the arena's two refusals. A BYTE-GATE refusal
        // (ArenaRefusalByteGate) means the card demonstrably had the bytes and
        // the ladder still could not reach them — a cuMemMap that failed with
        // the memory in hand, a peer-busy wait, a fence. No eviction and no
        // torch can fix that (the owner rule from the torch-cascade canary:
        // byte-gate refusals must NEVER torch). Such a refusal still takes the
        // ordinary evict+retry (cheap, and it may clear a peer window) but is
        // barred from the R2 torch terminal below and goes to requeue instead.
        const auto oom_reason = [](foxburrow::ErrorReason reason) {
            return foxburrow::runner_action(reason) == foxburrow::RunnerAction::EvictAndRetry;
        };

        try {
            run_and_finish();
        } catch (const foxburrow::CancelledSignal&) {
            // ORDERLY STOP, not a failure. A running stage polled
            // throw_if_cancelled() and bailed at a clean boundary (or failed
            // because its job was withdrawn: run_and_finish). Its state is
            // already Cancelled or Failed (WorkQueue::cancel, or the job's
            // failure, set it -- which is what the poll observed), so there is
            // nothing to terminalise -- the point is that
            // we unwind NOW and release the lane instead of finishing 20 steps of
            // work nobody wants.
            spdlog::info("[gpu-{}] stage CANCELLED mid-run — unwinding, lane released",
                         lane_.index());
            drop_retry_cache();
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
        } catch (const foxburrow::HostCapacityUnavailable& e) {
            // HOST POOL full while a GPU stage needed host RAM it had not
            // reserved on the CPU lane (the SDXL GPU bake reserves its baked
            // master's destination during the stage). A Prep stage gets a
            // deferral for this; a GPU stage has none, and the runner used to
            // fail the job terminal (maltose 21:56, two jobs). Full host RAM
            // is capacity: another burrow, or this one a moment later once
            // evictions land, serves the job fine. No VRAM ladder: destroying
            // device peers frees no host memory.
            spdlog::warn("[gpu-{}] host pool full during a GPU stage — bouncing job {} stage {} as "
                         "capacity ({})", lane_.index(), w->job_id(), w->op_tag(), e.what());
            if (auto* sp = &w)
                fail_execution_members(*sp, {ErrorReason::HostFull,
                    std::string("capacity: host pool could not seat this "
                    "stage now (host RAM full) — reassign to another burrow: ") + e.what()});
        } catch (const std::bad_alloc&) {
            // D45: HOST capacity, not VRAM. bad_alloc's what() is
            // "std::bad_alloc" — it matched none of the old OOM strings, so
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
            if (auto* sp = &w) {
                fail_execution_members(*sp, {ErrorReason::HostFull, reason});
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
            // The LAST failure (re-taken from e2 and e3 in the retry handlers):
            // every decision below reads it, never `e`. A first OOM followed
            // by a retry that died with an illegal-address fault left the card
            // Online because the offline gate tested the first exception
            // (round-5 audit). Its out-of-memory and byte-gate classes are the
            // torch gate's input.
            foxburrow::Failure cls = foxburrow::failure_of(e);
            bool cls_oom       = oom_reason(cls.reason);
            bool cls_byte_gate = cls.reason == foxburrow::ErrorReason::ArenaRefusalByteGate;
            // A DEAD-CARD refusal (CardContextDead: the arena's poisoned
            // guards, a dying context). Not an OOM, so it skips the OOM
            // recovery and the local re-queue, and it is routed to the
            // CAPACITY BOUNCE below — never a local re-queue, see the branch
            // there — rather than a visible user error for a card that
            // main.cpp is already taking offline.
            bool cls_dead = cls.reason == foxburrow::ErrorReason::CardContextDead;
            const auto take_last = [&](const std::exception& last) {
                cls           = foxburrow::failure_of(last);
                cls_oom       = oom_reason(cls.reason);
                cls_byte_gate = cls.reason == foxburrow::ErrorReason::ArenaRefusalByteGate;
                cls_dead      = cls.reason == foxburrow::ErrorReason::CardContextDead;
            };
            // A CARD THAT WAS ALREADY OFFLINE WHEN THIS FAILURE ARRIVED is a
            // dead card for this work, whatever the text says: a peer lane's
            // sticky fault, the D52 reaper or a hardware fault took it down
            // and this lane's stage merely died on the poisoned context
            // after that. Its own reason cannot say so (the failure may be an
            // OOM, a byte-gate refusal, a transient CUDA error or the PEER's
            // sticky fault) and every branch below then misfires: the
            // evict+retry ladder and the R2 torch run against a dead card, a
            // non-fault last failure re-queues the stage LOCALLY with cached
            // inputs on the poisoned context (the round-7 hazard through a
            // door the text cannot close), and a peer's sticky text is kept
            // as this job's own fault — ParamInvalid on the wire, a terminal
            // error at a user whose job did nothing wrong. Only an OOM or a
            // failure the device reported (device_failure) is overridden: a
            // validation error thrown before any CUDA op still fails once, as
            // itself.
            // ATTRIBUTION IS BEST-EFFORT on multi-lane cards: a sticky error
            // is context-wide and whichever lane's next runtime call lands
            // first reaches this handler first, so the true offender can
            // arrive second and be bounced as capacity — one extra hop,
            // bounded by the bot's capacity-retry ceiling (round-9 audit).
            const bool card_was_offline =
                lane_.card().power_status() == Gpu::Power::Offline;
            const auto dead_card_bounce = [&] {
                return !cls_dead && (cls_oom || foxburrow::device_failure(cls.reason));
            };
            if (card_was_offline && dead_card_bounce()) {
                spdlog::warn("[gpu-{}] work failed on a card that was ALREADY offline "
                             "({}) — treated as a dead-card bounce, not as this "
                             "job's own fault ({}): {}",
                             lane_.index(), lane_.card().offline_reason(), foxburrow::to_wire(cls.reason),
                             cls.message.substr(0, std::min<std::size_t>(cls.message.size(), 200)));
                cls_dead = true;
            }
            // Was the ORIGINAL failure an OOM? The re-queue below must not
            // hinge on the LAST failure's class: a post-torch retry that dies
            // with a device fault flips cls_oom false, and gating the re-queue
            // on it alone terminalised a job that was one re-queue from
            // succeeding on a sibling card (round-7 audit). The offline gate
            // still reads the last failure, so the bricked card is not re-picked.
            const bool oom_origin = cls_oom;
            // WORK WITHDRAWN WHILE THE LADDER RUNS (design 1.3). Nothing below is owed to a job nobody
            // wants: asked at the top and again before each rung (the inventory and teardown, the in-place
            // retry, the torch, the requeue and bounce), on the LAST failure's reason. Cancel: the failure
            // is taken as the cancel (cancelled_in_retry: no retry, torch, requeue, failure or health
            // mark). CardFault: the card itself faulted, so only the card-health tail runs (the error
            // count, the escalation and the offline gate): the next job must not get a poisoned card.
            bool withdrawn_fault = false;
            const auto left_withdrawn = [&]() -> bool {
                if (cancelled_in_retry || withdrawn_fault) return true;
                switch (withdrawn_failure(w.get(), cls.reason)) {
                    case WithdrawnFailure::NotWithdrawn: return false;
                    case WithdrawnFailure::Cancel:
                        cancelled_in_retry = true;
                        spdlog::info("[gpu-{}] stage {} of withdrawn job {} ({}) ended with \"{}\": taken as "
                                     "its cancel, no recovery run", lane_.index(), w->op_tag(), w->job_id(),
                                     withdrawn_state(*w), failure_head(cls.message));
                        return true;
                    case WithdrawnFailure::CardFault:
                        withdrawn_fault = true;
                        spdlog::warn("[gpu-{}] stage {} of withdrawn job {} ({}) ended with a card fault: no "
                                     "recovery for the job, the card's health is still judged: {}",
                                     lane_.index(), w->op_tag(), w->job_id(), withdrawn_state(*w),
                                     failure_head(cls.message));
                        return true;
                }
                return false;
            };
            if (oom_origin && !card_was_offline && !left_withdrawn()) {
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
                    if (auto* sp = &w) {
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
                    if (auto* sp = &w)
                        cur = (*sp)->model_ref().label;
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
                // Return unused stock allocations before retrying. External
                // allocations arrange their own ledger-backed physical space;
                // a driver-free snapshot cannot authorize speculative eviction.
                try {
                    fb::FbCudaAllocator::instance().emptyStockCache();
                } catch (const std::exception& te) {
                    spdlog::error("[gpu-{}] OOM stock drain failed: {}",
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
                std::shared_ptr<Stage>* sp = &w;
                if (left_withdrawn()) {
                    // (withdrawn during the teardown: no retry, and no escalation below)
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
                        take_last(e2);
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
            // BYTE-GATE REFUSALS DO NOT TORCH. See oom_reason: the card had
            // the bytes and the ladder could not reach them. Torching strips
            // peers for a fault that is not capacity — maltose dev=8 killed 4
            // peer jobs, dropped 0 MiB, and the post-torch retry failed on
            // 5 MiB. Those go straight to the requeue/reassign exit below.
            if (!recovered) (void)left_withdrawn();   // before the torch
            if (!recovered && !cancelled_in_retry && !withdrawn_fault && cls_oom && cls_byte_gate && !card_was_offline) {
                // The HEAD, never the tail: the arena's refusal is a c10::Error
                // whose what() carries the full backtrace after its first line
                // (which names the refusing rung), so "the last 220 chars" was
                // 220 chars of frame lines. The last failure's, not the first's.
                spdlog::warn("[gpu-{}] OOM was a BYTE-GATE refusal (card had "
                             "the bytes) — torch terminal SKIPPED, "
                             "re-queueing instead: {}",
                             lane_.index(), failure_head(cls.message));
            }
            if (!recovered && !cancelled_in_retry && !withdrawn_fault && cls_oom && !cls_byte_gate && !card_was_offline) {
                auto* sp = &w;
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
;
                if (torch_granted) {
                    struct TorchGuard {   // disarm the fence on every exit
                        int dev;
                        ~TorchGuard() {
                            foxburrow::VideoPreemption::instance().disarm(dev);
                        }
                    } _tg{lane_.card().cuda_index()};
                    bool torch_denied = false;
                    (void)foxburrow::torch_card(lane_.card().cuda_index(),
                                                (*sp)->job_id(),
                                                (*sp)->op(), &torch_denied);
                    // A cooldown denial must not burn this work's futility
                    // stamp — no torch ran, so its NEXT request at the same
                    // progress must still be grantable (gate #5 re-check).
                    if (torch_denied) {
                        if (sp && *sp)
                            foxburrow::TorchLedger::instance().cancel(
                                lane_.card().cuda_index(), (*sp)->job_id(),
                                (*sp)->id(),
                                {(*sp)->oom_attempts(), (*sp)->requeue_count()});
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
                        take_last(e3);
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
            if (!recovered) (void)left_withdrawn();   // before the requeue and the bounce
            if (cancelled_in_retry) drop_retry_cache();
            if (!recovered && !cancelled_in_retry) {
                if (!cls_oom) {
                    spdlog::error("[gpu-{}] runner: work failed ({}): {}",
                                  lane_.index(), foxburrow::to_wire(cls.reason), cls.message);
                    // DEVICE FAILURES ONLY (device_failure: a CUDA or library
                    // status). The first cut fired on every non-OOM exception
                    // and printed cudaMalloc advice under a plain user-input
                    // validation error ("invalid sampler 'er_sde'") — a
                    // forensics line that misleads is worse than none. A
                    // validation error's memory state is noise; a
                    // CUDA/cuBLAS/cuDNN error's is the whole point. (The text
                    // tests that came before matched the device name every
                    // message carries, "cuda:0", 2026-08-25 glucose.)
                    if (foxburrow::device_failure(cls.reason)) {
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
                    }   // device_failure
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
                if (lane_.card().power_status() == Gpu::Power::Offline && dead_card_bounce()) {
                    spdlog::warn("[gpu-{}] card went offline during this work's "
                                 "retries ({}) — treated as a dead-card bounce ({}): {}",
                                 lane_.index(), lane_.card().offline_reason(), foxburrow::to_wire(cls.reason),
                                 cls.message.substr(0, std::min<std::size_t>(cls.message.size(), 200)));
                    cls_dead = true;
                }
                foxburrow::Failure fail_msg = cls;
                // A stage whose LAST failure takes the card offline is in the
                // same position as a dead-card stage: its cached inputs sit
                // on a card whose context is poisoned, and migrating them
                // would fault the next card too. Same rule: bounce, never
                // re-queue locally. The offline gate below still runs.
                const bool cls_fault = !cls_oom && !cls_dead && foxburrow::takes_card_offline(cls.reason);
                if (!withdrawn_fault && (oom_origin || cls_oom || cls_dead)) {
                    // A DEAD CARD'S STAGE IS NEVER RE-QUEUED LOCALLY. Its
                    // cached inputs are tensors on the dying device, and
                    // take_or_cached on the next card synchronises that
                    // device's stream to migrate them — a sticky fault on a
                    // HEALTHY card, which the offline gate then bricks too
                    // (round-7 audit). It bounces as capacity below, so the
                    // bot re-routes the whole job with fresh inputs.
                    if (auto* sp = &w;
                        sp && !cls_dead && !cls_fault) {
                        // Publish Ready only after the old executor's resource
                        // guards and stream have retired. Otherwise another lane
                        // can enter this same Stage while its old attempt unwinds.
                        (*sp)->note_oom_device(lane_.card().cuda_index());
                        for (const auto& member : (*sp)->composite_members())
                            member->note_oom_device(lane_.card().cuda_index());
                        requeued = (*sp)->requeue_count() < Stage::kMaxRequeues;
                        if (requeued) {
                            claim_completion.retry_error = fail_msg;
                            claim_completion.retry = true;
                        }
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
                            fail_msg = {foxburrow::ErrorReason::CardContextDead,
                                        "capacity: this card's CUDA context died "
                                        "(arena abandoned) — reassign to another burrow"};
                        else if (cls_oom)
                            fail_msg = {foxburrow::ErrorReason::CardFull,
                                        "capacity: card could not seat this stage now "
                                        "(transient co-residency/fragmentation) — "
                                        "reassign to another burrow"};
                        // else: the last failure stands (fault / terminal), its own reason.
                    }
                }
                if (withdrawn_fault) {
                    drop_retry_cache();   // (the job is gone already: nothing to fail, nothing to re-run)
                } else if (!requeued) {
                    if (auto* sp = &w) {
                        fail_execution_members(*sp, fail_msg);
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
                // Escalate repeated non-sticky library/launch failures after normal
                // recovery. Invalid parameters and ordinary OOMs do not restart.
                lane_.card().record_execution_failure(cls);
                // Context faults and quarantined libraries immediately exclude the card and
                // request supervised process recreation; hardware faults first receive bounded
                // probes. ON THE LAST FAILURE, never the first `e`: a first OOM whose hard-evict
                // retry died with an illegal-address fault left the card Online and
                // idle-preferred, because this gate tested the OOM and never saw the fault.
                if (!cls_oom && foxburrow::takes_card_offline(cls.reason)) {
                    const bool hardware =
                        foxburrow::card_effect(cls.reason) == foxburrow::CardEffect::OfflineHardware;
                    spdlog::error("[gpu-{}] {} fault ({}) — taking GPU offline{}: {}",
                                  lane_.index(), hardware ? "HARDWARE" : "sticky-context",
                                  foxburrow::to_wire(cls.reason),
                                  hardware ? " (announced + recovery probe)" : " (local-only, no broadcast)",
                                  cls.message);
                    // Same latch the fences set themselves, taken here
                    // because this lane may have thrown from outside any
                    // guard: expired slots (shed/evicted components) holding
                    // this card's events would otherwise be destroyed
                    // unparked by the guard's sweep from any thread. The
                    // recovery probe's go_online clears it on the hardware
                    // path (round-9 audit).
                    foxburrow::poison_device(lane_.card().cuda_index());
                    lane_.card().go_offline(std::string("lane_fault: ") + cls.message, /*announce=*/hardware,
                                            /*restart=*/!hardware);
                    if (hardware) {
                        lane_.card().start_recovery_probe(/*probe_interval_s=*/30);
                    } else {
                        spdlog::error("[gpu-{}] GPU context rebuild requested through supervised restart",
                                      lane_.index());
                    }
                }
            }
        } catch (...) {
            spdlog::error("[gpu-{}] runner: work failed with unknown exception",
                          lane_.index());
            if (auto* sp = &w) {
                fail_execution_members(*sp, foxburrow::classify_failure(std::current_exception()));
            }
            lane_.card().record_error();
        }
        // Work is done (or failed) — this GPU is no longer executing it, so stop
        // the crash handlers attributing a later death to a finished stage.
        foxburrow::crash::clear(lane_.crash_slot());
        // Torch ownership ends with the work, success and failure alike — the
        // ledger's mutual-torch protection only guards a LIVE beneficiary.
        // Both variants: atomic Jobs hold grants too (RT-2 — the Job-side
        // grant previously leaked until the ≤5s sweep).
        if (auto* spt = &w; spt && *spt)
            foxburrow::TorchLedger::instance().release(
                lane_.card().cuda_index(), (*spt)->job_id());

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
    }
}

}  // namespace foxburrow
