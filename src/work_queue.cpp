#include "foxburrow/work_queue.hpp"

#include "foxburrow/family_traits.hpp"   // defining-stage rule for lane occupancy
#include "foxburrow/stage.hpp"
#include "foxburrow/job_wait_clock.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/lane.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"          // an assigned stage's card, for upcoming_component_uses
#include "foxburrow/model_cache.hpp"

#include <algorithm>
#include <unordered_set>
#include <stdexcept>

#include <spdlog/spdlog.h>

namespace foxburrow {

namespace {
std::unique_ptr<WorkQueue>& holder() {
    static std::unique_ptr<WorkQueue> p;
    return p;
}
}  // namespace

WorkQueue& WorkQueue::instance() {
    auto& h = holder();
    if (!h) h.reset(new WorkQueue());
    return *h;
}

void WorkQueue::reset_for_tests() {
    holder().reset();
}

void WorkQueue::attach(EventBus& bus) { bus_ = &bus; }
void WorkQueue::detach()              { bus_ = nullptr; }

void WorkQueue::attach_stage_bus(foxburrow::StageBus& bus) {
    stage_bus_ = &bus;
}
void WorkQueue::detach_stage_bus() { stage_bus_ = nullptr; }

std::unique_lock<std::mutex> WorkQueue::acquire_admission() {
    std::unique_lock lease(admission_mu_);
    std::lock_guard lk(mu_);
    if (!accepting_) throw QueueUnavailable();
    return lease;
}

void WorkQueue::set_accepting(bool accepting) {
    std::lock_guard admission(admission_mu_);
    std::lock_guard lk(mu_);
    accepting_ = accepting;
}

bool WorkQueue::accepting() const {
    std::lock_guard lk(mu_);
    return accepting_;
}

WorkQueue::Reclaimed WorkQueue::reclaim(const JobId& id) {
    Reclaimed found = Reclaimed::Nothing;
    std::size_t done_bytes = 0;
    {
        std::lock_guard lk(mu_);
        if (!accepting_) throw QueueUnavailable();
        const auto existing = jobs_.find(id);
        if (existing == jobs_.end()) return Reclaimed::Nothing;
        const JobState state = existing->second->state();
        if (state != JobState::Done && state != JobState::Failed && state != JobState::Cancelled) {
            found = Reclaimed::Running;
        } else if (state == JobState::Done && existing->second->renew_result_revision()) {
            // (As in submit: a new credential for the result, taken while mu_
            // excludes release_result, and the result said again to whoever
            // claims. renew_result_revision also starts the result's keeping
            // time afresh, so one claimed again near its end is not reaped
            // between this and its delivery.)
            found = Reclaimed::Result;
            done_bytes = existing->second->result_meta().size;
            if (bus_) bus_->publish(JobDone{id, done_bytes, -1.0, -1.0, existing->second->attempt_id()});
        }
    }
    if (found == Reclaimed::Result)
        spdlog::info("[reclaim] job {} claimed again: re-delivering its kept result ({} bytes), no re-run", id, done_bytes);
    else if (found == Reclaimed::Running)
        spdlog::info("[reclaim] job {} claimed again while it runs here: kept as it is", id);
    return found;
}

void WorkQueue::submit(std::shared_ptr<Job> job) {
    if (!job) return;
    // The transport allocation already exists when the request reaches this
    // admission boundary. Charge that exact allocation before the job becomes
    // visible to decomposition or scheduling. EncodedImageBytes makes this
    // idempotent for shared request copies.
    job->fund_request_storage();
    JobId id;
    JobKind kind;
    std::uint64_t attempt_id = job->attempt_id();
    ModelRef primary;
    bool refloated = false;   // true => fresh re-submit DROPPED, live job preserved (no install, no publish)
    bool redeliver_done = false;   // true => existing job already Done w/ cached result; re-deliver it, no re-run
    std::size_t done_bytes = 0;
    {
        std::lock_guard lk(mu_);
        if (!accepting_) throw QueueUnavailable();
        id      = job->id();
        kind    = job->kind();
        primary = job->primary_model();
        // IDEMPOTENT RE-SUBMIT (silent-wedge fix): a bot lease-reclaim re-enters ws_handle_claim and
        // re-submits the SAME job_id. The old unconditional overwrite installed a fresh Queued/home=-1
        // shell over the live Running, decomposed job while leaving stages_by_job_[id] populated — so the
        // shell never re-decomposed (jobs_needing_decomposition skips an already-staged id), went invisible
        // to reap_stalled (Queued), and a later bot 'cancel' silently Cancelled it -> withdraw-on-terminal
        // yanked the pooled head stage forever (the leave-and-never-return). Refuse the demotion: if the
        // existing entry is NON-TERMINAL and its DAG is ALREADY admitted, DROP the fresh job and keep the
        // original intact (home pin, stages, pooled head, and its wait clock all
        // survive). The original stays Running so reap_stalled's 300s self-heal still bounds it and the bot
        // can no longer silently cancel it. Nothing is re-anchored: the wait clock lives on the surviving job
        // (JobWaitClock), and the fresh job's goes with it. register_submitter re-pointed result delivery to the
        // reclaiming session before this call, so dropping is safe. The locked state()+install in one
        // critical section is TOCTOU-safe: reap_stalled/cancel/on_stage_failed all flip state under mu_, so
        // a just-terminated original is observed terminal here and falls through to a normal install.
        if (auto ex = jobs_.find(id); ex != jobs_.end()) {
            const JobState st = ex->second->state();
            const bool live = (st != JobState::Done && st != JobState::Failed
                                                     && st != JobState::Cancelled);
            // PRE-DECOMPOSE DEDUP (idempotency-window fix): the original guard only refloated once the
            // DAG was admitted (stages_by_job_ populated), so a duplicate submit that arrived BEFORE
            // decomposition — OR any re-submit of an ATOMIC job, which never decomposes and so never
            // gets a stages_by_job_ entry at all — fell through and OVERWROTE the live job with a fresh
            // Queued shell. That double-published JobSubmitted/DemandUpdated and reset the wait clock
            // the urgency order depends on. Dedup on the stable job id alone: if an entry
            // for this id is still LIVE (non-terminal), drop the fresh job and keep the original intact,
            // regardless of whether it has decomposed yet. (A terminal id falls through to a normal
            // install — true id-reuse after completion is still allowed.)
            if (live) {
                refloated = true;
            }
            else if (st == JobState::Done && ex->second->renew_result_revision()) {
                // RESULT-STILL-CACHED RE-DELIVERY: the bot lost the original result_ready (its WS
                // was torn down by a restart just as this job finished) and re-submitted the same
                // id. The result is still on the (not-yet-reaped) Done job, so don't re-run it —
                // re-deliver the cached result to the reclaiming session, which register_submitter
                // already re-pointed. Renew the delivery version while mu_
                // excludes release_result: a delayed old acknowledgement must
                // not erase the bytes before the queued redelivery reaches it.
                // Drop the fresh job like a refloat; re-publish JobDone below.
                refloated      = true;
                redeliver_done = true;
                done_bytes     = ex->second->result_meta().size;
                attempt_id     = ex->second->attempt_id();
            }
        }
        if (!refloated) {
            jobs_[id] = std::move(job);   // true first-submit, or post-terminal id reuse: unchanged
            // Enqueue admission before another queue observer can complete it.
            // EventBus invokes callbacks asynchronously, outside this lock.
            if (bus_) bus_->publish(JobSubmitted{id, static_cast<int>(kind), attempt_id});
        } else if (redeliver_done && bus_) {
            bus_->publish(JobDone{id, done_bytes, -1.0, -1.0, attempt_id});
        }
    }
    if (redeliver_done) {
        spdlog::info("[reclaim] job {} re-submit: re-delivering cached result ({} bytes), no re-run", id, done_bytes);
    }
    else if (refloated) {
        spdlog::info("[reclaim] job {} re-submit preserved live decomposed DAG (fresh job dropped)", id);
    }
    if (bus_ && !refloated) {
        // Demand signal — every submission counts as 1.0 request for
        // the job's primary model. DemandTracker subscribes to
        // DemandUpdated and rolls it into its decay-weighted window;
        // PinnedHostCache consults that window to decide bilateral
        // mirroring (EXPECTATIONS.md §4 + §5(5)).
        if (!primary.label.empty()) {
            bus_->publish(DemandUpdated{primary, 1.0});
        }
    }
}

bool WorkQueue::cancel(const Job& expected_attempt, std::optional<int> required_lane) {
    const auto& id = expected_attempt.id();
    EventBus* bus = nullptr;
    foxburrow::StageBus* sb = nullptr;
    std::vector<StageId> cascaded;
    std::vector<StageId> job_stage_ids;   // all of this job's minted ids → clear_stages
    std::vector<std::shared_ptr<Stage>> job_stages;   // → clear_input_cache
    bool job_was_present = false;
    std::uint64_t attempt_id = 0;
    {
        std::lock_guard lk(mu_);
        auto it = jobs_.find(id);
        if (it == jobs_.end() || it->second.get() != &expected_attempt) return false;
        if (required_lane && !job_occupies_lane_locked(expected_attempt, *required_lane))
            return false;
        // #7: only cancel a job that is in a cancellable (non-terminal) state. An already Done/Failed/
        // Cancelled job must NOT be overwritten to Cancelled nor re-publish JobCancelled (that
        // contradicts the only-live contract and double-publishes a terminal). This STILL force-cancels
        // Queued / Assigned / RUNNING jobs — the GpuOffline force-cancel of running composites (#58)
        // depends on that, so the only-terminal check is the correct narrowing.
        {
            const JobState cur = it->second->state();
            if (cur == JobState::Done || cur == JobState::Failed || cur == JobState::Cancelled)
                return false;
        }
        if (!it->second->set_state(JobState::Cancelled)) return false;
        job_was_present = true;
        attempt_id = it->second->attempt_id();
        auto sit = stages_by_job_.find(id);
        if (sit != stages_by_job_.end()) {
            job_stage_ids = sit->second;   // copy: cleared on the StageBus after we drop mu_
            job_stages.reserve(sit->second.size());
            for (const auto& sid : sit->second) {
                auto s = stages_.find(sid);
                if (s == stages_.end()) continue;
                job_stages.push_back(s->second.stage);   // → clear_input_cache below
                auto st = s->second.stage->state();
                if (st != StageState::Done && st != StageState::Failed) {
                    s->second.stage->set_state(StageState::Cancelled);
                    cascaded.push_back(sid);
                }
            }
        }
        // #67: drop this job's decomposition INDEX so a later re-submit of the same id re-decomposes
        // cleanly (jobs_needing_decomposition skips an id that still has a stages_by_job_ entry; without
        // this a gpu_offline-cancelled composite that gets re-claimed wedges forever — the re-install
        // overwrites the Job but the stale index hides it from decomposition). INDEX only — the stages_
        // records linger so a stage still finishing on a GPU keeps its record and its terminal still
        // releases the lane; a later re-admit overwrites the stale records by id.
        stages_by_job_.erase(id);
        bus = bus_;
        sb = stage_bus_;
    }
    // EAGER bus cleanup: free this job's published intermediates NOW rather than
    // leaving them pinned ~120s until reap_terminal. Mirrors on_stage_failed
    // (c03199e). Done outside mu_ (StageBus has its own lock); clear_stages on
    // absent keys is a no-op, so the later reap_terminal sweep is harmless.
    if (sb && job_was_present && !job_stage_ids.empty()) {
        sb->clear_stages(job_stage_ids);
    }
    // …and each stage's retained OOM-retry inputs, which clear_stages does not
    // touch. A cancelled stage will never re-run, so the cache has no purpose.
    for (const auto& s : job_stages) if (s) s->clear_input_cache();
    if (bus && job_was_present) {
        bus->publish(JobCancelled{id, attempt_id});
        for (const auto& sid : cascaded) {
            bus->publish(StageCancelled{sid, id});
        }
    }
    return true;
}

bool WorkQueue::admit_stage_dag(const Job& expected_attempt,
                                std::vector<std::shared_ptr<Stage>> stages)
{
    std::lock_guard lk(mu_);
    const auto& job_id = expected_attempt.id();
    auto jit = jobs_.find(job_id);
    if (jit == jobs_.end() || jit->second.get() != &expected_attempt) return false;
    const JobState js = jit->second->state();
    if (js == JobState::Cancelled || js == JobState::Failed || js == JobState::Done)
        return false;
    const auto scheduling = jit->second->scheduling_snapshot();
    for (const auto& stage : stages) {
        if (!stage) throw std::invalid_argument("admit_stage_dag: null stage");
        stage->set_attempt_id(expected_attempt.attempt_id());
        stage->attach_wait_clock(jit->second->wait_clock_ptr());
    }
    // Position is the DAG-local identity. The immutable attempt ID prevents
    // aliasing after retention cleanup erases admit_gen_: a cancelled runner
    // may still finish long after its Job and stage records have been reaped.
    const std::uint32_t gen = admit_gen_[job_id]++;
    const std::string id_prefix = job_id + "~"
        + std::to_string(expected_attempt.attempt_id()) + "." + std::to_string(gen);
    std::vector<StageId> index_to_id(stages.size());
    for (std::size_t i = 0; i < stages.size(); ++i) {
        index_to_id[i] = id_prefix + "#" + std::to_string(i);
        stages[i]->set_id(index_to_id[i]);
    }
    if (gen > 0)
        spdlog::info("work_queue: job {} re-admitted (generation {}) — minting stage ids "
                     "under '{}' so they cannot alias a prior run's live stages",
                     job_id, gen, id_prefix);
    // Topological lint: every edge must point at a STRICTLY-earlier stage (producer before consumer in the
    // vector). That guarantees acyclicity, a single producer per index, and an in-range index — so a take()
    // or `after` can never block forever on a missing or future producer. A violation is a decomposer bug,
    // caught LOUDLY here rather than as a silent hang.
    for (std::size_t i = 0; i < stages.size(); ++i) {
        auto check = [&](const OutputRef& ref, const char* kind) {
            if (ref.producer_index < 0 || ref.producer_index >= static_cast<int>(i)) {
                throw std::runtime_error(
                    "admit_stage_dag: " + index_to_id[i] + " has a " + kind +
                    " edge to out-of-order producer_index " +
                    std::to_string(ref.producer_index) + " (must be 0.." + std::to_string(i) + "-1)");
            }
        };
        for (const auto& ref : stages[i]->inputs()) check(ref, "data");
        for (const auto& ref : stages[i]->after())  check(ref, "control");
        stages[i]->resolve_refs(index_to_id);
    }
    auto& by_job = stages_by_job_[job_id];
    by_job.reserve(by_job.size() + stages.size());
    for (auto& s : stages) {
        const auto& sid = s->id();
        StageBookkeeping bk;
        bk.stage = s;
        bk.owner = jit->second;
        bk.admission_generation = gen;
        stages_[sid] = std::move(bk);
        by_job.push_back(sid);
        // Pre-declare every output slot on the shared StageBus with
        // its consumer count. Without this, publish() finds refcount=0
        // and drops the tensor; the downstream stage's take() then
        // sees an undefined tensor.
        if (stage_bus_) {
            auto& last = stages_[sid].stage;
            for (const auto& decl : last->outputs()) {
                stage_bus_->declare(last->id(), decl.slot, decl.consumer_count);
            }
        }
    }
    // Mark root stages Ready — no data inputs AND no control-ordering deps. A stage with only `after`
    // edges stays Pending until on_stage_complete's rescan sees its producers Done.
    for (auto& s : stages) {
        if (s->inputs().empty() && s->after().empty()) {
            s->set_state(StageState::Ready);
            if (bus_) bus_->publish(StageReady{s->id(), s->job_id()});
        }
    }
    // (decomposed, its roots Ready: the wait from here is its stages')
    jit->second->wait_clock().admitted(std::chrono::steady_clock::now());
    return true;
}

std::shared_ptr<Job> WorkQueue::get_job(const JobId& id) const {
    std::lock_guard lk(mu_);
    auto it = jobs_.find(id);
    return it == jobs_.end() ? nullptr : it->second;
}

std::shared_ptr<Job> WorkQueue::get_job_for_stage(const StageId& id) const {
    std::lock_guard lk(mu_);
    auto stage = stages_.find(id);
    if (stage == stages_.end()) return nullptr;
    auto owner = stage->second.owner.lock();
    if (!owner) return nullptr;
    auto current = jobs_.find(owner->id());
    return current != jobs_.end() && current->second == owner ? owner : nullptr;
}

std::vector<std::shared_ptr<Job>> WorkQueue::list_jobs(
    std::optional<JobState> state_filter,
    std::optional<JobKind>  kind_filter) const
{
    std::vector<std::shared_ptr<Job>> out;
    std::lock_guard lk(mu_);
    out.reserve(jobs_.size());
    for (const auto& [id, j] : jobs_) {
        if (state_filter && j->state() != *state_filter) continue;
        if (kind_filter  && j->kind()  != *kind_filter)  continue;
        out.push_back(j);
    }
    return out;
}

std::vector<std::shared_ptr<Job>> WorkQueue::jobs_needing_decomposition() const {
    std::vector<std::shared_ptr<Job>> out;
    std::lock_guard lk(mu_);
    for (const auto& [id, j] : jobs_) {
        if (j->state() == JobState::Queued) {
            // Decomposed yet? Track via the stages_by_job_ map — if it
            // already has an entry the DAG was admitted.
            if (stages_by_job_.find(id) == stages_by_job_.end()) {
                out.push_back(j);
            }
        }
    }
    return out;
}

bool WorkQueue::has_ready_preparation() const {
    std::lock_guard lock(mu_);
    for (const auto& [id, entry] : stages_)
        if (entry.stage->role() == StageRole::Prep && entry.stage->state() == StageState::Ready) return true;
    return false;
}

std::vector<std::shared_ptr<Stage>> WorkQueue::ready_stages() const {
    std::vector<std::shared_ptr<Stage>> out;
    std::lock_guard lk(mu_);
    for (const auto& [id, bk] : stages_) {
        if (bk.stage->state() == StageState::Ready) {
            out.push_back(bk.stage);
        }
    }
    return out;
}

std::vector<ComponentDemandSnapshot::Entry> WorkQueue::unfinished_component_consumers() const {
    std::vector<ComponentDemandSnapshot::Entry> result;
    std::lock_guard lock(mu_);
    result.reserve(stages_.size());
    for (const auto& [id, entry] : stages_) {
        (void)id;
        const auto state = entry.stage->state();
        if (state == StageState::Done || state == StageState::Failed || state == StageState::Cancelled) continue;
        auto owner = entry.owner.lock();
        if (!owner) continue;
        const auto current = jobs_.find(owner->id());
        if (current == jobs_.end() || current->second != owner) continue;
        const auto job_state = owner->state();
        if (job_state == JobState::Done || job_state == JobState::Failed || job_state == JobState::Cancelled) continue;
        result.push_back({entry.stage, std::move(owner), entry.exec_gpu, {}});
    }
    return result;
}

UpcomingComponentUses WorkQueue::upcoming_component_uses(const Gpu& card, const StageId& exclude_stage,
                                                        const JobId& exclude_job) const {
    UpcomingComponentUses uses;
    const auto residency = card.residency_snapshot();
    if (std::none_of(residency.begin(), residency.end(), [](const auto& row) { return row.payload.valid(); }))
        return uses;
    // The keep-sets are read outside the queue lock, as capture_component_demand does: a stage's
    // keep_set may resolve its model, which must not run under mu_.
    for (const auto& entry : unfinished_component_consumers()) {
        const auto state = entry.stage->state();
        if (state != StageState::Pending && state != StageState::Ready && state != StageState::Assigned)
            continue;
        if (!exclude_stage.empty() && entry.stage->id() == exclude_stage) continue;
        if (!exclude_job.empty() && entry.stage->job_id() == exclude_job) continue;
        // An assigned stage waits for its own card, not this one.
        if (state == StageState::Assigned
            && (entry.assigned_lane < 0 || !Gpus::initialised()
                || &Gpus::instance().lane(entry.assigned_lane).card() != &card))
            continue;
        for (const auto& key : entry.stage->keep_set(card))
            if (key.hash.valid()) ++uses[key.hash];
    }
    return uses;
}

std::vector<std::shared_ptr<Stage>> WorkQueue::stages_of(const JobId& job_id) const {
    std::vector<std::shared_ptr<Stage>> out;
    std::lock_guard lk(mu_);
    auto it = stages_by_job_.find(job_id);
    if (it == stages_by_job_.end()) return out;
    out.reserve(it->second.size());
    for (const auto& sid : it->second) {
        auto s = stages_.find(sid);
        if (s != stages_.end()) out.push_back(s->second.stage);
    }
    return out;
}

bool WorkQueue::inputs_satisfied_locked(const Stage& s) const {
    for (const auto& ref : s.inputs()) {
        auto pit = stages_.find(ref.producer_stage_id);
        if (pit == stages_.end()) return false;
        auto cit = pit->second.published.find(ref.slot);
        if (cit == pit->second.published.end() || cit->second <= 0) return false;
    }
    // Control-only ordering edges: the producer must be Done. No tensor moves (the data, if any, was
    // handed over a side-channel), so we gate on state rather than a published slot.
    for (const auto& ref : s.after()) {
        auto pit = stages_.find(ref.producer_stage_id);
        if (pit == stages_.end()) return false;
        if (pit->second.stage->state() != StageState::Done) return false;
    }
    return true;
}

bool WorkQueue::assign_stage(const Stage& expected_stage, const Lane& execution_lane,
                             std::uint64_t claim_epoch) {
    std::lock_guard lock(mu_);
    // Offline snapshots use this same queue lock after excluding the card.
    // An assignment either precedes that snapshot or observes Offline here;
    // the earlier runner check alone leaves an admission race.
    if (execution_lane.card().power_status() != Gpu::Power::Online) return false;
    const int lane = execution_lane.index();
    auto found = stages_.find(expected_stage.id());
    if (found == stages_.end() || found->second.stage.get() != &expected_stage) return false;
    const auto owner = found->second.owner.lock();
    const auto current = jobs_.find(expected_stage.job_id());
    if (!owner || current == jobs_.end() || current->second != owner) return false;
    const auto state = owner->state();
    if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) return false;
    if (expected_stage.state() != StageState::Ready) return false;
    if (!found->second.stage->set_state(StageState::Assigned)) return false;
    found->second.exec_gpu = lane;
    if (owner->home_gpu() < 0) {
        owner->set_home_gpu(lane);
        if (bus_) {
            bus_->publish(JobAssigned{owner->id(), lane, owner->attempt_id()});
            bus_->publish(JobAccepted{owner->id(), lane, owner->attempt_id()});
        }
    }
    if (bus_) {
        bus_->publish(StageAssigned{expected_stage.id(), owner->id(), lane});
        bus_->publish(StageClaimed{expected_stage.id(), owner->id(), lane, claim_epoch});
    }
    return true;
}

bool WorkQueue::assign_stage_cohort(
    const std::vector<std::shared_ptr<Stage>>& stages,
    const Lane& execution_lane,
    const std::vector<std::uint64_t>& claim_epochs) {
    if (stages.empty() || stages.size() != claim_epochs.size()) return false;
    std::lock_guard lock(mu_);
    if (execution_lane.card().power_status() != Gpu::Power::Online) return false;
    const int lane = execution_lane.index();
    struct Checked { StageBookkeeping* book; std::shared_ptr<Job> owner; };
    std::vector<Checked> checked;
    checked.reserve(stages.size());
    for (const auto& stage : stages) {
        if (!stage || stage->state() != StageState::Ready) return false;
        auto found = stages_.find(stage->id());
        if (found == stages_.end() || found->second.stage != stage) return false;
        auto owner = found->second.owner.lock();
        const auto current = jobs_.find(stage->job_id());
        if (!owner || current == jobs_.end() || current->second != owner) return false;
        const auto state = owner->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
            return false;
        checked.push_back({&found->second, std::move(owner)});
    }
    for (std::size_t index = 0; index < stages.size(); ++index) {
        const auto& stage = stages[index];
        if (!stage->set_state(StageState::Assigned)) {
            for (std::size_t rollback = 0; rollback < index; ++rollback)
                stages[rollback]->set_state(StageState::Ready);
            return false;
        }
        checked[index].book->exec_gpu = lane;
        auto& owner = checked[index].owner;
        if (owner->home_gpu() < 0) {
            owner->set_home_gpu(lane);
            if (bus_) {
                bus_->publish(JobAssigned{owner->id(), lane, owner->attempt_id()});
                bus_->publish(JobAccepted{owner->id(), lane, owner->attempt_id()});
            }
        }
        if (bus_) {
            bus_->publish(StageAssigned{stage->id(), owner->id(), lane});
            bus_->publish(StageClaimed{stage->id(), owner->id(), lane, claim_epochs[index]});
        }
    }
    return true;
}

void WorkQueue::on_stage_started(const StageId& id, int gpu_index) {
    JobId       job_id;
    std::string op_tag;
    {
        std::lock_guard lk(mu_);
        auto it = stages_.find(id);
        if (it == stages_.end()) return;
        const auto owner = it->second.owner.lock();
        const auto current = jobs_.find(it->second.stage->job_id());
        if (!owner || current == jobs_.end() || current->second != owner) return;
        const auto state = owner->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
            return;
        if (it->second.stage->state() != StageState::Running) return;
        it->second.exec_gpu = gpu_index;   // record the GPU this stage runs on (consumer-locality)
        job_id = it->second.stage->job_id();
        op_tag = it->second.stage->op_tag();
        // Liveness stamp for the stall watchdog — see StageBookkeeping.
        it->second.started_at = std::chrono::steady_clock::now();
        it->second.op_tag     = op_tag;
        if (bus_) bus_->publish(StageStarted{id, job_id, gpu_index, op_tag});
    }
}

bool WorkQueue::start_stage_cohort(
    const std::vector<std::shared_ptr<Stage>>& stages, int gpu_index) {
    if (stages.empty()) return false;
    std::lock_guard lk(mu_);
    std::vector<StageBookkeeping*> books;
    books.reserve(stages.size());
    const auto restore_survivors = [&] {
        for (const auto& member : stages) {
            if (!member) continue;
            const auto state = member->state();
            if (state != StageState::Done && state != StageState::Failed
                && state != StageState::Cancelled)
                member->set_state(StageState::Ready);
        }
    };
    for (const auto& stage : stages) {
        if (!stage || stage->state() != StageState::Assigned) {
            restore_survivors();
            return false;
        }
        auto found = stages_.find(stage->id());
        if (found == stages_.end() || found->second.stage != stage) {
            restore_survivors();
            return false;
        }
        auto owner = found->second.owner.lock();
        const auto current = jobs_.find(stage->job_id());
        if (!owner || current == jobs_.end() || current->second != owner) {
            restore_survivors();
            return false;
        }
        const auto state = owner->state();
        if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
            { restore_survivors(); return false; }
        books.push_back(&found->second);
    }
    for (std::size_t index = 0; index < stages.size(); ++index) {
        const auto& stage = stages[index];
        if (!stage->set_state(StageState::Running))
            throw std::logic_error("validated cohort member refused Running transition");
        auto* book = books[index];
        book->exec_gpu = gpu_index;
        book->started_at = std::chrono::steady_clock::now();
        book->op_tag = stage->op_tag();
        if (bus_) bus_->publish(StageStarted{stage->id(), stage->job_id(),
                                             gpu_index, stage->op_tag()});
    }
    return true;
}

bool WorkQueue::job_occupies_lane_locked(const Job& job, int lane) const {
    if (lane < 0) return false;
    const auto state = job.state();
    if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled)
        return false;
    // An explicit lane pin is binding even between stages. An unpinned job's
    // first home lane is history and must never determine offline impact.
    if (const auto pin = job.pinned_gpu(); pin && *pin == lane
        && (state == JobState::Assigned || state == JobState::Running)) return true;
    const auto admitted = stages_by_job_.find(job.id());
    if (admitted == stages_by_job_.end()) return false;
    for (const auto& id : admitted->second) {
        const auto entry = stages_.find(id);
        if (entry == stages_.end() || entry->second.exec_gpu != lane) continue;
        const auto owner = entry->second.owner.lock();
        if (!owner || owner.get() != &job) continue;
        const auto stage_state = entry->second.stage->state();
        if (stage_state == StageState::Assigned || stage_state == StageState::Running)
            return true;
    }
    return false;
}

std::vector<std::shared_ptr<Job>> WorkQueue::jobs_on_execution_lane(int lane) const {
    std::lock_guard lock(mu_);
    std::vector<std::shared_ptr<Job>> jobs;
    for (const auto& [id, job] : jobs_)
        if (job_occupies_lane_locked(*job, lane)) jobs.push_back(job);
    return jobs;
}

int WorkQueue::stage_exec_gpu(const StageId& id) const {
    std::lock_guard lk(mu_);
    auto it = stages_.find(id);
    return it == stages_.end() ? -1 : it->second.exec_gpu;
}

int WorkQueue::job_running_exec_gpu(const JobId& job) const {
    std::lock_guard lk(mu_);
    for (const auto& [sid, bk] : stages_) {
        (void)sid;
        if (!bk.stage || bk.stage->job_id() != job) continue;
        if (bk.stage->state() == StageState::Running && bk.exec_gpu >= 0)
            return bk.exec_gpu;
    }
    return -1;
}

void WorkQueue::on_stage_complete(const StageId& id) {
    // (a video job's stages still to finish: weighed below, for Job::weights_done)
    std::vector<std::shared_ptr<Stage>> unfinished;
    std::vector<std::pair<StageId, JobId>> newly_ready;
    JobId done_job_id;
    std::shared_ptr<Job> completed_owner;
    std::unique_ptr<JobResult> result;
    bool storage_consumers_complete = false;
    {
        std::lock_guard lk(mu_);
        auto it = stages_.find(id);
        if (it == stages_.end()) return;
        const auto owner = it->second.owner.lock();
        const auto current = jobs_.find(it->second.stage->job_id());
        if (!owner || current == jobs_.end() || current->second != owner) return;
        // Only the executor calls this after its completion barrier. A late
        // or repeated completion cannot reopen a terminal stage or job.
        const auto job_state = owner->state();
        if (job_state == JobState::Done || job_state == JobState::Failed ||
            job_state == JobState::Cancelled) return;
        const StageState cur = it->second.stage->state();
        if (cur == StageState::Done || cur == StageState::Cancelled || cur == StageState::Failed) {
            return;
        }
        if (!it->second.stage->set_state(StageState::Done)) return;
        result = it->second.stage->take_job_result();
        completed_owner = owner;
        it->second.finished_at = std::chrono::steady_clock::now();   // watchdog liveness
        done_job_id = it->second.stage->job_id();
        for (const auto& decl : it->second.stage->outputs()) {
            it->second.published[decl.slot]++;
        }
        for (auto& [sid, bk] : stages_) {
            if (bk.stage->state() != StageState::Pending) continue;
            if (inputs_satisfied_locked(*bk.stage)) {
                bk.stage->set_state(StageState::Ready);
                newly_ready.emplace_back(sid, bk.stage->job_id());
            }
        }
        bool has_storage_consumer = false;
        storage_consumers_complete = true;
        if (auto admitted = stages_by_job_.find(done_job_id);
            admitted != stages_by_job_.end()) {
            for (const auto& stage_id : admitted->second) {
                const auto found = stages_.find(stage_id);
                if (found != stages_.end() && owner->stage_consumes_request_storage(
                        found->second.stage->op_tag(),
                        found->second.stage->role() == StageRole::Prep)) {
                    has_storage_consumer = true;
                    if (found->second.stage->state() != StageState::Done) {
                        storage_consumers_complete = false;
                        break;
                    }
                }
            }
        }
        storage_consumers_complete = storage_consumers_complete && has_storage_consumer;
        if (const auto* generate = dynamic_cast<const GenerateJob*>(owner.get());
            generate && family_is_video(generate->family()) && !owner->weights_done()) {
            if (auto admitted = stages_by_job_.find(done_job_id); admitted != stages_by_job_.end())
                for (const auto& stage_id : admitted->second) {
                    const auto found = stages_.find(stage_id);
                    if (found == stages_.end()) continue;
                    const auto state = found->second.stage->state();
                    if (state != StageState::Done && state != StageState::Failed && state != StageState::Cancelled)
                        unfinished.push_back(found->second.stage);
                }
        }
    }
    // The video's last weighted stage is done: what is left (its encode) uses
    // the card's encoder and no model (Stage::uses_model_weights). THE MARK
    // (design 1.1, 2026-12-18): the encode's session and memory are reserved
    // first (Gpu::reserve_encode, on the card that holds the decoded clip, else
    // the card that holds the job), and only then does the job let go of the
    // card's lane and video slot (Gpu::JobReservation::weights_done) and of its
    // main-lane slot (Job::counts_toward_main_lane), so the next job starts
    // during the encode and can never take what the encode needs. When the hold
    // cannot be taken the job keeps its lane and slot until its encode is done.
    // Prep stages are not weighed: they run off the cards, on no lane (the
    // encode's host-storage prep waits for the decodes, so it is still to run
    // when the last of them completes).
    const auto runs_on_card = [](const auto& stage) { return stage->role() != StageRole::Prep; };
    // (one completion at a time is at the mark: begin_encode_mark, given back below)
    if (std::ranges::any_of(unfinished, runs_on_card)
        && std::ranges::none_of(unfinished, [&](const auto& stage) {
               return runs_on_card(stage) && stage->uses_model_weights();
           })
        && completed_owner->begin_encode_mark()) {
        struct MarkEnd {
            Job& job;
            ~MarkEnd() { job.end_encode_mark(); }
        } mark_end{*completed_owner};
        std::vector<std::shared_ptr<Stage>> encodes;
        for (const auto& stage : unfinished)
            if (runs_on_card(stage)) encodes.push_back(stage);
        const auto& job = completed_owner->id();
        const auto attempt = completed_owner->attempt_id();
        if (completed_owner->weights_done()) {
            // (marked by the completion that was here before this one)
        } else if (!Gpus::initialised()) {
            // (no cards: a tool or a test. There is no session or memory to hold and no lane to keep)
            completed_owner->mark_weights_done();
            if (bus_) {
                try { bus_->publish(JobWeightsDone{job, attempt}); }
                catch (...) {}
            }
        } else if (encodes.size() != 1) {
            spdlog::error("[encode-hold] job={} attempt={} has {} weightless stages left (defect: one encode is "
                          "expected); it keeps its lane", job, attempt, encodes.size());
        } else {
            auto& gpus = Gpus::instance();
            Gpu* held = nullptr;
            int asked = -1;
            std::string reason;
            try {
                StageBus* bus = nullptr;
                {
                    std::lock_guard lk(mu_);
                    bus = stage_bus_;
                }
                const auto inputs = bus ? encodes.front()->retained_inputs(*bus) : std::vector<torch::Tensor>{};
                if (inputs.empty() || !inputs.front().defined() || !inputs.front().is_cuda()) {
                    reason = "its decoded clip is not on a card";
                } else {
                    Gpu* const clip_card = &gpus.card(inputs.front().device().index());
                    Gpu* const row_card = gpus.card_holding_job(job, attempt);
                    for (Gpu* const card : {clip_card, row_card == clip_card ? nullptr : row_card}) {
                        if (!card) continue;
                        asked = card->cuda_index();
                        if (card->reserve_encode(*encodes.front(), completed_owner, inputs, reason)) {
                            held = card;
                            break;
                        }
                    }
                }
            } catch (const std::exception& error) {
                reason = error.what();
                if (const auto line = reason.find('\n'); line != std::string::npos) reason.resize(line);
            }
            if (held) {
                // (rows of this job on other cards stop holding lanes, then go as at a migration)
                gpus.mark_job_reservations_weights_done(job, attempt);
                gpus.move_job_reservation(job, attempt, held->cuda_index());
                if (bus_) {
                    try { bus_->publish(JobWeightsDone{job, attempt}); }
                    catch (...) {}
                }
            } else {
                spdlog::warn("[encode-hold] action=refused job={} attempt={} cuda={} reason={} (it keeps its lane "
                             "and slot until its encode is done)", job, attempt, asked, reason);
            }
        }
    }
    // Every declared encoded-input consumer has returned and published its
    // derived storage. Retire the receive allocations and their ledger claims
    // outside the queue lock; later stages retain only presence metadata.
    if (storage_consumers_complete) completed_owner->release_request_storage();
    if (bus_) {
        // StageDone for the just-finished stage (PLAN.md §1.9 — event
        // catalog completion; consumed by the scheduler for
        // wake-on-finish and by per-op observability).
        try { bus_->publish(StageDone{id, done_job_id, /*duration_ms=*/0.0}); }
        catch (...) {}
        for (const auto& [sid, jid] : newly_ready) {
            try { bus_->publish(StageReady{sid, jid}); } catch (...) {}
        }
    }
    if (result) on_job_complete(*completed_owner, std::move(*result));
}

bool WorkQueue::requeue_stage(const StageId& id) {
    EventBus*   bus = nullptr;
    JobId       job_id;
    int         attempt = 0;
    {
        std::lock_guard lk(mu_);
        auto it = stages_.find(id);
        if (it == stages_.end()) return false;
        const auto owner = it->second.owner.lock();
        const auto current = jobs_.find(it->second.stage->job_id());
        if (!owner || current == jobs_.end() || current->second != owner) return false;
        auto& st = *it->second.stage;

        // Never resurrect a stage the cancel / stall-watchdog / cascade path already
        // finished with — that would re-run work for a job the bot has been told died.
        const StageState s = st.state();
        if (s == StageState::Done || s == StageState::Failed || s == StageState::Cancelled)
            return false;

        // Bounded, else a stage too big for ANY card walks the fleet offlining every GPU.
        if (st.requeue_count() >= Stage::kMaxRequeues) return false;

        // The job must still be live; requeueing into a terminal job strands the stage.
        job_id = st.job_id();
        auto j = jobs_.find(job_id);
        if (j == jobs_.end()) return false;
        const JobState jst = j->second->state();
        if (jst == JobState::Failed || jst == JobState::Done || jst == JobState::Cancelled)
            return false;

        st.note_requeue();
        st.reset_oom_attempts();   // fresh in-place budget on the new card (RT-1)
        attempt = st.requeue_count();
        // Back to Ready: the driver's next tick picks it up in ready_stages() and
        // re-admits it (admit is idempotent), then place() picks a feasible card.
        // There is no stale Claimed pool entry to re-float — try_claim's caller
        // withdraws (erases) the entry unconditionally, so nothing is left behind.
        // exec_gpu is cleared so a downstream consumer doesn't get charged
        // peer-PCIe locality to the card we just offlined, and so stage_exec_gpu
        // can't name a dead GPU.
        // (Running -> Ready: its run stops counting as served and its job's wait resumes, JobWaitClock)
        st.set_state(StageState::Ready);
        it->second.exec_gpu = -1;
        bus = bus_;
    }
    spdlog::warn("[workqueue] stage {} re-queued to the ready pool (attempt {}/{}) after an "
                 "unrecoverable single-card OOM — job {} continues on another GPU",
                 id, attempt, Stage::kMaxRequeues, job_id);
    if (bus) bus->publish(StageReady{id, job_id});
    return true;
}

void WorkQueue::on_stage_failed(const StageId& id, std::string error) {
    EventBus* bus = nullptr;
    foxburrow::StageBus* sb = nullptr;
    JobId job_id;
    std::vector<std::pair<StageId, JobId>> cascaded_failed;
    std::vector<StageId> job_stage_ids;   // all of this job's minted ids → clear_stages
    // The Stage objects themselves, so their take_or_cached input caches can be
    // released at the same door. clear_stages frees what the bus holds; it does
    // NOT touch what a stage retained for an in-place OOM retry, and the ONLY
    // caller of clear_input_cache is the runner's SUCCESS path. So the stage
    // that actually failed kept its inputs pinned as untracked CUDA bytes until
    // reap_terminal swept the job ~metadata_ttl_seconds later — and the comment
    // there claims "the heavy CUDA tensors were already freed at the failure
    // door", which was not true for that one stage. It matters most when the
    // failing stage is the one holding a large pixel input (a hires_encode's
    // full-resolution fp32 ESRGAN output).
    std::vector<std::shared_ptr<Stage>> job_stages;
    bool job_now_failed = false;
    std::uint64_t attempt_id = 0;
    std::string err_copy;
    {
        std::lock_guard lk(mu_);
        auto it = stages_.find(id);
        if (it == stages_.end()) return;
        // Failure publication is terminal-idempotent under the queue lock.
        // Composite members can be cancelled or completed independently while
        // their physical wrapper is unwinding; a late wrapper error must not
        // overwrite that terminal or emit a contradictory StageFailed event.
        const auto prior_state = it->second.stage->state();
        if (prior_state == StageState::Done || prior_state == StageState::Failed
            || prior_state == StageState::Cancelled) return;
        if (const auto prior_owner = it->second.owner.lock()) {
            const auto owner_state = prior_owner->state();
            if (owner_state == JobState::Done || owner_state == JobState::Failed
                || owner_state == JobState::Cancelled) return;
        }
        it->second.stage->set_error(error);
        it->second.stage->set_state(StageState::Failed);
        job_id = it->second.stage->job_id();

        // A stage can affect only the immutable owner and admission that
        // created it. Its ID is never recycled after metadata retention.
        const auto stage_gen = it->second.admission_generation;
        std::uint32_t cur_gen = 0;
        if (auto g = admit_gen_.find(job_id); g != admit_gen_.end() && g->second > 0)
            cur_gen = g->second - 1;
        const auto owner = it->second.owner.lock();
        const auto current = jobs_.find(job_id);
        const bool stale_gen = stage_gen < cur_gen || !owner
            || current == jobs_.end() || current->second != owner;
        if (stale_gen) {
            spdlog::warn("[gen-fence] stale stage {} (generation {}) failed after "
                         "job {} was re-admitted at generation {} — terminalizing "
                         "the stage only; job record, cascade and index untouched",
                         id, stage_gen, job_id, cur_gen);
        }

        auto by_job = stale_gen ? stages_by_job_.end()
                                : stages_by_job_.find(job_id);
        if (stale_gen) {
            // The stale stage still releases its OWN retained inputs below.
            job_stages.push_back(it->second.stage);
        }
        if (by_job != stages_by_job_.end()) {
            job_stage_ids = by_job->second;   // copy: cleared on the StageBus after we drop mu_
            job_stages.reserve(by_job->second.size() + 1);
            job_stages.push_back(it->second.stage);   // the stage that FAILED — the leak
            for (const auto& sid : by_job->second) {
                if (sid == id) continue;
                auto s = stages_.find(sid);
                if (s == stages_.end()) continue;
                job_stages.push_back(s->second.stage);
                auto st = s->second.stage->state();
                if (st != StageState::Done && st != StageState::Failed
                    && st != StageState::Cancelled) {
                    s->second.stage->set_error("cascade from " + id);
                    s->second.stage->set_state(StageState::Failed);
                    cascaded_failed.emplace_back(sid, job_id);
                }
            }
        }
        sb = stage_bus_;
        auto j = stale_gen ? jobs_.end() : jobs_.find(job_id);
        if (j != jobs_.end()) {
            // Terminal-idempotent at the JOB level: only flip the job Failed
            // and publish JobFailed if it is not already terminal. A composite
            // job can reach terminal via GpuOffline's cancel()/on_job_failed
            // racing this runner-side stage failure; without this guard both
            // would emit a JobFailed (and a Cancelled job would be flipped).
            const JobState jst = j->second->state();
            if (jst != JobState::Failed && jst != JobState::Done
                                        && jst != JobState::Cancelled) {
                if (!j->second->fail("stage " + id + " failed: " + error)) return;
                err_copy = j->second->error_message();
                job_now_failed = true;
                attempt_id = j->second->attempt_id();
                // B2: drop this job's decomposition INDEX (mirroring cancel()/reap_terminal) so a later
                // re-submit of the SAME job_id re-decomposes cleanly. Without it, jobs_needing_
                // decomposition() skips the re-claimed (fresh Queued) job because the stale index still
                // lists this failed run's stage ids → it never decomposes/runs/terminates = silent wedge
                // (audit B2). INDEX only: stages_ records linger so an in-flight sibling keeps its record +
                // its terminal still releases the lane; the re-admit overwrites the stale records by id.
                // job_stage_ids was already copied (above) so the cascade + clear_stages are unaffected.
                stages_by_job_.erase(job_id);
            }
        }
        bus = bus_;
    }
    // EAGER bus cleanup on the failure path (mirrors reap_terminal/reap_stalled, but
    // immediately instead of after metadata_ttl_seconds). A stage OOM cascade-fails the
    // job here, but reap_terminal only sweeps it ~120s later — until then every
    // already-published intermediate (text-encode embeds, the denoise x_final latent the
    // OOMing VAE was about to take) stays PINNED as live CUDA bytes the VRAM registry does
    // not track. Under an OOM storm that is a positive-feedback leak: each failure pins
    // GBs for 120s → less free VRAM → more OOMs → more pinned failed-job tensors. Free them
    // NOW. Done OUTSIDE mu_ (StageBus has its own mutex; reap_* also clear outside our lock).
    // Gate on job_now_failed so a late stage-fail racing a Done/Cancelled job does not wipe
    // a still-live job's bus; clear_stages on absent keys is itself a no-op (no double-free:
    // it only erases map entries, dropping each tensor's refcount exactly once). Any sibling
    // still parked in take() on a cleared slot is woken to abort; a sibling that publish()es
    // to a now-erased slot no-ops (the tensor frees on its own scope exit).
    if (sb && job_now_failed && !job_stage_ids.empty()) {
        sb->clear_stages(job_stage_ids);
    }
    // Release the retained inputs too. Safe unconditionally: every stage here is
    // terminal (failed or cascade-failed) and will never re-run, and the cache
    // exists only to let an OOM'd stage retry IN PLACE — a door we have already
    // passed. Outside mu_ for the same reason clear_stages is: dropping tensor
    // refcounts can run destructors we do not want under the queue lock.
    for (const auto& s : job_stages) if (s) s->clear_input_cache();
    if (bus) {
        bus->publish(StageFailed{id, job_id, std::move(error)});
        for (const auto& [sid, jid] : cascaded_failed) {
            bus->publish(StageFailed{sid, jid, "cascade from " + id});
        }
        if (job_now_failed) {
            const ErrorClass ec = classify_error(err_copy);
            bus->publish(JobFailed{job_id, std::move(err_copy), ec, attempt_id});
        }
    }
}

namespace {

// RTT BUDGETS — what a job of this family is EXPECTED to take end to end.
//
// Not an SLA and nothing enforces them; they exist so the completion line can
// mark its own outliers. Reading a log for "which of these 4000 numbers is
// wrong" is a job for the machine, and an outlier is usually the first visible
// symptom of a fault that has not yet produced an error line -- an evict/reload
// thrash, a stage waiting on a lock, a card quietly falling back to stock.
//
// 0 = no budget, never flagged. Anima is deliberately unbudgeted: its cost
// spans img2img, hires and 2048^2 by an order of magnitude, so any single
// number would either cry wolf or say nothing.
double rtt_budget_ms(const Job& j) {
    if (const auto* gj = dynamic_cast<const GenerateJob*>(&j)) {
        switch (gj->family()) {
            case ModelFamily::LTX:
            case ModelFamily::MinimaxH3: return 30000.0;   // typically 10-25s
            case ModelFamily::Anima:     return 0.0;       // wildcard by nature
            case ModelFamily::Moss:      return 0.0;       // 50 guided steps of a 5B DiT: no single budget
            default:                     return 4000.0;    // SDXL and friends
        }
    }
    return 0.0;
}

const char* rtt_family_name(const Job& j) {
    if (const auto* gj = dynamic_cast<const GenerateJob*>(&j))
        return family_to_string(gj->family()).data();
    switch (j.kind()) {
        case JobKind::Upscale:  return "upscale";
        case JobKind::Bgremove: return "bgremove";
        case JobKind::Embed:    return "embed";
        case JobKind::Tag:      return "tag";
        default:                return "job";
    }
}

}  // namespace

void WorkQueue::on_job_complete(const Job& expected_attempt, JobResult result) {
    const auto& id = expected_attempt.id();
    std::size_t result_bytes = 0;
    EventBus* bus = nullptr;
    bool became_done = false;
    // Per-kind TrafficStats recording fields — captured under mu_, recorded
    // AFTER it is released (TrafficStats takes its own lock; keep it off our
    // mu_ to avoid any lock-ordering coupling). Only populated when THIS call
    // performed the Done transition (became_done) so each real completion is
    // recorded exactly once.
    bool record_traffic = false;
    TrafficKind tk = TrafficKind::Generate;
    std::string tk_model;
    int tk_worker = -1;
    double tk_runtime_ms = 0.0;
    // RTT instrumentation, captured under mu_ and emitted after it is released.
    bool        rtt_log      = false;
    std::string rtt_fam;
    // queue/exec start at the -1 "not measured" sentinel: their guards can decline (zero
    // timestamps, a backward clock step), and now that JobDone carries them onto the wire a
    // defaulted 0.0 would publish as a plausible measured value instead of being omitted.
    double      rtt_total_ms = 0.0, rtt_waited_ms = -1.0, rtt_served_ms = -1.0;
    double      rtt_budget   = 0.0;
    std::size_t rtt_stages   = 0;
    int         rtt_gpu      = -1;
    {
        std::lock_guard lk(mu_);
        auto it = jobs_.find(id);
        if (it == jobs_.end() || it->second.get() != &expected_attempt) return;
        // WorkQueue publishes queued atomic results only after run returns.
        // An already-completed attempt keeps its current delivery version: a
        // REST reader may have acknowledged it, or reclaim may have renewed
        // it. A repeated callback must not reinstall bytes or invalidate tokens.
        if (it->second->state() == JobState::Done) return;
        if (it->second->state() != JobState::Failed
            && it->second->state() != JobState::Cancelled) {
            it->second->set_result(std::move(result));
            it->second->set_state(JobState::Done);   // stamps completed_at
            became_done = true;
            // Release the DAG-decomposition index on the Done transition — same as the
            // cancel / on_stage_failed / on_job_failed doors already do. Without this a
            // later same-id re-submit is skipped by jobs_needing_decomposition() (the
            // stages_by_job_ entry still hits), so it wedges in Queued forever and
            // permanently burns a main-lane slot — the burrow degrades to zero capacity
            // one wedged id at a time.
            // Stage count BEFORE the index is dropped — it is part of the RTT
            // picture (a job that grew extra stages via retry looks different
            // from one that simply ran slowly).
            if (auto sit = stages_by_job_.find(id); sit != stages_by_job_.end())
                rtt_stages = sit->second.size();
            stages_by_job_.erase(id);

            // Map the JobKind to a TrafficKind. Unknown has no traffic kind →
            // leave record_traffic false. set_state(Done) above stamped
            // completed_at, so the wall-execution runtime is completed−started
            // (fall back to completed−submitted if the job never reached Running,
            // e.g. an instantly-finalised atomic).
            const Job& j = *it->second;
            bool kind_ok = true;
            switch (j.kind()) {
                case JobKind::Generate: tk = TrafficKind::Generate; break;
                case JobKind::Upscale:  tk = TrafficKind::Upscale;  break;
                case JobKind::Tag:      tk = TrafficKind::Tag;      break;
                case JobKind::Bgremove: tk = TrafficKind::Bgremove; break;
                case JobKind::Embed:    tk = TrafficKind::Embed;    break;
                default:               kind_ok = false;            break;
            }
            if (kind_ok) {
                const auto& t = j.timings();
                const auto start = (t.started_at.time_since_epoch().count() != 0)
                    ? t.started_at : t.submitted_at;
                if (t.completed_at >= start) {
                    tk_runtime_ms = std::chrono::duration<double, std::milli>(
                        t.completed_at - start).count();
                }
                tk_model  = j.primary_model().label;
                tk_worker = j.home_gpu();
                record_traffic = true;
            }
            // RTT: the whole round trip as the burrow saw it, split into the
            // part spent waiting for a card and the part spent computing.
            // Reported together because they fail differently -- a long queue
            // is contention, a long exec is the stage itself -- and a single
            // total cannot tell those apart.
            {
                const auto& t = j.timings();
                const auto zero = std::chrono::steady_clock::time_point{};
                if (t.submitted_at != zero && t.completed_at >= t.submitted_at)
                    rtt_total_ms = std::chrono::duration<double, std::milli>(
                        t.completed_at - t.submitted_at).count();
                // (the job's wait clock: waiting is a stage Ready and none served, at any point of the job,
                // not "submit to first start"; served is the rest that a card or a prep lane worked on it)
                const auto clock_now = std::chrono::steady_clock::now();
                rtt_waited_ms = static_cast<double>(j.wait_clock().waited_here(clock_now).count());
                rtt_served_ms = static_cast<double>(j.wait_clock().served(clock_now).count());
                rtt_fam    = rtt_family_name(j);
                rtt_budget = rtt_budget_ms(j);
                rtt_gpu    = j.home_gpu();
                rtt_log    = true;
            }
        }
        result_bytes = it->second->result_meta().size;
        bus = bus_;
    }
    if (record_traffic) {
        global_traffic_stats().on_complete(tk, tk_model, tk_worker, tk_runtime_ms);
    }
    // ONE GREPPABLE LINE PER COMPLETED JOB. `[rtt]` for the whole population,
    // `SLOW` appended when it broke its family's budget -- so a sweep can ask
    // "what went long" without reconstructing job boundaries from stage lines,
    // which carry no job id at all and cannot be grouped after the fact.
    if (rtt_log) {
        const bool slow = rtt_budget > 0.0 && rtt_total_ms > rtt_budget;
        spdlog::log(slow ? spdlog::level::warn : spdlog::level::info,
                    "[rtt] job {} {} gpu={} rtt={:.0f}ms (waited={:.0f} served={:.0f}) "
                    "stages={}{}",
                    id, rtt_fam, rtt_gpu, rtt_total_ms,
                    std::max(0.0, rtt_waited_ms), std::max(0.0, rtt_served_ms),
                    rtt_stages,
                    slow ? fmt::format("  <<< SLOW (budget {:.0f}ms)", rtt_budget)
                         : std::string{});
    }
    if (bus && became_done) {
        JobDone done{id, result_bytes};
        done.attempt_id = expected_attempt.attempt_id();
        if (rtt_log) {   // measured above — carry the waited/served split onto the terminal job_event
            done.waited_ms = rtt_waited_ms;
            done.served_ms = rtt_served_ms;
        }
        bus->publish(done);
    }
}

void WorkQueue::on_job_failed(const Job& expected_attempt, std::string error) {
    const auto& id = expected_attempt.id();
    std::string err_copy;
    EventBus* bus = nullptr;
    foxburrow::StageBus* sb = nullptr;
    std::vector<StageId> job_stage_ids;   // captured only when THIS call fails the job
    std::vector<std::shared_ptr<Stage>> job_stages;   // → clear_input_cache
    bool became_failed = false;
    {
        std::lock_guard lk(mu_);
        auto it = jobs_.find(id);
        if (it == jobs_.end() || it->second.get() != &expected_attempt) return;
        // Terminal-idempotent at BOTH the state set AND the publish: do not
        // overwrite an already-terminal job (a late GpuOffline must not flip a
        // completed/cancelled job to Failed) and only publish JobFailed when
        // this call performed the transition, so the loser of a terminal race
        // is a true no-op.
        if (it->second->state() != JobState::Failed
            && it->second->state() != JobState::Done
            && it->second->state() != JobState::Cancelled) {
            if (!it->second->fail(error)) return;
            became_failed = true;
            auto sit = stages_by_job_.find(id);
            if (sit != stages_by_job_.end()) {
                job_stage_ids = sit->second;   // copy for clear_stages below
                // Same as on_stage_failed: collect the Stage objects so their
                // retained take_or_cached inputs are released at this door too.
                // clear_stages frees the BUS's tensors, not a stage's private
                // OOM-retry cache.
                job_stages.reserve(sit->second.size());
                for (const auto& sid : sit->second) {
                    auto s = stages_.find(sid);
                    if (s == stages_.end()) continue;
                    job_stages.push_back(s->second.stage);
                    // A failed JOB's running stages must STOP. The runner's
                    // cancel hook polls stage state, but nothing here ever set
                    // it — so a preempt/torch "destroyed" a peer on paper while
                    // its stage computed to completion HOLDING ITS PINS (the
                    // memory the kill was supposed to free). Done stays Done;
                    // everything else goes Failed so the next step/tile
                    // boundary unwinds it. Still under mu_.
                    auto& st = *s->second.stage;
                    const StageState ss = st.state();
                    if (ss != StageState::Done && ss != StageState::Failed
                        && ss != StageState::Cancelled)
                        st.set_state(StageState::Failed);
                }
                // B2: drop the decomposition INDEX (mirroring cancel()/on_stage_failed) so a re-submit of
                // the SAME job_id re-decomposes instead of being skipped by jobs_needing_decomposition()
                // and silently wedged forever (audit B2). INDEX only — the stages_ records linger so an
                // in-flight stage keeps its record; a re-admit overwrites the stale records by id.
                stages_by_job_.erase(sit);
            }
        }
        err_copy = it->second->error_message();
        bus = bus_;
        sb = stage_bus_;
    }
    // EAGER bus cleanup when THIS call fails the job: free its published
    // intermediates now rather than leaving them pinned ~120s until reap_terminal
    // (a positive-feedback leak under an OOM storm). Gated on became_failed
    // (terminal-idempotent) so a late fail racing a Done/Cancelled job never wipes
    // a live bus. clear_stages on absent keys is a no-op.
    if (sb && became_failed && !job_stage_ids.empty()) {
        sb->clear_stages(job_stage_ids);
    }
    // …and the stages' own retained inputs. See on_stage_failed for why the two
    // are separate: clear_stages frees the bus, clear_input_cache frees the
    // OOM-retry cache, and only the runner's success path ever called the latter.
    for (const auto& s : job_stages) if (s) s->clear_input_cache();
    if (bus && became_failed) {
        const ErrorClass ec = classify_error(err_copy);
        bus->publish(JobFailed{id, std::move(err_copy), ec, expected_attempt.attempt_id()});
    }
}

bool WorkQueue::release_result(const JobId& id, std::uint64_t expected_revision) {
    EventBus* bus = nullptr;
    std::uint64_t attempt_id = 0;
    {
        std::lock_guard lk(mu_);
        auto it = jobs_.find(id);
        if (it == jobs_.end() || !it->second->release_result(expected_revision)) return false;
        attempt_id = it->second->attempt_id();
        bus = bus_;
    }
    if (bus) bus->publish(ResultReleased{id, attempt_id});
    return true;
}

std::size_t WorkQueue::reap_terminal(std::chrono::seconds ttl) {
    if (ttl <= std::chrono::seconds::zero()) return 0;
    std::vector<std::vector<StageId>> drained;   // stage ids per reaped job
    std::vector<std::shared_ptr<Stage>> retired; // destroy stage-owned storage outside mu_
    foxburrow::StageBus* sb = nullptr;
    std::size_t reaped = 0;
    {
        std::lock_guard lk(mu_);
        sb = stage_bus_;
        const auto now = std::chrono::steady_clock::now();
        for (auto it = jobs_.begin(); it != jobs_.end(); ) {
            const auto& job = it->second;
            const JobState st = job->state();
            const bool terminal = (st == JobState::Done
                                || st == JobState::Failed
                                || st == JobState::Cancelled);
            const auto completed = job->timings().completed_at;
            // Skip if not terminal, not yet stamped (epoch default — terminal
            // state seen before completed_at was published; never reap with a
            // bogus huge age), or still within the retention window.
            if (!terminal
                || completed == std::chrono::steady_clock::time_point{}
                || (now - completed) < ttl) {
                ++it;
                continue;
            }
            auto sit = stages_by_job_.find(it->first);
            if (sit != stages_by_job_.end()) {
                for (const auto& sid : sit->second) {
                    if (auto stage = stages_.find(sid); stage != stages_.end()) {
                        retired.push_back(stage->second.stage);
                        stages_.erase(stage);
                    }
                }
                drained.push_back(std::move(sit->second));
                stages_by_job_.erase(sit);
            }
            admit_gen_.erase(it->first);   // a retry has a distinct immutable attempt namespace
            it = jobs_.erase(it);
            ++reaped;
        }
        // Terminal doors remove the DAG index. Reap its remaining records when
        // the admitted owner is gone or has been replaced, even if the public ID
        // is continuously reused. A running callback retains its own Stage;
        // its unique ID cannot reach a replacement's bookkeeping or bus slots.
        std::vector<StageId> orphan_sids;
        for (auto sit = stages_.begin(); sit != stages_.end(); ) {
            const auto owner = sit->second.owner.lock();
            const auto current = jobs_.find(sit->second.stage->job_id());
            if (!owner || current == jobs_.end() || current->second != owner) {
                orphan_sids.push_back(sit->first);
                retired.push_back(sit->second.stage);
                sit = stages_.erase(sit);
            } else {
                ++sit;
            }
        }
        if (!orphan_sids.empty()) drained.push_back(std::move(orphan_sids));
    }
    // Drain the shared StageBus outside our lock (StageBus has its own).
    // A late runner keeps its unique retired stage ID; clearing those slots
    // cannot clear a retry's slots, and later publication to them is discarded.
    if (sb) {
        for (const auto& sids : drained) sb->clear_stages(sids);
    }
    return reaped;
}

// Absolute floor for a stage that is ACTIVELY RUNNING, independent of the
// operator's gap deadline. Deliberately generous: this is the last-resort catch
// for a genuinely hung CUDA op in an op_tag with no runtime history — a fresh
// model family on a fresh burrow — and a false positive costs a duplicated
// multi-minute render plus a zombie stage burning a card, because nothing
// interrupts a GpuRunner mid-stage. Not a config key: it protects against a
// daemon bug, not a workload property, and an operator lowering it would only
// re-create the failure this exists to prevent.
constexpr std::chrono::seconds kStallRunningStageFloor{1800};

// The gap bound of a video job with no stage running and one Ready, waiting to
// be placed. Such a job is almost always queued behind another video on the
// only cards that run video, and that wait is the queue's, not a wedge: two
// long H3 renders ahead of it can rightly keep it waiting that long. Still a
// bound. A
// video with no stage Ready (one whose next stage was never released, say)
// keeps the configured gap.
constexpr std::chrono::seconds kStallQueuedVideoGap{1200};

std::size_t WorkQueue::reap_stalled(std::chrono::seconds deadline) {
    if (deadline <= std::chrono::seconds::zero()) return 0;
    struct Reaped {
        JobId                id;
        std::uint64_t        attempt_id = 0;
        std::string          error;
        std::vector<StageId> stages;     // ids to clear_stages + StageCancel
        // …and the Stage objects, to release their take_or_cached input caches.
        // This was the ONE terminal door left out when the other three
        // (on_stage_failed / on_job_failed / cancel) were fixed, so it still
        // leaked the retained inputs as untracked CUDA bytes until reap_terminal
        // swept the job — and this door fires precisely when a card is already
        // in trouble.
        std::vector<std::shared_ptr<Stage>> stage_ptrs;
    };
    std::vector<Reaped> reaped;
    EventBus*           bus = nullptr;
    foxburrow::StageBus* sb = nullptr;
    {
        std::lock_guard lk(mu_);
        bus = bus_;
        sb  = stage_bus_;
        const auto now = std::chrono::steady_clock::now();
        for (auto& [id, job] : jobs_) {
            const JobState st = job->state();
            if (st == JobState::Done || st == JobState::Failed || st == JobState::Cancelled) continue;
            // A job stalls either mid-execution (Running/Assigned) OR after being ACCEPTED onto this
            // burrow (home_gpu pinned) but before any stage ran: a composite job whose head/denoise stage
            // the pool claim-drain kept STRUCTURALLY rejecting sits in Queued with home_gpu>=0 forever.
            // The old filter (only Running/Assigned) let that accepted-but-Queued wedge escape the
            // watchdog entirely, so it never self-healed — the bot's 5-minute lease timeout was the only
            // backstop. Reap any non-terminal job that is runner-owned OR home-pinned. A still-Queued job
            // with NO home pin (home_gpu<0) is legitimately awaiting admission, not wedged — leave it.
            if (st != JobState::Running && st != JobState::Assigned && job->home_gpu() < 0) continue;
            // STALL, NOT DURATION. This used to compare `now - started_at`
            // against the deadline, where started_at is stamped ONCE at DAG
            // admission and never re-stamped — so it was a cap on TOTAL job
            // wall-clock, including all pool-wait time, while the error it
            // stamps claims "no stage emitted a terminal". That force-failed
            // healthy work: a Wan/LTX video whose stages each complete normally
            // but whose total exceeds the deadline, and on a contended burrow
            // ordinary SDXL that merely queued behind other jobs. The failure is
            // classified Retryable, so the bot re-claims the id and the burrow
            // ends up running two copies while the first keeps burning a card
            // (nothing interrupts a GpuRunner mid-stage).
            //
            // Liveness now comes from the STAGES. A job is progressing if any of
            // its stages started recently; a job whose current stage has been
            // running far longer than that op's observed runtime is genuinely
            // hung. Both are needed: stage transitions alone still fail a
            // legitimately long single DiT stage.
            const auto& t = job->timings();
            // Liveness = the most recent stage TRANSITION, start OR finish. Both
            // edges are required: measuring a between-stages gap from the
            // previous stage's START charges that stage's entire runtime to the
            // gap, so a 20 s stage that completed a moment ago reads as a 20 s
            // stall. (Found by testing this watchdog at a 5 s deadline rather
            // than assuming the start-only version was sufficient.)
            // ANY Running stage bounds the job (earliest-started one, so the
            // bound is the tightest honest one) -- judging from the NEWEST
            // started stage alone force-failed a job whose older sibling branch
            // was still legitimately executing.
            std::chrono::steady_clock::time_point newest_stage_start{};
            std::chrono::steady_clock::time_point last_transition{};
            std::string  running_op;
            bool any_stage_ran = false, have_running = false, any_ready = false;
            if (auto sit = stages_by_job_.find(id); sit != stages_by_job_.end()) {
                for (const auto& sid : sit->second) {
                    auto s = stages_.find(sid);
                    if (s == stages_.end()) continue;
                    if (s->second.finished_at > last_transition)
                        last_transition = s->second.finished_at;
                    if (s->second.started_at > last_transition)
                        last_transition = s->second.started_at;
                    if (s->second.started_at != std::chrono::steady_clock::time_point{}) any_stage_ran = true;
                    if (s->second.stage->state() == StageState::Ready) any_ready = true;
                    if (s->second.stage->state() == StageState::Running
                        && s->second.started_at != std::chrono::steady_clock::time_point{}
                        && (!have_running || s->second.started_at < newest_stage_start)) {
                        have_running = true;
                        newest_stage_start = s->second.started_at;   // (name kept: the running stage's start)
                        running_op = s->second.op_tag;
                    }
                }
            }

            // TWO REGIMES, deliberately separate. The configured `deadline` is a
            // GAP bound — how long a job may sit between stages. It must NOT be
            // the bound on a stage that is actively running, and treating it as
            // one was the defect in the previous version of this code:
            //
            //   it widened the deadline by 5x predicted_op_runtime_ms, but that
            //   returns 0.0 below FIVE samples and the series is process-local,
            //   so for the first five runs of every op after each restart the
            //   widening silently did not apply and `deadline` was a hard floor
            //   for a running stage. A Wan/LTX dit_sample — one stage covering
            //   the whole sampling loop — was force-failed at 300 s mid-render,
            //   the failure classifies Retryable, the bot re-claims, and the
            //   burrow runs two copies. Exactly the pathology the rewrite was
            //   supposed to remove, just rarer and therefore harder to see.
            //
            // A running stage is bounded by max(5x its OBSERVED p95, an absolute
            // floor) instead. p95 not p50: one op_tag spans a 4-step 512² and a
            // 50-step 2048² hires, so p50 under-describes the legitimate tail
            // however many samples exist. The floor covers the never-before-seen
            // op on a fresh burrow — the case a sample-count gate leaves naked,
            // which is why "skip when there is no prediction" is NOT the fix.
            std::chrono::seconds effective = deadline;
            std::chrono::steady_clock::time_point start;
            if (last_transition != std::chrono::steady_clock::time_point{}) {
                // At least one stage has run: measure from the most recent
                // transition — a finish counts as progress just as a start does.
                start = last_transition;
                if (have_running) {
                    // A stage IS executing: measure from ITS start, not from the
                    // last transition (which is that same start anyway), and use
                    // the running bound below.
                    start = newest_stage_start;
                    const double obs_ms = global_traffic_stats()
                        .observed_op_runtime_ms(running_op, /*min_samples=*/1,
                                                /*quantile=*/0.95);
                    auto running_bound = kStallRunningStageFloor;
                    if (obs_ms > 0.0) {
                        const auto scaled = std::chrono::seconds(
                            static_cast<long long>(obs_ms * 5.0 / 1000.0));
                        if (scaled > running_bound) running_bound = scaled;
                    }
                    // The running bound REPLACES the gap deadline — it does not
                    // merely raise it — so lowering job_stall_deadline_seconds
                    // can never reap a stage that is executing.
                    effective = running_bound;
                }
            } else {
                // No stage ever started — the accepted-but-wedged case this
                // watchdog was originally added for. Fall back to the job clock.
                start = t.started_at;
                if (start == std::chrono::steady_clock::time_point{}) start = t.assigned_at;
                if (start == std::chrono::steady_clock::time_point{}) start = t.submitted_at;
                if (start == std::chrono::steady_clock::time_point{}) continue;  // unstamped
            }
            if (!have_running && any_ready) {
                if (const auto* generate = dynamic_cast<const GenerateJob*>(job.get());
                    generate && family_is_video(generate->family()))
                    effective = std::max(effective, kStallQueuedVideoGap);
            }
            if ((now - start) < effective) continue;

            Reaped r;
            r.id    = id;
            r.attempt_id = job->attempt_id();
            // Three DISTINCT states, said distinctly. `running_op` is empty both
            // when no stage ever started AND when the newest one has finished —
            // so reporting "no stage ever started" off that flag alone stamped
            // it on jobs whose stages had plainly run, sending an operator to
            // look for an admission bug that is not there.
            r.error = "stall watchdog: "
                    + (!have_running
                         ? (any_stage_ran
                              ? "no stage started for > " + std::to_string(effective.count())
                                + "s since the last one finished (job stuck between stages)"
                              : "no stage ever started within " + std::to_string(effective.count())
                                + "s of admission")
                         : "stage '" + running_op + "' has been running > "
                           + std::to_string(effective.count()) + "s");
            // Atomic runners can finish outside mu_. If their terminal won,
            // do not cascade or publish a watchdog failure for completed work.
            if (!job->fail(r.error)) continue;
            // Cascade-cancel its not-yet-terminal Stages (mirrors cancel()).
            auto sit = stages_by_job_.find(id);
            if (sit != stages_by_job_.end()) {
                for (const auto& sid : sit->second) {
                    auto s = stages_.find(sid);
                    if (s == stages_.end()) continue;
                    // EVERY stage, not only the ones flipped to Cancelled: a
                    // sibling that finished Done can still be holding a cache
                    // (only the runner's success path clears it, and a stage
                    // that never re-ran after an OOM retry kept its inputs).
                    // Clearing a terminal stage's cache is unconditionally safe.
                    r.stage_ptrs.push_back(s->second.stage);
                    const auto sst = s->second.stage->state();
                    if (sst != StageState::Done
                        && sst != StageState::Failed
                        && sst != StageState::Cancelled) {
                        s->second.stage->set_state(StageState::Cancelled);
                    }
                }
                r.stages = sit->second;   // copy: needed after we drop the lock
            }
            reaped.push_back(std::move(r));
        }
        // Release the decomposition index for every job just failed here. The terminal
        // doors erase it, but reap_stalled sets Failed directly (no on_job_failed), so
        // without this a re-submit of the same id within the reap_terminal cleanup
        // window is skipped by jobs_needing_decomposition() and wedges in Queued.
        for (const auto& r : reaped) stages_by_job_.erase(r.id);
    }
    // Outside the lock (StageBus + EventBus both take their own): wake any
    // runner parked in take() on a reaped slot, then publish the terminals.
    // Order matters — clear_stages first so the parked consumer is already
    // unwinding by the time downstream JobFailed handlers run.
    if (sb) {
        for (const auto& r : reaped) sb->clear_stages(r.stages);
    }
    // …and the stages' own retained inputs, which clear_stages does not touch.
    // Same pairing as the other three terminal doors; outside the lock for the
    // same reason (dropping tensor refcounts runs destructors).
    for (const auto& r : reaped)
        for (const auto& s : r.stage_ptrs) if (s) s->clear_input_cache();
    if (bus) {
        for (auto& r : reaped) {
            const ErrorClass ec = classify_error(r.error);
            bus->publish(JobFailed{r.id, r.error, ec, r.attempt_id});
            for (const auto& sid : r.stages) {
                bus->publish(StageCancelled{sid, r.id});
            }
        }
    }
    return reaped.size();
}

std::size_t WorkQueue::job_count() const {
    std::lock_guard lk(mu_);
    return jobs_.size();
}

std::vector<JobId> WorkQueue::kept_result_ids() const {
    std::lock_guard lk(mu_);
    std::vector<JobId> out;
    for (const auto& [id, job] : jobs_) {
        if (!job || job->state() != JobState::Done) continue;
        // (an acknowledged result has given its bytes back)
        if (job->result_size() > 0) out.push_back(id);
    }
    return out;
}

std::vector<JobId> WorkQueue::active_job_ids() const {
    std::lock_guard lk(mu_);
    std::vector<JobId> out;
    out.reserve(jobs_.size());
    for (const auto& [id, job] : jobs_) {
        if (!job) continue;
        const JobState st = job->state();
        if (st != JobState::Done && st != JobState::Failed && st != JobState::Cancelled)
            out.push_back(id);   // Queued / Accepted / Running — the daemon still owns it
    }
    return out;
}

std::size_t WorkQueue::main_lane_in_flight() const {
    std::lock_guard lk(mu_);
    std::size_t n = 0;
    for (const auto& [id, job] : jobs_) {
        if (!job) continue;
        // Tag runs on the separate tagger thread — off the shared main GPU lane — so it doesn't count;
        // nor does a text embed, nor a video in its encode (Job::counts_toward_main_lane).
        if (!job->counts_toward_main_lane()) continue;
        const JobState st = job->state();
        if (st != JobState::Done && st != JobState::Failed && st != JobState::Cancelled)
            ++n;   // Queued / Assigned / Running on the main GPU pool
    }
    return n;
}

std::unordered_map<JobKind, WorkQueue::KindOccupancy>
WorkQueue::live_kind_counts() const {
    std::lock_guard lk(mu_);
    std::unordered_map<JobKind, KindOccupancy> out;
    for (const auto& [id, job] : jobs_) {
        if (!job) continue;
        const JobState st = job->state();
        if (st == JobState::Done || st == JobState::Failed
            || st == JobState::Cancelled) continue;
        auto& o = out[job->kind()];
        // Queued means "accepted, not yet placed". Assigned and Running are both
        // occupancy of a card, which is what an operator reads in_flight to mean.
        if (st == JobState::Queued) ++o.queued;
        else                        ++o.in_flight;
    }
    return out;
}

std::map<Capability, WorkQueue::LaneOccupancy>
WorkQueue::live_lane_counts() const {
    std::lock_guard lk(mu_);
    std::map<Capability, LaneOccupancy> out;

    // Counted per live JOB, not per running stage.
    //
    // A stage-based count was the obvious first cut and it is WRONG at exactly
    // the moment that matters. Measured: through one anima job the anima lane
    // read busy=1 only while anima_dit_sample was executing, and dropped to
    // busy=0 free=1 in the gaps -- main_lane went to busy=0 free=2 mid-job,
    // because between stages no stage is executing at all. A bot polling in
    // that window sees a free slot and assigns another job, which is the exact
    // over-assignment this function exists to stop.
    //
    // A job holds its slot from placement to TERMINAL. Queued is excluded: it
    // is not occupying a card, and the slot table reports it separately.
    for (const auto& [id, job] : jobs_) {
        (void)id;
        if (!job) continue;
        const JobState st = job->state();
        if (st == JobState::Done || st == JobState::Failed
            || st == JobState::Cancelled) continue;
        // Tag runs on the tagger thread, off the shared GPU pool, and keeps its
        // own inline admit/release -- same exclusion main_lane_in_flight makes.
        if (job->sched_class() == SchedulingClass::Tag) continue;
        // A video in its encode holds no slot either (Job::weights_done): the
        // next job is offered and starts during it.
        if (job->weights_done()) continue;

        // Queued = admitted but not yet placed. That IS the overcommit holding
        // area, so it is reported as backlog rather than as an occupied slot.
        const bool held = (st == JobState::Queued);
        auto bump = [&](Capability lane) {
            if (held) ++out[lane].queued;
            else      ++out[lane].busy;
        };
        // A text embed holds no main-lane or embed slot
        // (Job::counts_toward_main_lane): its own lane, so a client can still
        // see how busy the burrow's text embedders are.
        if (!job->counts_toward_main_lane()) {
            bump(kCapTextEmbed);
            continue;
        }

        bump(kLaneMain);

        switch (job->kind()) {
            case JobKind::Upscale:  bump(kCapUpscale);  break;
            case JobKind::Bgremove: bump(kCapBgRemove); break;
            case JobKind::Embed:    bump(kCapEmbed);    break;
            case JobKind::Generate: {
                const auto* gj = dynamic_cast<const GenerateJob*>(job.get());
                if (!gj) break;
                const auto* t = FamilyRegistry::instance().find(gj->family());
                if (!t) break;
                // BOTH spellings of the family ("anima" and "anima_hires")
                // name the same physical slot and report the same total from
                // total_for_capability, so occupying one occupies the other.
                // Reporting otherwise would advertise a hires slot on a card
                // already running that family.
                for (const auto& cap : t->capabilities) bump(cap);
                break;
            }
            default: break;
        }
    }
    return out;
}

}  // namespace foxburrow
