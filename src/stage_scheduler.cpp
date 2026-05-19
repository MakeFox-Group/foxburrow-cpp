#include "foxburrow/stage_scheduler.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>

namespace foxburrow {

StageScheduler::StageScheduler(GpuConfigResolver resolver,
                                WorkerFitResolver fit_resolver,
                                WorkerCountFn worker_count,
                                PlacementCostResolver cost_resolver)
    : resolver_(std::move(resolver))
    , fit_resolver_(std::move(fit_resolver))
    , worker_count_(std::move(worker_count))
    , cost_resolver_(std::move(cost_resolver)) {}

StageScheduler::~StageScheduler() {
    stop();
}

void StageScheduler::stop() {
    stopping_.store(true);
    cv_.notify_all();
}

void StageScheduler::set_job_done_callback(JobDoneCallback cb) {
    std::lock_guard lk(mu_);
    on_done_ = std::move(cb);
}

void StageScheduler::set_job_failed_callback(JobFailedCallback cb) {
    std::lock_guard lk(mu_);
    on_failed_ = std::move(cb);
}

void StageScheduler::submit(StageGraph graph) {
    graph.validate();   // throws on invalid

    auto shared = std::make_shared<StageGraph>(std::move(graph));
    auto now = std::chrono::system_clock::now();

    std::vector<std::string> immediately_ready;
    {
        std::lock_guard lk(mu_);
        graphs_[shared->job_id] = shared;

        // Declare bus slots up front so downstream stages have something
        // to wait on the moment a producer publishes.
        for (auto& s : shared->stages) {
            s.declare_outputs(*shared->bus);
        }

        // Walk stages, build entries + downstream map.
        for (auto& s : shared->stages) {
            StageEntry e;
            e.stage = &s;
            e.graph = shared;
            e.unsatisfied_deps = s.inputs.size();
            e.state = (s.inputs.empty() ? StageState::Ready : StageState::Pending);
            e.submitted_at = now;
            entries_[s.id] = std::move(e);
            for (const auto& in : s.inputs) {
                downstream_[in.stage_id].push_back(s.id);
            }
            if (s.inputs.empty()) immediately_ready.push_back(s.id);
        }
    }
    if (!immediately_ready.empty()) {
        spdlog::debug("StageScheduler: submitted job {} ({} stages, {} initially ready)",
                      shared->job_id, shared->stages.size(),
                      immediately_ready.size());
    }
    cv_.notify_all();
}

void StageScheduler::cancel(const std::string& job_id) {
    std::lock_guard lk(mu_);
    fail_job_locked(job_id, "cancelled");
    cv_.notify_all();
}

void StageScheduler::fail_job_locked(const std::string& job_id,
                                     const std::string& error)
{
    std::vector<std::string> to_fail;
    for (auto& [id, e] : entries_) {
        if (e.graph->job_id != job_id) continue;
        if (e.state == StageState::Done || e.state == StageState::Failed) continue;
        to_fail.push_back(id);
    }
    for (auto& id : to_fail) {
        auto it = entries_.find(id);
        if (it != entries_.end()) it->second.state = StageState::Failed;
    }
    // Trigger callback out of lock — collect a snapshot here.
    auto cb = on_failed_;
    if (cb) {
        // Drop the lock to avoid recursion. We're called from within mu_,
        // so the caller is expected to release it after invoking the cb
        // by themselves. To keep this clean we just record an intent —
        // actual emission happens on the public cancel() path.
    }
    auto git = graphs_.find(job_id);
    if (git != graphs_.end()) {
        if (git->second->bus) git->second->bus->clear();
        graphs_.erase(git);
    }
    if (cb) cb(job_id, error);
}

std::optional<StageScheduler::StageRun>
StageScheduler::pull_next(int worker_index)
{
    std::unique_lock lk(mu_);
    while (!stopping_.load()) {
        StageEntry* e = pick_for_worker_locked(worker_index);
        if (e) {
            e->state = StageState::Running;
            StageRun r;
            r.graph = e->graph;
            r.stage = e->stage;

            // Peer-batch scan: if this stage is batchable and has
            // run_batched + can_batch_with defined, look for OTHER
            // Ready stages on the same worker with matching op_tag
            // and a satisfied compatibility predicate. Symmetry is
            // required (both stages must accept each other) so that
            // can_batch_with's contract is unambiguous.
            //
            // Peers must pass the same gates the primary did (caps,
            // op gate, model gate, pinned_worker) — we re-check
            // because picking the primary cleared the iteration but
            // we're now considering different entries. Fit-check is
            // skipped here: the operator's combined activation is
            // approximately predicted_bytes × N which the placer
            // can't model directly, and we'd rather rely on the
            // pipeline's runtime ensure_vram_for_stage + OOM
            // recovery to handle the combined footprint than refuse
            // to batch up front.
            if (e->stage->batchable
                && e->stage->run_batched
                && e->stage->can_batch_with
                && e->stage->batch_max > 1)
            {
                const auto cfg = resolver_ ? resolver_(worker_index) : GpuConfig{};
                const int cap = e->stage->batch_max;
                for (auto& [id, c] : entries_) {
                    if (static_cast<int>(r.peers.size()) + 1 >= cap) break;
                    if (&c == e) continue;
                    if (c.state != StageState::Ready) continue;
                    if (c.stage->op_tag != e->stage->op_tag) continue;
                    if (!c.stage->batchable) continue;
                    if (c.stage->pinned_worker.has_value()
                        && *c.stage->pinned_worker != worker_index) continue;
                    if (!c.stage->op_tag.empty()
                        && !gpu_allows_op(cfg, c.stage->op_tag)) continue;
                    bool model_ok = true;
                    for (const auto& m : c.stage->needed_models) {
                        if (!gpu_allows_model(cfg, m)) { model_ok = false; break; }
                    }
                    if (!model_ok) continue;
                    if (!c.stage->can_batch_with || !e->stage->can_batch_with) continue;
                    if (!e->stage->can_batch_with(*c.stage)) continue;
                    if (!c.stage->can_batch_with(*e->stage)) continue;
                    c.state = StageState::Running;
                    StageRun::Peer p;
                    p.graph = c.graph;
                    p.stage = c.stage;
                    r.peers.push_back(std::move(p));
                }
                if (!r.peers.empty()) {
                    spdlog::info("StageScheduler: w[{}] batching stage '{}' "
                                 "with {} peer(s) on op='{}'",
                                 worker_index, e->stage->id,
                                 r.peers.size(), e->stage->op_tag);
                }
            }
            return r;
        }
        cv_.wait(lk);
    }
    return std::nullopt;
}

StageScheduler::StageEntry*
StageScheduler::pick_for_worker_locked(int worker_index)
{
    // Snapshot the worker's GpuConfig once per call. Stub resolver
    // returns a wildcard config (all caps) for unit tests.
    const auto cfg = resolver_
        ? resolver_(worker_index)
        : GpuConfig{};

    // Collect candidates: every Ready entry that THIS worker is
    // allowed to take. A stage's pinned_worker (when set) restricts
    // it to a single worker; otherwise required_caps must be
    // satisfied by the worker's GpuConfig.
    std::vector<StageEntry*> cands;
    cands.reserve(entries_.size());
    for (auto& [id, e] : entries_) {
        if (e.state != StageState::Ready) continue;
        if (e.stage->pinned_worker.has_value()
            && *e.stage->pinned_worker != worker_index) continue;
        // Legacy cap gate (for stages that still set required_caps;
        // op_tag-using stages have empty required_caps).
        bool ok = true;
        for (const auto& cap : e.stage->required_caps) {
            if (!gpu_has_capability(cfg, cap)) {
                spdlog::debug("StageScheduler: w[{}] reject {} — legacy cap '{}'",
                              worker_index, e.stage->id, cap);
                ok = false; break;
            }
        }
        if (!ok) continue;
        // New op-level gate (allow_ops / deny_ops).
        if (!e.stage->op_tag.empty()) {
            if (!gpu_allows_op(cfg, e.stage->op_tag)) {
                spdlog::debug("StageScheduler: w[{}] reject {} — op '{}' denied",
                              worker_index, e.stage->id, e.stage->op_tag);
                continue;
            }
        }
        // New model-level gate (allow_models / deny_models).
        bool model_ok = true;
        for (const auto& m : e.stage->needed_models) {
            if (!gpu_allows_model(cfg, m)) {
                spdlog::debug("StageScheduler: w[{}] reject {} — model '{}' denied",
                              worker_index, e.stage->id, m);
                model_ok = false; break;
            }
        }
        if (!model_ok) continue;
        // Static fit check. Skipped for pinned stages: the submitter
        // explicitly named THIS worker, and the pipeline's own
        // ensure_vram_for_stage + OOM recovery handle runtime
        // capacity. The fit resolver only sees VRAMRegistry-tracked
        // entries; it can't account for TRT scratch, cuDNN workspaces,
        // or other ephemeral allocations, so it tends to be
        // conservative — rejecting a stage here would strand it
        // (nobody else can claim a pinned stage).
        if (!e.stage->pinned_worker.has_value()
            && fit_resolver_ && e.stage->predicted_bytes > 0) {
            if (!fit_resolver_(worker_index, e.stage->predicted_bytes)) {
                spdlog::debug("StageScheduler: w[{}] reject {} — fit ({} MiB)",
                              worker_index, e.stage->id,
                              e.stage->predicted_bytes / (1024 * 1024));
                continue;
            }
        }
        cands.push_back(&e);
    }
    if (cands.empty()) return nullptr;

    // Cost-based placement (phase 5). For each candidate stage, ask the
    // cost resolver to compute (worker_index, stage) → composite score.
    // Then check: is THIS worker the best-scoring placement for the
    // stage? If yes, we take it. If another worker has a strictly
    // better score, we don't — that other worker will eventually call
    // pull_next and pick it up. This is the "operator goes where it's
    // cheapest" invariant.
    //
    // Without a cost_resolver/worker_count, fall back to FIFO + longest
    // predicted_ms — the v1 ordering kept for unit tests.
    auto fallback_sort = [](const StageEntry* a, const StageEntry* b) {
        if (a->submitted_at != b->submitted_at)
            return a->submitted_at < b->submitted_at;
        return a->stage->predicted_ms > b->stage->predicted_ms;
    };
    if (!cost_resolver_ || !worker_count_) {
        std::sort(cands.begin(), cands.end(), fallback_sort);
        return cands.front();
    }
    const int n_workers = worker_count_();
    // Filter to stages where this worker is the OPTIMAL placement.
    // Pinned stages skip the multi-worker comparison entirely — if a
    // stage made it into cands with pinned_worker == worker_index then
    // this is THE worker for it, no competition.
    std::vector<std::pair<StageEntry*, double>> optimal;
    for (auto* e : cands) {
        auto my_cost = cost_resolver_(worker_index, *e->stage);
        if (!my_cost) continue;
        if (e->stage->pinned_worker.has_value()) {
            optimal.push_back({e, my_cost->score});
            continue;
        }
        bool i_am_best = true;
        for (int w = 0; w < n_workers; ++w) {
            if (w == worker_index) continue;
            // The competing worker also has to be a legal candidate —
            // satisfy the gates and produce a cost. If it can't run
            // this stage at all, it doesn't compete.
            const auto other_cfg = resolver_ ? resolver_(w) : GpuConfig{};
            if (!e->stage->op_tag.empty()
                && !gpu_allows_op(other_cfg, e->stage->op_tag)) continue;
            bool other_model_ok = true;
            for (const auto& m : e->stage->needed_models) {
                if (!gpu_allows_model(other_cfg, m)) {
                    other_model_ok = false; break;
                }
            }
            if (!other_model_ok) continue;
            if (fit_resolver_ && e->stage->predicted_bytes > 0
                && !fit_resolver_(w, e->stage->predicted_bytes)) continue;
            auto other = cost_resolver_(w, *e->stage);
            if (!other) continue;
            // Strict <: if another worker beats us, we yield. Tied
            // scores: lower worker_index wins, so ties don't deadlock
            // by both sides yielding.
            if (other->score < my_cost->score
                || (other->score == my_cost->score && w < worker_index))
            {
                i_am_best = false;
                break;
            }
        }
        if (i_am_best) optimal.push_back({e, my_cost->score});
    }
    if (optimal.empty()) return nullptr;
    // Peer-batching alignment: when a candidate is batchable AND has
    // potential peers still in Pending (i.e. peers whose upstream
    // stages haven't finished yet), defer it. Running it alone right
    // now would waste the batching opportunity — by the time the
    // peers become Ready, this stage has already gone solo. Instead,
    // pick a non-batchable Ready stage (typically a feeder like
    // text_encode of another job) so the pipeline drains and peers
    // align.
    //
    // The check is O(stages²) but bounded by in-flight job count
    // which is small. Symmetry of can_batch_with required (both
    // sides accept) so we don't deprioritize for non-matches.
    auto has_pending_peers = [&](const Stage* s) -> bool {
        if (!s->batchable || !s->can_batch_with) return false;
        for (auto& [pid, pe] : entries_) {
            if (pe.stage == s) continue;
            if (pe.state != StageState::Pending) continue;
            if (pe.stage->op_tag != s->op_tag) continue;
            if (!pe.stage->batchable || !pe.stage->can_batch_with) continue;
            if (s->can_batch_with(*pe.stage)
                && pe.stage->can_batch_with(*s)) {
                return true;
            }
        }
        return false;
    };

    std::sort(optimal.begin(), optimal.end(),
        [&](const auto& a, const auto& b) {
            bool a_defer = has_pending_peers(a.first->stage);
            bool b_defer = has_pending_peers(b.first->stage);
            if (a_defer != b_defer) return !a_defer;
            if (a.first->submitted_at != b.first->submitted_at)
                return a.first->submitted_at < b.first->submitted_at;
            return a.first->stage->predicted_ms > b.first->stage->predicted_ms;
        });
    return optimal.front().first;
}

void StageScheduler::complete_stage(const std::string& stage_id) {
    std::shared_ptr<StageGraph> finished_graph;
    std::string                 finished_job_id;
    bool                        was_result = false;
    {
        std::lock_guard lk(mu_);
        auto it = entries_.find(stage_id);
        if (it == entries_.end()) return;
        if (it->second.state != StageState::Running) return;
        it->second.state = StageState::Done;
        const std::string job_id = it->second.graph->job_id;

        // Was this the job's result stage?
        if (stage_id == it->second.graph->result_stage_id) {
            finished_graph = it->second.graph;
            finished_job_id = job_id;
            was_result = true;
        }

        // Promote downstream stages.
        promote_ready_locked(stage_id);

        // If this was the last non-terminal stage of the job, drop the
        // graph entry. (Result delivery is the dispatcher's
        // responsibility via the callback.)
        bool any_active = false;
        for (auto& [oid, oe] : entries_) {
            if (oe.graph->job_id != job_id) continue;
            if (oe.state == StageState::Pending
             || oe.state == StageState::Ready
             || oe.state == StageState::Running) {
                any_active = true; break;
            }
        }
        if (!any_active) {
            // Drop all stage entries for this job.
            for (auto it2 = entries_.begin(); it2 != entries_.end();) {
                if (it2->second.graph->job_id == job_id) {
                    it2 = entries_.erase(it2);
                } else {
                    ++it2;
                }
            }
            auto git = graphs_.find(job_id);
            if (git != graphs_.end()) graphs_.erase(git);
        }
    }
    cv_.notify_all();

    // Fire callback out of lock.
    if (was_result && finished_graph) {
        auto cb = [this]{
            std::lock_guard lk(mu_);
            return on_done_;
        }();
        if (cb) cb(finished_job_id, *finished_graph);
    }
}

void StageScheduler::fail_stage(const std::string& stage_id, std::string error)
{
    std::string job_id;
    JobFailedCallback cb;
    {
        std::lock_guard lk(mu_);
        auto it = entries_.find(stage_id);
        if (it == entries_.end()) return;
        job_id = it->second.graph->job_id;
        cb = on_failed_;
        fail_job_locked(job_id, error);
    }
    cv_.notify_all();
    if (cb) cb(job_id, error);
}

void StageScheduler::promote_ready_locked(const std::string& finished_stage_id)
{
    auto it = downstream_.find(finished_stage_id);
    if (it == downstream_.end()) return;
    for (const auto& consumer_id : it->second) {
        auto eit = entries_.find(consumer_id);
        if (eit == entries_.end()) continue;
        auto& e = eit->second;
        if (e.state != StageState::Pending) continue;
        if (e.unsatisfied_deps > 0) --e.unsatisfied_deps;
        if (e.unsatisfied_deps == 0) e.state = StageState::Ready;
    }
}

StageScheduler::Snapshot StageScheduler::snapshot() const {
    Snapshot s;
    std::lock_guard lk(mu_);
    for (const auto& [id, e] : entries_) {
        switch (e.state) {
            case StageState::Pending: ++s.pending; break;
            case StageState::Ready:   ++s.ready;   break;
            case StageState::Running: ++s.running; break;
            default: break;
        }
    }
    return s;
}

}  // namespace foxburrow
