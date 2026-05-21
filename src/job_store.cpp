#include "foxburrow/job_store.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// 8-char base62 ID generator.
//
// 62^8 ≈ 2.18e14 keyspace. Even at 1 M jobs/day retained 24 h, collision
// probability per insert is ~5e-9, so the retry loop almost never fires.
// We use a per-thread Mersenne Twister seeded from a hash of high-resolution
// time + thread-id (CSPRNG quality isn't required — IDs aren't security
// tokens, just opaque handles).
// ---------------------------------------------------------------------------

namespace {

constexpr char kAlphabet[] =
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
constexpr int  kAlphabetLen = 62;
constexpr int  kIdLen       = 8;

std::string generate_id() {
    thread_local std::mt19937_64 rng(
        []{
            // Seed from time + thread id — sufficient diversity to avoid
            // duplicate streams across HTTP threads.
            auto now = std::chrono::steady_clock::now().time_since_epoch().count();
            std::ostringstream oss;
            oss << std::this_thread::get_id();
            return std::hash<std::string>{}(oss.str()) ^ static_cast<uint64_t>(now);
        }());
    std::uniform_int_distribution<int> pick(0, kAlphabetLen - 1);
    std::string out(kIdLen, '0');
    for (int i = 0; i < kIdLen; ++i) out[i] = kAlphabet[pick(rng)];
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Job — size helper.
// ---------------------------------------------------------------------------

std::size_t Job::approx_bytes() const {
    std::size_t b = result_bytes;
    // Add params input bytes (image inputs dominate).
    std::visit([&](auto& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, UpscaleParams> ||
                      std::is_same_v<T, TagParams> ||
                      std::is_same_v<T, BgremoveParams>) {
            b += p.input.size();
        }
        // GenerateRequest has no large binary fields.
    }, params);
    return b;
}

// ---------------------------------------------------------------------------
// JSON serializer for Job → /jobs/<id> response.
// ---------------------------------------------------------------------------

namespace {
std::string iso8601(std::chrono::system_clock::time_point tp) {
    auto t  = std::chrono::system_clock::to_time_t(tp);
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                  tp.time_since_epoch()).count() % 1'000'000;
    std::tm tm{};
    gmtime_r(&t, &tm);
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S")
        << "." << std::setw(6) << std::setfill('0') << us << "Z";
    return oss.str();
}
}  // namespace

nlohmann::json job_to_json(const Job& j) {
    nlohmann::json out;
    out["job_id"]       = j.id;
    out["kind"]         = job_kind_str(j.kind);
    out["state"]        = job_state_str(j.state.load());
    out["progress_pct"] = j.progress_pct.load();
    out["submitted_at"] = iso8601(j.timings.submitted_at);
    if (j.timings.assigned_at)
        out["assigned_at"]  = iso8601(*j.timings.assigned_at);
    if (j.timings.started_at)
        out["started_at"]   = iso8601(*j.timings.started_at);
    if (j.timings.completed_at)
        out["completed_at"] = iso8601(*j.timings.completed_at);
    if (j.worker_index)
        out["worker_index"] = *j.worker_index;
    if (j.state.load() == JobState::Done) {
        if (j.result_evicted.load()) {
            out["result_evicted"] = true;
        } else {
            out["result_url"] = "/jobs/" + j.id + "/result";
        }
        out["result_bytes"] = j.result_bytes;
        out["run_ms"]       = j.timings.run_ms();
        out["total_ms"]     = j.timings.total_ms();
    } else if (j.state.load() == JobState::Failed) {
        out["error"]    = j.error;
        out["run_ms"]   = j.timings.run_ms();
    }
    return out;
}

// ---------------------------------------------------------------------------
// JobStore implementation.
// ---------------------------------------------------------------------------

namespace {
// Snapshot the listeners outside any held lock, then fan out. Listeners may
// take locks of their own (WS broadcast → session locks) so we never hold
// the store mutex across a callback.
void fire_event(JobStore& store, const JobStore::JobEvent& ev,
                const std::vector<JobStore::EventCallback>& listeners) {
    (void)store;
    for (const auto& cb : listeners) {
        try { cb(ev); }
        catch (const std::exception& e) {
            spdlog::warn("JobStore event listener threw: {}", e.what());
        }
    }
}
}  // namespace

JobStore::JobStore(std::size_t result_cap_bytes, std::chrono::seconds metadata_ttl)
    : result_cap_bytes_(result_cap_bytes), metadata_ttl_(metadata_ttl) {}

std::string JobStore::insert(Job&& j) {
    auto job_sp = std::make_shared<Job>(std::move(j));
    job_sp->state = JobState::Queued;
    if (job_sp->timings.submitted_at.time_since_epoch().count() == 0) {
        job_sp->timings.submitted_at = std::chrono::system_clock::now();
    }
    std::string id;
    std::vector<NewJobCallback> ns;
    std::vector<EventCallback> evs;
    {
        std::unique_lock lk(mu_);
        for (int attempt = 0; attempt < 8; ++attempt) {
            id = generate_id();
            if (by_id_.find(id) == by_id_.end()) break;
            if (attempt == 7) {
                throw std::runtime_error("JobStore::insert: ID collision retry exhausted");
            }
        }
        job_sp->id = id;
        by_id_.emplace(id, job_sp);
        ns  = notifiers_;
        evs = event_listeners_;
    }
    // Arrival log — the FIRST trace of any job. Pairs with the
    // scheduler "→ worker[N]" line (after assignment) and the per-stage
    // begin/end logs (during execution). Grep `job_id=X` to follow the
    // entire chain. Kind label keeps the log compact; the JSON
    // payload (model / dims / etc.) is large so we don't dump it.
    spdlog::info("jobstore: job {} ARRIVED kind={} queue_depth_now={}",
                 id, [k = job_sp->kind]{
                     switch (k) {
                         case JobKind::Generate: return "generate";
                         case JobKind::Upscale:  return "upscale";
                         case JobKind::Tag:      return "tag";
                         case JobKind::Bgremove: return "bgremove";
                         case JobKind::Caption:  return "caption";
                     }
                     return "?";
                 }(),
                 by_id_.size());
    // Notify out-of-lock.
    for (auto& cb : ns) cb(id);
    JobEvent ev{
        id, job_sp->kind,
        JobState::Cancelled,  // sentinel "no prior state" — listeners detect via old==new transition
        JobState::Queued,
        std::nullopt, "", 0,
        std::chrono::system_clock::now()
    };
    // Use Queued as both old & new to signal "new arrival" cleanly.
    ev.old_state = JobState::Queued;
    fire_event(*this, ev, evs);
    return id;
}

std::shared_ptr<const Job> JobStore::get(const std::string& id) const {
    std::shared_lock lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return nullptr;
    return it->second;
}

bool JobStore::update(const std::string& id, std::function<void(Job&)> mutator) {
    std::shared_ptr<Job> job;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
    }
    // Job's atomics are safe under the shared lock; complex fields (timings,
    // result, error) only mutate from a single worker thread per job, so
    // they don't need additional locking here. The notifier callbacks below
    // also run out-of-lock.
    mutator(*job);
    return true;
}

bool JobStore::set_state(const std::string& id, JobState s) {
    return update(id, [s](Job& j) { j.state = s; });
}

bool JobStore::set_assigned(const std::string& id, int worker_index) {
    std::shared_ptr<Job> job;
    std::vector<EventCallback> evs;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
        evs = event_listeners_;
    }
    const JobState old = job->state.load();
    job->worker_index = worker_index;
    job->timings.assigned_at = std::chrono::system_clock::now();
    job->state = JobState::Assigned;
    fire_event(*this, JobEvent{id, job->kind, old, JobState::Assigned,
                               worker_index, "", job->progress_pct.load(),
                               std::chrono::system_clock::now(),
                               job->active_stage}, evs);
    return true;
}

bool JobStore::set_started(const std::string& id) {
    std::shared_ptr<Job> job;
    std::vector<EventCallback> evs;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
        evs = event_listeners_;
    }
    const JobState old = job->state.load();
    job->timings.started_at = std::chrono::system_clock::now();
    job->state = JobState::Running;
    fire_event(*this, JobEvent{id, job->kind, old, JobState::Running,
                               job->worker_index, "", job->progress_pct.load(),
                               std::chrono::system_clock::now(),
                               job->active_stage}, evs);
    return true;
}

bool JobStore::set_progress(const std::string& id, int pct) {
    if (pct < 0) pct = 0;
    if (pct > 99) pct = 99;   // 100 is reserved for set_result
    std::shared_ptr<Job> job;
    std::vector<EventCallback> evs;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
        evs = event_listeners_;
    }
    // Drop redundant updates so the listener fanout doesn't flood when a
    // sampler reports more granularity than progress can show. atomic
    // compare-store: only emit if the value actually changed.
    int prev = job->progress_pct.load(std::memory_order_relaxed);
    if (prev == pct) return true;
    job->progress_pct.store(pct, std::memory_order_relaxed);
    fire_event(*this, JobEvent{id, job->kind, JobState::Running, JobState::Running,
                               job->worker_index, "", pct,
                               std::chrono::system_clock::now(),
                               job->active_stage}, evs);
    return true;
}

bool JobStore::set_active_stage(const std::string& id, int worker_index,
                                std::string stage) {
    std::shared_ptr<Job> job;
    std::vector<EventCallback> evs;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
        evs = event_listeners_;
    }
    // Dedupe: skip the emit if neither the active GPU nor the stage label
    // moved. Pipelines call this freely at stage boundaries; without the
    // check a busy upscale loop could fire dozens of redundant frames.
    const auto same_worker =
        job->worker_index.has_value() && *job->worker_index == worker_index;
    if (same_worker && job->active_stage == stage) return true;
    job->worker_index = worker_index;
    job->active_stage = stage;
    fire_event(*this, JobEvent{id, job->kind, JobState::Running, JobState::Running,
                               worker_index, "", job->progress_pct.load(),
                               std::chrono::system_clock::now(),
                               std::move(stage)}, evs);
    return true;
}

bool JobStore::set_result(const std::string& id, JobResult&& result, std::size_t result_bytes) {
    JobKind kind;
    JobState old_state;
    std::optional<int> worker_index;
    std::vector<EventCallback> evs;
    {
        std::unique_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        auto& j = *it->second;
        // Make room before stashing the new bytes.
        if (result_bytes_total_ + result_bytes > result_cap_bytes_) {
            const std::size_t need = result_bytes_total_ + result_bytes - result_cap_bytes_;
            evict_lru_results_locked(need);
        }
        old_state = j.state.load();
        kind = j.kind;
        worker_index = j.worker_index;
        j.result = std::move(result);
        j.result_bytes = result_bytes;
        j.result_evicted = false;
        result_bytes_total_ += result_bytes;
        j.timings.completed_at = std::chrono::system_clock::now();
        j.progress_pct = 100;
        j.state = JobState::Done;
        evs = event_listeners_;
    }
    spdlog::info("jobstore: job {} COMPLETED (kind={}, {} bytes)",
                 id, kind == JobKind::Generate ? "generate"
                    : kind == JobKind::Upscale  ? "upscale"
                    : kind == JobKind::Tag      ? "tag"
                    : kind == JobKind::Bgremove ? "bgremove"
                    : kind == JobKind::Caption  ? "caption"  : "?",
                 result_bytes);
    fire_event(*this, JobEvent{id, kind, old_state, JobState::Done,
                               worker_index, "", 100,
                               std::chrono::system_clock::now()}, evs);
    return true;
}

bool JobStore::set_failed(const std::string& id, std::string error) {
    std::shared_ptr<Job> job;
    std::vector<EventCallback> evs;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
        evs = event_listeners_;
    }
    const JobState old = job->state.load();
    job->error = std::move(error);
    job->timings.completed_at = std::chrono::system_clock::now();
    job->state = JobState::Failed;
    spdlog::warn("jobstore: job {} FAILED — {}", id, job->error);
    fire_event(*this, JobEvent{id, job->kind, old, JobState::Failed,
                               job->worker_index, job->error,
                               job->progress_pct.load(),
                               std::chrono::system_clock::now()}, evs);
    return true;
}

bool JobStore::cancel(const std::string& id) {
    std::shared_ptr<Job> job;
    std::vector<EventCallback> evs;
    {
        std::shared_lock lk(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        job = it->second;
        evs = event_listeners_;
    }
    JobState expected = JobState::Queued;
    if (!job->state.compare_exchange_strong(expected, JobState::Cancelled)) {
        return false;   // already past Queued — too late
    }
    job->timings.completed_at = std::chrono::system_clock::now();
    spdlog::info("jobstore: job {} CANCELLED", id);
    fire_event(*this, JobEvent{id, job->kind, JobState::Queued, JobState::Cancelled,
                               job->worker_index, "",
                               job->progress_pct.load(),
                               std::chrono::system_clock::now()}, evs);
    return true;
}

std::size_t JobStore::count_active_for_kind(JobKind kind) const {
    std::size_t n = 0;
    std::shared_lock lk(mu_);
    for (const auto& [_, j] : by_id_) {
        if (j->kind != kind) continue;
        const auto s = j->state.load();
        if (s == JobState::Queued
         || s == JobState::Assigned
         || s == JobState::Running) {
            ++n;
        }
    }
    return n;
}

std::size_t JobStore::count_active_main_lane() const {
    std::size_t n = 0;
    std::shared_lock lk(mu_);
    for (const auto& [_, j] : by_id_) {
        // Main-lane kinds share each worker's async_thread; tag uses a
        // separate lane and doesn't belong in this aggregate.
        const auto k = j->kind;
        if (k != JobKind::Generate && k != JobKind::Upscale
         && k != JobKind::Bgremove && k != JobKind::Caption) continue;
        const auto s = j->state.load();
        if (s == JobState::Queued
         || s == JobState::Assigned
         || s == JobState::Running) {
            ++n;
        }
    }
    return n;
}

std::vector<std::shared_ptr<const Job>>
JobStore::list(std::optional<JobState> filter_state, std::optional<JobKind> filter_kind) const {
    std::vector<std::shared_ptr<const Job>> out;
    {
        std::shared_lock lk(mu_);
        out.reserve(by_id_.size());
        for (const auto& [_, j] : by_id_) {
            if (filter_state && j->state.load() != *filter_state) continue;
            if (filter_kind  && j->kind        != *filter_kind ) continue;
            out.push_back(j);
        }
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) {
                  return a->timings.submitted_at < b->timings.submitted_at;
              });
    return out;
}

std::size_t JobStore::purge_expired() {
    const auto cutoff = std::chrono::system_clock::now() - metadata_ttl_;
    std::vector<std::string> to_drop;
    {
        std::shared_lock lk(mu_);
        for (const auto& [id, j] : by_id_) {
            const auto s = j->state.load();
            if (s != JobState::Done && s != JobState::Failed && s != JobState::Cancelled) continue;
            if (j->timings.completed_at && *j->timings.completed_at < cutoff) {
                to_drop.push_back(id);
            }
        }
    }
    if (to_drop.empty()) return 0;
    std::unique_lock lk(mu_);
    std::size_t freed_bytes = 0;
    for (const auto& id : to_drop) {
        auto it = by_id_.find(id);
        if (it == by_id_.end()) continue;
        if (!it->second->result_evicted.load()) {
            freed_bytes += it->second->result_bytes;
        }
        by_id_.erase(it);
    }
    result_bytes_total_ -= std::min(result_bytes_total_, freed_bytes);
    spdlog::info("JobStore: purged {} expired job(s), freed {:.1f} MiB",
                 to_drop.size(), freed_bytes / (1024.0 * 1024.0));
    return to_drop.size();
}

std::size_t JobStore::result_bytes_in_use() const {
    std::shared_lock lk(mu_);
    return result_bytes_total_;
}

void JobStore::register_new_job_callback(NewJobCallback cb) {
    std::unique_lock lk(mu_);
    notifiers_.push_back(std::move(cb));
}

// Per-thread progress hook. Each worker thread sets this before calling
// pipe->generate() and clears it after; pipeline code calls report_step()
// from inside its denoise lambda. Thread-local so concurrent workers
// don't trample each other.
namespace {
thread_local ProgressHook tls_progress_hook;
}
void set_thread_progress_hook(ProgressHook hook) {
    tls_progress_hook = std::move(hook);
}
void report_step(int step, int total) {
    if (tls_progress_hook) {
        try { tls_progress_hook(step, total); }
        catch (const std::exception& e) {
            spdlog::warn("progress hook threw: {}", e.what());
        }
    }
}

// Per-thread active-stage hook. Same pattern as progress hook — installed
// by the dispatcher around each pipe->generate() call, cleared after.
// Pipeline code calls report_active_stage(device, PipelineStage::X) at
// stage boundaries; the dispatcher's installed callback resolves the
// device to a worker_index and forwards to JobStore::set_active_stage
// (which converts the enum to the wire id string). Calling with no hook
// installed is a no-op (legacy direct-submit path).
const char* stage_to_id(PipelineStage s) {
    switch (s) {
        case PipelineStage::None:        return "";
        case PipelineStage::Generating:  return "generating";
        case PipelineStage::Upscaling:   return "upscaling";
        case PipelineStage::Encoding:    return "encoding";
        case PipelineStage::Refining:    return "refining";
        case PipelineStage::Decoding:    return "decoding";
    }
    return "";   // unreachable; satisfies -Wreturn-type
}

namespace {
thread_local ActiveStageHook tls_active_stage_hook;
}
void set_thread_active_stage_hook(ActiveStageHook hook) {
    tls_active_stage_hook = std::move(hook);
}
void report_active_stage(c10::Device d, PipelineStage stage) {
    if (tls_active_stage_hook) {
        try { tls_active_stage_hook(d, stage); }
        catch (const std::exception& e) {
            spdlog::warn("active-stage hook threw: {}", e.what());
        }
    }
}

void JobStore::register_event_callback(EventCallback cb) {
    std::unique_lock lk(mu_);
    event_listeners_.push_back(std::move(cb));
}

void JobStore::evict_lru_results_locked(std::size_t freed_target) {
    // Walk Done jobs oldest-first, drop result bytes until we've freed enough.
    // Metadata + timings stay; only the heavy bytes go.
    struct Candidate {
        std::chrono::system_clock::time_point completed_at;
        std::shared_ptr<Job> j;
    };
    std::vector<Candidate> cands;
    cands.reserve(by_id_.size());
    for (const auto& [_, j] : by_id_) {
        if (j->state.load() != JobState::Done) continue;
        if (j->result_evicted.load()) continue;
        if (!j->timings.completed_at) continue;
        cands.push_back({*j->timings.completed_at, j});
    }
    std::sort(cands.begin(), cands.end(),
              [](const Candidate& a, const Candidate& b) {
                  return a.completed_at < b.completed_at;
              });
    std::size_t freed = 0;
    for (auto& c : cands) {
        if (freed >= freed_target) break;
        const auto b = c.j->result_bytes;
        c.j->result = std::monostate{};
        c.j->result_evicted = true;
        // Note: we keep result_bytes for /jobs/<id> reporting; the actual
        // bytes are gone.
        freed += b;
    }
    result_bytes_total_ -= std::min(result_bytes_total_, freed);
    if (freed > 0) {
        spdlog::info("JobStore: LRU-evicted {:.1f} MiB of result bytes "
                     "({} job(s) affected)",
                     freed / (1024.0 * 1024.0), cands.size());
    }
}

JobStore& global_job_store() {
    static JobStore inst;
    return inst;
}

}  // namespace foxburrow
