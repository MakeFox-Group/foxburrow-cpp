# Foxburrow Auto-Scheduler — Architecture

## Goal

Replace the synchronous, GPU-bound API with an asynchronous, queue-based
system where:
- Clients submit jobs and immediately receive a short queue ID.
- An internal scheduler owns ALL placement decisions across the GPU fleet.
- The system learns from observed runtimes to improve placement over time.
- `/capacity` advertises real-time per-endpoint slot counts; load balancers
  use it to route between Foxburrow instances.

The scheduler must be intelligent from day one: not just "least-loaded
worker," but model-locality-aware, role-aware, latency-aware, and adaptive.

## Public API

All work-initiating endpoints become async:

```
POST /jobs/generate     # body: form / query params (prompt, width, ...)
POST /jobs/upscale      # body: image bytes
POST /jobs/tag          # body: image bytes
POST /jobs/bgremove     # body: image bytes
    → 202 Accepted
    → { "job_id": "a3f9c2k1", "status": "queued",
        "submitted_at": "...", "queue_position": 3 }
```

Status and results polled separately:

```
GET  /jobs/<id>           → JSON: state + timing + progress
GET  /jobs/<id>/result    → image/png or application/json (per kind)
DELETE /jobs/<id>         → cancel (if queued; running jobs not cancellable in v1)
GET  /jobs                → list (filter by state, kind, age)

GET  /capacity            → per-endpoint slot counts + p50/p95 + queue depths
GET  /gpus                → per-GPU snapshot (kept for ops visibility)
```

Job IDs are 8-character base62 (62^8 ≈ 2.2 × 10^14 keyspace). Collision is
checked at insert (retry on conflict; practically never fires).

Job lifecycle:

```
                  ┌──────► CANCELLED  (only from Queued)
QUEUED ─► ASSIGNED ─► RUNNING ─┬─► DONE
                              └─► FAILED
```

Completed jobs (DONE/FAILED/CANCELLED) are retained 24h then purged. Result
bodies for image kinds are held in-memory while the job exists.

## Internal architecture

```
   ┌──────────────────────────────────────────────────────┐
   │                  HTTP layer (Boost.Beast)            │
   │  POST /jobs/<kind>   GET /jobs/<id>   GET /capacity  │
   └──────────────┬───────────────────────────────────────┘
                  │ submit_job(Job)
                  ▼
   ┌──────────────────────────────────────────────────────┐
   │                    JobStore                          │
   │   thread-safe map<id, Job>, TTL purge, notify        │
   └──────────────┬───────────────────────────────────────┘
                  │ wake
                  ▼
   ┌──────────────────────────────────────────────────────┐
   │                Scheduler thread                      │
   │   pops Queued jobs, picks worker via Router,         │
   │   pushes to worker's local queue                     │
   └──────┬───────────────────────────────────────────────┘
          │
          │   reads:  TrafficStats, LayoutManager
          ▼
   ┌──────────────────────────────────────────────────────┐
   │                RequestRouter                         │
   │   role + pinned-model + load + warmup awareness      │
   └──────────────────────────────────────────────────────┘
                  │
                  ▼ enqueue on worker[i].queue
   ┌──────────────────────────────────────────────────────┐
   │       Per-GPU worker threads (existing)              │
   │   pulls job, runs pipeline, records result           │
   └──────────────┬───────────────────────────────────────┘
                  │ on complete: TrafficStats.record(...)
                  ▼
   ┌──────────────────────────────────────────────────────┐
   │     TrafficStats (rolling histograms per             │
   │     (endpoint, model, gpu)) feeds:                   │
   │       • CapacityAdvertiser  (→ /capacity)            │
   │       • LayoutPlanner  (next-template scoring)       │
   │       • RequestRouter  (load + predicted-free-time)  │
   └──────────────────────────────────────────────────────┘

   ┌──────────────────────────────────────────────────────┐
   │      LayoutPlanner (background, every 60s)           │
   │   scores templates against recent traffic mix;       │
   │   if delta > threshold AND idle > 5min, triggers     │
   │   LayoutTransitioner.                                │
   └──────────────┬───────────────────────────────────────┘
                  ▼
   ┌──────────────────────────────────────────────────────┐
   │   LayoutTransitioner                                 │
   │   1. mark GPUs participating in change as DRAINING   │
   │   2. wait for in-flight to complete                  │
   │   3. evict + re-pin models per new layout            │
   │   4. mark READY; advertised capacity updates         │
   └──────────────────────────────────────────────────────┘
```

## Key data structures

### Job

```cpp
struct Job {
    std::string  id;                       // 8-char base62
    JobKind      kind;                     // Generate | Upscale | Tag | Bgremove
    std::variant<GenerateParams,
                 UpscaleParams,
                 TagParams,
                 BgremoveParams> params;

    std::atomic<JobState> state{JobState::Queued};

    // Timings — all set under JobStore mutex.
    std::chrono::steady_clock::time_point submitted_at;
    std::optional<std::chrono::steady_clock::time_point> assigned_at;
    std::optional<std::chrono::steady_clock::time_point> started_at;
    std::optional<std::chrono::steady_clock::time_point> completed_at;

    // Placement decision (set by Scheduler at Assigned).
    std::optional<int> worker_index;

    // Result, per kind. Image kinds hold the encoded PNG bytes; tag holds
    // the JSON. Empty until Done.
    std::variant<std::monostate,
                 std::vector<std::uint8_t>,   // PNG
                 nlohmann::json>               result;

    std::string error;                     // populated on Failed
    int progress_pct = 0;                  // optional, for /generate steps
};
```

### JobStore

```cpp
class JobStore {
public:
    std::string insert(Job&& j);                       // returns generated id
    std::shared_ptr<const Job> get(const std::string& id) const;
    void update(const std::string& id,
                std::function<void(Job&)> mutator);
    std::vector<std::shared_ptr<const Job>>
        list(std::optional<JobState> filter_state = std::nullopt,
             std::optional<JobKind> filter_kind = std::nullopt) const;
    bool cancel(const std::string& id);                // queued → cancelled
    void purge_completed_older_than(std::chrono::seconds ttl);

    // Wake any waiter (Scheduler thread).
    using NewJobCallback = std::function<void(const std::string& id)>;
    void on_new_job(NewJobCallback cb);
private:
    mutable std::shared_mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Job>> by_id_;
    std::vector<NewJobCallback> notifiers_;
};
```

### TrafficStats

Per-(endpoint, model, gpu) rolling EWMA + recent-N histogram:

```cpp
class TrafficStats {
public:
    void record_runtime(JobKind kind, const std::string& model,
                        int worker_index, double ms);
    void on_submit(JobKind kind);
    void on_complete(JobKind kind);

    // Predicted runtime for a new job of (kind, model, worker_index).
    // Returns p50 if we have history; falls back to global p50 for kind.
    double predicted_runtime_ms(JobKind kind, const std::string& model,
                                int worker_index) const;

    // Snapshot for /capacity.
    struct EndpointStats {
        std::size_t in_flight;
        std::size_t queued;
        double p50_ms;
        double p95_ms;
        std::size_t total_completed_24h;
    };
    std::unordered_map<JobKind, EndpointStats> snapshot() const;

private:
    // (kind, model, gpu) → ring-buffer of last 100 runtimes
    struct Series { std::deque<double> samples; double ewma_p50; };
    std::unordered_map<std::string, Series> series_;   // key = "kind:model:gpu"
    std::array<std::atomic<std::size_t>, NUM_KINDS> in_flight_;
    std::array<std::atomic<std::size_t>, NUM_KINDS> total_completed_;
    mutable std::shared_mutex mu_;
};
```

### RequestRouter

```cpp
class RequestRouter {
public:
    struct Decision {
        int worker_index;
        std::string reason;            // for /jobs/<id> debug info
    };
    Decision pick(const Job& job,
                  const std::vector<WorkerSnapshot>& workers,
                  const TrafficStats& stats);

private:
    // Tier preference per endpoint:
    //   Generate          : Primary → Mixed → Aux
    //   Upscale/Tag/Bgrm  : Aux     → Mixed → Primary
    // Within a tier, prefer (in order):
    //   1. Worker with the requested model PINNED (zero cold-load cost)
    //   2. Worker that already has the model LOADED (zero re-load cost)
    //   3. Worker with shortest predicted-free-time
    //      = current_queue_predicted_completion + in_flight_remaining
    //   4. Worker with lowest queue_depth (tiebreaker)
};
```

### CapacityAdvertiser

`/capacity` returns:

```json
{
  "endpoints": {
    "generate":  { "max_concurrent": 6, "in_flight": 1, "queue_depth": 0,
                    "p50_ms": 11200, "p95_ms": 13500 },
    "upscale":   { "max_concurrent": 4, "in_flight": 0, "queue_depth": 0,
                    "p50_ms": 240, "p95_ms": 380 },
    "tag":       { "max_concurrent": 4, "in_flight": 0, "queue_depth": 0,
                    "p50_ms": 85, "p95_ms": 120 },
    "bgremove":  { "max_concurrent": 4, "in_flight": 0, "queue_depth": 0,
                    "p50_ms": 420, "p95_ms": 600 }
  },
  "fleet": {
    "gpus": 2,
    "primaries": 1,
    "aux": 1,
    "mixed": 0,
    "warming_up": 0
  }
}
```

`max_concurrent` = count of qualified workers in the preferred tier for that
endpoint (plus fallback tiers, weighted). This is what a load balancer reads
to know whether to send the next request here vs another Foxburrow instance.

### LayoutPlanner + LayoutTransitioner (Phase 3)

Static template library:

```cpp
struct LayoutTemplate {
    std::string name;
    // Per-role count requirements relative to total fleet.
    double primary_ratio;     // e.g. 0.8
    double aux_ratio;         // e.g. 0.2
    // Models that must be pinned on aux cards.
    std::set<std::string> aux_pinned_models;
};

const std::vector<LayoutTemplate> kTemplates = {
    {"heavy_generate", 1.0, 0.0, {}},
    {"mixed",          0.8, 0.2, {"RealESRGAN_x2plus", "JTP_PILOT2"}},
    {"aux_burst",      0.5, 0.5, {"RealESRGAN_x2plus", "RMBG-2.0", "JTP_PILOT2"}},
};
```

LayoutPlanner runs every 60s:
1. Score current template against recent traffic mix (weighted predicted throughput).
2. Score every other template against same mix.
3. If best score > current score × 1.15 AND last_change > 5 min ago, recommend transition.
4. LayoutTransitioner applies it (drain affected workers, evict, re-pin, advertise).

In v1 we ship with a static layout in foxburrow.ini and the planner just
observes (writes recommendations to log). Adaptive transitions land in a
follow-up once we've seen real production traffic patterns.

## Worker integration

Existing `Worker` struct already has a per-worker queue and worker_loop.
Changes:
1. Worker pulls Jobs (not Generate requests) from queue.
2. After completion, calls `TrafficStats::record_runtime(...)`.
3. Updates Job state via JobStore.update(id, mutator).
4. Existing role/pinned fields on Worker (from GpuConfig) feed Router.

Old sync endpoints (`POST /generate`, `POST /upscale`, etc) are removed —
the only path to work is via `/jobs/<kind>`.

## File layout

New:
- `include/foxburrow/job.hpp`        — Job struct, JobKind, JobState
- `include/foxburrow/job_store.hpp`  — JobStore class
- `src/job_store.cpp`
- `include/foxburrow/traffic_stats.hpp`
- `src/traffic_stats.cpp`
- `include/foxburrow/scheduler.hpp`  — Scheduler thread + RequestRouter
- `src/scheduler.cpp`
- `include/foxburrow/layout_planner.hpp`  (Phase 3)
- `src/layout_planner.cpp`           (Phase 3)
- `src/id_gen.cpp`                   — 8-char base62 generator

Modified:
- `src/http_server.cpp`              — new /jobs/* endpoints, remove old sync paths
- `src/dispatcher.cpp`               — worker_loop now consumes Job instead of GenerateRequest
- `include/foxburrow/dispatcher.hpp` — Dispatcher owns JobStore + Scheduler + TrafficStats
- `src/main.cpp`                     — wire everything up

## Implementation order

Each step compiles + the system is functional after each:

1. **Job + JobStore + ID gen** — foundation, no behavior change
2. **TrafficStats** — wired in but unused
3. **New /jobs endpoints (POST) for /upscale only** — proves the async path end-to-end on the simplest endpoint
4. **GET /jobs/<id> + GET /jobs/<id>/result + DELETE** — completes the lifecycle
5. **Wire scheduler thread + RequestRouter** — moves placement decisions from HTTP thread to scheduler
6. **Port /generate, /tag, /bgremove to /jobs** — covers all endpoints
7. **Remove old sync endpoints** — only async API remains
8. **CapacityAdvertiser + /capacity** — load-balancer-facing view
9. **LayoutPlanner observe-only mode** — logs template scores, doesn't migrate
10. **LayoutTransitioner** — actually migrate models when planner recommends

Phases 1-8 are the "production-grade" milestone — fully functional async system.
Phase 9-10 are the adaptive layer.

## Out of scope for v1

- Persistent JobStore (in-memory only; restart loses jobs)
- Inter-instance scheduling (handled by the LB in front)
- Priority queues (FIFO only)
- Job dependencies / pipelines (one job = one unit of work)
- Backpressure beyond simple queue-depth limits

These can land in v2 as needed.
