#pragma once

// Job — the unit of work managed by Foxburrow's async scheduler.
//
// Clients submit via POST /jobs/<kind>; the JobStore holds the Job in
// memory; the Scheduler thread picks it up and routes to a worker; the
// worker runs it and writes the result back into the Job. Clients poll
// GET /jobs/<id> for state and GET /jobs/<id>/result for the bytes.
//
// Everything is in-memory. No SSD writes (per operator requirement —
// avoid thrash). Results have their own LRU eviction policy: under memory
// pressure, result bytes are dropped first; metadata (id, state, timings)
// is kept up to 1h for audit + late-fetch debugging. Clients that
// request the bytes after eviction get 410 Gone with the job's metadata
// confirming it did complete.

#include "foxburrow/pipeline.hpp"   // GenerateRequest

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace foxburrow {

enum class JobKind {
    Generate,
    Upscale,
    Tag,
    Bgremove,
    Caption,
};

inline const char* job_kind_str(JobKind k) {
    switch (k) {
        case JobKind::Generate: return "generate";
        case JobKind::Upscale:  return "upscale";
        case JobKind::Tag:      return "tag";
        case JobKind::Bgremove: return "bgremove";
        case JobKind::Caption:  return "caption";
    }
    return "?";
}

enum class JobState {
    Queued,       // accepted, awaiting scheduler placement
    Assigned,     // scheduler picked a worker, enqueued on its local queue
    Running,      // worker is actively processing
    Done,         // finished successfully; result is available (or LRU-evicted)
    Failed,       // terminated with an error
    Cancelled,    // cancelled before it started (running jobs are not cancellable v1)
};

inline const char* job_state_str(JobState s) {
    switch (s) {
        case JobState::Queued:    return "queued";
        case JobState::Assigned:  return "assigned";
        case JobState::Running:   return "running";
        case JobState::Done:      return "done";
        case JobState::Failed:    return "failed";
        case JobState::Cancelled: return "cancelled";
    }
    return "?";
}

// Per-kind request parameters. We keep the existing GenerateRequest as-is
// for /generate (rich struct with width/height/prompt/hires settings etc.).
// The smaller kinds just carry the raw image bytes + a couple of options.

struct UpscaleParams {
    std::string upscaler_name;          // e.g. "RealESRGAN_x2plus"
    std::vector<std::uint8_t> input;    // PNG/JPEG bytes
    // Optional engine override for benchmarking ("" → auto-pick).
    std::string forced_engine;
    int tile_size_override = 0;         // 0 = auto
    int tile_pad = 10;
    int tile_batch_override = 0;        // 0 = use default
    bool channels_last = true;
    bool trt = true;
};

struct TagParams {
    std::string tagger_name;            // "" → default JTP_PILOT2 if present
    std::vector<std::uint8_t> input;
    float threshold = 0.2f;
    int top_k = 250;
};

struct BgremoveParams {
    std::string bgremover_name;         // "" → first available
    std::vector<std::uint8_t> input;
    std::string output_format = "rgba"; // "rgba" | "alpha"
};

struct CaptionParams {
    std::vector<std::uint8_t> input;            // PNG/JPEG bytes
    std::string system_prompt = "You are a helpful image captioner.";
    std::string user_prompt   = "Write a descriptive caption for this image in a formal tone.";
    int    max_new_tokens = 256;
    double temperature    = 0.6;
    double top_p          = 0.9;
    std::int64_t seed     = -1;
};

// Result kinds — type matches kind. std::monostate while pending/failed.
//   Generate, Upscale, Bgremove → PNG bytes
//   Tag                          → JSON (per the existing /tag schema)
using JobResult = std::variant<
    std::monostate,
    std::vector<std::uint8_t>,
    nlohmann::json
>;

// Wall-clock timestamps for each lifecycle event. Used by /jobs/<id>
// response and by TrafficStats for runtime accounting.
struct JobTimings {
    std::chrono::system_clock::time_point submitted_at = std::chrono::system_clock::now();
    std::optional<std::chrono::system_clock::time_point> assigned_at;
    std::optional<std::chrono::system_clock::time_point> started_at;
    std::optional<std::chrono::system_clock::time_point> completed_at;

    // Returns ms since `submitted_at`. Convenience for /capacity p50/p95.
    double total_ms() const {
        if (!completed_at) return 0.0;
        return std::chrono::duration<double, std::milli>(
            *completed_at - submitted_at).count();
    }
    double run_ms() const {
        if (!started_at || !completed_at) return 0.0;
        return std::chrono::duration<double, std::milli>(
            *completed_at - *started_at).count();
    }
};

struct Job {
    std::string  id;                    // 8-char base62, set by JobStore
    JobKind      kind;

    // Per-kind params. Selected variant matches `kind`. We use the existing
    // GenerateRequest struct verbatim for the generate kind so the SDXL
    // pipeline plumbing requires zero changes.
    std::variant<std::monostate,
                 GenerateRequest,
                 UpscaleParams,
                 TagParams,
                 BgremoveParams,
                 CaptionParams> params;

    std::atomic<JobState> state{JobState::Queued};

    // Placement decision — set when the scheduler routes the job to a
    // worker. Stays optional until then.
    std::optional<int> worker_index;

    // Submitter-supplied worker hint (e.g. `?worker=N` on the POST). When
    // set, the scheduler bypasses its scoring and routes the job directly
    // to that worker. Used for benchmarking / forcing placement; production
    // clients should leave this unset and trust the scheduler.
    std::optional<int> pinned_worker;

    JobTimings   timings;

    // Result body. Cleared by the result-cache LRU eviction under memory
    // pressure; `result_evicted` then flips to true so /result returns
    // 410 Gone instead of 404.
    JobResult    result;
    std::atomic<bool> result_evicted{false};

    // For /generate: 0..100 reported by the pipeline during the denoise
    // loop. For other kinds: 0 until Done, then 100.
    std::atomic<int>  progress_pct{0};

    // User-friendly stage label set by the pipeline at stage boundaries
    // (e.g. "Generating", "Upscaling", "Encoding"). Carried in every
    // outgoing job_event so the bot can render the current step on a
    // second line of the status message. Empty before the first stage
    // is reported. Mutated only under JobStore's write lock — read
    // freely; writers serialize via set_active_stage.
    std::string  active_stage;

    std::string  error;                 // populated on Failed

    // Approximate result-bytes size, used by the LRU evictor. Set when
    // the result is written by the worker.
    std::size_t  result_bytes = 0;

    Job() = default;
    // Move constructor — std::atomic isn't movable so we explicitly load
    // the source values. After move, the source is left in a valid
    // default-constructed state.
    Job(Job&& other) noexcept
        : id(std::move(other.id)),
          kind(other.kind),
          params(std::move(other.params)),
          state(other.state.load()),
          worker_index(other.worker_index),
          pinned_worker(other.pinned_worker),
          timings(other.timings),
          result(std::move(other.result)),
          result_evicted(other.result_evicted.load()),
          progress_pct(other.progress_pct.load()),
          active_stage(std::move(other.active_stage)),
          error(std::move(other.error)),
          result_bytes(other.result_bytes) {}
    Job& operator=(Job&& other) noexcept {
        if (this != &other) {
            id = std::move(other.id);
            kind = other.kind;
            params = std::move(other.params);
            state.store(other.state.load());
            worker_index = other.worker_index;
            pinned_worker = other.pinned_worker;
            timings = other.timings;
            result = std::move(other.result);
            result_evicted.store(other.result_evicted.load());
            progress_pct.store(other.progress_pct.load());
            active_stage = std::move(other.active_stage);
            error = std::move(other.error);
            result_bytes = other.result_bytes;
        }
        return *this;
    }
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    // Helper: total size estimate for memory accounting (params bytes +
    // result bytes). Params for image kinds dominate the metadata; we
    // count them here too so memory caps reflect actual occupancy.
    std::size_t approx_bytes() const;
};

// JSON serializers for the /jobs/<id> response shape. Implementation in
// job_store.cpp keeps them next to the lifecycle code.
nlohmann::json job_to_json(const Job& j);

}  // namespace foxburrow
