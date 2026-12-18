#include "foxburrow/plan_cache.hpp"
#include "foxburrow/stage_output_fingerprint.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/stage.hpp"
#include "foxburrow/cuda_thread.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/tensor_transfer.hpp"

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"
#include "foxburrow/shared_module_guard.hpp"   // park_cuda_event
#include "foxburrow/stage_kind.hpp"

#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace foxburrow {

// Optional EventBus wiring for StageBus. main.cpp calls
// set_stage_bus_event_bus(&bus) once after construction. nullptr =
// events dropped silently (default; non-CUDA / unit-test builds).
namespace {
EventBus*  g_stage_bus_event_bus = nullptr;
std::mutex g_stage_bus_event_bus_mu;
}  // namespace

void set_stage_bus_event_bus(EventBus* bus) {
    std::lock_guard lk(g_stage_bus_event_bus_mu);
    g_stage_bus_event_bus = bus;
}

// ── Thread-local stage-load context ──────────────────────────────────────────
// The component / model-cache layer is deliberately job-agnostic (one cached copy serves many jobs),
// so the job_id needed to tag a "loading" job_event isn't available there. GpuRunner::loop DOES have
// the job_id + stage_id + gpu_index and runs the stage synchronously on its own thread — so it sets
// this thread-local around stage.run(), and the nested loaders (checkpoint disk read, component H2D)
// publish ComponentLoadStarted enriched with the active job via notify_component_load(). Valid for the
// whole stage run; cleared after.
namespace {
thread_local std::string  t_load_job_id;
thread_local std::vector<std::pair<std::int64_t, std::int64_t>> t_timed_intervals;
thread_local std::vector<std::pair<std::string, std::string>> t_timing_members;
thread_local std::uint64_t t_load_attempt_id = 0;
thread_local std::string  t_load_stage_id;
thread_local int          t_load_gpu_index = -1;
thread_local bool         t_load_active    = false;
thread_local std::int64_t t_load_total_ms  = 0;   // load ms charged to the active stage (pure-compute)
thread_local double t_transfer_total_ms = 0.0;
// Time the stage spent BLOCKED waiting for VRAM rather than doing work.
//
// A stage can be placed on a card that looks idle and then find itself behind
// another job's pinned components -- placement and occupancy are decided ~200ms
// apart, and the loser blocks inside ensure_vram until the winner's stage
// finishes and its components become evictable. Measured on prod: a
// TEXT_ENCODE billed 13.0s of which ~12.5s was this wait, on a card whose
// components belonged to a different model entirely.
//
// That wait is real latency but it is NOT the stage's compute, and counting it
// as such makes identical jobs read 12.9s or 27.4s depending on who they landed
// behind. Billed out of pure-compute the same way component loads are.
thread_local std::int64_t t_vram_wait_ms   = 0;
thread_local std::int64_t t_alloc_ms       = 0;   // allocator time inside this stage's loads (module_load alloc bracket)
thread_local std::int64_t t_lora_apply_us  = 0;   // at-output LoRA apply µs accrued this stage (z-image DiT)
thread_local std::int64_t t_lora_read_us   = 0;   // LoRA delta read (materialize) µs accrued during the host-bake
thread_local bool         t_lora_read_gate = false; // gate: only accrue lora-read µs while a bake is in flight
// Nested-exclusion accumulator: ms already billed to their OWN timing rows by scopes nested
// inside a ComponentLoadScope (a LoraBakeScope's bake, or a nested ComponentLoadScope). The
// enclosing scope subtracts the delta across its window from both its row and its
// t_load_total_ms contribution, so nested work is billed exactly once.
thread_local std::int64_t t_nested_billed_ms = 0;
// Overlay twins of t_nested_billed_ms: alloc ms and H2D bytes a NESTED
// ComponentLoadScope already reported on its own row. The enclosing scope
// diffs these across its window and subtracts, so each overlay unit lands on
// exactly one row — previously the outer row re-reported the nested scope's
// alloc/h2d (a row's alloc_ms could exceed its own net duration). Monotone
// per thread, snapshot-diffed like t_h2d_bytes; never reset.
thread_local std::int64_t  t_nested_alloc_ms = 0;
thread_local std::uint64_t t_nested_h2d      = 0;
// Per-thread H2D byte counter, fed by PinnedStagingRing::copy_h2d. Monotonic per thread;
// ComponentLoadScope diffs it across its window for the per-component H2D log line.
thread_local std::uint64_t t_h2d_bytes = 0;
thread_local std::string  t_stage_model_override;  // per-stage model override (the stage's gen model)
thread_local std::string  t_stage_vae_model;       // VAE-kind-scoped override (set by get_vae; see header)
thread_local StageKind    t_stage_kind_override = StageKind::UNKNOWN;  // per-stage kind override (VAE_DECODE_TILED when the decode tiled)

EventBus* current_event_bus() {
    std::lock_guard ebmu(g_stage_bus_event_bus_mu);
    return g_stage_bus_event_bus;
}

}  // namespace

StageLoadContext current_stage_load_context() {
    return {t_load_job_id, t_load_stage_id, t_load_gpu_index, t_load_attempt_id, t_load_active};
}

void set_stage_load_context(const std::string& job_id, const std::string& stage_id, int gpu_index, std::uint64_t attempt_id) {
    t_timed_intervals.clear();
    t_timing_members.clear();
    t_load_attempt_id = attempt_id;
    t_load_job_id    = job_id;
    t_load_stage_id  = stage_id;
    t_load_gpu_index = gpu_index;
    t_load_active    = true;
    t_load_total_ms  = 0;
    t_transfer_total_ms = 0.0;
    t_vram_wait_ms   = 0;
    t_alloc_ms       = 0;
    t_lora_apply_us  = 0;
    t_lora_read_us   = 0;
    t_lora_read_gate = false;
    t_stage_model_override.clear();
    t_stage_vae_model.clear();
    t_stage_kind_override = StageKind::UNKNOWN;
}

std::string stage_load_job_id() {
    return t_load_active ? t_load_job_id : std::string{};
}

std::string stage_load_stage_id() {
    return t_load_active ? t_load_stage_id : std::string{};
}

std::uint64_t stage_load_attempt_id() {
    return t_load_active ? t_load_attempt_id : 0;
}

void clear_stage_load_context() {
    t_timed_intervals.clear();
    t_timing_members.clear();
    t_load_attempt_id = 0;
    t_load_active = false;
    t_load_job_id.clear();
    t_load_stage_id.clear();
    t_load_gpu_index = -1;
    t_load_total_ms  = 0;
    t_transfer_total_ms = 0.0;
    t_vram_wait_ms   = 0;
    t_alloc_ms       = 0;
    t_lora_apply_us  = 0;
    t_lora_read_us   = 0;
    t_lora_read_gate = false;
    t_stage_model_override.clear();
    t_stage_vae_model.clear();
    t_stage_kind_override = StageKind::UNKNOWN;
}

// Per-stage model override: get_vae sets this to the forced-VAE name so the VAE compute stage's
// timing row names the VAE (not the checkpoint). The gpu_runner reads it via stage_model_or().
void set_stage_model(const std::string& model) { t_stage_model_override = model; }

std::string stage_model_or(const std::string& fallback) {
    return t_stage_model_override.empty() ? fallback : t_stage_model_override;
}

// VAE-kind-scoped override — see the header for why this is NOT the general override (get_vae runs
// inside non-VAE stages too, and the general slot contaminated their rows: job 31956731).
void set_stage_vae_model(const std::string& model) { t_stage_vae_model = model; }

std::string stage_compute_model_or(StageKind kind, const std::string& fallback) {
    const bool vae_kind = kind == StageKind::VAE_ENCODE || kind == StageKind::VAE_DECODE
                       || kind == StageKind::VAE_DECODE_TILED;
    if (vae_kind && !t_stage_vae_model.empty()) return t_stage_vae_model;
    return stage_model_or(fallback);
}

// Per-stage kind override: a stage that resolves its own kind at runtime (the VAE decode reports
// VAE_DECODE_TILED only when it actually tiled — VRAM-driven, not a base-vs-hires property) calls
// set_stage_kind(); the gpu_runner reads it via stage_kind_or(stage_kind_from_op_tag(op_tag)).
void set_stage_kind(StageKind k) { t_stage_kind_override = k; }
StageKind stage_kind_or(StageKind fallback) {
    return t_stage_kind_override == StageKind::UNKNOWN ? fallback : t_stage_kind_override;
}

std::int64_t now_utc_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::int64_t stage_load_total_ms() { return t_load_total_ms; }
double stage_transfer_total_ms() { return t_transfer_total_ms; }
std::int64_t stage_vram_wait_ms()   { return t_vram_wait_ms; }
void add_stage_vram_wait_ms(std::int64_t ms) { if (t_load_active && ms > 0) t_vram_wait_ms += ms; }
std::int64_t stage_alloc_ms() { return t_alloc_ms; }
void add_stage_alloc_ms(std::int64_t ms) { if (t_load_active && ms > 0) t_alloc_ms += ms; }

namespace {

struct TrainCover {
    int active = 0;                  // the run's stages under way now
    std::int64_t last_ended_ms = 0;  // when the last of them ended (0: none has yet)
    std::string last;                // which it was
    std::int64_t touched_ms = 0;
};

std::mutex g_train_cover_mu;
std::unordered_map<std::string, TrainCover> g_train_cover;

// (longer than a hand-over between two stages takes; shorter than anything
// worth calling idle would be missed by)
constexpr std::int64_t kTrainIdleGapMs = 500;

}  // namespace

// (a length of time is measured: by the steady clock, which the clock on the
// wall being set does not move)
static std::int64_t cover_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void watch_train_cover(const std::string& job_id) {
    const auto now = cover_now_ms();
    std::lock_guard lock(g_train_cover_mu);
    // (a run that ended is not told to anyone here: what it left is dropped
    // once it has been quiet for an hour)
    std::erase_if(g_train_cover, [&](const auto& entry) {
        return entry.second.active == 0 && now - entry.second.touched_ms > 3'600'000;
    });
    g_train_cover.try_emplace(job_id).first->second.touched_ms = now;
}

void begin_train_cover(const std::string& job_id) {
    watch_train_cover(job_id);
    std::lock_guard lock(g_train_cover_mu);
    // An attempt begins: the time since an earlier attempt of the same job
    // ended is not a gap in this one.
    auto& cover = g_train_cover[job_id];
    if (cover.active == 0) {
        cover.last_ended_ms = 0;
        cover.last.clear();
    }
}

TrainCoverScope::TrainCoverScope(const std::string& job_id, std::string what)
    : job_id_(job_id), what_(std::move(what)) {
    const auto now = cover_now_ms();
    std::int64_t gap = 0;
    std::string before;
    {
        std::lock_guard lock(g_train_cover_mu);
        const auto found = g_train_cover.find(job_id_);
        if (found == g_train_cover.end()) return;
        watched_ = true;
        auto& cover = found->second;
        if (cover.active == 0 && cover.last_ended_ms > 0) {
            gap = now - cover.last_ended_ms;
            before = cover.last;
        }
        ++cover.active;
        cover.touched_ms = now;
    }
    if (gap > kTrainIdleGapMs)
        spdlog::warn("[train] job={} had no stage under way for {} ms, between {} and {}",
                     job_id_, gap, before, what_);
}

TrainCoverScope::~TrainCoverScope() {
    if (!watched_) return;
    const auto now = cover_now_ms();
    std::lock_guard lock(g_train_cover_mu);
    const auto found = g_train_cover.find(job_id_);
    if (found == g_train_cover.end()) return;
    auto& cover = found->second;
    if (cover.active > 0) --cover.active;
    cover.last_ended_ms = now;
    cover.last = what_;
    cover.touched_ms = now;
}

std::size_t stage_timing_checkpoint() { return t_timed_intervals.size(); }

StageTimedIntervals take_stage_timed_intervals() { return std::move(t_timed_intervals); }

void adopt_stage_timed_intervals(const std::vector<StageTimedIntervals>& from_threads) {
    if (!t_load_active) return;
    StageTimedIntervals all;
    for (const auto& intervals : from_threads)
        all.insert(all.end(), intervals.begin(), intervals.end());
    if (all.empty()) return;
    std::sort(all.begin(), all.end());
    // (the clock they cover: side-by-side reads overlap, and overlap is one stretch of waiting)
    std::int64_t covered = 0;
    auto cursor = all.front().first;
    for (const auto& [a, b] : all) {
        const auto from = std::max(a, cursor);
        if (b > from) { covered += b - from; cursor = b; }
    }
    t_timed_intervals.insert(t_timed_intervals.end(), all.begin(), all.end());
    t_load_total_ms += covered;
}

void set_stage_timing_members(std::vector<std::pair<std::string, std::string>> members) {
    t_timing_members = std::move(members);
}

StageTimingRecord exclusive_stage_timing(StageTimingRecord rec, std::size_t checkpoint) {
    rec.ended_at_ms = std::max(rec.started_at_ms, rec.ended_at_ms);
    std::vector<std::pair<std::int64_t, std::int64_t>> children;
    for (auto i = checkpoint; i < t_timed_intervals.size(); ++i) {
        const auto [a, b] = t_timed_intervals[i];
        if (b > rec.started_at_ms && a < rec.ended_at_ms)
            children.emplace_back(std::max(a, rec.started_at_ms), std::min(b, rec.ended_at_ms));
    }
    std::sort(children.begin(), children.end());
    auto cursor = rec.started_at_ms;
    rec.intervals.clear();
    for (const auto& [a, b] : children) {
        if (a > cursor) rec.intervals.emplace_back(cursor, a);
        cursor = std::max(cursor, b);
    }
    if (cursor < rec.ended_at_ms) rec.intervals.emplace_back(cursor, rec.ended_at_ms);
    rec.duration_ms = 0;
    for (const auto& [a, b] : rec.intervals) rec.duration_ms += b - a;
    return rec;
}

void publish_stage_timing(const std::string& stage_id, const std::string& job_id, int gpu_index,
                          StageKind kind, const std::string& model,
                          std::int64_t started_at_ms, std::int64_t ended_at_ms) {
    publish_stage_timing(StageTimingRecord{stage_id, job_id, gpu_index, kind, model,
                                         started_at_ms, ended_at_ms});
}

void publish_stage_timing(const StageTimingRecord& source) {
    auto rec = source;
    if (rec.duration_ms < 0) {
        rec.duration_ms = std::max<std::int64_t>(0, rec.ended_at_ms - rec.started_at_ms);
        if (rec.duration_ms > 0) rec.intervals.emplace_back(rec.started_at_ms, rec.ended_at_ms);
    }
    if (t_load_active && rec.job_id == t_load_job_id)
        t_timed_intervals.insert(t_timed_intervals.end(), rec.intervals.begin(), rec.intervals.end());
    if (rec.cpu_meter_key.empty()) rec.cpu_meter_key = rec.stage_id;
    if (auto* bus = current_event_bus()) {
        if (t_timing_members.empty() || rec.job_id != t_load_job_id) {
            bus->publish(rec);
        } else {
            // The whole execution, including its loads, belongs to every member.
            // Divide energy, not latency: each member experienced the full span.
            const auto begin = rec.share_begin, end = rec.share_end, total = rec.share_total;
            for (std::size_t i = 0; i < t_timing_members.size(); ++i) {
                rec.stage_id = t_timing_members[i].first;
                rec.job_id = t_timing_members[i].second;
                rec.share_begin = begin * t_timing_members.size() + (end - begin) * i;
                rec.share_end = rec.share_begin + end - begin;
                rec.share_total = total * t_timing_members.size();
                bus->publish(rec);
            }
        }
    }
}

StageTimingScope::StageTimingScope(std::string stage_id, std::string job_id, int gpu_index,
                                  StageKind kind, std::string model)
    : stage_id_(std::move(stage_id)), job_id_(std::move(job_id)), model_(std::move(model)),
      gpu_index_(gpu_index), kind_(kind), began_(now_utc_ms()), load0_(stage_load_total_ms()),
      wait0_(stage_vram_wait_ms()), alloc0_(stage_alloc_ms()), checkpoint_(stage_timing_checkpoint()) {
    if (gpu_index_ >= 0 && Gpus::initialised())
        contended0_ = Gpus::instance().lane(gpu_index_).card().contended_ms();
}

StageTimingScope::~StageTimingScope() {
    try { finish(); }
    catch (const std::exception& e) {
        try { spdlog::error("[accounting] stage {} could not be recorded: {}", stage_id_, e.what()); }
        catch (...) {}
    } catch (...) {}
}

void StageTimingScope::finish() {
    if (finished_) return;
    finished_ = true;
    const auto kind = stage_kind_or(kind_);
    auto rec = exclusive_stage_timing(StageTimingRecord{stage_id_, job_id_, gpu_index_, kind,
        stage_compute_model_or(kind, model_), began_, now_utc_ms()}, checkpoint_);
    rec.load_ms = std::max<std::int64_t>(0, stage_load_total_ms() - load0_);
    rec.vram_wait_ms = std::max<std::int64_t>(0, stage_vram_wait_ms() - wait0_);
    rec.alloc_ms = std::max<std::int64_t>(0, stage_alloc_ms() - alloc0_);
    if (gpu_index_ >= 0 && Gpus::initialised())
        rec.overlap_ms = std::clamp<std::int64_t>(
            Gpus::instance().lane(gpu_index_).card().contended_ms() - contended0_,
            0, rec.ended_at_ms - rec.started_at_ms);
    publish_stage_timing(rec);
}

void publish_stage_progress(const StageProgress& progress) {
    if (EventBus* bus = current_event_bus()) bus->publish(progress);
}

void publish_train_progress(const TrainProgress& progress) {
    if (EventBus* bus = current_event_bus()) bus->publish(progress);
}

void publish_train_preview(const TrainPreview& preview) {
    if (EventBus* bus = current_event_bus()) bus->publish(preview);
}

void publish_train_checkpoint(const TrainCheckpoint& checkpoint) {
    if (EventBus* bus = current_event_bus()) bus->publish(checkpoint);
}

void publish_train_validation(const TrainValidation& validation) {
    if (EventBus* bus = current_event_bus()) bus->publish(validation);
}

void add_lora_apply_us(std::int64_t us) {
    if (t_load_active && us > 0) t_lora_apply_us += us;
}

// Emit ONE APPLY_LORA row for all the at-output LoRA work accrued across this stage's forward (z-image
// DiT: interleaved per-block per-step), and charge that time OUT of the stage's pure compute (like a
// load). The window is synthesised — ends now, length = the accrued total — because the applies are
// interleaved, not a contiguous span; the duration is the meaningful figure. No-op without LoRA work.
void emit_lora_apply_timing(const std::string& model) {
    const std::int64_t us = t_lora_apply_us;
    t_lora_apply_us = 0;
    if (!t_load_active || us <= 0) return;
    const std::int64_t ms = (us + 500) / 1000;   // round µs → ms
    if (ms <= 0) return;                          // sub-ms total — skip the row, don't perturb compute
    t_load_total_ms += ms;                        // bill LoRA out of DIT_SAMPLE pure compute
    const std::int64_t ended = now_utc_ms();
    publish_stage_timing(t_load_stage_id, t_load_job_id, t_load_gpu_index,
                         StageKind::APPLY_LORA, model, ended - ms, ended);
}

// --- LoRA host-bake read/merge split -------------------------------------------------------------
// During an SDXL host-bake the LoRA delta READ (SafetensorsFile::materialize) and the MERGE math are
// interleaved per-tensor, so they can't be two separate scopes. Instead the bake gates a thread-local
// read accumulator (materialize accrues into it while the gate is on), and LoraBakeScope reports the
// read slice as LOAD_LORA and the remaining bake time as BAKE_LORA.
// (set_lora_read_gate REMOVED — zero callers; the gate is set directly below.)
bool lora_read_gate_active()     { return t_lora_read_gate; }
void add_lora_read_us(std::int64_t us) { if (us > 0) t_lora_read_us += us; }

// Unconditional (no t_load_active gate): the counter is a cheap per-thread monotonic tally and
// the scopes diff it, so accruing outside a stage costs one add and reads as zero to everyone.
void add_component_h2d_bytes(std::size_t bytes) { t_h2d_bytes += bytes; }

LoraBakeScope::LoraBakeScope(std::vector<std::pair<std::string, std::size_t>> loras)
    : active_(t_load_active), loras_(std::move(loras)), start_ms_(0) {
    t_lora_read_us   = 0;
    t_lora_read_gate = true;   // an in-bake delta read would accrue here (currently unfed — see header)
    if (!active_) return;
    start_ms_  = now_utc_ms();
    timing_checkpoint_ = stage_timing_checkpoint();
    excl_snap_ = t_nested_billed_ms;
    // Overlay-twin snapshots, symmetric with ComponentLoadScope's ctor: the
    // dtor claims this bake window's alloc/h2d so the ENCLOSING scope — whose
    // duration already excludes the bake — excludes its overlays too.
    h2d_snap_        = t_h2d_bytes;
    alloc_snap_      = t_alloc_ms;
    excl_alloc_snap_ = t_nested_alloc_ms;
    excl_h2d_snap_   = t_nested_h2d;
    if (EventBus* bus = current_event_bus()) {
        bus->publish(ComponentLoadStarted{t_load_stage_id, t_load_job_id, t_load_gpu_index,
                                          StageKind::BAKE_LORA, t_load_attempt_id});
    }
}

LoraBakeScope::~LoraBakeScope() {
  // See ComponentLoadScope::~ComponentLoadScope — a destructor is implicitly
  // noexcept, and this one publishes TWO EventBus records PER LoRA, so a stack of
  // 8 LoRAs is 16 chances to throw out of a destructor and abort the daemon with
  // no diagnosable message.
  try {
    t_lora_read_gate = false;
    const std::int64_t read_us = t_lora_read_us;
    t_lora_read_us = 0;
    if (!active_) return;
    const std::int64_t end_ms = now_utc_ms();
    // max(0,·): now_utc_ms is system_clock, and a backward wall-clock step between ctor and dtor
    // must not produce a negative window (or feed std::clamp a lo > hi below — UB).
    const std::int64_t wall = std::max<std::int64_t>(0, end_ms - start_ms_);   // whole bake window
    // SELF-EXCLUSION, symmetric with ComponentLoadScope: anything nested inside this bake that
    // already billed its own rows (none today, but the invariant must not depend on that) is
    // subtracted, so each ms is billed exactly once no matter how scopes nest.
    const std::int64_t inner = std::clamp<std::int64_t>(t_nested_billed_ms - excl_snap_, 0, wall);
    const std::int64_t total = wall - inner;               // this bake's own billed share
    t_load_total_ms += total;                              // charge it out of the parent stage's compute
    // Billed here, on the LOAD_LORA/BAKE_LORA rows below — tell any ENCLOSING ComponentLoadScope
    // (the GPU-resident bake runs inside LOAD_UNET's scope) to bill its window MINUS this bake,
    // so the bake is charged exactly once and LOAD_UNET reports only the actual load.
    t_nested_billed_ms += total;
    // OVERLAY TWINS, telescoped exactly like ComponentLoadScope's dtor: claim this bake window's
    // own alloc-bracket ms and ring-fed H2D bytes (net of any scope nested INSIDE the bake, which
    // already claimed its share) so the enclosing row's alloc_ms/h2d_bytes exclude the bake window
    // the way its duration already does. Without this, a bake that routes uploads through
    // PinnedStagingRing::copy_h2d or an alloc bracket lands them on LOAD_UNET's overlays — a row
    // whose alloc_ms exceeds its own net duration. (Today's resident bake is a bare .to(dev), so
    // both deltas are zero; the telescoping is the invariant, not a live-bug fix.)
    {
        const std::int64_t nested_alloc =
            std::clamp<std::int64_t>(t_nested_alloc_ms - excl_alloc_snap_, 0,
                                     t_alloc_ms - alloc_snap_);
        const std::uint64_t nested_h2d =
            std::min<std::uint64_t>(t_nested_h2d - excl_h2d_snap_,
                                    t_h2d_bytes - h2d_snap_);
        t_nested_alloc_ms += (t_alloc_ms - alloc_snap_) - nested_alloc;
        t_nested_h2d      += (t_h2d_bytes - h2d_snap_) - nested_h2d;
    }
    const std::int64_t read_ms  = std::min((read_us + 500) / 1000, total);
    EventBus* bus = current_event_bus();
    if (!bus || loras_.empty()) return;

    // Reads and merges are interleaved: retain their real common window and
    // divide its energy by the measured read/merge duration and LoRA byte share.
    // Never manufacture sequential windows over unrelated power measurements.
    auto base = exclusive_stage_timing(StageTimingRecord{t_load_stage_id, t_load_job_id,
        t_load_gpu_index, StageKind::BAKE_LORA, {}, start_ms_, end_ms}, timing_checkpoint_);
    const auto measured = base.duration_ms;
    std::uint64_t total_bytes = 0;
    for (const auto& l : loras_) total_bytes += l.second;
    std::uint64_t offset = 0;
    const auto weights = total_bytes ? total_bytes : loras_.size();
    const auto reads = std::min<std::int64_t>(read_ms, measured);
    for (const auto& lora : loras_) {
        const auto weight = total_bytes ? lora.second : 1;
        const auto emit = [&](StageKind kind, std::int64_t from, std::int64_t to) {
            if (to <= from || measured <= 0) return;
            auto rec = base;
            rec.kind = kind;
            rec.model = lora.first;
            rec.share_begin = offset * measured + weight * from;
            rec.share_end = offset * measured + weight * to;
            rec.share_total = weights * measured;
            rec.duration_ms = static_cast<std::int64_t>(
                (static_cast<__uint128_t>(measured) * rec.share_end / rec.share_total) -
                (static_cast<__uint128_t>(measured) * rec.share_begin / rec.share_total));
            publish_stage_timing(rec);
        };
        emit(StageKind::LOAD_LORA, 0, reads);
        emit(StageKind::BAKE_LORA, reads, measured);
        offset += weight;
    }
  } catch (...) {
    // Timing telemetry only — never worth aborting the process for.
  }
}

ComponentLoadScope::ComponentLoadScope(StageKind kind, std::string model)
    : active_(t_load_active), kind_(kind), model_(std::move(model)), start_ms_(0) {
    if (!active_) return;
    start_ms_        = now_utc_ms();
    timing_checkpoint_ = stage_timing_checkpoint();
    excl_snap_       = t_nested_billed_ms;
    h2d_snap_        = t_h2d_bytes;
    alloc_snap_      = t_alloc_ms;
    excl_alloc_snap_ = t_nested_alloc_ms;
    excl_h2d_snap_   = t_nested_h2d;
    if (EventBus* bus = current_event_bus()) {
        bus->publish(ComponentLoadStarted{t_load_stage_id, t_load_job_id, t_load_gpu_index, kind_, t_load_attempt_id});
    }
}

ComponentLoadScope::~ComponentLoadScope() {
    // NOTHING may escape a destructor. Destructors are implicitly noexcept, so a
    // throw here calls std::terminate — with NO "terminate called after throwing
    // an instance of X" message, because the exception never becomes active. If it
    // happens while another exception is already unwinding you get bare
    // "terminate called recursively", once per thread, and an abort with no
    // diagnosable stack. That is exactly the crash signature prod has been dying
    // with (SIGABRT, nine identical lines, no exception text, useless core).
    //
    // publish() is not safe to call bare from here: it walks EventBus subscribers,
    // and those subscribers serialize JSON and push WS frames — allocation, and
    // arbitrary subscriber code. Under memory pressure that throws, and every
    // thread destroying one of these scopes terminates the process together.
    try {
        if (!active_) return;
        const std::int64_t end_ms = now_utc_ms();
        // max(0,·): now_utc_ms is system_clock — a backward wall-clock step between ctor and dtor
        // must not feed std::clamp a lo > hi below (UB), nor bill a negative duration.
        const std::int64_t dur = std::max<std::int64_t>(0, end_ms - start_ms_);
        // NESTED-WORK EXCLUSION. Anything a nested timing scope already billed on its own row
        // inside this window (a LoraBakeScope's resident bake inside LOAD_UNET, or a nested
        // ComponentLoadScope) is subtracted from BOTH this row and this scope's t_load_total_ms
        // contribution: each ms is billed exactly once, and LOAD_UNET reports only the load.
        const std::int64_t nested = std::clamp<std::int64_t>(
            t_nested_billed_ms - excl_snap_, 0, dur);
        const std::int64_t net = dur - nested;
        t_load_total_ms += net;
        // Tell any scope ENCLOSING this one to exclude this row's share too (nested's share was
        // already accrued by the nested scopes themselves, so net + nested = this whole window).
        t_nested_billed_ms += net;
        // Per-component H2D: bytes this thread moved through PinnedStagingRing::copy_h2d during
        // this scope, and the alloc-bracket overlay share, so every component's fill reports its
        // own transfer volume at fill end. The rate is EFFECTIVE (bytes over the scope's net
        // wall, which still includes the disk read / build) — a floor on the link rate, not a
        // link measurement; the pure-copy GB/s lines at the fill sites measure the link itself.
        //
        // NET OF NESTED ROWS, like the duration: a nested ComponentLoadScope already reported
        // its own alloc/h2d slice, so this row carries only its own share, and the enclosing
        // scope is told to exclude ours in turn (nested's share was already accrued by the
        // nested scopes themselves — same telescoping as t_nested_billed_ms).
        const std::int64_t nested_alloc =
            std::clamp<std::int64_t>(t_nested_alloc_ms - excl_alloc_snap_, 0,
                                     t_alloc_ms - alloc_snap_);
        const std::uint64_t nested_h2d =
            std::min<std::uint64_t>(t_nested_h2d - excl_h2d_snap_,
                                    t_h2d_bytes - h2d_snap_);
        const std::uint64_t h2d_b    = (t_h2d_bytes - h2d_snap_) - nested_h2d;
        const std::int64_t  alloc_ms = (t_alloc_ms - alloc_snap_) - nested_alloc;
        t_nested_alloc_ms += alloc_ms;
        t_nested_h2d      += h2d_b;
        // LOG IT. This scope published a StageTimingRecord to the EventBus and
        // nothing else, so component loads were invisible in the daemon log --
        // only the `stage X done in Nms` lines showed, and those cover COMPUTE.
        // A 768x768 H3 job spent ~25 s outside every logged stage with no way to
        // see where, which is exactly the load time these scopes measure (the
        // 15 GB text encoder alone reloads per job). Inside the existing try, so
        // a throwing logger is caught like everything else here.
        if (h2d_b > 0) {
            const double mib  = static_cast<double>(h2d_b) / (1024.0 * 1024.0);
            const double gbps = net > 0 ? (static_cast<double>(h2d_b) / 1e9) / (net / 1000.0) : 0.0;
            spdlog::info("[load] {} '{}' in {}ms (h2d {:.1f} MiB = {:.2f} GB/s effective, "
                         "alloc {}ms{})",
                         to_string(kind_), model_, net, mib, gbps, alloc_ms,
                         nested > 0 ? fmt::format("; {}ms nested work billed on its own rows",
                                                  nested)
                                    : std::string{});
        } else {
            spdlog::info("[load] {} '{}' in {}ms{}",
                         to_string(kind_), model_, net,
                         nested > 0 ? fmt::format(" ({}ms nested work billed on its own rows)",
                                                  nested)
                                    : std::string{});
        }
        if (current_event_bus()) {
            auto rec = exclusive_stage_timing(StageTimingRecord{t_load_stage_id, t_load_job_id,
                t_load_gpu_index, kind_, model_, start_ms_, end_ms}, timing_checkpoint_);
            rec.alloc_ms = alloc_ms;
            rec.h2d_bytes = h2d_b;
            publish_stage_timing(rec);
        }
    } catch (...) {
        // Telemetry only — losing one timing row is strictly better than aborting
        // the daemon. Deliberately silent: logging here can itself throw.
    }
}

const char* to_string(StageKind k) {
    switch (k) {
        case StageKind::LOAD_CHECKPOINT:  return "LOAD_CHECKPOINT";
        case StageKind::LOAD_UNET:        return "LOAD_UNET";
        case StageKind::LOAD_VAE:         return "LOAD_VAE";
        case StageKind::LOAD_CLIP_L:      return "LOAD_CLIP_L";
        case StageKind::LOAD_CLIP_G:      return "LOAD_CLIP_G";
        case StageKind::LOAD_LORA:        return "LOAD_LORA";
        case StageKind::LOAD_ESRGAN:      return "LOAD_ESRGAN";
        case StageKind::LOAD_DIT:         return "LOAD_DIT";
        case StageKind::LOAD_TEXT_ENCODER:return "LOAD_TEXT_ENCODER";
        case StageKind::LOAD_BGREMOVE:    return "LOAD_BGREMOVE";
        case StageKind::LOAD_CONNECTOR:   return "LOAD_CONNECTOR";
        case StageKind::BAKE_LORA:        return "BAKE_LORA";
        case StageKind::APPLY_LORA:       return "APPLY_LORA";
        case StageKind::TEXT_ENCODE:      return "TEXT_ENCODE";
        case StageKind::CONNECT:          return "CONNECT";
        case StageKind::INIT_LATENT:      return "INIT_LATENT";
        case StageKind::DENOISE_BASE:     return "DENOISE_BASE";
        case StageKind::DENOISE_HIRES:    return "DENOISE_HIRES";
        case StageKind::DIT_SAMPLE:       return "DIT_SAMPLE";
        case StageKind::VAE_ENCODE:       return "VAE_ENCODE";
        case StageKind::VAE_DECODE:       return "VAE_DECODE";
        case StageKind::VAE_DECODE_TILED: return "VAE_DECODE_TILED";
        case StageKind::ESRGAN:           return "ESRGAN";
        case StageKind::FINALIZE:         return "FINALIZE";
        case StageKind::ENHANCE_SOURCE:   return "ENHANCE_SOURCE";
        case StageKind::EVICT:            return "EVICT";
        case StageKind::XFER_OUT:         return "XFER_OUT";
        case StageKind::XFER_IN:          return "XFER_IN";
        case StageKind::UPSCALE:          return "UPSCALE";
        case StageKind::TAG:              return "TAG";
        case StageKind::BGREMOVE:         return "BGREMOVE";
        case StageKind::TRAIN_PREP:       return "TRAIN_PREP";
        case StageKind::TRAIN:            return "TRAIN";
        case StageKind::TRAIN_DECODE:     return "TRAIN_DECODE";
        case StageKind::TRAIN_SAVE:       return "TRAIN_SAVE";
        case StageKind::TRAIN_STATE:      return "TRAIN_STATE";
        case StageKind::TRAIN_EXPORT:     return "TRAIN_EXPORT";
        case StageKind::TRAIN_PREVIEW:    return "TRAIN_PREVIEW";
        case StageKind::LOAD_EMBED:       return "LOAD_EMBED";
        case StageKind::EMBED:            return "EMBED";
        case StageKind::UNKNOWN:          return "UNKNOWN";
    }
    return "UNKNOWN";
}

bool op_tag_is_sampling(std::string_view op_tag) {
    return op_tag.find("dit_sample") != std::string_view::npos
        || op_tag.find("denoise") != std::string_view::npos;
}

StageKind stage_kind_from_op_tag(std::string_view op) {
    // Training stages are train_<family>_<what>.
    if (constexpr std::string_view train{"train_"}; op.substr(0, train.size()) == train) {
        const auto ends_with = [&](std::string_view suffix) {
            return op.size() >= suffix.size() && op.substr(op.size() - suffix.size()) == suffix;
        };
        // The host-storage preparation ahead of a GPU stage (<stage op>_load).
        if (ends_with("_load"))           return StageKind::LOAD_CHECKPOINT;
        if (ends_with("_prep"))           return StageKind::TRAIN_PREP;
        if (ends_with("_segment"))        return StageKind::TRAIN;
        if (ends_with("_cache_latents") ||
            ends_with("_encode_latents")) return StageKind::VAE_ENCODE;
        if (ends_with("_cache_text") ||
            ends_with("_cache_context"))  return StageKind::TEXT_ENCODE;
        if (ends_with("_preview_decode")) return StageKind::VAE_DECODE;
        if (ends_with("_preview") ||
            ends_with("_validate"))       return StageKind::DENOISE_BASE;
        // (the LoRA written out: at the end, and after an epoch whose LoRA is kept)
        if (ends_with("_export") ||
            ends_with("_snapshot"))       return StageKind::FINALIZE;
        return StageKind::UNKNOWN;
    }
    // EVERY family prefix must be listed. A missing one is silent: the tag keeps
    // its prefix, no suffix below matches, and the stage reports UNKNOWN -- which
    // is exactly what a "where did the time go" analysis has to throw away. `h3_`
    // was absent, so every MiniMax-H3 stage logged UNKNOWN despite all of its
    // suffixes (text_encode, dit_sample, vae_decode, image_encode, encode_video)
    // already being mapped below.
    for (std::string_view p : {std::string_view{"sdxl_"}, std::string_view{"zimage_"},
                               std::string_view{"flux2_"}, std::string_view{"sd15_"},
                               std::string_view{"anima_"}, std::string_view{"wan_"},
                               std::string_view{"ltx_"},  std::string_view{"h3_"},
                               // (absent until 2026-11-26: every MOSS stage logged, and told the
                               // bot, UNKNOWN)
                               std::string_view{"moss_"}}) {
        if (op.size() >= p.size() && op.substr(0, p.size()) == p) {
            op.remove_prefix(p.size());
            break;
        }
    }
    if (op == "text_encode")             return StageKind::TEXT_ENCODE;
    // LTX embeddings-connector compute stage (text ctx -> DiT conditioning).
    if (op == "connect")                 return StageKind::CONNECT;
    if (op == "init_latent")             return StageKind::INIT_LATENT;
    if (op == "denoise_base")            return StageKind::DENOISE_BASE;
    if (op == "denoise_hires")           return StageKind::DENOISE_HIRES;
    if (op == "dit_sample")              return StageKind::DIT_SAMPLE;
    // The hires DiT denoise reports as DENOISE_HIRES so the base vs hires sampling passes are
    // distinguishable in the stage log (both run the same DiT; only the pass differs).
    if (op == "dit_sample_hires")        return StageKind::DENOISE_HIRES;
    // Every VAE-ENCODE op_tag → VAE_ENCODE. Anima names them hires_encode (VAE-encode the ESRGAN
    // output) and enhance_encode (VAE-encode the init image for the latent-enhance path); older
    // families used vae_encode / vae_encode_hires.
    if (op == "vae_encode_hires" ||
        op == "vae_encode" ||
        op == "hires_encode" ||
        op == "enhance_encode" ||
        // (an inpaint's source and mask into latents: MOSS and Anima)
        op == "inpaint_encode" ||
        // (a MOSS reference picture into its clean latent: ref_encode0..3)
        op.starts_with("ref_encode") ||
        // Wan I2V: the reference image → the clean conditioning latent frame.
        op == "image_encode")            return StageKind::VAE_ENCODE;
    // Wan's NVENC stage IS its finalize (it publishes the job result), and
    // StageKind must stay in lockstep with the bot's queue_stages ENUM — so it
    // reports FINALIZE rather than minting a kind the DB would reject.
    if (op == "encode_video")            return StageKind::FINALIZE;
    // All VAE-decode op_tags map to VAE_DECODE; the decode reports VAE_DECODE_TILED at runtime via
    // set_stage_kind() when it actually tiled (VRAM-driven, not a base-vs-hires property).
    if (op == "vae_decode_final_hires" ||
        op == "vae_decode_final" ||
        // H3 decodes two streams from one job: the video VAE and, separately,
        // the audio VAE. Both are VAE decodes, and VAE_DECODE is already in the
        // bot's queue_stages ENUM -- minting an AUDIO_DECODE kind here would
        // make the DB reject the row, which is the same lockstep constraint that
        // makes Wan's NVENC stage report FINALIZE.
        op == "audio_decode" ||
        op == "vae_decode")              return StageKind::VAE_DECODE;
    // Pipeline-prepare (resolve + materialise the checkpoint bag) and the LoRA
    // bake. BOTH were unmapped, so every SDXL job emitted an UNKNOWN
    // queue_stages row for its heaviest cold step — and UNKNOWN is precisely
    // what a "LOAD_* share of stage-seconds" analysis has to discard, which is
    // this plan's primary metric. The kinds already existed; only the two
    // strings were missing.
    if (op == "load")                    return StageKind::LOAD_CHECKPOINT;
    // gpu_bake: the SDXL GPU LoRA bake stage. Its per-LoRA LOAD_LORA/BAKE_LORA
    // rows carry the bake time; this row holds only the remainder.
    if (op == "bake" || op == "gpu_bake") return StageKind::BAKE_LORA;
    if (op == "esrgan")                  return StageKind::ESRGAN;
    if (op == "finalize")                return StageKind::FINALIZE;
    if (op == "enhance_source")          return StageKind::ENHANCE_SOURCE;
    // Latent-space hires upscale (the ESRGAN alternative: bilinear-upscale the base latent + renoise).
    if (op == "hires_latent")            return StageKind::UPSCALE;
    if (op == "upscale")                 return StageKind::UPSCALE;
    if (op == "tag")                     return StageKind::TAG;
    if (op == "bgremove")                return StageKind::BGREMOVE;
    if (op == "embed_load")              return StageKind::LOAD_EMBED;
    if (op == "embed")                   return StageKind::EMBED;
    // The host-storage preparation ahead of a GPU stage (<stage op>_load:
    // GenerateStageStoragePrep, and the tag, bgremove and upscale preps). It
    // reads what the stage needs into host memory on the CPU lane. Unmapped, it
    // was the largest group of UNKNOWN rows there is: 1,452 of the CPU lane's
    // 1,558 rows in the test bot's last 140 jobs (2026-11-26), 148 s of work
    // with no name. Last, so that a named load above keeps its own kind.
    // (the two preparations whose model has a load kind of its own)
    if (op == "bgremove_load")           return StageKind::LOAD_BGREMOVE;
    if (op == "upscale_load")            return StageKind::LOAD_ESRGAN;
    if (constexpr std::string_view load{"_load"};
        op.size() > load.size() && op.substr(op.size() - load.size()) == load)
        return StageKind::LOAD_CHECKPOINT;
    return StageKind::UNKNOWN;
}

namespace {
// A slot's tensor is about to be freed on the calling thread, which may never
// have entered CUDA: a cancel arrives on a websocket thread, and freeing a
// card's tensor there made the driver log "No CUDA context is current to the
// calling thread" at error level (glucose 2026-12-08 15:05, a job cancelled
// mid-sample). The thread joins the tensor's card first (attach_cuda_thread).
void attach_releasing_thread(const torch::Tensor& tensor) noexcept {
    try {
        if (tensor.defined() && tensor.is_cuda()) attach_cuda_thread(tensor.device().index());
    } catch (...) {
        // (the release goes on as it did before)
    }
}

// EVERY ready_event DROP GOES THROUGH HERE (round-6 audit). Slot::ready_event
// is a shared_ptr<void> whose deleter runs ~c10::cuda::CUDAEvent, which is
// noexcept and opens a CUDAGuard (a C10_CUDA_CHECKed cudaSetDevice) before
// cudaEventDestroy. On a sticky context that guard throws inside a noexcept
// destructor = std::terminate — and the ordinary failure path of the very
// job that died (runner catch -> on_stage_failed -> clear_stages, or a bot
// cancel) erases the dead card's slots, events included, BEFORE the card is
// marked offline. The guard file's parker (park_cuda_event) probes the
// event and quarantines it when its device is poisoned; a healthy event is
// left in the handle and dies here normally. Null-safe; never throws.
void drop_event(std::shared_ptr<void>& ev) noexcept {
    if (!ev) return;
    auto typed = std::static_pointer_cast<c10::cuda::CUDAEvent>(std::move(ev));
    ev.reset();
    park_cuda_event(std::move(typed));   // parked: moved out; healthy: dies now
}
}  // namespace

void StageBus::declare(const std::string& stage_id, int slot,
                       int consumer_count) {
    if (consumer_count < 0) throw std::invalid_argument("negative stage output consumer count");
    std::unique_lock lock(mu_);
    auto [it, inserted] = slots_.try_emplace({stage_id, slot});
    if (!inserted) throw std::logic_error("stage output declared more than once: " + stage_id);
    it->second.refcount = consumer_count;
}

void StageBus::publish(const std::string& stage_id, int slot,
                       torch::Tensor tensor, torch::Device device) {
    if (tensor.defined() && tensor.device() != device)
        throw std::invalid_argument("stage output device does not match its tensor");
    std::shared_ptr<void> ready;
    struct ReadyDrop {
        std::shared_ptr<void>& event;
        ~ReadyDrop() { drop_event(event); }
    } ready_drop{ready};
    // Build the dependency before making publication observable. No CUDA call
    // or resource destructor runs while the bus mutex is held.
    if (tensor.defined() && (tensor.is_cuda() || t_load_gpu_index >= 0)) {
        auto event = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
        ready = event;
        const auto stream = tensor.is_cuda()
            ? c10::cuda::getCurrentCUDAStream(tensor.device().index())
            : c10::cuda::getCurrentCUDAStream();
        event->record(stream);
    }
    fingerprint_stage_output(stage_id, slot, tensor);
    plan::check_forecast(stage_id, slot, tensor);   // (the running plan's own claim of this output; never the job's)
    torch::Tensor retired;
    bool retained = false;
    {
        std::unique_lock lock(mu_);
        const auto it = slots_.find({stage_id, slot});
        if (it == slots_.end()) return; // terminal attempt cannot resurrect its outputs
        auto& output = it->second;
        retired = std::move(output.tensor);
        if (output.refcount > 0) {
            output.tensor = tensor;
            retained = true;
        }
        output.device = device;
        output.ready_event.swap(ready);
        ++output.generation;
        output.published = true;
    }
    // A published tensor is expected to survive its producer. Mark its actual
    // storage (also for views), while the local handle still protects it. This changes
    // reporting only: DataPtr ownership and stream fences still control release.
    if (retained && tensor.defined() && tensor.is_cuda() && tensor.numel()) {
        if (auto* arena = fb::FbCudaAllocator::instance().arena(tensor.device().index()))
            arena->publish_stage_output(
                reinterpret_cast<std::uintptr_t>(tensor.storage().data_ptr().get()));
    }
}

torch::Tensor StageBus::take(const std::string& stage_id, int slot,
                             torch::Device want_device) {
    torch::Tensor source;
    std::shared_ptr<void> ready;
    struct ReadyDrop {
        std::shared_ptr<void>& event;
        ~ReadyDrop() { drop_event(event); }
    } ready_drop{ready};
    std::uint64_t generation = 0;
    {
        std::unique_lock lock(mu_);
        const auto it = slots_.find({stage_id, slot});
        if (it == slots_.end())
            throw std::runtime_error("stage input was removed with its attempt: " + stage_id);
        auto& input = it->second;
        if (!input.published)
            throw std::logic_error("stage dispatched before its input was published: " + stage_id);
        if (input.refcount <= 0)
            throw std::logic_error("stage input consumed beyond its declared count: " + stage_id);
        source = input.tensor;
        ready = input.ready_event;
        generation = input.generation;
        --input.refcount;
    }

    // These strong owners survive cancellation, slot removal and all copy/error
    // paths. Restoration is restricted to the exact publication consumed above.
    torch::Tensor result;
    const auto transfer_start = std::chrono::steady_clock::now();
    try {
        // CPU preparation runs on an ordinary host pool whose threads may not
        // have entered CUDA yet. CUDAGuard first queries the current runtime
        // device, which is invalid until such a thread owns a primary context.
        // Attach the first device this transfer will touch; existing CUDA
        // threads keep normal guard restoration semantics.
        attach_cuda_thread(source.defined() && source.is_cuda()
            ? source.device().index()
            : (want_device.is_cuda() ? want_device.index() : -1));
        if (ready && source.defined()) {
            auto& event = *static_cast<c10::cuda::CUDAEvent*>(ready.get());
            if (!source.is_cuda()) {
                event.synchronize();
            } else {
                c10::cuda::CUDAGuard guard(source.device());
                event.block(c10::cuda::getCurrentCUDAStream(source.device().index()));
            }
            if (want_device.is_cuda() && source.device() != want_device) {
                c10::cuda::CUDAGuard guard(want_device);
                event.block(c10::cuda::getCurrentCUDAStream(want_device.index()));
            }
        }
        result = copy_stage_tensor(source, want_device);
        if (result.defined() && result.is_cuda()) {
            c10::cuda::CUDAGuard guard(result.device());
            result.record_stream(c10::cuda::getCurrentCUDAStream(result.device().index()));
        }
    } catch (...) {
        std::unique_lock lock(mu_);
        const auto it = slots_.find({stage_id, slot});
        if (it != slots_.end() && it->second.generation == generation) {
            auto& input = it->second;
            ++input.refcount;
            if (!input.tensor.defined()) input.tensor = source;
            if (!input.ready_event) input.ready_event = ready;
        }
        throw;
    }

    torch::Tensor retired;
    std::shared_ptr<void> retired_event;
    ReadyDrop retired_drop{retired_event};
    {
        std::unique_lock lock(mu_);
        const auto it = slots_.find({stage_id, slot});
        if (it != slots_.end() && it->second.generation == generation &&
            it->second.refcount == 0) {
            retired = std::move(it->second.tensor);
            retired_event = std::move(it->second.ready_event);
        }
    }
    if (source.defined() && source.device() != want_device) {
        const auto bytes = static_cast<std::size_t>(source.nbytes());
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - transfer_start).count();
        t_transfer_total_ms += elapsed;
        // Observation cannot turn a successfully consumed input into a failed
        // take: the retry cache is installed by the caller after this returns.
        try {
            const auto src = source.is_cuda() ? source.device().index() : -1;
            const auto dst = want_device.is_cuda() ? want_device.index() : -1;
            spdlog::debug("[stage-xfer] {} slot={} cuda:{} -> cuda:{} {:.2f} MiB in {:.1f} ms",
                          stage_id, slot, src, dst, bytes / (1024.0 * 1024.0), elapsed);
            if (auto* bus = current_event_bus())
                bus->publish(TransferDone{t_load_stage_id, stage_id, src, dst, bytes});
        } catch (...) {}
    }
    return result;
}

bool StageBus::published(const std::string& stage_id, int slot) const {
    std::shared_lock lock(mu_);
    const auto it = slots_.find({stage_id, slot});
    return it != slots_.end() && it->second.published;
}

std::vector<torch::Tensor> StageBus::retained_inputs(const std::vector<OutputRef>& refs) const {
    std::vector<torch::Tensor> result(refs.size());
    std::shared_lock lock(mu_);
    for (std::size_t index = 0; index < refs.size(); ++index) {
        const auto& ref = refs[index];
        const auto it = slots_.find({ref.producer_stage_id, ref.slot});
        if (it != slots_.end() && it->second.published && it->second.refcount > 0)
            result[index] = it->second.tensor;
    }
    return result;
}

void StageBus::clear() {
    decltype(slots_) retired;
    {
        std::unique_lock lock(mu_);
        slots_.swap(retired);
    }
    for (auto& [key, slot] : retired) {
        attach_releasing_thread(slot.tensor);
        drop_event(slot.ready_event);
    }
}

void StageBus::clear_stages(const std::vector<std::string>& stage_ids) {
    if (stage_ids.empty()) return;
    const std::unordered_set<std::string> ids(stage_ids.begin(), stage_ids.end());
    // Extract preallocated map nodes. CUDA tensor/event destruction is outside
    // the bus lock even when terminal cancellation arrives during another copy.
    std::vector<decltype(slots_)::node_type> retired;
    {
        std::unique_lock lock(mu_);
        retired.reserve(slots_.size());
        for (auto it = slots_.begin(); it != slots_.end();) {
            if (ids.contains(it->first.first)) retired.push_back(slots_.extract(it++));
            else ++it;
        }
    }
    for (auto& node : retired) {
        attach_releasing_thread(node.mapped().tensor);
        drop_event(node.mapped().ready_event);
    }
}

}  // namespace foxburrow
