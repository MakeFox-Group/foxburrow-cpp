#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/stage.hpp"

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
thread_local std::uint64_t t_load_attempt_id = 0;
thread_local std::string  t_load_stage_id;
thread_local int          t_load_gpu_index = -1;
thread_local bool         t_load_active    = false;
thread_local std::int64_t t_load_total_ms  = 0;   // load ms charged to the active stage (pure-compute)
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

void set_stage_load_context(const std::string& job_id, const std::string& stage_id, int gpu_index, std::uint64_t attempt_id) {
    t_load_attempt_id = attempt_id;
    t_load_job_id    = job_id;
    t_load_stage_id  = stage_id;
    t_load_gpu_index = gpu_index;
    t_load_active    = true;
    t_load_total_ms  = 0;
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

std::uint64_t stage_load_attempt_id() {
    return t_load_active ? t_load_attempt_id : 0;
}

void clear_stage_load_context() {
    t_load_attempt_id = 0;
    t_load_active = false;
    t_load_job_id.clear();
    t_load_stage_id.clear();
    t_load_gpu_index = -1;
    t_load_total_ms  = 0;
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
std::int64_t stage_vram_wait_ms()   { return t_vram_wait_ms; }
void add_stage_vram_wait_ms(std::int64_t ms) { if (t_load_active && ms > 0) t_vram_wait_ms += ms; }
std::int64_t stage_alloc_ms() { return t_alloc_ms; }
void add_stage_alloc_ms(std::int64_t ms) { if (t_load_active && ms > 0) t_alloc_ms += ms; }

void publish_stage_timing(const std::string& stage_id, const std::string& job_id, int gpu_index,
                          StageKind kind, const std::string& model,
                          std::int64_t started_at_ms, std::int64_t ended_at_ms) {
    if (EventBus* bus = current_event_bus()) {
        bus->publish(StageTimingRecord{stage_id, job_id, gpu_index, kind, model,
                                       started_at_ms, ended_at_ms});
    }
}

void publish_stage_timing(const StageTimingRecord& rec) {
    if (EventBus* bus = current_event_bus()) bus->publish(rec);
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
    const std::int64_t merge_ms = (total > read_ms) ? (total - read_ms) : 0;
    EventBus* bus = current_event_bus();
    if (!bus || loras_.empty()) return;

    // ONE LOAD_LORA + BAKE_LORA row PER LoRA (model = a single short name) so the bot's
    // queue_stages.model varchar(128) can never overflow on a big stack. The bake isn't literally
    // per-LoRA — the delta READ is the up-front sequential prefetch and the MERGE is a single fused
    // per-component pass over the whole stack — so we attribute both totals across LoRAs by each one's
    // delta-byte share: the summed durations are EXACT, the per-LoRA split is proportional (a fair proxy,
    // since read and merge both scale with delta size). Each LoRA's [read | merge] block is laid out
    // sequentially across [start, now] so the synthesised rows never overlap.
    std::size_t total_bytes = 0;
    for (const auto& l : loras_) total_bytes += l.second;
    std::int64_t cursor = start_ms_, read_acc = 0, merge_acc = 0;
    for (std::size_t i = 0; i < loras_.size(); ++i) {
        const bool last = (i + 1 == loras_.size());
        const double share = total_bytes ? static_cast<double>(loras_[i].second) / total_bytes
                                          : 1.0 / static_cast<double>(loras_.size());
        // The last LoRA absorbs the rounding remainder so the per-LoRA durations sum to the exact totals.
        const std::int64_t r = last ? (read_ms  - read_acc)
                                    : static_cast<std::int64_t>(read_ms  * share + 0.5);
        const std::int64_t m = last ? (merge_ms - merge_acc)
                                    : static_cast<std::int64_t>(merge_ms * share + 0.5);
        read_acc += r; merge_acc += m;
        const std::int64_t ld_start = cursor;
        const std::int64_t bk_start = ld_start + r;
        cursor = bk_start + m;
        if (r > 0)
            bus->publish(StageTimingRecord{t_load_stage_id, t_load_job_id, t_load_gpu_index,
                         StageKind::LOAD_LORA, loras_[i].first, ld_start, bk_start});
        if (m > 0)
            bus->publish(StageTimingRecord{t_load_stage_id, t_load_job_id, t_load_gpu_index,
                         StageKind::BAKE_LORA, loras_[i].first, bk_start, cursor});
    }
  } catch (...) {
    // Timing telemetry only — never worth aborting the process for.
  }
}

ComponentLoadScope::ComponentLoadScope(StageKind kind, std::string model)
    : active_(t_load_active), kind_(kind), model_(std::move(model)), start_ms_(0) {
    if (!active_) return;
    start_ms_        = now_utc_ms();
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
        if (EventBus* bus = current_event_bus()) {
            // With nested work excluded, the row's window is SYNTHESISED: real start, end at
            // start+net, so the row's duration is the billed (load-only) figure — the same
            // duration-over-placement trade emit_lora_apply_timing and the per-LoRA bake rows
            // already make, because the wire has no separate duration field to carry net in.
            // Known cost: the energy join (energy_uj_between over [started, ended]) is then
            // approximate for a load row with a nested bake — the window can overlap the bake
            // rows by up to the post-bake tail and misses the same amount at its real end.
            // Durations, the billed figures, stay exact.
            StageTimingRecord rec{t_load_stage_id, t_load_job_id, t_load_gpu_index,
                                  kind_, model_, start_ms_, start_ms_ + net};
            // wall_started_at_ms deliberately left unset: a load row's started_at_ms IS
            // its real wall start (nesting only shortens the synthesised end), and the
            // wire gate omits the field whenever it equals started_at_ms anyway.
            rec.alloc_ms  = alloc_ms;             // this load's slice of the allocator overlay
            rec.h2d_bytes = h2d_b;                // bytes this load moved host->device
            bus->publish(rec);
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
        case StageKind::LOAD_VLM:         return "LOAD_VLM";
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
        case StageKind::CAPTION:          return "CAPTION";
        case StageKind::BGREMOVE:         return "BGREMOVE";
        case StageKind::VLM:              return "VLM";
        case StageKind::UNKNOWN:          return "UNKNOWN";
    }
    return "UNKNOWN";
}

StageKind stage_kind_from_op_tag(std::string_view op) {
    // EVERY family prefix must be listed. A missing one is silent: the tag keeps
    // its prefix, no suffix below matches, and the stage reports UNKNOWN -- which
    // is exactly what a "where did the time go" analysis has to throw away. `h3_`
    // was absent, so every MiniMax-H3 stage logged UNKNOWN despite all of its
    // suffixes (text_encode, dit_sample, vae_decode, image_encode, encode_video)
    // already being mapped below.
    for (std::string_view p : {std::string_view{"sdxl_"}, std::string_view{"zimage_"},
                               std::string_view{"flux2_"}, std::string_view{"sd15_"},
                               std::string_view{"anima_"}, std::string_view{"wan_"},
                               std::string_view{"ltx_"},  std::string_view{"h3_"}}) {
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
    if (op == "bake")                    return StageKind::BAKE_LORA;
    if (op == "esrgan")                  return StageKind::ESRGAN;
    if (op == "finalize")                return StageKind::FINALIZE;
    if (op == "enhance_source")          return StageKind::ENHANCE_SOURCE;
    // Latent-space hires upscale (the ESRGAN alternative: bilinear-upscale the base latent + renoise).
    if (op == "hires_latent")            return StageKind::UPSCALE;
    if (op == "upscale")                 return StageKind::UPSCALE;
    if (op == "tag")                     return StageKind::TAG;
    if (op == "caption")                 return StageKind::CAPTION;
    if (op == "bgremove")                return StageKind::BGREMOVE;
    if (op == "vlm")                     return StageKind::VLM;
    return StageKind::UNKNOWN;
}

namespace {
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
                       int consumer_count)
{
    std::unique_lock lk(mu_);
    auto& s = slots_[{stage_id, slot}];
    s.refcount = consumer_count;
    s.published = false;
}

void StageBus::publish(const std::string& stage_id, int slot,
                       torch::Tensor tensor, torch::Device device)
{
    {
        std::unique_lock lk(mu_);
        auto it = slots_.find({stage_id, slot});
        if (it == slots_.end()) {
            // Slot was reaped (the job went terminal >= ttl ago and a
            // cascade-failed sibling stage is only now finishing) or was
            // never declared. Do NOT operator[]-resurrect an orphan Slot the
            // reaper can never revisit — admit_stage_dag always declare()s
            // every output before a stage can run, so a missing slot means
            // the whole job is gone and there is no consumer to satisfy.
            return;   // tensor frees on scope exit
        }
        auto& s = it->second;
        s.tensor = std::move(tensor);
        s.device = device;
        s.published = true;
        // A re-publish overwrites the previous fence: park it first (a
        // poisoned device's event must be quarantined, never destroyed —
        // see drop_event).
        drop_event(s.ready_event);
        // Fence the producing stream. Recorded HERE, on the publishing thread,
        // which is inside GpuRunner's CUDAStreamGuard — so this captures exactly
        // the stream the producer's kernels were enqueued on. A consumer running
        // on a different lane's stream (or on the default stream, which is what
        // ATen's cross-device copy uses for the source) blocks on this in take()
        // rather than racing kernels that are still in flight.
        //
        // Recording an event is an async enqueue, so holding the slot lock
        // across it costs nothing. Skipped for CPU slots (host-parked latents
        // from the limbo path) — there is no stream to fence.
        if (s.tensor.defined() && s.tensor.device().is_cuda()) {
            auto ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
            ev->record(c10::cuda::getCurrentCUDAStream(s.tensor.device().index()));
            s.ready_event = std::move(ev);
        } else if (s.tensor.defined() && at::cuda::is_available()) {
            // HOST-RESIDENT PUBLISH. "There is no stream to fence" was wrong:
            // the bytes may still be in flight from an async D2H the producer
            // enqueued on ITS lane stream (the hires x_hr park). The producing
            // stream is exactly this thread's current stream -- record there so
            // take() can host-wait before touching the bytes. Observed in prod
            // 2026-08-15: same-card NaN denoise (x_final all-NaN on cuda:2)
            // fed by an x_hr parked to CPU while its writes were unfenced.
            auto ev = std::make_shared<c10::cuda::CUDAEvent>(cudaEventDisableTiming);
            ev->record(at::cuda::getCurrentCUDAStream());
            s.ready_event = std::move(ev);
        } else {
            s.ready_event.reset();
        }
        if (s.refcount == 0) s.tensor.reset();
    }
    cv_.notify_all();
}

torch::Tensor StageBus::take(const std::string& stage_id, int slot,
                             torch::Device want_device)
{
    std::unique_lock lk(mu_);
    // Wake on EITHER the producer publishing OR the slot being removed
    // (clear()/clear_stages() now notify_all). A removed slot means the owning
    // job was reaped/force-failed by the stall watchdog while this consumer
    // waited — abort instead of blocking forever. The wait_for deadline is a
    // final backstop for the pathological "never published, never cleared"
    // case so one wedged cross-GPU handoff can't park a GPU runner thread for
    // the life of the process.
    constexpr auto kTakeBackstop = std::chrono::minutes(10);
    cv_.wait_for(lk, kTakeBackstop, [&]{
        auto it = slots_.find({stage_id, slot});
        return it == slots_.end() || it->second.published;
    });
    auto it = slots_.find({stage_id, slot});
    if (it == slots_.end()) {
        // Reaped out from under us — the owning job went terminal. Throwing
        // routes through the GpuRunner catch → on_stage_failed (idempotent if
        // the watchdog already failed the job) and frees this runner thread.
        throw std::runtime_error(
            "StageBus::take: slot " + stage_id + " reaped (job aborted)");
    }
    if (!it->second.published) {
        throw std::runtime_error(
            "StageBus::take: slot " + stage_id +
            " timed out waiting for producer");
    }
    Slot& s = it->second;
    torch::Tensor t;
    const bool last = (s.refcount <= 1);
    if (last) {
        t = std::move(s.tensor);
    } else {
        t = s.tensor;
    }
    if (s.refcount > 0) --s.refcount;
    // Snapshot the producer fence BEFORE the slot is dropped: on the last take
    // the tensor moved out above, and clearing the slot would take the event
    // with it. The event outlives the slot through this shared_ptr.
    auto ready = s.ready_event;
    // `ready` can be the LAST owner of the event (last take: the slot's copy
    // is dropped just below), and it is destroyed on EVERY exit of this
    // function — including an unwind through one of the fences/copies
    // below on a sticky context. Route that destruction through drop_event
    // so a poisoned device's event is parked, not destroyed (round-6).
    struct ReadyDrop {
        std::shared_ptr<void>& ev;
        ~ReadyDrop() { drop_event(ev); }
    } ready_drop{ready};
    // Plain reset: `ready` above owns a reference and is routed through
    // drop_event by ReadyDrop, so parking here too would quarantine the
    // same poisoned event twice.
    if (s.refcount == 0) { s.tensor.reset(); s.ready_event.reset(); }

    // HOST-RESIDENT TENSOR: the consumer reads these bytes with host code (or
    // H2Ds them immediately), so a stream-level block() cannot order the read.
    // Wait on the producer's event on the HOST. Nearly always already
    // complete; the wait is the correctness, not the cost.
    // RESTORE-ON-THROW, like the cross-device branch: the slot is already
    // consumed above and take_or_cached caches only what this returns, so a
    // C10_CUDA_CHECK throw here (sticky context) lost the only copy.
    auto restore_slot = [&]() {   // lk is HELD at both sites that call this (only the cross-device branch drops it)
        auto it_r = slots_.find({stage_id, slot});
        if (it_r != slots_.end()) {
            if (!it_r->second.tensor.defined()) it_r->second.tensor = t;
            if (!it_r->second.ready_event) it_r->second.ready_event = ready;
            ++it_r->second.refcount;
        }
    };
    if (ready && t.defined() && !t.device().is_cuda()) {
        try {
            static_cast<c10::cuda::CUDAEvent*>(ready.get())->synchronize();
        } catch (...) { restore_slot(); throw; }
    }

    // SAME-DEVICE, CROSS-LANE FENCE.
    //
    // publish() records ready_event precisely so "a consumer running on a
    // different lane's stream blocks on this in take()". It never did: the only
    // block() lived inside the `t.device() != want_device` branch below, so it
    // fired for card-to-card handoffs and was skipped entirely for the far more
    // common case — two lanes of ONE card, where producer and consumer devices
    // are equal and the branch is not taken.
    //
    // With parallel_stages=1 that was harmless: one lane means producer and
    // consumer share a stream and FIFO ordering fences them implicitly. GPU-split
    // broke it. Lanes draw distinct NON-BLOCKING pool streams (lane.cpp) and
    // every stage runs under CUDAStreamGuard on its lane's stream
    // (gpu_runner.cpp), so a consumer enqueued against a tensor whose producing
    // kernels were still in flight — reading it half-written.
    //
    // Observed on job 30925710: lane 0 produced image_encode/guide
    // (ptr=0x7f35a41b0000) and lane 1's dit_sample consumed that exact buffer,
    // with both denoises degraded (std 0.74 and 0.66 against a ~1.05 median).
    // The fingerprints looked clean because reading them calls .item(), which
    // synchronises — the probe hid the very race it was measuring.
    //
    // This is a STREAM wait, not a host sync: it orders the consumer's kernels
    // behind the producer's for this one tensor and blocks no thread, so lanes
    // keep running concurrently.
    if (ready && t.defined() && t.device().is_cuda() && t.device() == want_device) {
        // RESTORE-ON-THROW here too (round-6): the slot is already consumed
        // and a sticky context throws from the guard or the block().
        try {
            c10::cuda::CUDAGuard g(t.device());
            static_cast<c10::cuda::CUDAEvent*>(ready.get())
                ->block(c10::cuda::getCurrentCUDAStream(t.device().index()));
        } catch (...) { restore_slot(); throw; }
    }

    if (t.defined() && t.device() != want_device) {
        const torch::Device source_device = t.device();
        const std::size_t bytes = static_cast<std::size_t>(t.nbytes());
        lk.unlock();
        // Cross-GPU source ordering. ATen's cross-device copy
        // (copy_device_to_device, aten/src/ATen/native/cuda/Copy.cu) issues the
        // D2D memcpy on `getCurrentCUDAStream(src_device)` — evaluated in THIS
        // (consumer) thread, so it is src's DEFAULT stream. The old comment here
        // argued that was "the SAME current stream the producer's kernels ran
        // on" because "no stage compute is wrapped in a CUDAStreamGuard". That
        // premise died with GPU-split: GpuRunner wraps every stage.run() in a
        // CUDAStreamGuard on the LANE's stream, and split lanes draw distinct
        // NON-BLOCKING pool streams, which have no implicit ordering with the
        // default stream or with each other. So FIFO ordering does not fence
        // anything here, and the copy could read a latent whose producing
        // kernels are still in flight.
        //
        // Fence explicitly instead: make the stream ATen will use wait on the
        // producer's recorded event. Still no full-device synchronize — that
        // would drain every stream on the source GPU, including unrelated jobs'
        // stages, and it is not what makes this correct.
        // Both block() calls sit INSIDE the restore-on-throw try below
        // (round-6): a sticky context throws from the guard/block just as
        // it does from the copy, and the slot must be restored either way.
        //
        // ...AND the DESTINATION stream. Which stream ATen enqueues the actual
        // copy on depends on the path it picks (peer DMA, staged-through-host),
        // and a peer copy issued on the DESTINATION's stream reads the source
        // buffer directly -- ordered by NOTHING above, because the block() up
        // there fences only the source's stream. Measured on the 9-GPU prod
        // box at cutover (2026-08-15): four `NaN decode output` failures in
        // 10 minutes, every one a cross-card hires hop whose PRODUCER card was
        // still deep in denoise work (gpu-1 -> gpu-5/8), and the same job clean
        // when denoise+decode landed on one card. Fencing both streams on the
        // producer's ready event makes the handoff correct whichever stream
        // carries the copy; both waits are async enqueues, no host stall.
        const auto xfer_t0 = std::chrono::steady_clock::now();
        // RESTORE THE SLOT IF THE COPY THROWS.
        //
        // The slot was already consumed above — refcount decremented, and on the
        // last take the tensor MOVED out — before this cross-device copy. A
        // throw here (an OOM on the destination card is the realistic one) then
        // destroyed the only remaining reference: the stage fails, the runner's
        // OOM path retries via take_or_cached, and the re-take returns an
        // UNDEFINED tensor for a slot the bus still believes was delivered.
        //
        // `t` still holds the SOURCE tensor if `to()` throws (the assignment
        // never happens), so putting it back is exact.
        try {
            // Source-stream fence (see the comment above the try).
            if (ready && source_device.is_cuda()) {
                c10::cuda::CUDAGuard sg(source_device);
                static_cast<c10::cuda::CUDAEvent*>(ready.get())
                    ->block(c10::cuda::getCurrentCUDAStream(source_device.index()));
            }
            // Destination-stream fence (ditto).
            if (ready && want_device.is_cuda()) {
                c10::cuda::CUDAGuard dg(want_device);
                static_cast<c10::cuda::CUDAEvent*>(ready.get())
                    ->block(c10::cuda::getCurrentCUDAStream(want_device.index()));
            }
            // GPU->GPU GOES THROUGH THE HOST. ATen's cross-device copy
            // (copy_device_to_device) issues a direct device-to-device
            // memcpy, which requires peer access between the two cards.
            // Our VMM arena maps every granule with an access descriptor
            // for the OWNING device only (vmm_space.cpp, CUmemAccessDesc
            // acc.location = prop.location), so a peer read of arena
            // memory fails with cudaErrorInvalidValue — and on the 9-card
            // prod box P2P is unavailable between EVERY pair anyway
            // (nvidia-smi topo -p2p r: all NS/CNS/TNS), so there is no
            // peer path to grant. Measured 2026-08-28: 257 'CUDA error:
            // invalid argument' failures in one maltose boot, every one a
            // cross-card stage handoff (anima_dit_sample on cuda:3 ->
            // anima_vae_decode on cuda:0).
            //
            // Staging through pinned-free host memory costs one D2H + one
            // H2D on a path that only fires when the scheduler moved the
            // job to another card — the same round trip evacuate_to_host
            // already pays deliberately for host limbo.
            if (t.device().is_cuda() && want_device.is_cuda()) {
                // PINNED staging buffer, not pageable. The clip tensors that
                // cross cards are 1.6-2.8 GiB (h3/ltx fp32 RGB); a pageable
                // round trip runs far under the 13.87 GB/s this fleet
                // actually achieves on pinned transfers, and the D2H is
                // synchronous, so the destination lane's runner thread eats
                // the whole difference. empty_strided_cpu with a pinned
                // allocator gives us one throwaway page-locked buffer for
                // the hop; it frees with the temporary.
                auto host = at::empty_strided(
                    t.sizes(), t.strides(),
                    t.options().device(torch::kCPU).pinned_memory(true));
                host.copy_(t, /*non_blocking=*/false);
                // BLOCKING H2D ON PURPOSE (round-6 audit, same class as the
                // CPU-destination branch below): a non_blocking copy records
                // the destination stream on the pinned block, and the block's
                // deleter (CachingHostAllocatorImpl::free) then records a
                // CUDA event — a checked call inside a noexcept deleter, so a
                // peer-lane sticky fault landing between the memcpy and the
                // free is a terminate. Blocking records nothing on the block
                // and the destination sync below already made this path
                // synchronous, so nothing is lost.
                t = host.to(want_device, /*non_blocking=*/false);
            } else {
                // A CPU DESTINATION IS COPIED BLOCKING ON PURPOSE. ATen
                // allocates the destination of a non_blocking accelerator->
                // CPU copy in PINNED memory and records the source stream on
                // the host block; that block's deleter
                // (at::CachingHostAllocatorImpl::free) records a CUDA event
                // on a sticky context = throw inside ~TensorImpl = process
                // terminate (glucose 2026-09-03 00:34:03, crash-log block
                // :27724: Stage::clear_input_cache <- WorkQueue::cancel <-
                // GpuOffline). Blocking gives a pageable destination with a
                // plain free() deleter and no event; the source-stream
                // synchronize below already made this path synchronous, so
                // nothing is lost. This was the only route by which a
                // pinned tensor entered a stage's input cache (round-9
                // audit, R9-2).
                t = t.to(want_device, /*non_blocking=*/!want_device.is_cpu());
            }
            if (want_device.is_cuda()) {
                c10::cuda::CUDAGuard g(want_device);
                at::cuda::getCurrentCUDAStream(want_device.index()).synchronize();
            }
            // Drain the SOURCE side too: if the copy (or its staging D2H leg)
            // rode the source's stream, returning after only the destination
            // sync would let the caller free/reuse the source buffer while the
            // DMA still reads it. One extra host wait on an already-synchronous
            // path; correctness over microseconds.
            if (source_device.is_cuda()) {
                c10::cuda::CUDAGuard g2(source_device);
                at::cuda::getCurrentCUDAStream(source_device.index()).synchronize();
            }
        } catch (...) {
            lk.lock();
            auto it_r = slots_.find({stage_id, slot});
            if (it_r != slots_.end()) {
                if (!it_r->second.tensor.defined()) it_r->second.tensor = t;
                // Restore the producer fence with the tensor: the last take
                // cleared it from the slot above, and a retried take() with a
                // null ready_event skips every stream/device fence -- the
                // unfenced cross-device read this file's history documents.
                if (!it_r->second.ready_event) it_r->second.ready_event = ready;
                ++it_r->second.refcount;
            }
            throw;
        }
        const double xfer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - xfer_t0).count();

        // Every card-to-card latent move through the BUS, one line. There is a
        // second, retry-only device-change point: Stage::take_or_cached
        // (stage_dag.cpp) re-migrates a cached input when an unrecoverable OOM
        // re-pools the stage and the scheduler re-places it on another GPU. That
        // path emits neither this line nor TransferDone, so "no [stage-xfer]
        // lines" means a job stayed on one GPU only in the absence of an OOM
        // retry. Rate is the honest figure to watch: the copy is
        // small, but this branch also carries a FULL-device synchronize on the
        // destination, so the cost is per-handoff rather than per-byte.
        const int src_idx = source_device.is_cuda() ? source_device.index() : -1;
        const int dst_idx = want_device.is_cuda()   ? want_device.index()   : -1;

        // Measured in prod over 895 handoffs: avg 0.0 ms, max 5 ms. The copy is
        // small enough that the cost is noise, so this is debug-level rather than
        // info — and the paired XFER_OUT/XFER_IN queue_stages rows it used to
        // publish were dropped as not worth the row volume. The StageKind enum
        // values are deliberately retained (here and in the DB ENUM) so the
        // reporting can be switched back on without a schema change.
        spdlog::debug("[stage-xfer] {} slot={} cuda:{} -> cuda:{} {:.2f} MiB in {:.1f} ms ({:.2f} GB/s)",
                      stage_id, slot, src_idx, dst_idx,
                      bytes / (1024.0 * 1024.0), xfer_ms,
                      xfer_ms > 0.0 ? (bytes / 1e9) / (xfer_ms / 1e3) : 0.0);
        // Publish TransferDone (events.hpp). Subscribers (http_server WS
        // forwarder + future scheduler observers) see cross-GPU handoff
        // costs. The condvar above already woke this consumer; the event
        // is for observers, not synchronisation.
        EventBus* bus = nullptr;
        {
            std::lock_guard ebmu(g_stage_bus_event_bus_mu);
            bus = g_stage_bus_event_bus;
        }
        if (bus) {
            bus->publish(TransferDone{
                /*stage_id=*/std::string{},     // consumer's id not tracked by StageBus
                /*source_stage_id=*/stage_id,
                /*source_gpu=*/source_device.is_cuda() ? source_device.index() : -1,
                /*dest_gpu=*/  want_device.is_cuda()   ? want_device.index()   : -1,
                /*bytes=*/     bytes});
        }
        return t;
    }
    // SAME-DEVICE path. Also needs the fence, and this is the common case: with
    // parallel_stages > 1 the producer and consumer are different lanes of ONE
    // card with different streams, and the placer PREFERS the idle sibling lane
    // (busy_status()/pending_work() are per-lane, and the producing lane stays
    // Busy to the end of its runner iteration). Nothing here moved data, so
    // there was no ATen copy to piggyback ordering on at all.
    //
    // record_stream is the other half: the storage was allocated on the
    // producer's stream, so without telling the caching allocator the consumer
    // stream is also using it, the block can be handed to a new allocation while
    // the consumer's kernels are still reading it.
    if (t.defined() && t.device().is_cuda() && want_device.is_cuda()) {
        try {
            c10::cuda::CUDAGuard g(want_device);
            const auto cur = c10::cuda::getCurrentCUDAStream(want_device.index());
            if (ready) static_cast<c10::cuda::CUDAEvent*>(ready.get())->block(cur);
            t.record_stream(cur);
        } catch (...) { restore_slot(); throw; }
    }
    return t;
}

bool StageBus::published(const std::string& stage_id, int slot) const
{
    std::shared_lock lk(mu_);
    auto it = slots_.find({stage_id, slot});
    return it != slots_.end() && it->second.published;
}

void StageBus::clear()
{
    {
        std::unique_lock lk(mu_);
        // Park every fence BEFORE the container drops it (round-6).
        for (auto& [key, slot] : slots_) drop_event(slot.ready_event);
        slots_.clear();
    }
    // Wake any consumer parked in take(): its slot is gone now, so it will
    // re-check the predicate, find the slot absent, and throw (abort) rather
    // than sleep forever.
    cv_.notify_all();
}

void StageBus::clear_stages(const std::vector<std::string>& stage_ids)
{
    if (stage_ids.empty()) return;
    std::unordered_set<std::string> ids(stage_ids.begin(), stage_ids.end());
    {
        std::unique_lock lk(mu_);
        for (auto it = slots_.begin(); it != slots_.end(); ) {
            // Erasing the Slot drops its held tensor (host + any CUDA storage).
            // Its fence is parked first: this is the ordinary failure path
            // of a job that died on a sticky card (round-6, see drop_event).
            if (ids.count(it->first.first)) {
                drop_event(it->second.ready_event);
                it = slots_.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Wake any consumer parked in take() on one of the erased slots so it
    // throws (abort) instead of blocking forever — the path that frees a GPU
    // runner thread wedged behind a force-failed job.
    cv_.notify_all();
}

std::size_t StageBus::evacuate_to_host(const std::vector<std::string>& stage_ids)
{
    if (stage_ids.empty()) return 0;
    std::unordered_set<std::string> ids(stage_ids.begin(), stage_ids.end());
    std::size_t moved = 0;
    std::unique_lock lk(mu_);
    for (auto& [key, slot] : slots_) {
        if (!ids.count(key.first)) continue;
        if (!slot.published || !slot.tensor.defined()) continue;
        if (!slot.device.is_cuda()) continue;   // already parked, or never was on a card
        // Blocking D2H under the lock: a consumer that wakes mid-move would
        // otherwise observe a half-swapped slot. The tensors here are latents,
        // not weights, so the copy is milliseconds — and the alternative is a
        // job that never runs at all.
        const double mib = static_cast<double>(slot.tensor.numel()
                                               * slot.tensor.element_size()) / (1024.0 * 1024.0);
        const int src = slot.device.index();
        // PRODUCER FENCE, the same one take() blocks on. This copy runs on the
        // CALLING thread's current stream for the source device — the
        // SchedulerDriver loop thread, which holds no CUDAStreamGuard, so it is
        // the default stream. Under parallel_stages > 1 the producer ran on a
        // non-blocking pool stream with no implicit ordering against it, so
        // without this the D2H can read a latent whose producing kernels are
        // still in flight. take() was given this fence explicitly; this path
        // was simply missed.
        if (slot.ready_event) {
            c10::cuda::CUDAGuard g(slot.device);
            static_cast<c10::cuda::CUDAEvent*>(slot.ready_event.get())
                ->block(c10::cuda::getCurrentCUDAStream(src));
        }
        slot.tensor = slot.tensor.to(torch::kCPU, /*non_blocking=*/false);
        slot.device = torch::Device(torch::kCPU);
        // The tensor now lives on the host; the device event describes a stream
        // this slot no longer has anything on, so a later take() must not block
        // on it.
        drop_event(slot.ready_event);
        ++moved;
        spdlog::info("[stage-limbo] parked {} slot={} ({:.2f} MiB) cuda:{} -> host; card released while the job waits",
                     key.first, key.second, mib, src);
    }
    return moved;
}

}  // namespace foxburrow
