#include "foxburrow/progress.hpp"

namespace foxburrow {

namespace {
thread_local ProgressHook    t_progress_hook;
thread_local ActiveStageHook t_active_stage_hook;
thread_local CancelHook      t_cancel_hook;
thread_local bool            t_sampler_quiet = false;     // SamplerProgressQuiet
}  // namespace

void set_thread_progress_hook(ProgressHook hook) {
    t_progress_hook = std::move(hook);
}

void set_thread_active_stage_hook(ActiveStageHook hook) {
    t_active_stage_hook = std::move(hook);
}

void set_thread_cancel_hook(CancelHook hook) {
    t_cancel_hook = std::move(hook);
}

bool cancel_requested() {
    return t_cancel_hook && t_cancel_hook();
}

void throw_if_cancelled() {
    if (cancel_requested()) throw CancelledSignal{};
}

ThreadStageHooks::ThreadStageHooks(ProgressHook p, ActiveStageHook a, CancelHook c)
    : prev_progress_(std::move(t_progress_hook)),
      prev_active_(std::move(t_active_stage_hook)),
      prev_cancel_(std::move(t_cancel_hook)) {
    t_progress_hook     = std::move(p);
    t_active_stage_hook = std::move(a);
    t_cancel_hook       = std::move(c);
}

void report_sampler_step(int step, int total) {
    if (!t_sampler_quiet && t_progress_hook) t_progress_hook(step, total);
    throw_if_cancelled();
}

SamplerProgressQuiet::SamplerProgressQuiet() : prev_(t_sampler_quiet) { t_sampler_quiet = true; }

SamplerProgressQuiet::~SamplerProgressQuiet() { t_sampler_quiet = prev_; }

ThreadStageHooks::~ThreadStageHooks() {
    // RESTORE, don't clear. The worker thread runs stage after stage; clearing
    // would be right for the outermost scope and wrong for a nested one, and
    // getting that backwards leaks a dead job's hook onto the next stage.
    t_progress_hook     = std::move(prev_progress_);
    t_active_stage_hook = std::move(prev_active_);
    t_cancel_hook       = std::move(prev_cancel_);
}

void report_step(int step, int total) {
    if (t_progress_hook) t_progress_hook(step, total);
    // A STEP BOUNDARY IS EXACTLY THE RIGHT PLACE TO STOP: the sampler has just
    // finished an iteration, so every tensor is consistent and nothing is
    // half-written. Folding the check in here means an engine gets cancellation
    // the moment it reports progress -- one call site, both behaviours, and no
    // way to add per-step progress while forgetting to be cancellable.
    //
    // Loops that do NOT report progress (VAE tiles, streamed blocks) must call
    // throw_if_cancelled() themselves.
    throw_if_cancelled();
}

void report_active_stage(c10::Device d, PipelineStage stage) {
    if (t_active_stage_hook) t_active_stage_hook(d, stage);
}

}  // namespace foxburrow
