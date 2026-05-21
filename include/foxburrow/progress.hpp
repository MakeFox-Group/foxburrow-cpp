#pragma once

// Thread-local progress + active-stage hooks consumed by the pipelines
// at per-step / per-stage boundaries. Wired by the GpuRunner before
// invoking a Job's run() so the foxburrow Job tracks per-step %
// progress and active-stage labels for WS subscribers.
//
// When no hook is installed (most call sites today), both functions
// are cheap no-ops.

#include <c10/core/Device.h>

#include <functional>
#include <string>

namespace foxburrow {

// Coarse pipeline-phase tag the bot maps to a localized label
// (Queue.Stage.<id> resx lookup). Kept here so the legacy headers
// don't need to be restored.
enum class PipelineStage : int {
    None        = 0,
    Generating  = 1,
    Upscaling   = 2,
    Encoding    = 3,
    Decoding    = 4,
    Refining    = 5,
    Finalizing  = 6,
};

using ProgressHook    = std::function<void(int step, int total)>;
using ActiveStageHook = std::function<void(c10::Device, PipelineStage)>;

void set_thread_progress_hook(ProgressHook hook);
void set_thread_active_stage_hook(ActiveStageHook hook);

// Called from inside pipelines. Forwards to the thread-local hook if set.
void report_step(int step, int total);
void report_active_stage(c10::Device d, PipelineStage stage);

}  // namespace foxburrow
