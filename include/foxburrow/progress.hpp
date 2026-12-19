#pragma once

// Thread-local progress + active-stage hooks consumed by the pipelines
// at per-step / per-stage boundaries. Wired by the GpuRunner before
// invoking a Job's run() so the foxburrow Job tracks per-step %
// progress and active-stage labels for WS subscribers.
//
// When no hook is installed (most call sites today), both functions
// are cheap no-ops.

#include "foxburrow/failure.hpp"
#include <c10/core/Device.h>

#include <functional>
#include <stdexcept>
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
// Returns TRUE when the work this thread is doing has been cancelled.
using CancelHook      = std::function<bool()>;

void set_thread_progress_hook(ProgressHook hook);
void set_thread_active_stage_hook(ActiveStageHook hook);
void set_thread_cancel_hook(CancelHook hook);

// Called from inside pipelines. Forwards to the thread-local hook if set.
void report_step(int step, int total);
void report_active_stage(c10::Device d, PipelineStage stage);

// COOPERATIVE CANCELLATION.
//
// WorkQueue::cancel() marks the Job and its Stages Cancelled, but a stage that
// is ALREADY RUNNING owns a GPU lane and keeps going until it returns -- so a
// 20-step denoise finished in full after the user cancelled, holding the only
// h3 slot and blocking every job behind it. Marking state is not enough; the
// running code has to look.
//
// So: long loops call throw_if_cancelled() at a boundary where the tensors are
// in a consistent state (per sampler step, per VAE tile, per streamed block).
// It throws StageCancelled, which the GpuRunner treats as an ORDERLY stop --
// the lane is released and the stage terminalises Cancelled, exactly as if it
// had finished.
//
// Cheap by construction: an atomic load through a std::function when a hook is
// installed, a null check when it is not. Safe to call in a hot loop.
// NOT events::StageCancelled -- that is the EventBus notification published
// after the fact. This is the control-flow signal that unwinds the running
// stage, thrown from inside a pipeline loop and caught by the GpuRunner.
struct CancelledSignal : JobFailure {
    CancelledSignal() : JobFailure(ErrorReason::Cancelled, "stage cancelled") {}
};

bool cancel_requested();
void throw_if_cancelled();

// RAII: installs all three hooks for the duration of one stage and restores the
// previous ones on exit, so a nested pipeline call cannot leak a hook onto the
// worker thread and have the NEXT stage report progress for a job that is gone.
class ThreadStageHooks {
public:
    ThreadStageHooks(ProgressHook p, ActiveStageHook a, CancelHook c);
    ~ThreadStageHooks();
    ThreadStageHooks(const ThreadStageHooks&)            = delete;
    ThreadStageHooks& operator=(const ThreadStageHooks&) = delete;
private:
    ProgressHook    prev_progress_;
    ActiveStageHook prev_active_;
    CancelHook      prev_cancel_;
};

// A shared sampler's per-step report (sampler.cpp): step i of the N it runs,
// forwarded like report_step unless a SamplerProgressQuiet is alive on this
// thread; it polls for cancellation either way.
void report_sampler_step(int step, int total);

// RAII: while alive, the shared samplers' own step reports are not passed on;
// they still poll for cancellation. For a pipeline that counts its steps itself
// across passes: H3 reports step k of the whole job, the sampler step i of the
// pass -- on a two-pass render the bar went from 9/16 back to 1/8, and on one
// pass every step was reported twice.
class SamplerProgressQuiet {
public:
    SamplerProgressQuiet();
    ~SamplerProgressQuiet();
    SamplerProgressQuiet(const SamplerProgressQuiet&)            = delete;
    SamplerProgressQuiet& operator=(const SamplerProgressQuiet&) = delete;
private:
    bool prev_;
};

}  // namespace foxburrow
