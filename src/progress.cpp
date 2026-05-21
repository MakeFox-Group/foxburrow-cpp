#include "foxburrow/progress.hpp"

namespace foxburrow {

namespace {
thread_local ProgressHook    t_progress_hook;
thread_local ActiveStageHook t_active_stage_hook;
}  // namespace

void set_thread_progress_hook(ProgressHook hook) {
    t_progress_hook = std::move(hook);
}

void set_thread_active_stage_hook(ActiveStageHook hook) {
    t_active_stage_hook = std::move(hook);
}

void report_step(int step, int total) {
    if (t_progress_hook) t_progress_hook(step, total);
}

void report_active_stage(c10::Device d, PipelineStage stage) {
    if (t_active_stage_hook) t_active_stage_hook(d, stage);
}

}  // namespace foxburrow
