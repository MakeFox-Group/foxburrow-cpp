#pragma once
// What a stage's failure text says, for the two places that run stages (the GPU runner and the CPU prep
// lane): is it CUDA-class, an out-of-memory, a dying card, and was the work already withdrawn when it
// failed. One copy of each test.
#include <string>

namespace foxburrow {

class Stage;

// A failure text from the CUDA runtime or its libraries (cuBLAS, cuDNN, the allocator, the engine's own
// kernels: native_kernel_residency.cpp prefixes cudaGetErrorString with "native CUDA code"/"native CUDA
// inventory"), or a sticky context fault. "unknown error" is here: on this fleet it is a transient launch
// failure, CUDA-class but not sticky (events.hpp is_sticky_gpu_fault says why).
bool cuda_failure_text(const std::string& text);

// The card's CUDA context is dying: the arena refuses further work (fb::Arena::failed_completion) and the
// producer-completion path throws this.
bool dead_card_text(const std::string& text);

// A CUDA out-of-memory, by the allocator's text or a library's allocation failure (cuBLAS/cuDNN handle and
// workspace failures are VRAM pressure too; NVENC's open path says "out of VRAM headroom", its sessions and
// surfaces allocating driver-side).
bool is_oom_text(const std::string& text);

// The work's job is no longer wanted: the user cancelled it (Cancelled), or the queue failed it from
// outside, a torch or a preempt (Failed: work_queue.cpp on_job_failed marks its stages so, and the pins
// they hold are exactly the memory the kill promised). A composite counts once every member has gone.
bool work_withdrawn(const Stage& stage);

// A failure of work that may have been withdrawn while it ran. Cancel: the failure is the withdrawal's own
// consequence (an OOM, a refusal, a validation error, a preparation unwound) and is taken as the cancel:
// no retry, no torch, no requeue, no failure recorded. CardFault: the card itself faulted, which the next
// job must not inherit: the card-health path still runs, the job's does not.
enum class WithdrawnFailure { NotWithdrawn, Cancel, CardFault };
// (Read from the failure's first line, its own; a dead card and a sticky fault from all of the text.)
WithdrawnFailure withdrawn_failure(const Stage* work, const std::string& what_text);

// "Cancelled" or "Failed": how withdrawn work was withdrawn (a composite's: its first member's), for the log.
const char* withdrawn_state(const Stage& stage);

// The first line of a failure text (a c10::Error carries its backtrace after a newline).
std::string failure_head(const std::string& what);

}  // namespace foxburrow
