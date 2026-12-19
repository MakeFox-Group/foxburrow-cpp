#pragma once
// Whether a stage's work was withdrawn when it failed, for the two places that run stages (the GPU runner and
// the CPU prep lane). The failure itself is judged by its reason (failure.hpp), never by its words.
#include "foxburrow/failure.hpp"

#include <string>

namespace foxburrow {

class Stage;

// The work's job is no longer wanted: the user cancelled it (Cancelled), or the queue failed it from
// outside, a torch or a preempt (Failed: work_queue.cpp on_job_failed marks its stages so, and the pins
// they hold are exactly the memory the kill promised). A composite counts once every member has gone.
bool work_withdrawn(const Stage& stage);

// A failure of work that may have been withdrawn while it ran. Cancel: the failure is the withdrawal's own
// consequence (an OOM, a refusal, a validation error, a preparation unwound) and is taken as the cancel:
// no retry, no torch, no requeue, no failure recorded. CardFault: the card itself faulted
// (device_failure(reason)), which the next job must not inherit: the card-health path still runs, the job's
// does not.
enum class WithdrawnFailure { NotWithdrawn, Cancel, CardFault };
WithdrawnFailure withdrawn_failure(const Stage* work, ErrorReason reason);

// "Cancelled" or "Failed": how withdrawn work was withdrawn (a composite's: its first member's), for the log.
const char* withdrawn_state(const Stage& stage);

// The first line of a failure text (a c10::Error carries its backtrace after a newline).
std::string failure_head(const std::string& what);

}  // namespace foxburrow
