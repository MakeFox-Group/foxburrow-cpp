#include "foxburrow/stage_failure.hpp"

#include <algorithm>

#include "foxburrow/stage.hpp"

namespace foxburrow {

bool work_withdrawn(const Stage& stage) {
    const auto members = stage.composite_members();
    if (!members.empty())
        return std::all_of(members.begin(), members.end(),
                           [](const auto& member) { return member->withdrawn(); });
    return stage.withdrawn();
}

WithdrawnFailure withdrawn_failure(const Stage* work, ErrorReason reason) {
    if (!work || !work_withdrawn(*work)) return WithdrawnFailure::NotWithdrawn;
    return device_failure(reason) ? WithdrawnFailure::CardFault
                                  : WithdrawnFailure::Cancel;   // OOM, refusal, validation, preparation unwound
}

const char* withdrawn_state(const Stage& stage) {
    const auto members = stage.composite_members();
    const auto state = members.empty() || !members.front() ? stage.state() : members.front()->state();
    return state == StageState::Cancelled ? "Cancelled" : "Failed";
}

std::string failure_head(const std::string& what) {
    return what.substr(0, what.find('\n'));
}

}  // namespace foxburrow
