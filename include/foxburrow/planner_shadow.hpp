// planner_shadow.hpp — P2 shadow admission. See planner_shadow.cpp.

#pragma once

#include <cstddef>

namespace foxburrow {

class Gpu;

// Called at the per-stage reserve point with the stage's declared working
// set. Runs the ReservationBook's admission arithmetic in shadow and logs
// where it diverges from the live path's answer. Never gates anything.
void planner_shadow_observe(int device, const char* family, const char* stage,
                            std::size_t need_bytes, Gpu& card);

}  // namespace foxburrow
