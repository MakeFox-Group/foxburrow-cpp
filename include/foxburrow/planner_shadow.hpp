// planner_shadow.hpp — P2 shadow admission. See planner_shadow.cpp.

#pragma once

#include <cstddef>
#include <cstdint>

namespace foxburrow {

class Gpu;

// Called at the per-stage reserve point with the stage's declared working
// set. Runs the ReservationBook's admission arithmetic in shadow and logs
// where it diverges from the live path's answer. Never gates anything.
// Returns the shadow reservation id (0 = none); the caller attaches it to
// the stage's TenancyPins so the grant lives exactly as long as the stage —
// which is what makes the would-queue signal real under concurrency.
std::uint64_t planner_shadow_observe(int device, const char* family,
                                     const char* stage, std::size_t need_bytes,
                                     Gpu& card);

// Release a shadow reservation (stage over). Safe on 0 / unknown ids.
void planner_shadow_release(int device, std::uint64_t id);

}  // namespace foxburrow
