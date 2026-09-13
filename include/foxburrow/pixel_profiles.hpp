#pragma once
#include <cstddef>

namespace foxburrow {
// Observed completed geometries supplement the capability advertisement.
// These profiles do not grant execution memory or override stage claims.
std::size_t measured_feasible_pixels(const char* family, std::size_t budget_bytes);
}
