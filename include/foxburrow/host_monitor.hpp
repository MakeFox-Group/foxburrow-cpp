// host_monitor.hpp — periodic host-memory telemetry into the profiles
// journal (redesign P1 §5.7). See host_monitor.cpp for what and why.

#pragma once

namespace foxburrow {

void start_host_monitor();
void stop_host_monitor();

}  // namespace foxburrow
