// events.hpp — concrete event-type catalogue for the in-process EventBus.
//
// Every state change in the daemon that another subsystem might want to
// react to gets a typed struct here. Subscribe to a type, publish a value
// — the bus handles the rest (see event_bus.hpp).
//
// Step 0 status: only GPU lifecycle events are defined. The rest land as
// their publishers come online (Models in Step 1; WorkQueue / Scheduler
// in Step 1 / Step 2; pinned mirror in Step 1).

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace foxburrow {

// --- GPU lifecycle ----------------------------------------------------------

struct GpuOnline {
    int index;
};

struct GpuOffline {
    int         index;
    std::string reason;
};

struct GpuBusy {
    int index;
};

struct GpuReady {
    int index;
};

// Thermal / power telemetry threshold crossing (Step 2 will publish).
struct GpuThrottle {
    int  index;
    int  temperature_c;
    bool throttling;
};

// (More event types land with their publishers in Step 1+. See
// ARCHITECTURE.md §1.9 for the full catalogue.)

}  // namespace foxburrow
