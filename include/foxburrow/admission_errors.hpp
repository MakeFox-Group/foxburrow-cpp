#pragma once

// Admission control exceptions — THROWN (not published on the EventBus), so they
// live here, not in events.hpp. Both derive from std::exception so a stray
// catch(...) can't silently swallow them and a missed catch becomes a clean
// terminate-with-message rather than UB. The GpuRunner installs TYPED catches
// for these BEFORE its generic catch.
//
// NOTE: with DEFER decided at PLACEMENT time (scheduler), AdmissionDeferred is
// largely vestigial — it exists only for the residual atomic-job best-effort
// path. AdmissionRejected is raised by a pipeline stage when admit_activation
// returns Rejected, so the runner can fail the stage → reroute the job.

#include <cstddef>
#include <exception>
#include <string>

namespace foxburrow {

struct AdmissionDeferred : std::exception {
    unsigned defer_count = 0;
    int      device      = -1;
    const char* what() const noexcept override { return "admission deferred"; }
};

struct AdmissionRejected : std::exception {
    std::size_t shortfall = 0;
    std::string text = "admission rejected: stage does not fit on any eligible GPU";
    const char* what() const noexcept override { return text.c_str(); }
};

}  // namespace foxburrow
