#pragma once

// WHERE A COLD LOAD'S WALL TIME ACTUALLY GOES.
//
// A model reaching a GPU passes through four distinct costs, and until now the
// daemon could report the total but not the split, so every "loads are slow"
// question turned into an argument. Owner's ask, 2026-09-05: how much time is
// spent reading files from disk, page-locking memory, and moving bytes each
// way. These are process-wide cumulative counters, one per phase:
//
//   DISK  — pread of a safetensors data section. On maltose (slow disks) this
//           is expected to dominate a cold load and is the reason the host pool
//           is worth its RAM at all.
//   PIN   — cudaHostAlloc/cudaHostFree. Proportional to BYTES, not calls: the
//           driver pins and maps every page. This is the phase the 2026-09-05
//           granularity defect made pathological.
//   H2D   — attempted weight-upload bytes and host enqueue/staging/wait time.
//           Retries count again; these are not completed-DMA profiler counters.
//   D2H   — device to host, i.e. capturing a live module back into a master.
//
// Deliberately counters, not a tracing framework: two relaxed atomic adds per
// operation, which is nothing against operations measured in milliseconds, and
// they can be read at any time without perturbing what they measure. Bytes are
// carried alongside microseconds so a rate can be derived — a phase is only
// "slow" relative to what it moved.
//
// Read io_meter_report() for a formatted line; the host monitor logs it.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace foxburrow {

enum class IoPhase { Disk = 0, Pin = 1, H2D = 2, D2H = 3, kCount = 4 };

struct IoPhaseTotals {
    std::int64_t  us    = 0;
    std::uint64_t bytes = 0;
    std::uint64_t calls = 0;
};

void          io_meter_add(IoPhase p, std::int64_t us, std::uint64_t bytes) noexcept;
IoPhaseTotals io_meter_get(IoPhase p) noexcept;
std::string   io_meter_report();   // one line, all four phases

// Scope timer. Bytes are supplied at construction (known up front for every
// call site we have); a phase that moves nothing still records its time.
class IoScope {
public:
    IoScope(IoPhase p, std::uint64_t bytes) noexcept
        : p_(p), bytes_(bytes), t0_(std::chrono::steady_clock::now()) {}
    ~IoScope() {
        io_meter_add(p_, std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - t0_).count(), bytes_);
    }
    IoScope(const IoScope&)            = delete;
    IoScope& operator=(const IoScope&) = delete;
private:
    IoPhase                                        p_;
    std::uint64_t                                  bytes_;
    std::chrono::steady_clock::time_point          t0_;
};

}  // namespace foxburrow
