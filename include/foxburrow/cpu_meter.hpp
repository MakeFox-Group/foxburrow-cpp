// CpuMeter — per-stage CPU energy, estimated, from RAPL + per-thread CPU time.
//
// WHAT IS EXACT AND WHAT IS A MODEL. Linux exposes CPU energy per PACKAGE
// (socket) through RAPL: /sys/class/powercap/intel-rapl:N/energy_uj, a
// hardware counter in microjoules, plus a dram sub-domain on Intel. There is
// no per-core, per-thread or per-process energy register on x86, so a stage's
// CPU energy cannot be measured -- only its package's can. Everything below
// the package is a model, and this file says so at every step:
//
//   * The sampler reads every package's counter on a fixed cadence. Exact,
//     wrap-aware, NUMA-correct: each package is metered on its own.
//   * In the same tick it walks /proc/self/task and reads, per thread, the
//     on-CPU nanoseconds since the last tick (schedstat) and the CPU it last
//     ran on (stat), mapped to a package via sysfs topology. Exact: the kernel
//     keeps both, and a thread's time on package 1 never counts on package 0.
//   * A stage REGISTERS the thread that runs it (Scope, below). Every other
//     thread -- torch's intra-op pool, asio, loaders -- is unowned. That is
//     also exact: the daemon knows precisely which thread a stage's runner is.
//   * THE MODEL. Per package and per tick, the energy above the package's
//     idle floor is split among the stages whose registered threads ran on
//     that package, in proportion to their on-CPU time there. Unowned pool
//     time rides along in the same proportion (a stage's runner is thread 0
//     of the OpenMP team it drives, so its busy time tracks the pool's). The
//     idle floor is charged to no stage: a stage that touches one core for a
//     second did not cause the socket's 60 W baseline.
//   * The idle floor is the MEDIAN of trailing one-second means over seconds
//     when no stage ran on that package -- the socket's operating idle with
//     the daemon up. Measured, not assumed: on glucose the sockets sit at
//     44/63 W with pollers awake and fall to ~15 W only when everything
//     sleeps, and a per-tick minimum took that sleep dip as idle and charged
//     every later stage the wake-up (8 busy threads read 120 W instead of 62).
//   * Expect the per-stage split to be within a few tens of percent
//     (frequency scaling, SMT siblings, uncore, DRAM none of which are
//     proportional to any thread) and the per-host total to be exact.
//
// The cap: the package's configured long-term power limit (RAPL PL1, what
// the BIOS or the operator set), summed over the packages a stage's threads
// touched. Where the platform exposes no limit (AMD through the intel-rapl
// driver: energy yes, limits no) the running maximum observed package draw
// stands in, rounded up -- an empirical "roughly what this socket can pull".
//
// Root: energy_uj is 0400 root since the PLATYPUS hardening. The fleet
// carries a udev rule that makes it 0444; without it the meter reports
// nothing (every query answers nullopt) and says so once in the log.

#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace foxburrow {

class CpuMeter {
public:
    static CpuMeter& instance();

    // Start / stop the sampler thread. Idempotent. start() returns false and
    // leaves the meter inert when no readable RAPL package exists.
    bool start();
    void stop();
    [[nodiscard]] bool active() const noexcept;

    // REGISTER THE CALLING THREAD as running the stage `key` (its stage id)
    // for the lifetime of the object. Nesting is fine (a stage that runs a
    // sub-stage on the same thread): the innermost key owns the thread. Not
    // copyable; hold it across the run exactly as Gpu::Occupancy is held.
    class Scope {
    public:
        explicit Scope(std::string key);
        ~Scope();
        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        std::string key_;
        int         tid_ = 0;
        bool        armed_ = false;
    };

    // MICROJOULES attributed to `key` inside [start_ms, end_ms) (UTC wall
    // ms, the same clock the row is stamped with), interpolated on the
    // stage's own sample series. RAPL's own unit, so nothing is rounded on
    // the way out; divide by 3.6e9 for Wh. nullopt when nothing was
    // attributed to the key inside the window -- meter inert, stage never
    // sampled, window outside the series or inside a stall gap -- never 0
    // for "unknown".
    [[nodiscard]] std::optional<std::int64_t>
    energy_uj_between(const std::string& key, std::int64_t start_ms,
                      std::int64_t end_ms) const;

    // The configured cap, in watts, of the packages `key`'s threads were seen
    // on (RAPL PL1 summed; observed-maximum fallback where no PL is exposed).
    // 0 = unknown / never seen.
    [[nodiscard]] int power_cap_w(const std::string& key) const;

    // Host-level view for diagnostics: packages metered, total dynamic uJ
    // attributed vs unattributed since start, current idle floor per package.
    struct Snapshot {
        int           packages       = 0;
        std::uint64_t attributed_uj  = 0;
        std::uint64_t unattributed_uj = 0;
        std::uint64_t idle_uj        = 0;
        std::string   floors_w;   // "pkg0=58 pkg1=61"
    };
    [[nodiscard]] Snapshot snapshot() const;

private:
    CpuMeter();
    ~CpuMeter();
    struct Impl;
    Impl* impl_;
};

}  // namespace foxburrow
