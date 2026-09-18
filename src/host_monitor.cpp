// host_monitor.cpp — the measured half of the HostLedger (redesign P1 §5.7).
//
// The host memory domain has the same disease VRAM had: budgets validated
// against nothing and failure discovered as a surprise. Baseline evidence on
// this box: 2.29e9 file refaults (~8.5 TiB re-read through page cache),
// VmHWM 118 GiB, oom_score 894 — the daemon was already thrashing the machine
// and nothing measured it. This thread makes host pressure a MEASURED input:
// every 30 s one "host" row lands in the same profiles journal the Planner
// reads, so admission over host-resident masters can price refault pressure
// instead of discovering it.
//
// Counters are read from /proc and reported as DELTAS per interval (rates are
// what the Planner prices; absolutes since boot say nothing about now).

#include "foxburrow/host_monitor.hpp"

#include "foxburrow/model_cache.hpp"     // tagged host consumers (§5.7)
#include "foxburrow/stage_profiler.hpp"

#include <spdlog/spdlog.h>

#include "foxburrow/io_meter.hpp"   // disk / pin / h2d / d2h phase totals

#include <atomic>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

namespace foxburrow {

namespace {

std::atomic<bool> g_stop{false};
std::thread       g_thread;

// One key from a "Key:  value kB"-style proc file. 0 when absent.
std::uint64_t proc_kv(const std::string& path, const std::string& key) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, key.size(), key) != 0) continue;
        std::istringstream is(line.substr(key.size()));
        std::uint64_t v = 0;
        is >> v;
        return v;
    }
    return 0;
}

struct Counters {
    std::uint64_t mem_total_kb = 0, mem_avail_kb = 0, swap_free_kb = 0;
    std::uint64_t vm_rss_kb = 0, vm_hwm_kb = 0;
    std::uint64_t refault_file = 0, pswpin = 0, pswpout = 0;
};

Counters read_counters() {
    Counters c;
    c.mem_total_kb = proc_kv("/proc/meminfo", "MemTotal:");
    c.mem_avail_kb = proc_kv("/proc/meminfo", "MemAvailable:");
    c.swap_free_kb = proc_kv("/proc/meminfo", "SwapFree:");
    c.vm_rss_kb    = proc_kv("/proc/self/status", "VmRSS:");
    c.vm_hwm_kb    = proc_kv("/proc/self/status", "VmHWM:");
    // vmstat rows are "key value" with no colon or unit.
    c.refault_file = proc_kv("/proc/vmstat", "workingset_refault_file ");
    c.pswpin       = proc_kv("/proc/vmstat", "pswpin ");
    c.pswpout      = proc_kv("/proc/vmstat", "pswpout ");
    return c;
}

}  // namespace

void start_host_monitor() {
    if (g_thread.joinable()) return;
    g_stop.store(false, std::memory_order_release);
    g_thread = std::thread([] {
        try {
            Counters prev = read_counters();
            spdlog::info("[host] monitor up: total {} GiB, available {} GiB, "
                         "rss {} GiB (hwm {} GiB)",
                         prev.mem_total_kb >> 20, prev.mem_avail_kb >> 20,
                         prev.vm_rss_kb >> 20, prev.vm_hwm_kb >> 20);
            while (!g_stop.load(std::memory_order_acquire)) {
                for (int i = 0; i < 300 && !g_stop.load(std::memory_order_acquire); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (g_stop.load(std::memory_order_acquire)) break;
                const Counters now = read_counters();
                // TAGGED CONSUMERS (§5.7): the model pools are the host RAM
                // elephant (~100+ GiB of masters), and they already account
                // themselves — sample their own figures so every host row
                // names where the resident set actually lives. More consumers
                // (staging leases, ready_ payloads, bake scratch) join as
                // their owners grow accessors.
                std::string consumers;
                if (ModelCache::initialised()) {
                    std::ostringstream cj;
                    cj << '{';
                    bool first = true;
                    bool first_domain = true;
                    for (ModelPool* p : ModelCache::system().pools()) {
                        if (p == nullptr) continue;
                        if (!first) cj << ',';
                        first = false;
                        const auto capacity = p->capacity_snapshot();
                        cj << "\"pool:" << p->id() << "\":" << capacity.pool_resident_bytes
                           << ",\"pending:" << p->id() << "\":" << capacity.pool_pending_bytes;
                        if (first_domain) {
                            cj << ",\"domain_limit\":" << capacity.limit_bytes
                               << ",\"domain_resident\":" << capacity.resident_bytes
                               << ",\"domain_pending\":" << capacity.pending_bytes;
                            first_domain = false;
                        }
                    }
                    cj << '}';
                    consumers = cj.str();
                }
                StageProfiler::instance().record_host(
                    now.mem_total_kb << 10, now.mem_avail_kb << 10,
                    now.swap_free_kb << 10, now.vm_rss_kb << 10,
                    now.vm_hwm_kb << 10,
                    now.refault_file - prev.refault_file,
                    now.pswpin - prev.pswpin, now.pswpout - prev.pswpout,
                    consumers);
                // Sustained refault pressure is the machine re-reading its
                // working set from disk — the thrash the baseline caught at
                // 8.5 TiB cumulative. 25k pages / 30 s ≈ 100 MB/s of re-read.
                const std::uint64_t refaults = now.refault_file - prev.refault_file;
                if (refaults > 25000) {
                    spdlog::warn("[host] REFAULT PRESSURE: {} file refaults in 30 s "
                                 "(~{} MiB re-read), available {} GiB — the host "
                                 "working set does not fit and the machine is "
                                 "paying disk for it",
                                 refaults, (refaults * 4096) >> 20,
                                 now.mem_avail_kb >> 20);
                }
                // WHERE COLD-LOAD TIME GOES, once per interval. Cumulative
                // process totals with a rate each, so "loads are slow" can be
                // answered with a phase instead of a guess.
                spdlog::info("{}", io_meter_report());

                prev = now;
            }
        } catch (const std::exception& e) {
            spdlog::error("[host] monitor stopped on exception: {}", e.what());
        }
    });
}

void stop_host_monitor() {
    g_stop.store(true, std::memory_order_release);
    if (g_thread.joinable()) g_thread.join();
}

}  // namespace foxburrow
