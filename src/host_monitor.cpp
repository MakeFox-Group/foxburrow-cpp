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

#include "foxburrow/weights.hpp"   // HostWeightSlab census for the granularity tripwire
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
                    for (ModelPool* p : ModelCache::system().pools()) {
                        if (p == nullptr) continue;
                        if (!first) cj << ',';
                        first = false;
                        cj << "\"pool:" << p->id() << "\":" << p->resident_bytes();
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

                // PAGE-LOCK GRANULARITY: DETECT **AND RECOVER**.
                //
                // Total page-locked bytes are not the hazard (a 590 GiB host
                // pool is deliberate). The COUNT is: every cudaHostAlloc is a
                // separate driver-tracked mapping, and per-tensor pinning made
                // 54,488 of them on maltose (2026-09-05), which made the
                // driver's own bookkeeping — and so every CUDA call on the box
                // — crawl, while the pool's evictions could not return a byte
                // because PyTorch's caching host allocator never releases a
                // segment on its own. Masters now take a handful of slabs each
                // (HostWeightSlab), so the honest steady state is small.
                //
                // Measured from the torch allocator's OWN counters, not from
                // /proc/self/maps: reading that file walks the process's whole
                // VMA list under mmap_lock, and the VMM arena takes the same
                // lock in WRITE mode on every cuMemMap — observing this must
                // not be able to slow the thing it is observing.
                //
                // RECOVERY IS THE POINT. Reclaiming the idle cache is a real
                // fix, not a report: it hands every unreferenced page-locked
                // block back to the machine, which is what lets loads that
                // were failing for want of host memory succeed again. If that
                // is not enough, shed host masters — the pool exists to be
                // shed, and a burrow that cannot load a model is not a burrow.
                {
                    const PinnedHostCensus pc = pinned_host_census();
                    const std::size_t ours = HostWeightSlab::live_slabs();
                    // 4096 is far above any legitimate census (a few slabs per
                    // resident master plus the fixed staging ring) and far
                    // below the 54k that took a burrow out of prod.
                    constexpr std::size_t kMaxBlocks = 4096;
                    const bool blown = pc.blocks > kMaxBlocks;
                    // Host memory genuinely tight is the other trigger: page-
                    // locked pages are unswappable, so an available figure this
                    // low is not something the kernel can reclaim its way out
                    // of — but WE can, by giving the idle cache back.
                    const bool tight = now.mem_avail_kb < (std::uint64_t(16) << 20);
                    if (blown || tight) {
                        std::size_t freed = reclaim_pinned_host(
                            blown ? "page-locked block count over the ceiling"
                                  : "host memory low", /*force=*/false);
                        const PinnedHostCensus after = pinned_host_census();
                        if (after.blocks > kMaxBlocks) {
                            static std::atomic<int> shouted{0};
                            const int k = shouted.fetch_add(1, std::memory_order_relaxed);
                            if (k < 8 || (k % 20) == 0)
                                spdlog::error(
                                    "[host] PAGE-LOCK GRANULARITY: torch's host allocator "
                                    "holds {} page-locked block(s) / {:.1f} GiB ({} idle) "
                                    "after reclaiming {:.1f} GiB; our own masters hold {} "
                                    "slab(s) / {:.1f} GiB. Something is pinning PER TENSOR "
                                    "— that is the defect that took maltose out of prod on "
                                    "2026-09-05. Find the pin_memory() and give it a "
                                    "HostWeightSlab.",
                                    after.blocks, after.bytes / (1024.0 * 1024.0 * 1024.0),
                                    after.idle_blocks, freed / (1024.0 * 1024.0 * 1024.0),
                                    ours, HostWeightSlab::live_bytes()
                                              / (1024.0 * 1024.0 * 1024.0));
                        }
                        (void)freed;
                    }
                    // STILL REFUSING PAGE-LOCKS AFTER THE RECLAIM -> SHED
                    // MASTERS. Triggered by ACTUAL REFUSALS, never by a low
                    // MemAvailable: on a burrow whose whole job is holding a
                    // large resident pool, low available IS the designed
                    // steady state, and shedding on it would thrash the pool
                    // forever. A refusal that survives a cache reclaim is the
                    // honest "the host is out" signal — the reclaim already
                    // returned everything unreferenced, so the resident set
                    // itself is the pressure and the pools have to give bytes
                    // back. emergency_release ignores the budget and takes
                    // coldest-first, which is the right trade against a box
                    // that cannot load the model it was just handed.
                    {
                        static std::size_t seen_refusals = 0;
                        const std::size_t now_refusals = HostWeightSlab::refusals();
                        if (now_refusals > seen_refusals) {
                            const std::size_t fresh = now_refusals - seen_refusals;
                            seen_refusals = now_refusals;
                            if (ModelCache::initialised()) {
                                // Ask for a slab's worth of room, not the whole
                                // deficit: the next load retries and the pool
                                // re-warms what is actually wanted.
                                //
                                // ModelCache's own emergency_release, NOT a
                                // loop over pools(): it round-robins one victim
                                // per pool so no single pool is emptied while
                                // another still holds a colder, larger entry,
                                // and it carries the retry-amplification guard
                                // a hand-rolled loop would lose.
                                constexpr std::size_t kWant = std::size_t(8) << 30;
                                const std::size_t shed =
                                    ModelCache::system().emergency_release(kWant);
                                spdlog::warn("[host] {} page-lock refusal(s) survived the "
                                             "cache reclaim — shed {:.1f} GiB of host "
                                             "masters. Page-locked memory cannot be "
                                             "swapped or reclaimed by the kernel, so the "
                                             "resident set is the only thing that can give.",
                                             fresh, shed / (1024.0 * 1024.0 * 1024.0));
                            }
                        }
                    }
                }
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
