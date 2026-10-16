#include "foxburrow/cpu_meter.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

namespace {

constexpr int           kTickMs        = 200;    // sampler cadence
constexpr std::size_t   kFloorSecs     = 300;    // one-second means the idle floor looks back over (5 min)
constexpr std::uint32_t kWarmupTicks   = 25;     // ticks after start ignored for the floor (5 s)
constexpr std::int64_t  kRetainMs      = 60'000; // keep a stage's series this long after it ends
constexpr std::size_t   kSeriesCap     = 20'000; // points per stage (66 min at kTickMs)

std::int64_t wall_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// Read a whole small file (a sysfs attribute, a /proc stat) into a string.
// Empty on any failure -- callers treat empty as "unreadable this tick".
std::string slurp(const char* path) {
    std::string out;
    FILE* f = std::fopen(path, "r");
    if (!f) return out;
    char buf[512];
    while (std::size_t n = std::fread(buf, 1, sizeof buf, f)) out.append(buf, n);
    std::fclose(f);
    return out;
}

bool read_u64(const std::string& path, std::uint64_t& v) {
    const std::string s = slurp(path.c_str());
    if (s.empty()) return false;
    v = std::strtoull(s.c_str(), nullptr, 10);
    return true;
}

// One RAPL package: its energy counter, its dram sub-domain if any, its
// configured long-term limit, and the running state the model needs.
struct Package {
    int                      id = -1;           // physical package id (from the "package-N" name)
    int                      dir_idx = -1;      // the N in intel-rapl:N (sub-domains hang off this)
    std::string              energy_path;       // .../intel-rapl:N/energy_uj
    std::vector<std::string> sub_energy_paths;  // .../intel-rapl:N:M/energy_uj (dram)
    std::uint64_t            max_range_uj = 0;
    std::vector<std::uint64_t> sub_max_range_uj;
    int                      pl1_w = 0;         // constraint long_term, 0 = none exposed
    // Running state.
    std::uint64_t              last_uj = 0;
    std::vector<std::uint64_t> last_sub_uj;
    bool                       primed = false;
    std::uint32_t              ticks = 0;         // ticks with data so far
    std::uint64_t              sec_acc_mw = 0;    // accumulating the current one-second mean
    std::uint32_t              sec_n = 0;
    std::deque<std::uint32_t>  sec_means_mw;      // trailing one-second means, for the floor
    std::uint32_t              floor_mw = 0;
    std::uint32_t              observed_max_mw = 0;
};

struct ThreadSeen {
    std::uint64_t oncpu_ns = 0;
    bool          primed   = false;
    bool          from_schedstat = false;   // which source oncpu_ns came from; a switch re-primes
    std::uint32_t seen_gen = 0;
};

struct Series {
    std::vector<std::pair<std::int64_t, std::uint64_t>> pts;   // (wall ms, cumulative uJ)
    std::vector<std::pair<std::int64_t, std::int64_t>>  gaps;  // coalesced late-tick windows, same horizon as pts: unmetered, not zero
    std::uint64_t cum_uj          = 0;
    std::uint32_t touched_pkgs    = 0;   // bitmask by package index
    std::int64_t  ended_at_ms     = 0;   // 0 while a Scope is live
    int           live_scopes     = 0;
};

}  // namespace

struct CpuMeter::Impl {
    // Topology, fixed after start().
    std::vector<Package> pkgs;
    std::vector<int>     pkg_of_cpu;    // cpu number -> index into pkgs, -1 unknown

    // Registration: tid -> stack of keys (innermost last).
    std::mutex reg_mu;
    std::unordered_map<int, std::vector<std::string>> reg;

    // Sampler state and the attributed series.
    mutable std::mutex data_mu;
    std::unordered_map<int, ThreadSeen>          threads;
    std::unordered_map<std::string, Series>      series;
    std::uint32_t                                gen = 0;
    std::uint64_t attributed_uj = 0, unattributed_uj = 0, idle_uj = 0;

    std::thread       th;
    std::atomic<bool> stop{false};
    std::atomic<bool> running{false};
    std::int64_t      last_tick_ms = 0;
    bool              warned_unreadable = false;

    bool discover();
    void tick();
    void loop();
};

CpuMeter& CpuMeter::instance() {
    static CpuMeter* m = new CpuMeter();   // process-lifetime, like the allocator
    return *m;
}

CpuMeter::CpuMeter() : impl_(new Impl()) {}
CpuMeter::~CpuMeter() { stop(); delete impl_; }

bool CpuMeter::active() const noexcept { return impl_->running.load(std::memory_order_acquire); }

// Enumerate /sys/class/powercap/intel-rapl:N (packages) and :N:M (sub-domains,
// folded into their package -- dram belongs to the socket that drives it),
// and map every CPU to its package through sysfs topology.
bool CpuMeter::Impl::discover() {
    const char* root = "/sys/class/powercap";
    DIR* d = opendir(root);
    if (!d) return false;
    std::vector<std::string> names;
    while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "intel-rapl:", 11) == 0) names.emplace_back(e->d_name);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    // Packages first ("intel-rapl:N"), then sub-domains ("intel-rapl:N:M").
    for (const auto& n : names) {
        const std::string base = std::string(root) + "/" + n;
        const std::string kind = slurp((base + "/name").c_str());
        const bool is_sub = std::count(n.begin(), n.end(), ':') == 2;
        if (is_sub) continue;
        if (kind.rfind("package-", 0) != 0) continue;
        Package p;
        p.id          = std::atoi(kind.c_str() + 8);
        p.dir_idx     = std::atoi(n.c_str() + 11);
        p.energy_path = base + "/energy_uj";
        std::uint64_t v = 0;
        if (!read_u64(p.energy_path, v)) {
            // Root-only counter and no udev rule on this host: say so once,
            // and meter nothing rather than something wrong.
            if (!warned_unreadable) {
                spdlog::warn("[cpu-meter] {} is not readable by this user; CPU energy "
                             "will not be recorded (install the udev rule that makes "
                             "energy_uj 0444)", p.energy_path);
                warned_unreadable = true;
            }
            continue;
        }
        (void)read_u64(base + "/max_energy_range_uj", p.max_range_uj);
        // The configured cap: constraint whose name is long_term. Absent on
        // AMD through this driver; the observed maximum stands in then.
        for (int c = 0; c < 4; ++c) {
            const std::string cn = slurp((base + "/constraint_" + std::to_string(c) + "_name").c_str());
            if (cn.rfind("long_term", 0) == 0) {
                std::uint64_t uw = 0;
                if (read_u64(base + "/constraint_" + std::to_string(c) + "_power_limit_uw", uw) && uw > 0)
                    p.pl1_w = static_cast<int>(uw / 1'000'000);
            }
        }
        pkgs.push_back(std::move(p));
    }
    for (const auto& n : names) {
        if (std::count(n.begin(), n.end(), ':') != 2) continue;
        const std::string base = std::string(root) + "/" + n;
        // "intel-rapl:N:M" -> parent N
        const int parent = std::atoi(n.c_str() + 11);
        // Only DRAM is a domain of its own, additive to the package. Intel's
        // and AMD's other sub-domains -- core, uncore, psys-less parts -- are
        // SUBSETS of the package counter, and folding one in counts its
        // energy twice (measured on sucrose's 5800X: package + core).
        if (slurp((base + "/name").c_str()).rfind("dram", 0) != 0) continue;
        for (auto& p : pkgs) {
            if (p.dir_idx != parent) continue;
            std::uint64_t v = 0;
            const std::string ep = base + "/energy_uj";
            if (!read_u64(ep, v)) continue;
            std::uint64_t mr = 0;
            (void)read_u64(base + "/max_energy_range_uj", mr);
            p.sub_energy_paths.push_back(ep);
            p.sub_max_range_uj.push_back(mr);
            p.last_sub_uj.push_back(0);
        }
    }
    if (pkgs.empty()) return false;

    // cpu -> package index. sysfs physical_package_id is the socket number,
    // which is what RAPL's package-N names.
    const long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    pkg_of_cpu.assign(static_cast<std::size_t>(std::max(1L, ncpu)), -1);
    for (long c = 0; c < ncpu; ++c) {
        std::uint64_t phys = 0;
        if (!read_u64("/sys/devices/system/cpu/cpu" + std::to_string(c) +
                      "/topology/physical_package_id", phys)) continue;
        for (std::size_t i = 0; i < pkgs.size(); ++i)
            if (pkgs[i].id == static_cast<int>(phys)) pkg_of_cpu[static_cast<std::size_t>(c)] = static_cast<int>(i);
    }
    std::string desc;
    for (const auto& p : pkgs)
        desc += spdlog::fmt_lib::format("{}pkg{}(pl1={}W, dram={})", desc.empty() ? "" : " ",
                                        p.id, p.pl1_w, p.sub_energy_paths.size());
    spdlog::info("[cpu-meter] metering {} package(s): {} ; {} cpus mapped; tick {} ms",
                 pkgs.size(), desc, ncpu, kTickMs);
    return true;
}

bool CpuMeter::start() {
    static std::mutex start_mu;
    std::lock_guard<std::mutex> lk(start_mu);
    if (impl_->running.load()) return true;
    impl_->pkgs.clear();
    if (!impl_->discover()) {
        spdlog::info("[cpu-meter] no readable RAPL package on this host; CPU energy off");
        return false;
    }
    impl_->stop.store(false);
    impl_->running.store(true);
    impl_->th = std::thread([this] { impl_->loop(); });
    return true;
}

void CpuMeter::stop() {
    if (!impl_->running.load()) return;
    impl_->stop.store(true);
    if (impl_->th.joinable()) impl_->th.join();
    impl_->running.store(false);
}

void CpuMeter::Impl::loop() {
    std::uint64_t failures = 0;
    while (!stop.load(std::memory_order_acquire)) {
        try { tick(); }
        catch (const std::exception& e) {
            // A failing tick meters nothing (every query answers nullopt for
            // the span) and must not take the daemon or the log with it.
            if (++failures <= 3 || (failures % 1000) == 0)
                spdlog::warn("[cpu-meter] tick failed ({}x): {}", failures, e.what());
        } catch (...) {
            if (++failures <= 3 || (failures % 1000) == 0)
                spdlog::warn("[cpu-meter] tick failed ({}x): unknown exception", failures);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kTickMs));
    }
}

// ONE TICK. Read every package's counter; walk every thread; split each
// package's dynamic energy among the stages that ran on it.
void CpuMeter::Impl::tick() {
    const std::int64_t now = wall_now_ms();
    const std::int64_t dt  = last_tick_ms ? now - last_tick_ms : 0;
    last_tick_ms = now;
    // One lock for the whole tick: the package running state (floor, max) is
    // read by power_cap_w() and snapshot() from other threads, and the walk
    // is a few milliseconds. reg_mu is taken briefly INSIDE this; Scope
    // takes the two separately, never nested, so there is no inversion.
    std::lock_guard<std::mutex> lk(data_mu);

    // 1. Package energy this tick, wrap-aware, dram folded in.
    std::vector<std::uint64_t> duj(pkgs.size(), 0);   // RAPL counts microjoules; keep them
    std::vector<std::uint32_t> tick_mw(pkgs.size(), 0);
    for (std::size_t i = 0; i < pkgs.size(); ++i) {
        Package& p = pkgs[i];
        std::uint64_t cur = 0;
        if (!read_u64(p.energy_path, cur)) { p.primed = false; continue; }   // re-prime on the next read
        std::uint64_t d_uj = 0;
        if (p.primed) {
            d_uj = cur >= p.last_uj ? cur - p.last_uj
                                    : cur + (p.max_range_uj > p.last_uj ? p.max_range_uj - p.last_uj : 0);
        }
        p.last_uj = cur;
        for (std::size_t s = 0; s < p.sub_energy_paths.size(); ++s) {
            std::uint64_t sc = 0;
            if (!read_u64(p.sub_energy_paths[s], sc)) continue;
            if (p.primed) {
                d_uj += sc >= p.last_sub_uj[s] ? sc - p.last_sub_uj[s]
                        : sc + (p.sub_max_range_uj[s] > p.last_sub_uj[s] ? p.sub_max_range_uj[s] - p.last_sub_uj[s] : 0);
            }
            p.last_sub_uj[s] = sc;
        }
        if (!p.primed || dt <= 0) { p.primed = true; continue; }
        // PLAUSIBILITY. A counter that jumped -- suspend/resume, a driver
        // reload, a wrap the range file lied about -- reads as a package
        // drawing kilowatts for one tick, and that tick would land on some
        // stage as a fiction. Anything above 4x the configured cap (or 2 kW
        // where no cap is exposed) is dropped, not attributed.
        {
            const std::uint64_t cap_mw  = p.pl1_w > 0 ? std::uint64_t(p.pl1_w) * 4000 : 2'000'000;
            const std::uint64_t mean_mw = d_uj / static_cast<std::uint64_t>(dt);   // uJ/ms == mW
            if (mean_mw > cap_mw) {
                static std::atomic<std::uint64_t> glitches{0};
                const auto n = ++glitches;
                if (n <= 3 || (n % 1000) == 0)
                    spdlog::warn("[cpu-meter] pkg{} counter jumped ({} W over {} ms); "
                                 "tick dropped", p.id, mean_mw / 1000, dt);
                continue;
            }
        }
        duj[i] = d_uj;
        // Mean draw this tick, for the floor and the observed maximum. uJ/ms
        // is exactly mW, no scaling either way.
        const std::uint32_t mw = static_cast<std::uint32_t>(duj[i] / static_cast<std::uint64_t>(dt));
        tick_mw[i] = mw;
        p.observed_max_mw = std::max(p.observed_max_mw, mw);
    }
    if (dt <= 0) return;
    // A tick that arrives late -- the sampler starved for seconds -- still
    // primes the counters (above) but attributes nothing: dyn_uj x ns grows
    // as dt^2 and a multi-minute gap would overflow the split below, and a
    // whole gap's energy landing on whoever happens to be running at its end
    // is not attribution anyway. That window is unmetered, honestly.
    // The thread walk still runs on a late tick -- it is what re-primes every
    // thread's on-CPU baseline, exactly as the package counters were re-primed
    // above. Returning before it left those baselines stale across the gap,
    // and the recovery tick then split its own 200 ms of energy by ratios
    // built from minutes of old on-CPU time.
    constexpr std::int64_t kMaxAttributableTickMs = 5000;
    const bool attribute = dt <= kMaxAttributableTickMs;
    if (!attribute) {
        static std::atomic<std::uint64_t> late{0};
        const auto n = ++late;
        if (n <= 3 || (n % 1000) == 0)
            spdlog::warn("[cpu-meter] tick {} ms late ({}x); its energy is left unattributed", dt, n);
    }

    // 2. Registration snapshot, then the thread walk.
    std::unordered_map<int, std::string> owner;
    {
        std::lock_guard<std::mutex> lk(reg_mu);
        for (const auto& [tid, keys] : reg)
            if (!keys.empty()) owner.emplace(tid, keys.back());
    }
    ++gen;
    // owned[pkg][key] ns. Unowned (pool) time is not tallied: it is not
    // attributed on its own -- it rides with the owners' shares, per the model.
    std::vector<std::unordered_map<std::string, std::uint64_t>> owned(pkgs.size());
    std::vector<std::uint64_t> owned_total(pkgs.size(), 0);
    if (DIR* d = opendir("/proc/self/task")) {
        char path[128];
        while (dirent* e = readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
            const int tid = std::atoi(e->d_name);
            std::snprintf(path, sizeof path, "/proc/self/task/%d/stat", tid);
            const std::string st = slurp(path);
            if (st.empty()) continue;   // thread exited between readdir and here
            // Field 39 (processor) and fields 14/15 (utime/stime, clock ticks),
            // counted from 1; comm may hold spaces, so tokenise after the last
            // ')' where field 3 begins.
            int cpu = -1;
            std::uint64_t utime = 0, stime = 0;
            if (const auto rp = st.rfind(')'); rp != std::string::npos) {
                int field = 3; const char* s = st.c_str() + rp + 1;
                while (*s) {
                    while (*s == ' ') ++s;
                    if (!*s) break;
                    if (field == 14) utime = std::strtoull(s, nullptr, 10);
                    else if (field == 15) stime = std::strtoull(s, nullptr, 10);
                    else if (field == 39) { cpu = std::atoi(s); break; }
                    while (*s && *s != ' ') ++s;
                    ++field;
                }
            }
            // On-CPU time: schedstat (nanoseconds, needs CONFIG_SCHED_INFO)
            // when the kernel has it; utime+stime in clock ticks (10 ms) when
            // it does not -- coarser at a 200 ms tick, still the right shape.
            std::uint64_t oncpu = 0;
            bool from_schedstat = false;
            std::snprintf(path, sizeof path, "/proc/self/task/%d/schedstat", tid);
            if (const std::string ss = slurp(path); !ss.empty()) {
                oncpu = std::strtoull(ss.c_str(), nullptr, 10);
                from_schedstat = true;
            } else {
                static const std::uint64_t ns_per_tick =
                    1'000'000'000ULL / static_cast<std::uint64_t>(std::max(1L, sysconf(_SC_CLK_TCK)));
                oncpu = (utime + stime) * ns_per_tick;
            }
            ThreadSeen& t = threads[tid];
            const std::uint64_t dns = t.primed && t.from_schedstat == from_schedstat && oncpu >= t.oncpu_ns
                                          ? oncpu - t.oncpu_ns : 0;
            t.oncpu_ns = oncpu; t.primed = true; t.from_schedstat = from_schedstat; t.seen_gen = gen;
            if (dns == 0 || cpu < 0 || static_cast<std::size_t>(cpu) >= pkg_of_cpu.size()) continue;
            const int pi = pkg_of_cpu[static_cast<std::size_t>(cpu)];
            if (pi < 0) continue;
            if (auto o = owner.find(tid); o != owner.end()) {
                owned[static_cast<std::size_t>(pi)][o->second] += dns;
                owned_total[static_cast<std::size_t>(pi)] += dns;
            }
        }
        closedir(d);
    }
    // Forget threads that no longer exist.
    for (auto it = threads.begin(); it != threads.end();)
        it = it->second.seen_gen == gen ? std::next(it) : threads.erase(it);
    if (!attribute) {
        // Baselines re-primed; the gap's energy stays unattributed. Every live
        // series gets a flat point at now and a gap marker, so a window inside
        // the gap answers "unmetered" rather than a slice of the recovery
        // tick's energy interpolated across it.
        for (auto& [key, s] : series) {
            if (s.live_scopes <= 0) continue;
            s.pts.emplace_back(now, s.cum_uj);
            if (s.pts.size() > kSeriesCap)
                s.pts.erase(s.pts.begin(), s.pts.begin() + (s.pts.size() - kSeriesCap));
            // Consecutive late ticks are ONE gap: extend the last marker when
            // it touches, so a window straddling two late ticks is still seen
            // as unmetered, and the list stays as short as the stall count.
            if (!s.gaps.empty() && s.gaps.back().second >= now - dt) s.gaps.back().second = now;
            else s.gaps.emplace_back(now - dt, now);
            // Gaps live exactly as long as the points that could be queried
            // across them: once the point history has moved past a gap, no
            // window can land inside it, and it goes. Same horizon, so a
            // remembered point never has a forgotten gap.
            while (!s.gaps.empty() && s.gaps.front().second < s.pts.front().first) s.gaps.erase(s.gaps.begin());
        }
        return;
    }

    // 2b. THE IDLE FLOOR, per package: the median of trailing one-second
    // mean draws taken over seconds when NO stage was running on that
    // package -- the socket's operating idle with the daemon up (its pollers,
    // asio, the meter itself), which is what a stage should be charged
    // against. Measured, not assumed, and it adapts. Not a minimum, and not
    // per tick: the counter reads coarsely against a 200 ms tick, and the
    // packages genuinely dip into deep C-states (15 W on a socket that
    // operates at 45) when everything goes quiet -- a minimum takes that dip
    // as idle and charges every later stage the wake-up. If a package is
    // never idle the median is over whatever quiet seconds it last had.
    // Until the floor exists everything is idle: in the first seconds after
    // start nothing is attributed rather than everything.
    for (std::size_t i = 0; i < pkgs.size(); ++i) {
        Package& p = pkgs[i];
        if (duj[i] == 0 && tick_mw[i] == 0) continue;
        ++p.ticks;
        if (p.ticks <= kWarmupTicks) { if (p.floor_mw == 0) p.floor_mw = tick_mw[i]; continue; }
        if (owned_total[i] == 0) {
            p.sec_acc_mw += tick_mw[i]; ++p.sec_n;
            if (p.sec_n >= 5) {
                p.sec_means_mw.push_back(static_cast<std::uint32_t>(p.sec_acc_mw / p.sec_n));
                p.sec_acc_mw = 0; p.sec_n = 0;
                if (p.sec_means_mw.size() > kFloorSecs) p.sec_means_mw.pop_front();
                std::vector<std::uint32_t> sorted(p.sec_means_mw.begin(), p.sec_means_mw.end());
                std::sort(sorted.begin(), sorted.end());
                p.floor_mw = sorted[sorted.size() / 2];
            }
        } else if (p.sec_n > 0) {
            // A busy tick breaks the quiet second; start the next one clean.
            p.sec_acc_mw = 0; p.sec_n = 0;
        }
        if (p.floor_mw == 0) p.floor_mw = tick_mw[i];
    }

    // 3. Attribution, per package.
    __extension__ typedef unsigned __int128 u128;
    for (std::size_t i = 0; i < pkgs.size(); ++i) {
        const Package& p = pkgs[i];
        // mW x ms is uJ, so the floor converts with no scaling at all.
        const std::uint64_t floor_uj = static_cast<std::uint64_t>(p.floor_mw) * static_cast<std::uint64_t>(dt);
        const std::uint64_t dyn_uj   = duj[i] > floor_uj ? duj[i] - floor_uj : 0;
        idle_uj += std::min(duj[i], floor_uj);
        if (owned_total[i] == 0 || dyn_uj == 0) { unattributed_uj += dyn_uj; continue; }
        // Unowned time on this package rides with the owned shares: it is
        // the pool work the owned runners drove. Only the SPLIT among owners
        // uses the ratio; every dynamic mJ on the package lands somewhere.
        for (const auto& [key, ns] : owned[i]) {
            // 128-bit intermediate, and it is LOAD-BEARING at microjoule
            // scale: a 200 ms tick is ~1e13, but the worst case the dt bound
            // still admits -- a 5 s tick at the 2 kW plausibility ceiling,
            // 1e10 uJ, times 5e9 ns -- is ~5e19, past uint64's 1.8e19. The
            // quotient is bounded by dyn_uj, so the cast back is safe.
            const std::uint64_t share_uj = static_cast<std::uint64_t>(
                (static_cast<u128>(dyn_uj) * ns) / owned_total[i]);
            Series& s = series[key];
            s.cum_uj += share_uj;
            s.touched_pkgs |= (1u << (i & 31));
            attributed_uj += share_uj;
        }
    }
    // 4. A point per live series this tick (even a zero-growth one, so a
    // window inside a quiet stage still interpolates), and pruning.
    for (auto it = series.begin(); it != series.end();) {
        Series& s = it->second;
        if (s.live_scopes > 0 || s.ended_at_ms == 0 || now - s.ended_at_ms < kRetainMs) {
            if (s.live_scopes > 0) {
                s.pts.emplace_back(now, s.cum_uj);
                if (s.pts.size() > kSeriesCap) s.pts.erase(s.pts.begin(), s.pts.begin() + (s.pts.size() - kSeriesCap));
                while (!s.gaps.empty() && s.gaps.front().second < s.pts.front().first) s.gaps.erase(s.gaps.begin());
            }
            ++it;
        } else {
            it = series.erase(it);
        }
    }
}

// --- registration ---------------------------------------------------------

CpuMeter::Scope::Scope(std::string key) : key_(std::move(key)) {
    CpuMeter& m = CpuMeter::instance();
    if (!m.active() || key_.empty()) return;
    tid_ = static_cast<int>(::syscall(SYS_gettid));
    {
        std::lock_guard<std::mutex> lk(m.impl_->reg_mu);
        m.impl_->reg[tid_].push_back(key_);
    }
    {
        std::lock_guard<std::mutex> lk(m.impl_->data_mu);
        Series& s = m.impl_->series[key_];
        // A stage can prepare on the CPU and then run on a GPU, or retry,
        // before the earlier timing event reaches its subscriber. Retain the
        // cumulative history: the close/open anchors delimit the idle gap and
        // timestamped queries still recover each earlier execution's share.
        ++s.live_scopes;
        s.ended_at_ms = 0;
        // Anchor the series at registration so a window that begins now
        // interpolates from a real point rather than from the first tick.
        s.pts.emplace_back(wall_now_ms(), s.cum_uj);
    }
    armed_ = true;
}

CpuMeter::Scope::~Scope() {
    if (!armed_) return;
    CpuMeter& m = CpuMeter::instance();
    {
        std::lock_guard<std::mutex> lk(m.impl_->reg_mu);
        auto it = m.impl_->reg.find(tid_);
        if (it != m.impl_->reg.end()) {
            auto& keys = it->second;
            for (auto k = keys.rbegin(); k != keys.rend(); ++k)
                if (*k == key_) { keys.erase(std::next(k).base()); break; }
            if (keys.empty()) m.impl_->reg.erase(it);
        }
    }
    {
        std::lock_guard<std::mutex> lk(m.impl_->data_mu);
        auto it = m.impl_->series.find(key_);
        if (it != m.impl_->series.end()) {
            Series& s = it->second;
            if (--s.live_scopes <= 0) {
                s.live_scopes = 0;
                s.ended_at_ms = wall_now_ms();
                s.pts.emplace_back(s.ended_at_ms, s.cum_uj);   // close the series
            }
        }
    }
}

// --- queries --------------------------------------------------------------

std::optional<std::int64_t>
CpuMeter::energy_uj_between(const std::string& key, std::int64_t start_ms,
                             std::int64_t end_ms) const {
    if (!active() || end_ms <= start_ms) return std::nullopt;
    std::lock_guard<std::mutex> lk(impl_->data_mu);
    auto it = impl_->series.find(key);
    if (it == impl_->series.end()) return std::nullopt;
    const auto& pts = it->second.pts;
    if (pts.size() < 2) return std::nullopt;
    // No overlap between the window and the series: unknown, not zero.
    if (end_ms <= pts.front().first || start_ms >= pts.back().first) return std::nullopt;
    // Wholly inside a late-tick gap: unmetered, not zero.
    for (const auto& [g0, g1] : it->second.gaps)
        if (start_ms >= g0 && end_ms <= g1) return std::nullopt;
    auto cum_at = [&](std::int64_t t) -> std::uint64_t {
        if (t <= pts.front().first) return pts.front().second;
        if (t >= pts.back().first)  return pts.back().second;
        // First point at or after t.
        auto hi = std::lower_bound(pts.begin(), pts.end(), t,
                                   [](const auto& p, std::int64_t v) { return p.first < v; });
        if (hi == pts.begin()) return hi->second;
        auto lo = std::prev(hi);
        const std::int64_t span = hi->first - lo->first;
        if (span <= 0) return hi->second;
        // Integer interpolation of the cumulative curve.
        return lo->second + (hi->second - lo->second) * static_cast<std::uint64_t>(t - lo->first)
                                / static_cast<std::uint64_t>(span);
    };
    const std::uint64_t a = cum_at(start_ms), b = cum_at(end_ms);
    // RAPL's own unit out; nothing rounded. A stage's CPU share is a few
    // watts, and at 3.6 W one mWh takes a full second -- in mWh every load
    // and finalize row read zero.
    return static_cast<std::int64_t>(b >= a ? b - a : 0);
}

int CpuMeter::power_cap_w(const std::string& key) const {
    if (!active()) return 0;
    // data_mu for the whole read: observed_max_mw is written by tick() under it.
    std::lock_guard<std::mutex> lk(impl_->data_mu);
    auto it = impl_->series.find(key);
    if (it == impl_->series.end()) return 0;
    const std::uint32_t mask = it->second.touched_pkgs;
    int w = 0;
    for (std::size_t i = 0; i < impl_->pkgs.size() && i < 32; ++i) {
        if (!(mask & (1u << i))) continue;
        const Package& p = impl_->pkgs[i];
        if (p.pl1_w > 0) w += p.pl1_w;
        else if (p.observed_max_mw > 0) w += static_cast<int>((p.observed_max_mw / 1000 + 9) / 10 * 10);
    }
    return w;
}

CpuMeter::Snapshot CpuMeter::snapshot() const {
    Snapshot s;
    if (!active()) return s;
    std::lock_guard<std::mutex> lk(impl_->data_mu);
    s.packages        = static_cast<int>(impl_->pkgs.size());
    s.attributed_uj   = impl_->attributed_uj;
    s.unattributed_uj = impl_->unattributed_uj;
    s.idle_uj         = impl_->idle_uj;
    for (const auto& p : impl_->pkgs)
        s.floors_w += spdlog::fmt_lib::format("{}pkg{}={}", s.floors_w.empty() ? "" : " ", p.id, p.floor_mw / 1000);
    return s;
}

}  // namespace foxburrow
