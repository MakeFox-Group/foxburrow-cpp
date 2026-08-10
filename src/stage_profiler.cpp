// stage_profiler.cpp — StageProfile journal. See the header for the contract.

#include "foxburrow/stage_profiler.hpp"

#include "foxburrow/cuda_arena.hpp"   // fb::lifetime_name for column names

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace foxburrow {

namespace {
using Clock = std::chrono::steady_clock;

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}
}  // namespace

struct StageProfiler::Impl {
    std::mutex mu;
    std::string dir;
    std::FILE* file = nullptr;
    std::string file_day;   // YYYYMMDD the open handle belongs to; roll daily

    struct Pending {
        StageProfileMeta meta;
        Clock::time_point t0;
    };
    // Step c: carve peaks stashed by the runner's bracket, consumed by the
    // next record() for the same (device, lane). Same key space as pending.
    std::unordered_map<std::uint64_t, std::size_t> carve_peak;
    // Keyed by device*64+lane; one stage per lane at a time by construction.
    std::unordered_map<std::uint64_t, Pending> pending;

    static std::uint64_t key(int device, std::uint32_t lane) {
        return static_cast<std::uint64_t>(device) * 64 + lane;
    }

    // Wall-clock day + timestamp. The journal is correlated with daemon logs
    // and the prod queue_stages table, both wall-clock.
    static void day_and_iso(std::string& day, std::string& iso) {
        const auto now = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
        localtime_r(&t, &tm);
        char d[16], i[32];
        std::strftime(d, sizeof d, "%Y%m%d", &tm);
        std::strftime(i, sizeof i, "%Y-%m-%dT%H:%M:%S", &tm);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            now.time_since_epoch()).count() % 1000;
        char full[40];
        std::snprintf(full, sizeof full, "%s.%03d", i, static_cast<int>(ms));
        day = d;
        iso = full;
    }

    // mu held. Opens/rolls the daily journal. Append mode: restarts and the
    // fleet backport share the same day file safely (O_APPEND line writes).
    std::FILE* handle(const std::string& day) {
        if (file != nullptr && day == file_day) return file;
        if (file != nullptr) { std::fclose(file); file = nullptr; }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            spdlog::warn("[profiler] cannot create {}: {}", dir, ec.message());
            return nullptr;
        }
        const std::string path = dir + "/stage_profiles-" + day + ".jsonl";
        file = std::fopen(path.c_str(), "a");
        if (file == nullptr) {
            spdlog::warn("[profiler] cannot open {} for append", path);
            return nullptr;
        }
        file_day = day;
        spdlog::info("[profiler] journal -> {}", path);
        return file;
    }
};

StageProfiler& StageProfiler::instance() {
    static StageProfiler p;
    return p;
}

StageProfiler::Impl& StageProfiler::impl() {
    static Impl i;
    return i;
}

void StageProfiler::set_directory(std::string dir) {
    Impl& s = impl();
    std::lock_guard<std::mutex> lk(s.mu);
    s.dir = std::move(dir);
}

void StageProfiler::begin_stage(int device, std::uint32_t lane,
                                StageProfileMeta meta) {
    Impl& s = impl();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.dir.empty()) return;
    s.pending[Impl::key(device, lane)] = Impl::Pending{std::move(meta), Clock::now()};
}

void StageProfiler::stash_carve_peak(int device, std::uint32_t lane,
                                     std::size_t bytes) {
    Impl& s = impl();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.dir.empty()) return;
    s.carve_peak[Impl::key(device, lane)] = bytes;
}

void StageProfiler::record(int device, std::uint32_t lane,
                           const StageProfileMeasured& m, bool oom_failed) {
    Impl& s = impl();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.dir.empty()) return;
    std::size_t carve = 0;
    if (auto cit = s.carve_peak.find(Impl::key(device, lane));
        cit != s.carve_peak.end()) {
        carve = cit->second;
        s.carve_peak.erase(cit);
    }
    // Step c's flip criterion, SCORED (the watermark twin of [map-ab]): the
    // two peaks agree when the Tracer's exceeds the carve peak by no more
    // than the stock term (which the carve measure excludes by design) plus
    // slack for stock transients. Disagreement the other way — carve ABOVE
    // Tracer — is always anomalous. Summary every 64 scored rows.
    if (carve > 0 && m.live_peak > 0) {
        static std::atomic<std::uint64_t> scored{0}, agreed{0};
        const bool agree =
            carve <= m.live_peak &&
            m.live_peak - carve <= (64ull << 20) + m.live_peak / 20;
        agreed += agree ? 1 : 0;
        const auto n = ++scored;
        if (!agree)
            spdlog::warn("[peak-ab] DIVERGES dev={} lane={} tracer={}MiB "
                         "carve={}MiB", device, lane, m.live_peak >> 20,
                         carve >> 20);
        if ((n & 0x3Full) == 0)
            spdlog::info("[peak-ab] {}/{} stage peaks agree ({:.1f}%)",
                         agreed.load(), n, 100.0 * agreed.load() / n);
    }

    auto it = s.pending.find(Impl::key(device, lane));
    // A record with no begin is a bracket bug worth hearing about once, not a
    // reason to lose the measurement: emit with empty meta.
    Impl::Pending pend;
    if (it != s.pending.end()) {
        pend = std::move(it->second);
        s.pending.erase(it);
    } else {
        spdlog::debug("[profiler] dev={} lane={} record without begin", device, lane);
        pend.t0 = Clock::now();
    }
    const double dur_ms = std::chrono::duration<double, std::milli>(
                              Clock::now() - pend.t0).count();

    std::string day, iso;
    Impl::day_and_iso(day, iso);
    std::FILE* f = s.handle(day);
    if (f == nullptr) return;

    std::ostringstream row;
    row << "{\"ts\":\"" << iso << "\""
        << ",\"stage\":\"" << json_escape(pend.meta.stage) << "\""
        << ",\"model\":\"" << json_escape(pend.meta.model) << "\""
        << ",\"family\":\"" << json_escape(pend.meta.family) << "\""
        << ",\"dev\":" << device << ",\"lane\":" << lane
        << ",\"pixels\":" << pend.meta.pixels
        << ",\"edge\":" << pend.meta.edge
        << ",\"dur_ms\":" << static_cast<std::uint64_t>(dur_ms)
        << ",\"oom\":" << (oom_failed ? "true" : "false")
        << ",\"live_peak\":" << m.live_peak
        << ",\"live_peak_carve\":" << (m.live_peak_carve ? m.live_peak_carve : carve)
        << ",\"extent\":" << m.extent
        << ",\"trapped_peak\":" << m.trapped_peak
        << ",\"residual\":" << m.residual_bytes
        << ",\"residual_blocks\":" << m.residual_blocks
        << ",\"allocs\":" << m.allocs << ",\"frees\":" << m.frees;
    for (int i = 0; i < m.lifetime_count && i < 8; ++i) {
        if (m.by_lifetime[i] == 0) continue;
        row << ",\"" << fb::lifetime_name(static_cast<fb::Lifetime>(i))
            << "\":" << m.by_lifetime[i];
    }
    row << "}\n";

    const std::string line = row.str();
    std::fwrite(line.data(), 1, line.size(), f);
    std::fflush(f);
}

void StageProfiler::record_host(std::uint64_t mem_total, std::uint64_t mem_available,
                                std::uint64_t swap_free, std::uint64_t vm_rss,
                                std::uint64_t vm_hwm, std::uint64_t refaults_delta,
                                std::uint64_t swapin_delta,
                                std::uint64_t swapout_delta,
                                const std::string& consumers_json) {
    Impl& s = impl();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.dir.empty()) return;
    std::string day, iso;
    Impl::day_and_iso(day, iso);
    std::FILE* f = s.handle(day);
    if (f == nullptr) return;
    std::ostringstream row;
    row << "{\"ts\":\"" << iso << "\",\"stage\":\"host\""
        << ",\"mem_total\":" << mem_total
        << ",\"mem_available\":" << mem_available
        << ",\"swap_free\":" << swap_free
        << ",\"vm_rss\":" << vm_rss
        << ",\"vm_hwm\":" << vm_hwm
        << ",\"refaults\":" << refaults_delta
        << ",\"swapin\":" << swapin_delta
        << ",\"swapout\":" << swapout_delta;
    if (!consumers_json.empty()) row << ",\"consumers\":" << consumers_json;
    row << "}\n";
    const std::string line = row.str();
    std::fwrite(line.data(), 1, line.size(), f);
    std::fflush(f);
}

}  // namespace foxburrow
