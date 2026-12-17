#include "foxburrow/pixel_profiles.hpp"
#include "foxburrow/profile_store.hpp"
#include "foxburrow/owned_tasks.hpp"
#include <spdlog/spdlog.h>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace foxburrow {
namespace {
// The profile store, served as an immutable SNAPSHOT that callers only
// read. NOTHING on a caller thread ever parses: the 2026-08-26 prod
// outage was this cache's 60 s expiry re-parsing a 122 MB journal with
// nlohmann INLINE — under the DISPATCHER LOCK via
// worker_family_pixel_ceiling_locked — so every admission, stage start,
// demand advertisement and HTTP status blocked for the parse, every
// minute, fleet-wide (maltose runs this same code and lost 3 of 9 cards'
// advertisements to it; glucose stages billed whole walls as
// contention). Refresh runs on an owned background task,
// single-flight, and INCREMENTALLY: per-file byte offsets, only newly
// appended lines ingested into a clone, then an atomic snapshot swap.
// A shrunk/removed file triggers one full off-thread rebuild.
struct ProfileCache {
    std::mutex mu;   // guards the snapshot pointer + refresh stamps ONLY
    std::shared_ptr<const planner::ProfileStore> snap;   // may be null pre-first-refresh
    std::chrono::steady_clock::time_point loaded{};
    std::atomic<bool> refreshing{false};
    // Refresher-thread-only state (no lock needed): bytes already ingested
    // per journal file.
    std::map<std::string, std::uintmax_t> offsets;
    OwnedTasks refresh_tasks;
};
ProfileCache& profiles() {
    static ProfileCache pc;
    return pc;
}

// Take the current snapshot (never blocks on parsing; null until the first
// background refresh lands) and kick a refresh if the snapshot is stale and
// none is in flight.
std::shared_ptr<const planner::ProfileStore> profile_snapshot() {
    ProfileCache& pc = profiles();
    std::shared_ptr<const planner::ProfileStore> out;
    bool kick = false;
    {
        std::lock_guard<std::mutex> lk(pc.mu);
        out = pc.snap;
        const auto now = std::chrono::steady_clock::now();
        if ((pc.snap == nullptr ||
             now - pc.loaded > std::chrono::seconds(60)) &&
            !pc.refreshing.exchange(true))
            kick = true;
    }
    if (kick) {
        try {
        pc.refresh_tasks.start([]() {
            ProfileCache& pc = profiles();
            try {
                namespace fs = std::filesystem;
                const std::string dir = "data/profiles";
                // Detect shrink/removal → full rebuild; else incremental.
                bool full = false;
                std::map<std::string, std::uintmax_t> sizes;
                std::error_code ec;
                for (const auto& e : fs::directory_iterator(dir, ec)) {
                    if (!e.is_regular_file()) continue;
                    sizes[e.path().string()] = e.file_size();
                }
                for (const auto& [p, off] : pc.offsets)
                    if (sizes.count(p) == 0 || sizes[p] < off) { full = true; break; }
                std::shared_ptr<planner::ProfileStore> next;
                if (full || pc.offsets.empty()) {
                    next = std::make_shared<planner::ProfileStore>();
                    next->load_directory(dir);
                    pc.offsets.clear();
                    for (const auto& [p, sz] : sizes) pc.offsets[p] = sz;
                } else {
                    // Clone the current aggregates, ingest only new bytes.
                    {
                        std::lock_guard<std::mutex> lk(pc.mu);
                        next = pc.snap
                                   ? std::make_shared<planner::ProfileStore>(*pc.snap)
                                   : std::make_shared<planner::ProfileStore>();
                    }
                    for (const auto& [p, sz] : sizes) {
                        auto& off = pc.offsets[p];   // 0 for a new file
                        if (sz <= off) continue;
                        std::ifstream f(p);
                        if (!f) continue;
                        f.seekg(static_cast<std::streamoff>(off));
                        std::string line;
                        while (std::getline(f, line))
                            if (!line.empty()) (void)next->ingest_line(line);
                        off = sz;
                    }
                }
                next->seal();   // (before it is shared: lookups then read each series' figures)
                std::lock_guard<std::mutex> lk(pc.mu);
                pc.snap   = std::move(next);
                pc.loaded = std::chrono::steady_clock::now();
            } catch (const std::exception& e) {
                spdlog::warn("[ws-learn] profile refresh failed: {}", e.what());
            } catch (...) {}
            pc.refreshing.store(false, std::memory_order_release);
        });
        } catch (const std::exception& e) {
            profiles().refreshing.store(false);   // or refresh is disabled for the process life
            spdlog::warn("[plan] profile refresh thread could not start: {}", e.what());
        }
    }
    return out;
}

}  // namespace

std::size_t measured_feasible_pixels(const char* family,
                                             std::size_t budget_bytes) {
    if (family == nullptr || budget_bytes == 0) return 0;
    const auto store = profile_snapshot();
    if (store == nullptr) return 0;   // no data yet: formula ceiling stands
    return store->max_feasible_pixels(family, budget_bytes);
}

}  // namespace foxburrow
