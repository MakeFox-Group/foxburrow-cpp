// profile_store.cpp — ProfileStore. See the header for the contract.

#include "foxburrow/profile_store.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>

namespace foxburrow::planner {

namespace {

std::uint64_t percentile(std::vector<std::uint64_t> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const auto idx = static_cast<std::size_t>(p * static_cast<double>(v.size() - 1));
    return v[idx];
}

}  // namespace

std::uint32_t ProfileStore::bucket_of(std::size_t pixels) noexcept {
    // Quarter-megapixel steps; bucket 0 is "no geometry" (text encode,
    // finalize — stages whose working set does not scale with pixels).
    constexpr std::size_t kStep = 262144;
    return static_cast<std::uint32_t>((pixels + kStep - 1) / kStep);
}

bool ProfileStore::ingest_line(const std::string& line) {
    if (line.empty() || line.front() != '{') return false;
    nlohmann::json j = nlohmann::json::parse(line, nullptr, /*throw=*/false);
    if (j.is_discarded() || !j.is_object()) return false;

    const std::string stage = j.value("stage", "");
    if (stage.empty() || stage == "host") return false;
    // Fleet rows carry torch_alloc_peak instead of live_peak. Both are
    // working-set ceilings for their own environment, but they are different
    // measurements (per-lane fb-trace vs per-device torch peaks) and must not
    // land in one series — fleet rows go under a "fleet:" key space, and
    // lookup() consults it only when the native key has no samples.
    bool fleet = false;
    // THE STEP-C FLIP: prefer the shadow Ledger's carve-domain peak when a
    // row carries one — reservations are against the carve, and the carve
    // measure excludes the constant stock term the Tracer folds in (verified
    // tracking exactly, delta explained: cuda_allocator.cpp:730/:769 stock
    // paths). Rows without the field — all history, fleet rows — keep their
    // original peaks untouched by construction.
    std::uint64_t peak = j.value("live_peak_carve", std::uint64_t{0});
    if (peak == 0) peak = j.value("live_peak", std::uint64_t{0});
    if (peak == 0) {
        peak  = j.value("torch_alloc_peak", std::uint64_t{0});
        fleet = true;
    }
    if (peak == 0) return false;

    const std::string family = j.value("family", "");
    const auto pixels        = j.value("pixels", std::uint64_t{0});
    const auto dur           = j.value("dur_ms", std::uint64_t{0});

    const std::string key = (fleet ? std::string("fleet:") : std::string()) +
                            family + '/' + stage + '/' +
                            std::to_string(bucket_of(pixels));
    Series& s = by_key_[key];
    if (s.live_peak.size() < kMaxSamples) {
        s.live_peak.push_back(peak);
        s.dur_ms.push_back(dur);
    } else {
        s.live_peak[s.next] = peak;
        s.dur_ms[s.next]    = dur;
        s.next = (s.next + 1) % kMaxSamples;
    }
    ++s.count;
    ++total_;
    return true;
}

std::size_t ProfileStore::load_directory(const std::string& dir) {
    std::size_t landed = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        const auto name = e.path().filename().string();
        if (name.rfind("stage_profiles-", 0) != 0) continue;
        if (e.path().extension() != ".jsonl") continue;
        std::ifstream f(e.path());
        std::string line;
        while (std::getline(f, line)) {
            if (ingest_line(line)) ++landed;
        }
    }
    return landed;
}

std::optional<ProfileStats>
ProfileStore::lookup(const std::string& stage, const std::string& family,
                     std::size_t pixels) const {
    const std::string key = family + '/' + stage + '/' +
                            std::to_string(bucket_of(pixels));
    auto it = by_key_.find(key);
    if (it == by_key_.end() || it->second.live_peak.empty()) {
        it = by_key_.find("fleet:" + key);
        if (it == by_key_.end() || it->second.live_peak.empty()) return std::nullopt;
    }
    ProfileStats st;
    st.count         = it->second.count;
    st.live_peak_p50 = percentile(it->second.live_peak, 0.50);
    st.live_peak_p95 = percentile(it->second.live_peak, 0.95);
    st.live_peak_max = *std::max_element(it->second.live_peak.begin(),
                                         it->second.live_peak.end());
    st.dur_ms_p50    = percentile(it->second.dur_ms, 0.50);
    return st;
}

std::optional<ProfileStats>
ProfileStore::lookup_any(const std::string& stage, const std::string& family) const {
    // Scan every bucket for this family/stage, native first then fleet, and
    // keep the largest p95 — a stage placed without geometry must reserve for
    // the worst geometry it has ever been measured at.
    const std::string suffix = "/" + family + "/" + stage + "/";
    ProfileStats best{};
    bool found = false;
    for (const std::string prefix : {std::string(), std::string("fleet:")}) {
        for (const auto& [key, series] : by_key_) {
            // key is [fleet:]family/stage/bucket — match family/stage exactly.
            const std::string want = prefix + family + "/" + stage + "/";
            if (key.rfind(want, 0) != 0) continue;
            if (series.live_peak.empty()) continue;
            const auto p95 = percentile(series.live_peak, 0.95);
            if (!found || p95 > best.live_peak_p95) {
                best.live_peak_p95 = p95;
                best.live_peak_max = *std::max_element(series.live_peak.begin(),
                                                       series.live_peak.end());
                best.count         = series.count;
                found = true;
            }
        }
        if (found) break;   // native data wins; only fall to fleet if none
    }
    (void)suffix;
    if (!found) return std::nullopt;
    return best;
}

std::size_t ProfileStore::max_feasible_pixels(const std::string& family,
                                              std::uint64_t budget) const {
    // (stage/bucket) -> p95, native keyspace shadowing fleet.
    std::unordered_map<std::string, std::uint64_t> p95_of;
    for (const std::string prefix : {std::string(), std::string("fleet:")}) {
        const std::string want = prefix + family + "/";
        for (const auto& [key, series] : by_key_) {
            if (key.rfind(want, 0) != 0) continue;
            if (series.live_peak.empty()) continue;
            const std::string tail = key.substr(want.size());   // stage/bucket
            if (!prefix.empty() && p95_of.count(tail)) continue; // native won
            p95_of[tail] = percentile(series.live_peak, 0.95);
        }
    }
    // Worst stage per bucket.
    std::map<std::uint32_t, std::uint64_t> worst;   // ordered: monotone walk
    for (const auto& [tail, p95] : p95_of) {
        const auto slash = tail.rfind('/');
        if (slash == std::string::npos) continue;
        const std::uint32_t bucket = static_cast<std::uint32_t>(
            std::strtoul(tail.c_str() + slash + 1, nullptr, 10));
        if (bucket == 0) continue;                  // geometry-free stages
        auto& w = worst[bucket];
        w = std::max(w, p95);
    }
    // Largest bucket that fits AND has no smaller measured bucket that
    // doesn't: admission under an advertised N includes every job below N.
    std::uint32_t best = 0;
    for (const auto& [bucket, p95] : worst) {
        if (p95 > budget) break;
        best = bucket;
    }
    constexpr std::size_t kStep = 262144;
    return static_cast<std::size_t>(best) * kStep;
}

std::optional<ProfileStats>
ProfileStore::worst_for_family(const std::string& family) const {
    ProfileStats best{};
    bool found = false;
    for (const std::string prefix : {std::string(), std::string("fleet:")}) {
        const std::string want = prefix + family + "/";
        for (const auto& [key, series] : by_key_) {
            if (key.rfind(want, 0) != 0) continue;
            if (series.live_peak.empty()) continue;
            const auto p95 = percentile(series.live_peak, 0.95);
            if (!found || p95 > best.live_peak_p95) {
                best.live_peak_p95 = p95;
                best.live_peak_max = *std::max_element(series.live_peak.begin(),
                                                       series.live_peak.end());
                best.count         = series.count;
                found = true;
            }
        }
        if (found) break;
    }
    if (!found) return std::nullopt;
    return best;
}

}  // namespace foxburrow::planner
