// band_hint.cpp — see the header for why this exists.

#include "foxburrow/band_hint.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cctype>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace foxburrow {

namespace {

std::mutex& mu() { static std::mutex m; return m; }

std::filesystem::path& dir_ref() {
    static std::filesystem::path d;
    return d;
}

// In-process cache of what is on disk, so note() can skip the write when
// nothing moved. Also the read path for a card written earlier this run.
std::unordered_map<std::string, std::size_t>& seen() {
    static std::unordered_map<std::string, std::size_t> m;
    return m;
}

// A UUID is "GPU-c741bb0b-7a13-14bf-11ba-9086e1122a96". Keep it filesystem-safe
// without hashing it: the file is meant to be readable by a human debugging a
// carve, and a hash would hide which card it belongs to.
std::string safe(const std::string& uuid) {
    std::string s;
    s.reserve(uuid.size());
    for (const char c : uuid)
        s.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '-') ? c : '_');
    return s;
}

std::filesystem::path path_for(const std::string& uuid) {
    return dir_ref() / ("bandhint-" + safe(uuid) + ".txt");
}

// Only a move worth re-carving for. A weights band is aligned and sized in
// hundreds of MiB; rewriting the file because a p95 wobbled by a few hundred
// KiB would be pure disk churn for a number nobody can act on. Shared by
// every hint kind in this file (weights, admission, activation reserve,
// ctx overhead) — they all size things measured in hundreds of MiB.
constexpr std::size_t kWriteThreshold = 64ull << 20;

}  // namespace

void set_band_hint_dir(std::filesystem::path dir) {
    std::lock_guard<std::mutex> lk(mu());
    dir_ref() = std::move(dir);
}

std::string cuda_uuid_string(int device) {
    if (device < 0) return {};
    // cudaGetDeviceProperties, exactly as Gpus::init does — the two strings are
    // compared against the same [GPU-...] INI section names, so they must come
    // from the same source as well as the same formatter.
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device) != cudaSuccess) return {};
    // 8-4-4-4-12, the form nvidia-smi and the [GPU-...] INI sections use.
    static constexpr char kHex[] = "0123456789abcdef";
    const auto* b = reinterpret_cast<const unsigned char*>(&props.uuid.bytes[0]);
    std::string s = "GPU-";
    s.reserve(4 + 36);
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) s.push_back('-');
        s.push_back(kHex[(b[i] >> 4) & 0x0f]);
        s.push_back(kHex[b[i] & 0x0f]);
    }
    return s;
}

void band_hint_note(const std::string& gpu_uuid, std::size_t weights_bytes) {
    if (gpu_uuid.empty() || weights_bytes == 0) return;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return;            // not configured; stay silent
        auto& cur = seen()[gpu_uuid];
        const std::size_t delta = cur > weights_bytes ? cur - weights_bytes
                                                      : weights_bytes - cur;
        if (cur != 0 && delta < kWriteThreshold) return;
        cur = weights_bytes;
        p   = path_for(gpu_uuid);
    }
    // Temp-then-rename: a carve reading a half-written file would parse a
    // truncated number and size the band to it, which is worse than having no
    // hint at all.
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    const auto tmp = p.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return;
        f << weights_bytes << '\n';
        if (!f) return;
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return; }
    spdlog::info("[band-hint] {} weights working set = {} MiB (persisted)",
                 gpu_uuid, weights_bytes >> 20);
}

namespace {

std::unordered_map<std::string, AdmissionHint>& adm_seen() {
    static std::unordered_map<std::string, AdmissionHint> m;
    return m;
}

std::filesystem::path adm_path(const std::string& uuid, const std::string& fam) {
    return dir_ref() / ("admhint-" + safe(uuid) + "-" + safe(fam) + ".txt");
}

}  // namespace

void admission_hint_note(const std::string& gpu_uuid, const std::string& family,
                         AdmissionHint h) {
    if (gpu_uuid.empty() || family.empty() || h.per_model_bytes == 0) return;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return;
        auto& cur = adm_seen()[gpu_uuid + "/" + family];
        const auto moved = [](std::size_t a, std::size_t b) {
            return (a > b ? a - b : b - a) >= kWriteThreshold;
        };
        if (cur.per_model_bytes != 0 &&
            !moved(cur.per_model_bytes, h.per_model_bytes) &&
            !moved(cur.workspace_bytes, h.workspace_bytes)) return;
        cur = h;
        p   = adm_path(gpu_uuid, family);
    }
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    const auto tmp = p.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return;
        // VERSION TAG. v1 files were written with the card-total fallback in
        // planner_measured_working_set and hold garbage for any family with no
        // residency-ledger group: this fleet's own admhint-*-unknown.txt said
        // 25.8 GiB per-model. They are unreadable by the check in
        // admission_hint_get and are simply overwritten as each card relearns,
        // which is why nothing has to be deleted by hand on three hosts.
        f << "v2 " << h.per_model_bytes << ' ' << h.workspace_bytes << '\n';
        if (!f) return;
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return; }
    spdlog::info("[adm-hint] {} {} per-model {} MiB + workspace {} MiB (persisted)",
                 gpu_uuid, family, h.per_model_bytes >> 20, h.workspace_bytes >> 20);
}

AdmissionHint admission_hint_get(const std::string& gpu_uuid,
                                 const std::string& family) {
    if (gpu_uuid.empty() || family.empty()) return {};
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return {};
        if (const auto it = adm_seen().find(gpu_uuid + "/" + family);
            it != adm_seen().end())
            return it->second;
        p = adm_path(gpu_uuid, family);
    }
    std::ifstream f(p);
    if (!f) return {};
    // A v1 file (no tag, "<pm> <ws>") is discarded rather than parsed -- see
    // the write side. Reading one back would restore the 25.8 GiB per-model
    // hint this version exists to retire.
    std::string ver;
    unsigned long long pm = 0, ws = 0;
    f >> ver >> pm >> ws;
    if (!f || ver != "v2" || pm == 0) return {};
    AdmissionHint h{static_cast<std::size_t>(pm), static_cast<std::size_t>(ws)};
    std::lock_guard<std::mutex> lk(mu());
    adm_seen()[gpu_uuid + "/" + family] = h;
    return h;
}

namespace {
std::unordered_map<std::string, std::size_t>& act_seen() {
    static std::unordered_map<std::string, std::size_t> m;
    return m;
}
std::filesystem::path act_path(const std::string& uuid) {
    return dir_ref() / ("actreserve-" + safe(uuid) + ".txt");
}
}  // namespace

void activation_reserve_note(const std::string& gpu_uuid, std::size_t bytes) {
    if (gpu_uuid.empty() || bytes == 0) return;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return;
        auto& cur = act_seen()[gpu_uuid];
        // HIGH WATER ONLY. A reserve that shrinks on a quiet hour is a reserve
        // that is absent when the hires job it exists for arrives.
        //
        // cur IS THE PERSISTED VALUE, not a running maximum. Advancing it on
        // the skip path (as this did) makes the threshold compound: a figure
        // that grows by less than kWriteThreshold per sample walks cur up in
        // memory a step at a time and the comparison is ALWAYS against the
        // freshly-raised cur, so the write never fires and the file stays at
        // whatever it held hours ago. Measured on maltose cuda:6 (2026-08-25):
        // ctxoverhead pinned at 809 MiB while the live figure had crept to
        // 1163 MiB, so the next carve took 354 MiB too much and the card sat
        // at 93 MiB driver-free with FOREIGN DRIFT firing every 2 minutes.
        if (bytes <= cur + kWriteThreshold) return;
        cur = bytes;
        p   = act_path(gpu_uuid);
    }
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    const auto tmp = p.string() + ".tmp";
    { std::ofstream f(tmp, std::ios::trunc); if (!f) return; f << bytes << '\n'; if (!f) return; }
    std::filesystem::rename(tmp, p, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return; }
    spdlog::info("[band-hint] {} activation reserve = {} MiB (persisted)",
                 gpu_uuid, bytes >> 20);
}

namespace {
std::unordered_map<std::string, std::size_t>& ctx_seen() {
    static std::unordered_map<std::string, std::size_t> m;
    return m;
}
std::filesystem::path ctx_path(const std::string& uuid) {
    return dir_ref() / ("ctxoverhead-" + safe(uuid) + ".txt");
}
}  // namespace

void ctx_overhead_note(const std::string& gpu_uuid, std::size_t bytes) {
    if (gpu_uuid.empty() || bytes == 0) return;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return;
        auto& cur = ctx_seen()[gpu_uuid];
        // HIGH WATER ONLY — same reasoning as the activation reserve: an
        // overhead figure that shrinks on a quiet hour is one that is absent
        // when the family that grows the context next loads. And cur is the
        // PERSISTED value, never a running max — see activation_reserve_note
        // for the compounding-threshold failure that costs.
        if (bytes <= cur + kWriteThreshold) return;
        cur = bytes;
        p   = ctx_path(gpu_uuid);
    }
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    const auto tmp = p.string() + ".tmp";
    { std::ofstream f(tmp, std::ios::trunc); if (!f) return; f << bytes << '\n'; if (!f) return; }
    std::filesystem::rename(tmp, p, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return; }
    spdlog::info("[band-hint] {} driver/context overhead = {} MiB (persisted)",
                 gpu_uuid, bytes >> 20);
}

std::size_t ctx_overhead_get(const std::string& gpu_uuid) {
    if (gpu_uuid.empty()) return 0;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return 0;
        if (const auto it = ctx_seen().find(gpu_uuid); it != ctx_seen().end())
            return it->second;
        p = ctx_path(gpu_uuid);
    }
    std::ifstream f(p);
    if (!f) return 0;
    unsigned long long v = 0;
    f >> v;
    if (!f || v == 0) return 0;
    std::lock_guard<std::mutex> lk(mu());
    ctx_seen()[gpu_uuid] = static_cast<std::size_t>(v);
    return static_cast<std::size_t>(v);
}

std::size_t activation_reserve_get(const std::string& gpu_uuid) {
    if (gpu_uuid.empty()) return 0;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return 0;
        if (const auto it = act_seen().find(gpu_uuid); it != act_seen().end())
            return it->second;
        p = act_path(gpu_uuid);
    }
    std::ifstream f(p);
    if (!f) return 0;
    unsigned long long v = 0;
    f >> v;
    if (!f || v == 0) return 0;
    std::lock_guard<std::mutex> lk(mu());
    act_seen()[gpu_uuid] = static_cast<std::size_t>(v);
    return static_cast<std::size_t>(v);
}

std::size_t band_hint_get(const std::string& gpu_uuid) {
    if (gpu_uuid.empty()) return 0;
    std::filesystem::path p;
    {
        std::lock_guard<std::mutex> lk(mu());
        if (dir_ref().empty()) return 0;
        if (const auto it = seen().find(gpu_uuid); it != seen().end())
            return it->second;
        p = path_for(gpu_uuid);
    }
    std::ifstream f(p);
    if (!f) return 0;
    unsigned long long v = 0;
    f >> v;
    if (!f || v == 0) return 0;
    std::lock_guard<std::mutex> lk(mu());
    seen()[gpu_uuid] = static_cast<std::size_t>(v);
    return static_cast<std::size_t>(v);
}

}  // namespace foxburrow
