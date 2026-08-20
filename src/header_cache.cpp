// header_cache.cpp — see the header for why these are retained forever.

#include "foxburrow/header_cache.hpp"

#include <spdlog/spdlog.h>

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace foxburrow {

namespace {

struct Cache {
    std::mutex mu;
    std::unordered_map<std::string, std::shared_ptr<const SafetensorsFile>> by_path;
    std::vector<std::filesystem::path> excluded;
    std::size_t header_bytes = 0;
};

Cache& cache() {
    static Cache c;
    return c;
}

// The index length is the first 8 bytes of the file, little-endian. Read
// directly rather than inferred: it is the honest measure of what this cache
// costs, and SafetensorsFile does not expose it.
std::size_t index_len(const std::filesystem::path& p) {
    std::FILE* f = std::fopen(p.string().c_str(), "rb");
    if (f == nullptr) return 0;
    std::uint64_t n = 0;
    const bool ok = std::fread(&n, 1, sizeof(n), f) == sizeof(n);
    std::fclose(f);
    return ok ? static_cast<std::size_t>(n) : 0;
}

// Caller must hold the lock.
bool excluded_locked(const Cache& c, const std::filesystem::path& p) {
    std::error_code ec;
    for (const auto& dir : c.excluded) {
        // Compare canonically where possible so a symlinked LoRA tree cannot
        // slip past a textual prefix test.
        const auto rel = std::filesystem::relative(p, dir, ec);
        if (!ec && !rel.empty() && rel.native().rfind("..", 0) != 0) return true;
    }
    return false;
}

}  // namespace

void header_cache_exclude(const std::filesystem::path& dir) {
    if (dir.empty()) return;
    Cache& c = cache();
    std::lock_guard<std::mutex> lk(c.mu);
    c.excluded.push_back(dir);
}

std::shared_ptr<const SafetensorsFile> cached_header(
    const std::filesystem::path& path)
{
    if (path.empty()) return nullptr;
    const std::string key = path.string();
    Cache& c = cache();
    {
        std::lock_guard<std::mutex> lk(c.mu);
        if (const auto it = c.by_path.find(key); it != c.by_path.end())
            return it->second;
    }

    // Parse OUTSIDE the lock: a cold warm of 53 checkpoints would otherwise
    // serialise every concurrent sizing question behind the slowest parse.
    std::shared_ptr<const SafetensorsFile> hdr;
    try {
        hdr = SafetensorsFile::open_header(path);
    } catch (const std::exception& e) {
        spdlog::debug("[hdr-cache] {}: {}", path.filename().string(), e.what());
        return nullptr;
    }
    if (!hdr) return nullptr;

    const std::size_t len = index_len(path);
    std::lock_guard<std::mutex> lk(c.mu);
    if (excluded_locked(c, path)) return hdr;   // served, never retained
    // Another thread may have won the race; keep whichever landed first so
    // callers comparing pointers see one object per file.
    auto [it, fresh] = c.by_path.try_emplace(key, hdr);
    if (fresh) c.header_bytes += len;
    return it->second;
}

std::size_t warm_header_cache(const std::filesystem::path& dir) {
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return 0;

    std::size_t landed = 0;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec)) continue;
        if (de.path().extension() != ".safetensors") continue;
        if (cached_header(de.path()) != nullptr) ++landed;
    }
    const auto st = header_cache_stats();
    spdlog::info("[hdr-cache] warmed {} header(s) from {} — {} file(s) resident, "
                 "{:.1f} MB of index held",
                 landed, dir.string(), st.files,
                 st.header_bytes / (1024.0 * 1024.0));
    return landed;
}

HeaderCacheStats header_cache_stats() {
    Cache& c = cache();
    std::lock_guard<std::mutex> lk(c.mu);
    return HeaderCacheStats{c.by_path.size(), c.header_bytes};
}

}  // namespace foxburrow
