// header_cache.cpp — see the header for why these are retained forever.

#include "foxburrow/header_cache.hpp"

#include <spdlog/spdlog.h>

#include "foxburrow/versioned_file_cache.hpp"

namespace foxburrow {
namespace {
VersionedFileCache<SafetensorsFile>& cache() {
    static VersionedFileCache<SafetensorsFile> c;
    return c;
}
}  // namespace

void header_cache_exclude(const std::filesystem::path& dir) {
    cache().exclude(dir);
}

std::shared_ptr<const SafetensorsFile> cached_header(
    const std::filesystem::path& path) {
    if (path.empty()) return nullptr;
    try {
        return cache().get(path, [](const auto& source) {
            auto header = SafetensorsFile::open_header(source);
            return VersionedFileCache<SafetensorsFile>::Loaded{header, header->header_bytes()};
        });
    } catch (const std::exception& e) {
        spdlog::debug("[hdr-cache] {}: {}", path.filename().string(), e.what());
        return nullptr;
    }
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
    const auto stats = cache().stats();
    return HeaderCacheStats{stats.files, stats.bytes};
}

}  // namespace foxburrow
