#pragma once

#include <cstdio>
#include <memory>

#include <sys/stat.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// A cheap invalidation token, including replacement (device/inode), truncation
// and in-place writes. ctime covers writes which restore the previous mtime.
// unique_ptr<FILE> deleter, as a TYPE rather than decltype(&std::fclose).
//
// glibc declares fclose with attributes, and naming its pointer type as a
// template argument drops them -- which -Werror=ignored-attributes, now on
// across the tree, turns into a build failure at every such site. A deleter
// struct carries no attributes to lose and costs nothing at runtime.
struct FileCloser {
    void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

struct FileVersion {
    dev_t device;
    ino_t inode;
    off_t size;
    timespec modified;
    timespec changed;

    // Persisted invalidation stamp. This is never a content identity; it only
    // decides whether a previously computed full digest must be recomputed.
    std::string token() const {
        return std::to_string(static_cast<std::uintmax_t>(device)) + ":" +
               std::to_string(static_cast<std::uintmax_t>(inode)) + ":" +
               std::to_string(size) + ":" + std::to_string(modified.tv_sec) + ":" +
               std::to_string(modified.tv_nsec) + ":" + std::to_string(changed.tv_sec) + ":" +
               std::to_string(changed.tv_nsec);
    }

    // Preserve stat failures so callers can distinguish a missing captured
    // path from permission/I/O errors. Non-regular paths are invalid sources.
    static std::optional<FileVersion> read(const std::filesystem::path& path,
                                           std::error_code& error) {
        struct stat s{};
        if (::stat(path.c_str(), &s) != 0) {
            const int failure = errno;
            error.assign(failure, std::generic_category());
            return std::nullopt;
        }
        if (!S_ISREG(s.st_mode)) {
            error = std::make_error_code(std::errc::invalid_argument);
            return std::nullopt;
        }
        error.clear();
        return FileVersion{s.st_dev, s.st_ino, s.st_size, s.st_mtim, s.st_ctim};
    }
    static std::optional<FileVersion> read(const std::filesystem::path& path) {
        std::error_code error;
        return read(path, error);
    }
    static std::optional<FileVersion> read_descriptor(int fd) {
        struct stat s{};
        if (::fstat(fd, &s) != 0 || !S_ISREG(s.st_mode)) return std::nullopt;
        return FileVersion{s.st_dev, s.st_ino, s.st_size, s.st_mtim, s.st_ctim};
    }
    friend bool operator!=(const FileVersion& a, const FileVersion& b) { return !(a == b); }
    friend bool operator==(const FileVersion& a, const FileVersion& b) {
        return a.device == b.device && a.inode == b.inode && a.size == b.size &&
            a.modified.tv_sec == b.modified.tv_sec && a.modified.tv_nsec == b.modified.tv_nsec &&
            a.changed.tv_sec == b.changed.tv_sec && a.changed.tv_nsec == b.changed.tv_nsec;
    }
};

// Permanent residency for each current file version, with one concurrent load
// per path. A replacement retires the cache's old value; readers holding a
// shared_ptr continue to own their snapshot. There is no LRU or weight budget.
template <typename Value>
class VersionedFileCache {
public:
    struct Loaded {
        std::shared_ptr<const Value> value;
        std::size_t bytes = 0;
    };
    struct Stats { std::size_t files = 0; std::size_t bytes = 0; };

    // nullptr when the file cannot be stat'ed (or is not a regular file);
    // `error`, when given, then says why.
    template <typename Loader>
    std::shared_ptr<const Value> get(const std::filesystem::path& path, Loader&& loader,
                                     std::error_code* error = nullptr) {
        std::error_code canonical_error;
        auto canonical = std::filesystem::weakly_canonical(path, canonical_error);
        // (a path that cannot be resolved is read as given: the stat below reports why)
        if (canonical_error) canonical = path;
        std::shared_ptr<Cell> cell;
        {
            std::lock_guard lock(mu_);
            bool excluded = false;
            for (const auto& dir : excluded_) {
                const auto relative = canonical.lexically_relative(dir);
                if (!relative.empty() && *relative.begin() != "..") { excluded = true; break; }
            }
            if (!excluded) {
                auto& stored = cells_[canonical.string()];
                if (!stored) stored = std::make_shared<Cell>();
                cell = stored;
            }
        }
        if (!cell) return loader(canonical).value;

        std::lock_guard lock(cell->mu);
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::error_code stat_error;
            const auto before = FileVersion::read(canonical, stat_error);
            if (!before) {
                cell->loaded = {}; cell->version.reset();
                if (error) *error = stat_error;
                return nullptr;
            }
            if (cell->loaded.value && cell->version == before) return cell->loaded.value;
            cell->loaded = {};
            cell->version.reset();
            auto loaded = loader(canonical);
            if (FileVersion::read(canonical) != before) continue;
            cell->loaded = std::move(loaded);
            cell->version = before;
            return cell->loaded.value;
        }
        throw std::runtime_error("file changed repeatedly while it was read: " + canonical.string());
    }

    // Configure before warming. Existing entries under the directory are also
    // removed, so adding an exclusion never leaves retained LoRA headers.
    void exclude(const std::filesystem::path& directory) {
        if (directory.empty()) return;
        const auto canonical = std::filesystem::weakly_canonical(directory);
        std::lock_guard lock(mu_);
        excluded_.push_back(canonical);
        for (auto it = cells_.begin(); it != cells_.end();) {
            const auto relative = std::filesystem::path(it->first).lexically_relative(canonical);
            if (!relative.empty() && *relative.begin() != "..") it = cells_.erase(it);
            else ++it;
        }
    }

    Stats stats() const {
        std::vector<std::shared_ptr<Cell>> cells;
        {
            std::lock_guard lock(mu_);
            for (const auto& [path, cell] : cells_) { (void)path; cells.push_back(cell); }
        }
        Stats result;
        for (const auto& cell : cells) {
            std::lock_guard lock(cell->mu);
            if (cell->loaded.value) { ++result.files; result.bytes += cell->loaded.bytes; }
        }
        return result;
    }

private:
    struct Cell {
        std::mutex mu;
        std::optional<FileVersion> version;
        Loaded loaded;
    };
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Cell>> cells_;
    std::vector<std::filesystem::path> excluded_;
};

}  // namespace foxburrow
