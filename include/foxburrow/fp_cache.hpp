#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace foxburrow {

// One row of a per-directory .fpcache file.
struct FpRow {
    std::string file;                  // basename within the directory
    std::uintmax_t size = 0;
    std::int64_t mtime_ns = 0;          // file_clock-equivalent epoch ns
    std::string sha256;                 // hex digest
    // Extra string fields (e.g. "lora_arch": "sdxl", "predict": "v_pred").
    // Stored as JSON strings on disk.
    std::map<std::string, std::string> extras;
};

// Loads and writes a per-directory .fpcache file. Format: JSON Lines, one
// row per file. Multiple rows for the same `file` merge (last write wins per
// field). Append-on-write so partial state survives a crash.
class FpCache {
public:
    explicit FpCache(std::filesystem::path dir);

    // Load all entries from disk (if the .fpcache exists). Safe to call again
    // to reload.
    void load();

    // Look up the cached row for this filename within the cache's directory.
    std::optional<FpRow> get(const std::string& filename) const;

    // Add or update a row. Writes one line to disk immediately (append).
    void put(const FpRow& row);

    // Update a single extra value on an existing entry (or create it if needed).
    void set_extra(const std::string& filename, const std::string& key,
                   const std::string& value);

    std::filesystem::path path() const { return cache_path_; }
    std::filesystem::path dir() const { return dir_; }

private:
    void append_line_locked(const FpRow& row);

    std::filesystem::path dir_;
    std::filesystem::path cache_path_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, FpRow> rows_;
};

}  // namespace foxburrow
