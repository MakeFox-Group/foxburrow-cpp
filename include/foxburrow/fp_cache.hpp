#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace foxburrow {

// One row of a per-directory .fpcache file.
struct FpRow {
    std::string file;                  // basename within the directory
    std::uintmax_t size = 0;
    std::int64_t mtime_ns = 0;          // file_clock-equivalent epoch ns
    std::string sha256;                // lowercase 64-digit hex digest, or empty
    // Extra string fields (e.g. "lora_arch": "sdxl", "predict": "v_pred").
    // Stored as JSON strings on disk.
    std::map<std::string, std::string> extras;
};

// Loads and writes a per-directory .fpcache file. Format: JSON Lines, one
// record per line. Complete rows replace all prior fields; explicitly tagged
// extra patches update only their named extras; a delete record removes the
// row. Every change is one appended line, and the file is rewritten whole
// only when load() compacts it. Append-on-write preserves complete earlier
// records after an interrupted final write.
class FpCache {
public:
    explicit FpCache(std::filesystem::path dir);

    // Load all entries from disk (if the .fpcache exists). Safe to call again
    // to reload.
    void load();

    // Look up the cached row for this filename within the cache's directory.
    // Malformed nonempty SHA-256 values are misses. Metadata-only rows with
    // empty digests remain readable; callers must still verify file versions.
    std::optional<FpRow> get(const std::string& filename) const;

    // Add or update a row. Writes one line to disk immediately (append).
    void put(const FpRow& row);

    // put(), carrying over from the row already held for the same bytes (an
    // equal, non-empty sha256) every extra whose name starts with keep_prefix
    // and that `row` does not set itself. For a writer that owns only some of
    // a row's fields: rewriting its own must not drop what another writer
    // stored against the same content. Done under the one lock, so a
    // set_extra racing the rewrite is either carried over or lands after it.
    void put_keeping(const FpRow& row, std::string_view keep_prefix);

    // Update a single extra value on an existing entry (or create it if needed).
    void set_extra(const std::string& filename, const std::string& key,
                   const std::string& value);

    // Re-key an existing row from old_filename to new_filename within this
    // directory (same content → same sha/size/mtime/extras): appends the row
    // under its new name and a delete record for the old one. Used by an
    // in-place LoRA rename so a cold restart-scan hits the cache for the new
    // name and never re-hashes byte-identical content. No-op if old_filename
    // is absent.
    void rename_entry(const std::string& old_filename,
                      const std::string& new_filename);

    // Drop a row (appends a delete record), for a filename that has LEFT this
    // directory. rename_entry cannot serve a move BETWEEN directories: the
    // destination row belongs to another cache instance entirely, so the
    // source is left claiming a file it no longer has. That row is inert
    // until a different file arrives under the same name, size and mtime, at
    // which point a cold scan would hand it the wrong fingerprint. No-op if
    // the name is absent.
    void erase_entry(const std::string& filename);

    std::filesystem::path path() const { return cache_path_; }
    std::filesystem::path dir() const { return dir_; }

private:
    void append_line_locked(const FpRow& row, bool patch = false);
    void append_delete_locked(const std::string& filename);
    void rewrite_all_locked();

    std::filesystem::path dir_;
    std::filesystem::path cache_path_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, FpRow> rows_;
};

}  // namespace foxburrow
