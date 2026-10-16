#include "foxburrow/fp_cache.hpp"
#include "foxburrow/content_digest.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <fstream>

namespace foxburrow {

namespace {
// `file` here is a raw filesystem path, and nlohmann's dump() THROWS
// type_error.316 on bytes that are not valid UTF-8. This runs on the HASHER
// thread, where an escaping exception reaches std::terminate and kills the
// whole daemon — observed doing exactly that on a dev burrow the moment a
// Latin-1-named .safetensors appeared in the loras dir, taking two in-flight
// production jobs down with it. Filenames are attacker-agnostic input we do
// not control (CivitAI downloads routinely carry non-UTF-8 names), so this
// must never throw: substitute U+FFFD for the offending bytes.
std::string safe_dump(const nlohmann::json& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

nlohmann::json record_json(const FpRow& row, bool patch = false) {
    nlohmann::json j{{"format", 2}, {"op", patch ? "patch" : "replace"},
                     {"file", row.file}, {"extras", row.extras}};
    if (!patch) {
        j["size"] = row.size;
        j["mtime_ns"] = row.mtime_ns;
        j["sha256"] = row.sha256;
    }
    return j;
}
}  // namespace

FpCache::FpCache(std::filesystem::path dir) : dir_(std::move(dir)) {
    cache_path_ = dir_ / ".fpcache";
}

void FpCache::load() {
    std::lock_guard lock(mu_);
    rows_.clear();
    std::ifstream f(cache_path_);
    if (!f) return;
    std::size_t parsed_lines = 0;   // vs rows_.size() → how much of the log is stale
    bool migrated = false;
    bool carried_metadata = false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        try {
            auto j = nlohmann::json::parse(line);
            FpRow r;
            r.file = j.value("file", "");
            r.size = j.value("size", 0ULL);
            r.mtime_ns = j.value("mtime_ns", static_cast<std::int64_t>(0));
            r.sha256 = j.value("sha256", "");
            if (j.contains("extras") && j["extras"].is_object()) {
                for (auto it = j["extras"].begin(); it != j["extras"].end(); ++it) {
                    if (it.value().is_string()) {
                        r.extras[it.key()] = it.value().get<std::string>();
                    }
                }
            }
            // Rows once carried each file's whole kohya `__metadata__` blob,
            // some 27 KB a LoRA: 764 MB for one 28,000-file directory, read
            // and parsed at every start and held in memory twice, for a value
            // only the detail endpoint ever showed. That endpoint reads the
            // file's header now, so the blob is dropped here and the file is
            // rewritten without it below, once.
            if (r.extras.erase("metadata") > 0) carried_metadata = true;
            if (r.file.empty()) continue;
            bool patch;
            if (j.contains("format")) {
                if (j.at("format") != 2) continue;
                const auto op = j.value("op", "");
                if (op == "delete") {
                    rows_.erase(r.file);
                    ++parsed_lines;
                    continue;
                }
                if (op != "patch" && op != "replace") continue;
                patch = op == "patch";
            } else {
                // Legacy full rows omitted empty fields; extra-only records
                // were patches. Previously compacted files may already contain
                // merged stale flags, so require header reclassification once.
                patch = !j.contains("size") && !j.contains("mtime_ns") &&
                        !j.contains("sha256");
                r.extras.erase("cv");
                migrated = true;
            }
            if (!patch) {
                rows_[r.file] = std::move(r);
            } else {
                auto& target = rows_[r.file];
                target.file = r.file;
                for (const auto& [k, v] : r.extras) target.extras[k] = v;
            }
        } catch (const nlohmann::json::exception&) {
            // Skip malformed/truncated records and invalid field types.
        }
        ++parsed_lines;
    }
    f.close();

    // COMPACT ON LOAD. The file is an append-only log — every re-hash of a
    // model appends another row for the same file — and its only rewriter was
    // reachable solely from a LoRA rename. On a fleet with 35k LoRA files that
    // means a log that grows for the life of the installation and is fully
    // re-parsed at every startup, for a map that only ever keeps the last row
    // per file.
    //
    // Done HERE rather than in put(): load() runs exactly once per directory per
    // process, so this costs one rewrite at startup and nothing on the hot path.
    // rewrite_all_locked writes tmp+rename, so the crash-safety property the
    // header documents is preserved.
    //
    // Dead rows go in the same pass — a row whose file no longer exists can
    // never be consulted again, and pruning is self-healing.
    bool pruned = false;
    for (auto it = rows_.begin(); it != rows_.end(); ) {
        std::error_code ec;
        if (!std::filesystem::exists(dir_ / it->first, ec)) {
            it = rows_.erase(it);
            pruned = true;
        } else {
            ++it;
        }
    }
    if (migrated || pruned || carried_metadata || parsed_lines > rows_.size() * 2) {
        const std::size_t before = parsed_lines;
        rewrite_all_locked();
        spdlog::info("fpcache {}: compacted {} log line(s) -> {} live row(s)",
                     cache_path_.string(), before, rows_.size());
    }
}

std::optional<FpRow> FpCache::get(const std::string& filename) const {
    std::lock_guard lock(mu_);
    auto it = rows_.find(filename);
    if (it == rows_.end()) return std::nullopt;
    const auto& row = it->second;
    // Validate after replay so a malformed latest replacement cannot expose
    // an older row. A fingerprint miss queues verification for this file;
    // it must not throw through discovery and skip the rest of its directory.
    // Empty digests remain valid for metadata-only rows written by set_extra.
    if (!row.sha256.empty() && !is_sha256_digest(row.sha256)) return std::nullopt;
    if (const auto data = row.extras.find("sha256_data"); data != row.extras.end() &&
        !data->second.empty() && !is_sha256_digest(data->second)) return std::nullopt;
    return row;
}

void FpCache::append_line_locked(const FpRow& row, bool patch) {
    // Ensure dir exists.
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    std::ofstream f(cache_path_, std::ios::app);
    if (!f) {
        spdlog::warn("fp_cache: cannot open {} for append", cache_path_.string());
        return;
    }
    f << safe_dump(record_json(row, patch)) << "\n";
}

void FpCache::put(const FpRow& row) {
    std::lock_guard lock(mu_);
    rows_[row.file] = row;
    append_line_locked(row);
}

void FpCache::put_keeping(const FpRow& row, std::string_view keep_prefix) {
    std::lock_guard lock(mu_);
    FpRow merged = row;
    // An old row with no sha256 (made by set_extra before any full row)
    // vouches for no content, so nothing is carried from it.
    const auto old = rows_.find(row.file);
    if (old != rows_.end() && !row.sha256.empty() && old->second.sha256 == row.sha256) {
        for (const auto& [key, value] : old->second.extras)
            if (key.starts_with(keep_prefix)) merged.extras.emplace(key, value);
    }
    append_line_locked(merged);
    rows_[merged.file] = std::move(merged);
}

void FpCache::rewrite_all_locked() {
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    auto tmp = cache_path_;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) {
            spdlog::warn("fp_cache: cannot open {} for rewrite", tmp.string());
            return;
        }
        for (const auto& [_, row] : rows_) {
            f << safe_dump(record_json(row)) << "\n";
        }
    }
    std::filesystem::rename(tmp, cache_path_, ec);
    if (ec) spdlog::warn("fp_cache: rewrite rename {} -> {} failed: {}",
                         tmp.string(), cache_path_.string(), ec.message());
}

void FpCache::rename_entry(const std::string& old_filename,
                           const std::string& new_filename)
{
    std::lock_guard lock(mu_);
    auto it = rows_.find(old_filename);
    if (it == rows_.end()) return;          // nothing cached under the old name
    FpRow moved = it->second;
    moved.file = new_filename;
    rows_.erase(it);
    // The new row first: a crash between the two lines leaves a row for a
    // name that no longer exists, which the next load prunes, and never a
    // renamed file with no row (that one would be hashed again).
    append_line_locked(moved);
    append_delete_locked(old_filename);
    rows_[new_filename] = std::move(moved);
}

void FpCache::erase_entry(const std::string& filename) {
    std::lock_guard lock(mu_);
    if (rows_.erase(filename) == 0) return;   // nothing cached under that name
    append_delete_locked(filename);
}

void FpCache::append_delete_locked(const std::string& filename) {
    std::ofstream f(cache_path_, std::ios::app);
    if (!f) {
        spdlog::warn("fp_cache: cannot open {} for append", cache_path_.string());
        return;
    }
    f << safe_dump(nlohmann::json{{"format", 2}, {"op", "delete"}, {"file", filename}}) << "\n";
}

void FpCache::set_extra(const std::string& filename, const std::string& key,
                       const std::string& value)
{
    std::lock_guard lock(mu_);
    auto it = rows_.find(filename);
    if (it == rows_.end()) {
        FpRow r;
        r.file = filename;
        r.extras[key] = value;
        rows_[filename] = r;
        append_line_locked(r, true);
    } else {
        it->second.extras[key] = value;
        FpRow patch;
        patch.file = filename;
        patch.extras[key] = value;
        append_line_locked(patch, true);
    }
}

}  // namespace foxburrow
