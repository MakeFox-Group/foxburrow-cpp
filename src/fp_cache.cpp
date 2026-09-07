#include "foxburrow/fp_cache.hpp"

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
            if (r.file.empty()) continue;
            auto it = rows_.find(r.file);
            if (it == rows_.end()) {
                rows_.emplace(r.file, std::move(r));
            } else {
                // merge fields: later rows update earlier ones
                if (r.size)     it->second.size = r.size;
                if (r.mtime_ns) it->second.mtime_ns = r.mtime_ns;
                if (!r.sha256.empty()) it->second.sha256 = r.sha256;
                for (auto& [k, v] : r.extras) it->second.extras[k] = v;
            }
        } catch (const nlohmann::json::parse_error&) {
            // skip malformed line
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
    if (pruned || parsed_lines > rows_.size() * 2) {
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
    return it->second;
}

void FpCache::append_line_locked(const FpRow& row) {
    nlohmann::json j;
    j["file"] = row.file;
    if (row.size)     j["size"] = row.size;
    if (row.mtime_ns) j["mtime_ns"] = row.mtime_ns;
    if (!row.sha256.empty()) j["sha256"] = row.sha256;
    if (!row.extras.empty()) {
        nlohmann::json e = nlohmann::json::object();
        for (auto& [k, v] : row.extras) e[k] = v;
        j["extras"] = e;
    }
    // Ensure dir exists.
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    std::ofstream f(cache_path_, std::ios::app);
    if (!f) {
        spdlog::warn("fp_cache: cannot open {} for append", cache_path_.string());
        return;
    }
    f << safe_dump(j) << "\n";
}

void FpCache::put(const FpRow& row) {
    std::lock_guard lock(mu_);
    rows_[row.file] = row;
    append_line_locked(row);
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
            nlohmann::json j;
            j["file"] = row.file;
            if (row.size)     j["size"] = row.size;
            if (row.mtime_ns) j["mtime_ns"] = row.mtime_ns;
            if (!row.sha256.empty()) j["sha256"] = row.sha256;
            if (!row.extras.empty()) {
                nlohmann::json e = nlohmann::json::object();
                for (auto& [k, v] : row.extras) e[k] = v;
                j["extras"] = e;
            }
            f << safe_dump(j) << "\n";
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
    rows_[new_filename] = std::move(moved);
    rewrite_all_locked();
}

void FpCache::erase_entry(const std::string& filename) {
    std::lock_guard lock(mu_);
    if (rows_.erase(filename) == 0) return;   // nothing cached under that name
    rewrite_all_locked();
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
        append_line_locked(r);
    } else {
        it->second.extras[key] = value;
        FpRow patch;
        patch.file = filename;
        patch.extras[key] = value;
        append_line_locked(patch);
    }
}

}  // namespace foxburrow
