#pragma once

// Templates kept on disk (design-unified-plan-system-2026-12-16.md §8).
//
// <cache dir>/plans/<build hash>/<key digest>.tpl: a key's variants with their verification state (R3), or
// its exact-only verdict. The build hash is one SHA-256 over the binary, every file mapped into the process
// (path, size, modification time, inode) and the CUDA runtime, driver, cuDNN and cuBLASLt versions, made
// once at startup. A running process holds a flock on its directory's lock file; at startup every other
// build directory whose lock can be taken is removed (a dev build beside the service keeps its files).
// Files: magic FBPL, format version, payload length, payload (canonical little-endian fields), the
// payload's SHA-256; written to a temp file and renamed; one that fails a check is ignored and rewritten.
// Library operators are never stored: they are prepared again from the evaluated geometry.

#include "foxburrow/plan_template.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow::plan::store {

struct StoredVariant {
    std::shared_ptr<const PlanVariant> variant;
    std::vector<std::uint8_t> division_seen;
    std::vector<std::uint16_t> class_seen;
    std::vector<std::set<std::int64_t>> verified;
    std::string created_by;   // why the variant was made (VariantState::created_by)
};
struct StoredKey {
    bool exact_only = false;
    std::string reason;
    std::vector<StoredVariant> variants;
};

// Once at startup (empty: templates are kept in memory only).
void configure(const std::filesystem::path& cache_directory);
const std::string& build_hash();

// The key's stored state, read the first time the key is asked for.
std::optional<StoredKey> load(const std::string& key);
// Written in the background (the latest state per key wins). A variant whose drafts hold per-job parts
// (components, prepared models) is not stored.
void save(const std::string& key, StoredKey state);

// One stored file: its key and state (load's reading, without the directory or the digest check). Throws
// naming what does not read. (Also plan_eval_bench's.)
std::pair<std::string, StoredKey> read_file(const std::filesystem::path& path);

// For tests: the serialised form of one variant, and back.
std::string encode_variant(const PlanVariant& variant);
std::shared_ptr<PlanVariant> decode_variant(const std::string& bytes);

}  // namespace foxburrow::plan::store
