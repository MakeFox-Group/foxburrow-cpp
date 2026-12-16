#pragma once

// THE SHARED PLAN CACHE, KEPT ACROSS RESTARTS (owner, 2026-12-16). Held only
// in memory, every restart or deploy built every plan again on the stage's
// path: up to ~6 s for an LTX decode, ~0.5 s for a DiT. Each plan the burrow's
// shared cache (shared_resource_plans) builds is written to <cache dir>/
// plan_cache.tsv as it is made, and a key not in memory is looked for there
// before it is built.
//
// A kept plan is only good for the binary and libraries that made it: every
// line carries the burrow's BUILD IDENTITY, one hash computed ONCE at startup
// and kept for the whole run, and a line of another identity is never used
// (it is dropped when the file is compacted at start). The operator plans a
// plan carries (cuDNN convolutions, cuBLASLt NVFP4 GEMMs, attention, Sage)
// hold live library objects, so they are kept as what they were prepared from
// and prepared again on restore; a restore whose operators come back with any
// other workspace is not used, and the plan is built.

#include "foxburrow/stage_resource_plan.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow::plan_cache_store {

// One hash over the burrow's binary, every file mapped into the process (its
// shared libraries: path, size, modification time, inode), and the CUDA
// runtime, driver, cuDNN and cuBLASLt versions. Computed on the first call --
// configure() makes it, at startup -- and the same value for the rest of the run.
const std::string& build_identity();

// Once at startup: the file (empty: plans are kept in memory only). Reads it,
// keeps the lines of this build identity, and compacts it.
void configure(const std::filesystem::path& file);

struct Restored {
    std::vector<StageResourcePlan> plans;
    double build_ms = 0.0;   // how long the plans took to build when they were made
};
// The plans kept for `key`, their operator plans prepared again; none when the
// key is not kept, or its plans cannot be restored as they were. Runs on a
// thread able to plan on the plans' cards (as a builder does).
std::optional<Restored> restore(const std::string& key);

// Keeps `plans` for `key` (built in `build_ms`).
void save(const std::string& key, const std::vector<StageResourcePlan>& plans, double build_ms);

// A key found not to determine its plans (ResourcePlanCache::unshare), by its hash: kept so that it is not
// shared again after a restart; and the ones kept.
void save_unshared(std::size_t key_hash);
std::vector<std::size_t> unshared();

}  // namespace foxburrow::plan_cache_store
