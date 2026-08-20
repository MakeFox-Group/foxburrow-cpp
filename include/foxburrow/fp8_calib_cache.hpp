#pragma once

// Persisted fp8 ACTIVATION CALIBRATION, content-addressed on disk.
//
// WHY. A promoted layer starts in calibration and stays there for
// fp8_calib_forwards forwards, and that path is measurably slower than steady state
// (measured on SDXL: 3792 / 1909 / 1921 ms before settling to ~1600). The calibration
// is a property of the WEIGHTS, not of the process -- the same checkpoint always
// converges to the same scales -- so paying for it again on every model switch, and
// again after every daemon restart, is pure waste.
//
// Anima already kept these in a RAM map keyed by (payload|arch), which survives an
// eviction but not a restart, and SDXL kept nothing at all. This is that idea finished:
// the same scales, on disk, shared by both families.
//
// KEYED BY CONTENT, NEVER BY NAME. The filename is the checkpoint's sha256 (the digest
// the model registry already computes and keeps in each directory's .fpcache), plus the
// architecture and a fingerprint of the promotion policy. Rename a checkpoint and the
// key is unchanged; edit one byte of it and the key changes and the stale calibration
// can never be found. A name-keyed cache would have done the opposite of both.
//
// The stored file also carries a LAYOUT digest -- a hash of the promoted layers' names
// in order -- and the count. A policy change that alters which layers are promoted
// therefore misses rather than silently applying one layer's scale to another.

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace foxburrow::fp8 {

// Where the cache lives. Set once by main() from [dirs] cache; defaults to
// <checkpoints>/../cache if the INI does not say.
void set_calib_cache_dir(std::filesystem::path dir);
[[nodiscard]] std::filesystem::path calib_cache_dir();

// Resolve a checkpoint's sha256 through the directory's .fpcache. Returns empty when
// the file has not been hashed yet (a cold registry), in which case callers should fall
// back to their content key rather than write an entry nothing can invalidate.
[[nodiscard]] std::string sha_for_checkpoint(const std::filesystem::path& dir,
                                             const std::string& stem);

struct CalibId {
    std::string content;   // sha256 of the checkpoint, or a content-derived fallback
    std::string variant;   // bake signature ("" for clean)
    int         arch = 0;  // sm_XX — scales are per-arch by construction
    std::string policy;    // fingerprint of the promotion policy
};

// Load previously-frozen scales. Returns nullopt on any mismatch (absent, wrong count,
// wrong layout, unreadable, truncated) — every miss is silent and simply means calibrate.
[[nodiscard]] std::optional<std::vector<float>>
calib_load(const CalibId& id, const std::string& layout_digest, std::size_t expect_n);

// Persist frozen scales. Best-effort: a failure to write is logged once and never
// propagates, because a cache that cannot be written must not break generation.
void calib_save(const CalibId& id, const std::string& layout_digest,
                const std::vector<float>& scales);

// Stable digest of the promoted layer names, in order.
[[nodiscard]] std::string layout_digest_of(const std::vector<std::string>& names);

}  // namespace foxburrow::fp8
