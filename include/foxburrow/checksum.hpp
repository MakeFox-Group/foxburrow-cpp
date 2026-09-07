#pragma once

#include "foxburrow/versioned_file_cache.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace foxburrow {

// Compute the SHA-256 of the file at `path` and return the hex-encoded digest.
// Streams the file in `chunk_bytes` chunks (default 8 MiB).
//
// `progress` (optional): called with (bytes_read, total_bytes) periodically.
//   Return false to abort early — function then returns an empty string.
std::string sha256_file(const std::filesystem::path& path,
                        std::size_t chunk_bytes = 8 * 1024 * 1024,
                        const std::function<bool(std::uintmax_t, std::uintmax_t)>& progress = {});

// A1111/Forge-compatible hash bundle for a safetensors file.
//
// `sha256_full` — SHA-256 of the entire file. This is what AUTOMATIC1111 and
//                 Forge store in `cache.json` under the "sha256" key and what
//                 their UI shows as "model hash". The 10-char short hash
//                 displayed in lora/ckpt selectors is this digest's first 10
//                 hex chars.
//
// `sha256_data` — SHA-256 of the safetensors DATA section only (everything
//                 after the 8-byte header-length prefix and the JSON header).
//                 This is the kohya-ss / AddNet / civitai "AutoV2" hash.
//                 Identical across files whose weights match but whose
//                 `__metadata__` JSON differs. Empty if the file is not a
//                 well-formed safetensors (no separable header).
//
// Both digests are computed from a single sequential read using two parallel
// SHA-256 contexts, so the extra hash costs near-zero IO.
struct SafetensorsHashes {
    std::string sha256_full;
    std::string sha256_data;        // empty for non-safetensors
    FileVersion file_version{};    // exact opened bytes verified before/after hashing
};

std::optional<SafetensorsHashes> compute_safetensors_hashes(
    const std::filesystem::path& path,
    std::size_t chunk_bytes = 8 * 1024 * 1024,
    const std::function<bool(std::uintmax_t, std::uintmax_t)>& progress = {});

}  // namespace foxburrow
