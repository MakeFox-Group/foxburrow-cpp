#pragma once

#include "foxburrow/versioned_file_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow {

// Canonical SHA-256 encoding shared by persisted and verified identities.
// This validates syntax only; it does not establish which bytes were hashed.
bool is_sha256_digest(std::string_view value) noexcept;

// Streaming full-content digest. Field lengths and integers have a fixed
// encoding, independent of host byte order or delimiter characters in names.
class ContentDigest {
public:
    ContentDigest();
    ~ContentDigest();
    ContentDigest(const ContentDigest&) = delete;
    ContentDigest& operator=(const ContentDigest&) = delete;
    void bytes(const void* data, std::size_t size);
    void integer(std::uint64_t value);
    void field(std::string_view value);
    std::string finish();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// A FILE AS THE REGISTRY HASHED IT: its path, the version of it that was hashed, and that version's
// full SHA-256. Only the registry makes one (content_identity, model_registry.hpp): nothing on a job's
// path hashes a file.
struct FileContentIdentity {
    std::filesystem::path path;
    FileVersion version{};
    std::string sha256;
    // Disk loaders check their opened descriptor against version as well.
    void require_current() const;
};

// Small text/configuration input, with descriptor validation around the read.
// Refuse oversized text before allocation (model tensors use SafetensorsFile).
std::string read_versioned_text(const std::filesystem::path& path, const FileVersion& version);

}  // namespace foxburrow
