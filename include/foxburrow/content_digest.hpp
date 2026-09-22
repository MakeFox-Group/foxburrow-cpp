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

struct FileContentIdentity {
    std::filesystem::path path;
    FileVersion version{};
    std::string sha256;
    // Disk loaders check their opened descriptor against version as well.
    void require_current() const;
};

// Full hashes are computed once per file version, with a single producer per
// canonical path. Warm queries stat only; timestamps never become identity.
FileContentIdentity file_content_identity(const std::filesystem::path& path);
// Lookup only: never starts a full hash, for eviction and optional hints.
std::optional<FileContentIdentity> known_file_content_identity(const std::filesystem::path& path);
// True while another thread is resolving this file's identity right now: a
// load of it is in flight, so a probe asking "will I have to read it?" should
// answer no rather than treat the file as cold.
bool file_content_identity_in_flight(const std::filesystem::path& path);

// Small text/configuration input, with descriptor validation around the read.
// Refuse oversized text before allocation (model tensors use SafetensorsFile).
std::string read_versioned_text(const std::filesystem::path& path, const FileVersion& version);

// Only callers that already verified ALL bytes may seed this cache. The
// exact version must still be current; stale publication is discarded.
void remember_file_content_identity(const std::filesystem::path& path,
                                    const FileVersion& version,
                                    const std::string& sha256);

enum class DirectoryFileSet { AllRegular, CaptionShards };

struct DirectoryContentIdentity {
    std::filesystem::path root;
    DirectoryFileSet file_set = DirectoryFileSet::AllRegular;
    std::vector<FileContentIdentity> files;
    std::string sha256;
    void require_current() const;
    void require_member(const std::filesystem::path& path, const FileVersion& version) const;
    FileVersion member_version(const std::filesystem::path& path) const;
};

// Sorted relative names plus full digests cover multi-file model sources.
// Fingerprint-cache bookkeeping is excluded; unchanged files reuse digests.
DirectoryContentIdentity directory_content_identity(
    const std::filesystem::path& root,
    DirectoryFileSet file_set = DirectoryFileSet::AllRegular);

}  // namespace foxburrow
