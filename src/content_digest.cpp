#include "foxburrow/content_digest.hpp"

#include "foxburrow/checksum.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow {

bool is_sha256_digest(std::string_view value) noexcept {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

struct ContentDigest::Impl {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context{
        EVP_MD_CTX_new(), &EVP_MD_CTX_free};
    bool finished = false;
};

ContentDigest::ContentDigest() : impl_(std::make_unique<Impl>()) {
    if (!impl_->context || EVP_DigestInit_ex(impl_->context.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("cannot initialize content digest");
}
ContentDigest::~ContentDigest() = default;
void ContentDigest::bytes(const void* data, std::size_t size) {
    if (impl_->finished || (size != 0 && EVP_DigestUpdate(impl_->context.get(), data, size) != 1))
        throw std::runtime_error("cannot update content digest");
}
void ContentDigest::integer(std::uint64_t value) {
    std::array<unsigned char, 8> encoded{};
    for (auto& byte : encoded) { byte = static_cast<unsigned char>(value & 0xffU); value >>= 8; }
    bytes(encoded.data(), encoded.size());
}
void ContentDigest::field(std::string_view value) {
    integer(value.size());
    bytes(value.data(), value.size());
}
std::string ContentDigest::finish() {
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    if (impl_->finished || EVP_DigestFinal_ex(impl_->context.get(), digest.data(), &length) != 1)
        throw std::runtime_error("cannot finish content digest");
    impl_->finished = true;
    static constexpr char digits[] = "0123456789abcdef";
    std::string hex(length * 2, '0');
    for (unsigned int i = 0; i < length; ++i) {
        hex[i * 2] = digits[digest[i] >> 4];
        hex[i * 2 + 1] = digits[digest[i] & 0xf];
    }
    return hex;
}

namespace {
struct DigestCell {
    std::mutex mu;
    std::optional<FileContentIdentity> identity;
};
class FileDigests {
public:
    std::shared_ptr<DigestCell> cell(const std::filesystem::path& path) {
        std::lock_guard lock(mu_);
        auto& value = cells_[path.string()];
        if (!value) value = std::make_shared<DigestCell>();
        return value;
    }
    std::shared_ptr<DigestCell> find(const std::filesystem::path& path) {
        std::lock_guard lock(mu_);
        const auto it = cells_.find(path.string());
        return it == cells_.end() ? nullptr : it->second;
    }
private:
    std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<DigestCell>> cells_;
};
FileDigests& file_digests() { static FileDigests cache; return cache; }

std::vector<std::filesystem::path> directory_files(const std::filesystem::path& root,
                                                 DirectoryFileSet file_set) {
    std::vector<std::filesystem::path> files;
    if (file_set == DirectoryFileSet::CaptionShards) {
        // These caption loaders consume only tokenizer.json and these shards.
        // A README edit or another model under this directory changes no weights.
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            const auto name = entry.path().filename().string();
            if (entry.is_regular_file() && (name == "tokenizer.json" ||
                (name.rfind("model-", 0) == 0 && name.find(".safetensors") != std::string::npos)))
                files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        return files;
    }
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        const auto filename = entry.path().filename();
        if (filename == ".fpcache" || filename == ".fpcache.tmp") continue;
        if (entry.is_regular_file()) files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}
}  // namespace

void FileContentIdentity::require_current() const {
    if (FileVersion::read(path) != version)
        throw std::runtime_error("model source changed after content resolution: " + path.string());
}

FileContentIdentity file_content_identity(const std::filesystem::path& path) {
    const auto canonical = std::filesystem::canonical(path);
    const auto cell = file_digests().cell(canonical);
    std::lock_guard lock(cell->mu);
    for (int attempt = 0; attempt < 3; ++attempt) {
        const auto version = FileVersion::read(canonical);
        if (!version) throw std::runtime_error("cannot resolve model content: " + canonical.string());
        if (cell->identity && cell->identity->version == version) return *cell->identity;
        const auto hashes = compute_safetensors_hashes(canonical);
        if (!hashes || hashes->file_version != version || FileVersion::read(canonical) != version)
            continue;
        cell->identity = FileContentIdentity{canonical, *version, hashes->sha256_full};
        return *cell->identity;
    }
    throw std::runtime_error("cannot verify stable model content: " + canonical.string());
}

std::optional<FileContentIdentity> known_file_content_identity(const std::filesystem::path& path) {
    std::error_code error;
    const auto canonical = std::filesystem::canonical(path, error);
    if (error) return std::nullopt;
    const auto cell = file_digests().find(canonical);
    if (!cell) return std::nullopt;
    std::unique_lock lock(cell->mu, std::try_to_lock);
    if (!lock || !cell->identity || FileVersion::read(canonical) != cell->identity->version)
        return std::nullopt;
    return cell->identity;
}

bool file_content_identity_in_flight(const std::filesystem::path& path) {
    std::error_code error;
    const auto canonical = std::filesystem::canonical(path, error);
    if (error) return false;
    const auto cell = file_digests().find(canonical);
    if (!cell) return false;
    std::unique_lock lock(cell->mu, std::try_to_lock);
    return !lock;
}

std::string read_versioned_text(const std::filesystem::path& path, const FileVersion& version) {
    constexpr off_t kMaxTextBytes = 256 * 1024 * 1024;
    if (version.size < 0 || version.size > kMaxTextBytes)
        throw std::runtime_error("model text file exceeds size limit: " + path.string());
    UniqueFile file(std::fopen(path.c_str(), "rb"));
    if (!file || FileVersion::read_descriptor(::fileno(file.get())) != version)
        throw std::runtime_error("model text differs from resolved content: " + path.string());
    std::string text(static_cast<std::size_t>(version.size), '\0');
    if (std::fread(text.data(), 1, text.size(), file.get()) != text.size() ||
        std::ferror(file.get()) || FileVersion::read_descriptor(::fileno(file.get())) != version ||
        FileVersion::read(path) != version)
        throw std::runtime_error("model text changed or failed while reading: " + path.string());
    return text;
}

void remember_file_content_identity(const std::filesystem::path& path,
                                    const FileVersion& version,
                                    const std::string& sha256) {
    if (!is_sha256_digest(sha256))
        throw std::invalid_argument("invalid verified SHA-256 digest");
    std::error_code error;
    const auto canonical = std::filesystem::canonical(path, error);
    if (error) return;
    const auto cell = file_digests().cell(canonical);
    std::lock_guard lock(cell->mu);
    if (FileVersion::read(canonical) == version)
        cell->identity = FileContentIdentity{canonical, version, sha256};
}

DirectoryContentIdentity directory_content_identity(const std::filesystem::path& root,
                                                     DirectoryFileSet file_set) {
    DirectoryContentIdentity identity;
    identity.root = std::filesystem::canonical(root);
    identity.file_set = file_set;
    ContentDigest digest;
    digest.field("foxburrow-directory-v1");
    const auto files = directory_files(identity.root, file_set);
    if (files.empty()) throw std::runtime_error("model directory contains no files: " + root.string());
    digest.integer(files.size());
    for (const auto& path : files) {
        auto file = file_content_identity(path);
        digest.field(path.lexically_relative(identity.root).generic_string());
        digest.field(file.sha256);
        // Preserve the lexical path to detect retargeted symlinks as well.
        file.path = path;
        identity.files.push_back(std::move(file));
    }
    identity.sha256 = digest.finish();
    identity.require_current();
    return identity;
}

void DirectoryContentIdentity::require_current() const {
    const auto paths = directory_files(root, file_set);
    if (paths.size() != files.size())
        throw std::runtime_error("model directory changed after content resolution: " + root.string());
    for (std::size_t i = 0; i < paths.size(); ++i) {
        if (paths[i] != files[i].path)
            throw std::runtime_error("model directory changed after content resolution: " + root.string());
        files[i].require_current();
    }
}

void DirectoryContentIdentity::require_member(const std::filesystem::path& path,
                                               const FileVersion& version) const {
    if (member_version(path) != version)
        throw std::runtime_error("model shard differs from resolved content: " + path.string());
}

FileVersion DirectoryContentIdentity::member_version(const std::filesystem::path& path) const {
    const auto found = std::find_if(files.begin(), files.end(), [&](const auto& file) {
        return file.path == path;
    });
    if (found == files.end())
        throw std::runtime_error("file is absent from resolved model source: " + path.string());
    return found->version;
}

}  // namespace foxburrow
