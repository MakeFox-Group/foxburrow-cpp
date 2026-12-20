#include "foxburrow/content_digest.hpp"
#include "foxburrow/model_file_unreadable.hpp"   // throw_model_file_changed / throw_model_file_error: the one throw of each

#include "foxburrow/checksum.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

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

void FileContentIdentity::require_current() const {
    // (a stat that fails is its own typed failure, with its errno: never read as "changed")
    if (*model_file_version_now(path) != version)
        throw_model_file_changed(path, "model source changed after content resolution: " + path.string());
}

std::string read_versioned_text(const std::filesystem::path& path, const FileVersion& version) {
    constexpr off_t kMaxTextBytes = 256 * 1024 * 1024;
    if (version.size < 0 || version.size > kMaxTextBytes)
        throw JobFailure(ErrorReason::ModelUnusable, "model text file exceeds size limit: " + path.string());
    UniqueFile file(std::fopen(path.c_str(), "rb"));
    if (!file) throw_model_file_error(errno, path, "open");
    if (descriptor_version_now(::fileno(file.get()), path) != version)
        throw_model_file_changed(path, "model text differs from resolved content: " + path.string());
    std::string text(static_cast<std::size_t>(version.size), '\0');
    const auto read = std::fread(text.data(), 1, text.size(), file.get());
    // ("pread": the failed READ of the file, as the unreadable list records it; stdio reads it here)
    if (std::ferror(file.get())) throw_model_file_error(errno ? errno : EIO, path, "pread");
    if (read != text.size() || descriptor_version_now(::fileno(file.get()), path) != version ||
        *model_file_version_now(path) != version)
        throw_model_file_changed(path, "model text changed while reading: " + path.string());
    return text;
}

}  // namespace foxburrow
