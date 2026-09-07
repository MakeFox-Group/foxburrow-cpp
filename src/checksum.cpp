#include "foxburrow/checksum.hpp"
#include "foxburrow/versioned_file_cache.hpp"

#include <openssl/evp.h>

#include <fcntl.h>     // posix_fadvise
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace foxburrow {

namespace {

std::string hex_digest(const unsigned char* d, unsigned int n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2, '\0');
    for (unsigned i = 0; i < n; ++i) {
        out[2 * i]     = kHex[d[i] >> 4];
        out[2 * i + 1] = kHex[d[i] & 0xF];
    }
    return out;
}

std::optional<FileVersion> descriptor_version(std::FILE* file) {
    return FileVersion::read_descriptor(::fileno(file));
}

}  // namespace

std::string sha256_file(const std::filesystem::path& path,
                        std::size_t chunk_bytes,
                        const std::function<bool(std::uintmax_t, std::uintmax_t)>& progress)
{
    const auto before = FileVersion::read(path);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
    std::FILE* fp = file.get();
    if (!fp || !before || chunk_bytes == 0 || descriptor_version(fp) != before) return {};

    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr)) {
        return {};
    }

    const auto total = static_cast<std::uintmax_t>(before->size);
    std::uintmax_t done = 0;
    std::vector<unsigned char> buf(chunk_bytes);

    while (true) {
        std::size_t n = std::fread(buf.data(), 1, buf.size(), fp);
        if (n == 0) break;
        if (!EVP_DigestUpdate(ctx.get(), buf.data(), n)) {
            return {};
        }
        done += n;
        if (progress && !progress(done, total)) {
            return {};
        }
    }
    if (std::ferror(fp) || done != total || descriptor_version(fp) != before ||
        FileVersion::read(path) != before) return {};

    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int digest_len = 0;
    if (!EVP_DigestFinal_ex(ctx.get(), digest, &digest_len)) return {};
    return hex_digest(digest, digest_len);
}

std::optional<SafetensorsHashes> compute_safetensors_hashes(
    const std::filesystem::path& path,
    std::size_t chunk_bytes,
    const std::function<bool(std::uintmax_t, std::uintmax_t)>& progress)
{
    const auto before = FileVersion::read(path);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
    std::FILE* fp = file.get();
    if (!fp || !before || chunk_bytes == 0 || descriptor_version(fp) != before) return std::nullopt;

    // Hashing reads the WHOLE file. On a busy box the hasher runs many threads
    // over the entire model library (tens of TB), so if we let those reads
    // accumulate in the page cache they evict everything else and drive the host
    // into swap (whole-system lag). Read sequentially and drop each consumed
    // range from the page cache as we go, keeping the hasher near cache-neutral.
    const int fd = ::fileno(fp);
    if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    // Parse the 8-byte little-endian header length so we know where the data
    // section starts. If the file isn't a valid safetensors (too short, header
    // length absurdly large) we still compute sha256_full and just leave
    // sha256_data empty.
    std::uint64_t header_len = 0;
    bool have_header_offset = false;
    std::uintmax_t data_start = 0;
    {
        unsigned char prefix[8];
        if (std::fread(prefix, 1, 8, fp) == 8) {
            // little-endian u64
            for (int i = 0; i < 8; ++i) {
                header_len |= static_cast<std::uint64_t>(prefix[i]) << (i * 8);
            }
            // Cap at 256 MiB — anything larger is almost certainly garbage.
            if (header_len > 0 && header_len < (256ULL * 1024 * 1024)) {
                data_start = 8ULL + header_len;
                have_header_offset = true;
            }
        }
        // Rewind for the main read.
        std::rewind(fp);
    }

    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> full_ctx(
        EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> data_ctx(
        EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    if (!full_ctx || !data_ctx ||
        !EVP_DigestInit_ex(full_ctx.get(), EVP_sha256(), nullptr) ||
        !EVP_DigestInit_ex(data_ctx.get(), EVP_sha256(), nullptr))
    {
        return std::nullopt;
    }

    const auto total = static_cast<std::uintmax_t>(before->size);
    std::uintmax_t done = 0;
    std::vector<unsigned char> buf(chunk_bytes);

    while (true) {
        const std::size_t n = std::fread(buf.data(), 1, buf.size(), fp);
        if (n == 0) break;

        if (!EVP_DigestUpdate(full_ctx.get(), buf.data(), n)) {
            return std::nullopt;
        }

        // Update the data-section context with whatever portion of this
        // chunk falls past the JSON header boundary. Two-buffer logic:
        // if the chunk straddles the boundary, hash only the tail.
        if (have_header_offset) {
            if (done + n <= data_start) {
                // Entire chunk is in the header — skip.
            } else if (done >= data_start) {
                // Entire chunk is in the data section.
                if (!EVP_DigestUpdate(data_ctx.get(), buf.data(), n)) {
                    return std::nullopt;
                }
            } else {
                // Chunk straddles. Skip the first (data_start - done) bytes.
                const std::size_t skip = static_cast<std::size_t>(data_start - done);
                if (!EVP_DigestUpdate(data_ctx.get(),
                                      buf.data() + skip, n - skip))
                {
                    return std::nullopt;
                }
            }
        }

        // Drop the just-read range from the page cache so the hasher's
        // footprint stays flat instead of growing by the whole file.
        if (fd >= 0)
            ::posix_fadvise(fd, static_cast<off_t>(done),
                            static_cast<off_t>(n), POSIX_FADV_DONTNEED);

        done += n;
        if (progress && !progress(done, total)) {
            return std::nullopt;
        }
    }
    if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (std::ferror(fp) || done != total || descriptor_version(fp) != before ||
        FileVersion::read(path) != before) return std::nullopt;

    SafetensorsHashes out;
    out.file_version = *before;
    unsigned char d[EVP_MAX_MD_SIZE];
    unsigned int dn = 0;
    if (!EVP_DigestFinal_ex(full_ctx.get(), d, &dn)) return std::nullopt;
    out.sha256_full = hex_digest(d, dn);
    if (have_header_offset) {
        if (!EVP_DigestFinal_ex(data_ctx.get(), d, &dn)) return std::nullopt;
        out.sha256_data = hex_digest(d, dn);
    }
    return out;
}

}  // namespace foxburrow
