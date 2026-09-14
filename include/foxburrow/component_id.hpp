#pragma once

#include "foxburrow/content_digest.hpp"
#include <c10/core/ScalarType.h>

// component_id.hpp — the THREE distinct identities the scheduler keys on
// (spec §7.6.2, code-design "two content hashes are distinct and must not be
// unified"). Conflating any two is a correctness bug:
//
//   LogicalId          — affinity key. "This is the SDXL UNet for checkpoint X."
//                        Stable across byte-identical reloads; drives routing
//                        affinity + the keeper-lease's per-logical-M record.
//   ComponentPayloadHash — RESIDENCY identity. A content hash over the actual
//                        model bytes (SHA-256). Two components with the same
//                        LogicalId but different bytes (e.g. fp8 vs bf16 variant)
//                        are DIFFERENT residents. Drives the switch-cost
//                        component-delta + the VRAM ledger residency key.
//   ResultContentKey   — the once-token referent (spec §SA.3.3 / §SA.6.5). A
//                        hash over (latent ∥ stage_group), keying exactly-once
//                        DELIVERY. NEVER unified with the residency hash.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <stdexcept>
#include <system_error>

namespace foxburrow {

// 128-bit content digest (we carry the low 128 bits of SHA-256; the full
// digest is overkill for an in-process residency/delivery key and 128 bits makes
// the struct trivially hashable + comparable).
struct Digest128 {
    std::uint64_t hi = 0;
    std::uint64_t lo = 0;
    friend bool operator==(const Digest128& a, const Digest128& b) { return a.hi == b.hi && a.lo == b.lo; }
    friend bool operator!=(const Digest128& a, const Digest128& b) { return !(a == b); }
    [[nodiscard]] bool is_zero() const noexcept { return hi == 0 && lo == 0; }
    [[nodiscard]] std::string hex() const;
};

// Affinity key: human/stable logical name (e.g. "sdxl:unet:novaFurryXL_V160").
struct LogicalId {
    std::string value;
    friend bool operator==(const LogicalId& a, const LogicalId& b) { return a.value == b.value; }
    friend bool operator!=(const LogicalId& a, const LogicalId& b) { return !(a == b); }
    [[nodiscard]] bool empty() const noexcept { return value.empty(); }
};

// Residency identity (SHA-256 over the complete component payload).
struct ComponentPayloadHash {
    Digest128 digest;
    friend bool operator==(const ComponentPayloadHash& a, const ComponentPayloadHash& b) { return a.digest == b.digest; }
    friend bool operator!=(const ComponentPayloadHash& a, const ComponentPayloadHash& b) { return !(a == b); }
    [[nodiscard]] bool valid() const noexcept { return !digest.is_zero(); }
};

// Once-token referent (sha256 over latent ∥ stage_group, low 128 bits).
struct ResultContentKey {
    Digest128 digest;
    friend bool operator==(const ResultContentKey& a, const ResultContentKey& b) { return a.digest == b.digest; }
    friend bool operator!=(const ResultContentKey& a, const ResultContentKey& b) { return !(a == b); }
    [[nodiscard]] bool valid() const noexcept { return !digest.is_zero(); }
};

// FNV-1a 128-bit-ish fold for an in-process content key. NOT a cryptographic
// hash. Retained for legacy result/affinity keys; model ownership uses the
// cryptographic payload_hash_of and full Weights digests below.
inline Digest128 fold_digest(std::string_view bytes) noexcept {
    auto fnv = [](std::string_view s, std::uint64_t seed) noexcept {
        std::uint64_t h = seed;
        for (unsigned char c : s) { h ^= c; h *= 0x100000001b3ull; }
        return h;
    };
    return Digest128{fnv(bytes, 0xcbf29ce484222325ull),
                     fnv(bytes, 0xcbf29ce484222325ull ^ 0x9e3779b97f4a7c15ull)};
}

inline std::string Digest128::hex() const {
    static constexpr char d[] = "0123456789abcdef";
    std::string out(32, '0');
    auto put = [&](std::uint64_t v, int off) {
        for (int i = 15; i >= 0; --i) { out[off + i] = d[v & 0xF]; v >>= 4; }
    };
    put(hi, 0);
    put(lo, 16);
    return out;
}

// Full verified content, memoized by replacement/write-aware file version.
// Paths and timestamps invalidate the memo; they never identify model bytes.
inline std::string content_tag(const std::filesystem::path& path) {
    return std::filesystem::is_directory(path)
        ? directory_content_identity(path).sha256 : file_content_identity(path).sha256;
}

// Inverse of Digest128::hex() — parse 32 hex chars back to a digest (for the
// .fpcache-persisted payloads). Returns zero on any malformed input.
inline Digest128 digest_from_hex(std::string_view s) noexcept {
    if (s.size() != 32) return Digest128{};
    auto parse16 = [](std::string_view h) noexcept {
        std::uint64_t v = 0;
        for (char c : h) {
            std::uint64_t nib;
            if      (c >= '0' && c <= '9') nib = static_cast<std::uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') nib = static_cast<std::uint64_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') nib = static_cast<std::uint64_t>(c - 'A' + 10);
            else return std::uint64_t{0};
            v = (v << 4) | nib;
        }
        return v;
    };
    return Digest128{parse16(s.substr(0, 16)), parse16(s.substr(16, 16))};
}
inline ComponentPayloadHash payload_from_hex(std::string_view s) noexcept {
    return ComponentPayloadHash{digest_from_hex(s)};
}

inline ComponentPayloadHash payload_hash_of(std::string_view component_bytes_or_digest) {
    ContentDigest digest;
    digest.field("foxburrow-payload-v1");
    digest.field(component_bytes_or_digest);
    return payload_from_hex(digest.finish().substr(32));
}

// Component masters and their device residency use this same identity. The
// source digest alone cannot identify an FP16/BF16 conversion or distinguish
// two modules consuming different parts of one checkpoint.
inline ComponentPayloadHash component_representation_hash(
    const ComponentPayloadHash& payload, c10::ScalarType dtype,
    std::string_view slot) {
    if (!payload.valid() || slot.empty())
        throw std::invalid_argument("component representation requires content and slot");
    return payload_hash_of(payload.digest.hex() + ":" +
                           std::to_string(static_cast<int>(dtype)) + ":" +
                           std::string(slot));
}

inline ResultContentKey result_key_of(std::string_view latent_bytes, std::string_view stage_group) noexcept {
    // (latent ∥ stage_group) — concatenation order is fixed by the spec.
    std::string buf;
    buf.reserve(latent_bytes.size() + stage_group.size() + 1);
    buf.append(latent_bytes);
    buf.push_back('\x1f');                      // unit separator so a∥b ≠ a'∥b'
    buf.append(stage_group);
    return ResultContentKey{fold_digest(buf)};
}

}  // namespace foxburrow

template <>
struct std::hash<foxburrow::Digest128> {
    std::size_t operator()(const foxburrow::Digest128& d) const noexcept {
        return std::hash<std::uint64_t>{}(d.hi) ^ (std::hash<std::uint64_t>{}(d.lo) << 1);
    }
};
template <>
struct std::hash<foxburrow::ComponentPayloadHash> {
    std::size_t operator()(const foxburrow::ComponentPayloadHash& c) const noexcept {
        return std::hash<foxburrow::Digest128>{}(c.digest);
    }
};
template <>
struct std::hash<foxburrow::ResultContentKey> {
    std::size_t operator()(const foxburrow::ResultContentKey& r) const noexcept {
        return std::hash<foxburrow::Digest128>{}(r.digest);
    }
};
