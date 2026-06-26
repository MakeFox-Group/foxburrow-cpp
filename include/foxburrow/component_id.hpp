#pragma once

// component_id.hpp — the THREE distinct identities the scheduler keys on
// (spec §7.6.2, code-design "two content hashes are distinct and must not be
// unified"). Conflating any two is a correctness bug:
//
//   LogicalId          — affinity key. "This is the SDXL UNet for checkpoint X."
//                        Stable across byte-identical reloads; drives routing
//                        affinity + the keeper-lease's per-logical-M record.
//   ComponentPayloadHash — RESIDENCY identity. A content hash over the actual
//                        model bytes (BLAKE3). Two components with the same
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
#include <system_error>

namespace foxburrow {

// 128-bit content digest (we carry the low 128 bits of BLAKE3/sha256; the full
// digest is overkill for an in-process residency/delivery key and 128 bits makes
// the struct trivially hashable + comparable).
struct Digest128 {
    std::uint64_t hi = 0;
    std::uint64_t lo = 0;
    friend bool operator==(const Digest128&, const Digest128&) = default;
    [[nodiscard]] bool is_zero() const noexcept { return hi == 0 && lo == 0; }
    [[nodiscard]] std::string hex() const;
};

// Affinity key: human/stable logical name (e.g. "sdxl:unet:novaFurryXL_V160").
struct LogicalId {
    std::string value;
    friend bool operator==(const LogicalId&, const LogicalId&) = default;
    [[nodiscard]] bool empty() const noexcept { return value.empty(); }
};

// Residency identity (BLAKE3 over the component's on-disk/in-VRAM payload bytes).
struct ComponentPayloadHash {
    Digest128 digest;
    friend bool operator==(const ComponentPayloadHash&, const ComponentPayloadHash&) = default;
    [[nodiscard]] bool valid() const noexcept { return !digest.is_zero(); }
};

// Once-token referent (sha256 over latent ∥ stage_group, low 128 bits).
struct ResultContentKey {
    Digest128 digest;
    friend bool operator==(const ResultContentKey&, const ResultContentKey&) = default;
    [[nodiscard]] bool valid() const noexcept { return !digest.is_zero(); }
};

// FNV-1a 128-bit-ish fold for an in-process content key. NOT a cryptographic
// hash; the residency/delivery keys only need collision-resistance within a
// process lifetime, and the real model-bytes BLAKE3 is computed by the loader
// (this folds that digest's bytes, or any byte span, into a Digest128).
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

inline ComponentPayloadHash payload_hash_of(std::string_view component_bytes_or_digest) noexcept {
    return ComponentPayloadHash{fold_digest(component_bytes_or_digest)};
}

// Size/mtime fingerprint of a source file — the SAME helper the dispatcher uses
// to derive the .fpcache-persisted SDXL component payload key (§7.6.2). An
// in-place file replacement (same path, different bytes) yields a NEW tag, so a
// content-addressed cache keyed off it never serves a stale module. Used by the
// Z-Image / Flux2 VAE caches (which lack a precomputed BLAKE3 payload) to mint a
// stable residency key: payload_hash_of(content_tag(path) + ":vae").
inline std::string content_tag(const std::filesystem::path& path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    const auto mt = std::filesystem::last_write_time(path, ec).time_since_epoch().count();
    return std::to_string(static_cast<unsigned long long>(ec ? 0 : sz)) + "_"
         + std::to_string(static_cast<long long>(mt));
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
