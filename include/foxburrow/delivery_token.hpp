#pragma once

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace foxburrow {

inline std::string delivery_token(std::string_view domain, std::uint64_t revision) {
    return revision ? std::string(domain) + ":" + std::to_string(revision) : std::string{};
}

// A RESULT token: "<domain>:<revision>-<secret>". The revision is a small
// process-wide counter and says WHICH bytes; the secret is 128 random bits
// minted with it (JobResult::secret) and says the caller was TOLD about them.
// Clients treat the whole string as opaque -- the bot checks the
// "<instance>:result:" prefix and echoes the exact value back as If-Match --
// so the suffix rides through unchanged.
inline std::string delivery_token(std::string_view domain, std::uint64_t revision,
                                  std::string_view secret) {
    if (!revision) return {};
    std::string out = std::string(domain) + ":" + std::to_string(revision);
    if (!secret.empty()) { out += '-'; out += secret; }
    return out;
}

struct DeliveryCredential {
    std::uint64_t revision = 0;
    std::string   secret;      // empty if the token carried none
};

// Parse "<domain>:<revision>[-<secret>]". Nullopt on any malformation.
inline std::optional<DeliveryCredential> delivery_credential(std::string_view domain,
                                                             std::string_view token) {
    if (!token.starts_with(domain) || token.size() <= domain.size() + 1
        || token[domain.size()] != ':') return std::nullopt;
    token.remove_prefix(domain.size() + 1);
    std::string_view rev = token, sec;
    if (const auto dash = token.find('-'); dash != std::string_view::npos) {
        rev = token.substr(0, dash);
        sec = token.substr(dash + 1);
        if (sec.empty()) return std::nullopt;
    }
    std::uint64_t revision = 0;
    const auto [end, ec] = std::from_chars(rev.data(), rev.data() + rev.size(), revision);
    if (ec != std::errc{} || end != rev.data() + rev.size() || revision == 0)
        return std::nullopt;
    return DeliveryCredential{revision, std::string(sec)};
}

// Revision only. Kept for the domains that carry no secret (":terminal");
// tolerates a "-<secret>" suffix so a result token still yields its revision.
inline std::optional<std::uint64_t> delivery_revision(std::string_view domain,
                                                    std::string_view token) {
    const auto c = delivery_credential(domain, token);
    if (!c) return std::nullopt;
    return c->revision;
}

// Constant-time equality for secrets: an early-out comparison leaks how many
// leading bytes matched through timing. A length mismatch is decided without
// touching the bytes, which leaks nothing (the format is public).
inline bool secret_equals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    return diff == 0;
}

} // namespace foxburrow
