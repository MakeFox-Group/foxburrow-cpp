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

inline std::optional<std::uint64_t> delivery_revision(std::string_view domain,
                                                    std::string_view token) {
    if (!token.starts_with(domain) || token.size() <= domain.size() + 1
        || token[domain.size()] != ':') return std::nullopt;
    token.remove_prefix(domain.size() + 1);
    std::uint64_t revision = 0;
    const auto [end, ec] = std::from_chars(token.data(), token.data() + token.size(), revision);
    if (ec != std::errc{} || end != token.data() + token.size() || revision == 0)
        return std::nullopt;
    return revision;
}

} // namespace foxburrow
