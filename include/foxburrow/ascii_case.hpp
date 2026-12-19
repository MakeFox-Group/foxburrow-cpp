#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace foxburrow {

// THE ASCII CASE RULES, once. Every name, word and digest the burrow compares or keys without regard to
// case goes through these: model, LoRA and unit names, hashes, scheduler and sampler words, config words,
// PCI bus ids. ASCII letters only, and independent of the C locale (std::tolower is the locale's; no byte
// over 127 is a letter of anything compared here, and none may change under a locale).

constexpr char ascii_lower(char c) noexcept {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr char ascii_upper(char c) noexcept {
    return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
}

inline std::string ascii_lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = ascii_lower(c);
    return out;
}

inline std::string ascii_upper(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = ascii_upper(c);
    return out;
}

constexpr bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    return true;
}

constexpr bool ascii_istarts_with(std::string_view text, std::string_view prefix) noexcept {
    return text.size() >= prefix.size() && ascii_iequals(text.substr(0, prefix.size()), prefix);
}

constexpr bool ascii_iends_with(std::string_view text, std::string_view suffix) noexcept {
    return text.size() >= suffix.size() && ascii_iequals(text.substr(text.size() - suffix.size()), suffix);
}

}  // namespace foxburrow
