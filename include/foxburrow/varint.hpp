#pragma once

// LEB128 varints and zigzag signed integers (protobuf's wire encodings): the one copy. Used by the SentencePiece
// model reader (gemma3_tokenizer.cpp) and the plan store (plan_store.cpp).

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace foxburrow {

inline void put_varint(std::string& out, std::uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

inline void put_zigzag(std::string& out, std::int64_t v) {
    put_varint(out, (static_cast<std::uint64_t>(v) << 1) ^ static_cast<std::uint64_t>(v >> 63));
}

// Reads one varint of `in` at `at` and moves `at` past it. Throws std::runtime_error ("truncated varint",
// "varint longer than 10 bytes", "varint overflows 64 bits").
inline std::uint64_t get_varint(std::string_view in, std::size_t& at) {
    std::uint64_t value = 0;
    for (int byte = 0; byte < 10; ++byte) {
        if (at >= in.size()) throw std::runtime_error("truncated varint");
        const auto b = static_cast<unsigned char>(in[at++]);
        // (the tenth byte holds bit 63 alone)
        if (byte == 9 && (b & 0x7f) > 1) throw std::runtime_error("varint overflows 64 bits");
        value |= static_cast<std::uint64_t>(b & 0x7f) << (7 * byte);
        if (!(b & 0x80)) return value;
    }
    throw std::runtime_error("varint longer than 10 bytes");
}

inline std::int64_t get_zigzag(std::string_view in, std::size_t& at) {
    const auto v = get_varint(in, at);
    return static_cast<std::int64_t>(v >> 1) ^ -static_cast<std::int64_t>(v & 1);
}

}  // namespace foxburrow
