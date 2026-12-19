#pragma once

#include "foxburrow/failure.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace foxburrow {

// Supported metadata envelope, independent of the tensor-data/RAM pool budget.
// The byte ceiling matches the safetensors format's 100 MB header limit. The
// structural limits also bound DOM expansion from many tiny JSON values.
struct SafetensorsMetadataLimits {
    static constexpr std::size_t header_bytes = 100'000'000;
    static constexpr std::size_t tensors = 100'000;
    static constexpr std::size_t rank = 32;
    static constexpr std::size_t json_events = 2'000'000;
    static constexpr int nesting = 8;
};

struct SafetensorsMetadata {
    nlohmann::json header;
    std::size_t bytes;
};

// The header's JSON text, parsed and checked: the limits above, an object, and
// every tensor entry with a shape array within the rank limit whose elements
// are integers from 0 to INT64_MAX (a float or a larger number is no dimension:
// a reader's get<int64_t> would truncate or wrap it). THE parser of a
// safetensors header: a file's header (read_safetensors_metadata) and a header
// handed over without its file (the classify call) both go through it.
inline nlohmann::json parse_safetensors_metadata(std::string_view text) {
    if (text.size() > SafetensorsMetadataLimits::header_bytes)
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors header exceeds the 100 MB metadata limit");
    // SAX preflight bounds structure without constructing a DOM. A DOM parse
    // callback is deliberately avoided: its object-end cleanup can rescan the
    // parent map for every child, making wide tensor indexes quadratic.
    class EnvelopeCheck final : public nlohmann::json_sax<nlohmann::json> {
    public:
        bool null() override { return event(); }
        bool boolean(bool) override { return event(); }
        bool number_integer(number_integer_t) override { return event(); }
        bool number_unsigned(number_unsigned_t) override { return event(); }
        bool number_float(number_float_t, const string_t&) override { return event(); }
        bool string(string_t&) override { return event(); }
        bool binary(binary_t&) override { return event(); }
        bool start_object(std::size_t) override { return start(); }
        bool start_array(std::size_t) override { return start(); }
        bool end_object() override { --depth_; return event(); }
        bool end_array() override { --depth_; return event(); }
        bool key(string_t& key) override {
            if (depth_ == 1 && key != "__metadata__" &&
                ++tensors_ > SafetensorsMetadataLimits::tensors)
                throw JobFailure(ErrorReason::ModelUnusable, "safetensors tensor count limit exceeded");
            return event();
        }
        bool parse_error(std::size_t, const std::string&,
                         const nlohmann::detail::exception& e) override {
            throw JobFailure(ErrorReason::ModelUnusable,
                             std::string("safetensors header JSON parse error: ") + e.what());
        }
    private:
        bool start() {
            if (++depth_ > SafetensorsMetadataLimits::nesting)
                throw JobFailure(ErrorReason::ModelUnusable, "safetensors metadata nesting limit exceeded");
            return event();
        }
        bool event() {
            if (++events_ > SafetensorsMetadataLimits::json_events)
                throw JobFailure(ErrorReason::ModelUnusable, "safetensors metadata structure limit exceeded");
            return true;
        }
        int depth_ = 0;
        std::size_t tensors_ = 0;
        std::size_t events_ = 0;
    } envelope;
    if (!nlohmann::json::sax_parse(text.begin(), text.end(), &envelope))
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors header JSON parse failed");
    auto header = nlohmann::json::parse(text.begin(), text.end());
    if (!header.is_object())
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors header must be an object");
    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& entry = it.value();
        if (!entry.is_object() || !entry.contains("shape") ||
            !entry["shape"].is_array())
            throw JobFailure(ErrorReason::ModelUnusable, "safetensors entry has no shape array: " + it.key());
        if (entry["shape"].size() > SafetensorsMetadataLimits::rank)
            throw JobFailure(ErrorReason::ModelUnusable, "safetensors tensor rank limit exceeded: " + it.key());
        for (const auto& d : entry["shape"])
            if (!d.is_number_integer() ||
                (d.is_number_unsigned() ? d.get<std::uint64_t>() > static_cast<std::uint64_t>(INT64_MAX)
                                        : d.get<std::int64_t>() < 0))
                throw JobFailure(ErrorReason::ModelUnusable,
                                 "safetensors shape element is not a dimension: " + it.key());
    }
    return header;
}

// read_exact(dst, bytes, offset) must either fill the requested region or throw.
// Length is checked before allocating the header; callers use the same parser
// for discovery and full model reads.
template <typename ReadExact>
SafetensorsMetadata read_safetensors_metadata(std::uint64_t file_bytes,
                                              ReadExact&& read_exact) {
    if (file_bytes < 8)
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors file is smaller than its length prefix");
    std::array<unsigned char, 8> prefix{};
    read_exact(prefix.data(), prefix.size(), 0);
    std::uint64_t length = 0;
    for (std::size_t i = 0; i < prefix.size(); ++i)
        length |= static_cast<std::uint64_t>(prefix[i]) << (8 * i);
    if (length > file_bytes - 8)
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors header length exceeds file size");
    if (length > SafetensorsMetadataLimits::header_bytes)
        throw JobFailure(ErrorReason::ModelUnusable, "safetensors header exceeds the 100 MB metadata limit");

    std::string buffer(static_cast<std::size_t>(length), '\0');
    read_exact(buffer.data(), buffer.size(), 8);
    return {parse_safetensors_metadata(buffer), static_cast<std::size_t>(length)};
}

}  // namespace foxburrow
