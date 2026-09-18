#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// Immutable encoded image storage. The transport hands its receive allocation
// to this object, and every request/preparation consumer shares that one owner.
// This keeps the encoded payload bounded by the wire admission limit without a
// second string/vector allocation or a mutable copy hidden in GenerateParams.
class EncodedImageBytes {
public:
    EncodedImageBytes() = default;

    // Convenient for native producers such as base64 mask decoding and tests.
    // Moving a vector preserves its allocation as the authoritative storage.
    EncodedImageBytes(std::vector<std::uint8_t> bytes) {
        auto storage = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
        data_ = storage->data();
        size_ = storage->size();
        owner_ = std::move(storage);
    }

    // Adopt any immutable contiguous allocation whose lifetime is represented
    // by owner. Transport-specific storage stays out of this common header.
    static EncodedImageBytes adopt(std::shared_ptr<const void> owner,
                                   const void* data, std::size_t size) {
        if (size != 0 && (!owner || !data))
            throw std::invalid_argument("encoded image storage has no owner");
        EncodedImageBytes result;
        result.owner_ = std::move(owner);
        result.data_ = static_cast<const std::uint8_t*>(data);
        result.size_ = size;
        return result;
    }

    static EncodedImageBytes take_string(std::string bytes) {
        auto storage = std::make_shared<const std::string>(std::move(bytes));
        const auto* data = reinterpret_cast<const std::uint8_t*>(storage->data());
        const auto size = storage->size();
        return adopt(std::move(storage), data, size);
    }

    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    void reset() noexcept {
        owner_.reset();
        data_ = nullptr;
        size_ = 0;
    }

private:
    std::shared_ptr<const void> owner_;
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace foxburrow
