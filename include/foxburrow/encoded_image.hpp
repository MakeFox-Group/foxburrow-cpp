#pragma once

#include "foxburrow/host_storage_claim.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <mutex>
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
        const auto* data = storage->data();
        const auto size = storage->size();
        const auto allocation = storage->capacity() * sizeof(std::uint8_t);
        state_ = make_state(std::move(storage), data, size, allocation);
    }

    // Adopt any immutable contiguous allocation whose lifetime is represented
    // by owner. Transport-specific storage stays out of this common header.
    static EncodedImageBytes adopt(std::shared_ptr<const void> owner,
                                   const void* data, std::size_t size,
                                   std::size_t allocation_bytes = 0) {
        if (size != 0 && (!owner || !data))
            throw std::invalid_argument("encoded image storage has no owner");
        EncodedImageBytes result;
        result.state_ = make_state(std::move(owner), data, size,
            allocation_bytes ? allocation_bytes : size);
        return result;
    }

    static EncodedImageBytes take_string(std::string bytes) {
        auto storage = std::make_shared<const std::string>(std::move(bytes));
        const auto* data = reinterpret_cast<const std::uint8_t*>(storage->data());
        const auto size = storage->size();
        const auto allocation = storage->capacity() + 1;
        return adopt(std::move(storage), data, size, allocation);
    }

    const std::uint8_t* data() const {
        if (!state_ || state_->size == 0) return nullptr;
        std::lock_guard lock(state_->mu);
        if (!state_->owner || !state_->data)
            throw std::logic_error("encoded image storage was accessed after preparation");
        return state_->data;
    }
    std::size_t size() const noexcept { return state_ ? state_->size : 0; }
    std::size_t allocation_bytes() const noexcept {
        return state_ ? state_->allocation_bytes : 0;
    }
    bool empty() const noexcept { return size() == 0; }
    bool funded() const {
        if (!state_ || state_->size == 0) return true;
        std::lock_guard lock(state_->mu);
        return static_cast<bool>(state_->claim) || !state_->owner;
    }

    // Retain the authoritative host-ledger claim already bound to this receive
    // allocation. All copies share this state, so a copied GenerateParams
    // cannot charge it twice.
    void retain_funding(std::shared_ptr<HostStorageClaim> claim) const {
        if (!state_ || state_->size == 0) return;
        if (!claim) throw std::invalid_argument("encoded image funding claim is empty");
        std::lock_guard lock(state_->mu);
        if (state_->claim) {
            if (state_->claim->accounting_owner() != claim->accounting_owner())
                throw std::logic_error("encoded image was funded by another host domain");
            return;
        }
        if (!state_->owner || !state_->data)
            throw std::logic_error("cannot fund released encoded image storage");
        state_->claim = std::move(claim);
    }

    // Called after every CPU preparation consumer has published its derived
    // input. Logical presence/size remain available to later stage control
    // flow, but the receive allocation and its matching ledger charge retire
    // together. A later byte read is a lifetime error rather than a UAF.
    void release_storage() const noexcept {
        if (!state_) return;
        std::lock_guard lock(state_->mu);
        state_->owner.reset();
        state_->claim.reset();
        state_->data = nullptr;
    }

    void reset() noexcept {
        state_.reset();
    }

private:
    struct State {
        mutable std::mutex mu;
        std::shared_ptr<const void> owner;
        std::shared_ptr<HostStorageClaim> claim;
        const std::uint8_t* data = nullptr;
        std::size_t size = 0;
        std::size_t allocation_bytes = 0;
    };
    static std::shared_ptr<State> make_state(std::shared_ptr<const void> owner,
                                             const void* data, std::size_t size,
                                             std::size_t allocation_bytes) {
        auto state = std::make_shared<State>();
        state->owner = std::move(owner);
        state->data = static_cast<const std::uint8_t*>(data);
        state->size = size;
        state->allocation_bytes = allocation_bytes;
        return state;
    }
    std::shared_ptr<State> state_;
};

}  // namespace foxburrow
