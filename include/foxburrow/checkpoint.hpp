#pragma once

#include <cstddef>

namespace foxburrow {

// Polymorphic base for every host-RAM baked/loaded model held in the shared
// checkpoint cache (`Cache<Checkpoint>`, bounded by [caches] checkpoint_gib).
//
// SDXLCheckpoint and AnimaCheckpoint (and any future family) derive from this, so a
// SINGLE cache pool holds them all and evicts cross-family by one LRU. `Cache<T>`
// requires only `T::bytes() const noexcept` and stores `shared_ptr<const T>`, never a
// T by value — so an abstract base is a drop-in T with no changes to cache.hpp.
//
// Callers downcast the cache's `shared_ptr<const Checkpoint>` to the concrete family
// with `std::static_pointer_cast`: the cache KEY (path) encodes the family, so an
// SDXL key can never return an Anima entry — the cast is sound, not a dynamic guess.
struct Checkpoint {
    virtual ~Checkpoint() = default;
    // Host-RAM bytes this value holds — the cache's byte-budget accounting term.
    virtual std::size_t bytes() const noexcept = 0;
};

}  // namespace foxburrow
