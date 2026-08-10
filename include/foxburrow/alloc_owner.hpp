// alloc_owner.hpp — the allocator's pointer back to the REAL owning object.
//
// Owner directive (2026-08-10): everything in the CUDA allocator carries a
// pointer to the C++ object whose bytes it holds — a Model<UNet> master, a
// VAE master — so diagnostics read `model.name` off the live object instead
// of a copied string that can go stale. Only allocations with no object
// behind them (stage scratch, library workspaces) fall back to a generic
// string tag.
//
// This header is deliberately dependency-free: the fb allocator layer sits
// below models and cannot include them; models include THIS and implement
// the one virtual. Blocks hold weak_ptr — an expired owner with live blocks
// is itself a leak finding the memory map prints as such, never a dangling
// dereference.

#pragma once

#include <string>

namespace fb {

class AllocOwner {
public:
    virtual ~AllocOwner() = default;
    // The object's own name, read live ("yiffymix_v52XL.unet").
    [[nodiscard]] virtual std::string alloc_owner_name() const = 0;
};

}  // namespace fb
