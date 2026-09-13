#pragma once

#include <cstddef>
#include <functional>

namespace foxburrow {

// identity, physical capacity, funding pool (null for unconverted allocations).
using HostAllocationVisitor =
    std::function<void(const void*, std::size_t, const void*)>;

// A pre-funded host allocation binds its physical identity before allocation.
// The storage owner retains this claim through its final successful release.
class HostStorageClaim {
public:
    virtual ~HostStorageClaim() = default;
    virtual void bind(const void* allocation_identity) = 0;
    virtual const void* accounting_owner() const noexcept = 0;
};

}  // namespace foxburrow
