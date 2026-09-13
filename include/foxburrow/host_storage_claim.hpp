#pragma once

namespace foxburrow {

// A pre-funded host allocation binds its physical identity before allocation.
// The storage owner retains this claim through its final successful release.
class HostStorageClaim {
public:
    virtual ~HostStorageClaim() = default;
    virtual void bind(const void* allocation_identity) = 0;
};

}  // namespace foxburrow
