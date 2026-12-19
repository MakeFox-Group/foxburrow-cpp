#pragma once

// The arena's refusal of an allocation, as its own type (plan DESIGN 9.2 §1). Still a c10::OutOfMemoryError,
// so every torch caller that catches one catches this, and it keeps its dynamic type through ATen's rethrows.
// The rung that refused says whether a torch can help: the budget was short, the driver refused a cuMemCreate,
// or the band's VA is gone (capacity: stripping residency returns bytes); or the bytes were in hand and a map,
// a peer, a capture window or the driver-claim cap refused (byte gate: no torch can reach it). An unknown rung
// is byte gate: the non-destructive default costs one requeue, the destructive one torched a healthy peer.

#include "foxburrow/vmm_space.hpp"

#include <c10/util/Exception.h>

#include <string>
#include <utility>

namespace foxburrow {

class ArenaOutOfMemory final : public c10::OutOfMemoryError {
public:
    ArenaOutOfMemory(fb::VmmSpace::Reason refused_by, const c10::SourceLocation& where, std::string message)
        : c10::OutOfMemoryError(where, std::move(message)), refused_by_(refused_by) {}

    fb::VmmSpace::Reason refused_by() const noexcept { return refused_by_; }
    bool capacity() const noexcept {
        using R = fb::VmmSpace::Reason;
        return refused_by_ == R::budget || refused_by_ == R::driver_shortfall || refused_by_ == R::va_exhausted;
    }

private:
    fb::VmmSpace::Reason refused_by_;
};

}  // namespace foxburrow
