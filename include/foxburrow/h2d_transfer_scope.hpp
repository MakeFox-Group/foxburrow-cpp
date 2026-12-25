#pragma once

#include "foxburrow/io_meter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace foxburrow {

// A thread's host-to-device transfer tally, sampled by ComponentLoadScope (and LoraBakeScope) across its window
// and telescoped net of nested scopes: the attempted bytes, and the staging ring's copies (E53) -- how many, how
// many on a slot fill's own stream, and how long they waited for a staging buffer (event: its DMA still running;
// free list: every buffer lent out). Monotone per thread; never reset.
struct H2DTally {
    std::uint64_t bytes = 0, copies = 0, fill_copies = 0, event_wait_ns = 0, freelist_wait_ns = 0;
    H2DTally operator-(const H2DTally& o) const noexcept {
        return {bytes - o.bytes, copies - o.copies, fill_copies - o.fill_copies, event_wait_ns - o.event_wait_ns,
                freelist_wait_ns - o.freelist_wait_ns};
    }
    H2DTally& operator+=(const H2DTally& o) noexcept {
        bytes += o.bytes; copies += o.copies; fill_copies += o.fill_copies; event_wait_ns += o.event_wait_ns;
        freelist_wait_ns += o.freelist_wait_ns;
        return *this;
    }
    // (each field the smaller: a nested window's share never exceeds the enclosing window's)
    static H2DTally least(const H2DTally& a, const H2DTally& b) noexcept {
        return {std::min(a.bytes, b.bytes), std::min(a.copies, b.copies), std::min(a.fill_copies, b.fill_copies),
                std::min(a.event_wait_ns, b.event_wait_ns), std::min(a.freelist_wait_ns, b.freelist_wait_ns)};
    }
};
// This thread's tally so far.
H2DTally component_h2d() noexcept;
// Thread-local attempted weight bytes, sampled by ComponentLoadScope.
void add_component_h2d_bytes(std::size_t bytes);
// (E53) one staging-ring copy of this thread's: on a fill stream or not, and its buffer waits.
void add_component_h2d_copy(bool fill, std::uint64_t event_wait_ns, std::uint64_t freelist_wait_ns) noexcept;

// Shared accounting for staging-ring and direct tensor weight uploads. Bytes
// mean ATTEMPTED transfer bytes, including a failed or partially enqueued copy;
// a retry counts again. Time is host time spent in the copy/enqueue operation,
// including its staging/waits. Neither number claims completed device DMA.
class H2DTransferScope {
public:
    explicit H2DTransferScope(std::size_t bytes, bool active = true) {
        if (active && bytes != 0) {
            io_.emplace(IoPhase::H2D, bytes);
            add_component_h2d_bytes(bytes);
        }
    }
private:
    std::optional<IoScope> io_;
};

}  // namespace foxburrow
