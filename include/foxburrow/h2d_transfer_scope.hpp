#pragma once

#include "foxburrow/io_meter.hpp"

#include <cstddef>
#include <optional>

namespace foxburrow {

// Thread-local attempted weight bytes, sampled by ComponentLoadScope.
void add_component_h2d_bytes(std::size_t bytes);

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
