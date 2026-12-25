#pragma once

#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/module_load.hpp"

#include <optional>

namespace foxburrow {

inline torch::Tensor upload_h3_vae_weight(const torch::Tensor& source, torch::Device device) {
    // Final storage belongs to the declared packed slot. Keep load scratch in
    // the same Meta trace as execution, without counting these weights twice.
    std::optional<MetaAllocationTracePause> pause;
    if (device.is_meta()) pause.emplace();
    return transfer_prepared_tensor(source, device);
}

} // namespace foxburrow
