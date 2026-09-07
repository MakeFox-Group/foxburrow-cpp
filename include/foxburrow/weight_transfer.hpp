#pragma once

#include "foxburrow/h2d_transfer_scope.hpp"

#include <torch/torch.h>

namespace foxburrow {

// Preserve Tensor::to's blocking/device/dtype semantics. Conversion belongs
// before this boundary, so counters describe bytes at the uploaded dtype.
// CPU loads and already-device tensors are not host-to-device transfers.
inline torch::Tensor upload_weight_tensor(const torch::Tensor& source, torch::Device device) {
    H2DTransferScope transfer(source.nbytes(), source.device().is_cpu() && device.is_cuda());
    return source.to(device);
}

inline void copy_weight_tensor(torch::Tensor destination, const torch::Tensor& source,
                               bool non_blocking = false) {
    // Convert before the boundary so attempted bytes also remain accurate when
    // a caller supplies CPU weights at a different dtype than the destination.
    const auto ready = source.device().is_cpu() ? source.to(destination.scalar_type()) : source;
    H2DTransferScope transfer(ready.nbytes(),
        source.device().is_cpu() && destination.device().is_cuda());
    destination.copy_(ready, non_blocking);
}

}  // namespace foxburrow
