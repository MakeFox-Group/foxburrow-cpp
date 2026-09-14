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
    if (source.device().is_cpu() && source.scalar_type() != destination.scalar_type())
        throw std::logic_error("weight upload requires a CPU-prepared destination dtype");
    H2DTransferScope transfer(source.nbytes(),
        source.device().is_cpu() && destination.device().is_cuda());
    destination.copy_(source, non_blocking);
}

}  // namespace foxburrow
