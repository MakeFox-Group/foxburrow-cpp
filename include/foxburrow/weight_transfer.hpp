#pragma once

#include "foxburrow/weights.hpp"

#include <torch/torch.h>

namespace foxburrow {

// Conversion is prepared before upload. The transport snapshots CPU sources
// into its boot-owned buffers and owns transfer accounting and completion.
inline torch::Tensor upload_weight_tensor(const torch::Tensor& source, torch::Device device) {
    return transfer_prepared_tensor(source, device);
}

}  // namespace foxburrow
