#pragma once
#include <torch/types.h>

namespace foxburrow {
// The caller orders the source's current stream after its producer. Storage
// remains owned until both sides of the copy complete; CPU copies are blocking.
torch::Tensor copy_stage_tensor(const torch::Tensor& source, torch::Device destination);
}
