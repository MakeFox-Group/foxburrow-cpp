#pragma once

namespace foxburrow {

// Boot only, before the physical budget is sealed and work is accepted. Loads
// every kernel registered with the linked CUDA runtime on this physical card,
// without executing kernels or allocating model tensors. Driver-loaded/JIT
// libraries remain responsible for their own explicit preparation.
void preload_registered_cuda_kernels(int device);

} // namespace foxburrow
