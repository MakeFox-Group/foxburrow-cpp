#pragma once

namespace foxburrow {

// Install before the first CUDA library initialization. Callbacks record only
// native handles; all CUDA enumeration/loading happens outside callbacks.
void install_native_module_inventory();

// CPU-only telemetry. Reports changes since its preceding observation; never
// queries driver memory or affects stage admission.
void report_native_module_inventory() noexcept;

// Boot only, before the physical budget is sealed and work is accepted. Loads
// every kernel registered with the linked CUDA runtime and every observed
// driver module on this physical card, without executing kernels or allocating
// model tensors. Future JIT libraries still require explicit preparation.
void preload_registered_cuda_kernels(int device);

// Boot-owned native handle used only for immutable algorithm metadata queries.
// Its storage is measured with the rest of the card's native boot resources.
void initialize_planning_blaslt(int device);

} // namespace foxburrow
