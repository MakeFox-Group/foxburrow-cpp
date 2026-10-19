#pragma once

#include <string>
#include <string_view>

namespace foxburrow {

// Install before the first CUDA library initialization. Callbacks record only
// native handles; all CUDA enumeration/loading happens outside callbacks.
void install_native_module_inventory();

// Explicit INI diagnostic only: bounded concurrent-kernel activity collection.
// Enable before CUDA boot so its fixed native storage enters boot accounting.
// Finish after workers drain; writes cumulative per-device/kernel TSV totals.
void start_native_kernel_profile(const std::string& path);
void finish_native_kernel_profile() noexcept;

// CPU-only telemetry. Reports changes since its preceding observation; never
// queries driver memory or affects stage admission.
void report_native_module_inventory() noexcept;

// Boot only, before the physical budget is sealed and work is accepted. Loads
// every kernel registered with the linked CUDA runtime and every observed
// driver module on this physical card, without executing kernels or allocating
// model tensors. Future JIT libraries still require explicit preparation.
void preload_registered_cuda_kernels(int device);

// A driver log line (`error`: at the driver's error level), taken by that
// preload when this thread is inside one of its probes: held until the probe's
// result, then written at debug if the probe found no code for this card (a
// function built for other architectures only, e.g. SageAttention3's
// compute_120a kernels: expected, counted and named by the preload), else at
// its own level. False when no probe is open: log it as usual.
bool native_preload_capture(bool error, std::string_view text) noexcept;

// Boot-owned native handle used only for immutable algorithm metadata queries.
// Its storage is measured with the rest of the card's native boot resources.
void initialize_planning_blaslt(int device);

} // namespace foxburrow
