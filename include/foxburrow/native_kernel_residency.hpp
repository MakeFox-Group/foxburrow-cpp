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

// Whether this thread is inside that preload's probe of a registered kernel or
// library. A kernel built only for other architectures (SageAttention3:
// compute_120a only) is an expected "unavailable on this card" there, counted
// and named by the preload; the driver's error log of that probe is not an
// error of the burrow's.
bool native_preload_probing() noexcept;
// Whether a driver log line is one of the driver's reports of an image with no
// code for this GPU (what the preload's probe expects of such a kernel).
bool driver_log_is_missing_image(std::string_view text) noexcept;

// Boot-owned native handle used only for immutable algorithm metadata queries.
// Its storage is measured with the rest of the card's native boot resources.
void initialize_planning_blaslt(int device);

} // namespace foxburrow
