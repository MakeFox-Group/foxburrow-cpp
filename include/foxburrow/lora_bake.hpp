#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

// Produce a NEW SDXLCheckpoint with the LoRA `stack` baked into the unet, clip_l
// and clip_g weights (A1111-style W += scale·Δ), reusing the same key-convention
// + per-module-type math as at-output `apply_lora`. The LoRAs are applied
// SEQUENTIALLY per module against the running (cloned) weight — required for
// W-dependent types (DoRA/OFT/IA3/GLora) and strictly more correct than at-output
// when stacking. Untouched tensors are SHARED with `clean` (torch refcount); only
// LoRA-touched tensors are cloned, so the clean cached checkpoint is never mutated.
// VAE + metadata are shared/copied verbatim. `stack_signature` (canonical
// "name:scale|…") is stored on the result's `baked_lora_sig`.
//
// The merge runs on CPU (parallel across cores) regardless of `device` — measured faster than GPU
// offload (it's per-module-dispatch + memory-bandwidth bound, not matmul-bound) and fp32 is the
// fleet-wide fast path (Broadwell/Skylake have no fast bf16). `device` is accepted for API symmetry.
// Host-resident result for the cache. SDXL (bf16) only — fp8 families (Z-Image/Flux2) keep at-output.
SDXLCheckpoint bake_loras_into_weights(
    const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<SafetensorsFile>, float>>& stack,
    const std::string& stack_signature,
    torch::Device device);

// Set the per-bake INTER-op worker thread budget. The bounded CPU bake lane divides the cores across N
// concurrent bakes (floor(cores/N)) so they don't oversubscribe. 0 = auto (min(hardware_concurrency,16)).
// Set once at startup by SchedulerDriver from cpu_bake_slots.
void set_bake_thread_budget(unsigned threads);

}  // namespace foxburrow
