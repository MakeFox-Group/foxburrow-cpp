#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/sdxl_checkpoint.hpp"
#include "foxburrow/model_cache.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {

class Weights;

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
// CPU preparation traces the same reconstruction on metadata tensors, claims
// touched destination storage plus simultaneous worker temporaries, and copies
// directly into funded immutable host slabs. GPU in-place baking is separate.
SDXLCheckpoint bake_loras_into_weights(
    const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::string& stack_signature,
    ModelPool::Preparation& preparation);

// Set the per-bake INTER-op worker thread budget. The bounded CPU bake lane divides the cores across N
// concurrent bakes (floor(cores/N)) so they don't oversubscribe. 0 = auto (min(hardware_concurrency,16)).
// Set once at startup by SchedulerDriver from cpu_bake_slots.
void set_bake_thread_budget(unsigned threads);

// LoRA bake backend (daemon-global, set once at startup from config `bake_backend`, default Cpu):
//   Cpu — parallel host merge (default). The bake is per-module-DISPATCH-bound, so it scales with CPU
//         cores: fast on many-core boxes, slow (~20s/LoRA) on low-core hosts. (AVX512 barely matters —
//         it only speeds the matmul, which isn't the bottleneck.)
//   Gpu — merge on the worker GPU, then pull the baked weights back to host so the SDXLCheckpoint caches
//         byte-for-byte the same way as the CPU path. Set on hosts too slow / low-core to CPU-bake.
enum class BakeBackend { Cpu, Gpu };
void set_bake_backend(BakeBackend backend);

// True iff THIS host bakes on the GPU. The GPU path runs INLINE on the job's own busy card
// (prepare_pipeline_for_generate); the CPU path runs on the off-GPU cpu_bake prep lane — so the stage
// decomposer consults this to decide whether to emit the off-GPU bake prep stage at all.
bool bake_on_gpu();

// Parse a config string ("gpu" → Gpu; anything else → Cpu; case-insensitive).
BakeBackend parse_bake_backend(const std::string& s);

}  // namespace foxburrow
