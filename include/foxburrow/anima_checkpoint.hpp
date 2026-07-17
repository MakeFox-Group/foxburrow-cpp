#pragma once

#include "foxburrow/checkpoint.hpp"     // polymorphic Checkpoint base
#include "foxburrow/component_id.hpp"   // ComponentPayloadHash
#include "foxburrow/weights.hpp"

#include <cstddef>
#include <string>
#include <utility>

namespace foxburrow {

// Host-RAM home for a BAKED Anima DiT — the exact analogue of a baked SDXLCheckpoint.
//
// Anima bakes the LoRA stack W+=Δ into the DiT ON THE GPU (fast; prod CPUs are slow), then
// D2H-copies the merged weights into this bag. It lives in the SHARED Cache<Checkpoint>
// pool (checkpoint_gib) so a later job on ANY GPU re-materialises the VRAM DiT with a plain
// H2D (`dit.load_into(module, dev, dtype)`) instead of a 30 s re-bake after VRAM eviction.
//
// `dit` keys are MODULE-RELATIVE (the names AnimaDiTImpl::named_parameters/buffers report),
// captured directly from the baked module — a module→host→module round-trip, NOT via the
// safetensors key convention.
struct AnimaCheckpoint : Checkpoint {
    AnimaCheckpoint(Weights dit_weights,
                    std::string lora_sig,
                    ComponentPayloadHash payload)
        : dit(std::move(dit_weights)),
          baked_lora_sig(std::move(lora_sig)),
          dit_payload(payload) {}

    Weights              dit;              // baked DiT, host RAM, module-relative keys
    std::string          baked_lora_sig;   // canonical LoRA-stack signature ("" = clean)
    ComponentPayloadHash dit_payload{};    // residency identity (== the VRAM entry's payload)

    std::size_t bytes() const noexcept override { return dit.bytes(); }
};

}  // namespace foxburrow
