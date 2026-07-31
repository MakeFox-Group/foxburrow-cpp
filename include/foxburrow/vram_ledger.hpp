#pragma once

// The VRAM ledger's VOCABULARY — the plain data types that describe what is
// resident on a card, split out from the class that manipulates them.
//
// These lived inside VRAMRegistry, so every file that merely needed to NAME a
// token or build an entry had to include vram_registry.hpp and take the whole
// residency implementation with it. That is backwards: `Gpu` is the residency
// abstraction now, and VRAMRegistry is the implementation behind it. A type
// spelled `VRAMRegistry::Token` at 159 call sites keeps the implementation in
// the public vocabulary and makes the header impossible to stop including.
//
// Nothing here has behaviour. The class that acts on these types stays in
// vram_registry.hpp, which after this split is reachable only from gpu.cpp and
// the registry's own translation unit.

#include "foxburrow/component_id.hpp"   // ComponentPayloadHash

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace foxburrow::ledger {

// Opaque handle to one resident entry on one card. Stable for the entry's
// lifetime; 0 is never a valid entry.
using Token = std::uint64_t;
inline constexpr Token kInvalidToken = 0;

// One resident model component, as the ledger accounts for it.
struct Entry {
    Token       token = kInvalidToken;
    std::string family;             // "sdxl", "zimage", "upscaler", "tagger", "bgremover", "vae_override"
    std::string subkind;            // for sdxl: "clip_l"/"clip_g"/"unet"/"vae"
    std::string label;              // human-readable id (e.g. "xavier_v10", "RealESRGAN_x2plus")
    // §7.6.2 content-residency identity: a (sampled) content hash of this
    // component's bytes. Two checkpoints' CLIP-L share a payload iff byte-
    // identical (the stock CLIP case), so a switch only transfers the
    // components whose payload isn't already resident. Zero = not computed.
    ComponentPayloadHash payload{};
    std::size_t bytes = 0;          // measured at register
    std::chrono::steady_clock::time_point loaded_at;
    std::chrono::steady_clock::time_point last_used;
    std::uint64_t access_count = 0; // real touch() count — drives frequency_factor
    bool pinned = false;
    // Eviction-priority / lifetime multiplier on the keep-score
    // (EXPECTATIONS §3). 1.0 = normal. <1.0 = SHORTER effective
    // lifetime → ranked ahead in cold-first eviction even when
    // recency/frequency/bytes would otherwise tie. LoRA entries set
    // this below 1 because their per-byte reuse probability is low
    // (most jobs use no LoRA), so a rarely-reused LoRA must not keep
    // a hot UNet's neighbour resident.
    double evict_priority = 1.0;
    // Called by the ledger on eviction/unload. RETURNS true iff it physically
    // released the storage (safe to erase the entry + debit resident bytes);
    // false iff a still-shared content-addressed module declined to free (the
    // entry must stay tracked). Simple single-owner hooks always return true.
    //
    // A hook that returns true without actually releasing is lying to the
    // honest-floor accounting by exactly the size of the model — see the
    // upscaler/bgremover/VLM fix that made all of them call drop_copy().
    std::function<bool()> unload;
};

// Snapshot used by /vram and /gpus.
struct EntrySnapshot {
    Token         token;
    std::string   family;
    std::string   subkind;
    std::string   label;
    ComponentPayloadHash payload;   // §7.6.2 content-residency identity
    std::size_t   bytes;
    double        age_s;
    double        idle_s;
    std::uint64_t access_count;
    double        score;   // current eviction score; lower = evict first
    bool          pinned;
};

// What a hypothetical eviction would yield. The planner returns an ORDER, not a
// promise: per-release yield is unknowable up front because a shared payload
// frees nothing until its LAST holder goes, so `sufficient` is a projection to
// be re-measured against available_bytes(), never trusted as a result.
struct EvictionEstimate {
    std::size_t bytes_freeable = 0;   // total bytes that would be freed
    double      reload_cost_ms = 0.0; // sum of reload-on-next costs
    bool        sufficient = false;   // freeable >= bytes_needed?
    int         entries_evicted = 0;
};

// Allocator-fragmentation probe result (EXPECTATIONS §4 / events.hpp::
// AllocatorFragmented).
struct FragSample {
    double      ratio_default       = 0.0;  // inactive_default / reserved_default
    std::size_t inactive_default    = 0;    // trapped free bytes in split default segments
    std::size_t reserved_default    = 0;
    std::size_t largest_free_default = 0;   // largest contiguous free run (min'd with cacheInfo)
    std::size_t expected_next_large = 0;    // largest resident weight = the contiguity demand proxy
    bool        defrag_recommended  = false;// C1 ∧ C2 ∧ real wall ∧ wall-survives-emptyCache
};

// Tri-state budget (D5). `budget == 0` used to mean SIZE_MAX (fail OPEN) while a
// release-everything path would fail CLOSED — both polarities on one sentinel is
// a wedge, so the states are named instead.
enum class BudgetState : std::uint8_t { Unset, Unlimited, Value };

}  // namespace foxburrow::ledger
