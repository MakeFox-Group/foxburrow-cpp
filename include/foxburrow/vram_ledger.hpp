#pragma once

// The VRAM ledger's VOCABULARY — the plain data types that describe what is
// resident on a card, split out from the class that manipulates them.
//
// These lived inside GpuLedger, so every file that merely needed to NAME a
// token or build an entry had to include vram_registry.hpp and take the whole
// residency implementation with it. That is backwards: `Gpu` is the residency
// abstraction now, and GpuLedger is the implementation behind it. A type
// spelled `GpuLedger::Token` at 159 call sites keeps the implementation in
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
#include <vector>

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

namespace foxburrow {

class GpuLedger;   // the implementation; only release() below needs it complete

// RAII admission reservation — `Gpu::Hold`, and that is the spelling to prefer
// at call sites.
//
// It lives here rather than in vram_registry.hpp because it needs only a
// FORWARD declaration of the registry: every member is a pointer, a size and a
// token list, and release() is defined out-of-line in vram_registry.cpp. Three
// files (image_ops, upscale_op, sdxl_helpers) were pulling in the whole
// residency implementation for exactly this one type.
//
// THE CALLER MUST KEEP IT ALIVE ACROSS THE FORWARD. Discarding it immediately
// reopens the over-subscription race this design closes, which is why every
// admission entry point is [[nodiscard]] — "held in a dead scope" is a compile
// error rather than a silent no-op. A size_t has no destructor; returning one
// is what reintroduced the pin-leak class of bug (fda9864).
class VRAMReservation {
public:
    VRAMReservation() = default;
    VRAMReservation(GpuLedger* reg, std::size_t bytes)
        : reg_(reg), bytes_(bytes) {}
    VRAMReservation(VRAMReservation&& o) noexcept
        : reg_(o.reg_), bytes_(o.bytes_), pins_(std::move(o.pins_)) { o.reg_ = nullptr; o.bytes_ = 0; }
    VRAMReservation& operator=(VRAMReservation&& o) noexcept {
        if (this != &o) { release(); reg_ = o.reg_; bytes_ = o.bytes_; pins_ = std::move(o.pins_);
                          o.reg_ = nullptr; o.bytes_ = 0; }
        return *this;
    }
    VRAMReservation(const VRAMReservation&) = delete;
    VRAMReservation& operator=(const VRAMReservation&) = delete;
    ~VRAMReservation() { release(); }

    std::size_t bytes() const { return bytes_; }

    // Pin a resident token to this reservation's lifetime: it is UNPINNED when the
    // reservation is released/destroyed. Keeps a running stage's in-use components
    // (UNet + at-output LoRA) non-evictable for the whole forward, closing the
    // eviction-unload-hook UAF (audit HIGH #2). Caller must have pin(token,true)'d it.
    void hold_pin(std::uint64_t token) { if (token != 0) pins_.push_back(token); }

    // Pre-allocate room for `n` pins so a later hold_pin() cannot allocate, and
    // therefore cannot throw. That is what lets a pin loop be written as
    //     reserve_pins(n); for (t : ts) { ledger.pin(t,true); hold.hold_pin(t); }
    // with no catch block: every pin that succeeded is recorded, and ~Hold
    // releases exactly those. A catch that blanket-unpins instead double-releases,
    // because unwinding destroys the Hold which releases the recorded ones again —
    // and pin() is a REFERENCE COUNT, not a boolean, so the second decrement
    // steals someone else's pin.
    void reserve_pins(std::size_t n) { pins_.reserve(n); }

private:
    void release();   // defined in vram_registry.cpp (needs full GpuLedger)
    GpuLedger* reg_ = nullptr;
    std::size_t   bytes_ = 0;
    std::vector<std::uint64_t> pins_;
};

// Result of an admission attempt (Honest-Floor ladder). Move-only (holds the
// move-only VRAMReservation). Admitted → reservation is live; Deferred →
// transient contention, the scheduler re-queues the stage (inputs untouched) and
// retries when VRAM frees; Rejected → structural (won't fit even on an idle
// card), the scheduler reroutes the job to another worker. `shortfall` = bytes
// still missing on a Rejected.
//
// The tri-state is load-bearing: 950412a (physical-clearability placement) and
// 5356a88 (accept-gate DAG split) both consume the Deferred/Rejected
// distinction, and a byte count has no vocabulary for "reroute".
enum class AdmissionStatus { Admitted, Deferred, Rejected };
struct AdmissionResult {
    AdmissionStatus status = AdmissionStatus::Admitted;
    VRAMReservation reservation;
    std::size_t     shortfall = 0;
};

// ---------------------------------------------------------------------------
// Residency POLICY knobs.
//
// Configuration, not implementation, so they live with the vocabulary. They
// were declared alongside the ledger class, which meant any translation unit
// wanting one -- block_prefetcher just needs the prefetch headroom -- had to
// include the whole residency engine to reach it. The definitions stay in the
// ledger's own TU; only the declarations move here.
class EventBus;
void set_vram_event_bus(EventBus* bus);

void set_defrag_fragmentation_threshold(double threshold);

// Fragmentation teardown-escalation knobs: master enable (false → cheap
// proactive-emptyCache only, no teardown), the absolute "worthwhile inactive"
// floor (C2), and the per-card minimum interval between full teardowns
// (anti-thrash). Runtime-settable.
void set_frag_enabled(bool on);
void set_frag_min_inactive_bytes(std::size_t bytes);
void set_frag_min_teardown_interval_s(double seconds);

// Admission-ladder STEP-1 self-reclaim gate: bytes of cached-free below which
// emptyCache is skipped.
void set_vram_emptycache_min_reclaim(std::size_t bytes);

// Z-Image DiT prefetcher headroom. Setter (startup) + getter (block_prefetcher
// is a separate TU and cannot see the anon-ns atom, so the getter is mandatory).
void set_vram_prefetch_reserve_bytes(std::size_t bytes);
std::size_t vram_prefetch_reserve_bytes();

// Admission policy (process-global; set once at startup from [defaults]).
// physical=true → Honest-Floor gate with reject/defer; false → legacy reuse.
void set_vram_admission_flags(bool reject, bool defer, unsigned max_defers, bool physical);

// One residency policy instead of nine free setters — what callers actually
// use; the setters above are the implementation it drives.
struct ResidencyPolicy {
    double      defrag_fragmentation_threshold = 0.0;
    bool        frag_enabled                   = false;
    std::size_t frag_min_inactive_bytes        = 0;
    double      frag_min_teardown_interval_s   = 0.0;
    std::size_t emptycache_min_reclaim_bytes   = 0;
    std::size_t prefetch_reserve_bytes         = 0;
    bool        admission_reject               = false;
    bool        admission_defer                = false;
    unsigned    admission_max_defers           = 0;
    bool        admission_physical             = false;
};

// Apply every knob. `runtime_safe_only` restricts it to the frag knobs, which
// is what a config reload wants -- changing the admission mode under a running
// fleet is not a live-reconfigurable operation.
void apply_residency_policy(const ResidencyPolicy& p, bool runtime_safe_only = false);

}  // namespace foxburrow
