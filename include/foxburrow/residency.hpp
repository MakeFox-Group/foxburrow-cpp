// residency.hpp — what is on the card, answered by the allocator.
//
// This REPLACES GpuLedger/VramLedger. The difference is not where the code
// lives, it is that there is no longer a record ABOUT memory kept alongside the
// memory: a weight slot is occupied or it is not, and that IS residency. The
// two can no longer disagree, because there is only one of them.
//
// The old arrangement could and did disagree. A slot refill physically
// overwrote its previous tenant while the ledger, which never saw an eviction,
// went on reporting that checkpoint as resident -- so the next job skipped the
// load and ran against another model's bytes. It rendered black, and because it
// was deterministic it hashed identically on every run and an md5 comparison
// passed it.
//
// TenantId is retained as the handle type because ~280 call sites speak it, but it
// now names a slot tenancy rather than a row in a side table.

#pragma once

#include "foxburrow/component_id.hpp"   // ComponentPayloadHash: content residency
#include "foxburrow/cuda_arena.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace foxburrow {

// A handle to one resident tenant. Monotonic and never recycled: reusing a
// token would let a stale pin from a finished stage unpin a live one, which is
// why the old ledger recorded the same rule.
using TenantId = std::uint64_t;
inline constexpr TenantId kNoTenant = 0;

// The identity a weight SLOT is occupied by, and the identity a residency row
// is matched by. ONE function builds it so the two cannot drift.
//
// They did drift, and it corrupted renders. A slot's occupant was named
// "<checkpoint>.<component>" (the loader's Weights::label), while the residency
// row carried the bare checkpoint in `label` with the component in `subkind`.
// Refilling the UNet slot then asked residency to forget
// "3wolfmondai.unet", which prefix-matched the FIRST row whose label was
// "3wolfmondai" -- and with unordered_map iteration that was as likely to be
// CLIP-G. So the wrong component's unload hook ran, the UNet's row survived
// still claiming residency, and the next job skipped the reload and sampled on
// another checkpoint's weights. It rendered as a washed-out frame with the
// prompt's colours gone, and it returned HTTP 200.
[[nodiscard]] inline std::string component_tenant(const std::string& model,
                                                  const std::string& component) {
    if (model.empty()) return component;
    if (component.empty()) return model;
    return model + "." + component;
}

// What a caller declares when it puts something on the card.
struct ComponentTenancy {
    // Display/model name ("<checkpoint>"), which is what /vram and the
    // scheduler report. NOT the matching key -- see `tenant`.
    std::string           label;
    std::string           family;
    std::string           subkind;
    // THE MATCHING KEY, and the same string the arena slot holds. Leave it
    // empty and adopt() derives component_tenant(label, subkind), which is
    // right for every component whose loader names its Weights the same way.
    // Set it explicitly when the loader's label is not that composition.
    std::string           tenant;
    // CONTENT identity, not a name. This is what lets a slot answer "the next
    // checkpoint's CLIP-L is byte-identical to the one already here, so do not
    // re-transfer it" -- turning a swap between two merges that share a text
    // encoder into a memcpy of only the parts that actually differ. A label
    // cannot answer that: two checkpoints have different names and identical
    // component bytes all the time.
    ComponentPayloadHash  payload{};
    std::size_t           bytes = 0;
    double                evict_priority = 1.0;
    // Adopt already pinned, for components pinned by POLICY rather than by a
    // running stage -- the tagger, whose retained MemPool must survive between
    // tags. Distinct from a stage pin: nothing releases this one, so it holds
    // until the tenancy is forgotten. The other timestamps and counters are the
    // residency's own and are NOT caller-supplied.
    bool                  pinned_by_policy = false;
    // Called when this tenancy is displaced, so the owner drops its module and
    // releases the tensors. MUST run BEFORE the slot's bytes are reused --
    // overwriting first and unloading after is the use-after-free above.
    //
    // RETURNS TRUE ONLY IF THE BYTES ARE ACTUALLY GONE. Every owner already
    // implements this decline (the holders_on refcount test: a module someone
    // is still forwarding through cannot be dropped), but the field used to be
    // std::function<void()>, which accepts a bool-returning lambda and throws
    // the result away. So a decline compiled, ran, and was invisible: the row
    // was retired, the slot handed back to its band, and scratch was allocated
    // over a module a live stage was still reading. Black renders.
    std::function<bool()> unload;
};

// A read-only view of one resident tenant.
struct ResidentComponent {
    TenantId             token = kNoTenant;
    std::string          family;
    std::string          subkind;
    std::string          label;
    ComponentPayloadHash payload{};
    // The MATCHING key -- what forget_label and the arena's slot table are
    // keyed by. `label` is the display name and is NOT unique: an SDXL
    // checkpoint's three components all carry the same one. Handing a label to
    // anything that wants a tenant matches nothing, silently.
    std::string          tenant;
    std::size_t          bytes  = 0;
    double               age_s  = 0.0;
    double               idle_s = 0.0;
    // Pinned RIGHT NOW, by anything -- a running stage or configuration. The
    // answer to "may I take this at this instant".
    bool                 pinned = false;
    // Pinned by CONFIGURATION, which nothing releases. The answer to "is this
    // permanently unavailable". A static capability ceiling must use this one:
    // built from `pinned`, a burrow's advertised maximum resolution rises and
    // falls with whatever happens to be mid-forward, and the bot routes against
    // a number that was only ever true between two jobs.
    bool                 policy_pinned = false;
};

// EvictionCost / estimate_eviction are GONE. "What would displacing a tenant
// cost" has no search behind it once slots are fixed per layout -- the victim
// can only be the occupant of the slot being claimed -- and the two questions
// the callers actually had are answered by the arena directly:
// Arena::can_ever_fit (structural) and Arena::would_need (bytes).

// The per-device residency view. Backed entirely by the arena's slot table.
class CardResidency {
public:
    explicit CardResidency(int device) noexcept : device_(device) {}

    [[nodiscard]] int device() const noexcept { return device_; }

    // Announce a tenancy. Returns kInvalidTenantId when the arena has no slot for
    // it, which the caller must treat as "not resident" -- never as an error.
    TenantId adopt(ComponentTenancy e);

    // Retire a tenancy and run its unload hook. This is the ONLY eviction
    // primitive: with fixed slots there is nothing to choose between.
    // freed_bytes (optional): the row's e.bytes AT ERASE TIME, 0 on every
    // decline. The caller that credits a reclaim ladder must use this, not a
    // snapshot taken before the call — the hook can run after a successor
    // registration zeroed the row (set_bytes on a retiring row), and a
    // pre-hook snapshot credited bytes that were re-billed elsewhere.
    bool  forget(TenantId t, std::size_t* freed_bytes = nullptr);
    bool  forget_label(const std::string& label);

    // abandon_device step 3 (docs/redesign/ABANDON_DEVICE_QUIESCE.md): drop
    // EVERY row without running unload hooks — hooks touch the device (frees,
    // syncs), and on a dead context they hang or lie. Pins and retiring
    // states are ignored: the lanes were quiesced first, and whatever a pin
    // was protecting died with the context. Rows vanish so diagnostics and
    // placement stop naming storage that no longer exists. Returns rows
    // dropped. Host masters are untouched (recovery is an H2D re-load).
    std::size_t abandon_all();

    // Does a row claim these bytes at all? forget_label answers false for both
    // "the owner declined" and "there was nothing to forget", and a caller about
    // to overwrite a slot must not treat those alike: the first means someone is
    // still reading it, the second means nobody ever was.
    [[nodiscard]] bool has_tenancy(const std::string& tenant) const;

    // The live row's token for an EXACT tenant name, kNoTenant if none. For
    // pin-by-name: a freshly created pipeline has no remembered tokens, but
    // the component it is about to reuse may already be resident from an
    // earlier job — left unpinned, a concurrent same-layout load can legally
    // refill that slot in the window between placement and load (measured:
    // 38 ms, and the output was a uniform black 1536x2048 at HTTP 200).
    [[nodiscard]] TenantId token_for_tenant(const std::string& tenant) const;

    // The bytes changed identity in place (the LoRA bake rewrites a slot's
    // occupant without moving it), so the ROW must follow: pin() and unpin()
    // resolve the arena by the row's tenant at call time, and a row left on the
    // old name resolves a name no slot answers to. The stage that pinned before
    // the bake then unpins into nothing and the slot stays pinned forever.
    // Renaming the row keeps its token and pin count -- the same stage's guard
    // releases through it untouched.
    bool rename_tenant(const std::string& from, const std::string& to);

    // Correct a tenancy's size after the fact. Loaders declare an expected
    // figure before the walk and know the true one after it, and the two differ
    // whenever a file's dtypes are mixed.
    // Returns false when the token is DEAD (no live row) or RETIRING. On a
    // retiring row the write still LANDS: forget() credits e.bytes at erase
    // time, so a hand-over that zeroes the row mid-retire must be seen by
    // the in-flight forget or the bytes are credited twice.
    bool set_bytes(TenantId t, std::size_t bytes);

    // Mark a tenancy as just-used. This is the ONLY input left to eviction
    // policy: with fixed per-layout slots the victim is always the occupant of
    // the slot being claimed, so recency only breaks ties between the N
    // interchangeable slots of a class that holds more than one.
    void touch(TenantId t);

    [[nodiscard]] bool        is_resident(TenantId t) const;
    [[nodiscard]] bool        is_resident_label(const std::string& label) const;
    // Rows-only liveness (no arena short-circuit) — see the slot-pin audit.
    [[nodiscard]] bool        has_live_row(const std::string& tenant) const;
    [[nodiscard]] std::size_t bytes_resident() const;
    // Bytes a job whose whole stack registers under `label` would actually
    // pin here — the warm-credit source. Exact-label match: clean stacks
    // mint the bare checkpoint label, baked stacks mint the FNV hex
    // baked_label for EVERY component. Unknown stack => don't call.
    [[nodiscard]] std::size_t warm_model_bytes(const std::string& family,
                                               const std::string& label) const;
    // Configuration-pinned (policy) resident bytes; family empty = all.
    // DIAGNOSTIC ONLY — nothing subtracts it (see planner_shadow.cpp: the
    // subtraction was refuted and deleted; only the aux caches mint the flag).
    [[nodiscard]] std::size_t policy_pinned_bytes(const std::string& family) const;
    [[nodiscard]] std::size_t resident_bytes_for(const std::string& family,
                                                 const std::string& subkind) const;
    [[nodiscard]] std::vector<ResidentComponent> snapshot() const;
    [[nodiscard]] std::vector<TenantId> tokens_for(
        const std::vector<std::string>& labels) const;

    // Pins keep a tenancy alive across a stage. A pinned slot refuses refill,
    // which is what makes "evict then fill" safe rather than hopeful.
    //
    // Returns whether the pin LANDED. A stale token (row already evicted -- a
    // normal occurrence, tokens outlive residency by design) or a retiring row
    // takes no pin at all, and the caller must not record one: releasing a pin
    // that never landed is how "unpin found no row" stopped meaning anything.
    // On success *slot_base (if given) receives the SPAN BASE of the arena
    // slot the pin landed on, or 0 for a band-backed pin. The base — not the
    // name — is what unpin must be handed back: the in-place LoRA bake renames
    // the row mid-stage, and a name-keyed release can then resolve to a
    // different slot of the same layout (the 4898 MiB orphan pin, glucose
    // 2026-08-31).
    [[nodiscard]] bool pin(TenantId t, std::uintptr_t* slot_base = nullptr,
                           bool policy = false);
    // True only while a row for t EXISTS and its unload hook is in flight.
    //
    // The distinction a missed pin cannot make on its own: pin() returns false
    // both for a stale token (row long gone -- reload and move on) and for a
    // row whose retirement is happening RIGHT NOW. Only the second is worth
    // waiting on, and waiting is the difference between a retry that acquires
    // something new and one that spins on the same doomed row. See
    // await_retire in sdxl_component_owner.cpp.
    [[nodiscard]] bool is_retiring(TenantId t) const;
    // Occupancy generation of this token's slot, 0 if it holds none (a
    // band-backed component, or a row with no slot). Used by TenancyPins to
    // detect a refill that happened under a live stage.
    [[nodiscard]] std::uint64_t tenant_generation(TenantId t) const;
    // The tenant a token names RIGHT NOW, or "" if the row is gone. A token's
    // row can be recycled to a different model, and generation is looked up BY
    // NAME -- so a generation compared across a recycled row is two different
    // tenants' counters, not evidence of anything. The refill check captures
    // this alongside the generation and refuses to compare when it changed.
    [[nodiscard]] std::string tenant_name(TenantId t) const;
    // Registered size of this token's row, 0 if the row is gone. Read at PIN
    // time by TenancyPins, never at stage end: by then the pin is released and
    // the row may already belong to a different model, so a late read would
    // charge the stage someone else's bytes -- the exact class of error the
    // per-tenant attribution exists to remove.
    [[nodiscard]] std::size_t tenant_bytes(TenantId t) const;
    // slot_base: the base pin() reported, releasing that exact slot; 0 falls
    // back to name-keyed release (band pins are name-keyed and correctly so).
    void unpin(TenantId t, std::uintptr_t slot_base = 0, bool policy = false);
    [[nodiscard]] bool is_pinned(TenantId t) const;
    [[nodiscard]] std::vector<TenantId> pinned_tokens() const;

    // Physical truth, exact rather than sampled: we handed out every byte.
    [[nodiscard]] std::size_t available_bytes() const;

    // The ADMISSION question, and it is not the same as available_bytes().
    //
    // available_bytes() says what is free right now. This says what could be
    // free after giving up everything not pinned by a running stage. A card
    // that fails the second test can NEVER run the job and must reject it
    // structurally so the scheduler reroutes; a card that fails only the first
    // is merely busy and should accept it and evict.
    //
    // Conflating them is how a job gets placed on a card it cannot run on: the
    // scheduler sees "busy", queues it anyway, and the failure lands halfway
    // through as an OOM -- work already done, user already charged, and the
    // reroute that should have happened at placement now impossible.
    [[nodiscard]] std::size_t max_available_bytes() const;
    [[nodiscard]] bool        can_ever_fit(std::size_t bytes) const;

private:
    int device_ = -1;
};

// One per CUDA device, created on first use.
CardResidency& residency_of(int device);

// Is there a LIVE residency row for `token` on `device`? False for a token whose
// row was erased (retired and forgotten) or that never existed. This is the
// probe a master uses to notice that a DeviceCopy it still holds has been
// evicted underneath it -- see Model<>::ensure_locked_.
[[nodiscard]] bool residency_row_alive(int device, std::uint64_t token);

// Where ModelLoaded / ModelEvicted go. Set once at startup and cleared at
// shutdown; null means nobody is listening, which is the correct state during
// teardown rather than a reason to skip publishing.
class EventBus;
void set_residency_event_bus(EventBus* bus);
[[nodiscard]] EventBus* residency_event_bus();

// ---------------------------------------------------------------------------
// Per-stage weight attribution
// ---------------------------------------------------------------------------
//
// WHAT THIS STAGE'S WEIGHTS ACTUALLY WEIGH, as opposed to what happened to be
// resident on its lane while it ran. The planner's per-model term is otherwise
// grouped out of the residency ledger by family label, which is right for a
// family that owns a checkpoint (an SDXL model's unet, clip_l, clip_g and vae
// all carry one label and must all be resident for the job) and gives NOTHING
// for a family with no ledger group at all. RealESRGAN and RMBG-2.0 are the
// second kind: they run under family "unknown", match no group, and the
// planner used to fall back to the CARD TOTAL -- 25.8 GiB charged as the
// working set of a 64 MiB upscaler, on the 5090, persisted to
// admhint-<uuid>-unknown.txt and read back on every restart.
//
// A stage pins exactly the tenants it is about to read, so the pinned bytes are
// a real measurement of that stage's weights with no co-tenancy in them. It is
// a FLOOR, not a replacement: it sees one stage's pins, while the group sees a
// whole checkpoint, so the planner takes the larger of the two.
//
// THREAD-LOCAL ON PURPOSE, and no mutex: a stage runs start to finish on its
// lane's runner thread, and that same thread opens and closes the trace bracket
// that resets and reads this. Keying it by (device, lane) would buy nothing and
// cost a lock on the hottest path in the daemon.
void stage_attrib_reset() noexcept;
void stage_attrib_note(TenantId t, std::size_t bytes) noexcept;
[[nodiscard]] std::size_t stage_attrib_bytes() noexcept;

// ---------------------------------------------------------------------------
// TenancyPins — the one piece of the old Hold that survives
// ---------------------------------------------------------------------------
//
// The old Hold conflated two things: BYTES reserved for a stage, and PINS
// keeping components alive for its duration. The bytes half is dead -- the
// arena makes room on demand, so reserving ahead reserves nothing. The pin half
// is load-bearing and gets sharper, not weaker: a pinned slot REFUSES refill,
// which is exactly what makes "evict, then fill" safe rather than hopeful.
// Without it a swap can overwrite bytes a running stage is still reading.
//
// RAII, and unwind-safe. The old version had a bug worth not repeating: it
// pinned a set, threw partway through, and the destructor then released pins it
// had already decremented during unwinding. This pins first, records exactly
// what it pinned, and releases exactly that.
class TenancyPins {
public:
    TenancyPins() = default;
    TenancyPins(int device, const std::vector<TenantId>& tenants);
    ~TenancyPins();
    TenancyPins(TenancyPins&& o) noexcept { *this = std::move(o); }
    TenancyPins& operator=(TenancyPins&& o) noexcept {
        release();
        // gens_ MUST travel with held_. Every stage guard in the daemon is
        // move-assigned into place, and leaving the generations behind emptied
        // gens_ on the guard that actually releases -- the refill check in
        // release() was index-guarded, so it silently never ran and the
        // 'PINNED TENANT WAS REFILLED' detector was dead in every stage.
        // The shadow reservation travels for the same reason.
        device_ = o.device_; held_ = std::move(o.held_); gens_ = std::move(o.gens_);
        names_ = std::move(o.names_); bases_ = std::move(o.bases_);
        shadow_res_ = o.shadow_res_; shadow_res_dev_ = o.shadow_res_dev_;
        o.device_ = -1; o.held_.clear(); o.gens_.clear(); o.names_.clear();
        o.bases_.clear();
        o.shadow_res_ = 0; o.shadow_res_dev_ = -1;
        return *this;
    }
    TenancyPins(const TenancyPins&)            = delete;
    TenancyPins& operator=(const TenancyPins&) = delete;

    // Pin a tenant that did not EXIST when the guard was built, and hand its
    // release to this guard. The LoRA case is the reason: a stage's first
    // at-output apply mints its tenancy mid-stage, so the guard could not have
    // named it at construction, and leaving it unpinned makes the lowest-scored
    // thing on the card evictable for the whole stage it decorates -- its unload
    // hook strips the factors from live modules, so the sampler finishes on a
    // clean UNet and reports success with the LoRA silently missing.
    //
    // Pins first, records after, exactly like the constructor. Refuses a device
    // that disagrees with the one already held: one guard releasing against two
    // residency tables is a lost pin, not a convenience.
    void adopt(int device, TenantId t);

    void release() noexcept;
    [[nodiscard]] std::size_t count() const noexcept { return held_.size(); }
    // Did the pin on `t` LAND? A retired/refilled token's pin silently does
    // not, and "no pin landed = no snapshot" is the documented hole the
    // black-render class hides in — callers that believed they held loaded
    // weights use this to fail honestly instead of sampling displaced bytes.
    [[nodiscard]] bool holds(TenantId t) const noexcept {
        for (auto h : held_) if (h == t) return true;
        return false;
    }

    // P2 shadow: the stage's shadow reservation rides its pin guard so the
    // grant lives exactly as long as the stage. Released in release().
    void adopt_shadow_reservation(int device, std::uint64_t id) noexcept {
        shadow_res_dev_ = device;
        shadow_res_     = id;
    }

private:
    int                   device_ = -1;
    std::vector<TenantId> held_;
    // Occupancy generation of each held tenant AT PIN TIME. Compared on release;
    // a change proves the slot was refilled under a live stage. Parallel to
    // held_ by index -- both are appended together and cleared together.
    std::vector<std::uint64_t> gens_;
    // Span base of the arena slot each pin landed on (0 = band pin). Parallel
    // to held_. Release unpins BY BASE — the identity a mid-stage rename
    // cannot move — never by the name the row happens to carry at stage end.
    std::vector<std::uintptr_t> bases_;
    // The tenant NAME each held token resolved to at pin time, parallel to
    // held_ and gens_. Generation is per-name, and a token's row can be
    // recycled; without this the check compared one tenant's generation
    // against another's and reported a refill that never happened.
    std::vector<std::string> names_;
    // P2 shadow reservation riding this guard; 0 = none.
    std::uint64_t shadow_res_     = 0;
    int           shadow_res_dev_ = -1;
};

// ---------------------------------------------------------------------------
// What is deliberately ABSENT
// ---------------------------------------------------------------------------
//
// are NOT re-provided here, under any spelling. They are not names that moved;
// they are concepts the design removes, and every call site loses them rather
// than being pointed at a replacement:
//
//   * A RESERVATION held bytes hostage for the length of a stage because the
//     allocator could not make room on demand. It can now, so a reservation
//     reserves nothing and asking for one is asking the wrong question.
//
//   * An ADMISSION LADDER (drain -> evict -> teardown -> retry) existed for the
//     same reason. The arena evicts when a request needs room; there is no
//     "try again with less" state left for a wrapper to drive.
//
//   * with_oom_recovery wrapped that ladder. Recovery is INSIDE the allocator
//     now, so a wrapper around a call site is a wrapper around nothing.
//
//     Nothing forecasts any more: a request arrives, we make room, we serve it.
//     Its measured branch never even ran -- init() had no caller.
//
// A call site that wants one of these wants to know "will this fit", and the
// honest answer is CardResidency::available_bytes(), which is EXACT because we
// handed out every byte it counts.

}  // namespace foxburrow
