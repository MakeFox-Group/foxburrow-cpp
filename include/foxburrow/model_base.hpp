#pragma once

// ModelBase / DeviceCopy / Model<Module> — one model, one master, N device copies.
//
// Every model kind is ONE class, Model<Module>, described by a LoadSpec (what it is: its typed kind, label,
// dtype, load stage, streamed form) and a LoadRecipe (the steps in which it differs: its structure, how its
// master reaches the device, a per-card finish). The one materialise is in model_loader.hpp, beside the door
// every caller loads through (pooled_model, device_copy, component_on, the unit-kind helpers). It replaced six
// caches that each meant "this thing is loaded", each with its own budget, LRU, single-flight latch and ledger
// token, none able to see the others (plan 9.1).
//
// The split:
//
//   ModelBase   — the MASTER. Host-side, one per ContentKey, owned by a
//                 ModelPool. Knows what it is and how big it is in RAM.
//   DeviceCopy  — a disposable per-card materialisation. N per master.
//
// Losing a DeviceCopy costs a re-upload; losing the master costs a disk read.
// Conflating them is what makes eviction guess.

#include "foxburrow/alloc_owner.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/model_type.hpp"
#include "foxburrow/shared_module_guard.hpp"   // fence_acquire/fence_release
#include "foxburrow/stage_kind.hpp"            // LoadSpec::load_stage
#include "foxburrow/weights.hpp"       // §2 Model<Module>::master_

namespace foxburrow { bool residency_row_alive(int device, std::uint64_t token); }

#include <any>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

namespace foxburrow {

class Gpu;

// The PHYSICAL cuda ordinal of a card. Free function, defined in model_base.cpp,
// so this header stays independent of gpu.hpp -- the master/copy vocabulary
// should not drag in the device layer.
//
// A device copy is keyed by this PLUS a residency lane -- see ResidencySlot.
// The rule used to be "never by a scheduler lane: split lanes share one card
// and must share its copy, or the card holds the same weights twice". That is
// correct for a FULLY-RESIDENT model and corrupting for a STREAMED one.
[[nodiscard]] int model_card_index(const Gpu&) noexcept;

// WHERE a device copy may be used from.
//
// Keying copies by CUDA ordinal alone silently asserted "every lane on this
// card may share this module". For a fully-resident model that holds: a forward
// only READS its weights, so N lanes on one copy is safe and sharing is the
// whole point -- duplicating a 5 GiB UNet per lane would be absurd.
//
// For a STREAMED model it is false, and the failure is silent data corruption:
// stream_unload_block re-seats a block's parameters onto CPU tensors via
// set_data() mid-forward, and one module-member BlockPrefetcher is driven from
// whichever thread is forwarding. Two lanes on one copy means lane B rewrites
// block i's parameters while lane A computes on them, with two threads mutating
// one prefetcher deque. Measured: LTX jobs 30889148/30889166/30889179, the last
// decoding in 41 ms against 7714 ms for a real decode -- rainbow noise, no error.
//
// Z-Image and Flux2 survived this only by taking a unique_lock across the whole
// streamed forward, i.e. by giving up the parallelism the split exists for. A
// per-lane copy buys the same safety and KEEPS the parallelism, because for a
// streamed model the device-side cost is the PREFETCH WINDOW (one or two
// blocks), not the weights -- the host master is shared across every slot.
//
// The model answers which granularity it needs (see ModelBase::streamed), so a
// new streamed family cannot inherit the wrong one by omission. That is also
// what finally makes streamed() load-bearing rather than declared-and-unread.
struct ResidencySlot {
    int card = -1;   // physical CUDA ordinal — the ledger's axis, always
    int lane = 0;    // 0 = shared by every lane on the card (fully resident);
                     // otherwise the owning lane's split slot (streamed)
    [[nodiscard]] bool operator==(const ResidencySlot&) const noexcept = default;
};

struct ResidencySlotHash {
    [[nodiscard]] std::size_t operator()(const ResidencySlot& s) const noexcept {
        return (static_cast<std::size_t>(static_cast<unsigned>(s.card)) << 8)
             ^ static_cast<std::size_t>(static_cast<unsigned>(s.lane));
    }
};

// One card's copy of a model.
//
// bytes() is RESIDENT bytes, always -- not the model's size on disk and not what
// it would occupy if fully materialised. LTX's DiT block-streams 48 blocks and
// Wan/Flux2 stream too, so for those there is never a full copy and the resident
// figure is the working set (persistent head/tail params + the prefetch window).
// A residency decision that treats a streamed DiT's ~1 GiB working set as its
// full 18-24 GiB is the "LTX declares 25 GiB and nothing fits anywhere" failure
// arriving by a different route.
class DeviceCopy {
public:
    enum class Form : std::uint8_t { Full, Streamed };

    DeviceCopy() = default;
    DeviceCopy(std::shared_ptr<void> module, std::size_t resident_bytes,
               Form form = Form::Full, std::size_t total_weight_bytes = 0)
        : module_(std::move(module)),
          bytes_(resident_bytes),
          total_(total_weight_bytes ? total_weight_bytes : resident_bytes),
          form_(form) {}

    [[nodiscard]] bool        valid() const noexcept { return static_cast<bool>(module_); }
    [[nodiscard]] Form        form()  const noexcept { return form_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    // What a Full materialisation would cost. For Form::Full this equals
    // bytes(); for Form::Streamed it is what streaming is AVOIDING, which is the
    // number a "could this card ever hold it outright" question wants.
    [[nodiscard]] std::size_t total_weight_bytes() const noexcept { return total_; }

    // A streamed model's resident footprint moves as its prefetch window does.
    void set_working_set(std::size_t bytes) noexcept { bytes_ = bytes; }

    // Per-card residency identity. Today that is the GpuLedger token, which
    // is what every "keep this alive across my forward" call site already
    // speaks. It lives on the COPY rather than the master because residency is
    // per-card -- the same master on two cards has two of them.
    //
    // The token itself disappears when Gpu owns residency directly; the
    // accessor is what keeps those call sites from having to change twice.
    [[nodiscard]] std::uint64_t token() const noexcept { return token_; }
    void set_token(std::uint64_t t) noexcept { token_ = t; }

    // The arena tenant this copy's weights were allocated under, the same string its residency row matches by
    // (Model<>::materialise makes it once; every reader takes it from here, never recomputes it).
    [[nodiscard]] const std::string& tenant() const noexcept { return tenant_; }
    void set_tenant(std::string t) { tenant_ = std::move(t); }

    // Typed access remains valid while this copy or an adopted holder is owned.
    template <class M> [[nodiscard]] M& as() { return *static_cast<M*>(module_.get()); }
    template <class M> [[nodiscard]] const M& as() const {
        return *static_cast<const M*>(module_.get());
    }

    // MUTATION GUARD — what makes a shared device copy safe under GPU-split.
    //
    // At-output LoRA writes factors INTO the resident module (apply_lora ->
    // forward -> clear_loras). With content-keyed masters the same DeviceCopy is
    // handed to every lane on the card, so with parallel_stages > 1 two lanes
    // running different stacks would write each other's weights: no crash, no
    // log line, just an image rendered with the wrong LoRA. That is precisely
    // why the plan calls at-output LoRA under GPU-split "real design work" and
    // why it must not be keyed into the ContentKey (that would double the
    // resident 5 GiB UNet per distinct stack, on 12 GiB cards).
    //
    // Serialize instead. A mutating caller takes this EXCLUSIVELY across the
    // whole apply/forward/clear window; a caller running a plain forward with
    // no factors takes it SHARED, so the common no-LoRA path still runs two
    // lanes concurrently. LoRA is rare (see the plan's LoRA-rarity note), so the
    // exclusive case is the uncommon one.
    //
    // Held by shared_ptr because DeviceCopy is moved into Model::copies_ and a
    // mutex is not movable. One mutex per (master, card) — never per master, or
    // two lanes on DIFFERENT cards would serialise against each other.
    [[nodiscard]] std::shared_mutex& mutation_mu() const { return *mut_mu_; }

    // WHICH at-output LoRA stack is currently applied to this copy ("" = clean).
    //
    // This is what lets two lanes run the SAME stack concurrently instead of
    // serialising: at-output factors are idempotent for a given stack, so if the
    // copy already carries exactly the stack a request wants, that request needs
    // no mutation at all -- it takes the guard SHARED and runs in parallel. Only
    // a stack CHANGE is a mutation.
    //
    // Read/written under mutation_mu (shared to read, exclusive to change), so
    // it is never observed mid-apply.
    [[nodiscard]] const std::string& applied_lora_sig() const { return *applied_sig_; }
    void set_applied_lora_sig(std::string s) const { *applied_sig_ = std::move(s); }
    // Owning handle, paired with mutation_mu_ptr() — see LoraScope.
    [[nodiscard]] std::shared_ptr<std::string> applied_lora_sig_ptr() const { return applied_sig_; }
    // Owning handle, for a caller that caches the guard alongside a module
    // reference and must keep it valid if the copy is later replaced.
    [[nodiscard]] std::shared_ptr<std::shared_mutex> mutation_mu_ptr() const { return mut_mu_; }

    // OWNING accessor, for callers that must outlive the DeviceCopy itself.
    // as() hands back a reference that dangles the moment an eviction drops the
    // copy; a caller running a long operation on the weights (a caption, which
    // takes seconds) needs a strong reference instead. Holding one is also what
    // makes a use_count()-based unload hook honest: the ledger DECLINES while
    // the work is in flight rather than reporting bytes freed that are not.
    template <class M> [[nodiscard]] std::shared_ptr<M> ptr_as() const {
        return std::static_pointer_cast<M>(module_);
    }

    // WEIGHT-TEAR STAMP — a strided sample hash of the resident device bytes,
    // taken beside the writer_epoch it was measured under. Shared across every
    // handout of this copy (a tear is a property of the bytes, not of one
    // lane's handle). stamped/hash/epoch are read and written from multiple
    // runner threads without the copies lock, hence atomics. The verify/stamp
    // policy lives with the SDXL getters (sdxl_component_owner.cpp).
    struct WeightStamp {
        std::atomic<bool>          stamped{false};
        std::atomic<std::uint64_t> hash{0};
        std::atomic<std::uint64_t> epoch{0};
    };
    [[nodiscard]] const std::shared_ptr<WeightStamp>& weight_stamp() const {
        return stamp_;
    }

    // Whether THIS handout of the copy came from a materialise() that actually
    // wrote device memory, as opposed to a warm map hit. Per-CALL, not
    // per-copy: ensure_locked_ sets it on the materialising caller's handout
    // and clears it on every warm hit, and the by-value return of copy_on()
    // is what carries it out. This is what a writer-fence publish must gate
    // on — the per-pipeline *_loaded_ flags reset every job while the shared
    // copy stays warm, so gating on them published fences for writes that
    // never happened (nan-fp8-multilane).
    [[nodiscard]] bool freshly_materialised() const noexcept { return fresh_; }
    void set_fresh(bool f) noexcept { fresh_ = f; }

    // Strong references to the module, INCLUDING this copy's own. Model's
    // holders_on() subtracts that one. Exposed raw because the families do not
    // agree on what "held" means: ComponentModel's DECLINE is on the INNER torch
    // holder's refcount (callers adopt the module OUT of the copy, so this outer
    // pointer stays unique and testing it would free a module mid-forward).
    [[nodiscard]] long module_use_count() const noexcept { return module_.use_count(); }

    // Acquired under the model's publication lock. Copies share the lease;
    // its last destruction publishes completion of the handoff to eviction.
    void hold_handoff(const std::shared_ptr<std::atomic<std::size_t>>& count) {
        handoff_ = std::make_shared<Handoff>(count);
    }

private:
    struct Handoff {
        std::shared_ptr<std::atomic<std::size_t>> count;
        explicit Handoff(std::shared_ptr<std::atomic<std::size_t>> c) : count(std::move(c)) {
            count->fetch_add(1, std::memory_order_release);
        }
        ~Handoff() { count->fetch_sub(1, std::memory_order_release); }
    };
    std::shared_ptr<Handoff> handoff_;
    // Never null: created with the copy so mutation_mu() is always valid, even
    // on a default-constructed (invalid) DeviceCopy.
    std::shared_ptr<std::shared_mutex> mut_mu_ = std::make_shared<std::shared_mutex>();
    // shared_ptr for the same reason as the mutex: DeviceCopy is moved into
    // Model::copies_, and the guard + the state it protects must travel
    // together and stay addressable by every lane holding this copy.
    std::shared_ptr<std::string> applied_sig_ = std::make_shared<std::string>();
    // Never null, same rationale as the mutex/sig above.
    std::shared_ptr<WeightStamp> stamp_ = std::make_shared<WeightStamp>();
    std::shared_ptr<void> module_;
    std::string   tenant_;
    std::size_t   bytes_ = 0;
    std::size_t   total_ = 0;
    std::uint64_t token_ = 0;
    Form          form_  = Form::Full;
    bool          fresh_ = false;
};

// enable_shared_from_this is LOAD-BEARING, not a convenience. Every ledger
// unload hook needs a way back to its master, and capturing a raw `this` leaves
// a hook pointing at freed memory the moment a master is actually erased --
// pthread_mutex_lock on garbage the next time eviction runs. That was latent
// only because no store had a real drop path: ComponentStore never erased and
// ModelPool skipped host_bytes()==0 masters, so masters were immortal. Giving
// the pool a reaper makes it live, so the hooks take weak_from_this() instead.
class ModelBase : public std::enable_shared_from_this<ModelBase>,
                  public fb::AllocOwner {
public:
    explicit ModelBase(ContentKey key) : key_(std::move(key)) {}
    ~ModelBase() override = default;

    // fb::AllocOwner: the allocator's blocks point back HERE, and diagnostics
    // read this name off the live object ("yiffymix_v52XL.unet") instead of a
    // copied string that can go stale.
    [[nodiscard]] std::string alloc_owner_name() const override {
        const auto& r = key_.ref;
        if (!r.label.empty()) {
            // ComponentStore masters have no subkind — ".unknown" is noise.
            const std::string sk{to_string(r.subkind)};
            return sk == "unknown" ? r.label : r.label + "." + sk;
        }
        return std::string(family_to_string(r.family)) + ":" + key_.short_hex();
    }

    // The weak self-reference the load path hands the allocator (see
    // AllocOwnerScope in the materialise overrides).
    [[nodiscard]] std::weak_ptr<const fb::AllocOwner> alloc_owner_ref() const {
        return weak_from_this();   // implicit upcast, weakness preserved
    }

    ModelBase(const ModelBase&) = delete;
    ModelBase& operator=(const ModelBase&) = delete;

    [[nodiscard]] const ContentKey& key()  const noexcept { return key_; }
    // Pool membership is derived from the identity, never stored: the config
    // decides which pool a type lives in, and a copy on the model would be a
    // second answer that can drift.
    [[nodiscard]] ModelType         type() const noexcept { return key_.type(); }

    // MATERIALISED host bytes. Deliberately not the file size: the source file
    // is closed before a master publishes, so a pool that counted file bytes
    // would be budgeting memory nobody holds. (The old name for this,
    // host_pinned_cost(), was a misnomer twice over -- the master store is
    // pageable, and there is no per-model pinned allocation at all.)
    [[nodiscard]] virtual std::size_t host_bytes() const noexcept = 0;

    // This model's eviction weight in the host pool (below 1 = evicted first, above 1 = last; ModelPool's
    // evict_to_fit_): ModelCache::evict_priority_for(key), the one rule (its type's section, a bake's, the
    // standalone VAE's, a component's code default). Asked of the key, never answered by a subclass. A card
    // weighs nothing: its victim is the occupant of the slot being claimed (CardResidency).
    [[nodiscard]] double evict_priority() const;

    // What the kind derived once from its master and its callers read (an embedder's identity, a tagger's
    // blueprint): empty for a model that carries none. Read through facts_of<T> (model_loader.hpp).
    [[nodiscard]] virtual const std::any& facts() const noexcept {
        static const std::any none;
        return none;
    }

    // Does this model BLOCK-STREAM its weights rather than hold them all
    // resident? (LTX DiT, Wan, Flux2/Z-Image DiT + Qwen3.)
    //
    // Load-bearing for residency reasoning: a streamed model's DeviceCopy::bytes()
    // is its WORKING SET, not its weight total, so anything asking "how much would
    // dropping this free" or "could this card ever hold it outright" must know the
    // difference. Default false -- a model that does not say it streams is treated
    // as fully resident, which is the safe direction (it over-states what dropping
    // it yields rather than under-stating what holding it costs).
    [[nodiscard]] virtual bool streamed() const noexcept { return false; }
    // The host master a standalone model's plan is traced from (shared_model_plans keys its layout, never its
    // contents); none for a model without one.
    [[nodiscard]] virtual std::shared_ptr<const Weights> plan_master() const { return {}; }

    // DOES THIS MODEL NEED ONE DEVICE COPY PER LANE?
    //
    // Default NO, and that is the answer for everything today. A device copy is
    // expensive — a 5 GiB UNet or a 10 GiB resident DiT — and duplicating it per
    // lane is only ever justified if two lanes CANNOT share the module safely.
    //
    // This was briefly keyed off streamed(), which conflated two unrelated
    // things: stream_total_bytes exists for ACCOUNTING (so a streamed copy can
    // report a working set for bytes() and a full size for
    // total_weight_bytes()), not to describe thread-safety. Keying the slot off
    // it gave the LTX DiT one copy PER LANE — and on a 32 GiB card that DiT
    // loads RESIDENT, never streaming, so the duplication bought nothing and
    // cost ~10 GiB per extra lane. Measured: four copies of one payload and a
    // ledger reporting 37984.7 MiB resident on a 31855 MiB card.
    //
    // Sharing is safe because the forwards that mutate module state are
    // serialised AND stream-ordered by the family's own guard (see
    // LtxPipeline::SharedModuleGuard): the mutex orders the host-side enqueue
    // and an event orders the GPU work, so one lane's kernels complete before
    // the next lane's begin.
    //
    // A model that genuinely cannot be shared under that guard — one mutating
    // state OUTSIDE its guarded forward — overrides this and pays for the copy.
    [[nodiscard]] virtual bool needs_private_copy() const noexcept { return false; }

    // Enumerate the host ALLOCATIONS this master keeps alive, by identity, so a
    // pool can sum DISTINCT ones rather than trusting each entry's own view.
    //
    // Needed because two entries can share one allocation: an SDXL checkpoint bag
    // and the CLIP/UNet masters carved out of it hold the same Weights. Summing
    // host_bytes() would charge those bytes once per holder.
    //
    // An earlier attempt divided each slice by its use_count(). It read
    // inconsistently within a single pass (a bag dividing by 3 beside a master
    // dividing by 2) and under-reported the pool by ~2.4 GiB, which makes a
    // budget evict LATE -- strictly worse than over-counting. Identity is exact;
    // refcounts sampled without a lock are not.
    //
    // Default: report nothing, so a master with no host bytes (VLM, HostOnly
    // without a bag) is correctly free.
    virtual void for_each_host_alloc(
        const HostAllocationVisitor&) const {}

    // ---- Device residency ----
    // OWNING form of on(): the returned copy is taken under the model's own lock,
    // so it cannot be dangled by a concurrent eviction erasing the map node.
    // PREFER THIS at any call site that dereferences the module or reads the
    // token after on() has returned -- which is all of them that do real work.
    virtual DeviceCopy  copy_on(Gpu&, int lane_slot = 0)  = 0;
    // The copy already on `g` for this lane, or an invalid one: never loads, never waits (a model with no device
    // form has none).
    [[nodiscard]] virtual DeviceCopy try_copy_on(const Gpu&, int /*lane_slot*/ = 0) const { return {}; }
    virtual bool drop_copy_slot_idx(int cuda_index, int copy_lane) {
        return copy_lane < 0 && drop_copy_idx(cuda_index);
    }
    virtual void        drop_from(Gpu&)        = 0;   // free THIS card's copy only
    [[nodiscard]] virtual bool resident_on(const Gpu&) const noexcept = 0;
    [[nodiscard]] virtual std::size_t device_bytes_on(const Gpu&) const noexcept = 0;
    // Residency token of this card's copy, or 0. Callers that must route an
    // eviction through the registry (so its unload hook re-checks under the
    // registry lock) need the token rather than dropping the copy directly.
    [[nodiscard]] virtual std::uint64_t device_token_on(const Gpu&) const noexcept = 0;

    // Parties holding this card's payload BEYOND the store itself. >0 means an
    // evictor must DECLINE: someone adopted the module out of the DeviceCopy and
    // may be mid-forward on it.
    //
    // This is the plan's holders(), and it exists to give ONE name to a test
    // that was open-coded three different ways -- ComponentModel checked the
    // INNER torch holder's refcount, the upscaler/bgremover checked the OUTER
    // shared_ptr, the VAE checked ptr().use_count(). Those differ because the
    // families genuinely differ in what callers adopt, so this stays virtual
    // rather than forcing one spelling on all of them; what it removes is three
    // hand-written refcount comparisons whose polarity had to be re-derived at
    // every site.
    [[nodiscard]] virtual std::size_t holders_on(const Gpu&) const noexcept = 0;

    // Drop this card's copy by ORDINAL. Needed by the unload hooks, which run
    // from the ledger with no Gpu& in hand and must not resurrect one by index
    // (that is the lane-vs-ordinal confusion 3c2c103 removed). False = there was
    // no copy to drop, which the ledger reads as "already gone".
    virtual bool drop_copy_idx(int cuda_index) = 0;

    // ---- Warmth. ONE notion, here, rather than one per cache. ----
    void touch() noexcept {
        access_count_.fetch_add(1, std::memory_order_relaxed);
        last_used_ns_.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                            std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t access_count() const noexcept {
        return access_count_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::chrono::steady_clock::time_point last_used() const noexcept {
        return std::chrono::steady_clock::time_point{
            std::chrono::steady_clock::duration{
                last_used_ns_.load(std::memory_order_relaxed)}};
    }
    [[nodiscard]] double idle_s() const noexcept {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now() - last_used()).count();
    }

private:
    ContentKey key_;
    std::atomic<std::uint64_t> access_count_{0};
    std::atomic<std::int64_t>  last_used_ns_{
        std::chrono::steady_clock::now().time_since_epoch().count()};
};

// Master with NO device copies: it exists only in host RAM and is budgeted by a
// ModelPool. The materialised SDXL checkpoint bag is the case this was written
// for -- four Weights bags plus metadata, which components later read to build
// their own device copies.
//
// ModelBase's five device-residency methods have no meaningful answer for such
// a master, and `on()` in particular returns DeviceCopy& so there is no value to
// return at all. It THROWS rather than inventing one: asking a host-only master
// for a device copy is a programming error, not a runtime condition, and a
// silently-empty DeviceCopy would surface later as a mystery zero-byte
// residency entry instead of at the call that was wrong.
//
// (This is the gap that left step 3's pools holding nothing: the plan's §2
// ModelBase could not express a host-only master, so nothing host-side could
// be put in a pool.)
class HostOnlyModel : public ModelBase {
public:
    using ModelBase::ModelBase;

    DeviceCopy copy_on(Gpu&, int) override {
        throw std::logic_error("host-only master has no device copy: " + key().describe());
    }
    void drop_from(Gpu&) override {}
    [[nodiscard]] bool resident_on(const Gpu&) const noexcept override { return false; }
    [[nodiscard]] std::size_t device_bytes_on(const Gpu&) const noexcept override { return 0; }
    [[nodiscard]] std::uint64_t device_token_on(const Gpu&) const noexcept override { return 0; }
    // No device copy exists, so nobody can be holding one and there is nothing
    // to drop. Both answers are facts about this class, not "unknown".
    [[nodiscard]] std::size_t holders_on(const Gpu&) const noexcept override { return 0; }
    bool drop_copy_idx(int) override { return false; }
};

// Typed master. `Module` is the concrete thing a card ends up holding --
// Access to a SHARED device copy for one request's at-output LoRA stack.
//
// The point is that identical stacks do NOT have to serialise. At-output
// factors are idempotent for a given stack, so if the copy already carries
// exactly what this request wants, nothing is mutated and the request runs
// under a SHARED lock -- two lanes with the same LoRA (the common case when a
// popular LoRA is in flight twice) run genuinely in parallel, and the second
// one also skips the re-apply work entirely.
//
// Only a stack CHANGE mutates, and that holds the EXCLUSIVE lock for the WHOLE
// scope -- the apply, the forward and the clear. It is never downgraded: the
// factors are live on the shared copy for the entire forward, so releasing
// after the apply would let a peer lane read them mid-forward or start
// rewriting them.
//
// So the ONLY parallelism this class provides is the matching-sig fast path
// above. A stack change serialises every peer on that card for the full
// apply/forward/clear window. Size lane concurrency off that, not off a
// downgrade -- an earlier version of this comment described a downgrade-to-
// shared and a kMaxFlips ping-pong breaker, neither of which was ever
// implemented (the sole occurrence of kMaxFlips in the tree was that comment).
class LoraScope {
public:
    LoraScope() = default;

    // Takes the guard and the applied-stack state as OWNING handles rather than
    // a DeviceCopy&: an eviction can replace the copy in Model::copies_ while a
    // lane still holds this scope, and a reference into the map would dangle.
    // Both handles travel with the copy and outlive it.
    // force_exclusive: take the writer lock even when the applied stack
    // matches. The case that needs it: a shared fp8 copy whose promoted
    // layers are still CALIBRATING — every forward then MUTATES calibration
    // state (running activation max, counters, freeze), so two lanes on the
    // "read-only" shared path are concurrent writers to the same module
    // (nan-fp8-multilane B2). The caller decides, because only it can see
    // the module's calibration state.
    LoraScope(std::shared_ptr<std::shared_mutex> mu,
              std::shared_ptr<std::string> applied,
              std::string want_sig,
              bool force_exclusive = false)
        : mu_(std::move(mu)), applied_(std::move(applied)), want_(std::move(want_sig))
    {
        if (!mu_ || !applied_) return;   // component not loaded — nothing shared

        // FAST PATH: the copy already carries exactly this stack, so nothing is
        // mutated. Take SHARED and run in parallel with every other lane on the
        // same stack -- and skip the re-apply work entirely.
        if (!force_exclusive) {
            std::shared_lock<std::shared_mutex> sh(*mu_);
            if (*applied_ == want_) {
                sh_ = std::move(sh);
                arm_fence_(/*exclusive=*/false);
                return;
            }
        }
        // MUTATING PATH: this request changes the stack, so it holds EXCLUSIVE
        // for its whole forward. The factors live in the weights until they are
        // replaced, so releasing after the apply would let another lane read
        // them mid-forward.
        ex_ = std::unique_lock<std::shared_mutex>(*mu_);
        arm_fence_(/*exclusive=*/true);
        // Re-check under exclusive: another lane may have installed our stack
        // while we were between locks, in which case there is nothing to apply.
        needs_apply_ = (*applied_ != want_);
    }

    // True iff the caller must clear+apply the stack. The caller does the apply
    // itself (it also measures the allocator delta and registers LoRA
    // residency), then calls mark_applied(). The sig is deliberately NOT set
    // here: recording a stack that was never applied would make the next lane
    // take the shared path and run against clean weights.
    [[nodiscard]] bool needs_apply() const { return needs_apply_; }
    void mark_applied() { if (applied_) *applied_ = want_; needs_apply_ = false; }
    // The copy no longer carries a known stack (a clear that is not followed by
    // an apply, or a handle release). Forces the next requester to re-apply.
    void invalidate() { if (applied_) applied_->assign("\xffunknown"); }

    // SELF-POISON ON AN INCOMPLETE APPLY.
    //
    // Every caller is shaped `if (s.needs_apply()) { clear_loras(...); apply...;
    // s.mark_applied(); }`. If anything between the clear and mark_applied
    // throws — apply_lora reading a malformed LoRA, a bad_alloc measuring the
    // delta — the weights have been cleared (or half-patched) while the sig
    // still names the OLD stack. Unwinding used to just drop the lock, leaving
    // the copy permanently mislabelled: the next requester for that old stack
    // matched the sig, took the SHARED path, skipped the re-apply and ran
    // against weights that no longer carry it. Nothing ever repaired it, and
    // invalidate() — written for exactly this — had no callers.
    //
    // Doing it here rather than in a catch at each site means no apply path can
    // forget. `needs_apply_` is still true only if mark_applied() never ran, and
    // the sentinel is a string no request can produce, so the next requester is
    // forced to re-apply. Worst case that costs one redundant re-apply.
    ~LoraScope() {
        if (needs_apply_ && applied_) applied_->assign("\xffunknown");
        // Destructor: nothing may leave it. fence_release enforces its own
        // contract, but this is the last line of defence for a path that
        // once turned one dying card into a dead daemon.
        try { release_fence_(); } catch (...) {}
    }

    // Move must DISARM the source, or the moved-from husk poisons the sig its
    // new owner is about to set legitimately (a defaulted move copies the bool
    // and leaves applied_ non-null).
    LoraScope(LoraScope&& o) noexcept
        : mu_(std::move(o.mu_)), applied_(std::move(o.applied_)),
          want_(std::move(o.want_)), needs_apply_(o.needs_apply_),
          sh_(std::move(o.sh_)), ex_(std::move(o.ex_)),
          fenced_(o.fenced_), fence_ex_(o.fence_ex_), fence_dev_(o.fence_dev_) {
        o.needs_apply_ = false;
        o.applied_.reset();
        o.fenced_ = false;   // the fence moves with the lock; release it ONCE
    }
    LoraScope& operator=(LoraScope&& o) noexcept {
        if (this != &o) {
            // Release what we hold first, poisoning if our own apply never
            // completed — reassignment is a scope end for the old contents.
            if (needs_apply_ && applied_) applied_->assign("\xffunknown");
            // noexcept move-assign: same guard as the destructor.
            try { release_fence_(); } catch (...) {}   // our own scope is ending; publish before we drop it
            // Move-assigning an empty lock releases whichever we currently hold.
            ex_ = std::unique_lock<std::shared_mutex>{};
            sh_ = std::shared_lock<std::shared_mutex>{};
            mu_ = std::move(o.mu_);
            applied_ = std::move(o.applied_);
            want_ = std::move(o.want_);
            needs_apply_ = o.needs_apply_;
            sh_ = std::move(o.sh_);
            ex_ = std::move(o.ex_);
            fenced_    = o.fenced_;
            fence_ex_  = o.fence_ex_;
            fence_dev_ = o.fence_dev_;
            o.needs_apply_ = false;
            o.applied_.reset();
            o.fenced_ = false;
        }
        return *this;
    }
    LoraScope(const LoraScope&) = delete;
    LoraScope& operator=(const LoraScope&) = delete;

private:
    std::shared_ptr<std::shared_mutex> mu_;
    std::shared_ptr<std::string>       applied_;
    std::string                        want_;
    bool                               needs_apply_ = false;
    std::shared_lock<std::shared_mutex> sh_;
    std::unique_lock<std::shared_mutex> ex_;
    // CUDA ordering, on top of the host locking above. The shared/exclusive
    // DECISION is unchanged — the fast path stays shared and lanes on a matching
    // LoRA stack still run in parallel. This only makes the GPU respect the
    // ordering the mutex already implies on the host.
    bool          fenced_    = false;
    bool          fence_ex_  = false;
    torch::Device fence_dev_{torch::kCPU};

    void arm_fence_(bool exclusive) {
        fence_dev_ = current_stage_device();
        if (!fence_dev_.is_cuda()) return;
        fence_ex_ = exclusive;
        fenced_   = true;
        fence_acquire(mu_, fence_dev_, fence_ex_);
    }
    void release_fence_() {
        if (!fenced_) return;
        fenced_ = false;
        fence_release(mu_, fence_dev_, fence_ex_);
    }
};

// ---------------------------------------------------------------------------
// THE LOADER (plan 9.1). One Model<Module> per master, one materialise for every kind
// (model_loader.hpp), driven by what a kind IS (LoadSpec) and the few steps in which
// kinds truly differ (LoadRecipe). There are no subclasses: a kind is a spec and a recipe.

// What a loaded model is, typed. Every field is a fact of the kind and its content, never of the job.
struct LoadSpec {
    ModelSubkind    subkind = ModelSubkind::Unknown;       // typed: the row's kind, its strings, its weight rules
    std::string     label{};                                // display / row label (file stem, unit, checkpoint)
    // The row's subkind string when one kind has several (the tagger's "jtp3" / "pilot2"); empty: the kind's own
    // (residency_strings).
    std::string     variant{};
    c10::ScalarType dtype = c10::kHalf;                     // the device module's dtype
    StageKind       load_stage = StageKind::LOAD_CHECKPOINT;   // the LOAD_* row a device load bills
    std::string     load_name{};                            // that row's name when not the label (LTX: its file)
    // The model block-streams (its device copy holds a working set, one copy per lane for the
    // kinds whose walk rebinds parameters: private_copy).
    bool            streamed = false;
    // >0: what a full materialisation would cost (Form follows the measurement: Streamed only when
    // the measured working set is smaller). 0 with streamed: the recipe's stream_total answers.
    std::size_t     stream_total_bytes = 0;
    bool            private_copy = false;                   // one device copy per lane
};

// What a recipe's steps read of the load in progress.
struct LoadContext {
    Gpu&                                  gpu;
    torch::Device                         device;
    c10::ScalarType                       dtype;
    const std::string&                    tenant;     // the arena tenant (DeviceCopy::tenant), made once
    int                                   copy_lane;  // -1 = the copy every lane shares
    const std::shared_ptr<const Weights>& master;     // null for a kind with none (yet)
};

// The steps in which kinds differ. Every one is optional but `build` for a kind whose master is poured.
// Captures are BY VALUE and own what they name: a master keeps its recipe for every re-materialise after an
// eviction, so a [&] dangles on the second load, not the first (the 4ef8dd1 class).
template <class Module> struct LoadRecipe {
    // The module's structure on the device, no weights (ShapeModuleConstructionScope inside).
    std::function<void(Module&, const LoadContext&)> build;
    // The same, for a kind whose structure is made whole rather than filled into an empty holder (the tagger's
    // polymorphic structure, made by its blueprint). A recipe sets one of build and make.
    std::function<std::shared_ptr<Module>(const LoadContext&)> make;
    // How the master reaches the module. Unset: restore_module_from_host. Kinds that bind a streamed module
    // to meta tensors, fill by prefix or by blocks, or use the pinned ring set it (and then may meet a null
    // master, which they judge themselves: the SDXL UNet's block manifest has none).
    std::function<LoadStats(Module&, const LoadContext&)> pour;
    // Straight from the file, for a load with no master (yet). Per job: refreshed by every request.
    std::function<void(Module&, const LoadContext&)> cold_load;
    // The master built from the source file on first device use (a block-streamed component: the module
    // never holds every block, so it cannot be captured).
    std::function<Weights(const LoadContext&)> host;
    // After a cold load, capture the module as the master (D2H once; every later load is an H2D).
    bool capture = false;
    // Per card, after the master is captured and never entering it (fp8/nvfp4 quantise, int8 transpose,
    // fp8 expand, eval and device fields): a master is shared by every card and carries no architecture.
    std::function<void(Module&, const LoadContext&)> finish;
    // Once the device copy exists: a module that carries the copy's mutation guard takes it here.
    std::function<void(Module&, DeviceCopy&)> bind_copy;
    // Per card, before anything is allocated: throws when this card cannot run the kind. A refusal,
    // never a fallback.
    std::function<void(const Gpu&)> admit;
    // The module's device bytes, for a module that is no torch holder (the tagger's polymorphic structure).
    std::function<std::size_t(Module&, torch::Device)> measure;
    // A streamed copy's full cost when it is only known from the built module (the SDXL UNet's layout).
    std::function<std::size_t(Module&)> stream_total;
    // A caller-known resident floor (LTX's resident DiT). Per job: refreshed by every request.
    std::shared_ptr<std::size_t> min_bytes;
};

// The row strings of a kind: ComponentTenancy::family / subkind as /vram, /taggers and the status frames have
// always spelled them (one table, model_loader.cpp).
struct ResidencyStrings { std::string_view family, subkind; };
[[nodiscard]] ResidencyStrings residency_strings(ModelSubkind) noexcept;
// The family whose weights a kind is (the same table): Unknown for a kind no family owns (the aux kinds).
[[nodiscard]] ModelFamily kind_family(ModelSubkind) noexcept;

// RRDBNet, BiRefNet, SDXLUNet, LtxDiT, ...
template <class Module>
class Model final : public ModelBase {
public:
    // `facts`: what the kind derived once from its master and its callers read (facts_of<T>).
    Model(ContentKey key, LoadSpec spec, LoadRecipe<Module> recipe, std::any facts = {})
        : ModelBase(std::move(key)), spec_(std::move(spec)), recipe_(std::move(recipe)),
          facts_(std::move(facts)), private_copy_(spec_.private_copy) {}

    [[nodiscard]] const LoadSpec& spec() const noexcept { return spec_; }
    [[nodiscard]] const std::any& facts() const noexcept override { return facts_; }
    [[nodiscard]] bool streamed() const noexcept override { return spec_.streamed; }
    // Set once, never cleared: the slot decision is the same for every requester of this key.
    [[nodiscard]] bool needs_private_copy() const noexcept override {
        return private_copy_.load(std::memory_order_acquire);
    }
    void set_private_copy() noexcept { private_copy_.store(true, std::memory_order_release); }
    // ONE key space: the residency composition from the row strings, so ledger lookups keyed by tenants hit.
    [[nodiscard]] std::string alloc_owner_name() const override {
        const std::string component = spec_.variant.empty()
            ? std::string(residency_strings(spec_.subkind).subkind) : spec_.variant;
        if (spec_.label.empty()) return component;
        return component.empty() ? spec_.label : spec_.label + "." + component;
    }

    // Adopt a later request's per-job steps (cold_load, min_bytes): the first request must not govern every
    // re-materialise for the life of the process (LTX's loader captures that job's activation reserve). The
    // other steps are properties of the CONTENT (one key = one shape, one finish) and are never replaced.
    void refresh(const LoadRecipe<Module>& per_job) {
        std::lock_guard<std::mutex> lk(load_mu_);
        recipe_.cold_load = per_job.cold_load;
        recipe_.min_bytes = per_job.min_bytes;
    }

    // ANY slot on this card. A streamed model with per-lane copies is resident
    // on the card if any lane holds one -- "is it warm here" is a card question,
    // and answering it per-lane would report cold for a card that is holding the
    // weights on a sibling lane.
    [[nodiscard]] bool resident_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        const int card = model_card_index(g);
        for (const auto& [slot, copy] : copies_)
            if (slot.card == card && copy.valid()) return true;
        return false;
    }

    // SUM across slots: N per-lane streamed copies each hold their own prefetch
    // window, and all of it is really resident on this card. Reporting one
    // slot's bytes would under-declare the card by a factor of the split.
    [[nodiscard]] std::size_t device_bytes_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        const int card = model_card_index(g);
        std::size_t n = 0;
        for (const auto& [slot, copy] : copies_)
            if (slot.card == card) n += copy.bytes();
        return n;
    }

    // FIRST valid slot on the card. Callers use this for "keep this alive"
    // pins; with per-lane streamed copies each slot carries its own token, so a
    // caller that needs ITS lane's token must ask through copy_on(g, lane_slot).
    [[nodiscard]] std::uint64_t device_token_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        const int card = model_card_index(g);
        for (const auto& [slot, copy] : copies_)
            if (slot.card == card && copy.valid()) return copy.token();
        return 0;
    }

    void drop_from(Gpu& g) override { drop_copy(model_card_index(g)); }

    bool drop_copy_idx(int cuda_index) override { return drop_copy(cuda_index); }

    bool drop_copy_slot_idx(int cuda_index, int copy_lane) override {
        if (copy_lane < 0) return drop_copy(cuda_index);
        const ResidencySlot slot{cuda_index, copy_lane};
        typename decltype(copies_)::node_type retired;
        {
            std::lock_guard lock(copies_mu_);
            if (loading_.contains(slot) || handoffs_locked_(cuda_index) != 0) return false;
            const auto found = copies_.find(slot);
            if (found == copies_.end() || !found->second.valid() || adopted_holders_(found->second) != 0)
                return false;
            retired = copies_.extract(found);
        }
        return !retired.empty();
    }


    // Slot granularity for THIS model: one copy per lane when it needs a private copy (LoadSpec::private_copy),
    // otherwise the one copy every lane shares.
    [[nodiscard]] ResidencySlot slot_of(const Gpu& g, int lane_slot) const noexcept {
        return ResidencySlot{model_card_index(g),
                             this->needs_private_copy() ? lane_slot : 0};
    }

    // ---- Plan §2: the materialised host master ----
    //
    // set_master() is called by produce() under the pool's per-key single-flight
    // latch, so exactly one thread installs it. master() is the read side; a
    // phase-B materialise pours it with master()->load_into(module, dev, dtype).
    //
    // RETURNED BY VALUE. A reference to the member is only sound if the member
    // cannot change under the caller, and the comment above -- "called under the
    // pool's per-key single-flight latch, so exactly one thread installs it" --
    // is FALSE for ComponentModel. That latch (ensure_locked_) is keyed by CUDA
    // INDEX and its own comment says "different cards never touch each other's
    // latch", while ONE ComponentModel serves every card (ComponentStore::key_for
    // folds no device in). Two cards materialising the same component therefore
    // both passed `!master()` and both assigned -- a torn non-atomic shared_ptr
    // write, and the loser's Weights freed while component_model handed
    // `master().get()` (a RAW pointer) to the family loader. LTX keeps that raw
    // pointer for the whole life of the device copy and dereferences it per
    // block, so the dangling read is not a narrow window -- it is every block of
    // every step. Handing back a refcounted copy is what makes .get() legitimate.
    [[nodiscard]] std::shared_ptr<const Weights> master() const noexcept {
        std::lock_guard lk(master_mu_);
        return master_;
    }
    [[nodiscard]] std::shared_ptr<const Weights> plan_master() const override { return master(); }
    void set_master(std::shared_ptr<const Weights> w) noexcept {
        std::lock_guard lk(master_mu_);
        master_ = std::move(w);
    }

    // Build and install the master EXACTLY ONCE across all cards, returning the
    // installed one -- which may be another card's, not the one `make` built.
    //
    // The build runs under its own mutex rather than under master_mu_ because it
    // is a multi-GiB file read: readers like host_bytes() are consulted per
    // admission decision and must not block behind it. Lock order is always
    // master_build_mu_ -> master_mu_, never the reverse.
    //
    // This also removes the DOUBLE BUILD the race implied. Two cards each
    // materialising a ~12 GiB Gemma master transiently held two of them; the
    // second now waits and takes the first's.
    std::shared_ptr<const Weights> install_master_once(
        const std::function<Weights()>& make) {
        if (auto m = master()) return m;
        std::lock_guard build_lk(master_build_mu_);
        if (auto m = master()) return m;   // another card won while we waited
        auto built = std::make_shared<const Weights>(make());
        std::lock_guard lk(master_mu_);
        master_ = built;
        return built;
    }

    // DEFAULT host accounting for every typed master: the bytes it actually
    // holds. A subclass not yet converted to install a master reports 0 through
    // this without special-casing, and converting it is what turns its pool
    // budget on -- there is no third place to keep the number in sync.
    //
    // Weights::bytes() is computed once at finalize(), so this is a load, not a
    // walk -- it is called per admission decision.
    [[nodiscard]] std::size_t host_bytes() const noexcept override {
        const auto m = master();
        return m ? m->bytes() : 0;
    }

    // Enumerate the host ALLOCATIONS this master keeps alive, by identity.
    //
    // host_bytes() alone cannot bound a pool once two entries can share one
    // allocation -- an SDXL bag and the component masters carved out of it hold
    // the same Weights -- because summing it counts those bytes once per holder.
    // The pool therefore sums DISTINCT pointers instead, which is exact by
    // construction and needs no reference counting.
    //
    // An earlier attempt divided each slice's bytes by its use_count(). It read
    // differently from different entries in the same pass (a bag dividing by 3
    // beside a master dividing by 2) and under-reported the pool by ~2.4 GiB, so
    // the budget would have evicted late. Identity is not approximate; refcounts
    // sampled without a lock are.
    void for_each_host_alloc(
        const HostAllocationVisitor& fn) const override {
        // Snapshot the immutable host representation, then visit its actual
        // allocations outside master_mu_. Storage identifies its funding ledger.
        if (const auto m = master()) m->for_each_host_alloc(fn);
    }

    // Handoffs and adopted holders are checked under the publication lock.
    [[nodiscard]] std::size_t holders_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lock(copies_mu_);
        const int card = model_card_index(g);
        std::size_t held = handoffs_locked_(card);
        for (const auto& [slot, copy] : copies_)
            if (slot.card == card && copy.valid()) held += adopted_holders_(copy);
        return held;
    }

    // Drop by PHYSICAL cuda ordinal. The registry's unload hook runs deep inside
    // eviction and has the ordinal, not a Gpu& -- and reaching back through Gpus
    // from there would take a second lock on the hot eviction path.
    //
    // RETURNS whether a copy was actually erased, and every unload hook must
    // propagate that as its own return value. A hook returning true is asserting
    // the bytes are gone, and the ledger then debits resident_bytes_ and erases
    // the Entry -- so a hook that reports `freed` without erasing anything is
    // lying by exactly the size of the model.
    //
    // The case that makes this load-bearing: materialise() registers the ledger
    // Entry as its LAST act, but copy_on() only publishes the DeviceCopy into copies_
    // afterwards, once it has retaken copies_mu_. An eviction landing in that
    // window -- a cross-GPU reserve_aux evicting from a foreign thread, or a
    // lane's OOM hard_teardown -- found no published copy, erased nothing, and
    // said `true` anyway. The ledger dropped the Entry and copy_on() then published a
    // copy carrying a DEAD token, after which every unload/touch/pin on it is a
    // no-op and the memory is unreclaimable for the life of the process.
    // Reporting the truth makes that unload DECLINE, and the ledger retries once
    // the copy is really there.
    bool drop_copy(int cuda_index) {
        bool erased = false;
        {
            std::lock_guard<std::mutex> lk(copies_mu_);
            // A loading slot already owns its publication node. Neither an
            // eviction nor a just-registered token may erase it before commit.
            for (const auto& slot : loading_)
                if (slot.card == cuda_index) return false;
            if (handoffs_locked_(cuda_index) != 0) return false;
            // The acquire above observes adoption before the last handoff
            // release. Check the adopted references under this same lock;
            // a check in the unload hook followed by a later erase races reuse.
            for (const auto& [slot, copy] : copies_)
                if (slot.card == cuda_index && copy.valid() && adopted_holders_(copy) != 0)
                    return false;
            // EVERY slot on the card. With per-lane streamed copies a card-level
            // eviction that erased one slot would leave the siblings resident
            // while the ledger believed the whole model gone.
            for (auto i = copies_.begin(); i != copies_.end(); )
                if (i->first.card == cuda_index) { i = copies_.erase(i); erased = true; }
                else ++i;
        }
        return erased;
    }

private:
    // THE load (model_loader.hpp, the one definition). Called ONCE per (model, slot) -- copy_on() holds
    // the per-slot latch across it, so N runner threads racing for one model on one card make one copy.
    DeviceCopy materialise(Gpu&);
    // Materialization may run concurrently for different slots; invocation identity is thread-local and
    // never mutable state on the shared master.
    inline static thread_local int materialising_copy_lane_ = -1;
    // The recipe's steps as one materialise reads them (cold_load and min_bytes may be refreshed meanwhile).
    [[nodiscard]] LoadRecipe<Module> recipe_snapshot_() const {
        std::lock_guard<std::mutex> lk(load_mu_);
        return recipe_;
    }

    LoadSpec           spec_;
    mutable std::mutex load_mu_;   // recipe_'s per-job steps (leaf)
    LoadRecipe<Module> recipe_;
    const std::any     facts_;
    std::atomic<bool>  private_copy_;


public:
    DeviceCopy copy_on(Gpu& g, int lane_slot = 0) override {
        std::unique_lock lock(copies_mu_);
        DeviceCopy copy = ensure_locked_(g, lane_slot, lock);
        copy.hold_handoff(handoff_counter_locked_(model_card_index(g)));
        return copy;
    }

    // The copy already on `g`, or an INVALID DeviceCopy if there is none.
    // Never materialises and never waits on the load latch.
    //
    // For callers that must reason about a warm copy BEFORE deciding to load —
    // notably LTX, whose resident-vs-streaming reserve has to know whether the
    // cached DiT is holding its blocks resident. Its pipeline handle is null at
    // that point (load_tae unconditionally unload_dit()s it) even though the
    // device copy is still there, so asking the local handle answered "cold" on
    // every warm job.
    // THE CALLER'S OWN SLOT, never "the first one on this card".
    //
    // This scanned for the first valid slot on the card, which is correct only
    // while every lane shares one copy. For a STREAMED model each lane has its
    // own, so lane 1 asking "is my copy warm?" was handed LANE 0's copy — and
    // with it lane 0's ledger token and mutation guard.
    //
    // That is the sharing-dependent corruption: LtxPipeline::load_dit takes the
    // warm copy's token and passes it to ltx_ensure_vram as the thing to KEEP,
    // so lane 1's reserve protected lane 0's DiT and left its own evictable for
    // the whole sample. It can only bite when another lane holds a copy — i.e.
    // exactly when the card is shared with other work.
    //
    // slot_of() collapses to lane 0 for anything not streamed, so a shared
    // component still resolves to the one copy every lane uses.
    // EVERY valid copy on the card, one per lane slot (streamed / private
    // components hold one per lane). holders_on() sums holders over these:
    // probing lane 0 alone read zero holders while another lane was
    // mid-forward on its own copy, and the unload hook then failed to DECLINE.
    [[nodiscard]] std::vector<DeviceCopy> copies_on(const Gpu& g) const {
        std::lock_guard<std::mutex> lk(copies_mu_);
        const int card = model_card_index(g);
        std::vector<DeviceCopy> out;
        for (const auto& [slot, copy] : copies_)
            if (slot.card == card && copy.valid()) {
                out.push_back(copy);
                out.back().hold_handoff(handoff_counter_locked_(card));
            }
        return out;
    }

    [[nodiscard]] DeviceCopy try_copy_on(const Gpu& g, int lane_slot = 0) const override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        auto it = copies_.find(slot_of(g, lane_slot));
        if (it == copies_.end() || !it->second.valid()) return {};
        // Same staleness rule as ensure_locked_: a copy whose residency row is
        // gone is not warm, whatever the map says. Reported cold; the next
        // copy_on() erases and re-materialises it.
        if (it->second.token() != 0 && !residency_row_alive(g.cuda_index(), it->second.token()))
            return {};
        // Never a materialising path, so never a fresh handout — clear the
        // by-value copy's flag (the stored slot may still carry its
        // materialiser's stamp until the next copy_on warm hit clears it).
        DeviceCopy out = it->second;
        out.hold_handoff(handoff_counter_locked_(model_card_index(g)));
        out.set_fresh(false);
        return out;
    }

private:
    std::shared_ptr<std::atomic<std::size_t>> handoff_counter_locked_(int card) const {
        if (const auto found = handouts_.find(card); found != handouts_.end())
            return found->second;
        auto counter = std::make_shared<std::atomic<std::size_t>>(0);
        handouts_.emplace(card, counter);
        return counter;
    }
    std::size_t handoffs_locked_(int card) const noexcept {
        const auto found = handouts_.find(card);
        return found == handouts_.end() ? 0 : found->second->load(std::memory_order_acquire);
    }
    static std::size_t adopted_holders_(const DeviceCopy& copy) noexcept {
        const auto outer = copy.module_use_count();
        std::size_t held = outer > 1 ? static_cast<std::size_t>(outer - 1) : 0;
        if constexpr (requires(const Module& m) { m.ptr().use_count(); }) {
            const auto inner = copy.template as<Module>().ptr().use_count();
            if (inner > 1) held += static_cast<std::size_t>(inner - 1);
        }
        return held;
    }

    DeviceCopy& ensure_locked_(Gpu& g, int lane_slot, std::unique_lock<std::mutex>& lk) {
        // PER-SLOT, not per-card. For a fully-resident model slot_of() collapses
        // every lane onto lane 0, so this is byte-for-byte the old behaviour. For
        // a streamed model each lane gets its own slot -- which is the point:
        // two lanes must NOT share one module, and they must not serialise on
        // each other's load either.
        const ResidencySlot idx = slot_of(g, lane_slot);

        // PER-CARD SINGLE-FLIGHT. materialise() runs out of the map lock -- it
        // reads from host memory and copies over PCIe, and holding the lock
        // across it would serialise unrelated cards. But "out of the lock" is
        // not the same as "unguarded": without the latch below, two runner
        // threads asking for the same model on the same card BOTH materialise.
        // That is not merely wasteful work. Each materialise() registers its own
        // ledger Entry, and only one DeviceCopy can win the map slot -- so the
        // loser's copy is discarded holding a live registry token that nobody
        // ever forgets. The result is a phantom ledger entry the size of the
        // whole model (6 GiB for a VLM, ~5 GiB for a UNet) plus a transient 2x
        // VRAM spike during the overlap.
        //
        // So a second caller for the same card WAITS and then takes the winner's
        // copy. Different cards never touch each other's latch.
        while (loading_.count(idx) != 0) loading_cv_.wait(lk);
        auto it = copies_.find(idx);
        if (it != copies_.end() && it->second.valid()) {
            // A COPY IS ONLY WARM IF ITS RESIDENCY ROW IS. valid() says the copy
            // holds a module; it says nothing about whether the arena still holds
            // the BYTES. When residency retires and forgets the row (a refill,
            // an eviction whose unload hook could not reach this map) the copy
            // here becomes a stale handle to a dead token: every copy_on() hands
            // it back, every pin() on its token refuses, and a pin-or-retry loop
            // spins its whole budget in one millisecond re-acquiring the same
            // corpse. Measured (maltose 2026-08-17 01:27, cuda:5 token 543):
            // 84 misses / 28 job bounces in a 3-second wedge on the fixed
            // daemon. So: token registered but no live row -> the copy is
            // gone; erase it and materialise fresh, exactly as if it had never
            // been here. A tokenless copy (band-backed component) has no row
            // to check and is trusted as before.
            const bool stale = it->second.token() != 0
                            && !residency_row_alive(g.cuda_index(), it->second.token());
            // Warm hit: nothing was written, so the handout must not read as
            // fresh even if the stored slot was stamped by its materialiser.
            if (!stale) { it->second.set_fresh(false); return it->second; }
            spdlog::warn("[model] {} on cuda:{}: dropping STALE device copy (token {} has no "
                         "live residency row) — re-materialising",
                         key().describe(), g.cuda_index(), it->second.token());
            copies_.erase(it);
        }

        // Allocate every publication resource before materialisation can
        // register GPU bytes. Other cards may rehash the map while unlocked;
        // the node remains owned until this load commits or rolls back.
        copies_.try_emplace(idx);
        std::optional<DeviceCopy> made;
        loading_.insert(idx);
        lk.unlock();
        try {
            struct CopySlotScope {
                int previous;
                explicit CopySlotScope(int lane) : previous(materialising_copy_lane_) { materialising_copy_lane_ = lane; }
                ~CopySlotScope() { materialising_copy_lane_ = previous; }
            } copy_slot(this->needs_private_copy() ? idx.lane : -1);
            made.emplace(materialise(g));
        } catch (...) {
            // A throwing load must not strand every waiter on this card.
            lk.lock();
            copies_.erase(idx);
            loading_.erase(idx);
            loading_cv_.notify_all();
            throw;
        }
        lk.lock();
        DeviceCopy& slot = copies_.find(idx)->second;
        slot = std::move(*made);  // shared ownership moves; no allocation
        // Only the materialising caller's handout carries fresh=true; latch
        // waiters resume above and take the warm-hit path, which clears it.
        slot.set_fresh(true);
        loading_.erase(idx);
        loading_cv_.notify_all();
        return slot;
    }

    // Shared immutable host weights retain their transfer metadata and NUMA
    // placement. Component masters can alias a checkpoint's backing rather
    // than duplicating it per device or model label.
    std::shared_ptr<const Weights> master_;
    // Guards master_ itself (short, never held across I/O). Mutable so the const
    // readers -- master(), host_bytes(), for_each_host_alloc() -- can take it.
    mutable std::mutex master_mu_;
    // Held across the multi-GiB build in install_master_once so exactly one card
    // builds. Separate from master_mu_ so admission-path readers never wait on a
    // file read. Order: master_build_mu_ -> master_mu_.
    std::mutex master_build_mu_;

    mutable std::mutex copies_mu_;
    std::unordered_map<ResidencySlot, DeviceCopy, ResidencySlotHash> copies_;
    // Slots with a materialise in flight. Keyed by SLOT so two lanes of a
    // streamed model load concurrently instead of queueing behind one another —
    // a per-card latch would have reintroduced the serialisation this whole
    // change exists to remove.
    std::unordered_set<ResidencySlot, ResidencySlotHash> loading_;
    std::condition_variable             loading_cv_;
    // Shared counters outlive the model if an external handoff is still owned.
    mutable std::unordered_map<int, std::shared_ptr<std::atomic<std::size_t>>> handouts_;
};

}  // namespace foxburrow
