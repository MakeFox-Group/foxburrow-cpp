#pragma once

// ModelBase / DeviceCopy / Model<Module> — one model, one master, N device copies.
//
// The tree has SIX caches that all mean "this thing is loaded": Cache<T> for
// host files, Cache<Checkpoint> for materialised SDXL bags, ComponentModuleCache
// and DeviceModuleCache for device modules (near-line-for-line twins of each
// other), plus VAECache/UpscalerCache/TaggerCache/BgremoverCache layered on top.
// Each keeps its own budget, its own LRU, its own single-flight latch and its own
// VRAMRegistry token, and none of them can see the others. That is why the same
// 161 MiB VAE file can be resident under forty different labels at once.
//
// The split here is the one that was missing:
//
//   ModelBase   — the MASTER. Host-side, one per ContentKey, owned by a
//                 ModelPool. Knows what it is and how big it is in RAM.
//   DeviceCopy  — a disposable per-card materialisation. N per master.
//
// Losing a DeviceCopy costs a re-upload; losing the master costs a disk read.
// Conflating them is what makes eviction guess.

#include "foxburrow/content_key.hpp"
#include "foxburrow/model_type.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

namespace foxburrow {

class Gpu;

// The PHYSICAL cuda ordinal of a card. Free function, defined in model_base.cpp,
// so this header stays independent of gpu.hpp -- the master/copy vocabulary
// should not drag in the device layer.
//
// A device copy is keyed by this and never by a scheduler lane: split lanes
// share one card and must share its copy, or the card ends up holding the same
// weights twice with the allocator fenced against itself.
[[nodiscard]] int model_card_index(const Gpu&) noexcept;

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

    // Per-card residency identity. Today that is the VRAMRegistry token, which
    // is what every "keep this alive across my forward" call site already
    // speaks. It lives on the COPY rather than the master because residency is
    // per-card -- the same master on two cards has two of them.
    //
    // The token itself disappears when Gpu owns residency directly; the
    // accessor is what keeps those call sites from having to change twice.
    [[nodiscard]] std::uint64_t token() const noexcept { return token_; }
    void set_token(std::uint64_t t) noexcept { token_ = t; }

    // TYPED accessor. Callers get their concrete module back rather than a
    // handle they have to cast; Model<Module>::module_on() wraps this so the
    // cast happens in exactly one place.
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

private:
    // Never null: created with the copy so mutation_mu() is always valid, even
    // on a default-constructed (invalid) DeviceCopy.
    std::shared_ptr<std::shared_mutex> mut_mu_ = std::make_shared<std::shared_mutex>();
    // shared_ptr for the same reason as the mutex: DeviceCopy is moved into
    // Model::copies_, and the guard + the state it protects must travel
    // together and stay addressable by every lane holding this copy.
    std::shared_ptr<std::string> applied_sig_ = std::make_shared<std::string>();
    std::shared_ptr<void> module_;
    std::size_t   bytes_ = 0;
    std::size_t   total_ = 0;
    std::uint64_t token_ = 0;
    Form          form_  = Form::Full;
};

class ModelBase {
public:
    explicit ModelBase(ContentKey key) : key_(std::move(key)) {}
    virtual ~ModelBase() = default;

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

    // ---- Device residency ----
    virtual DeviceCopy& on(Gpu&)               = 0;   // materialise if absent
    virtual void        drop_from(Gpu&)        = 0;   // free THIS card's copy only
    [[nodiscard]] virtual bool resident_on(const Gpu&) const noexcept = 0;
    [[nodiscard]] virtual std::size_t device_bytes_on(const Gpu&) const noexcept = 0;
    // Residency token of this card's copy, or 0. Callers that must route an
    // eviction through the registry (so its unload hook re-checks under the
    // registry lock) need the token rather than dropping the copy directly.
    [[nodiscard]] virtual std::uint64_t device_token_on(const Gpu&) const noexcept = 0;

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

    DeviceCopy& on(Gpu&) override {
        throw std::logic_error("host-only master has no device copy: " + key().describe());
    }
    void drop_from(Gpu&) override {}
    [[nodiscard]] bool resident_on(const Gpu&) const noexcept override { return false; }
    [[nodiscard]] std::size_t device_bytes_on(const Gpu&) const noexcept override { return 0; }
    [[nodiscard]] std::uint64_t device_token_on(const Gpu&) const noexcept override { return 0; }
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
// Only a stack CHANGE mutates, and only that takes the exclusive lock. After
// applying we DOWNGRADE to shared for the forward, which is safe because a
// shared holder blocks any later exclusive acquire: another lane wanting a
// different stack cannot start rewriting the weights until this forward ends.
//
// Bounded retry: two lanes alternating between two different stacks could
// ping-pong (each re-checking and re-applying). After kMaxFlips attempts the
// scope stops downgrading and simply holds EXCLUSIVE across the forward, which
// is the old serialising behaviour and always correct -- just slower. That is
// the floor, not the normal path.
class LoraScope {
public:
    LoraScope() = default;

    // Takes the guard and the applied-stack state as OWNING handles rather than
    // a DeviceCopy&: an eviction can replace the copy in Model::copies_ while a
    // lane still holds this scope, and a reference into the map would dangle.
    // Both handles travel with the copy and outlive it.
    LoraScope(std::shared_ptr<std::shared_mutex> mu,
              std::shared_ptr<std::string> applied,
              std::string want_sig)
        : mu_(std::move(mu)), applied_(std::move(applied)), want_(std::move(want_sig))
    {
        if (!mu_ || !applied_) return;   // component not loaded — nothing shared

        // FAST PATH: the copy already carries exactly this stack, so nothing is
        // mutated. Take SHARED and run in parallel with every other lane on the
        // same stack -- and skip the re-apply work entirely.
        {
            std::shared_lock<std::shared_mutex> sh(*mu_);
            if (*applied_ == want_) { sh_ = std::move(sh); return; }
        }
        // MUTATING PATH: this request changes the stack, so it holds EXCLUSIVE
        // for its whole forward. The factors live in the weights until they are
        // replaced, so releasing after the apply would let another lane read
        // them mid-forward.
        ex_ = std::unique_lock<std::shared_mutex>(*mu_);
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

    LoraScope(LoraScope&&) noexcept = default;
    LoraScope& operator=(LoraScope&&) noexcept = default;
    LoraScope(const LoraScope&) = delete;
    LoraScope& operator=(const LoraScope&) = delete;

private:
    std::shared_ptr<std::shared_mutex> mu_;
    std::shared_ptr<std::string>       applied_;
    std::string                        want_;
    bool                               needs_apply_ = false;
    std::shared_lock<std::shared_mutex> sh_;
    std::unique_lock<std::shared_mutex> ex_;
};

// RRDBNet, BiRefNet, SDXLUNet, LtxDiT, ...
template <class Module>
class Model : public ModelBase {
public:
    using ModelBase::ModelBase;

    // The point of the template: callers get a Module&, not a void handle.
    [[nodiscard]] Module& module_on(Gpu& g) { return on(g).template as<Module>(); }

    // The mutation guard for THIS card's copy. A caller that mutates the
    // resident weights (at-output LoRA) must hold it exclusively across the
    // whole apply/forward/clear window — see DeviceCopy::mutation_mu.
    [[nodiscard]] std::shared_ptr<std::shared_mutex> mutation_mu_on(Gpu& g) {
        return on(g).mutation_mu_ptr();
    }
    // Paired with the above — the applied at-output stack for this card's copy.
    [[nodiscard]] std::shared_ptr<std::string> applied_lora_sig_on(Gpu& g) {
        return on(g).applied_lora_sig_ptr();
    }

    [[nodiscard]] bool resident_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        auto it = copies_.find(model_card_index(g));
        return it != copies_.end() && it->second.valid();
    }

    [[nodiscard]] std::size_t device_bytes_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        auto it = copies_.find(model_card_index(g));
        return it == copies_.end() ? 0 : it->second.bytes();
    }

    [[nodiscard]] std::uint64_t device_token_on(const Gpu& g) const noexcept override {
        std::lock_guard<std::mutex> lk(copies_mu_);
        auto it = copies_.find(model_card_index(g));
        return it == copies_.end() ? 0 : it->second.token();
    }

    void drop_from(Gpu& g) override { drop_copy(model_card_index(g)); }

    // Drop by PHYSICAL cuda ordinal. The registry's unload hook runs deep inside
    // eviction and has the ordinal, not a Gpu& -- and reaching back through Gpus
    // from there would take a second lock on the hot eviction path.
    void drop_copy(int cuda_index) {
        std::lock_guard<std::mutex> lk(copies_mu_);
        copies_.erase(cuda_index);
    }

protected:
    // Subclasses implement the actual load. Called ONCE per (model, card) --
    // Model::on() holds the per-card latch across it, so N runner threads
    // racing for the same model on the same card produce one copy, not N.
    virtual DeviceCopy materialise(Gpu&) = 0;

    DeviceCopy& on(Gpu& g) override {
        const int idx = model_card_index(g);
        std::unique_lock lk(copies_mu_);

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
        if (it != copies_.end() && it->second.valid()) return it->second;

        loading_.insert(idx);
        lk.unlock();
        DeviceCopy made;
        try {
            made = materialise(g);
        } catch (...) {
            // A throwing load must not strand every waiter on this card.
            lk.lock();
            loading_.erase(idx);
            loading_cv_.notify_all();
            throw;
        }
        lk.lock();
        loading_.erase(idx);
        DeviceCopy& slot = copies_[idx];
        slot = std::move(made);
        loading_cv_.notify_all();
        return slot;
    }

    mutable std::mutex copies_mu_;
    std::unordered_map<int, DeviceCopy> copies_;
    std::unordered_set<int>             loading_;     // cards with a materialise in flight
    std::condition_variable             loading_cv_;
};

}  // namespace foxburrow
