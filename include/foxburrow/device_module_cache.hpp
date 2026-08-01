#pragma once

// device_module_cache.hpp — shared get-or-load engine for the GPU-resident AUX
// caches (TaggerCache, BgremoverCache, UpscalerCache).
//
// These three caches all repeated the SAME load/register/evict dance:
//   1. fast-path hit under a shared lock (+ registry touch);
//   2. miss → per-key single-flight load lock (so two concurrent same-key
//      requests serialize on the build without serialising unrelated keys);
//   3. re-check under the load lock;
//   4. still-miss → run the loader OUT OF LOCK, measure bytes, register ONE
//      GpuLedger entry with an unload hook, then publish into by_key_ +
//      erase the load lock atomically.
//
// The subtle part is the unload hook's two DECLINE rules, lifted VERBATIM from
// ComponentModuleCache (include/foxburrow/component_module_cache.hpp — the
// CANONICAL reference). Getting them wrong leaks an off-ledger immortal module
// OR frees one out from under a live holder, so the contract lives here ONCE and
// every caller inherits it:
//
//   • register-before-publish DECLINE: the registry's unload hook can fire in
//     the window between register_entry() (which the loader calls) and the
//     by_key_ publish below. The entry is genuinely becoming resident, so if we
//     returned true the registry would debit our bytes + drop the token while
//     the module is still loading → an off-ledger immortal module. If the key is
//     ABSENT from by_key_ we are inside that window → DECLINE (false); the
//     registry keeps the entry tracked and reclaims it on a later pass.
//
//   • use_count>1 DECLINE: a live caller may still hold the returned value (the
//     cache holds a shared_ptr<Value>; a HIT hands callers a COPY of that
//     shared_ptr). If use_count>1 the module is still in use → DECLINE; the
//     registry keeps the entry and reclaims it once the last holder releases.
//     For caches whose callers take a value-COPY out of the shared_ptr (so they
//     don't retain the shared_ptr) use_count stays 1 and eviction proceeds —
//     byte-identical to the pre-template aux behaviour.
//
// GpuLedger remains the SOLE evictor: this template never decides what to
// drop, it only owns the register/publish/decline bookkeeping. The retained
// per-device tagger MemPool and the upscaler graceful-fallback resolve() stay in
// their own caches — they are orthogonal to this bookkeeping.

#include "foxburrow/module_bytes.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/vram_ledger.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

template <class Key, class Value, class KeyHash = std::hash<Key>>
class DeviceModuleCache {
public:
    using ValuePtr = std::shared_ptr<Value>;

    // OPTIONAL "still in use" override for the unload hook. Default (null) →
    // the hook declines when the cache's outer shared_ptr<Value> has
    // use_count()>1, which is correct for caches whose callers take a COPY of
    // the shared_ptr (taggers) or a value-copy out of it (bgremover/upscaler:
    // use_count stays 1, eviction proceeds). VAECache callers instead retain
    // only the INNER torch module (AutoencoderKL, internally refcounted) out of
    // the cached Value, so the outer shared_ptr is always unique — that path
    // supplies an in_use predicate that consults the inner module's refcount so
    // an in-flight decode is never evicted. Byte-identical to the pre-template
    // VAECache `model.ptr().use_count() > 1` keep.
    using InUseFn = std::function<bool(const Value&)>;

    // The caller fills the registry Entry's identity/accounting fields (family,
    // subkind, label, pinned, evict_priority). bytes + the unload hook are filled
    // in by get() — the caller must NOT set them.
    using RegisterMeta = std::function<ledger::Entry()>;

    // Build the Value on `device`. Throwing is safe: the load lock is released
    // and no half-entry is published. `footprint` is the caller's exact resident
    // weight floor for the just-built value (it knows the module type); get()
    // floors the measured allocator delta with it.
    using LoadFn = std::function<ValuePtr(torch::Device device, std::size_t& footprint)>;

    // The ledger for `device`, or null when there is none (CPU device, or a card
    // with no ledger configured). Exactly the answer vram_registry_for() gave,
    // reached through the card instead -- taggers are the ONE sanctioned
    // exception to the port, but their registry ACCESS still has to funnel
    // through Gpu or vram_registry.hpp can never be deleted.
    static Gpu* ledger_card(torch::Device device) {
        if (!device.is_cuda()) return nullptr;
        Gpu& g = Gpus::instance().card(device.index());
        return g.has_ledger() ? &g : nullptr;
    }

    // Get-or-load the value for `key` on `device`. On a HIT the cached shared_ptr
    // is returned (registry touched). On a MISS the loader runs once (single-
    // flight per key) and the result is registered + published.
    ValuePtr get(const Key& key, torch::Device device,
                 const RegisterMeta& meta, const LoadFn& load,
                 const InUseFn& in_use = nullptr)
    {
        // Fast path: already resident.
        {
            std::shared_lock rl(mu_);
            auto it = by_key_.find(key);
            if (it != by_key_.end()) {
                if (auto* g = ledger_card(device); g && it->second.token)
                    g->touch_model(it->second.token);
                return it->second.value;
            }
        }

        // Per-key load lock so two concurrent same-key requests serialize on the
        // load without serialising unrelated loads.
        std::shared_ptr<std::mutex> lock_ptr;
        {
            std::unique_lock wl(mu_);
            auto& slot = load_locks_[key];
            if (!slot) slot = std::make_shared<std::mutex>();
            lock_ptr = slot;
        }
        std::lock_guard load_guard(*lock_ptr);

        // Bound load_locks_ on the throw / early-return paths. The SUCCESS path
        // erases the lock atomically inside the by_key_ publish critical section,
        // so a new entrant's fast path sees either the published entry or this
        // lock.
        bool load_published = false;
        struct LoadLockGuard {
            DeviceModuleCache* self; const Key& key; const bool& published;
            const std::shared_ptr<std::mutex>& mine;
            ~LoadLockGuard() {
                // Runs during unwinding of a FAILED load — see the identical guard
                // in component_module_cache.hpp. A throw out of a destructor is an
                // unconditional terminate with no exception message.
                try {
                    if (published) return;
                    std::unique_lock wl(self->mu_);
                    // Erase ONLY IF the slot still holds THIS thread's mutex.
                    //
                    // An unconditional erase(key) removed a lock other threads
                    // were still parked on: T1 fails and erases the slot while T2
                    // is blocked on L1; T3 then finds no slot, creates L2, and
                    // loads the same key CONCURRENTLY with T2. Both register a
                    // ledger Entry, and the publish is an unconditional
                    // `by_key_[key] = ...` that drops the displaced Entry's token
                    // without forget()/unload() — permanent phantom residency,
                    // and the orphan's hook then matches the SURVIVING row and can
                    // erase that instead.
                    //
                    // The destructor runs while this thread still holds *mine
                    // (load_guard is declared before this guard, so it is
                    // destroyed after), which is what makes the identity test the
                    // right one: a slot holding our mutex has no other owner that
                    // matters.
                    auto it = self->load_locks_.find(key);
                    if (it != self->load_locks_.end() && it->second == mine)
                        self->load_locks_.erase(it);
                } catch (...) {}
            }
        } load_lock_guard{this, key, load_published, lock_ptr};

        // Re-check under the load lock (another thread may have loaded already).
        {
            std::shared_lock rl(mu_);
            auto it = by_key_.find(key);
            if (it != by_key_.end()) {
                if (auto* g = ledger_card(device); g && it->second.token)
                    g->touch_model(it->second.token);
                return it->second.value;
            }
        }

        // Run the loader OUT OF LOCK. Bracket it with the per-process
        // allocated_bytes counter (NOT cudaMemGetInfo — system-wide + races other
        // procs); floor the delta with the caller-provided footprint so a pool
        // with free blocks can't undercount.
        std::size_t footprint = 0;
        const auto before = allocated_bytes_on(device);
        // Under the disk-loader gate, like every other cold-load path. This is
        // the tagger's route; it was reading unbounded because the gate's
        // original acquire site (FileCache::get) was deleted along with
        // FileCache. Held across the loader only — the GPU phase below is not
        // disk work.
        ValuePtr value;
        {
            auto gate_token = model_loader_gate().acquire();
            value = load(device, footprint);
        }
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            torch::cuda::synchronize(device.index());
        }
        const auto after = allocated_bytes_on(device);
        const std::size_t delta_bytes = (after > before) ? (after - before) : 0;
        const std::size_t measured    = std::max(delta_bytes, footprint);

        ledger::Token token = ledger::kInvalidToken;
        if (auto* g = ledger_card(device)) {
            ledger::Entry re = meta();
            re.bytes  = measured;
            re.unload = [this, key, device, in_use]() -> bool {
                // Registry-driven unload/eviction. Returns true iff we physically
                // freed. Mirrors ComponentModuleCache::get's hook precisely.
                {
                    std::unique_lock wl(mu_);
                    auto it = by_key_.find(key);
                    if (it == by_key_.end()) return false;  // register-before-publish
                        // DECLINE: not yet in by_key_ → we are inside the
                        // register_entry()→by_key_ publish window (the Entry was
                        // registered just above, the cache insert below hasn't run
                        // yet). If we returned true the registry would debit our
                        // bytes + drop the token while the module is becoming
                        // resident → an off-ledger immortal module. The hook fires
                        // once per entry, so a genuine post-erase double-call can't
                        // reach here.
                    // still-shared DECLINE: default consults the cache's outer
                    // shared_ptr<Value> (use_count>1 ⇒ a live holder kept the
                    // returned shared_ptr); when an in_use predicate is supplied
                    // it consults the holder semantics that caller actually uses
                    // (e.g. VAE's inner torch-module refcount) so an in-flight
                    // op held only through the inner module is not evicted.
                    if (in_use ? in_use(*it->second.value)
                               : (it->second.value.use_count() > 1))
                        return false;  // still in use — keep
                    by_key_.erase(it);   // last cache ref dropped → the module frees
                }
                if (device.is_cuda()) {
                    c10::cuda::CUDAGuard g(device);
                    c10::cuda::CUDACachingAllocator::emptyCache();
                }
                return true;
            };
            token = g->register_model(std::move(re));
        }

        ledger::Token displaced = ledger::kInvalidToken;
        {
            std::unique_lock wl(mu_);
            // A row already here means a concurrent load for this key won the
            // publish race. Overwriting it silently dropped that Entry's token —
            // the ledger kept charging for a module nobody could ever unload.
            // Capture it and route it through the ledger below instead.
            if (auto prev = by_key_.find(key); prev != by_key_.end())
                displaced = prev->second.token;
            Entry ent;
            ent.value  = value;
            ent.token  = token;
            ent.device = device;
            by_key_[key] = std::move(ent);
            // Erase the load lock atomically with the publish. Unconditional here
            // (unlike the failure guard): we are the thread that published, so any
            // waiter re-checking under the lock now finds the entry.
            load_locks_.erase(key);
        }
        load_published = true;
        if (displaced != ledger::kInvalidToken && displaced != token) {
            if (auto* g = ledger_card(device)) g->unload_model(displaced);
        }

        return value;
    }

    // Force-drop the (key) entry — routes through the registry unload hook
    // (register-before-publish + use_count recheck), so a copy a live holder
    // still keeps stays resident; otherwise the module frees and emptyCache
    // returns blocks to the driver. No-op if absent.
    void drop(const Key& key, torch::Device device) {
        ledger::Token tok = ledger::kInvalidToken;
        bool have = false;
        {
            std::shared_lock rl(mu_);
            auto it = by_key_.find(key);
            if (it != by_key_.end()) { tok = it->second.token; have = true; }
        }
        if (!have) return;
        if (tok != ledger::kInvalidToken) {
            if (auto* g = ledger_card(device)) g->unload_model(tok);
        } else {
            std::unique_lock wl(mu_);
            by_key_.erase(key);
        }
    }

    // True iff a published entry exists for `key`.
    bool has(const Key& key) const {
        std::shared_lock rl(mu_);
        return by_key_.find(key) != by_key_.end();
    }

    // The registry token for `key`, or kInvalidToken if absent.
    ledger::Token token_of(const Key& key) const {
        std::shared_lock rl(mu_);
        auto it = by_key_.find(key);
        return it != by_key_.end() ? it->second.token : ledger::kInvalidToken;
    }

    // ---- Predicate scans for multi-key match (VAE across-dtype) --------------
    //
    // VAECache keys on (identity, qualifier, device, dtype) but its has_entry()/
    // drop() match (identity, qualifier, device) across ALL dtype variants, so
    // they cannot use the exact-key has()/drop() above. These let the caller
    // express the partial-key match as a predicate over the struct Key while the
    // template keeps sole ownership of by_key_.

    // True iff any published entry's key satisfies `pred`.
    template <class KeyPred>
    bool has_matching(KeyPred&& pred) const {
        std::shared_lock rl(mu_);
        for (const auto& [k, ent] : by_key_) {
            if (pred(k)) return true;
        }
        return false;
    }

    // Collect the registry tokens of every entry whose key satisfies `pred`, and
    // (separately) every matching key that has NO token. The caller routes the
    // tokens through reg->unload (which fires each entry's unload hook — the
    // register-before-publish + in-use recheck happen there, under mu_), and
    // erases the tokenless keys directly via erase_keys(). Mirrors the
    // pre-template VAECache::drop two-list collect.
    template <class KeyPred>
    void collect_matching(KeyPred&& pred,
                          std::vector<ledger::Token>& tokens,
                          std::vector<Key>& tokenless) const {
        std::shared_lock rl(mu_);
        for (const auto& [k, ent] : by_key_) {
            if (!pred(k)) continue;
            if (ent.token != ledger::kInvalidToken) tokens.push_back(ent.token);
            else tokenless.push_back(k);
        }
    }

    // Direct erase of the given keys (the registry-less tokenless path).
    void erase_keys(const std::vector<Key>& keys) {
        std::unique_lock wl(mu_);
        for (const auto& k : keys) by_key_.erase(k);
    }

    // ---- Residency accounting helper ----------------------------------------
    //
    // The template owns by_key_, so a cache's bytes_on_device goes through this
    // instead of reaching into the map directly. `bytes_of` lets a caller
    // compute a per-entry size from its Value (param bytes for taggers, recorded
    // bytes for bgremovers, module bytes for upscalers).

    // Sum of bytes_of(value) over entries whose key matches `on_device(key)`.
    template <class BytesOf, class OnDevice>
    std::size_t bytes_on_device(torch::Device device, BytesOf&& bytes_of,
                                OnDevice&& on_device) const
    {
        std::shared_lock rl(mu_);
        std::size_t total = 0;
        for (const auto& [k, ent] : by_key_) {
            if (!on_device(k, device)) continue;
            if (ent.value) total += bytes_of(*ent.value, device);
        }
        return total;
    }

private:
    struct Entry {
        ValuePtr            value;
        ledger::Token token = ledger::kInvalidToken;
        torch::Device       device{torch::kCPU};
    };

    mutable std::shared_mutex mu_;
    std::unordered_map<Key, Entry, KeyHash> by_key_;
    std::unordered_map<Key, std::shared_ptr<std::mutex>, KeyHash> load_locks_;
};

}  // namespace foxburrow
