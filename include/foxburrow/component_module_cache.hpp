#pragma once

// component_module_cache.hpp — content-addressed, PAYLOAD-keyed cache of loaded
// nn::Module components (CLIP-L / CLIP-G), mirroring VAECache for the VAE.
//
// The point vs VAECache: VAECache keys on a SOURCE POINTER (SafetensorsFile* or the
// embedded Weights bag address), so two DIFFERENT checkpoints whose CLIP is
// byte-identical (the stock SDXL text encoders) would NOT share — their Weights-bag
// pointers differ. This cache keys on the component's §7.6.2 CONTENT payload hash,
// so byte-identical CLIPs across checkpoints resolve to ONE physical GPU copy,
// reference-counted. That is exactly what makes the scheduler's cross-checkpoint
// residency credit SOUND: a credited resident component is genuinely REUSED, not
// re-allocated. CLIP forward is read-only on its weights, so concurrent forwards
// across pipelines that share one module are safe.
//
// Each load registers ONE VRAMRegistry entry per (payload, device, dtype) with the
// payload STAMPED (the scheduler reads it for the credit), measured bytes, and an
// unload hook that drops the cache entry on registry eviction — but only when no
// live holder remains (use_count recheck), exactly like VAECache. The pinned
// `src_pin` (a type-erased shared_ptr<const void>) keeps the source bytes alive while the
// module is cached: for SDXL CLIP it is the shared_ptr<const SDXLCheckpoint> whose
// Weights bag the module was loaded from (kept alive even after the dispatcher's
// Cache<SDXLCheckpoint> evicts that checkpoint); for the Z-Image / Flux2 VAEs it is
// the bundle's SafetensorsFile shared_ptr backing the streamed source. The pin is
// HELD for lifetime only — the cache NEVER dereferences it — so shared_ptr<const
// void> is sufficient and the SDXL behaviour is byte-identical to the prior
// ckpt_pin slot (shared_ptr<const SDXLCheckpoint> converts straight into it).

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/component_id.hpp"    // §7.6.2 ComponentPayloadHash
#include "foxburrow/module_bytes.hpp"    // allocated_bytes_on / resident_module_bytes
#include "foxburrow/pcie_topology.hpp"   // §7.6.3 GPU → switch resolution
#include "foxburrow/vram_registry.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>

namespace foxburrow {

struct SDXLCheckpoint;

template <typename HolderT>
class ComponentModuleCache {
public:
    struct Loaded {
        HolderT             model{nullptr};
        VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
    };

    // loader: fill a freshly-constructed holder on `device` at `dtype`. The caller
    // supplies a closure that runs load_module_from_weights() on its source bag.
    using LoadFn = std::function<void(HolderT&, torch::Device, c10::ScalarType)>;

    // Get-or-load the component whose content is `payload`, on `device` at `dtype`.
    // On a HIT the existing shared module + its registry token are returned (and
    // touched). `src_pin` (type-erased; HELD for lifetime only, never dereferenced)
    // keeps the source bytes alive while the module is resident — the SDXLCheckpoint
    // for CLIP, the bundle's SafetensorsFile for the Z-Image / Flux2 VAEs. `family` /
    // `subkind` / `label` / `evict_priority` shape the registry entry exactly as
    // ComponentManager::register_load did (`family` defaults to "sdxl" so the CLIP
    // call sites stay byte-identical).
    Loaded get(const ComponentPayloadHash& payload,
               torch::Device device,
               c10::ScalarType dtype,
               const char* subkind,
               std::string label,
               double evict_priority,
               std::shared_ptr<const void> src_pin,
               const LoadFn& loader,
               const char* family = "sdxl",
               // FLOOR for the recorded footprint, when the caller already knows the
               // true resident size (e.g. LTX computes ltx_block_resident_bytes before
               // deciding resident-vs-streaming). Both automatic measures can UNDER-count:
               // the allocator delta misses storage the loader did not allocate fresh, and
               // the module walk only sees tensors reachable via named_parameters/buffers.
               // An under-recorded entry makes the eviction planner believe the card
               // cannot be cleared, which silently wedges placement. 0 = no floor.
               std::shared_ptr<std::size_t> min_bytes = nullptr)
    {
        Key k{payload.digest.hi, payload.digest.lo, device.str(),
              static_cast<int>(dtype)};

        // Fast path: already resident.
        {
            std::shared_lock rl(mu_);
            auto it = by_key_.find(k);
            if (it != by_key_.end()) {
                if (auto* reg = vram_registry_for(device); reg && it->second.token)
                    reg->touch(it->second.token);
                return {it->second.model, it->second.token};
            }
        }

        // Per-key load lock so two concurrent same-key requests serialize on the
        // load without serialising unrelated loads.
        std::shared_ptr<std::mutex> lock_ptr;
        {
            std::unique_lock wl(mu_);
            auto& slot = load_locks_[k];
            if (!slot) slot = std::make_shared<std::mutex>();
            lock_ptr = slot;
        }
        std::lock_guard load_guard(*lock_ptr);

        // Bound load_locks_ on the throw / early-return paths. The SUCCESS path
        // erases the lock atomically inside the by_key_ publish critical section, so
        // a new entrant's fast path sees either the published entry or this lock.
        bool load_published = false;
        struct LoadLockGuard {
            ComponentModuleCache* self; const Key& key; const bool& published;
            ~LoadLockGuard() {
                // This guard exists to clean up after a FAILED load, so it runs
                // while an exception is already unwinding. Destructors are
                // implicitly noexcept, so if locking throws here (system_error)
                // the process aborts via terminate with no exception text — and
                // because it happens mid-unwind you get bare "terminate called
                // recursively". Never let it out.
                try {
                    if (published) return;
                    std::unique_lock wl(self->mu_);
                    self->load_locks_.erase(key);
                } catch (...) {}
            }
        } load_lock_guard{this, k, load_published};

        // Re-check under the load lock (another thread may have loaded already).
        {
            std::shared_lock rl(mu_);
            auto it = by_key_.find(k);
            if (it != by_key_.end()) {
                if (auto* reg = vram_registry_for(device); reg && it->second.token)
                    reg->touch(it->second.token);
                return {it->second.model, it->second.token};
            }
        }

        HolderT model = HolderT();
        // Bracket the load with the per-process allocated_bytes counter (NOT
        // cudaMemGetInfo — system-wide + races other procs). load_module_from_weights
        // allocates storage + DMAs the weights and syncs internally; floor the delta
        // with the exact module footprint so a pool with free blocks can't undercount.
        const auto t0 = std::chrono::steady_clock::now();
        const auto before = allocated_bytes_on(device);
        loader(model, device, dtype);
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            torch::cuda::synchronize(device.index());
        }
        const auto after = allocated_bytes_on(device);
        const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
        const std::size_t module_bytes = resident_module_bytes(*model, device);
        std::size_t measured           = std::max(delta_bytes, module_bytes);
        if (min_bytes && *min_bytes > measured) {
            // Caller-known footprint wins. Log it: a large gap means an automatic
            // measure is blind to part of this component, which is exactly the
            // condition that starves the eviction planner.
            spdlog::info("ComponentModuleCache: {} measured {:.1f} MiB but caller floor is "
                         "{:.1f} MiB — recording the floor (automatic measure is blind to "
                         "{:.1f} MiB of this component)",
                         subkind, measured / (1024.0 * 1024.0),
                         *min_bytes / (1024.0 * 1024.0),
                         (*min_bytes - measured) / (1024.0 * 1024.0));
            measured = *min_bytes;
        }

        // §7.6.4 bandwidth-ledger feed — the H2D load is a real upstream-PCIe sample,
        // identical to the UNet / VAE feeds. Fed under the broker lock.
        if (device.is_cuda() && measured > 0) {
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (load_ms > 0.5) {   // ignore sub-ms loads (timer noise dominates)
                const int sw = PcieTopology::instance().switch_of(device.index());
                broker_instance().add_switch_sample(
                    sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
            }
        }

        spdlog::info("ComponentModuleCache: loaded {} on {} ({:.1f} MiB) payload={}",
                     subkind, device.str(), measured / (1024.0 * 1024.0),
                     payload.digest.hex().substr(0, 12));

        VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
        if (auto* reg = vram_registry_for(device)) {
            VRAMRegistry::Entry re;
            re.family         = family;
            re.subkind        = subkind;
            re.label          = label;
            re.payload        = payload;          // §7.6.2 CRITICAL — scheduler credit key
            re.bytes          = measured;
            re.evict_priority = evict_priority;
            re.unload = [this, k, device]() -> bool {
                // Registry-driven unload/eviction. Returns true iff we physically freed.
                // If a live pipeline still holds this shared module (use_count>1) we
                // DECLINE (return false): the registry KEEPS its entry so the module
                // stays tracked + reusable, and reclaims it later once the last holder
                // releases. (Pre-fix this returned void and the registry erased its
                // entry regardless → an immortal off-ledger module — #1/#2.)
                {
                    std::unique_lock wl(mu_);
                    auto it = by_key_.find(k);
                    if (it == by_key_.end()) return false;  // not yet in by_key_ → we are inside the
                        // register_entry()→by_key_ publish window (the Entry was registered just above,
                        // the cache insert below hasn't run yet). DECLINE: if we returned true here the
                        // registry would debit our bytes + drop the token while the module is becoming
                        // resident → an off-ledger immortal module. The hook fires once per entry, so a
                        // genuine post-erase double-call can't reach here. (Matches the aux caches'
                        // decline-on-absent contract.)
                    if (it->second.model.ptr().use_count() > 1) return false;  // still shared
                    by_key_.erase(it);   // last cache ref dropped → the module frees
                }
                if (device.is_cuda()) {
                    c10::cuda::CUDAGuard g(device);
                    c10::cuda::CUDACachingAllocator::emptyCache();
                }
                return true;
            };
            token = reg->register_entry(std::move(re));
        }

        {
            std::unique_lock wl(mu_);
            Entry ent;
            ent.model   = model;
            ent.token   = token;
            ent.label   = std::move(label);
            ent.src_pin = std::move(src_pin);
            by_key_[k]  = std::move(ent);
            // Erase the load lock atomically with the publish.
            load_locks_.erase(k);
        }
        load_published = true;

        return {model, token};
    }

    // Force-drop the (payload, device, dtype) entry — routes through the registry
    // unload hook (use_count recheck), so a copy a live pipeline still holds stays
    // resident; otherwise the module frees and emptyCache returns blocks to the
    // driver. No-op if absent.
    void drop(const ComponentPayloadHash& payload, torch::Device device,
              c10::ScalarType dtype)
    {
        Key k{payload.digest.hi, payload.digest.lo, device.str(),
              static_cast<int>(dtype)};
        VRAMRegistry::Token tok = VRAMRegistry::kInvalidToken;
        bool have = false;
        {
            std::shared_lock rl(mu_);
            auto it = by_key_.find(k);
            if (it != by_key_.end()) { tok = it->second.token; have = true; }
        }
        if (!have) return;
        if (tok != VRAMRegistry::kInvalidToken) {
            if (auto* reg = vram_registry_for(device)) reg->unload(tok);
        } else {
            std::unique_lock wl(mu_);
            by_key_.erase(k);
        }
    }

private:
    struct Key {
        std::uint64_t hi, lo;        // §7.6.2 content payload digest
        std::string   device_str;
        int           dtype;
        bool operator==(const Key& o) const {
            return hi == o.hi && lo == o.lo && device_str == o.device_str
                && dtype == o.dtype;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return std::hash<std::uint64_t>{}(k.hi)
                 ^ (std::hash<std::uint64_t>{}(k.lo) << 1)
                 ^ (std::hash<std::string>{}(k.device_str) << 2)
                 ^ (std::hash<int>{}(k.dtype) << 3);
        }
    };
    struct Entry {
        HolderT             model{nullptr};
        VRAMRegistry::Token token = VRAMRegistry::kInvalidToken;
        std::string         label;
        // Type-erased source pin — SDXLCheckpoint (CLIP) or SafetensorsFile (VAE).
        // HELD for lifetime only; never dereferenced by the cache.
        std::shared_ptr<const void> src_pin;
    };

    mutable std::shared_mutex mu_;
    std::unordered_map<Key, Entry, KeyHash> by_key_;
    std::unordered_map<Key, std::shared_ptr<std::mutex>, KeyHash> load_locks_;
};

}  // namespace foxburrow
