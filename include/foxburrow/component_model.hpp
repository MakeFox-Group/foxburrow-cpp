#pragma once

// Content-addressed shared components as Model<Module> masters.
//
// Drop-in replacement for ComponentModuleCache<HolderT>: same get()/drop()
// signatures, same measurement bracket, same registry entry, same
// inner-refcount DECLINE contract. The difference is that the master is a
// Model<Module> whose per-card DeviceCopy the residency ledger owns directly,
// instead of a second store that can disagree with it.
//
// LIFETIME CONTRACT, and it is not the same as the cache this replaces.
// ComponentModuleCache invoked the loader synchronously inside get() and threw
// it away; a master STORES the loader and re-invokes it on every
// re-materialise after an eviction. So every capture must be BY VALUE and must
// own what it names -- a [&] or a raw pointer to caller state dangles on the
// second load, not the first, which no cold-load test can see. (That is
// exactly the bug the SDXL VAE port shipped; see 4ef8dd1.) All 17 existing
// call sites were audited and already capture owning shared_ptrs by value.

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include "foxburrow/broker.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/vram_ledger.hpp"

namespace foxburrow {

template <typename HolderT>
class ComponentModel final : public Model<HolderT> {
public:
    using LoadFn = std::function<void(HolderT&, torch::Device, c10::ScalarType)>;

    ComponentModel(ContentKey key, ComponentPayloadHash payload, std::string label,
                   std::string family, std::string subkind, c10::ScalarType dtype,
                   double evict_priority, std::shared_ptr<const void> src_pin,
                   LoadFn loader, std::shared_ptr<std::size_t> min_bytes)
        : Model<HolderT>(std::move(key)), payload_(payload), label_(std::move(label)),
          family_(std::move(family)), subkind_(std::move(subkind)), dtype_(dtype),
          evict_priority_(evict_priority), src_pin_(std::move(src_pin)),
          loader_(std::move(loader)), min_bytes_(std::move(min_bytes)) {}

    // Materialised straight onto the device; src_pin_ keeps the upstream source
    // alive but is not a host copy this pool budgets.
    std::size_t host_bytes() const noexcept override { return 0; }

    const std::string& label() const noexcept { return label_; }

protected:
    DeviceCopy materialise(Gpu& g) override {
        const torch::Device device = g.device();

        auto model = std::make_shared<HolderT>();
        // Bracket the load with the per-process allocated_bytes counter (NOT
        // cudaMemGetInfo -- system-wide + races other procs). The loader
        // allocates storage + DMAs the weights and syncs internally; floor the
        // delta with the exact module footprint so a pool with free blocks
        // can't undercount.
        // Snapshot the loader + floor for THIS materialise — a concurrent get()
        // for the same key may be installing a newer pair (see refresh_loader).
        const LoadParams lp = load_params_();
        const auto& loader    = lp.loader;
        const auto& min_bytes = lp.min_bytes;
        // Bind the source to THIS card's copy before the load, so it cannot be
        // released between here and publication.
        retain_pin_for_(g.cuda_index(), lp.pin);
        const auto t0 = std::chrono::steady_clock::now();
        const auto before = allocated_bytes_on(device);
        // DISK-LOADER GATE. `loader` is the multi-GiB read off the mmap, and this
        // is the path EVERY non-SDXL family materialises through — Z-Image,
        // Flux2, Anima, Wan, LTX, the VAEs. The gate originally wrapped
        // FileCache::get, which served exactly those; FileCache was deleted and
        // the permit went with it, leaving `max_parallel_loads` governing only
        // the SDXL checkpoint pool and the VLM while the header still advertised
        // whole-daemon coverage. Model::on()'s latch does not substitute: it
        // serialises the same model on the same CARD, so four cards cold-loading
        // one DiT issued four unbounded concurrent reads.
        //
        // Held across the loader only. The GPU phase below (sync, accounting,
        // registration) is not disk work, and holding a permit through it would
        // shrink effective read concurrency for no benefit.
        {
            auto gate_token = model_loader_gate().acquire();
            loader(*model, device, dtype_);
        }
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard guard(device);
            torch::cuda::synchronize(device.index());
        }
        const auto after = allocated_bytes_on(device);
        const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
        const std::size_t module_bytes = resident_module_bytes(**model, device);
        std::size_t measured           = std::max(delta_bytes, module_bytes);
        if (min_bytes && *min_bytes > measured) {
            // Caller-known footprint wins. Log it: a large gap means an
            // automatic measure is blind to part of this component, which is
            // exactly the condition that starves the eviction planner.
            spdlog::info("component-model: {} measured {:.1f} MiB but caller floor is "
                         "{:.1f} MiB — recording the floor (automatic measure is blind to "
                         "{:.1f} MiB of this component)",
                         subkind_, measured / (1024.0 * 1024.0),
                         *min_bytes / (1024.0 * 1024.0),
                         (*min_bytes - measured) / (1024.0 * 1024.0));
            measured = *min_bytes;
        }

        // §7.6.4 bandwidth-ledger feed — the H2D load is a real upstream-PCIe
        // sample, identical to the UNet / VAE feeds. Fed under the broker lock.
        if (device.is_cuda() && measured > 0) {
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (load_ms > 0.5) {   // ignore sub-ms loads (timer noise dominates)
                const int sw = PcieTopology::instance().switch_of(device.index());
                broker_instance().add_switch_sample(
                    sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
            }
        }

        spdlog::info("component-model: loaded {} on {} ({:.1f} MiB) payload={}",
                     subkind_, device.str(), measured / (1024.0 * 1024.0),
                     payload_.digest.hex().substr(0, 12));

        DeviceCopy copy(model, measured);
        if (g.has_ledger()) {
            ledger::Entry re;
            re.family         = family_;
            re.subkind        = subkind_;
            re.label          = label_;
            re.payload        = payload_;   // §7.6.2 CRITICAL — scheduler credit key.
                                            // Deliberately the RAW payload, not the
                                            // dtype-qualified ContentKey hash.
            re.bytes          = measured;
            re.evict_priority = evict_priority_;
            // DECLINE on the INNER module's refcount, exactly as
            // ComponentModuleCache did: callers adopt the holder out of the
            // copy, so the outer shared_ptr stays unique and a wrapper-level
            // test would free a module still in use mid-forward.
            std::weak_ptr<HolderT> weak = model;
            re.unload = [weak, this, idx = g.cuda_index()]() -> bool {
                auto sp = weak.lock();
                if (!sp) return true;
                if ((*sp).ptr().use_count() > 1) return false;   // still adopted
                // Propagate the real outcome — `false` means the copy is not
                // published yet (materialise registers before on() publishes), so
                // the ledger declines and retries instead of erasing an Entry
                // whose token is about to be stamped onto an unreclaimable copy.
                return this->drop_copy(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        return copy;
    }

public:
    // Adopt a LATER caller's loader + footprint floor.
    //
    // A master is never erased, so without this the FIRST get() for a key
    // governs re-materialisation for the life of the process — and these
    // closures capture PER-JOB state. LTX is the sharp case: its loader captures
    // that job's activation reserve and decides resident-vs-streaming from it, so
    // after one small clip every later cold reload made that decision against the
    // small clip's number, re-opening the OOM the reserve exists to prevent. Its
    // `resident_floor` cell is only ever written on the resident branch, so a
    // streaming reload also kept the earlier resident run's ~9.8 GiB as the
    // ledger floor — which evictable_bytes_on sums into the can-host view,
    // advertising headroom the card does not have.
    //
    // THE SOURCE PIN MOVES WITH THE LOADER. Replacing loader_ destroys the
    // previous std::function and with it every shared_ptr it captured —
    // including the SafetensorsFile the streaming families keep only as a RAW
    // pointer minted inside the loader (zimage/flux2/ltx do
    // `ssrc.file = src.get()`). Refreshing the loader alone therefore freed the
    // mmap that an already-resident copy was still streaming blocks from: the
    // dispatcher re-opens every bundle file on every submission, so the previous
    // file's last non-loader reference is dropped each job, and content_tag
    // (size+mtime) hashes each fresh object to the same store key.
    //
    // The ctor's src_pin_ protects only the FIRST loader's file, which is why
    // this went unnoticed — the hazard needs a re-materialise after an eviction
    // followed by another get() for the same key.
    void refresh_loader(const LoadFn& loader,
                        std::shared_ptr<std::size_t> min_bytes,
                        std::shared_ptr<const void>  src_pin) {
        std::lock_guard<std::mutex> lk(load_mu_);
        loader_      = loader;
        min_bytes_   = std::move(min_bytes);
        pending_pin_ = std::move(src_pin);
    }

    // Called by Model<> when a card's copy is actually erased — release the
    // source that copy was streaming from. Keyed per card because two cards can
    // hold copies built by DIFFERENT loaders, so a single "live pin" slot would
    // free one card's file while the other still reads it.
    void on_copy_dropped(int cuda_index) override {
        std::lock_guard<std::mutex> lk(load_mu_);
        live_pins_.erase(cuda_index);
    }

private:
    struct LoadParams {
        LoadFn                       loader;
        std::shared_ptr<std::size_t> min_bytes;
        std::shared_ptr<const void>  pin;
    };
    // Snapshot under load_mu_ — materialise() runs outside the store's map lock,
    // so a concurrent get() may be refreshing these while we read them. The pin
    // travels in the snapshot so the loader we are about to run cannot have its
    // source freed out from under it mid-load.
    LoadParams load_params_() const {
        std::lock_guard<std::mutex> lk(load_mu_);
        return {loader_, min_bytes_, pending_pin_ ? pending_pin_ : src_pin_};
    }
    // Bind the pin that produced this card's copy to that copy's lifetime.
    void retain_pin_for_(int cuda_index, std::shared_ptr<const void> pin) {
        std::lock_guard<std::mutex> lk(load_mu_);
        live_pins_[cuda_index] = std::move(pin);
    }

    ComponentPayloadHash         payload_;
    std::string                  label_;
    std::string                  family_;
    std::string                  subkind_;
    c10::ScalarType              dtype_;
    double                       evict_priority_;
    std::shared_ptr<const void>  src_pin_;      // the FIRST loader's source
    mutable std::mutex           load_mu_;
    LoadFn                       loader_;
    std::shared_ptr<std::size_t> min_bytes_;
    std::shared_ptr<const void>  pending_pin_;  // source for the NEXT materialise
    // Source held per resident copy, released by on_copy_dropped. Bounded by the
    // number of cards, not by uptime — which matters because the dispatcher
    // mints a fresh SafetensorsFile per submission, so retaining every pin ever
    // seen would be an unbounded pile of mmaps.
    std::unordered_map<int, std::shared_ptr<const void>> live_pins_;
};

// One store per component slot, keyed by content. Mirrors
// ComponentModuleCache's surface so the call sites are a rename.
template <typename HolderT>
class ComponentStore {
public:
    using LoadFn = typename ComponentModel<HolderT>::LoadFn;

    struct Loaded {
        HolderT             model{nullptr};
        ledger::Token token = ledger::kInvalidToken;
        // The SHARED copy's mutation guard and applied-stack signature.
        //
        // These copies are keyed by physical cuda ordinal, never by lane — and
        // ContentKey compares the payload hash only, so two checkpoints shipping
        // the same encoder file resolve to ONE copy. Any family applying
        // at-output LoRA factors to it is mutating state every other lane on
        // that card is reading, which under parallel_stages > 1 is a data race
        // on the module's own std::vector of factors, not merely wrong
        // conditioning. SDXL has had this guard since the copies became shared;
        // the store never handed it to anyone else, so Anima/Z-Image/Flux2 could
        // not take one even in principle. Build a LoraScope from these.
        std::shared_ptr<std::shared_mutex> mu;
        std::shared_ptr<std::string>       sig;
    };

    Loaded get(const ComponentPayloadHash& payload,
               torch::Device device,
               c10::ScalarType dtype,
               const char* subkind,
               std::string label,
               double evict_priority,
               std::shared_ptr<const void> src_pin,
               const LoadFn& loader,
               const char* family = "sdxl",
               std::shared_ptr<std::size_t> min_bytes = nullptr)
    {
        const ContentKey key = key_for(payload, dtype, subkind, family, label, src_pin.get());

        std::shared_ptr<ComponentModel<HolderT>> master;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = models_.find(key);
            if (it != models_.end()) {
                master = it->second;
                // ADOPT THIS CALLER'S loader + floor. Masters are never erased,
                // so without this the first get() for a key governs every later
                // re-materialise — and these closures carry PER-JOB state (see
                // refresh_loader).
                master->refresh_loader(loader, std::move(min_bytes), src_pin);
            } else {
                master = std::make_shared<ComponentModel<HolderT>>(
                    key, payload, std::move(label), family, subkind, dtype,
                    evict_priority, std::move(src_pin), loader, std::move(min_bytes));
                models_.emplace(key, master);
            }
        }

        Gpu& card = Gpus::instance().card(device.index());
        // OWNING copy. This used to hold `HolderT& m = master->module_on(card)`
        // across device_token_on() and touch_model() -- two more lock
        // acquisitions -- while a concurrent eviction could erase the very map
        // node `m` points into. copy_on() takes the handle under the master's own
        // lock, so the module stays alive for the rest of this function and the
        // unload hook's use_count() test sees a real holder instead of deciding
        // nobody has adopted it yet.
        const DeviceCopy copy = master->copy_on(card);
        const auto token = copy.token();
        if (token) card.touch_model(token);
        return {copy.template as<HolderT>(), token,
                copy.mutation_mu_ptr(), copy.applied_lora_sig_ptr()};
    }

    // The device copy already resident for `payload` on `device`, or an INVALID
    // DeviceCopy if there is none. Never materialises.
    //
    // A pipeline's own handle is NOT a reliable answer to "is this warm": the
    // store keeps the DeviceCopy alive independently, so a pipeline that dropped
    // its handle (LTX's load_tae unconditionally unload_dit()s) still has a warm
    // copy on the card. Reading the local handle instead reported cold on every
    // warm job, which is exactly what made LTX's sticky-residency reserve dead.
    [[nodiscard]] DeviceCopy resident_copy(const ComponentPayloadHash& payload,
                                           torch::Device device,
                                           c10::ScalarType dtype) const
    {
        std::shared_ptr<ComponentModel<HolderT>> master;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& [k, m] : models_) {
                if (k.hash == key_hash(payload, dtype)) { master = m; break; }
            }
        }
        if (!master) return {};
        return master->try_copy_on(Gpus::instance().card(device.index()));
    }

    void drop(const ComponentPayloadHash& payload, torch::Device device,
              c10::ScalarType dtype)
    {
        // Route through the registry's unload hook so the inner-refcount
        // recheck happens under its lock -- a copy another pipeline still
        // holds stays resident and the drop is DECLINED.
        std::shared_ptr<ComponentModel<HolderT>> master;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& [k, m] : models_) {
                if (k.hash == key_hash(payload, dtype)) { master = m; break; }
            }
        }
        if (!master) return;
        Gpu& card = Gpus::instance().card(device.index());
        if (const auto token = master->device_token_on(card)) card.unload_model(token);
    }

private:
    static ComponentPayloadHash key_hash(const ComponentPayloadHash& payload,
                                         c10::ScalarType dtype)
    {
        return payload_hash_of(payload.digest.hex() + ":" +
                               std::to_string(static_cast<int>(dtype)));
    }

    static ContentKey key_for(const ComponentPayloadHash& payload, c10::ScalarType dtype,
                              const char* subkind, const char* family,
                              const std::string& label, const void* src)
    {
        ComponentPayloadHash base = payload;
        if (!base.valid()) {
            // No content handle -- fall back to the source pointer so distinct
            // sources still get distinct masters rather than colliding into one.
            base = payload_hash_of(std::to_string(reinterpret_cast<std::uintptr_t>(src)) +
                                   ":" + subkind);
        }
        ContentKey k;
        k.ref  = ModelRef{family_from_string(family), ModelSubkind::Unknown, label};
        k.hash = key_hash(base, dtype);
        return k;
    }

    // mutable: resident_copy() is a const query that still has to take it.
    mutable std::mutex mu_;
    std::unordered_map<ContentKey, std::shared_ptr<ComponentModel<HolderT>>,
                       ContentKeyHash> models_;
};

}  // namespace foxburrow
