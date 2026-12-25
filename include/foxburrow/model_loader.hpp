#pragma once

// THE LOADER (plan 9.1): the one Model<Module>::materialise and the door every caller loads through.
//
// A kind is a LoadSpec (what it is) and a LoadRecipe (the steps in which it differs: its structure, how its
// master reaches the device, a per-card finish); model_base.hpp declares both. Every device load of every
// kind runs the steps below, in this order, so none can forget the writer fence, the weight, the tenant, the
// lifetime or the billing (three of the ten loaders this replaced had).
//
// Any translation unit that makes or loads a Model<X> includes this header: the definition of materialise
// lives here, beside the device layer it needs, and model_base.hpp stays free of it.

#include "foxburrow/broker.hpp"            // the bandwidth sample
#include "foxburrow/cuda_arena.hpp"        // LifetimeScope / WeightTenantScope
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"       // masters live in ModelPool
#include "foxburrow/model_registry.hpp"    // ModelEntry: a unit kind's file
#include "foxburrow/module_load.hpp"       // restore_module_into_slot: a load's one weight slot (E29)
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/pinned_staging.hpp"    // the load's own copies (E53)
#include "foxburrow/plan_offsets.hpp"     // StageAllocationScope: a load is off the program
#include "foxburrow/residency.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/stage_bus.hpp"         // ComponentLoadScope

#include <exception>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <any>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace foxburrow {

namespace loader_detail {

// A torch ModuleHolder (the families' module types) reaches its nn::Module through **holder.
template <class Module>
concept TorchHolder = requires(Module& m) { { *m } -> std::convertible_to<torch::nn::Module&>; };

template <class Module>
std::shared_ptr<Module> empty_module() {
    if constexpr (std::is_constructible_v<Module, std::nullptr_t>) return std::make_shared<Module>(nullptr);
    else if constexpr (std::is_default_constructible_v<Module>) return std::make_shared<Module>();
    else return nullptr;   // (a structure only the recipe's make produces)
}

// This lane's copies must have landed before the module is used; a peer lane's work is none of its business
// (a device-wide sync made every load on a busy card wait out the card: the LTX VAE's "1384.9 MiB H2D in
// 4244 ms" against 603 ms on a quiet card).
inline void sync_current_stream(torch::Device device) {
    if (!device.is_cuda()) return;
    c10::cuda::CUDAGuard guard(device);
    at::cuda::getCurrentCUDAStream(device.index()).synchronize();
}

inline double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace loader_detail

template <class Module>
DeviceCopy Model<Module>::materialise(Gpu& g) {
    using clock = std::chrono::steady_clock;
    fb::AllocOwnerScope _own(this->alloc_owner_ref());
    torch::NoGradGuard no_grad;
    const torch::Device device = g.device();
    const LoadRecipe<Module> recipe = recipe_snapshot_();

    // 1. A card that cannot run the kind refuses before anything is allocated.
    if (recipe.admit) recipe.admit(g);

    // 2. Lifetime and tenant, for every kind, at one place. Without the lifetime a load inherits the stage's
    // Transient (12 GiB of H3 DiT served out of a 384 MiB lane band, then OOM); without the tenant the bytes
    // are anonymous while residency files them by tenant ("unpin found NO slot"). The tenant carries the
    // payload, the only form that cannot collide (two dtypes, or a streamed and a resident form, of one label
    // are different payloads), and the lane for a private copy.
    const auto names = residency_strings(spec_.subkind);
    const std::string row_subkind = spec_.variant.empty() ? std::string(names.subkind) : spec_.variant;
    const int copy_lane = materialising_copy_lane_;
    const std::string tenant = component_tenant(spec_.label, row_subkind) + ":payload=" + key().hash.digest.hex()
        + (copy_lane < 0 ? std::string{} : ":lane=" + std::to_string(copy_lane));
    fb::LifetimeScope _weights(fb::Lifetime::Weights);
    fb::WeightTenantScope _tenant(tenant);

    // 3. Billed as the load it is, named by the component itself (never the stage's model override).
    ComponentLoadScope _load(spec_.load_stage, spec_.load_name.empty() ? spec_.label : spec_.load_name);
    // (a load inside a stage is outside the stage's traced program: its plan declares it (resident weights, the
    //  transient load), never as program sites -- so its temporaries are counted off_program, the cursor untouched;
    //  9.6 (c10'): the SDXL resident finish's channels-last pack, one conv-weight-sized temporary at a time, read as
    //  denoise_base's 56.2 MiB run-only residual)
    const plan::StageAllocationScope _off_program(plan::StageAllocation::OffProgram);
    const auto before = allocated_bytes_on(device);
    const auto t0 = clock::now();
    const auto copies_before = PinnedStagingRing::thread_copies();   // (E53: this load's share, said below)

    // 4. A master built from the source file on first device use, exactly once across every card.
    if (recipe.host && !master()) {
        const std::shared_ptr<const Weights> no_master;   // (a named null: LoadContext holds a reference)
        const LoadContext build_ctx{g, device, spec_.dtype, tenant, copy_lane, no_master};
        const auto installed = install_master_once([&] { return recipe.host(build_ctx); });
        spdlog::info("loader: {} '{}' host master built from source: {:.0f} MiB (later loads read RAM)",
                     row_subkind, spec_.label, installed->bytes() / (1024.0 * 1024.0));
    }
    // ONE refcounted handle for the whole load: a recipe may keep it (a streamed source) for the copy's life.
    const std::shared_ptr<const Weights> master_pin = master();
    const LoadContext ctx{g, device, spec_.dtype, tenant, copy_lane, master_pin};

    // 5. The module: built and poured from the master, or loaded cold. A load that throws before its residency row
    // exists releases the weight slots it committed (E29 audit F1: an occupied, named, never-pinned slot with no
    // row is reaped by nothing, and the tenant's every reload is refused it): exactly those slots, by base and
    // generation (never "the tenant's" -- a live copy's slot of the same tenant stays), after the module's
    // tensors are gone (declared before the module, it is destroyed after it).
    struct SlotRollback {
        torch::Device device;
        const std::string& tenant;
        std::size_t mark;
        int unwinding;
        bool armed = true;
        ~SlotRollback() {
            try {
                const auto committed = fb::Arena::fill_record_since(mark);
                fb::Arena::fill_record_truncate(mark);
                if (!armed || std::uncaught_exceptions() <= unwinding || committed.empty() || !device.is_cuda()) return;
                auto* arena = fb::FbCudaAllocator::instance().arena(device.index());
                // (the load's copies into the slot finish before it is anyone's again; a sync that throws -- a
                //  stream's sticky error re-reported -- is said and never stops the releases: the bookkeeping rolls
                //  back regardless. It waits as the success path's sync does: a hung device hangs both.)
                try {
                    loader_detail::sync_current_stream(device);
                } catch (const std::exception& e) {
                    spdlog::error("[weight-fill] dev={} '{}' failed load: its stream's sync threw ({}); releasing "
                                  "its slots regardless", device.index(), tenant, e.what());
                } catch (...) {
                    spdlog::error("[weight-fill] dev={} '{}' failed load: its stream's sync threw; releasing its "
                                  "slots regardless", device.index(), tenant);
                }
                bool released = false;
                for (const auto& ident : committed) {
                    if (arena && arena->evict_tenant_exact(tenant, ident)) {
                        released = true;
                        spdlog::warn("[weight-fill] dev={} '{}' failed load: its slot at {:#x} released",
                                     device.index(), tenant, ident.base);
                    } else {
                        spdlog::error("[weight-fill] dev={} '{}' failed load: its slot at {:#x} could not be released "
                                      "-- an occupied slot with no row, held until restart", device.index(), tenant,
                                      ident.base);
                    }
                }
                // (released, its span vacated now -- as a retirement does: planning would otherwise see its bytes
                //  charged with no row to price)
                if (released && arena) (void)arena->reap_free_slots();
            } catch (...) {
                try {
                    spdlog::error("[weight-fill] dev={} '{}' failed load: its slots' rollback threw -- any it "
                                  "committed are held until restart", device.index(), tenant);
                } catch (...) {}
            }
        }
    } slot_rollback{device, tenant, fb::Arena::fill_record_mark(), std::uncaught_exceptions()};
    std::shared_ptr<Module> module = loader_detail::empty_module<Module>();
    const bool pours = (recipe.build || recipe.make) && (master_pin || recipe.pour);
    LoadStats poured{};
    double build_ms = 0.0, xfer_ms = 0.0;
    if (pours) {
        if (recipe.make) module = recipe.make(ctx);
        else recipe.build(*module, ctx);
        if (!module) throw std::logic_error("loader: " + key().describe() + " made no structure");
        // BUILD IS NOT TRANSFER: the structure's allocation can evict or drain a band, none of it bytes on the
        // link. Timed apart so the rate below means the copy alone.
        const auto t_build = clock::now();
        if (recipe.pour) poured = recipe.pour(*module, ctx);
        else if constexpr (loader_detail::TorchHolder<Module>)
            poured = restore_module_into_slot(**module, *master_pin, device, spec_.dtype);
        else throw std::logic_error("loader: " + key().describe() + " has a master and no pour");
        loader_detail::sync_current_stream(device);
        const auto t_end = clock::now();
        build_ms = loader_detail::ms_between(t0, t_build);
        xfer_ms = std::max(0.0, loader_detail::ms_between(t_build, t_end) - poured.alloc_ms);
    } else if (recipe.cold_load) {
        if (!module) throw std::logic_error("loader: " + key().describe() + " has no structure to load cold");
        recipe.cold_load(*module, ctx);
        loader_detail::sync_current_stream(device);
        // Capture what the family's own loader produced (never a second reader that could disagree about
        // quantisation or fix-ups): one D2H per cold load buys an H2D on every later one.
        if constexpr (loader_detail::TorchHolder<Module>) {
            if (recipe.capture && recipe.build && !recipe.host)
                set_master(std::make_shared<const Weights>(capture_module_to_host(**module,
                    row_subkind + ":" + spec_.label, spec_.dtype,
                    ModelCache::system().pool_for(key().type()).storage_allocator(key()))));
        }
    } else {
        throw std::logic_error("loader: " + key().describe() + " has no master and no cold load");
    }

    // 6. Per card, after the capture: never enters the shared master.
    if (recipe.finish) recipe.finish(*module, ctx);

    // 7. Measured from the module's own tensors (lane-local, reproducible); the card-wide allocator delta only
    // when the walk sees nothing (it absorbs every sibling lane's allocations: one LTX payload read 10011 to
    // 14427 MiB across four identical loads). A streamed module whose weights are all meta owns exactly zero.
    const auto after = allocated_bytes_on(device);
    const std::size_t delta_bytes = after > before ? after - before : 0;
    std::size_t module_bytes = 0;
    bool exact_streamed_zero = false;
    if (recipe.measure) module_bytes = recipe.measure(*module, device);
    else if constexpr (loader_detail::TorchHolder<Module>) {
        module_bytes = resident_module_bytes(**module, device);
        if (spec_.streamed && module_bytes == 0) {
            bool meta = false, on_device = false;
            const auto inspect = [&](const auto& entries) {
                for (const auto& entry : entries) {
                    const auto& tensor = entry.value();
                    if (!tensor.defined() || !tensor.numel()) continue;
                    meta |= tensor.is_meta();
                    on_device |= tensor.is_cuda();
                }
            };
            inspect((*module)->named_parameters(true));
            inspect((*module)->named_buffers(true));
            exact_streamed_zero = meta && !on_device;
        }
    } else throw std::logic_error("loader: " + key().describe() + " has no way to measure its module");
    std::size_t measured = module_bytes > 0 || exact_streamed_zero ? module_bytes : delta_bytes;
    if (recipe.min_bytes && *recipe.min_bytes > measured) {
        spdlog::info("loader: {} '{}' measured {:.1f} MiB but the caller's floor is {:.1f} MiB: the floor is "
                     "recorded (the measurement is blind to {:.1f} MiB of it)", row_subkind, spec_.label,
                     measured / (1024.0 * 1024.0), *recipe.min_bytes / (1024.0 * 1024.0),
                     (*recipe.min_bytes - measured) / (1024.0 * 1024.0));
        measured = *recipe.min_bytes;
    }

    // 8. The bandwidth ledger hears only a pure RAM->VRAM copy, timed without build and allocation (a
    // build-inclusive time taught it that the link was slow whenever the card was full). A cold load is
    // disk-bound and is not a sample.
    const double total_ms = loader_detail::ms_between(t0, clock::now());
    const double copied = static_cast<double>(poured.bytes_copied ? poured.bytes_copied : measured);
    std::string rate;
    if (pours && device.is_cuda() && copied > 0 && xfer_ms > 0.5) {
        broker_instance().add_switch_sample(PcieTopology::instance().switch_of(device.index()),
                                            copied / xfer_ms, /*dirty=*/false);
        const double gbps = (copied / 1e9) / (xfer_ms / 1000.0);
        const double link = PcieTopology::instance().leaf_achievable_bpms(device.index()) * 1000.0 / 1e9;
        rate = fmt::format(", H2D {:.0f} ms = {:.2f} GB/s{}", xfer_ms, gbps,
                           link > 0.0 ? fmt::format(" [{:.0f}% of {:.2f} link]", 100.0 * gbps / link, link)
                                      : std::string{});
    }
    // (E53: this load's copies -- on a fill stream or the caller's -- and its staging buffers' wait for their DMA)
    const auto copies_after = PinnedStagingRing::thread_copies();
    if (const auto made = copies_after.transfers - copies_before.transfers; made != 0)
        rate += fmt::format("; copies {} ({} on a fill stream), ring wait {:.0f} ms", made,
                            copies_after.fill_transfers - copies_before.fill_transfers,
                            static_cast<double>(copies_after.blocked_ns - copies_before.blocked_ns) / 1e6);
    spdlog::info("loader: {} '{}' on {} {} {:.1f} MiB in {:.0f} ms (build {:.0f} ms, alloc {:.0f} ms{}{}) payload={}",
                 row_subkind, spec_.label, device.str(), pours ? "restored" : "cold", measured / (1024.0 * 1024.0),
                 total_ms, build_ms, poured.alloc_ms, rate,
                 poured.converted ? fmt::format("; {} converted -> {:.0f} MiB", poured.converted,
                                                poured.converted_bytes / (1024.0 * 1024.0))
                                  : std::string{},
                 key().hash.digest.hex().substr(0, 12));

    // 9. The copy. Form follows the measurement: a streamed declaration whose copy came out holding every block
    // (the LTX DiT runs resident on a large card from the same registration) is Full.
    std::size_t total = spec_.stream_total_bytes;
    if (spec_.streamed && total == 0 && recipe.stream_total) total = recipe.stream_total(*module);
    DeviceCopy copy(module, measured, total > measured ? DeviceCopy::Form::Streamed : DeviceCopy::Form::Full, total);
    copy.set_tenant(tenant);
    if (recipe.bind_copy) recipe.bind_copy(*module, copy);

    // 10. The writer fence, recorded on the loading lane's stream where the write happened, BEFORE
    // registration: copy_on publishes this copy and wakes latch waiters before the loader's caller sees it, and
    // a throw after registration would leave a live row whose hook finds no copy.
    publish_writer_fence(copy.mutation_mu_ptr(), device);

    // 11. The row, typed (a card weighs nothing: the claimed slot's occupant goes). The hook holds a weak reference (the pool reaps
    // masters) and reports the truth: true only when the bytes are gone.
    if (g.has_residency()) {
        ComponentTenancy row;
        row.kind = spec_.subkind;
        row.family = std::string(names.family);
        row.subkind = row_subkind;
        row.label = spec_.label;
        row.tenant = tenant;
        row.payload = key().hash;
        row.copy_lane = copy_lane;
        row.bytes = measured;
        row.pinned_by_policy = g.policy_pinned(spec_.subkind, spec_.label);
        std::weak_ptr<ModelBase> self = this->weak_from_this();
        row.unload = [self, idx = g.cuda_index(), copy_lane]() -> bool {
            const auto owner = self.lock();
            return !owner || owner->drop_copy_slot_idx(idx, copy_lane);
        };
        copy.set_token(g.register_model(std::move(row)));
        slot_rollback.armed = false;   // (the row owns the slot now)
        // (configuration may have pinned this kind and label between the read above and the registration: the
        // card's pin_policy saw no row then. A policy pin is one per row, so whichever lands it, it lands once.)
        if (copy.token() && g.policy_pinned(spec_.subkind, spec_.label)) g.pin_model(copy.token(), true, /*policy=*/true);
    }
    slot_rollback.armed = false;   // (a loaded copy: its slots are its own)
    return copy;
}

// ---------------------------------------------------------------------------
// The door. Free functions over ModelPool and Gpus: no singleton, no state of their own.

// A pooled master of this kind for `key`, made by `make` (under the pool's per-key single flight) when absent.
// A key held by a master of another module type is a collision, said, never a cast.
template <class Module, class Make>
std::shared_ptr<Model<Module>> pooled_model(const ContentKey& key, Make&& make) {
    auto base = ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> { return make(); });
    auto model = std::dynamic_pointer_cast<Model<Module>>(base);
    if (!model)
        throw std::runtime_error("loader: key collision on " + key.describe() +
                                 ": a master of another module type already owns this key");
    return model;
}

// The model's copy on `card` for this lane (loaded when absent), touched as used; the pool learns the
// master's real size now (a master built inside the load was charged as nothing at insert).
template <class Module>
DeviceCopy device_copy(const std::shared_ptr<Model<Module>>& model, Gpu& card, int lane_slot = 0) {
    DeviceCopy copy = model->copy_on(card, lane_slot);
    ModelCache::system().pool_for(model->key().type()).trim_to_budget(&model->key());
    if (copy.token()) card.touch_model(copy.token());
    return copy;
}

// The identity of a component made from a payload (a bag's, or a Ready entry's), its dtype and its kind.
ContentKey component_key(const ComponentPayloadHash& payload, c10::ScalarType dtype, ModelSubkind kind,
                         const std::string& label);

// What a pipeline holds of a component's copy: the module, its row token and tenant, the copy's mutation guard
// and applied-stack signature (a LoraScope is built from these), and whether THIS call wrote device memory
// (what a writer-fence publish gates on).
template <class Module>
struct ComponentLoaded {
    Module                             model{nullptr};
    TenantId                           token = kNoTenant;
    std::string                        tenant;
    std::shared_ptr<std::shared_mutex> mu;
    std::shared_ptr<std::string>       sig;
    bool                               fresh = false;
};

// A component's copy on `device` (cuda) for this lane. `per_job` steps (cold_load, min_bytes) replace the
// master's on every request; the rest of `recipe` is used only when this call makes the master.
template <class Module>
ComponentLoaded<Module> component_on(const ComponentPayloadHash& payload, torch::Device device, LoadSpec spec,
                                     LoadRecipe<Module> recipe, int lane_slot = 0) {
    const ContentKey key = component_key(payload, spec.dtype, spec.subkind, spec.label);
    const bool private_copy = spec.private_copy;
    auto model = pooled_model<Module>(key, [&] {
        return std::make_shared<Model<Module>>(key, std::move(spec), recipe);
    });
    if (private_copy) model->set_private_copy();
    model->refresh(recipe);
    const DeviceCopy copy = device_copy(model, Gpus::instance().card(device.index()), lane_slot);
    return {copy.template as<Module>(), copy.token(), copy.tenant(), copy.mutation_mu_ptr(),
            copy.applied_lora_sig_ptr(), copy.freshly_materialised()};
}

// The copy already resident for this component on `device` for this lane, or an invalid DeviceCopy. Never
// loads, never waits. `lane_slot` is the caller's own: a streamed component has one copy per lane.
DeviceCopy resident_component(const ComponentPayloadHash& payload, torch::Device device, c10::ScalarType dtype,
                              ModelSubkind kind, int lane_slot = 0);

// Asks residency to unload this component's copy on `device` (through the row's hook, which declines while a
// holder is mid-forward).
void drop_component(const ComponentPayloadHash& payload, torch::Device device, c10::ScalarType dtype,
                    ModelSubkind kind);


// ---------------------------------------------------------------------------
// Unit kinds: a model made from one Ready registry unit (the upscaler, the background remover, the two
// embedders, the tagger). Each kind writes only its key and its produce; finding the file, the warm test,
// the plan lookup and the device copy are these, once (the five caches each kept their own).

// Disk preparation never occupies a GPU execution (REQUIREMENTS 17): throws std::logic_error naming `what`.
void require_preparation_thread(std::string_view what);

// The Ready unit `name` names (empty: the kind's default unit, default_unit_name), or nullopt.
std::optional<ModelEntry> ready_unit_or_default(ModelKind kind, const std::string& name);
// The same, or a std::runtime_error naming `what` and the name.
ModelEntry ready_unit_named(ModelKind kind, const std::string& name, std::string_view what);

// A unit-made master's identity: the unit's registered content (its sha256: nothing is hashed for a key), the
// representation's dtype and tag (the kind's row subkind when empty), and further registered content the master
// folds (`extra`: the tagger's labels file). Labelled by the unit's name.
ContentKey unit_key(const ModelEntry& unit, ModelSubkind kind, c10::ScalarType dtype, std::string_view tag = {},
                    std::string_view extra = {});

// Whether preparing `key` reads no disk itself: pooled, or a peer producing it now (a latch wait). Asked by
// key, so a name never prepared since boot answers truly.
bool prepared_is_warm(const ContentKey& key);

// The master this stage's committed plan prepared of `kind` (`label` empty: the only one). No plan, or no such
// master, is a std::logic_error: a GPU stage never reads a disk for a model its preparation did not own.
std::shared_ptr<ModelBase> prepared_from_plan(ModelSubkind kind, std::string_view label);

// A prepared master as the kind it must be (a std::logic_error naming the key otherwise).
template <class Module>
std::shared_ptr<Model<Module>> model_of(const std::shared_ptr<ModelBase>& prepared) {
    auto model = std::dynamic_pointer_cast<Model<Module>>(prepared);
    if (!model) throw std::logic_error("loader: " + (prepared ? prepared->key().describe() : std::string("no model")) +
                                       " is not a master of the kind asked");
    return model;
}

// The facts a kind derived from its master (ModelBase::facts), as T, or a std::logic_error naming the key.
template <class T>
const T& facts_of(const ModelBase& model) {
    const T* facts = std::any_cast<T>(&model.facts());
    if (!facts) throw std::logic_error("loader: " + model.key().describe() + " carries no facts of the kind asked");
    return *facts;
}
template <class T>
const T& facts_of(const std::shared_ptr<ModelBase>& model) {
    if (!model) throw std::logic_error("loader: facts asked of no model");
    return facts_of<T>(*model);
}

}  // namespace foxburrow
