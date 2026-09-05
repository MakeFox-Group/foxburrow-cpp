#include "foxburrow/residency.hpp"
#include "foxburrow/sdxl_components.hpp"

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/fp8_native.hpp"      // has_fp8_tensorcores — UNet fp8 promotion
#include "foxburrow/model_cache.hpp"     // ModelPool / ModelCache
#include "foxburrow/no_init_layers.hpp"  // nn::LinearImpl::quantize_to_fp8
#include "foxburrow/runtime_tuning.hpp"  // INI [sdxl] fp8 toggles
#include "foxburrow/gpus.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/shared_module_guard.hpp"   // publish_writer_fence at the tail of materialise

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include "foxburrow/lora.hpp"
#include "foxburrow/fp8_calib_cache.hpp"  // persisted activation calibration
#include "foxburrow/fp8_weight_cache.hpp" // persisted promoted fp8 weights

#include <thread>
#include "foxburrow/lora_master.hpp"   // LoraMasterModel — pooled host-only Weights bag
#include "foxburrow/host_warmer.hpp"   // note_cold_checkpoint_read — the cold-read ETA ring

#include <algorithm>
#include <chrono>
#include <optional>
#include <type_traits>

namespace foxburrow {

template <class Encoder>
ClipModel<Encoder>::ClipModel(ContentKey key, std::string label, c10::ScalarType dtype,
                              double evict_priority,
                              std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
                              const char* subkind)
    : Model<Encoder>(std::move(key)), label_(std::move(label)), dtype_(dtype),
      evict_priority_(evict_priority), subkind_(subkind)
{
    // TAKE OWNERSHIP OF THIS COMPONENT'S SLICE, not a pin on the whole bag.
    // The bag may now be evicted from the pool independently; this master keeps
    // exactly the ~235 MiB (CLIP-L) or ~1.3 GiB (CLIP-G) it actually needs to
    // re-materialise, and charges that rather than nothing.
    if (ckpt_pin) {
        this->set_master(std::is_same_v<Encoder, CLIPLEncoder> ? ckpt_pin->clip_l
                                                               : ckpt_pin->clip_g);
    }
}

template <class Encoder>
DeviceCopy ClipModel<Encoder>::materialise(Gpu& g)
{
    fb::AllocOwnerScope _own(this->alloc_owner_ref());
    constexpr bool kIsL = std::is_same_v<Encoder, CLIPLEncoder>;
    constexpr const char* kName  = kIsL ? "CLIP-L" : "CLIP-G";
    const StageKind       kStage = kIsL ? StageKind::LOAD_CLIP_L : StageKind::LOAD_CLIP_G;

    const torch::Device dev = g.device();
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[{}] loading {} ({})", dev.str(), kName, label_);
    // label_ directly — a LOAD row names the component itself (see the LOAD_UNET note).
    ComponentLoadScope load_scope(kStage, label_);

    if (!this->master()) {
        throw std::runtime_error(std::string("ClipModel::materialise: no host weights bound for ")
                                 + kName);
    }
    const Weights& weights = *this->master();

    auto model = std::make_shared<Encoder>();
    const auto before = allocated_bytes_on(dev);
    // A baked checkpoint's CLIP is a VARIANT of the clean master's bytes: fill
    // under this variant's own tenant (component_tenant(label_, subkind_), the
    // name the residency row and alloc_owner_name() use), or the slot carries
    // the clean name while the bytes are baked -- the mismatch UnetModel's
    // fill_tenant closes.
    load_module_from_weights(*model, weights, dev, dtype_, kName, component_tenant(label_, subkind_));
    const auto after = allocated_bytes_on(dev);

    const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
    const std::size_t module_bytes = resident_module_bytes(**model, dev);
    const std::size_t measured     = std::max(delta_bytes, module_bytes);

    // 7.6.4 bandwidth-ledger feed -- the text encoders' H2D load is a real
    // upstream PCIe sample, exactly as it was through ComponentModuleCache.
    if (dev.is_cuda() && measured > 0) {
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (load_ms > 0.5) {
            const int sw = PcieTopology::instance().switch_of(dev.index());
            broker_instance().add_switch_sample(
                sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
        }
    }

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] {} ({}) ready in {} ms ({:.1f} MiB, shared)",
                 dev.str(), kName, label_, ms, measured / (1024.0 * 1024.0));

    // `measured`, not the bare module footprint — module_bytes.hpp's floor
    // contract is "callers take max(...) so the registry never under-counts",
    // which UnetModel and ComponentModel already follow.
    DeviceCopy copy(model, measured);
    if (g.has_residency()) {
        ComponentTenancy re;
        re.family         = "sdxl";
        re.subkind        = subkind_;
        re.label          = label_;
        re.bytes          = measured;   // the floor contract, as above
        re.payload        = this->key().hash;
        re.evict_priority = evict_priority_;
        // DECLINE on the INNER module's refcount, exactly as the
        // ComponentModuleCache hook did: callers adopt the encoder holder out
        // of the copy, so the outer shared_ptr stays unique and the generic
        // wrapper test would free an encoder still in use mid-forward.
        std::weak_ptr<Encoder> weak = model;
        // weak_from_this(), not `this` — the pool can now reap a master, so a raw
        // capture would leave this hook calling into freed memory.
        std::weak_ptr<ModelBase> wself = this->weak_from_this();
        re.unload = [weak, wself, idx = g.cuda_index()]() -> bool {
            auto sp = weak.lock();
            if (!sp) return true;
            auto self = wself.lock();
            if (!self) return true;   // master reaped; the copy went with it
            // ONE NAMED TEST — see ModelBase::holders_on. Was an open-coded
            // inner-refcount comparison, one of six.
            if (Gpus::initialised() &&
                self->holders_on(Gpus::instance().card(idx)) > 0) return false;
            // Report what drop_copy ACTUALLY did. `false` here means the copy is
            // not published yet -- materialise() registers this Entry as its last
            // act and on() publishes only afterwards -- so the ledger must
            // DECLINE and retry rather than erase an Entry whose token is about
            // to be stamped onto a copy that will then be unreclaimable forever.
            return self->drop_copy_idx(idx);
        };
        copy.set_token(g.register_model(std::move(re)));
    }
    // THE WRITER FENCE, RECORDED HERE — where the write happened (round-6
    // audit). Model::ensure_locked_ publishes this copy and wakes waiters
    // BEFORE copy_on returns to the loading lane, so a fence recorded by the
    // getter afterwards (past a host-syncing checksum) came after peers had
    // already passed fence_acquire and ordered nothing; torn-read safety
    // rested on every load path happening to host-sync. Recorded on the
    // CURRENT stream (the loading lane's) on the copy's own mutation mutex,
    // the very shared_ptr every later handout carries. No locks held here.
    publish_writer_fence(copy.mutation_mu_ptr(), g.device());
    return copy;
}

// ONE master store, for SDXL too. These used to be a private `models_` map
// right here, outside ModelPool -- so the CLIP and UNet masters had no LRU and
// NOTHING ever erased one, which is what made a bag-eviction sweep necessary in
// the first place. Now they are ordinary pool entries under the same budget and
// the same single-flight latch as every other family.
template <class Encoder>
std::shared_ptr<ClipModel<Encoder>> ClipStore<Encoder>::get_or_produce(
    const ContentKey& key, const std::string& label, c10::ScalarType dtype,
    double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
    const char* subkind)
{
    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        return std::make_shared<ClipModel<Encoder>>(key, label, dtype, evict_priority,
                                                    ckpt, subkind);
    });
    auto m = std::dynamic_pointer_cast<ClipModel<Encoder>>(base);
    if (!m) {
        // CLIP-L and CLIP-G share this pool namespace with the UNet and the bag,
        // so a key collision here is TYPE CONFUSION rather than a stale entry.
        // The per-store maps made that structurally impossible; it becomes
        // possible with the unification, so it gets a real check.
        throw std::runtime_error("clip-store: key collision on " + key.describe() +
                                 " -- a master of another component type already "
                                 "owns this key");
    }
    return m;
}

// (is_host_ballast + both sweep_unreferenced implementations DELETED. They
//  existed because these stores only ever INSERTED and therefore held masters
//  forever, so a bag eviction had to reach in and sweep the derived masters that
//  were still pinning it. Pool entries have an LRU and a reap path, so the
//  condition the sweep was written for cannot arise.)

template class ClipModel<CLIPLEncoder>;
template class ClipModel<CLIPGEncoder>;
template class ClipStore<CLIPLEncoder>;
template class ClipStore<CLIPGEncoder>;

// ---------------------------------------------------------------------------
// UNet

ContentKey unet_content_key(const ComponentPayloadHash& unet_payload,
                            const std::string& bake_sig,
                            c10::ScalarType dtype,
                            const std::string& label)
{
    ContentKey k;
    k.ref  = ModelRef{ModelFamily::SDXL, ModelSubkind::SdxlUnet, label};
    // The WHOLE stack signature, not per-LoRA: one master per (base, stack).
    k.hash = payload_hash_of(unet_payload.digest.hex() + ":" + bake_sig + ":" +
                             std::to_string(static_cast<int>(dtype)));
    return k;
}

UnetModel::UnetModel(ContentKey key, std::string label, c10::ScalarType dtype,
                     double evict_priority,
                     std::shared_ptr<const SDXLCheckpoint> ckpt_pin,
                     BakeStack bake_stack, std::string bake_sig)
    : Model<SDXLUNet>(std::move(key)), label_(std::move(label)), dtype_(dtype),
      evict_priority_(evict_priority),
      bake_stack_(std::move(bake_stack)), bake_sig_(std::move(bake_sig))
{
    // Owns the CLEAN UNet slice. A baked variant shares that same slice with its
    // clean sibling -- the bake happens on the DEVICE copy in materialise(), so
    // the host weights are identical and must not be duplicated. amortised
    // charging is what keeps two masters over one allocation honest.
    if (ckpt_pin) {
        this->set_master(ckpt_pin->unet);
        unet_payload_ = ckpt_pin->unet_payload;
    }
}


namespace {
// THE POINT OF THE fp8 PATH: quantise ONCE, keep the result in system RAM, and never
// convert again at generation time.
//
// Before this, every UNet load H2D'd the full bf16 master (4.9 GiB), quantised it on the
// GPU, and dropped the bf16 -- so each load paid the whole bf16 transfer, a GPU quantise
// pass, and a transient peak of bf16 + fp8 resident at once, on every eviction, every
// card, every bake variant.
//
// The quantised form lives in the ORDINARY MODEL POOL, not a private map. A static cache
// would have been a second, invisible memory owner with no budget and no eviction --
// growing without bound as a burrow cycled checkpoints and bake variants, and competing
// for the same RAM the pool is trying to manage. As a pool entry it inherits everything
// that already exists: the [cache-N] budget, "evict nothing until the budget is actually
// under pressure, then least-recently-used", and the lower evict_priority that makes
// baked variants decay before clean ones (the key is derived from the UnetModel's, which
// already carries the bake signature and its subkind).
//
// LoraMasterModel is the host-only ModelBase this needs -- a Weights bag with real
// host_bytes(), no device copy, budgeted and LRU'd like everything else. Its name says
// LoRA because that was its first user; the shape is generic.
//
// NOT KEYED BY ARCH. It was, and the reason given no longer existed:
//
//     "the bf16 master is deliberately LEFT IN PLACE. A burrow can be mixed: maltose
//      has a 3090 Ti (sm_86, no fp8 tensor cores) beside Blackwell cards. Those cards
//      never look this up and never write it -- they load the bf16 master exactly as
//      before."
//
// The bf16 master is not left in place any more -- see "THE bf16 MASTER GOES" further
// down, which drops it once the fp8 form exists so the model does not own its weights
// twice. An sm_86 card therefore already restores the fp8 bag and expands it with
// expand_fp8_to_dense; `expand_after_load` in materialise() is that path. It was not
// reading a bf16 master, it was looking up an arch key that nothing ever writes (only
// cards WITH fp8 tensor cores promote), missing, and falling through.
//
// THE BITS ARE ARCHITECTURE-INDEPENDENT. quantize_to_fp8 is a per-row or per-tensor
// absmax, a divide, a clamp and a cast to e4m3. amax is a max, which is exact and
// order-independent -- unlike a float sum, it cannot vary with reduction order -- and
// the rest is elementwise IEEE. Two cards handed the same checkpoint produce the same
// bytes. Keying by arch made every card in a mixed burrow quantise and store its own
// identical copy.
//
// The activation CALIBRATION cache keeps its arch, and that asymmetry is deliberate:
// those scales come from observing real forwards, whose matmuls genuinely can differ
// between architectures. Weights are computed, activations are measured.
ContentKey unet_fp8_key(const ContentKey& base) {
    ContentKey k;
    k.ref  = base.ref;   // same family + subkind => same pool, same evict priority class
    k.hash = payload_hash_of(base.hash.digest.hex() + ":fp8");
    return k;
}
int arch_of(const torch::Device& dev) {
    if (!dev.is_cuda()) return 0;
    auto p = at::cuda::getDeviceProperties(dev.index());
    return p->major * 10 + p->minor;
}

// Walk the UNet's transformer linears exactly as the promotion does, so the shell pass
// and the quantise pass can never disagree about WHICH layers are fp8.
template <class F>
int for_each_promotable_linear(torch::nn::Module& m, bool protect_ffn_down, F&& fn) {
    int n = 0;
    for (auto& mk : m.named_modules()) {
        auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>();
        if (!lin) continue;
        if (mk.key().find(".transformer_blocks.") == std::string::npos) continue;
        if (protect_ffn_down && mk.key().size() >= 8
            && mk.key().compare(mk.key().size() - 8, 8, "ff.net.2") == 0) continue;
        fn(*lin); ++n;
    }
    return n;
}

// Names of the promoted layers, in walk order. The calibration file stores one scale per
// entry, so the order and the set are part of the cache key's validity, not incidental.
std::vector<std::string> promoted_layer_names(torch::nn::Module& m, bool protect_ffn_down) {
    std::vector<std::string> out;
    for (auto& mk : m.named_modules()) {
        auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>();
        if (!lin) continue;
        if (mk.key().find(".transformer_blocks.") == std::string::npos) continue;
        if (protect_ffn_down && mk.key().size() >= 8
            && mk.key().compare(mk.key().size() - 8, 8, "ff.net.2") == 0) continue;
        out.push_back(mk.key());
    }
    return out;
}

// Fingerprint of everything that changes what a calibration MEANS. A change here lands
// on a different file rather than reinterpreting an old one.
// WHAT ACTUALLY OWNS A SET OF SCALES: the two settings that change WHICH layers are
// promoted and HOW they are scaled. Nothing else belongs in the key.
//
// `hr` (headroom) and `dyn` USED TO BE HERE AND WERE WRONG. Headroom is applied at USE
// --  `load_act_scale_() * act_headroom_` in the frozen branch -- and is deliberately
// never baked into the stored value, which the comment there calls "the pure observed
// maximum". So the persisted scales are headroom-independent, and keying on headroom
// meant that retuning it discarded every calibration on the fleet and forced a full
// recalibration that could not change a single number. `dyn` was equally pointless:
// with dynamic activation scaling on, no calibration is ever read.
//
// Removing them changes the key, so the existing .fp8calib files are orphaned and every
// model recalibrates once. That is a one-time cost and the last one this key will impose.
std::string calib_policy_fingerprint(const SdxlTuning& t) {
    return std::string("pc=") + (t.fp8_per_channel ? "1" : "0")
         + ",ffn=" + (t.fp8_protect_ffn_down ? "1" : "0");
}

// Does this master hold QUANTISED weights? One "*.weight_fp8" entry is enough: the
// capture only ever produces all-or-nothing for the promoted set.
bool master_holds_fp8(const std::shared_ptr<const Weights>& w) {
    if (!w) return false;
    for (const auto& k : w->keys())
        if (k.size() >= 10 && k.compare(k.size() - 10, 10, "weight_fp8") == 0) return true;
    return false;
}

// Fetch the pooled fp8 master for a key, if it is still resident.
std::shared_ptr<const Weights> fp8_master_of(const ContentKey& k) {
    auto& pool = ModelCache::system().pool_for(k.type());
    if (auto base = pool.get(k))
        if (auto* lm = dynamic_cast<LoraMasterModel*>(base.get())) return lm->bag();
    return {};
}

// PERSISTED CALIBRATION: load it if we have it, otherwise arrange to save it once.
//
// Reads disk AT MOST ONCE PER LOAD, never per generation -- the scales go straight into
// each layer's RAM state and every forward thereafter reads only that. On a hit the
// layers skip calibration entirely, which is the whole point: without it the first ~4
// generations after any model switch run the slow synced path and their output visibly
// shifts as the scales settle.
//
// BAKED VARIANTS ARE NEVER PERSISTED. A LoRA bake is an ephemeral variant -- one user's
// stack, quite possibly never requested again -- and writing one file per bake would
// turn the cache into landfill keyed by combinations that do not recur. They still
// calibrate normally, in RAM, for as long as that variant stays loaded.
void install_fp8_calibration(torch::nn::Module& m, const SdxlTuning& st,
                             const torch::Device& dev, const std::string& label,
                             const std::string& bake_sig) {
    if (st.fp8_dynamic_act) return;            // dynamic never freezes a scale
    if (!bake_sig.empty()) return;             // baked: RAM-only, by design

    auto names = promoted_layer_names(m, st.fp8_protect_ffn_down);
    if (names.empty()) return;
    const std::string layout = fp8::layout_digest_of(names);

    // Identity is the CHECKPOINT'S CONTENT, not its name: the sha256 the model registry
    // already computed and keeps in the directory's .fpcache. Rename the file and this
    // still hits; change one byte and it cannot.
    const std::string stem = label.substr(0, label.find('#'));
    const std::string sha  = fp8::sha_for_checkpoint(runtime_tuning().checkpoints_dir, stem);
    if (sha.empty()) return;   // not hashed yet — better to recalibrate than to write an
                               // entry keyed by something that cannot invalidate

    fp8::CalibId id{sha, /*variant=*/"", arch_of(dev), calib_policy_fingerprint(st)};

    std::vector<foxburrow::nn::LinearImpl*> layers;
    layers.reserve(names.size());
    for_each_promotable_linear(m, st.fp8_protect_ffn_down,
        [&](foxburrow::nn::LinearImpl& l) { layers.push_back(&l); });
    if (layers.size() != names.size()) return;

    if (auto got = fp8::calib_load(id, layout, layers.size())) {
        for (std::size_t i = 0; i < layers.size(); ++i) layers[i]->set_fp8_act_scale((*got)[i]);
        spdlog::info("[{}] UNet fp8: calibration restored from cache ({} layers) — no "
                     "calibration pass, first generation is full speed ({})",
                     dev.str(), layers.size(), label);
        return;
    }

    // Miss: calibrate as usual, and write the set the moment the LAST layer settles.
    // The counter is shared by every layer's callback; whoever decrements it to zero
    // does the write, so this costs one file per checkpoint per policy, ever.
    auto pending = std::make_shared<std::atomic<int>>(static_cast<int>(layers.size()));
    auto saved   = std::make_shared<std::atomic<bool>>(false);
    auto keep    = std::make_shared<std::vector<foxburrow::nn::LinearImpl*>>(layers);
    for (auto* l : layers) {
        l->set_fp8_calib_frozen_cb([pending, saved, keep, id, layout, dev, label] {
            if (pending->fetch_sub(1, std::memory_order_acq_rel) != 1) return;
            if (saved->exchange(true)) return;
            std::vector<float> scales;
            scales.reserve(keep->size());
            for (auto* p : *keep) scales.push_back(p->fp8_act_scale());
            for (float v : scales) if (!(v > 0.0f)) return;   // never persist a zero
            fp8::calib_save(id, layout, scales);
            spdlog::info("[{}] UNet fp8: calibration frozen and persisted ({} layers) — "
                         "later loads of this checkpoint skip the calibration pass ({})",
                         dev.str(), scales.size(), label);
        });
    }
}

}  // namespace

std::size_t unet_fp8_master_bytes(const ContentKey& clean_key,
                                  const torch::Device& dev) {
    if (!dev.is_cuda()) return 0;
    if (auto w = fp8_master_of(unet_fp8_key(clean_key)))
        return w->bytes();
    return 0;
}

DeviceCopy UnetModel::materialise(Gpu& g)
{
    fb::AllocOwnerScope _own(this->alloc_owner_ref());
    const torch::Device dev = g.device();
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[{}] loading UNet ({})", dev.str(), label_);
    // label_ DIRECTLY, not stage_model_or(label_): a LOAD_UNET row names the UNet being loaded.
    // The stage override is the job's gen model (or was, before the fix, whatever get_vae left in
    // it — job 31956731's LOAD_UNET row read "sdxl-vae-fp16-fix"). label_ carries "#bake=<sig>"
    // for a baked variant; the frame splits that into model + bake_sig.
    ComponentLoadScope load_scope(StageKind::LOAD_UNET, label_);

    if (!this->master()) throw std::runtime_error("UnetModel::materialise: no host weights bound");

    auto model = std::make_shared<SDXLUNet>();
    const auto before = allocated_bytes_on(dev);
    // A BAKED variant fills the slot under ITS OWN tenant name, not the clean
    // checkpoint's. The bake below rewrites the slot's bytes in place after
    // this returns; under the clean name that window read as "clean model,
    // unpinned" and a concurrent clean load of the same checkpoint on another
    // lane matched the occupant by name and re-walked the very bytes being
    // baked (sucrose 2026-08-17 12:59:51-54: five NaN jobs followed). Under
    // the baked name the clean occupant, if any, is displaced through the
    // normal refill path -- evicted for real, its owner's copy dropped -- and
    // a concurrent clean load sees a foreign tenant and takes the guarded
    // path. The rename block further down then finds slot and row already
    // carrying the baked name and does nothing.
    const std::string fill_tenant =
        bake_stack_.empty() ? std::string{} : component_tenant(label_, "unet");

    // THE NAME THE ARENA SLOT WILL ACTUALLY CARRY.
    //
    // load_module_from_weights names the slot tenant_override when set, else
    // weights.label(). For an fp8 UNet that is "unet-fp8:<checkpoint>" -- while
    // the residency registration below leaves ComponentTenancy::tenant empty and
    // so derives component_tenant(label, "unet") = "<checkpoint>.unet". Two names
    // for one set of bytes, and NOTHING reconciles them: is_resident by tenant
    // misses, forget_label misses, and the derive-ab tripwire fires
    // `OCCUPANCY DISAGREEMENT ... ledger=false slot=true` on every fp8 UNet.
    //
    // ComponentTenancy documents the field for exactly this case ("Set it
    // explicitly when the loader's label is not that composition"); the UNet
    // simply never used it. Track what the load really used and hand it over.
    std::string arena_tenant;

    // FP8 FAST PATH — restore the already-quantised weights straight from system RAM.
    //
    // Shapes the linears fp8 BEFORE load_module_from_weights, because that function
    // allocates storage from the module's own tensors: leave them bf16-shaped and the
    // card takes 4.9 GiB of weights we would immediately discard.
    // BY VALUE. This was a reference into the live tuning struct, read at about a
    // dozen points spread across the rest of this function -- the shell layer set,
    // the calibration policy fingerprint, the fp8 cache key, the headroom and
    // calib-forward knobs. Settings reload live on this fleet with no restart, so
    // a flip landing mid-call would have different parts of one load describing
    // different configurations: a cache key naming a policy the weights were not
    // quantised under. The same fix was applied to cosmos_dit.cpp; this function
    // is longer and now has a disk read in the middle of it, so the window is
    // wider here, not narrower.
    const auto st_ = runtime_tuning().sdxl;
    const bool card_does_fp8 = dev.is_cuda() && foxburrow::fp8::has_fp8_tensorcores(dev);
    const bool want_fp8 = dev.is_cuda() && st_.fp8_enabled && card_does_fp8;
    std::shared_ptr<const Weights> fp8_master;
    const ContentKey fp8_key = unet_fp8_key(this->key());

    // A CARD WITHOUT fp8 TENSOR CORES STILL HAS TO LOAD.
    //
    // Once the fp8 form becomes this model's master the bf16 is gone, so an sm_86 card
    // (maltose's 3090 Ti) has nothing else to read. It restores the fp8 weights like
    // everyone else and expands them to the inference dtype ONCE, after the load --
    // see LinearImpl::expand_fp8_to_dense for why that is at load and not in the GEMM.
    const bool master_is_fp8 = master_holds_fp8(this->master());
    const bool expand_after_load = master_is_fp8 && !want_fp8;

    if (want_fp8 || expand_after_load) {
        auto& fpool = ModelCache::system().pool_for(fp8_key.type());
        if (auto base = fpool.get(fp8_key)) {
            if (auto* lm = dynamic_cast<LoraMasterModel*>(base.get())) fp8_master = lm->bag();
        }
        // The swapped-in master is the same bag; use it directly when the pool entry has
        // been evicted but this model still holds it.
        if (!fp8_master && master_is_fp8) fp8_master = this->master();

        // L3: THE DISK CACHE. The RAM pool above dies with the process, so every
        // restart re-read ~6.9 GB of bf16 and re-quantised it -- first-touch load
        // p90 4956 ms against ~1600 warm. A hit here reads the 3.2 GB fp8 form and
        // does no conversion at all.
        //
        // Populates the RAM pool on the way past, so this costs one disk read per
        // process rather than one per card.
        if (!fp8_master) {
            const foxburrow::fp8w::WeightId wid{
                this->key().hash.digest.hex(), "unet",
                calib_policy_fingerprint(st_)};
            if (auto disk = foxburrow::fp8w::load(
                    wid, unet_fp8_tenant(label_), /*prefix=*/"", dtype_)) {
                fp8_master = disk;
                auto& fpool2 = ModelCache::system().pool_for(fp8_key.type());
                fpool2.get_or_produce(fp8_key, [&]() -> std::shared_ptr<ModelBase> {
                    return std::make_shared<LoraMasterModel>(
                        fp8_key, unet_fp8_tenant(label_), disk);
                });
            }
        }
    }

    if (fp8_master) {
        for_each_promotable_linear(**model, st_.fp8_protect_ffn_down,
            [&](foxburrow::nn::LinearImpl& l) { l.prepare_fp8_shell(st_.fp8_per_channel); });
        arena_tenant = fill_tenant.empty() ? fp8_master->label() : fill_tenant;
        load_module_from_weights(*model, *fp8_master, dev, dtype_, "UNet(fp8)", fill_tenant);
        for_each_promotable_linear(**model, st_.fp8_protect_ffn_down,
            [&](foxburrow::nn::LinearImpl& l) {
                l.set_fp8_act_headroom(st_.fp8_act_headroom);
                l.set_fp8_calib_forwards(st_.fp8_calib_forwards);
                if (st_.fp8_dynamic_act) l.set_fp8_dynamic_act(true);
            });
        if (expand_after_load) {
            int n = 0;
            for_each_promotable_linear(**model, st_.fp8_protect_ffn_down,
                [&](foxburrow::nn::LinearImpl& l) { l.expand_fp8_to_dense(dtype_); ++n; });
            spdlog::info("[{}] UNet fp8: card has no fp8 tensor cores — expanded {} "
                         "linears to {} once at load; the GEMM is the ordinary dense one "
                         "from here ({})",
                         dev.str(), n, c10::toString(dtype_), label_);
        } else {
            install_fp8_calibration(**model, st_, dev, label_, bake_sig_);
            spdlog::info("[{}] UNet fp8: restored from RAM cache — no bf16 transfer, "
                         "no GPU quantise ({})", dev.str(), label_);
        }
    } else {
        arena_tenant = fill_tenant.empty()
                     ? (this->master() ? this->master()->label() : std::string{})
                     : fill_tenant;
        load_module_from_weights(*model, *this->master(), dev, dtype_, "UNet", fill_tenant);
    }

    // THE RESTORED fp8 WEIGHTS ALREADY CARRY THE BAKE — DO NOT BAKE AGAIN.
    //
    // UnetModel::key() folds bake_sig into its hash, so unet_fp8_key() is
    // per-VARIANT: a hit in the fp8 RAM pool for a LoRA job IS that job's baked,
    // quantised weights, not the clean checkpoint. (The disk cache never holds
    // baked variants -- 60k+ LoRAs, one 3.2 GB file per stack, a cache with no
    // eviction; the guard on save_async is bake_sig_.empty() and stays that way.
    // Baked variants live only in the RAM pool, which evicts.)
    //
    // Baking on top of that would merge the deltas a SECOND time. Prod caught it
    // as a throw, which is what bake_module_inplace's fp8 guard is for:
    //
    //   [cuda:1] UNet fp8: restored from RAM cache
    //            (molKeunMix_deepnavyV2EPS#bake=3ec17c0b0a62e39a)
    //   [error]  bake_module_inplace: 'input_blocks.4.1...attn1.to_q' is
    //            already fp8-quantised
    //
    // The weights were RIGHT; the second bake was the bug. Note what the guard
    // saved: not a dropped LoRA but a doubled one, which would have rendered
    // plausibly and wrongly.
    //
    // Skipping on the restore also keeps the fast path. Forcing bf16 here (which
    // I tried first) throws away the cached baked weights and re-loads, re-bakes
    // and re-quantises on every hires pass of every LoRA job -- correct output,
    // several seconds a stage, for nothing.
    const bool fp8_carries_bake = (fp8_master != nullptr) && !bake_stack_.empty();
    if (fp8_carries_bake)
        spdlog::info("[{}] UNet: {} LoRA(s) already merged into the restored fp8 "
                     "weights (sig={}) — skipping the bake",
                     dev.str(), bake_stack_.size(), bake_sig_);

    if (!bake_stack_.empty() && !fp8_carries_bake) {
        // GPU-RESIDENT bake: merge W += delta straight into the freshly-loaded CLEAN
        // weights on THIS card. No host Weights bag, no D2H/H2D round trip -- the
        // baked UNet IS the resident denoise module, and it is its own master, so
        // the clean one is never mutated and stays shareable.
        //
        // Ledger-honest adaptive f32 staging budget: derive the bake's cache-flush
        // threshold from the registry's HONEST available headroom (never a raw
        // cudaMemGetInfo poll that could race concurrent stages), minus a margin,
        // capped so the transient peak stays modest on big cards. Scales DOWN on
        // tight cards (more frequent flushes -- cheap) so the bake cannot OOM
        // regardless of card size or LoRA count.
        constexpr std::size_t kMargin = 512ull * 1024 * 1024;
        constexpr std::size_t kCap    = 2048ull * 1024 * 1024;
        constexpr std::size_t kFloor  = 128ull * 1024 * 1024;
        std::size_t budget = 0;
        if (g.has_residency()) {
            const std::size_t avail = g.available_bytes();
            const std::size_t hdr = (avail > kMargin) ? (avail - kMargin) : (avail / 2);
            budget = std::clamp<std::size_t>(hdr, kFloor, kCap);
        }
        // BAKE_LORA rows for the RESIDENT bake. The host-bake path has had per-LoRA
        // LOAD_LORA/BAKE_LORA rows since 26bad0c, but this path had none: the whole merge ran
        // inside the enclosing ComponentLoadScope(LOAD_UNET) and billed as LOAD_UNET (job
        // 31955954: 17575 ms of "LOAD_UNET" that was mostly a 4-LoRA bake, no BAKE_LORA row).
        // LoraBakeScope emits one row per LoRA (model = the single short name; delta-byte-share
        // split) and feeds the nested-exclusion counter so LOAD_UNET bills only the actual load.
        // Scoped to THIS block: a cached baked variant never reaches here, so a cache hit emits
        // no BAKE_LORA row; fp8_carries_bake skips the block the same way.
        std::vector<std::pair<std::string, std::size_t>> lora_rows;
        lora_rows.reserve(bake_stack_.size());
        for (const auto& [lw, lscale] : bake_stack_) {
            (void)lscale;
            std::string nm = lw ? lw->label() : std::string{"lora"};
            if (nm.rfind("lora:", 0) == 0) nm.erase(0, 5);   // lora_master labels bags "lora:<name>"
            lora_rows.emplace_back(std::move(nm), lw ? lw->bytes() : 0);
        }
        LoraBakeScope bake_scope(std::move(lora_rows));
        const auto b0 = std::chrono::steady_clock::now();
        const int n = foxburrow::bake_module_inplace(
            **model, "lora_unet_", bake_stack_, dev, budget);
        const auto bms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - b0).count();
        spdlog::info("[{}] resident-baked {} UNet module(s) from {} LoRA(s) in {} ms "
                     "(staging budget {:.0f} MiB, sig={})",
                     dev.str(), n, bake_stack_.size(), bms,
                     budget / (1024.0 * 1024.0), bake_sig_);

        // THE SLOT'S OCCUPANT IS NOW THE BAKED VARIANT. Say so.
        //
        // load_module_from_weights filled the slot under the CLEAN checkpoint
        // name -- that is what master()->label() is -- and the merge above just
        // rewrote those bytes in place. Residency registers this copy under
        // label_, which carries "#bake=<sig>", so without this the slot answers
        // to one name and the row to another.
        //
        // That disagreement is not cosmetic. pin_tenant looks the slot up BY
        // NAME, so it found nothing and the UNet a LoRA job denoises through was
        // never pinned -- reclaim was free to take it mid-forward. It also kept
        // variants indistinguishable: the next, different bake would have been
        // reported already resident and skipped its refill, running one stack's
        // weights for another stack's request.
        if (dev.is_cuda() && !bake_sig_.empty() && this->master() != nullptr) {
            const std::string from = this->master()->label();
            const std::string to   = component_tenant(label_, "unet");
            bool slot_renamed = false;
            if (auto* arena = fb::FbCudaAllocator::instance().arena(dev.index())) {
                slot_renamed = arena->rename_tenant(from, to);
                if (slot_renamed) {
                    spdlog::debug("[fb-slot] dev={} slot occupant {} -> {} "
                                  "(baked in place)", dev.index(), from, to);
                }
            }
            // The residency ROW must follow the slot, or the two disagree about
            // the name and every path that resolves the arena THROUGH the row
            // -- pin, unpin, generation -- resolves a name no slot answers to.
            // The concrete casualty was the stage pin taken before this bake:
            // its unpin resolved the row's old name, found no slot, and the
            // renamed slot kept its pin count forever (~one UNet slot of VRAM
            // gone from every accounting view until restart). Renaming the row
            // keeps its token, so register_model below REPLACES it in place
            // rather than minting a duplicate row for the same bytes.
            if (slot_renamed && dev.index() >= 0) {
                foxburrow::residency_of(dev.index()).rename_tenant(from, to);
            }
        }
    }

    // FP8 PROMOTION — after the bake, before the measurement.
    //
    // AFTER the bake because a baked LoRA merges into the bf16 `weight`, and
    // quantize_to_fp8 releases that storage: quantising first would mean the merge
    // wrote into a tensor the GEMM no longer reads, silently discarding the LoRA.
    // Quantising the already-baked weights is the correct order and makes fp8 work for
    // baked jobs too, which is most of what a LoRA-heavy SDXL burrow serves.
    //
    // BEFORE the measurement so residency accounts the real, smaller footprint. The
    // whole point on a 12 GiB card is that the UNet stops being ~5 GiB.
    //
    // This is per-CARD, on the per-card copy, never on the shared host master -- same
    // reason ComponentModel::FinishFn exists: an fp8 quantisation carries an
    // architecture and the master carries none.
    if (!fp8_master && dev.is_cuda() && st_.fp8_enabled
        && foxburrow::fp8::has_fp8_tensorcores(dev)) {
        const bool per_ch  = st_.fp8_per_channel;
        const bool protect = st_.fp8_protect_ffn_down;
        int promoted = 0, protected_ = 0;
        for (auto& mk : (**model).named_modules()) {
            auto* lin = mk.value()->as<foxburrow::nn::LinearImpl>();
            if (!lin) continue;
            // ONLY the transformer blocks. SDXL's UNet is roughly half convolution by
            // work and fp8 here is a GEMM path, so the ResBlocks are untouched by
            // construction. Restricting to ".transformer_blocks." also leaves
            // time_embed.* and label_emb.* in bf16 -- the timestep embedding is on
            // every published "high fragility, do not quantise" list, and both are a
            // rounding error of the weight budget anyway.
            if (mk.key().find(".transformer_blocks.") == std::string::npos) continue;
            // "<...>.ff.net.2" is the FFN DOWN-projection (inner -> dim). Same
            // fragility argument as Anima's mlp.layer2.
            if (protect && mk.key().size() >= 8
                && mk.key().compare(mk.key().size() - 8, 8, "ff.net.2") == 0) {
                ++protected_;
                continue;
            }
            lin->set_fp8_act_headroom(st_.fp8_act_headroom);
            lin->set_fp8_calib_forwards(st_.fp8_calib_forwards);
            lin->quantize_to_fp8(per_ch);
            // SDXL has no calibration generation of its own -- a UNet serves whatever
            // prompt, resolution and CFG the next job brings, so there is no
            // "representative" first run to freeze a scale from, and nothing in the SDXL
            // sampling loop to call finalize_fp8_calibration(). Without this the layer
            // sits in CALIBRATION forever, and that path does a blocking .item() host
            // sync on EVERY forward -- fp8 would measure slower than bf16 and the reason
            // would look like fp8 rather than a missing flag.
            if (st_.fp8_dynamic_act) lin->set_fp8_dynamic_act(true);
            // Count what actually happened. quantize_to_fp8 no-ops on a module that is
            // already fp8, so counting calls rather than successes would report a
            // promotion that never occurred.
            if (lin->is_fp8()) ++promoted;
        }
        spdlog::info("[{}] UNet fp8: promoted {} transformer linears ({} weight scales, "
                     "{} activation scale), {} FFN down-proj left bf16 — {}",
                     dev.str(), promoted, per_ch ? "PER-CHANNEL" : "per-tensor",
                     st_.fp8_dynamic_act ? "DYNAMIC" : "frozen+headroom",
                     protected_, label_);

        // CAPTURE THE QUANTISED FORM TO SYSTEM RAM, ONCE.
        //
        // This is the whole point: the next load of these weights -- another card, or
        // this one after an eviction -- must not transfer bf16 and must not quantise
        // again. capture_module_to_host walks parameters AND buffers, so it picks up
        // weight_fp8 / weight_scale / weight_scale_res (registered buffers) alongside
        // every still-bf16 conv and norm, and skips the `weight` tensors that
        // quantize_to_fp8 emptied. That is exactly the set a shell-shaped module needs.
        //
        // Done under the promotion branch, so a bf16-configured burrow never pays the
        // D2H. Guarded so concurrent loads of the same key capture once.
        {
            auto& fpool = ModelCache::system().pool_for(fp8_key.type());
            if (!fpool.get(fp8_key)) {
                auto cap = std::make_shared<const Weights>(
                    capture_module_to_host(**model, unet_fp8_tenant(label_), dtype_));
                const std::size_t cap_bytes = cap->bytes();
                fpool.get_or_produce(fp8_key, [&]() -> std::shared_ptr<ModelBase> {
                    return std::make_shared<LoraMasterModel>(
                        fp8_key, unet_fp8_tenant(label_), cap);
                });

                // AND TO DISK, so the next daemon start does not quantise this
                // checkpoint again. Same bytes that just went into the RAM pool,
                // written on a background thread (save_async owns the thread, the
                // exception net and the shutdown drain) because this runs inside a
                // component load with a lane waiting on it.
                //
                // NEVER FOR A BAKED VARIANT. UnetModel::key() folds bake_sig into
                // its hash, so every distinct LoRA stack would get its own
                // permanent 3.2 GB file in a cache with no eviction and no size
                // cap. The sibling calibration cache refuses these for exactly the
                // same reason -- "a LoRA bake is an ephemeral variant... writing
                // one file per bake would turn the cache into landfill keyed by
                // combinations that do not recur" -- and a LoRA-heavy SDXL burrow
                // is most of what this fleet serves, so the keyspace is unbounded
                // in practice and not just in principle. The RAM pool still caches
                // baked variants; it evicts, and this does not.
                if (bake_sig_.empty()) {
                    const foxburrow::fp8w::WeightId wid{
                        this->key().hash.digest.hex(), "unet",
                        calib_policy_fingerprint(st_)};
                    foxburrow::fp8w::save_async(wid, cap);
                }
                // The pool charges host_bytes() live, but nothing has asked it to
                // reconsider the budget since this entry appeared -- the same gap
                // trim_to_budget exists for with ComponentModel, whose master is also
                // built inside materialise(). `keep` protects the entry just built.
                fpool.trim_to_budget(&fp8_key);
                spdlog::info("[{}] UNet fp8: cached {:.1f} MiB of quantised weights in the "
                             "model pool — later loads skip the bf16 transfer and the "
                             "quantise ({})",
                             dev.str(), cap_bytes / (1024.0 * 1024.0), label_);
            }
        }

        install_fp8_calibration(**model, st_, dev, label_, bake_sig_);   // the snapshot the weights were quantised under

        // THE bf16 MASTER GOES. Keeping it would mean this model owns the weights TWICE
        // -- 4.9 GiB of bf16 nothing will read again beside the 3.2 GiB of fp8 that
        // replaced it -- in a pool whose whole job is to decide what is worth keeping.
        // The fp8 form is now this model's master, so materialise() takes the shell path
        // from here on and the bf16 slice is released to the checkpoint's own pool entry,
        // which can then be evicted like anything else.
        //
        // Safe because a burrow with a card that cannot do fp8 does not turn [sdxl] fp8
        // on: that is an operator decision, not something guessed here. Maltose's
        // 3090 Ti (sm_86) is the case in point.
        // The name the cold fill stamped on the slot: load_module_from_weights
        // uses tenant_override when set, else the weights bag's own label.
        const std::string bf16_tenant =
            !fill_tenant.empty() ? fill_tenant
            : (this->master() ? this->master()->label() : std::string{});
        if (auto swapped = fp8_master_of(fp8_key)) {
            this->set_master(swapped);
            spdlog::info("[{}] UNet fp8: bf16 master released — the fp8 form IS the "
                         "master now ({})", dev.str(), label_);

            // REALLOC INTO A RIGHT-SIZED SLOT.
            //
            // The module in hand was loaded BF16 and quantised in place, so it
            // still sits in the span the bf16 LAYOUT asked for: the arena carved
            // a 4898 MiB slot and a slot keeps its span for the life of the
            // tenancy. Roughly 1513 MiB of that is still-live conv/norm/embedding
            // weights; the 1692 MiB of fp8 that replaced the linears was
            // allocated elsewhere. So the slot cannot merely be released -- real
            // tensors are in it -- and it cannot shrink.
            //
            // Measured on the 5090 across ten checkpoints: three UNet slots at
            // 4898 MiB each consumed 14.7 GiB of a 12800 MiB weights band and
            // capped the card at THREE resident UNets, where fp8-sized slots fit
            // four or five. Every model pays it once, forever, on its first load.
            //
            // Quantising on the HOST would avoid the bf16 load entirely but is
            // the wrong trade (owner): these CPUs are power-capped and a 3.5 GB
            // CPU quantise is far slower than the GPU one. So quantise on the
            // GPU as above, then REALLOC -- drop this module and rebuild it from
            // the fp8 master through the shell path, which asks the arena for the
            // fp8 layout and gets a 3206 MiB slot.
            //
            // ORDER IS LOAD-BEARING: the old module is released BEFORE the new
            // load, so the peak is max(4898, 3206) rather than their sum. Holding
            // both would need 8.1 GiB transiently and would OOM a 12 GiB card.
            // Costs one extra H2D of 3.2 GiB on a model's FIRST load and nothing
            // ever again.
            // RELEASE THE BF16 SLOT, or this is strictly worse than doing
            // nothing. Dropping the module frees its TENSORS, but the slot keeps
            // its span under the tenant name commit_fill stamped on it -- and
            // reap_free_slots only reaps an UNOCCUPIED slot. Without this the
            // card ends up carrying BOTH the dead 4898 MiB slot and the new
            // 3206 MiB one: measured, cuda:1 fell from 9 resident labels to 2.
            //
            // Safe here in a way it is NOT after a bare promote: the whole
            // module is gone, so nothing points into that span any more. The
            // tenant is the BF16 bag's label (load_module_from_weights names the
            // slot from weights.label()), captured before set_master swapped it.
            model.reset();
            if (auto* arena = fb::FbCudaAllocator::instance().arena(dev.index())) {
                // OWNER RELEASE (r3 F4): the module was reset() two lines up,
                // so this caller PROVES the bytes are unreferenced — and the
                // bf16 slot is fresh_unpinned on first load (its tenancy is
                // adopted under the fp8 name, never this one), so the default
                // veto refused exactly the release this block exists for and
                // orphaned a ~4.9 GiB slot per fp8 cold load.
                if (!bf16_tenant.empty()
                    && arena->evict_tenant(bf16_tenant, /*owner_release=*/true))
                    spdlog::info("[{}] UNet fp8: released the bf16-sized slot '{}'",
                                 dev.str(), bf16_tenant);
                (void)arena->reap_free_slots();
            }
            model = std::make_shared<SDXLUNet>();
            for_each_promotable_linear(**model, st_.fp8_protect_ffn_down,
                [&](foxburrow::nn::LinearImpl& l) {
                    l.prepare_fp8_shell(st_.fp8_per_channel);
                });
            arena_tenant = fill_tenant.empty() ? swapped->label() : fill_tenant;
            load_module_from_weights(*model, *swapped, dev, dtype_, "UNet(fp8realloc)",
                                     fill_tenant);
            for_each_promotable_linear(**model, st_.fp8_protect_ffn_down,
                [&](foxburrow::nn::LinearImpl& l) {
                    l.set_fp8_act_headroom(st_.fp8_act_headroom);
                    l.set_fp8_calib_forwards(st_.fp8_calib_forwards);
                    if (st_.fp8_dynamic_act) l.set_fp8_dynamic_act(true);
                });
            install_fp8_calibration(**model, st_, dev, label_, bake_sig_);
            spdlog::info("[{}] UNet fp8: realloc'd into the fp8 layout — the bf16-sized "
                         "slot is released ({})", dev.str(), label_);
        }
    }

    const auto after = allocated_bytes_on(dev);
    const std::size_t delta_bytes  = (after > before) ? (after - before) : 0;
    const std::size_t module_bytes = resident_module_bytes(**model, dev);
    const std::size_t measured     = std::max(delta_bytes, module_bytes);

    if (dev.is_cuda() && measured > 0) {
        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (load_ms > 0.5) {
            const int sw = PcieTopology::instance().switch_of(dev.index());
            broker_instance().add_switch_sample(
                sw, static_cast<double>(measured) / load_ms, /*dirty=*/false);
        }
    }

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] loaded UNet ({}) in {} ms ({:.1f} MiB)",
                 dev.str(), label_, ms, measured / (1024.0 * 1024.0));

    DeviceCopy copy(model, measured);
    if (g.has_residency()) {
        ComponentTenancy re;
        re.family         = "sdxl";
        re.subkind        = "unet";
        // ONE NAME FOR ONE SET OF BYTES. Empty here would re-derive
        // "<checkpoint>.unet" and diverge from the slot again; see arena_tenant
        // above. Falls back to the derived form only if no load path ran.
        if (!arena_tenant.empty()) re.tenant = arena_tenant;
        re.label          = label_;
        re.bytes          = measured;
        // A baked variant is NOT the clean weights, so it must not share the
        // clean payload -- the eviction planner groups by payload and would
        // believe dropping one frees both. Clean keeps the raw checkpoint
        // payload so existing §7.6.2 content matching is unchanged.
        re.payload        = bake_sig_.empty()
                          ? unet_payload_
                          : payload_hash_of(unet_payload_.digest.hex() +
                                            ":bake:" + bake_sig_);
        re.evict_priority = evict_priority_;
        std::weak_ptr<SDXLUNet> weak = model;
        // weak_from_this(), not `this` — the pool can now reap a master, so a raw
        // capture would leave this hook calling into freed memory.
        std::weak_ptr<ModelBase> wself = this->weak_from_this();
        re.unload = [weak, wself, idx = g.cuda_index()]() -> bool {
            auto sp = weak.lock();
            if (!sp) return true;
            auto self = wself.lock();
            if (!self) return true;   // master reaped; the copy went with it
            // ONE NAMED TEST — see ModelBase::holders_on. Was an open-coded
            // inner-refcount comparison, one of six.
            if (Gpus::initialised() &&
                self->holders_on(Gpus::instance().card(idx)) > 0) return false;
            // Report what drop_copy ACTUALLY did. `false` here means the copy is
            // not published yet -- materialise() registers this Entry as its last
            // act and on() publishes only afterwards -- so the ledger must
            // DECLINE and retry rather than erase an Entry whose token is about
            // to be stamped onto a copy that will then be unreclaimable forever.
            return self->drop_copy_idx(idx);
        };
        copy.set_token(g.register_model(std::move(re)));
    }
    // THE WRITER FENCE, RECORDED HERE — where the write happened (round-6
    // audit). Model::ensure_locked_ publishes this copy and wakes waiters
    // BEFORE copy_on returns to the loading lane, so a fence recorded by the
    // getter afterwards (past a host-syncing checksum) came after peers had
    // already passed fence_acquire and ordered nothing; torn-read safety
    // rested on every load path happening to host-sync. Recorded on the
    // CURRENT stream (the loading lane's) on the copy's own mutation mutex,
    // the very shared_ptr every later handout carries. No locks held here.
    publish_writer_fence(copy.mutation_mu_ptr(), g.device());
    return copy;
}

// See ClipStore::get_or_produce -- same move into ModelPool, same reasoning.
std::shared_ptr<UnetModel> UnetStore::get_or_produce(
    const ContentKey& key, const std::string& label, c10::ScalarType dtype,
    double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
    const UnetModel::BakeStack& bake_stack, const std::string& bake_sig)
{
    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        return std::make_shared<UnetModel>(key, label, dtype, evict_priority, ckpt,
                                           bake_stack, bake_sig);
    });
    auto m = std::dynamic_pointer_cast<UnetModel>(base);
    if (!m) {
        throw std::runtime_error("unet-store: key collision on " + key.describe() +
                                 " -- a master of another component type already "
                                 "owns this key");
    }
    return m;
}

// Bake subkind when a stack is merged in, so the master types as
// "<family>-bakes" and picks up that type's evict_priority -- the pool's
// expression of Cache<T>'s `ephemeral=true` (baked variants go before clean).
ContentKey sdxl_checkpoint_pool_key(ModelFamily family,
                                    const std::filesystem::path& base_path,
                                    const std::string& bake_sig) {
    ContentKey k;
    k.ref  = ModelRef{family,
                      bake_sig.empty() ? ModelSubkind::Unknown : ModelSubkind::Bake,
                      base_path.stem().string()};
    k.hash = payload_hash_of(content_tag(base_path) + ":ckpt:" + bake_sig);
    return k;
}

std::shared_ptr<const Checkpoint> load_checkpoint_pooled(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader)
{
    auto master = load_checkpoint_pooled_master(family, base_path, bake_sig, loader);
    if (!master) return nullptr;
    return static_cast<SdxlCheckpointModel*>(master.get())->checkpoint();
}

std::shared_ptr<ModelBase> load_checkpoint_pooled_master(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader)
{
    // Label stays the human-readable stem for both clean and baked variants --
    // warm_baked distinguishes them from the VALUE's baked_lora_sig, never from
    // the key, so synthesising a "<stem>#bake=<hex>" label would buy nothing and
    // add a place the wire format could drift.
    const ContentKey key = sdxl_checkpoint_pool_key(family, base_path, bake_sig);

    auto& pool = ModelCache::system().pool_for(key.type());

    // PRE-COMMIT the budget before producing. This is the one produce in the
    // tree that builds multi-GiB HOST bytes (a materialised bag; a bake takes
    // ~2.1 s), so it is the one where two concurrent cold loads of DIFFERENT
    // keys would each measure a budget neither had spent and overshoot by a
    // whole checkpoint. Every other master materialises onto the DEVICE and
    // charges the pool nothing, so reserving there would promise bytes that
    // never arrive.
    //
    // The file size is the estimate: it is what the bag is built FROM, it is
    // free to read (the path is already in hand), and it is the honest
    // direction to be wrong in — over-reserving briefly costs an eviction,
    // under-reserving costs the overshoot this exists to prevent. The real,
    // measured bytes replace it at insert; this is only a placeholder for the
    // produce window.
    // ONLY ON A MISS. reserve_host EVICTS to make room, so reserving
    // unconditionally could evict the very master the next line is about to
    // return -- turning a warm hit into a cold multi-GiB reload, under exactly
    // the pressure where that hurts most, and churning the pool on every
    // repeat request for a checkpoint it already holds.
    //
    // The probe races (a peer can produce or evict in the gap), and both
    // outcomes are benign: a reservation that turns out unnecessary and is
    // released a moment later, or a produce that admits itself through
    // evict_to_fit_ at insert as it always did. get() does not bump LRU, so
    // probing cannot distort recency either.
    ModelPool::HostReservation hold;
    // MISS PATH → meter it. Both the producer's multi-second disk read/bake AND a peer's
    // single-flight WAIT on that produce used to bill as the calling stage's pure compute —
    // three concurrent sdxl_text_encode rows billed 38.9-41.4 s of "compute" with every overlay 0,
    // all parked behind one cold checkpoint produce. A scope here bills that time as
    // LOAD_CHECKPOINT (real duration, model = the checkpoint stem) and out of stage compute; a
    // nested LoraBakeScope in the bake producer still splits its own rows via nested-exclusion.
    // Warm hits skip this entirely (get() below returns), so no per-job row spam. The probe races
    // a peer's insert benignly: worst case is a short LOAD_CHECKPOINT row for a near-zero wait.
    std::optional<ComponentLoadScope> miss_scope;
    if (!pool.get(key)) {
        miss_scope.emplace(StageKind::LOAD_CHECKPOINT, base_path.stem().string());
        std::error_code ec;
        const auto file_bytes = std::filesystem::file_size(base_path, ec);
        hold = pool.reserve_host(ec ? 0 : static_cast<std::size_t>(file_bytes));
    }

    auto master = pool.get_or_produce_gated(
        key, [&](ModelPool::GateRelease release) -> std::shared_ptr<ModelBase> {
            // PROBE-TO-GATE EVICTION WINDOW: the probe above said HIT (no
            // miss_scope), but the entry was evicted before the gate and THIS
            // caller is now the producer of a full cold load — without a
            // scope it billed as stage compute with every overlay 0. Open one
            // here, covering the produce itself. Residual: a caller in the
            // same window who is NOT the producer waits on the single-flight
            // gate unmetered — rarer still (needs the eviction AND a
            // concurrent producer), and a scope cannot be opened
            // retroactively around a wait that already happened.
            std::optional<ComponentLoadScope> cold_scope;
            if (!miss_scope)
                cold_scope.emplace(StageKind::LOAD_CHECKPOINT,
                                   base_path.stem().string());
            const auto t_read0 = std::chrono::steady_clock::now();
            auto ck = loader(std::move(release));
            // ONE SAMPLE PER REAL READ into the cold-read ETA ring, whoever
            // triggered it (a job's prep, a claim kick, a map prefetch). The
            // clean load is the disk read; a bake producer's time is the merge,
            // so it is not a read sample (its nested clean load records its own).
            if (bake_sig.empty()) {
                std::error_code ec2;
                const auto fb = std::filesystem::file_size(base_path, ec2);
                note_cold_checkpoint_read(
                    ec2 ? 0 : static_cast<std::size_t>(fb),
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_read0).count());
            }
            // DROP THE PRE-COMMIT NOW, before the insert charges the real bytes.
            //
            // The reservation exists to stop two concurrent cold produces from
            // both measuring a budget neither has spent. Once THIS produce has
            // its bytes, its own reservation has done its job -- and holding it
            // across the insert makes evict_to_fit_ count this checkpoint TWICE
            // (once as pending_, once as `incoming`), evicting roughly 2x the bag
            // it needed to. The bake path nests these, which made it 3x.
            //
            // Peers' reservations stay in pending_, which is the part that
            // actually matters.
            hold = ModelPool::HostReservation{};
            return std::make_shared<SdxlCheckpointModel>(key, std::move(ck));
        });
    return master;
}

UnetStore& unet_store() {
    static UnetStore inst;
    return inst;
}

ClipStore<CLIPLEncoder>& clip_l_store() {
    static ClipStore<CLIPLEncoder> inst;
    return inst;
}
ClipStore<CLIPGEncoder>& clip_g_store() {
    static ClipStore<CLIPGEncoder> inst;
    return inst;
}

}  // namespace foxburrow
