#include "foxburrow/sdxl_components.hpp"

#include "foxburrow/broker.hpp"          // §7.6.4 bandwidth-ledger feed
#include "foxburrow/model_cache.hpp"     // ModelPool / ModelCache
#include "foxburrow/gpus.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/module_load.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/vram_ledger.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include "foxburrow/lora.hpp"

#include <algorithm>
#include <chrono>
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
    constexpr bool kIsL = std::is_same_v<Encoder, CLIPLEncoder>;
    constexpr const char* kName  = kIsL ? "CLIP-L" : "CLIP-G";
    const StageKind       kStage = kIsL ? StageKind::LOAD_CLIP_L : StageKind::LOAD_CLIP_G;

    const torch::Device dev = g.device();
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[{}] loading {} ({})", dev.str(), kName, label_);
    ComponentLoadScope load_scope(kStage, stage_model_or(label_));

    if (!this->master()) {
        throw std::runtime_error(std::string("ClipModel::materialise: no host weights bound for ")
                                 + kName);
    }
    const Weights& weights = *this->master();

    auto model = std::make_shared<Encoder>();
    const auto before = allocated_bytes_on(dev);
    load_module_from_weights(*model, weights, dev, dtype_, kName);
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
    if (g.has_ledger()) {
        ledger::Entry re;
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
    return copy;
}

template <class Encoder>
std::shared_ptr<ClipModel<Encoder>> ClipStore<Encoder>::get_or_produce(
    const ContentKey& key, const std::string& label, c10::ScalarType dtype,
    double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
    const char* subkind)
{
    std::lock_guard<std::mutex> lk(mu_);
    auto it = models_.find(key);
    if (it != models_.end()) return it->second;
    auto m = std::make_shared<ClipModel<Encoder>>(key, label, dtype, evict_priority,
                                                  ckpt, subkind);
    models_.emplace(key, m);
    return m;
}

template <class Encoder>
void ClipStore<Encoder>::drop(const ContentKey& key)
{
    std::lock_guard<std::mutex> lk(mu_);
    models_.erase(key);
}

namespace {
// True iff this master is pure HOST BALLAST: nobody outside the store holds it,
// and it has no device copy on any card. Its only remaining cost is the pins it
// carries (the checkpoint bag, and for a UNet every LoRA file in its bake stack).
//
// `store_refs` is how many references the store itself accounts for at the call
// site — the map's own, plus any local the caller is holding to make this test.
bool is_host_ballast(const std::shared_ptr<ModelBase>& m, long store_refs) {
    if (!m || m.use_count() != store_refs) return false;   // still in use
    if (!Gpus::initialised()) return true;
    for (const Gpu* g : Gpus::instance().all())
        if (g && m->resident_on(*g)) return false;
    return true;
}
}  // namespace

template <class Encoder>
std::size_t ClipStore<Encoder>::sweep_unreferenced()
{
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t n = 0;
    for (auto it = models_.begin(); it != models_.end(); ) {
        // 2 = the map's reference + `base`.
        std::shared_ptr<ModelBase> base = it->second;
        if (is_host_ballast(base, 2)) { it = models_.erase(it); ++n; }
        else                          { ++it; }
    }
    return n;
}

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

DeviceCopy UnetModel::materialise(Gpu& g)
{
    const torch::Device dev = g.device();
    const auto t0 = std::chrono::steady_clock::now();
    spdlog::info("[{}] loading UNet ({})", dev.str(), label_);
    ComponentLoadScope load_scope(StageKind::LOAD_UNET, stage_model_or(label_));

    if (!this->master()) throw std::runtime_error("UnetModel::materialise: no host weights bound");

    auto model = std::make_shared<SDXLUNet>();
    const auto before = allocated_bytes_on(dev);
    load_module_from_weights(*model, *this->master(), dev, dtype_, "UNet");

    if (!bake_stack_.empty()) {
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
        if (g.has_ledger()) {
            const std::size_t avail = g.available_bytes();
            const std::size_t hdr = (avail > kMargin) ? (avail - kMargin) : (avail / 2);
            budget = std::clamp<std::size_t>(hdr, kFloor, kCap);
        }
        const auto b0 = std::chrono::steady_clock::now();
        const int n = foxburrow::bake_module_inplace(
            **model, "lora_unet_", bake_stack_, dev, budget);
        const auto bms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - b0).count();
        spdlog::info("[{}] resident-baked {} UNet module(s) from {} LoRA(s) in {} ms "
                     "(staging budget {:.0f} MiB, sig={})",
                     dev.str(), n, bake_stack_.size(), bms,
                     budget / (1024.0 * 1024.0), bake_sig_);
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
    if (g.has_ledger()) {
        ledger::Entry re;
        re.family         = "sdxl";
        re.subkind        = "unet";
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
    return copy;
}

std::shared_ptr<UnetModel> UnetStore::get_or_produce(
    const ContentKey& key, const std::string& label, c10::ScalarType dtype,
    double evict_priority, const std::shared_ptr<const SDXLCheckpoint>& ckpt,
    const UnetModel::BakeStack& bake_stack, const std::string& bake_sig)
{
    std::lock_guard<std::mutex> lk(mu_);
    auto it = models_.find(key);
    if (it != models_.end()) return it->second;
    auto m = std::make_shared<UnetModel>(key, label, dtype, evict_priority, ckpt,
                                         bake_stack, bake_sig);
    models_.emplace(key, m);
    return m;
}

std::size_t UnetStore::sweep_unreferenced()
{
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t n = 0;
    for (auto it = models_.begin(); it != models_.end(); ) {
        std::shared_ptr<ModelBase> base = it->second;   // 2 = map's ref + this one
        if (is_host_ballast(base, 2)) { it = models_.erase(it); ++n; }
        else                          { ++it; }
    }
    return n;
}

namespace {
// Bake subkind when a stack is merged in, so the master types as
// "<family>-bakes" and picks up that type's evict_priority -- the pool's
// expression of Cache<T>'s `ephemeral=true` (baked variants go before clean).
ContentKey checkpoint_key(ModelFamily family,
                          const std::filesystem::path& base_path,
                          const std::string& bake_sig) {
    ContentKey k;
    k.ref  = ModelRef{family,
                      bake_sig.empty() ? ModelSubkind::Unknown : ModelSubkind::Bake,
                      base_path.stem().string()};
    k.hash = payload_hash_of(content_tag(base_path) + ":ckpt:" + bake_sig);
    return k;
}
}  // namespace

std::shared_ptr<const Checkpoint> load_checkpoint_pooled(
    ModelFamily                  family,
    const std::filesystem::path& base_path,
    const std::string&           bake_sig,
    const SdxlCheckpointLoader&  loader)
{
    // Label stays the human-readable stem for both clean and baked variants --
    // warm_baked distinguishes them from the VALUE's baked_lora_sig, never from
    // the key, so synthesising a "<stem>#bake=<hex>" label would buy nothing and
    // add a place the wire format could drift.
    const ContentKey key = checkpoint_key(family, base_path, bake_sig);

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
    if (!pool.get(key)) {
        std::error_code ec;
        const auto file_bytes = std::filesystem::file_size(base_path, ec);
        hold = pool.reserve_host(ec ? 0 : static_cast<std::size_t>(file_bytes));
    }

    auto master = pool.get_or_produce_gated(
        key, [&](ModelPool::GateRelease release) -> std::shared_ptr<ModelBase> {
            return std::make_shared<SdxlCheckpointModel>(key, loader(std::move(release)));
        });
    if (!master) return nullptr;
    return static_cast<SdxlCheckpointModel*>(master.get())->checkpoint();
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
