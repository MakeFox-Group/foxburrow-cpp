#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/residency.hpp"    // component_tenant

#include "foxburrow/content_digest.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"        // resident_module_bytes
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (LOAD_BGREMOVE timing)

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <set>

namespace foxburrow {

// The bgremover master. Same shape as the upscaler: one per weight file,
// held in the [cache-3] forever pool, with the per-card BiRefNet as a
// DeviceCopy underneath.
//
// The fixed BiRefNet architecture and preprocessing consume only the resolved
// model.safetensors. Bind its full digest to the descriptor used by the loader.
class BgremoverModel final : public Model<LoadedBiRefNet> {
public:
    // `pinned` is a PREDICATE over the target card, not a bool snapshot —
    // identical reasoning to UpscalerModel. A snapshot froze the state sampled
    // at the first get(), the pool producer does not re-run on a hit, and the
    // ContentKey is device-independent while the pin set is keyed name|device:
    // so a pin registered later never landed, an evict/reload came back
    // unpinned, and a master first created pinned for one card registered
    // pinned=true on another.
    using PinPredicate = std::function<bool(int cuda_index)>;
    BgremoverModel(ContentKey key, FileContentIdentity source, std::string label,
                   c10::ScalarType dtype, PinPredicate pinned)
        : Model<LoadedBiRefNet>(std::move(key)), source_(std::move(source)),
          label_(std::move(label)), dtype_(dtype), pinned_(std::move(pinned)) {}

    // host_bytes() now comes from Model<LoadedBiRefNet>'s default: master_.bytes().

    // PHASE A (plan §2/§6): read the weights ONCE into the host master, in the
    // dtype the device will want, then let the file go. Called by the POOL
    // PRODUCER -- ModelPool charges resident_ from host_bytes() at INSERT, so
    // filling lazily in materialise() would insert the master at zero bytes and
    // its budget would never be enforced.
    //
    // BiRefNet's architecture is FIXED (build_birefnet default-constructs
    // BiRefNet()), so unlike the upscaler there is no config to capture -- phase
    // B just constructs and pours. Building a throwaway CPU model here rather
    // than reading the safetensors by hand is deliberate: it reuses
    // load_state_dict_with_prefix's exact name mapping and missing/unused
    // accounting, so the master cannot diverge from what the loader would
    // produce.
    void produce_host_master() {
        if (master()) return;
        LoadedBiRefNet cpu = build_birefnet(source_.path, torch::kCPU, dtype_, source_.version);
        // dtype_ here so load_into takes its matched-dtype fast path (one
        // staged byte copy) instead of converting per tensor on every card.
        auto w = std::make_shared<Weights>(label_, /*prefix=*/"",
                                           dtype_, /*home_node=*/-1);
        auto stash = [&](auto named) {
            for (const auto& kv : named)
                w->insert(kv.key(), kv.value().detach().contiguous());
        };
        stash(cpu.model->named_parameters());
        stash(cpu.model->named_buffers());
        w->finalize();
        set_master(std::move(w));
    }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(alloc_owner_ref());
        // WEIGHTS lifetime + NAMED tenant, exactly like component_model's
        // materialise — and for the same measured reasons. Without the
        // lifetime these ~GB of BiRefNet weights inherited the enclosing
        // stage's TRANSIENT lifetime; without the tenant the h2d staged them
        // as '<unnamed>' and residency's pin found nothing to protect. Under
        // the banded arena that meant rare recycling (two blank outputs
        // 2026-08-25); under VMM transient spans are reclaimed at every
        // stage boundary, so EVERY bgremove after the first ran over
        // clobbered weights and produced a 100%-transparent alpha while
        // reporting success (all outputs blank from carbo's first VMM boot
        // 2026-08-26 06:26 until this fix).
        fb::LifetimeScope     _fb_weights(fb::Lifetime::Weights);
        fb::WeightTenantScope _fb_tenant(component_tenant(label_, "birefnet"));
        const torch::Device dev = g.device();
        spdlog::info("bgremover: loading '{}' on {}", label_, dev.str());
        ComponentLoadScope load_scope(StageKind::LOAD_BGREMOVE, stage_model_or(label_));
        TORCH_CHECK(master(),
                    "bgremover '", label_, "': host master is absent -- "
                    "produce_host_master() did not run before materialise");

        // PHASE B: construct the fixed shape, then pour the master in. No disk,
        // no parse, no dtype conversion -- every copy_ below is a straight H2D.
        // build_birefnet_structure, NOT `BiRefNet(); to(dev,dtype)`. Module::to
        // casts integer buffers too, so the Swin relative_position_index must be
        // restored to int64 -- open-coding construction here dropped that and
        // produced the documented "gather(): Expected dtype int32/int64"
        // explosion inside WindowAttention on the first bgremove.
        auto loaded = std::make_shared<LoadedBiRefNet>();
        loaded->model = build_birefnet_structure(dev, dtype_);
        // Weights::load_into, NOT a hand-rolled copy_ loop: it DMAs through
        // PinnedStagingRing::copy_h2d and reports missing/unused, so a master
        // that disagrees with its module says so rather than half-filling it.
        {
            torch::NoGradGuard ng;
            const auto st = master()->load_into(*loaded->model, dev, dtype_);
            TORCH_CHECK(st.missing.empty(),
                        "bgremover '", label_, "': host master is missing ",
                        st.missing.size(), " tensor(s), first '",
                        st.missing.front(), "' -- phase A and phase B disagree "
                        "about the module's shape");
        }
        loaded->model->eval();
        loaded->bytes = resident_module_bytes(*loaded->model, dev);
        const std::size_t footprint = loaded->bytes;

        DeviceCopy copy(loaded, footprint);
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family  = "bgremover";
            re.subkind = "birefnet";
            re.label   = label_;
            re.pinned_by_policy = pinned_ && pinned_(g.cuda_index());
            re.bytes   = footprint;
            re.payload = key().hash;
            // Must RELEASE, not merely report. The registry drops its Entry
            // when the hook returns true, so without drop_copy() the DeviceCopy
            // stays resident with nothing accounting for its bytes -- the
            // ledger reports memory freed that is still allocated.
            std::weak_ptr<LoadedBiRefNet> weak = loaded;
            // weak_from_this(), not `this` — the pool can now reap a master, so a
            // raw capture would leave this hook calling into freed memory.
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload  = [weak, wself, idx = g.cuda_index()]() -> bool {
                auto self = wself.lock();
                if (!self) return true;   // master reaped; the copy went with it
                // ONE NAMED TEST — see ModelBase::holders_on.
                if (Gpus::initialised() &&
                    self->holders_on(Gpus::instance().card(idx)) > 0) return false;
                // Propagate the real outcome — see Model::drop_copy. `false`
                // means the copy is not published yet, so declining is correct.
                return self->drop_copy_idx(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        return copy;
    }

private:
    FileContentIdentity source_;
    std::string           label_;
    c10::ScalarType       dtype_;
    PinPredicate          pinned_;
};


namespace {

std::string make_key(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

// Resolve <root>/<name>/model.safetensors. Returns empty path if not found.
std::filesystem::path resolve(const std::vector<std::filesystem::path>& dirs,
                              const std::string& name)
{
    namespace fs = std::filesystem;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        auto cand = d / name / "model.safetensors";
        if (fs::exists(cand, ec)) return cand;
    }
    return {};
}

}  // namespace

void BgremoverCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> BgremoverCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> BgremoverCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(meta_mu_);
    std::set<std::string> uniq;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (auto& de : fs::directory_iterator(d, ec)) {
            std::error_code ec2;
            if (!de.is_directory(ec2)) continue;
            auto w = de.path() / "model.safetensors";
            if (fs::exists(w, ec2)) {
                uniq.insert(de.path().filename().string());
            }
        }
    }
    return {uniq.begin(), uniq.end()};
}

std::shared_ptr<LoadedBiRefNet> BgremoverCache::get(const std::string& name, torch::Device device,
                                   c10::ScalarType dtype)
{
    // Snapshot the discovery dirs for this load (the producer runs out of our
    // lock; dirs_ is our state under meta_mu_). The pin state is NOT snapshotted
    // — see pin_pred below.
    std::vector<std::filesystem::path> dirs_snapshot;
    {
        std::shared_lock lk(meta_mu_);
        dirs_snapshot = dirs_;
    }
    // LIVE pin predicate rather than a snapshot: the master outlives this call
    // and is reused across cards and across evict/reload cycles.
    BgremoverModel::PinPredicate pin_pred =
        [this, name](int cuda_index) {
            const std::string kk = make_key(name, torch::Device(torch::kCUDA, cuda_index));
            std::shared_lock lk(meta_mu_);
            return pinned_.count(kk) > 0;
        };

    // Resolve up front so a missing model throws before we touch the load lock.
    auto path = resolve(dirs_snapshot, name);
    if (path.empty()) {
        throw std::runtime_error("bgremover not found: '" + name +
            "' (checked " + std::to_string(dirs_snapshot.size()) + " dir(s))");
    }

    auto& gpu = Gpus::instance().card(device.index());
    const auto source = file_content_identity(path);
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Bgremover, name};
    key.hash = payload_hash_of(source.sha256 + ":" + std::string(to_string(key.ref.subkind)));

    // §6: produce opens, converts, closes. Filling the host master HERE (inside
    // the producer) rather than on first materialise is what lets ModelPool
    // charge resident_ correctly -- it reads host_bytes() at INSERT. Gated,
    // since this is the multi-hundred-MiB disk read; get_or_produce is
    // single-flight per key, so exactly one thread runs it.
    auto master = ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> {
            auto m = std::make_shared<BgremoverModel>(key, source, name, dtype, pin_pred);
            auto gate_token = model_loader_gate().acquire();
            m->produce_host_master();
            return m;
        });
    // copy_on, not on(): the returned LoadedBiRefNet is copied out of a reference
    // into the master's map, and an eviction can erase that node the instant on()
    // releases its lock. Taking the DeviceCopy first keeps the module alive across
    // the read.
    return master->copy_on(gpu).ptr_as<LoadedBiRefNet>();   // owning: see the header
}

// ---------- Residency + pinning ----------

std::size_t BgremoverCache::bytes_on_device(torch::Device device) const {
    // The registry is the one residency answer now, rather than a parallel map
    // that has to be kept in step with it.
    std::size_t n = 0;
    for (const auto& e : Gpus::instance().card(device.index()).residency_snapshot())
        if (e.family == "bgremover") n += e.bytes;
    return n;
}

void BgremoverCache::pin_model(const std::string& name, torch::Device device) {
    const std::string k = make_key(name, device);
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(k);
    }
    // Pin whatever is resident; a not-yet-loaded model picks it up at
    // materialise() by ASKING pinned_ through the model's pin predicate — which
    // also covers a pin registered after the master exists, a reload after an
    // eviction, and a pin that applies to only one card. The bool the model used
    // to carry was frozen at first construction and did none of those.
    Gpu& card = Gpus::instance().card(device.index());
    for (const auto& e : card.residency_snapshot())
        if (e.family == "bgremover" && e.label == name) card.pin_model(e.token, true, /*policy=*/true);
}

bool BgremoverCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

BgremoverCache& global_bgremover_cache() {
    static BgremoverCache inst;
    return inst;
}

}  // namespace foxburrow
