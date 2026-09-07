#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/residency.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"

#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_ESRGAN timing)

#include <spdlog/spdlog.h>

#include <algorithm>
#include <set>

namespace foxburrow {

// The upscaler master. One per file, held in the [cache-3] forever pool; the
// per-card RRDBNet is a DeviceCopy underneath it.
//
// host_bytes() is 0 on purpose. The .pth is a pickle, not safetensors, and
// build_rrdbnet_from_pth reads and discards it -- there is no retained host-side
// materialisation to budget for. What the pool is really holding here is the
// IDENTITY plus the device copies hanging off it, which is exactly the thing
// that was missing: before this there was no host cache for upscalers at all
// and every cold miss re-read the file.
class UpscalerModel final : public Model<RRDBNet> {
public:
    // `pinned` is a PREDICATE over the target card, not a bool snapshot.
    //
    // A snapshot froze the pin state sampled at the FIRST get_slot into the
    // master, and the pool producer does not re-run on a hit — so a pin
    // registered afterwards never reached a copy materialised later, and a
    // model that was evicted and reloaded came back unpinned. The ContentKey is
    // device-independent while the pin set is keyed name|device, so the frozen
    // flag also leaked sideways: a master first created pinned for cuda:0
    // registered pinned=true on cuda:1.
    using PinPredicate = std::function<bool(int cuda_index)>;
    UpscalerModel(ContentKey key, FileContentIdentity source,
                  std::string label, PinPredicate pinned)
        : Model<RRDBNet>(std::move(key)),
          source_(std::move(source)), label_(std::move(label)), pinned_(std::move(pinned)) {}

    // host_bytes() now comes from Model<RRDBNet>'s default -- master_.bytes().

public:
    // PHASE A (plan §2/§6): read the source ONCE into the host master, then let
    // the file go. Post-math means final dtype here, so a materialise is a
    // memcpy: the .pth is fp32 and the device wants fp16, and converting on
    // every card every time is exactly the work this master exists to remove.
    //
    // Called by the POOL PRODUCER, not by materialise: ModelPool charges
    // resident_ from host_bytes() at insert, so filling later would insert the
    // master at 0 bytes and its budget would never be enforced.
    //
    // Channels-last is deliberately NOT baked in here. It is a DEVICE layout,
    // and HostWeights holds standard-contiguous tensors so one master serves
    // every card regardless of what layout each wants; the permute after upload
    // is trivial next to a re-read plus a re-convert.
    void produce_host_master() {
        if (master()) return;
        RRDBNet net = build_rrdbnet_from_pth(source_.path, source_.version);   // CPU fp32
        // Capture the architecture so phase B can rebuild without the file.
        arch_ = Arch{net->scale_, net->num_feat_,
                     static_cast<int>(net->body->size()), net->num_grow_ch_};
        // Post-math: stored at the dtype the device wants, so load_into's
        // matched-dtype fast path is a single staged byte copy rather than a
        // per-tensor CPU convert.
        auto w = std::make_shared<Weights>(label_, /*prefix=*/"",
                                           torch::kHalf, /*home_node=*/-1);
        auto stash = [&](auto named) {
            for (const auto& kv : named)
                w->insert(kv.key(), kv.value().detach().to(torch::kHalf).contiguous());
        };
        stash(net->named_parameters());
        stash(net->named_buffers());
        w->finalize();
        set_master(std::move(w));
    }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(alloc_owner_ref());
        // WEIGHTS lifetime + NAMED tenant — same hole, same fix as the
        // bgremover (see bgremover_cache.cpp): without these the ESRGAN
        // weights load as anonymous TRANSIENT bytes that VMM reclaims at
        // stage boundaries out from under the retained DeviceCopy.
        fb::LifetimeScope     _fb_weights(fb::Lifetime::Weights);
        // "rrdbnet" to MATCH the ComponentTenancy row's subkind below — the
        // arena slot is named by this tenant string and pin_tenant looks it
        // up by the row's derivation; a mismatch re-creates the unprotected
        // state with extra steps.
        fb::WeightTenantScope _fb_tenant(component_tenant(label_, "rrdbnet"));
        const torch::Device dev = g.device();
        // Time the cold load as its own LOAD_ESRGAN row so it is not folded
        // into the ESRGAN stage. No-op outside a stage run (e.g. prewarm).
        ComponentLoadScope load_scope(StageKind::LOAD_ESRGAN, label_);
        // The producer installed this. Absent means the master was published
        // without its weights, and pouring garbage into a module would be far
        // harder to diagnose than saying so here.
        TORCH_CHECK(master(),
                    "upscaler '", label_, "': host master is absent -- "
                    "produce_host_master() did not run before materialise");

        // PHASE B: build the shape, then pour the master in. No disk, no parse,
        // no dtype conversion -- every tensor below is already what the card
        // wants, so each copy_ is a straight H2D.
        auto net = std::make_shared<RRDBNet>(
            arch_.scale, 3, 3, arch_.num_feat, arch_.num_block, arch_.num_grow_ch);
        (*net)->to(dev);
        (*net)->to(torch::kHalf);
        (*net)->eval();
        // Weights::load_into, NOT a hand-rolled copy_ loop: it DMAs through
        // PinnedStagingRing::copy_h2d (a copy_ loop bypasses the pinned staging
        // ring, which is the path this master exists to make fast) and reports
        // missing/unused so a master that disagrees with its module says so
        // instead of silently half-filling it.
        {
            torch::NoGradGuard ng;
            const auto st = master()->load_into(**net, dev, torch::kHalf);
            TORCH_CHECK(st.missing.empty(),
                        "upscaler '", label_, "': host master is missing ",
                        st.missing.size(), " tensor(s), first '",
                        st.missing.front(), "' -- phase A and phase B disagree "
                        "about the module's shape");
        }
        if (dev.is_cuda()) {
            for (auto& kv : (*net)->named_parameters()) {
                if (kv.value().dim() == 4) {
                    kv.value().set_data(
                        kv.value().contiguous(at::MemoryFormat::ChannelsLast));
                }
            }
        }
        const std::size_t footprint = resident_module_bytes(**net, dev);

        DeviceCopy copy(net, footprint);
        // Register with the per-card ledger so eviction and /vram see it, and
        // stamp the token onto the copy -- that is what the callers' keep-sets
        // read. Residency is per-card, so the token belongs to the copy.
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family  = "upscaler";
            re.subkind = "rrdbnet";
            re.label   = label_;
            // Asked at MATERIALISE time, per card — see the ctor. This is the
            // config's "keep this upscaler resident on this card", which outlives
            // any one stage, so it lives on the tenancy rather than in a guard.
            re.pinned_by_policy = pinned_ && pinned_(g.cuda_index());
            re.bytes   = footprint;
            re.payload = key().hash;   // content identity, so two requests for the
                                       // same file share one entry rather than two
            // Must RELEASE, not merely report. The registry drops its Entry
            // when the hook returns true, so without drop_copy() the DeviceCopy
            // stays resident with nothing accounting for its bytes -- the
            // ledger reports memory freed that is still allocated.
            std::weak_ptr<RRDBNet> weak = net;
            // weak_from_this(), not `this` — the pool can now reap a master, so a
            // raw capture would leave this hook calling into freed memory.
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload  = [weak, wself, idx = g.cuda_index()]() -> bool {
                auto self = wself.lock();
                if (!self) return true;   // master reaped; the copy went with it
                // ONE NAMED TEST — see ModelBase::holders_on. Replaces
                // `weak.use_count() > 1`, which is the same question asked in a
                // way each site had to re-derive.
                if (Gpus::initialised() &&
                    self->holders_on(Gpus::instance().card(idx)) > 0) return false;
                // Propagate the real outcome — see Model::drop_copy. `false`
                // means the copy is not published yet, so declining is correct.
                return self->drop_copy_idx(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        spdlog::info("upscaler: loaded {} on {} (fp16, channels_last, {:.1f} MiB)",
                     label_, dev.str(), footprint / (1024.0 * 1024.0));
        return copy;
    }

private:
    // The ctor arguments phase B needs to rebuild the shape. Captured in phase A
    // while the file is open, because HostWeights holds WEIGHTS, not structure.
    struct Arch { int scale = 4, num_feat = 64, num_block = 23, num_grow_ch = 32; };

    FileContentIdentity source_;
    std::string           label_;
    PinPredicate          pinned_;
    Arch                  arch_{};
};


namespace {

bool is_upscaler_file(const std::filesystem::path& p) {
    const auto ext = p.extension().string();
    return ext == ".pth" || ext == ".pt" || ext == ".safetensors";
}

std::string key_of(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

}  // namespace

void UpscalerCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> UpscalerCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> UpscalerCache::available_names() const {
    std::shared_lock lk(meta_mu_);
    std::set<std::string> uniq;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!std::filesystem::exists(d, ec) || !std::filesystem::is_directory(d, ec)) continue;
        for (auto& de : std::filesystem::directory_iterator(d, ec)) {
            if (!de.is_regular_file() && !de.is_symlink()) continue;
            if (!is_upscaler_file(de.path())) continue;
            uniq.insert(de.path().stem().string());
        }
    }
    return {uniq.begin(), uniq.end()};
}

std::filesystem::path UpscalerCache::resolve(const std::string& name) const {
    std::shared_lock lk(meta_mu_);
    for (const auto& d : dirs_) {
        for (const char* ext : {".pth", ".pt", ".safetensors"}) {
            auto cand = d / (name + ext);
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) return cand;
        }
    }
    return {};
}

UpscalerSlot UpscalerCache::get_slot(const std::string& requested, torch::Device device) {
    // Graceful-fallback resolve runs IN FRONT of the cache get: resolve the
    // requested name to an installed, loadable (.pth/.pt) file, degrading to the
    // first installed upscaler if the requested one is missing/unsupported. Only
    // then does the load/register/publish bookkeeping run (in the template).
    std::string name = requested;
    auto path = resolve(name);
    if (path.empty() || (path.extension() != ".pth" && path.extension() != ".pt")) {
        std::string fb;
        std::filesystem::path fb_path;
        for (const auto& cand : available_names()) {
            auto cp = resolve(cand);
            if (!cp.empty() && (cp.extension() == ".pth" || cp.extension() == ".pt")) {
                fb = cand;
                fb_path = cp;
                break;
            }
        }
        if (fb.empty()) {
            std::size_t ndirs;
            { std::shared_lock lk(meta_mu_); ndirs = dirs_.size(); }
            throw std::runtime_error("upscaler not found: " + requested +
                " (checked " + std::to_string(ndirs) + " dir(s)); no "
                "installed .pth/.pt upscaler to fall back to");
        }
        if (fb != requested) {
            spdlog::warn("UpscalerCache: upscaler '{}' unavailable — falling back "
                         "to installed '{}'", requested, fb);
        }
        name = fb;
        path = fb_path;
    }

    // LIVE pin predicate, not a snapshot: the master outlives this call and is
    // reused across cards and across evict/reload cycles, so it must ask the
    // cache each time it materialises rather than carry whatever was true here.
    UpscalerModel::PinPredicate pin_pred =
        [this, name](int cuda_index) {
            const std::string kk = key_of(name, torch::Device(torch::kCUDA, cuda_index));
            std::shared_lock lk(meta_mu_);
            return pinned_.count(kk) > 0;
        };

    // The master lives in the [cache-3] forever pool: two files, ~134 MB on disk,
    // wanted constantly and cheap to hold. Before this it had NO host cache at
    // all -- build_rrdbnet_from_pth read the .pth from disk on every cold miss.
    //
    // The device copy is what the registry tracks, and its token is what the
    // callers' keep-sets use, so nothing above this line changes.
    auto& gpu = Gpus::instance().card(device.index());
    const auto source = file_content_identity(path);
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler, name};
    key.hash = payload_hash_of(source.sha256 + ":" + std::string(to_string(key.ref.subkind)));

    // §6: "Model<Module>::produce opens, converts, closes." The host master is
    // filled HERE, inside the producer, not lazily on first materialise --
    // ModelPool charges resident_ from host_bytes() at INSERT, so a master that
    // fills itself later is inserted at 0 bytes and its budget is never
    // enforced. (Measured exactly that: the entry read 31.9 MiB while the pool
    // total read 0.0 MiB.)
    //
    // Gated: this is the multi-MiB disk read, and model_loader_gate is what
    // bounds concurrent cold loads. get_or_produce is single-flight per key, so
    // exactly one thread runs this.
    auto master = ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> {
            auto m = std::make_shared<UpscalerModel>(key, source, name, pin_pred);
            auto gate_token = model_loader_gate().acquire();
            m->produce_host_master();
            return m;
        });

    UpscalerSlot out;
    // OWNING copy — on() returns a reference into the master's map and releases
    // its lock at return, so reading through it races an eviction erasing the node.
    const DeviceCopy copy = master->copy_on(gpu);
    out.net            = copy.as<RRDBNet>();
    out.registry_token = copy.token();
    out.tenant         = component_tenant(name, "rrdbnet");
    return out;
}

RRDBNet UpscalerCache::get(const std::string& name, torch::Device device) {
    return get_slot(name, device).net;
}

void UpscalerCache::pin_model(const std::string& name, torch::Device device) {
    const std::string k = key_of(name, device);
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(k);
    }
    // Pin whatever is already resident. A model not yet loaded picks the flag
    // up at materialise() by ASKING pinned_ through the model's pin predicate, so
    // pinning before OR after a load both work -- and, unlike the bool the model
    // used to carry, so does a pin registered after the master already exists, a
    // reload following an eviction, and a pin that applies to only one card.
    Gpu& card = Gpus::instance().card(device.index());
    for (const auto& e : card.residency_snapshot()) {
        if (e.family == "upscaler" && e.label == name) card.pin_model(e.token, true, /*policy=*/true);
    }
}

bool UpscalerCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(key_of(name, device)) > 0;
}

bool UpscalerCache::has(const std::string& name, torch::Device device) const {
    // Residency is the registry's answer now, not a parallel map that could
    // disagree with it.
    for (const auto& e : Gpus::instance().card(device.index()).residency_snapshot())
        if (e.family == "upscaler" && e.label == name) return true;
    return false;
}

UpscalerCache& global_upscaler_cache() {
    static UpscalerCache inst;
    return inst;
}

}  // namespace foxburrow
