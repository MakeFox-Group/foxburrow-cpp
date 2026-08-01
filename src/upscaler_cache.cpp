#include "foxburrow/upscaler_cache.hpp"

#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/vram_ledger.hpp"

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
    UpscalerModel(ContentKey key, std::filesystem::path path,
                  std::string label, bool pinned)
        : Model<RRDBNet>(std::move(key)),
          path_(std::move(path)), label_(std::move(label)), pinned_(pinned) {}

    std::size_t host_bytes() const noexcept override { return 0; }

protected:
    DeviceCopy materialise(Gpu& g) override {
        const torch::Device dev = g.device();
        // Time the cold load as its own LOAD_ESRGAN row so it is not folded
        // into the ESRGAN stage. No-op outside a stage run (e.g. prewarm).
        ComponentLoadScope load_scope(StageKind::LOAD_ESRGAN, label_);
        auto net = std::make_shared<RRDBNet>(build_rrdbnet_from_pth(path_));
        (*net)->to(dev);
        (*net)->eval();
        if (dev.is_cuda()) {
            (*net)->to(torch::kHalf);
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
        if (g.has_ledger()) {
            ledger::Entry re;
            re.family  = "upscaler";
            re.subkind = "rrdbnet";
            re.label   = label_;
            re.pinned  = pinned_;
            re.bytes   = footprint;
            re.payload = key().hash;   // content identity, so two requests for the
                                       // same file share one entry rather than two
            // Must RELEASE, not merely report. The registry drops its Entry
            // when the hook returns true, so without drop_copy() the DeviceCopy
            // stays resident with nothing accounting for its bytes -- the
            // ledger reports memory freed that is still allocated.
            std::weak_ptr<RRDBNet> weak = net;
            re.unload  = [weak, this, idx = g.cuda_index()]() -> bool {
                if (!weak.expired() && weak.use_count() > 1) return false;
                // Propagate the real outcome — see Model::drop_copy. `false`
                // means the copy is not published yet, so declining is correct.
                return this->drop_copy(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        spdlog::info("upscaler: loaded {} on {} (fp16, channels_last, {:.1f} MiB)",
                     label_, dev.str(), footprint / (1024.0 * 1024.0));
        return copy;
    }

private:
    std::filesystem::path path_;
    std::string           label_;
    bool                  pinned_ = false;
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

    const std::string k = key_of(name, device);
    bool is_pinned = false;
    { std::shared_lock lk(meta_mu_); is_pinned = pinned_.count(k) > 0; }

    // The master lives in the [cache-3] forever pool: two files, ~134 MB on disk,
    // wanted constantly and cheap to hold. Before this it had NO host cache at
    // all -- build_rrdbnet_from_pth read the .pth from disk on every cold miss.
    //
    // The device copy is what the registry tracks, and its token is what the
    // callers' keep-sets use, so nothing above this line changes.
    auto& gpu = Gpus::instance().card(device.index());
    const ContentKey key = ContentKey::of_file(
        ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler, name}, path);

    auto master = ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> {
            return std::make_shared<UpscalerModel>(key, path, name, is_pinned);
        });

    UpscalerSlot out;
    // OWNING copy — on() returns a reference into the master's map and releases
    // its lock at return, so reading through it races an eviction erasing the node.
    const DeviceCopy copy = master->copy_on(gpu);
    out.net            = copy.as<RRDBNet>();
    out.registry_token = copy.token();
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
    // up at materialise() from pinned_, so pinning before OR after a load both
    // work -- previously only "after" did, because the token was the only route.
    Gpu& card = Gpus::instance().card(device.index());
    for (const auto& e : card.residency_snapshot()) {
        if (e.family == "upscaler" && e.label == name) card.pin_model(e.token, true);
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
