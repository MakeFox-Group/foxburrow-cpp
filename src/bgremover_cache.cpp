#include "foxburrow/bgremover_cache.hpp"

#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (LOAD_BGREMOVE timing)

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <set>

namespace foxburrow {

// The bgremover master. Same shape as the upscaler: one per model directory,
// held in the [cache-3] forever pool, with the per-card BiRefNet as a
// DeviceCopy underneath.
//
// Note the unit of caching is a DIRECTORY (config.json + model.safetensors +
// preprocessor_config.json), not a single file -- which is why identity comes
// from ContentKey::of_file on that path rather than from a file digest.
class BgremoverModel final : public Model<LoadedBiRefNet> {
public:
    BgremoverModel(ContentKey key, std::filesystem::path path, std::string label,
                   c10::ScalarType dtype, bool pinned)
        : Model<LoadedBiRefNet>(std::move(key)), path_(std::move(path)),
          label_(std::move(label)), dtype_(dtype), pinned_(pinned) {}

    // build_birefnet loads straight to the device; nothing is retained on the
    // host, so the pool holds identity + device copies, not bytes.
    std::size_t host_bytes() const noexcept override { return 0; }

protected:
    DeviceCopy materialise(Gpu& g) override {
        const torch::Device dev = g.device();
        spdlog::info("bgremover: loading '{}' on {}", label_, dev.str());
        ComponentLoadScope load_scope(StageKind::LOAD_BGREMOVE, stage_model_or(label_));
        auto loaded = std::make_shared<LoadedBiRefNet>(build_birefnet(path_, dev, dtype_));
        const std::size_t footprint = loaded->bytes;

        DeviceCopy copy(loaded, footprint);
        if (g.has_ledger()) {
            ledger::Entry re;
            re.family  = "bgremover";
            re.subkind = "birefnet";
            re.label   = label_;
            re.pinned  = pinned_;
            re.bytes   = footprint;
            re.payload = key().hash;
            // Must RELEASE, not merely report. The registry drops its Entry
            // when the hook returns true, so without drop_copy() the DeviceCopy
            // stays resident with nothing accounting for its bytes -- the
            // ledger reports memory freed that is still allocated.
            std::weak_ptr<LoadedBiRefNet> weak = loaded;
            re.unload  = [weak, this, idx = g.cuda_index()]() -> bool {
                if (!weak.expired() && weak.use_count() > 1) return false;
                // Propagate the real outcome — see Model::drop_copy. `false`
                // means the copy is not published yet, so declining is correct.
                return this->drop_copy(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        return copy;
    }

private:
    std::filesystem::path path_;
    std::string           label_;
    c10::ScalarType       dtype_;
    bool                  pinned_ = false;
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

LoadedBiRefNet BgremoverCache::get(const std::string& name, torch::Device device,
                                   c10::ScalarType dtype)
{
    const std::string k = make_key(name, device);

    // Snapshot discovery dirs + pin state for this load (the template runs the
    // loader out of its own lock; dirs_/pinned_ are our state under meta_mu_).
    std::vector<std::filesystem::path> dirs_snapshot;
    bool is_pinned = false;
    {
        std::shared_lock lk(meta_mu_);
        dirs_snapshot = dirs_;
        is_pinned     = pinned_.count(k) > 0;
    }

    // Resolve up front so a missing model throws before we touch the load lock.
    auto path = resolve(dirs_snapshot, name);
    if (path.empty()) {
        throw std::runtime_error("bgremover not found: '" + name +
            "' (checked " + std::to_string(dirs_snapshot.size()) + " dir(s))");
    }

    auto& gpu = Gpus::instance().card(device.index());
    const ContentKey key = ContentKey::of_file(
        ModelRef{ModelFamily::Unknown, ModelSubkind::Bgremover, name}, path);

    auto master = ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> {
            return std::make_shared<BgremoverModel>(key, path, name, dtype, is_pinned);
        });
    // copy_on, not on(): the returned LoadedBiRefNet is copied out of a reference
    // into the master's map, and an eviction can erase that node the instant on()
    // releases its lock. Taking the DeviceCopy first keeps the module alive across
    // the read.
    return master->copy_on(gpu).as<LoadedBiRefNet>();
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
    // Pin whatever is resident; a not-yet-loaded model picks the flag up at
    // materialise() from pinned_. Previously only the after-load case worked.
    Gpu& card = Gpus::instance().card(device.index());
    for (const auto& e : card.residency_snapshot())
        if (e.family == "bgremover" && e.label == name) card.pin_model(e.token, true);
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
