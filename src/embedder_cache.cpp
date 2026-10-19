#include "foxburrow/embedder_cache.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/dtype.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/model_base.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/text_embedder.hpp"   // is_text_embedder_dir: those directories are not towers
#include "foxburrow/weights.hpp"

#include <ATen/Context.h>
#include <spdlog/spdlog.h>

#include <map>
#include <mutex>
#include <set>

namespace foxburrow {

namespace {

gemma4::Gemma4VisionTower shape_tower() {
    ShapeModuleConstructionScope construction;
    return gemma4::Gemma4VisionTower();
}

}  // namespace

// The tower's master: one per weight file, in the embedder pool, with the
// per-card tower as a DeviceCopy underneath (the bgremover's shape).
class EmbedderModel final : public Model<LoadedEmbedder> {
public:
    using PinPredicate = std::function<bool(int cuda_index)>;
    EmbedderModel(ContentKey key, ModelSource source, std::string label, PinPredicate pinned)
        : Model<LoadedEmbedder>(std::move(key)), source_(std::move(source)), label_(std::move(label)),
          pinned_(std::move(pinned)) {}

    const std::string& identity() const noexcept { return identity_; }

    void produce_host_master() {
        SafetensorsFile::TensorPreparations transforms;
        for (const auto& name : source_.keys()) {
            const auto entry = source_.get(name);
            if (c10::isFloatingType(safetensors_dtype_to_torch(entry->dtype))) transforms.emplace_back(name, c10::kBFloat16);
        }
        auto source_owner = source_.prepare(key().ref, transforms);
        const auto file = source_.read();
        const auto shape = shape_tower();
        auto weights = std::make_shared<Weights>(label_, "", c10::kBFloat16, file->home_node());
        for (const auto& kv : shape->named_parameters(true)) {
            const auto entry = file->get(kv.key());
            if (!entry || entry->shape != kv.value().sizes().vec())
                throw std::runtime_error("vision tower tensor missing or of the wrong shape: " + kv.key());
            auto tensor = file->materialize_ready(kv.key(), c10::kBFloat16);
            weights->retain_storage(file->storage_for(tensor.const_data_ptr()));
            weights->insert(kv.key(), std::move(tensor));
        }
        weights->finalize();
        // The identity the encodings carry: the same digest the LLM card makes
        // from its checkpoint's tower.
        identity_ = gemma4::vision_encoder_identity([&](const std::string& name) {
            const auto* t = weights->get(name);
            if (!t) throw std::runtime_error("vision tower tensor missing: " + name);
            return *t;
        });
        spdlog::info("embedder: '{}' prepared, encoder identity {}", label_, identity_);
        set_master(std::move(weights));
    }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(alloc_owner_ref());
        // Weights lifetime and a named tenant, as every resident component.
        fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
        fb::WeightTenantScope _fb_tenant(component_tenant(label_, "gemma4_vision"));
        const torch::Device dev = g.device();
        spdlog::info("embedder: loading '{}' on {}", label_, dev.str());
        ComponentLoadScope load_scope(StageKind::LOAD_EMBED, stage_model_or(label_));
        TORCH_CHECK(master(), "embedder '", label_, "': host master is absent");

        auto loaded = std::make_shared<LoadedEmbedder>();
        loaded->tower = shape_tower();
        const auto stats = restore_module_from_host(*loaded->tower, *master(), dev, c10::kBFloat16);
        if (!stats.missing.empty() || !stats.shape_mismatches.empty())
            throw std::runtime_error("vision tower host master and device structure disagree");
        loaded->tower->eval();
        loaded->weights = loaded->tower->weights();
        loaded->bytes = resident_module_bytes(*loaded->tower, dev);
        const std::size_t footprint = loaded->bytes;

        DeviceCopy copy(loaded, footprint);
        publish_writer_fence(copy.mutation_mu_ptr(), dev);
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family = "embedder";
            re.subkind = "gemma4_vision";
            re.label = label_;
            re.pinned_by_policy = pinned_ && pinned_(g.cuda_index());
            re.bytes = footprint;
            re.payload = key().hash;
            // Release, not merely report (see BgremoverModel).
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload = [wself, idx = g.cuda_index()]() -> bool {
                const auto self = wself.lock();
                return !self || self->drop_copy_idx(idx);
            };
            copy.set_token(g.register_model(std::move(re)));
        }
        return copy;
    }

private:
    ModelSource source_;
    std::string label_;
    PinPredicate pinned_;
    std::string identity_;
};

namespace {

std::string make_key(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

std::filesystem::path resolve(const std::vector<std::filesystem::path>& dirs, const std::string& name) {
    namespace fs = std::filesystem;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        auto candidate = d / name / "model.safetensors";
        // (a text embedder's directory is TextEmbedderCache's, not a tower)
        if (fs::exists(candidate, ec) && !is_text_embedder_dir(d / name)) return candidate;
    }
    return {};
}

std::shared_ptr<EmbedderModel> as_embedder(const std::shared_ptr<ModelBase>& prepared) {
    auto model = std::dynamic_pointer_cast<EmbedderModel>(prepared);
    if (!model || !model->master()) throw std::logic_error("embed planning requires the prepared vision tower");
    return model;
}

}  // namespace

const std::string& embedder_identity(const std::shared_ptr<ModelBase>& prepared) {
    return as_embedder(prepared)->identity();
}

StageResourcePlan embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                         std::int64_t patches_high, std::int64_t patches_wide) {
    const auto model = as_embedder(prepared);
    if (patches_high <= 0 || patches_wide <= 0 || patches_high % gemma4::kVisionPool || patches_wide % gemma4::kVisionPool)
        throw std::logic_error("embed planning requires a grid of whole 3x3 patch blocks");
    const auto source = model->master();
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto cache_key = prepared->key().hash.digest.hex() + ":" + std::to_string(patches_high) + "x" +
        std::to_string(patches_wide) + ":" + std::to_string(limit) + ":" +
        std::to_string(at::globalContext().deterministicCuDNN()) + ":" + std::to_string(at::globalContext().allowTF32CuDNN());
    // Per device, by grid: a handful of grids are in use (aspect ratios at
    // the fixed token budget), so the bound is never reached in practice.
    using Cached = std::map<std::string, StageResourcePlan>;
    static constexpr std::size_t kCachedPlans = 64;
    static std::mutex cache_mutex;
    static std::map<int, Cached> device_cache;
    {
        std::lock_guard lock(cache_mutex);
        const auto device = device_cache.find(card.cuda_index());
        if (device != device_cache.end()) {
            const auto found = device->second.find(cache_key);
            if (found != device->second.end()) {
                auto result = found->second;
                result.prepared_models = {prepared};
                result.retained_components = {prepared->key()};
                return result;
            }
        }
    }
    torch::NoGradGuard no_grad;
    StageResourcePlan plan;
    plan.representation = "gemma4-vision-bf16";
    plan.prepared_models = {prepared};
    plan.retained_components = {prepared->key()};
    auto tower = shape_tower();
    {
        MetaAllocationTraceScope weights(512);
        const auto loaded = restore_module_from_host(*tower, *source, torch::kMeta, c10::kBFloat16);
        TORCH_CHECK(loaded.missing.empty() && loaded.shape_mismatches.empty(),
                    "vision tower prepared source does not match its module");
        plan.resident_weights_bytes = weights.live_bytes();
    }
    plan.initial_h2d_bytes = source->bytes();
    gemma4::plan_vision_encode(plan, tower->weights(), card.cuda_index(), patches_high, patches_wide, limit);
    plan.complete = true;
    auto stored = plan;
    stored.prepared_models.clear();
    {
        std::lock_guard lock(cache_mutex);
        auto& device = device_cache[card.cuda_index()];
        if (device.size() >= kCachedPlans) device.clear();
        device[cache_key] = std::move(stored);
    }
    return plan;
}

void EmbedderCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> EmbedderCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> EmbedderCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(meta_mu_);
    std::set<std::string> names;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (auto& entry : fs::directory_iterator(d, ec)) {
            std::error_code ec2;
            if (entry.is_directory(ec2) && fs::exists(entry.path() / "model.safetensors", ec2) &&
                !is_text_embedder_dir(entry.path()))
                names.insert(entry.path().filename().string());
        }
    }
    return {names.begin(), names.end()};
}

std::shared_ptr<ModelBase> EmbedderCache::prepare(const std::string& requested) {
    if (fb::ExecutionScope::current()) throw std::logic_error("vision tower preparation cannot occupy GPU execution");
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) throw std::runtime_error("no vision encoders installed");
        name = names.front();
    }
    std::vector<std::filesystem::path> dirs_snapshot;
    {
        std::shared_lock lk(meta_mu_);
        dirs_snapshot = dirs_;
    }
    EmbedderModel::PinPredicate pin_pred = [this, name](int cuda_index) {
        const std::string k = make_key(name, torch::Device(torch::kCUDA, cuda_index));
        std::shared_lock lk(meta_mu_);
        return pinned_.count(k) > 0;
    };
    const auto path = resolve(dirs_snapshot, name);
    if (path.empty())
        throw std::runtime_error("vision encoder not found: '" + name + "' (checked " + std::to_string(dirs_snapshot.size()) + " dir(s))");

    const ModelSource source(path);
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Gemma4Vision, name};
    key.hash = component_representation_hash(payload_hash_of(source.content_tag()), c10::kBFloat16, "gemma4_vision");
    {
        std::unique_lock lk(meta_mu_);
        prepared_keys_[name] = key;
    }
    return ModelCache::system().pool_for(key.type()).get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        auto m = std::make_shared<EmbedderModel>(key, source, name, pin_pred);
        m->produce_host_master();
        return m;
    });
}

bool EmbedderCache::is_warm(const std::string& requested) const {
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) return false;
        name = names.front();
    }
    ContentKey key;
    {
        std::shared_lock lk(meta_mu_);
        const auto found = prepared_keys_.find(name);
        if (found == prepared_keys_.end()) return false;
        key = found->second;
    }
    auto& pool = ModelCache::system().pool_for(key.type());
    return static_cast<bool>(pool.get(key)) || pool.producing(key);
}

std::shared_ptr<LoadedEmbedder> EmbedderCache::get(const std::string& name, torch::Device device) {
    if (!device.is_cuda()) throw std::invalid_argument("vision tower device copy requires CUDA");
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("vision tower GPU execution has no admitted resource plan");
    for (const auto& candidate : plan->prepared_models) {
        const auto master = std::dynamic_pointer_cast<EmbedderModel>(candidate);
        if (master && (name.empty() || master->key().ref.label == name))
            return master->copy_on(Gpus::instance().card(device.index())).ptr_as<LoadedEmbedder>();
    }
    throw std::logic_error("vision tower GPU execution has no matching prepared source");
}

void EmbedderCache::pin_model(const std::string& name, torch::Device device) {
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(make_key(name, device));
    }
    Gpu& card = Gpus::instance().card(device.index());
    for (const auto& e : card.residency_snapshot())
        if (e.family == "embedder" && e.label == name) card.pin_model(e.token, true, /*policy=*/true);
}

bool EmbedderCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

EmbedderCache& global_embedder_cache() {
    static EmbedderCache inst;
    return inst;
}

}  // namespace foxburrow
