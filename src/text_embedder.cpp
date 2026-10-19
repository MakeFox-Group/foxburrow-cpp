#include "foxburrow/text_embedder.hpp"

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
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/weights.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <set>

namespace foxburrow {

namespace {

// A text embedder's shape, from its config.json.
struct TextEmbedderShape {
    Qwen3Geometry geometry;
    double rope_theta = 1000000.0;
    int max_positions = 32768;
};

nlohmann::json read_config(const std::filesystem::path& dir) {
    std::ifstream in(dir / "config.json");
    if (!in) throw std::runtime_error("text embedder: no config.json in " + dir.string());
    return nlohmann::json::parse(in);
}

TextEmbedderShape shape_of(const std::filesystem::path& dir) {
    const auto config = read_config(dir);
    TextEmbedderShape shape;
    auto& g = shape.geometry;
    g.vocabulary = config.at("vocab_size").get<std::int64_t>();
    g.hidden = config.at("hidden_size").get<std::int64_t>();
    g.layers = config.at("num_hidden_layers").get<int>();
    g.heads = config.at("num_attention_heads").get<int>();
    g.kv_heads = config.at("num_key_value_heads").get<int>();
    g.head_width = config.value("head_dim", static_cast<int>(g.hidden / g.heads));
    g.intermediate = config.at("intermediate_size").get<std::int64_t>();
    shape.rope_theta = config.value("rope_theta", 1000000.0);
    shape.max_positions = config.value("max_position_embeddings", 32768);
    // Qwen3Model's norms are built with 1e-6, and its rope is plain 1D: a
    // checkpoint that says otherwise is not one it computes exactly.
    const double eps = config.value("rms_norm_eps", 1e-6);
    if (std::abs(eps - 1e-6) > 1e-12)
        throw std::runtime_error("text embedder " + dir.filename().string() + ": rms_norm_eps " +
                                 std::to_string(eps) + " is not Qwen3Model's 1e-6");
    if (config.contains("rope_scaling") && !config.at("rope_scaling").is_null())
        throw std::runtime_error("text embedder " + dir.filename().string() + ": rope_scaling is not supported");
    if (g.vocabulary <= 0 || g.hidden <= 0 || g.layers <= 0 || g.heads <= 0 || g.kv_heads <= 0 ||
        g.head_width <= 0 || g.head_width % 2 || g.heads % g.kv_heads || g.intermediate <= 0 ||
        shape.max_positions < kTextEmbedMaxTokens)
        throw std::runtime_error("text embedder " + dir.filename().string() + ": invalid geometry in config.json");
    return shape;
}

Qwen3Model shape_model(const TextEmbedderShape& shape) {
    ShapeModuleConstructionScope construction;
    const auto& g = shape.geometry;
    return Qwen3Model(static_cast<int>(g.vocabulary), static_cast<int>(g.hidden), g.layers, g.heads, g.kv_heads,
                      g.head_width, static_cast<int>(g.intermediate), shape.rope_theta, shape.max_positions);
}

}  // namespace

bool is_text_embedder_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir / "config.json", ec)) return false;
    try {
        return read_config(dir).value("model_type", std::string()) == "qwen3";
    } catch (...) {
        return false;
    }
}

// The embedder's master: one per weight file, in the embedder pool, with the
// per-card model as a DeviceCopy underneath (the vision tower's shape).
class TextEmbedderModel final : public Model<LoadedTextEmbedder> {
public:
    using PinPredicate = std::function<bool(int cuda_index)>;
    TextEmbedderModel(ContentKey key, ModelSource source, std::filesystem::path dir, std::string label,
                      PinPredicate pinned)
        : Model<LoadedTextEmbedder>(std::move(key)), source_(std::move(source)), dir_(std::move(dir)),
          label_(std::move(label)), pinned_(std::move(pinned)), shape_(shape_of(dir_)) {}

    const std::string& identity() const noexcept { return identity_; }
    const TextEmbedderShape& shape() const noexcept { return shape_; }
    const Qwen3Tokenizer& tokenizer() const { return *tokenizer_; }

    void produce_host_master() {
        tokenizer_ = std::make_shared<Qwen3Tokenizer>(Qwen3Tokenizer::load(dir_ / "tokenizer.json"));
        SafetensorsFile::TensorPreparations transforms;
        for (const auto& name : source_.keys()) {
            const auto entry = source_.get(name);
            if (c10::isFloatingType(safetensors_dtype_to_torch(entry->dtype))) transforms.emplace_back(name, c10::kBFloat16);
        }
        auto source_owner = source_.prepare(key().ref, transforms);
        const auto file = source_.read();
        const auto shape = shape_model(shape_);
        auto weights = std::make_shared<Weights>(label_, "", c10::kBFloat16, file->home_node());
        for (const auto& kv : shape->named_parameters(true)) {
            const auto entry = file->get(kv.key());
            if (!entry || entry->shape != kv.value().sizes().vec())
                throw std::runtime_error("text embedder tensor missing or of the wrong shape: " + kv.key());
            auto tensor = file->materialize_ready(kv.key(), c10::kBFloat16);
            weights->retain_storage(file->storage_for(tensor.const_data_ptr()));
            weights->insert(kv.key(), std::move(tensor));
        }
        weights->finalize();
        identity_ = "qwen3-text:" + key().hash.digest.hex();
        spdlog::info("text embedder: '{}' prepared ({} wide, {} layers), identity {}", label_,
                     shape_.geometry.hidden, shape_.geometry.layers, identity_);
        set_master(std::move(weights));
    }

protected:
    DeviceCopy materialise(Gpu& g) override {
        fb::AllocOwnerScope _own(alloc_owner_ref());
        // Weights lifetime and a named tenant, as every resident component.
        fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
        fb::WeightTenantScope _fb_tenant(component_tenant(label_, "qwen3_text_embedder"));
        const torch::Device dev = g.device();
        spdlog::info("text embedder: loading '{}' on {}", label_, dev.str());
        ComponentLoadScope load_scope(StageKind::LOAD_EMBED, stage_model_or(label_));
        TORCH_CHECK(master(), "text embedder '", label_, "': host master is absent");

        auto loaded = std::make_shared<LoadedTextEmbedder>();
        loaded->model = shape_model(shape_);
        const auto stats = restore_module_from_host(*loaded->model, *master(), dev, c10::kBFloat16);
        if (!stats.missing.empty() || !stats.shape_mismatches.empty())
            throw std::runtime_error("text embedder host master and device structure disagree");
        loaded->model->eval();
        loaded->bytes = resident_module_bytes(*loaded->model, dev);
        const std::size_t footprint = loaded->bytes;

        DeviceCopy copy(loaded, footprint);
        publish_writer_fence(copy.mutation_mu_ptr(), dev);
        if (g.has_residency()) {
            ComponentTenancy re;
            re.family = "embedder";
            re.subkind = "qwen3_text_embedder";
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
    std::filesystem::path dir_;
    std::string label_;
    PinPredicate pinned_;
    TextEmbedderShape shape_;
    std::shared_ptr<const Qwen3Tokenizer> tokenizer_;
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
        const auto dir = d / name;
        if (fs::exists(dir / "model.safetensors", ec) && fs::exists(dir / "tokenizer.json", ec) &&
            is_text_embedder_dir(dir))
            return dir;
    }
    return {};
}

std::shared_ptr<TextEmbedderModel> as_text_embedder(const std::shared_ptr<ModelBase>& prepared) {
    auto model = std::dynamic_pointer_cast<TextEmbedderModel>(prepared);
    if (!model || !model->master()) throw std::logic_error("text embed planning requires the prepared text embedder");
    return model;
}

}  // namespace

const std::string& text_embedder_identity(const std::shared_ptr<ModelBase>& prepared) {
    return as_text_embedder(prepared)->identity();
}

std::int64_t text_embedder_width(const std::shared_ptr<ModelBase>& prepared) {
    return as_text_embedder(prepared)->shape().geometry.hidden;
}

std::vector<std::int64_t> text_embedder_tokens(const std::shared_ptr<ModelBase>& prepared, const std::string& text,
                                               bool& truncated) {
    auto ids = as_text_embedder(prepared)->tokenizer().encode(text);
    truncated = static_cast<std::int64_t>(ids.size()) > kTextEmbedMaxTokens - 1;
    if (truncated) ids.resize(static_cast<std::size_t>(kTextEmbedMaxTokens - 1));
    ids.push_back(kTextEmbedEndToken);
    return ids;
}

torch::Tensor text_embed(LoadedTextEmbedder& embedder, const torch::Tensor& ids) {
    torch::NoGradGuard no_grad;
    // Every layer, then the final norm: the last hidden state.
    const auto hidden = embedder.model->norm->forward(embedder.model->encode_penultimate(ids));
    const auto last = hidden.select(1, hidden.size(1) - 1).to(torch::kFloat32);       // [1, width]
    const auto length = last.norm(2, /*dim=*/{-1}, /*keepdim=*/true).clamp_min(1e-12);
    return last.div(length).squeeze(0);
}

StageResourcePlan text_embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                              std::int64_t tokens) {
    const auto model = as_text_embedder(prepared);
    if (tokens <= 0 || tokens > kTextEmbedMaxTokens)
        throw std::logic_error("text embed planning requires 1 to kTextEmbedMaxTokens tokens");
    const auto source = model->master();
    const auto cache_key = prepared->key().hash.digest.hex() + ":" + std::to_string(tokens);
    // Per device, by token count. Bounded: past it the cache starts afresh.
    using Cached = std::map<std::string, StageResourcePlan>;
    static constexpr std::size_t kCachedPlans = 256;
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
    plan.representation = "qwen3-text-embedder-bf16";
    plan.prepared_models = {prepared};
    plan.retained_components = {prepared->key()};
    {
        auto shape = shape_model(model->shape());
        MetaAllocationTraceScope weights(512);
        const auto loaded = restore_module_from_host(*shape, *source, torch::kMeta, c10::kBFloat16);
        TORCH_CHECK(loaded.missing.empty() && loaded.shape_mismatches.empty(),
                    "text embedder prepared source does not match its module");
        plan.resident_weights_bytes = weights.live_bytes();
    }
    plan.initial_h2d_bytes = source->bytes();
    // The forward (every layer and the final norm, as plan_qwen3_text_forward
    // replays Qwen3Model), then the last token's vector in fp32, its length,
    // and the unit vector: the stage's output.
    ResourceLiveness memory(true);
    const auto ids = memory.tensor({1, tokens}, c10::kLong);
    std::size_t output = 0;
    {
        const auto hidden = plan_qwen3_text_forward(memory, plan, card.cuda_index(), model->shape().geometry, 1, tokens,
                                                    c10::kBFloat16, {}, /*final_norm=*/true);
        const auto last = memory.tensor({1, model->shape().geometry.hidden}, c10::kFloat);
        const auto length = memory.tensor({1, 1}, c10::kFloat);
        const auto clamped = memory.like(length);
        const auto unit = memory.like(last);
        output = unit.bytes();
    }
    plan.output_bytes = output;
    plan.activation_bytes = memory.peak_bytes() > output ? memory.peak_bytes() - output : 0;
    plan.workspace_reuse_bytes = memory.graph_pool_bytes();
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

void TextEmbedderCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::string> TextEmbedderCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(meta_mu_);
    std::set<std::string> names;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (auto& entry : fs::directory_iterator(d, ec)) {
            std::error_code ec2;
            if (entry.is_directory(ec2) && fs::exists(entry.path() / "model.safetensors", ec2) &&
                fs::exists(entry.path() / "tokenizer.json", ec2) && is_text_embedder_dir(entry.path()))
                names.insert(entry.path().filename().string());
        }
    }
    return {names.begin(), names.end()};
}

std::shared_ptr<ModelBase> TextEmbedderCache::prepare(const std::string& requested) {
    if (fb::ExecutionScope::current()) throw std::logic_error("text embedder preparation cannot occupy GPU execution");
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) throw std::runtime_error("no text embedders installed");
        name = names.front();
    }
    std::vector<std::filesystem::path> dirs_snapshot;
    {
        std::shared_lock lk(meta_mu_);
        dirs_snapshot = dirs_;
    }
    TextEmbedderModel::PinPredicate pin_pred = [this, name](int cuda_index) {
        const std::string k = make_key(name, torch::Device(torch::kCUDA, cuda_index));
        std::shared_lock lk(meta_mu_);
        return pinned_.count(k) > 0;
    };
    const auto dir = resolve(dirs_snapshot, name);
    if (dir.empty())
        throw std::runtime_error("text embedder not found: '" + name + "' (checked " + std::to_string(dirs_snapshot.size()) + " dir(s))");

    const ModelSource source(dir / "model.safetensors");
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Qwen3TextEmbedder, name};
    key.hash = component_representation_hash(payload_hash_of(source.content_tag()), c10::kBFloat16, "qwen3_text_embedder");
    {
        std::unique_lock lk(meta_mu_);
        prepared_keys_[name] = key;
    }
    return ModelCache::system().pool_for(key.type()).get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        auto m = std::make_shared<TextEmbedderModel>(key, source, dir, name, pin_pred);
        m->produce_host_master();
        return m;
    });
}

bool TextEmbedderCache::is_warm(const std::string& requested) const {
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

std::shared_ptr<LoadedTextEmbedder> TextEmbedderCache::get(const std::string& name, torch::Device device) {
    if (!device.is_cuda()) throw std::invalid_argument("text embedder device copy requires CUDA");
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("text embedder GPU execution has no admitted resource plan");
    for (const auto& candidate : plan->prepared_models) {
        const auto master = std::dynamic_pointer_cast<TextEmbedderModel>(candidate);
        if (master && (name.empty() || master->key().ref.label == name))
            return master->copy_on(Gpus::instance().card(device.index())).ptr_as<LoadedTextEmbedder>();
    }
    throw std::logic_error("text embedder GPU execution has no matching prepared source");
}

void TextEmbedderCache::pin_model(const std::string& name, torch::Device device) {
    {
        std::unique_lock wl(meta_mu_);
        pinned_.insert(make_key(name, device));
    }
    Gpu& card = Gpus::instance().card(device.index());
    for (const auto& e : card.residency_snapshot())
        if (e.family == "embedder" && e.label == name) card.pin_model(e.token, true, /*policy=*/true);
}

bool TextEmbedderCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

TextEmbedderCache& global_text_embedder_cache() {
    static TextEmbedderCache inst;
    return inst;
}

}  // namespace foxburrow
