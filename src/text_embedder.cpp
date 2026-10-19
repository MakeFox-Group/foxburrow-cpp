#include "foxburrow/text_embedder.hpp"
#include "foxburrow/config.hpp"   // DefaultsConfig::kTextEmbedBatchTokensMin

#include "foxburrow/content_digest.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/dtype.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/int8_convrot.hpp"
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

#include <ATen/Context.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <set>

namespace foxburrow {

namespace {

// A text embedder's shape, from its config.json.
struct TextEmbedderShape {
    Qwen3Geometry geometry;
    double rope_theta = 1000000.0;
    int max_positions = 32768;
    // The decoder's linears INT8 with ConvRot (int8_convrot.hpp: a linear's
    // `.weight` I8 [N, K] and `.weight_scale` F32 [N, 1], group 256, as
    // tools/llm/quantize_qwen3_int8_convrot.py writes them); the embedding
    // table and the norms bf16.
    bool int8 = false;
};

// Every decoder linear of a Qwen3Model, by its name under `layers`.
std::vector<std::pair<std::string, foxburrow::nn::LinearImpl*>> decoder_linears(Qwen3Model& model) {
    std::vector<std::pair<std::string, foxburrow::nn::LinearImpl*>> out;
    for (auto& entry : model->layers->named_modules())
        if (auto* linear = entry.value()->as<foxburrow::nn::LinearImpl>()) out.emplace_back("layers." + entry.key(), linear);
    return out;
}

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
    Qwen3Model model(static_cast<int>(g.vocabulary), static_cast<int>(g.hidden), g.layers, g.heads, g.kv_heads,
                     g.head_width, static_cast<int>(g.intermediate), shape.rope_theta, shape.max_positions);
    if (shape.int8) {
        // INT8: each decoder linear's weight is its int8 buffers (shape-only
        // here, as every tensor of this module is), its bf16 Parameter empty,
        // so a restore binds the buffers and skips the Parameter.
        torch::NoGradGuard no_grad;
        const auto meta = torch::TensorOptions().device(torch::kMeta);
        for (auto& [name, linear] : decoder_linears(model)) {
            const auto n = linear->weight.size(0), k = linear->weight.size(1);
            linear->use_int8_convrot(torch::empty({n, k}, meta.dtype(torch::kInt8)),
                                     torch::empty({n, 1}, meta.dtype(torch::kFloat32)), int8cr::kGroupSize);
            bind_inference_tensor(linear->weight, torch::empty({0}, linear->weight.options()));
        }
    }
    return model;
}

}  // namespace

namespace {

// What a directory's files say, as far as these two predicates read them.
struct DirClass {
    bool qwen3 = false;      // config.json's model_type "qwen3"
    bool embedder = false;   // and a text embedder (is_text_embedder_dir)
};

DirClass classify(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto config = dir / "config.json";
    const auto modified = fs::last_write_time(config, ec);
    if (ec) return {};
    // (classified once per state of the files it reads: config.json's time,
    // and whether the sentence-transformers markers are there. It runs on the
    // claim path; the three stat calls a call makes are what keeps the cache
    // true, accepted as their cost.)
    std::error_code ec_st, ec_pool;
    const bool st_marker = fs::exists(dir / "config_sentence_transformers.json", ec_st);
    const bool pooling = fs::is_directory(dir / "1_Pooling", ec_pool);
    using Key = std::tuple<fs::file_time_type, bool, bool>;
    static std::mutex mutex;
    static std::map<std::string, std::pair<Key, DirClass>> known;
    const Key state{modified, st_marker, pooling};
    {
        std::lock_guard lock(mutex);
        const auto found = known.find(config.string());
        if (found != known.end() && found->second.first == state) return found->second.second;
    }
    DirClass result;
    try {
        const auto parsed = read_config(dir);
        result.qwen3 = parsed.value("model_type", std::string()) == "qwen3";
        bool architecture = false;
        if (parsed.contains("architectures") && parsed.at("architectures").is_array())
            for (const auto& a : parsed.at("architectures"))
                architecture = architecture || (a.is_string() && (a == "Qwen3ForCausalLM" || a == "Qwen3Model"));
        result.embedder = result.qwen3 && architecture && (st_marker || pooling);
    } catch (...) {
        result = {};
    }
    std::lock_guard lock(mutex);
    known[config.string()] = {state, result};
    return result;
}

}  // namespace

// A Qwen3 decoder laid out as sentence-transformers keeps an embedding model
// (its pooling described beside it): a Qwen3 LLM or reranker in the directory
// is not one, and is not served as one.
bool is_text_embedder_dir(const std::filesystem::path& dir) {
    return classify(dir).embedder;
}

// Any Qwen3 (an embedder or not): never a vision tower (EmbedderCache).
bool is_qwen3_dir(const std::filesystem::path& dir) {
    return classify(dir).qwen3;
}

// The embedder's master: one per weight file, in the embedder pool, with the
// per-card model as a DeviceCopy underneath (the vision tower's shape).
class TextEmbedderModel final : public Model<LoadedTextEmbedder> {
public:
    using PinPredicate = std::function<bool(int cuda_index)>;
    TextEmbedderModel(ContentKey key, ModelSource source, std::filesystem::path dir, std::string label,
                      PinPredicate pinned)
        : Model<LoadedTextEmbedder>(std::move(key)), source_(std::move(source)), dir_(std::move(dir)),
          label_(std::move(label)), pinned_(std::move(pinned)), shape_(shape_of(dir_)) {
        // (INT8 when its first decoder linear is: the file is one format throughout)
        const auto first = source_.get("layers.0.self_attn.q_proj.weight");
        shape_.int8 = first && first->dtype == "I8";
    }

    const std::string& identity() const noexcept { return identity_; }
    const TextEmbedderShape& shape() const noexcept { return shape_; }
    const Qwen3Tokenizer& tokenizer() const { return *tokenizer_; }

    std::int64_t end_token() const noexcept { return end_token_; }

    void produce_host_master() {
        tokenizer_ = std::make_shared<Qwen3Tokenizer>(Qwen3Tokenizer::load(dir_ / "tokenizer.json"));
        // The pooling token as this tokenizer reads it, which must be the one
        // the model expects and inside its vocabulary (an index past it would
        // fault the card).
        const auto end = tokenizer_->encode("<|endoftext|>");
        if (end.size() != 1 || end.front() != kTextEmbedEndToken || end.front() >= shape_.geometry.vocabulary)
            throw std::runtime_error("text embedder '" + label_ + "': its tokenizer's <|endoftext|> is not token " +
                                     std::to_string(kTextEmbedEndToken) + " inside its vocabulary");
        end_token_ = end.front();
        // Floating tensors to bf16, but an INT8 linear's scale, which stays fp32.
        const auto is_scale = [](const std::string& name) {
            return name.size() > 13 && name.compare(name.size() - 13, 13, ".weight_scale") == 0;
        };
        SafetensorsFile::TensorPreparations transforms;
        for (const auto& name : source_.keys()) {
            const auto entry = source_.get(name);
            if (c10::isFloatingType(safetensors_dtype_to_torch(entry->dtype)) && !is_scale(name))
                transforms.emplace_back(name, c10::kBFloat16);
        }
        auto source_owner = source_.prepare(key().ref, transforms);
        const auto file = source_.read();
        auto shape = shape_model(shape_);
        auto weights = std::make_shared<Weights>(label_, "", c10::kBFloat16, file->home_node());
        const auto take = [&](const std::string& module_key, const std::string& file_key, const torch::Tensor& like,
                              c10::ScalarType dtype) {
            const auto entry = file->get(file_key);
            if (!entry || entry->shape != like.sizes().vec())
                throw std::runtime_error("text embedder tensor missing or of the wrong shape: " + file_key);
            auto tensor = file->materialize_ready(file_key, dtype);
            weights->retain_storage(file->storage_for(tensor.const_data_ptr()));
            weights->insert(module_key, std::move(tensor));
        };
        for (const auto& kv : shape->named_parameters(true))
            if (kv.value().numel() > 0) take(kv.key(), kv.key(), kv.value(), c10::kBFloat16);
        if (shape_.int8) {
            // Each linear's int8 weight and fp32 scale, from the file's `.weight`
            // and `.weight_scale`, under the module's buffer names; a group other
            // than the kernel's is refused, not computed wrong.
            for (auto& [name, linear] : decoder_linears(shape)) {
                if (const auto quant = file->get(name + ".comfy_quant")) {
                    const auto blob = file->materialize_ready(name + ".comfy_quant", c10::kByte).contiguous();
                    const auto group = int8cr::convrot_group_from_json(
                        reinterpret_cast<const char*>(blob.const_data_ptr()), static_cast<std::size_t>(blob.numel()), name);
                    if (group != int8cr::kGroupSize)
                        throw std::runtime_error("text embedder " + name + ": ConvRot group " + std::to_string(group) +
                                                 " is not the kernel's " + std::to_string(int8cr::kGroupSize));
                }
                take(name + ".weight_int8", name + ".weight", linear->weight_int8, c10::kChar);
                take(name + ".weight_int8_scale", name + ".weight_scale", linear->weight_int8_scale, c10::kFloat);
            }
        }
        weights->finalize();
        identity_ = "qwen3-text:" + key().hash.digest.hex();
        spdlog::info("text embedder: '{}' prepared ({} wide, {} layers, {}), identity {}", label_,
                     shape_.geometry.hidden, shape_.geometry.layers, shape_.int8 ? "INT8 ConvRot" : "bf16", identity_);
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
        if (shape_.int8 && !int8cr::has_int8_tensorcores(dev))
            throw std::runtime_error("text embedder '" + label_ + "' is INT8, and " + dev.str() + " has no int8 tensor cores");

        auto loaded = std::make_shared<LoadedTextEmbedder>();
        loaded->model = shape_model(shape_);
        const auto stats = restore_module_from_host(*loaded->model, *master(), dev, c10::kBFloat16);
        if (!stats.missing.empty() || !stats.shape_mismatches.empty())
            throw std::runtime_error("text embedder host master and device structure disagree");
        // (an INT8 linear's weight held as the GEMM multiplies by it, once:
        // otherwise every forward transposes every weight again)
        if (shape_.int8)
            for (auto& [name, linear] : decoder_linears(loaded->model)) linear->hold_int8_transposed();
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
    std::int64_t end_token_ = kTextEmbedEndToken;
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
    const auto model = as_text_embedder(prepared);
    // Only the first kTextEmbedMaxTokens - 1 tokens are kept, so a long text is
    // read from a prefix far longer than they can come from (64 bytes a token
    // first), growing fourfold while it gives too few, the whole text last: a
    // huge text's tail is never tokenised. A prefix is cut back to the last
    // whitespace in its second half, else (a script without spaces) on a UTF-8
    // boundary, which may split a word there; either way the tokens kept come
    // thousands before the cut and are the whole text's.
    std::vector<std::int64_t> ids;
    for (std::size_t prefix = static_cast<std::size_t>(kTextEmbedMaxTokens) * 64;; prefix *= 4) {
        if (text.size() <= prefix) {
            ids = model->tokenizer().encode(text);
            break;
        }
        std::size_t cut = prefix;
        while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
        const auto space = text.find_last_of(" \t\r\n", cut);
        if (space != std::string::npos && space > cut / 2) cut = space;
        ids = model->tokenizer().encode(text.substr(0, cut));
        if (static_cast<std::int64_t>(ids.size()) >= kTextEmbedMaxTokens) break;
    }
    truncated = static_cast<std::int64_t>(ids.size()) > kTextEmbedMaxTokens - 1;
    if (truncated) ids.resize(static_cast<std::size_t>(kTextEmbedMaxTokens - 1));
    ids.push_back(model->end_token());
    return ids;
}

torch::Tensor text_embed(LoadedTextEmbedder& embedder, const torch::Tensor& ids, const torch::Tensor& last) {
    torch::NoGradGuard no_grad;
    // Every layer, then the final norm: the last hidden state, each row's at
    // its own last token. A row's padding comes after that token: causal
    // attention keeps it from reaching the row's real tokens.
    const auto hidden = embedder.model->norm->forward(embedder.model->encode_penultimate(ids));
    const auto rows = torch::arange(ids.size(0), last.options());
    const auto vectors = hidden.index({rows, last}).to(torch::kFloat32);                // [B, width]
    const auto length = vectors.norm(2, /*dim=*/{-1}, /*keepdim=*/true).clamp_min(1e-12);
    return vectors.div(length);
}

// text_embed_batch_tokens' default and least value is one longest text.
static_assert(DefaultsConfig::kTextEmbedBatchTokensMin == kTextEmbedMaxTokens);

std::vector<std::vector<std::size_t>> text_embed_forwards(const std::vector<std::int64_t>& tokens,
                                                          std::int64_t budget) {
    // Longest first, so a forward's texts are near one length and pad little.
    std::vector<std::size_t> order(tokens.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return tokens[a] > tokens[b]; });
    std::vector<std::vector<std::size_t>> forwards;
    for (const auto index : order) {
        // (the forward's first text is its longest: its rows pad to it)
        if (forwards.empty() || static_cast<std::int64_t>(forwards.back().size() + 1) *
                                    text_embed_padded_tokens(tokens[forwards.back().front()]) > budget)
            forwards.emplace_back();
        forwards.back().push_back(index);
    }
    return forwards;
}

StageResourcePlan text_embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                              std::int64_t batch, std::int64_t tokens) {
    const auto model = as_text_embedder(prepared);
    if (tokens <= 0 || tokens > kTextEmbedMaxTokens || batch <= 0)
        throw std::logic_error("text embed planning requires 1 to kTextEmbedMaxTokens tokens and a batch");
    const auto source = model->master();
    // (keyed as the vision tower's: what the attention plan may depend on included)
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    const auto cache_key = prepared->key().hash.digest.hex() + ":" + std::to_string(batch) + "x" +
        std::to_string(tokens) + ":" +
        std::to_string(limit) + ":" + std::to_string(at::globalContext().deterministicCuDNN()) + ":" +
        std::to_string(at::globalContext().allowTF32CuDNN());
    // Per device, by shape. Bounded: past it the oldest plan goes.
    struct Cached {
        std::map<std::string, StageResourcePlan> plans;
        std::deque<std::string> order;   // (oldest first)
        auto find(const std::string& key) { return plans.find(key); }
        auto end() { return plans.end(); }
    };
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
    plan.representation = model->shape().int8 ? "qwen3-text-embedder-int8-convrot" : "qwen3-text-embedder-bf16";
    plan.prepared_models = {prepared};
    plan.retained_components = {prepared->key()};
    {
        auto shape = shape_model(model->shape());
        MetaAllocationTraceScope weights(512);
        const auto loaded = restore_module_from_host(*shape, *source, torch::kMeta, c10::kBFloat16);
        TORCH_CHECK(loaded.missing.empty() && loaded.shape_mismatches.empty(),
                    "text embedder prepared source does not match its module");
        // (held as materialise holds them: an INT8 weight transposed and padded)
        if (model->shape().int8)
            for (auto& [name, linear] : decoder_linears(shape)) linear->hold_int8_transposed();
        plan.resident_weights_bytes = weights.live_bytes();
    }
    plan.initial_h2d_bytes = source->bytes();
    if (model->shape().int8) {
        // (the load's own transient: hold_int8_transposed builds a linear's
        // held form before its [N, K] form is freed, the largest linear's
        // weight twice for that moment)
        const auto& g = model->shape().geometry;
        const auto pad8 = [](std::int64_t v) { return (v + 7) / 8 * 8; };
        plan.transient_load_bytes = std::max(plan.transient_load_bytes, aligned_device_tensor_bytes(
            static_cast<std::size_t>(pad8(g.intermediate) * pad8(g.hidden))));
    }
    // The forward (every layer and the final norm, as plan_qwen3_text_forward
    // replays Qwen3Model), then each row's last-token vector (gathered, then in
    // fp32), its length, and the unit vectors: the stage's output.
    ResourceLiveness memory(true);
    const auto ids = memory.tensor({batch, tokens}, c10::kLong);
    const auto last_index = memory.tensor({batch}, c10::kLong);
    std::size_t output = 0;
    {
        const auto hidden = plan_qwen3_text_forward(memory, plan, card.cuda_index(), model->shape().geometry, batch,
                                                    tokens, c10::kBFloat16, {}, /*final_norm=*/true);
        const auto rows = memory.tensor({batch}, c10::kLong);
        const auto gathered = memory.tensor({batch, model->shape().geometry.hidden}, c10::kBFloat16);
        const auto last = memory.tensor({batch, model->shape().geometry.hidden}, c10::kFloat);
        const auto length = memory.tensor({batch, 1}, c10::kFloat);
        const auto clamped = memory.like(length);
        const auto unit = memory.like(last);
        output = unit.bytes();
    }
    plan.output_bytes = output;
    plan.activation_bytes = memory.peak_bytes() > output ? memory.peak_bytes() - output : 0;
    if (model->shape().int8) {
        // An INT8 linear's own temporaries beside what the trace counts (its
        // output), int8_convrot_linear's with its weight held transposed: the
        // activation's int8 rows (rotated and quantised in one pass: the rotated
        // bf16 is never written) and their scales, the rows padded to the
        // GEMM's multiples, and the int32 product, padded and then its narrowed
        // copy; and a bf16 copy of the input, should it come as a view the
        // linear makes contiguous (counted for every linear: the trace's
        // reshapes do not say which). Added at the largest linear's, one
        // linear's live at a time.
        const auto& g = model->shape().geometry;
        const std::int64_t rows = batch * tokens, padded = (rows + 31) / 32 * 32;
        const auto pad8 = [](std::int64_t v) { return (v + 7) / 8 * 8; };
        const std::vector<std::pair<std::int64_t, std::int64_t>> linears{
            {g.hidden, g.heads * g.head_width}, {g.hidden, g.kv_heads * g.head_width}, {g.hidden, g.intermediate},
            {g.intermediate, g.hidden}, {g.heads * g.head_width, g.hidden}};
        std::size_t extra = 0;
        for (const auto& [k, n] : linears) {
            const std::size_t bytes = aligned_device_tensor_bytes(static_cast<std::size_t>(rows * k * 2)) +
                aligned_device_tensor_bytes(static_cast<std::size_t>(rows * k)) +
                aligned_device_tensor_bytes(static_cast<std::size_t>(rows * 4)) +
                aligned_device_tensor_bytes(static_cast<std::size_t>(padded * pad8(k))) +
                aligned_device_tensor_bytes(static_cast<std::size_t>(padded * pad8(n) * 4)) +
                aligned_device_tensor_bytes(static_cast<std::size_t>(rows * n * 4));
            extra = std::max(extra, bytes);
        }
        plan.activation_bytes = checked_resource_add(plan.activation_bytes, extra);
    }
    plan.workspace_reuse_bytes = memory.graph_pool_bytes();
    plan.complete = true;
    spdlog::info("[text-embed-plan] {} cuda={} {}x{} tokens: activations {:.1f} MiB, output {:.1f} MiB, "
                 "workspace {:.1f} MiB", prepared->key().ref.label, card.cuda_index(), batch, tokens,
                 plan.activation_bytes / 1048576.0, plan.output_bytes / 1048576.0,
                 plan.workspace_reuse_bytes / 1048576.0);
    auto stored = plan;
    stored.prepared_models.clear();
    {
        std::lock_guard lock(cache_mutex);
        auto& device = device_cache[card.cuda_index()];
        if (device.plans.emplace(cache_key, std::move(stored)).second) {
            device.order.push_back(cache_key);
            if (device.order.size() > kCachedPlans) {
                device.plans.erase(device.order.front());
                device.order.pop_front();
            }
        }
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
    // (the file's content names it; the label says which of the two forms it is)
    const auto first = source.get("layers.0.self_attn.q_proj.weight");
    const bool int8 = first && first->dtype == "I8";
    key.hash = component_representation_hash(payload_hash_of(source.content_tag()), c10::kBFloat16,
                                             int8 ? "qwen3_text_embedder_int8" : "qwen3_text_embedder");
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
