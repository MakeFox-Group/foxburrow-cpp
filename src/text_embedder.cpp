#include "foxburrow/failure.hpp"
#include "foxburrow/model_file_unreadable.hpp"   // model_file_version_now
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/model_registry.hpp"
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
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/model_loader.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/residency.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/weights.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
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
    // (read at the version it has now, checked through the read: a missing, unreadable or changed file is typed;
    // config.json is not part of the job's resolved content, so this is its version at the read, not at resolution)
    const auto path = dir / "config.json";
    return nlohmann::json::parse(read_versioned_text(path, *model_file_version_now(path)));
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
        throw JobFailure(ErrorReason::ModelUnusable,
            "text embedder " + dir.filename().string() + ": invalid geometry in config.json");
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
    } catch (const std::system_error&) {
        return {};   // (the file could not be read now: not this directory's class, so not remembered as it)
    } catch (const JobFailure& failure) {
        // (changed while read: the same; content that cannot be used is this version's, remembered as such)
        if (failure.reason() != ErrorReason::ModelUnusable) return {};
        result = {};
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

// Any Qwen3 (an embedder or not): never a vision tower (the vision-embedder kind).
bool is_qwen3_dir(const std::filesystem::path& dir) {
    return classify(dir).qwen3;
}

namespace {

// THE TEXT-EMBEDDER KIND (plan 9.1): a Qwen3 embedder from one Ready unit, its master made in preparation with
// the facts its callers read (tokenizer, pooling token, shape, identity), every device copy built and poured by
// the one loader (model_loader.hpp), an INT8 one refused by a card without int8 tensor cores.
struct TextEmbedderFacts {
    std::shared_ptr<const Qwen3Tokenizer> tokenizer;
    std::int64_t end_token = kTextEmbedEndToken;
    TextEmbedderShape shape;
    std::string identity;
};

// (INT8 when its first decoder linear is: the file is one format throughout; read from the header alone)
bool text_embedder_int8(const ModelSource& source) {
    const auto first = source.get("layers.0.self_attn.q_proj.weight");
    return first && first->dtype == "I8";
}

ModelSource text_embedder_source(const ModelEntry& unit) {
    return ModelSource(content_identity(unit, unit.path.parent_path() / "model.safetensors"));
}

ContentKey text_embedder_key_of(const ModelEntry& unit, bool int8) {
    // (the file's content names it; the tag says which of the two forms it is)
    return unit_key(unit, ModelSubkind::Qwen3TextEmbedder, c10::kBFloat16,
                    int8 ? "qwen3_text_embedder_int8" : "qwen3_text_embedder");
}

ContentKey text_embedder_key(const ModelEntry& unit, const ModelSource& source) {
    return text_embedder_key_of(unit, text_embedder_int8(source));
}

std::shared_ptr<ModelBase> produce_text_embedder(const ModelEntry& unit, const ModelSource& source,
                                                 const ContentKey& key) {
    const auto dir = unit.path.parent_path();
    const std::string& label = unit.name;
    TextEmbedderFacts facts;
    facts.shape = shape_of(dir);
    facts.shape.int8 = text_embedder_int8(source);
    facts.tokenizer = std::make_shared<Qwen3Tokenizer>(Qwen3Tokenizer::load(dir / "tokenizer.json"));
    // The pooling token as this tokenizer reads it, which must be the one the model expects and inside its
    // vocabulary (an index past it would fault the card).
    const auto end = facts.tokenizer->encode("<|endoftext|>");
    if (end.size() != 1 || end.front() != kTextEmbedEndToken || end.front() >= facts.shape.geometry.vocabulary)
        throw std::runtime_error("text embedder '" + label + "': its tokenizer's <|endoftext|> is not token " +
                                 std::to_string(kTextEmbedEndToken) + " inside its vocabulary");
    facts.end_token = end.front();
    // Floating tensors to bf16, but an INT8 linear's scale, which stays fp32.
    const auto is_scale = [](const std::string& name) {
        return name.size() > 13 && name.compare(name.size() - 13, 13, ".weight_scale") == 0;
    };
    SafetensorsFile::TensorPreparations transforms;
    for (const auto& name : source.keys())
        if (c10::isFloatingType(safetensors_dtype_to_torch(source.get(name)->dtype)) && !is_scale(name))
            transforms.emplace_back(name, c10::kBFloat16);
    auto source_owner = source.prepare(key.ref, transforms);
    const auto file = source.read();
    auto shape = shape_model(facts.shape);
    const bool int8 = facts.shape.int8;
    auto weights = std::make_shared<Weights>(master_from_module(*file, *shape, label, c10::kBFloat16,
        [](const std::string&, const torch::Tensor&) { return c10::kBFloat16; }, /*buffers=*/false,
        [&](Weights& master) {
            if (!int8) return;
            // Each linear's int8 weight and fp32 scale, from the file's `.weight` and `.weight_scale`, under the
            // module's buffer names; a group other than the kernel's is refused, not computed wrong.
            for (auto& [name, linear] : decoder_linears(shape)) {
                if (const auto quant = file->get(name + ".comfy_quant")) {
                    const auto blob = file->materialize_ready(name + ".comfy_quant", c10::kByte).contiguous();
                    const auto group = int8cr::convrot_group_from_json(
                        reinterpret_cast<const char*>(blob.const_data_ptr()), static_cast<std::size_t>(blob.numel()), name);
                    if (group != int8cr::kGroupSize)
                        throw std::runtime_error("text embedder " + name + ": ConvRot group " + std::to_string(group) +
                                                 " is not the kernel's " + std::to_string(int8cr::kGroupSize));
                }
                take_file_tensor(master, *file, name + ".weight_int8", name + ".weight", c10::kChar,
                                 linear->weight_int8.sizes().vec());
                take_file_tensor(master, *file, name + ".weight_int8_scale", name + ".weight_scale", c10::kFloat,
                                 linear->weight_int8_scale.sizes().vec());
            }
        }));
    facts.identity = "qwen3-text:" + key.hash.digest.hex();
    spdlog::info("text embedder: '{}' prepared ({} wide, {} layers, {}), identity {}", label,
                 facts.shape.geometry.hidden, facts.shape.geometry.layers, int8 ? "INT8 ConvRot" : "bf16",
                 facts.identity);
    LoadRecipe<Qwen3Model> recipe;
    recipe.build = [shape = facts.shape](Qwen3Model& model, const LoadContext&) { model = shape_model(shape); };
    if (int8) {
        recipe.admit = [label](const Gpu& card) {
            if (!int8cr::has_int8_tensorcores(card.device()))
                throw std::runtime_error("text embedder '" + label + "' is INT8, and " + card.device().str() +
                                         " has no int8 tensor cores");
        };
    }
    // (an INT8 linear's weight held as the GEMM multiplies by it, once: otherwise every forward transposes every
    // weight again)
    recipe.finish = [int8](Qwen3Model& model, const LoadContext&) {
        if (int8)
            for (auto& [name, linear] : decoder_linears(model)) linear->hold_int8_transposed();
        model->eval();
    };
    auto model = std::make_shared<Model<Qwen3Model>>(key,
        LoadSpec{.subkind = ModelSubkind::Qwen3TextEmbedder, .label = label, .dtype = c10::kBFloat16,
                 .load_stage = StageKind::LOAD_EMBED},
        std::move(recipe), std::move(facts));
    model->set_master(std::move(weights));
    return model;
}

const TextEmbedderFacts& text_facts(const std::shared_ptr<ModelBase>& prepared) {
    return facts_of<TextEmbedderFacts>(prepared);
}

}  // namespace

const std::string& text_embedder_identity(const std::shared_ptr<ModelBase>& prepared) {
    return text_facts(prepared).identity;
}

std::int64_t text_embedder_width(const std::shared_ptr<ModelBase>& prepared) {
    return text_facts(prepared).shape.geometry.hidden;
}

std::vector<std::int64_t> text_embedder_tokens(const std::shared_ptr<ModelBase>& prepared, const std::string& text,
                                               bool& truncated) {
    const auto& facts = text_facts(prepared);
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
            ids = facts.tokenizer->encode(text);
            break;
        }
        std::size_t cut = prefix;
        while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
        const auto space = text.find_last_of(" \t\r\n", cut);
        if (space != std::string::npos && space > cut / 2) cut = space;
        ids = facts.tokenizer->encode(text.substr(0, cut));
        if (static_cast<std::int64_t>(ids.size()) >= kTextEmbedMaxTokens) break;
    }
    truncated = static_cast<std::int64_t>(ids.size()) > kTextEmbedMaxTokens - 1;
    if (truncated) ids.resize(static_cast<std::size_t>(kTextEmbedMaxTokens - 1));
    ids.push_back(facts.end_token);
    return ids;
}

torch::Tensor text_embed(Qwen3Model& embedder, const torch::Tensor& ids, const torch::Tensor& last) {
    torch::NoGradGuard no_grad;
    // Every layer, then the final norm: the last hidden state, each row's at
    // its own last token. A row's padding comes after that token: causal
    // attention keeps it from reaching the row's real tokens.
    const auto hidden = embedder->norm->forward(embedder->encode_penultimate(ids));
    const auto rows = fb::arange(fb::dim(ids, 0), last.options());   // (a plan's trace: the batch symbol)
    const auto vectors = hidden.index({rows, last}).to(torch::kFloat32);                // [B, width]
    const auto length = at::linalg_vector_norm(vectors, 2, at::IntArrayRef{-1}, /*keepdim=*/true).clamp_min(1e-12);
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
    const auto& facts = text_facts(prepared);
    if (tokens <= 0 || tokens > kTextEmbedMaxTokens || batch <= 0)
        throw std::logic_error("text embed planning requires 1 to kTextEmbedMaxTokens tokens and a batch");
    const auto source = model_of<Qwen3Model>(prepared)->master();
    if (!source) throw std::logic_error("text embed planning requires the prepared text embedder");
    // The batch and the tokens are the template's symbols (a size of 1 a key count, PlanRequest::size).
    auto plans = shared_model_plans("embed", "qwen3_text", prepared, card,
        {{"batch", batch, 1}, {"tokens", tokens, 1}},
        [&](std::size_t, std::span<const plan::Dim> sizes, std::deque<StageResourcePlan>& traced) {
            torch::NoGradGuard no_grad;
            const auto& rows_in = sizes[0];
            const auto& length = sizes[1];
            auto& plan = traced.emplace_back();
            plan.representation = facts.shape.int8 ? "qwen3-text-embedder-int8-convrot" : "qwen3-text-embedder-bf16";
            // The stage's model, shape-only on Meta, bound to the master and held as materialise holds it (an INT8
            // weight transposed and padded): its storage is the resident weights, measured in its own scope
            // (constant work of the key's weights, never the stage's trace or pool); the trace below runs it.
            Qwen3Model traced_model{nullptr};
            {
                const plan::PlanTracePause untraced;
                {
                    const MetaAllocationTracePause unpooled;
                    traced_model = shape_model(facts.shape);
                }
                LoadStats loaded;
                const auto weights = measure_meta_load([&] {
                    loaded = restore_module_from_host(*traced_model, *source, torch::kMeta, c10::kBFloat16);
                    if (facts.shape.int8)
                        for (auto& [name, linear] : decoder_linears(traced_model)) linear->hold_int8_transposed();
                });
                if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
                    throw std::logic_error("text embedder prepared source does not match its module");
                plan.resident_weights_bytes = weights.live;
                plan.transient_load_bytes = weights.transient();
            }
            plan.initial_h2d_bytes = source->bytes();
            const auto& g = facts.shape.geometry;
            const auto pad8 = [](std::int64_t v) { return (v + 7) / 8 * 8; };
            if (facts.shape.int8) {
                // (the load's own transient: hold_int8_transposed builds a linear's
                // held form before its [N, K] form is freed, the largest linear's
                // weight twice for that moment -- in the loader's Weights scope, so
                // not the pool the load measure simulates, which stays held beside
                // it: added to it, from the shape)
                plan.transient_load_bytes = checked_resource_add(plan.transient_load_bytes, aligned_device_tensor_bytes(
                    static_cast<std::size_t>(pad8(g.intermediate) * pad8(g.hidden))));
            }
            // The stage's own forward, traced: text_embed over that model at the batch and token symbols. Its
            // INT8 linears allocate their temporaries on Dims (int8_convrot_linear).
            MetaOperatorPlanningScope operators(card.cuda_index(), plan,
                fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index()));
            MetaAllocationTraceScope trace(512, true);
            const auto index = torch::TensorOptions().device(torch::kMeta).dtype(torch::kLong);
            // (the run's device ids and last-token indices, sent by the stage)
            const auto ids = fb::empty({rows_in, length}, index);
            const auto last = fb::empty({rows_in}, index);
            const auto output = text_embed(traced_model, ids, last);
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            spdlog::info("[text-embed-plan] {} cuda={} {}x{} tokens: activations {:.1f} MiB, output {:.1f} MiB, "
                         "workspace {:.1f} MiB", prepared->key().ref.label, card.cuda_index(), rows_in.traced_value(),
                         length.traced_value(), draft.plan.activation_bytes / 1048576.0,
                         draft.plan.output_bytes / 1048576.0, draft.plan.workspace_reuse_bytes / 1048576.0);
            return std::vector<plan::PlanDraft>{std::move(draft)};
        });
    return std::move(plans.front());
}

std::shared_ptr<ModelBase> prepare_text_embedder(const std::string& name) {
    require_preparation_thread("text embedder");
    const auto unit = ready_unit_named(ModelKind::TextEmbedder, name, "text embedder");
    const auto source = text_embedder_source(unit);
    const auto key = text_embedder_key(unit, source);
    return ModelCache::system().pool_for(key.type()).get_or_produce(
        key, [&]() -> std::shared_ptr<ModelBase> { return produce_text_embedder(unit, source, key); });
}

bool text_embedder_is_warm(const std::string& name) {
    const auto unit = ready_unit_or_default(ModelKind::TextEmbedder, name);
    // (asked per scheduling pass: by both forms' keys, with no read of the file's header; one file has one form)
    return unit && (prepared_is_warm(text_embedder_key_of(*unit, true)) ||
                    prepared_is_warm(text_embedder_key_of(*unit, false)));
}

Qwen3Model text_embedder_on(torch::Device device, const std::string& name) {
    if (!device.is_cuda()) throw std::invalid_argument("text embedder device copy requires CUDA");
    const auto master = model_of<Qwen3Model>(prepared_from_plan(ModelSubkind::Qwen3TextEmbedder, name));
    return device_copy(master, Gpus::instance().card(device.index())).as<Qwen3Model>();
}

}  // namespace foxburrow
