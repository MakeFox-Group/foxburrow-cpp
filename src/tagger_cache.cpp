#include "foxburrow/plan_cache.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/model_source.hpp"
#include "foxburrow/dtype.hpp"
#include <ATen/cuda/CUDAContext.h>   // getCurrentCUDAStream — lane sync, not device sync
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/native_kernel_residency.hpp"
#include "foxburrow/gpus.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/jtp3.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/header_cache.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/convolution_plan.hpp"     // the seat plan's operator plans
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/sage_resource_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include <ATen/Context.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <optional>
#include <set>
#include <map>
#include <mutex>
#include <memory>
#include <thread>

namespace foxburrow {

namespace {

// Exact resident weight footprint of an already-loaded tagger module, on
// whatever device its parameters currently live on. The tagger runs no forward
// during load, so its weights ARE its load footprint; the forward's transient
// workspace is accounted separately via reserve_pinned_workspace.
template <typename Module>
std::size_t loaded_module_bytes(const Module& m) {
    torch::Device dev = torch::kCPU;
    for (const auto& p : m->parameters()) {
        if (p.defined()) { dev = p.device(); break; }
    }
    return resident_module_bytes(*m, dev);
}

}  // namespace

torch::Tensor Tagger::forward_image(const torch::Tensor& image, torch::Device device, c10::ScalarType) {
    auto input = prepare_image(image);
    input.image = transfer_prepared_tensor(input.image, device);
    if (input.coordinates.defined()) input.coordinates = transfer_prepared_tensor(input.coordinates, device);
    if (input.valid.defined()) input.valid = transfer_prepared_tensor(input.valid, device);
    return forward_prepared(input, device);
}
PreparedTaggerInput PILOT2Tagger::prepare_image(const torch::Tensor& image) const {
    return {jtp_preprocess(image, torch::kCPU, c10::kHalf), {}, {}, 0, 0};
}
PreparedTaggerInput JTP3Tagger::prepare_image(const torch::Tensor& image) const {
    auto input = jtp3_preprocess(image, torch::kCPU, c10::kBFloat16);
    return {std::move(input.patches), std::move(input.patch_coord), std::move(input.patch_valid), input.Hp, input.Wp};
}
PreparedTaggerInput Hydra35Tagger::prepare_image(const torch::Tensor& image) const {
    auto input = hydra35_preprocess(image, torch::kCPU, c10::kBFloat16);
    return {std::move(input.patches), std::move(input.patch_coord), std::move(input.patch_valid), input.Hp, input.Wp};
}

void Tagger::restore(const Weights& source, torch::Device device) {
    const auto loaded = restore_module_from_host(module(), source, device, source.dtype());
    if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
        throw std::runtime_error("tagger source differs from its device architecture");
    module().eval();
    bytes_ = resident_module_bytes(module(), device);
}

std::shared_ptr<Tagger> PILOT2Tagger::make_structure() const {
    return std::make_shared<PILOT2Tagger>(LoadedTagger{SigLIPViTTagger(static_cast<int>(tags_.size())), tags_});
}
std::shared_ptr<Tagger> JTP3Tagger::make_structure() const {
    return std::make_shared<JTP3Tagger>(LoadedJTP3{NaFlexViTHydra(model_->attn_pool->cfg_), tags_});
}
std::shared_ptr<Tagger> Hydra35Tagger::make_structure() const {
    return std::make_shared<Hydra35Tagger>(LoadedHydra35{Hydra35(model_->attn_pool->cfg_), tags_});
}

// ---------- PILOT2 wrapper ----------

PILOT2Tagger::PILOT2Tagger(LoadedTagger&& inner)
    : model_(std::move(inner.model)), tags_(std::move(inner.tags)) {
    bytes_ = loaded_module_bytes(model_);
}

torch::Tensor PILOT2Tagger::forward_prepared(const PreparedTaggerInput& input, torch::Device device)
{
    c10::cuda::OptionalCUDAGuard dev_guard;
    if (device.is_cuda())
        dev_guard.set_index(static_cast<c10::DeviceIndex>(device.index()));

    const auto& x = input.image;
    torch::Tensor probs;
    {
        torch::NoGradGuard ng;
        probs = model_->forward(x)[0];   // [num_tags] (post-GatedHead, already sigmoid×sigmoid)
        // Fence the TAGGER's device explicitly. A bare synchronize() syncs the
        // current device, which off the runner thread may not be the tagger's
        // device → the forward's stream is never actually fenced.
        if (device.is_cuda()) at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    return probs.to(torch::kFloat32).cpu().contiguous();
}

// ---------- JTP-3 wrapper ----------

JTP3Tagger::JTP3Tagger(LoadedJTP3&& inner)
    : model_(std::move(inner.model)), tags_(std::move(inner.tags)) {
    bytes_ = loaded_module_bytes(model_);
}

torch::Tensor JTP3Tagger::forward_prepared(const PreparedTaggerInput& input, torch::Device device)
{
    c10::cuda::OptionalCUDAGuard dev_guard;
    if (device.is_cuda())
        dev_guard.set_index(static_cast<c10::DeviceIndex>(device.index()));

    torch::Tensor logits;
    {
        torch::NoGradGuard ng;
        logits = model_->forward(input.image, input.coordinates, input.valid,
                                 input.grid_height, input.grid_width)[0];
        // Fence the TAGGER's device explicitly (see PILOT2 path): a bare
        // synchronize() syncs the current device, which off the runner thread
        // may not be the tagger's device → the forward's stream isn't fenced.
        if (device.is_cuda()) at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    // JTP-3 outputs raw logits. Apply sigmoid → [0, 1], then the RR Hydra
    // display rescale `2σ-1` that the official HF demo uses (app.py:
    //   `probits = logits[0].float().sigmoid_().mul_(2.0).sub_(1.0)  # scale to -1 to 1`).
    // In JTP-3's training convention `logit = 0` (sigmoid 0.5) means "no
    // opinion / absent" — NOT 50% probability of presence. The rescale shifts
    // that baseline to 0 so a threshold like 0.2 matches HF's slider.
    // We clamp negatives to 0 (definitely absent → filtered out by any
    // non-negative threshold). Returned tensor is in [0, 1], same interface
    // as PILOT2 — but interpreted on the HF scale. Threshold filtering MUST
    // happen on this post-rescale value (which jtp_top_tags does).
    auto probs = logits.to(torch::kFloat32).cpu().contiguous().sigmoid_();
    probs.mul_(2.0f).sub_(1.0f).clamp_(0.0f, 1.0f);
    return probs;
}

// ---------- Hydra 3.5 wrapper ----------

Hydra35Tagger::Hydra35Tagger(LoadedHydra35&& inner)
    : model_(std::move(inner.model)), tags_(std::move(inner.tags)) {
    bytes_ = loaded_module_bytes(model_);
}

torch::Tensor Hydra35Tagger::forward_prepared(const PreparedTaggerInput& input, torch::Device device)
{
    c10::cuda::OptionalCUDAGuard dev_guard;
    if (device.is_cuda())
        dev_guard.set_index(static_cast<c10::DeviceIndex>(device.index()));

    torch::Tensor logits;
    {
        torch::NoGradGuard ng;
        logits = model_->forward(input.image, input.coordinates, input.valid,
                                 input.grid_height, input.grid_width)[0];
        if (device.is_cuda())
            at::cuda::getCurrentCUDAStream(device.index()).synchronize();
    }
    // Hydra 3.5 scores are plain sigmoid(logit) — the axis its own
    // calibration (classification.py) thresholds on. Deliberately NO JTP-3
    // 2σ−1 rescale: that convention was JTP-3's "logit 0 = absent" baseline.
    return logits.to(torch::kFloat32).cpu().contiguous().sigmoid_();
}

// ---------- Cache ----------

namespace {

std::string make_key(const std::string& name, torch::Device device) {
    return name + "|" + device.str();
}

// Identify which model is in `dir/<name>` (or the bare file path).
// Returns one of "pilot2", "jtp3", or "" if not recognized.
struct ResolvedTaggerFiles {
    std::string kind;                       // "pilot2" or "jtp3"
    std::filesystem::path weights;
    std::filesystem::path tags_json;        // only for pilot2; empty for jtp3
};

ResolvedTaggerFiles resolve_tagger(const std::vector<std::filesystem::path>& dirs,
                                   const std::string& name)
{
    namespace fs = std::filesystem;
    for (const auto& d : dirs) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;

        // 1) <root>/<name>/ — could be either PILOT2 (model.safetensors+tags.json)
        //    or JTP-3 (single .safetensors with arch metadata).
        auto sub = d / name;
        if (fs::is_directory(sub, ec)) {
            auto pilot_w = sub / "model.safetensors";
            auto pilot_t = sub / "tags.json";
            if (fs::exists(pilot_w, ec) && fs::exists(pilot_t, ec)) {
                return {"pilot2", pilot_w, pilot_t};
            }
            // Any .safetensors in the subdir → assume JTP-3 single-file layout.
            for (auto& de : fs::directory_iterator(sub, ec)) {
                if (de.is_regular_file(ec) && de.path().extension() == ".safetensors") {
                    return {"jtp3", de.path(), {}};
                }
            }
        }

        // 2) <root>/<name>.safetensors with sibling tags.json (legacy single-tagger).
        auto pilot_w_flat = d / (name + ".safetensors");
        auto pilot_t_flat = d / "tags.json";
        if (fs::exists(pilot_w_flat, ec) && fs::exists(pilot_t_flat, ec)) {
            return {"pilot2", pilot_w_flat, pilot_t_flat};
        }
    }
    return {};
}

}  // namespace

void TaggerCache::set_dirs(std::vector<std::filesystem::path> dirs) {
    std::unique_lock lk(meta_mu_);
    dirs_ = std::move(dirs);
}

std::vector<std::filesystem::path> TaggerCache::dirs() const {
    std::shared_lock lk(meta_mu_);
    return dirs_;
}

std::vector<std::string> TaggerCache::available_names() const {
    namespace fs = std::filesystem;
    std::shared_lock lk(meta_mu_);
    std::set<std::string> uniq;
    for (const auto& d : dirs_) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) continue;
        for (const auto& de : fs::directory_iterator(d, ec)) {
            std::error_code ec2;
            if (de.is_directory(ec2)) {
                auto pilot_w = de.path() / "model.safetensors";
                auto pilot_t = de.path() / "tags.json";
                if (fs::exists(pilot_w, ec2) && fs::exists(pilot_t, ec2)) {
                    uniq.insert(de.path().filename().string());
                    continue;
                }
                // JTP-3 single-file in subdir
                for (auto& d2 : fs::directory_iterator(de.path(), ec2)) {
                    if (d2.is_regular_file(ec2) && d2.path().extension() == ".safetensors") {
                        uniq.insert(de.path().filename().string());
                        break;
                    }
                }
                continue;
            }
            if (de.is_regular_file(ec2) && de.path().extension() == ".safetensors") {
                if (fs::exists(d / "tags.json", ec2)) {
                    uniq.insert(de.path().stem().string());
                }
            }
        }
    }
    return {uniq.begin(), uniq.end()};
}

class TaggerModel final : public Model<Tagger> {
public:
    using PinPredicate = std::function<bool(int)>;
    TaggerModel(ContentKey key, std::shared_ptr<Tagger> blueprint,
                SafetensorsFile& file, PinPredicate pinned)
        : Model<Tagger>(std::move(key)), blueprint_(std::move(blueprint)), pinned_(std::move(pinned)) {
        auto source = std::make_shared<Weights>(this->key().ref.label, "",
            blueprint_->module().parameters().front().scalar_type(), -1);
        const auto retain = [&](const auto& named) {
            for (const auto& parameter : named) {
                source->retain_storage(file.storage_for(parameter.value().const_data_ptr()));
                source->insert(parameter.key(), parameter.value().detach());
            }
        };
        retain(blueprint_->module().named_parameters());
        retain(blueprint_->module().named_buffers());
        source->finalize();
        set_master(std::move(source));
    }
    const std::shared_ptr<Tagger>& blueprint() const { return blueprint_; }
protected:
    DeviceCopy materialise(Gpu& card) override {
        fb::AllocOwnerScope owner(alloc_owner_ref());
        fb::LifetimeScope lifetime(fb::Lifetime::Weights);
        const auto label = key().ref.label;
        const std::string kind = blueprint_->architecture() == "jtp_pilot2" ? "pilot2" : "jtp3";
        fb::WeightTenantScope tenant(component_tenant(label, kind));
        ComponentLoadScope load(StageKind::LOAD_CHECKPOINT, stage_model_or(label));
        auto tagger = [&] {
            ShapeModuleConstructionScope shape;
            return blueprint_->make_structure();
        }();
        tagger->restore(*master(), card.device());
        DeviceCopy copy(tagger, tagger->parameter_bytes());
        ComponentTenancy entry;
        entry.family = "tagger";
        entry.subkind = kind;
        entry.label = label;
        entry.payload = key().hash;
        entry.bytes = tagger->parameter_bytes();
        entry.pinned_by_policy = pinned_ && pinned_(card.cuda_index());
        std::weak_ptr<ModelBase> self = weak_from_this();
        entry.unload = [self, device = card.cuda_index()] {
            const auto owner = self.lock();
            return !owner || owner->drop_copy_idx(device);
        };
        copy.set_token(card.register_model(std::move(entry)));
        return copy;
    }
private:
    std::shared_ptr<Tagger> blueprint_;
    PinPredicate pinned_;
};

PreparedTaggerInput prepare_tagger_image(const std::shared_ptr<ModelBase>& prepared,
    const torch::Tensor& image) {
    const auto model = std::dynamic_pointer_cast<TaggerModel>(prepared);
    if (!model) throw std::logic_error("tagger image preparation requires its source master");
    return model->blueprint()->prepare_image(image);
}

std::shared_ptr<ModelBase> TaggerCache::prepare(const std::string& requested) {
    if (fb::ExecutionScope::current())
        throw std::logic_error("tagger disk preparation cannot occupy a GPU execution");
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) throw std::runtime_error("no tagger models installed");
        const auto preferred = std::find(names.begin(), names.end(), "JTP-3");
        name = preferred == names.end() ? names.front() : *preferred;
    }
    const auto resolved = resolve_tagger(dirs(), name);
    if (resolved.kind.empty()) throw std::runtime_error("tagger not found: " + name);
    const ModelSource source(resolved.weights);
    const auto source_digest = source.content_tag();
    const auto labels = resolved.tags_json.empty() ? std::optional<FileContentIdentity>{}
        : std::optional<FileContentIdentity>{file_content_identity(resolved.tags_json)};
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Tagger, name};
    const auto dtype = resolved.kind == "pilot2" ? c10::kHalf : c10::kBFloat16;
    key.hash = component_representation_hash(payload_hash_of(source_digest + ":" +
        (labels ? labels->sha256 : "embedded-labels")), dtype, "tagger");
    {
        std::unique_lock lk(meta_mu_);
        prepared_keys_[name] = key;
    }
    return ModelCache::system().pool_for(key.type()).get_or_produce(key, [&]() -> std::shared_ptr<ModelBase> {
        SafetensorsFile::TensorPreparations transforms;
        for (const auto& name : source.keys()) {
            const auto entry = source.get(name);
            if (entry && c10::isFloatingType(safetensors_dtype_to_torch(entry->dtype)))
                transforms.emplace_back(name, dtype);
        }
        auto source_owner = source.prepare(key.ref, transforms);
        auto file = source.read();
        ShapeModuleConstructionScope construction;
        std::shared_ptr<Tagger> blueprint;
        if (resolved.kind == "pilot2") {
            blueprint = std::make_shared<PILOT2Tagger>(prepare_jtp_tagger(*file, resolved.tags_json, c10::kHalf));
        } else {
            const auto found = file->metadata().find("modelspec.architecture");
            if (found != file->metadata().end() && found->second == "naflexvit_so400m_patch16_siglip+rr_hydra2")
                blueprint = std::make_shared<Hydra35Tagger>(prepare_hydra35_tagger(*file, c10::kBFloat16));
            else
                blueprint = std::make_shared<JTP3Tagger>(prepare_jtp3_tagger(*file, c10::kBFloat16));
        }
        if (labels && FileVersion::read(resolved.tags_json) != labels->version)
            throw std::runtime_error("tagger source changed during CPU preparation");
        return std::make_shared<TaggerModel>(key, std::move(blueprint), *file,
            [this, name](int device) { return is_pinned(name, torch::Device(torch::kCUDA, device)); });
    });
}

bool TaggerCache::is_warm(const std::string& requested) const {
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) return false;
        const auto preferred = std::find(names.begin(), names.end(), "JTP-3");
        name = preferred == names.end() ? names.front() : *preferred;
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

std::shared_ptr<Tagger> TaggerCache::get(const std::string& name, torch::Device device,
                                       c10::ScalarType) {
    if (!device.is_cuda()) throw std::invalid_argument("tagger execution needs a CUDA device");
    const auto plan = StageResourcePlanScope::current();
    if (!plan) throw std::logic_error("tagger GPU execution needs a committed resource plan");
    std::shared_ptr<ModelBase> owner;
    {
        for (const auto& candidate : plan->prepared_models)
            if (candidate && candidate->key().ref.subkind == ModelSubkind::Tagger &&
                (name.empty() || candidate->key().ref.label == name)) {
                owner = candidate;
                break;
            }
        if (!owner) throw std::logic_error("tagger GPU stage has no prepared source owner");
    }
    return owner->copy_on(Gpus::instance().card(device.index())).ptr_as<Tagger>();
}

// ---------- Residency + pinning ----------

std::size_t TaggerCache::bytes_on_device(torch::Device device) const {
    std::size_t bytes = 0;
    for (const auto& entry : Gpus::instance().card(device.index()).residency_snapshot())
        if (entry.family == "tagger") bytes += entry.bytes;
    return bytes;
}

void TaggerCache::pin_model(const std::string& name, torch::Device device) {
    {
        std::unique_lock lock(meta_mu_);
        pinned_.insert(make_key(name, device));
    }
    auto& card = Gpus::instance().card(device.index());
    for (const auto& entry : card.residency_snapshot())
        if (entry.family == "tagger" && entry.label == name)
            card.pin_model(entry.token, true, true);
}

bool TaggerCache::is_pinned(const std::string& name, torch::Device device) const {
    std::shared_lock rl(meta_mu_);
    return pinned_.count(make_key(name, device)) > 0;
}

TaggerCache& global_tagger_cache() {
    static TaggerCache inst;
    return inst;
}

namespace {
// A tag job's plan, written by hand against the tagger's own modules (§5.3 "thin uses"): a ResourceLiveness
// simulation whose shapes are Dims (the token grid's sides symbols in a template), its library operators and
// its work operator uses of the plan (under the MetaOperatorPlanningScope plan_tagger_grid opens).
class TaggerTrace {
public:
    using Value = ResourceLiveness::Value;
    using Dim = plan::Dim;
    explicit TaggerTrace(c10::ScalarType dtype) : dtype_(dtype) {}
    ResourceLiveness live{true};
    Value tensor(plan::Shape shape) { return live.tensor(std::move(shape), dtype_); }
    Value linear(const Value& input, const nn::Linear& module) {
        auto shape = input.shape;
        // (a declaration check on constants of the architecture: traced, never a guard)
        if (shape.empty() || shape.back().traced_value() != module->weight.size(1))
            throw std::logic_error("tagger linear declaration disagrees with source shape");
        const auto rows = plan::floordiv(plan::product(shape), shape.back());
        fb::count_work(rows * (2 * module->weight.size(0) * module->weight.size(1)), 1);
        shape.back() = Dim(module->weight.size(0));
        return live.tensor(std::move(shape), input.dtype);
    }
    Value norm(const Value& input) {
        auto result = live.like(input);
        auto stats = input.shape;
        stats.back() = Dim(1);
        const auto mean = live.tensor(stats, c10::kFloat);
        const auto rstd = live.tensor(stats, c10::kFloat);
        invocations(1);
        return result;
    }
    Value rms(const Value& input) {
        auto source = live.cast(input, c10::kFloat);
        Value inverse;
        {
            auto square = live.like(source);
            auto reduced = input.shape;
            reduced.back() = Dim(1);
            auto mean = live.tensor(reduced, c10::kFloat);
            simulated_reduction(live, input.shape, static_cast<int>(input.shape.size()) - 1, c10::kFloat);
            auto epsilon = live.like(mean);
            inverse = live.like(mean);
        }
        const auto product = live.like(source);
        invocations(6);
        return live.cast(product, input.dtype);
    }
    Value attention(const Value& q, const Value& k, const Value& v, bool masked) {
        AttentionGeometry geometry;   // (its flags; the sizes are the use's, from the shapes)
        geometry.batch = q.shape[0].traced_value(); geometry.heads = q.shape[1].traced_value();
        geometry.kv_heads = k.shape[1].traced_value(); geometry.query_tokens = q.shape[2].traced_value();
        geometry.key_tokens = k.shape[2].traced_value(); geometry.query_width = q.shape[3].traced_value();
        geometry.value_width = v.shape[3].traced_value(); geometry.dtype = q.dtype;
        geometry.has_mask = masked; geometry.boolean_mask = masked;
        plan::Shape mask;
        if (masked) {
            mask = {Dim(1), Dim(1), Dim(1), k.shape[2]};
            geometry.mask_shape = plan::traced_values(mask);
        }
        return simulated_attention(live, geometry, q.shape, k.shape, v.shape, mask);
    }
    Value block(const Value& input, SigLIPBlockImpl& module) {
        auto normalized = norm(input);
        auto packed = linear(normalized, module.qkv);
        const auto& b = input.shape[0];
        const auto& n = input.shape[1];
        const auto& d = input.shape[2];
        const auto q = live.reshape(packed, {b, Dim(module.num_heads_), n, Dim(module.head_dim_)});
        auto attended = attention(q, q, q, false);
        attended = tensor({b, n, d});
        auto projected = linear(attended, module.proj);
        auto residual = live.like(input);
        auto normalized2 = norm(residual);
        auto hidden_projection = linear(normalized2, module.mlp_fc1);
        auto hidden = live.like(hidden_projection);
        hidden_projection = {};
        auto output_projection = linear(hidden, module.mlp_fc2);
        invocations(3);
        return live.like(residual);
    }
    Value block(const Value& input, NaFlexBlockImpl& module) {
        Value residual;
        {
            auto normalized = norm(input);
            auto packed = linear(normalized, module.attn->qkv);
            const auto& b = input.shape[0];
            const auto& n = input.shape[1];
            const auto& d = input.shape[2];
            const auto q = live.reshape(packed, {b, Dim(kJTP3NumHeads), n, plan::floordiv(d, Dim(kJTP3NumHeads))});
            auto attended = attention(q, q, q, true);
            attended = tensor({b, n, d});
            auto projection = linear(attended, module.attn->proj);
            residual = live.like(input);
        }
        auto normalized = norm(residual);
        auto hidden = linear(normalized, module.mlp->fc1);
        hidden = live.like(hidden);
        auto output = linear(hidden, module.mlp->fc2);
        invocations(3);
        return live.like(residual);
    }
    Value feed_forward(const Value& input, const nn::Linear& in, const nn::Linear& out) {
        auto value = norm(input);
        value = linear(value, in);
        {
            auto half_shape = value.shape;
            half_shape.back() = plan::floordiv(half_shape.back(), Dim(2));
            auto gate = tensor(half_shape);
            auto gated = tensor(half_shape);
            value = std::move(gated);
        }
        invocations(2);
        return linear(value, out);
    }
private:
    // Kernels whose work the plan does not cost (as counted before: invocations only).
    static void invocations(std::int64_t count) { fb::count_work(Dim(0), count); }
    c10::ScalarType dtype_;
};
}

namespace {
// The draft of one tag job whose picture makes the token grid (rows, columns), traced from the tagger's own
// modules: its plan is `plan` (in shared_model_plans' deque). Its sides are Dims: a template's symbols (only the
// position embedding's resize reads them).
plan::PlanDraft plan_tagger_grid(const std::shared_ptr<TaggerModel>& model, const Gpu& card, const plan::Dim& rows,
                                 const plan::Dim& columns, std::size_t workspace, StageResourcePlan& plan) {
    const auto source = model->master();
    auto& module = model->blueprint()->module();
    plan.representation = model->blueprint()->architecture();
    for (const auto& name : source->keys())
        plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes,
            aligned_device_tensor_bytes(source->get(name)->nbytes()));
    plan.initial_h2d_bytes = source->bytes();
    TaggerTrace trace(source->dtype());
    {
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, workspace);
        if (auto* pilot = dynamic_cast<SigLIPViTTaggerImpl*>(&module)) {
            const auto input = trace.live.external_tensor({1, 3, kJTPImageSize, kJTPImageSize}, source->dtype());
            const auto& conv = pilot->patch_embed_proj;
            auto value = simulated_convolution(trace.live, input.shape, source->dtype(), conv->weight,
                                               {conv->stride_, conv->stride_}, {conv->padding_, conv->padding_},
                                               {conv->dilation_, conv->dilation_}, conv->groups_);
            value = trace.live.reshape(value, {1, kJTPNumPatches, kJTPEmbedDim});
            value = trace.live.like(value);
            for (const auto& block : *pilot->blocks)
                value = trace.block(value, *block->as<SigLIPBlockImpl>());
            value = trace.norm(value);
            const auto& pool = pilot->attn_pool;
            auto latent = trace.tensor({1, 1, kJTPEmbedDim});
            auto query = trace.linear(latent, pool->q);
            query = trace.live.reshape(query, {1, pool->num_heads_, 1, pool->head_dim_});
            auto kv = trace.linear(value, pool->kv);
            const auto key = trace.live.reshape(kv, {1, pool->num_heads_, kJTPNumPatches, pool->head_dim_});
            auto attended = trace.attention(query, key, key, false);
            attended = trace.tensor({1, 1, kJTPEmbedDim});
            auto projected = trace.linear(attended, pool->proj);
            auto pooled = trace.live.like(latent);
            auto hidden = trace.norm(pooled);
            auto hidden1 = trace.linear(hidden, pool->mlp_fc1);
            auto gelu = trace.live.like(hidden1);
            hidden = trace.linear(gelu, pool->mlp_fc2);
            pooled = trace.live.like(pooled);
            auto head = trace.linear(pooled, pilot->head->linear);
            auto scores = trace.tensor({1, pilot->num_classes_});
            auto gates = trace.live.like(scores);
            auto result = trace.live.like(scores);
            auto fp32 = trace.live.cast(result, c10::kFloat);
            (void)head; (void)gates; (void)fp32;
        } else {
            const auto pixels = trace.live.external_tensor({1, kJTP3MaxSeqLen, kJTP3PatchInDim}, source->dtype());
            const auto coordinates = trace.live.external_tensor({1, kJTP3MaxSeqLen, 2}, c10::kLong);
            const auto valid = trace.live.external_tensor({1, kJTP3MaxSeqLen}, c10::kBool);
            (void)coordinates; (void)valid;
            auto* hydra = dynamic_cast<NaFlexViTHydraImpl*>(&module);
            auto* hydra35 = dynamic_cast<Hydra35Impl*>(&module);
            if (!hydra && !hydra35) throw std::logic_error("unsupported tagger architecture declaration");
            const auto& embeds = hydra ? hydra->embeds : hydra35->embeds;
            const auto& blocks = hydra ? hydra->blocks : hydra35->blocks;
            auto value = trace.linear(pixels, embeds->proj);
            {
                auto position = trace.live.tensor({1, kJTP3EmbedDim, kJTP3PosEmbedH, kJTP3PosEmbedW}, c10::kFloat);
                auto horizontal = trace.live.tensor({1, kJTP3EmbedDim, kJTP3PosEmbedH, columns}, c10::kFloat);
                auto resized = trace.live.tensor({1, kJTP3EmbedDim, rows, columns}, c10::kFloat);
                auto converted = trace.live.cast(resized, source->dtype());
                (void)position; (void)horizontal; (void)converted;
            }
            for (const auto& block : *blocks)
                value = trace.block(value, *block->as<NaFlexBlockImpl>());
            value = trace.norm(value);
            const auto& kv_module = hydra ? hydra->attn_pool->kv : hydra35->attn_pool->kv;
            const auto& query_weight = hydra ? hydra->attn_pool->q : hydra35->attn_pool->q;
            const auto heads = query_weight.size(0), classes = query_weight.size(1), width = query_weight.size(2);
            auto kv = trace.linear(value, kv_module);
            auto key = trace.live.reshape(kv, {1, heads, kJTP3MaxSeqLen, width});
            key = trace.rms(key);
            const auto values = trace.live.reshape(kv, {1, heads, kJTP3MaxSeqLen, width});
            // The learned query is retained weight storage; this value intentionally
            // overbounds the contiguous query normalization accepted by attention.
            auto query = trace.tensor({1, heads, classes, width});
            auto attended = trace.attention(query, key, values, true);
            auto pooled = trace.tensor({1, classes, heads * width});
            if (hydra) {
                if (hydra->attn_pool->has_ff) {
                    auto ff = trace.feed_forward(pooled, hydra->attn_pool->ff_in, hydra->attn_pool->ff_out);
                    pooled = trace.live.like(pooled);
                }
                const auto output_width = hydra->attn_pool->out_proj_weight.size(2);
                auto projected = trace.tensor({1, classes, output_width});
                auto gate = trace.tensor({1, classes, output_width / 2});
                auto result = trace.live.like(gate);
                auto fp32 = trace.live.cast(result, c10::kFloat);
                (void)projected; (void)fp32;
            } else {
                {
                    auto ff = trace.feed_forward(pooled, hydra35->attn_pool->ff->proj_in, hydra35->attn_pool->ff->proj_out);
                    pooled = trace.live.like(pooled);
                }
                for (const auto& item : *hydra35->attn_pool->mid_blocks) {
                    auto* block = item->as<Hydra35MidBlockImpl>();
                    auto projected_query = trace.linear(pooled, block->q_proj);
                    projected_query = trace.live.reshape(projected_query, {1, heads, classes, width});
                    projected_query = trace.rms(projected_query);
                    auto result = trace.attention(projected_query, key, values, true);
                    result = trace.tensor({1, classes, heads * width});
                    auto output = trace.linear(result, block->o_proj);
                    auto residual = trace.live.like(pooled);
                    auto ff = trace.feed_forward(residual, block->ff->proj_in, block->ff->proj_out);
                    pooled = trace.live.like(residual);
                }
                auto product = trace.live.like(pooled);
                auto result = trace.tensor({1, classes});
                auto fp32 = trace.live.cast(result, c10::kFloat);
                (void)product; (void)fp32;
            }
        }
    }
    auto draft = fb::draft_of(plan);
    trace.live.finish(draft, plan::Dim(0));   // (the logits are counted in the activation)
    return draft;
}

// A tag job's plan for the token grid `grid`, from plan_stage: the grid's sides are the template's symbols (a
// side of 1 a key count, PlanRequest::size). Never remembered: the seat's sweep asks thousands of grids once
// (PlanRequest::memoize).
StageResourcePlan tagger_grid_plan(const std::shared_ptr<TaggerModel>& model,
                                   const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                   std::pair<int, int> grid) {
    // (the op names the architecture: the trace walks its module, whose head split and convolutions are the
    // architecture's constants, beyond what the master's layout fixes)
    auto plans = shared_model_plans("tag", "tagger:" + model->blueprint()->architecture(), prepared, card,
        {{"grid_high", grid.first, 1}, {"grid_wide", grid.second, 1}},
        [&](std::size_t workspace, std::span<const plan::Dim> sizes, std::deque<StageResourcePlan>& traced) {
            return std::vector<plan::PlanDraft>{
                plan_tagger_grid(model, card, sizes[0], sizes[1], workspace, traced.emplace_back())};
        }, /*memoize=*/false);
    return std::move(plans.front());
}
}  // namespace

namespace {
// The device copies of a tag job's prepared input: what
// Stage::resource_plans_for_inputs adds to the plan of a real tag stage as
// its input_copy_bytes. The prepared input has one shape per architecture,
// whatever the picture (a NaFlex tagger pads its patch sequence to the whole
// length).
std::size_t tagger_input_copy_bytes(const Tagger& tagger, c10::ScalarType dtype) {
    const auto bytes = [](std::vector<std::int64_t> shape, c10::ScalarType type) {
        return aligned_device_tensor_bytes(ResourceLiveness::bytes(shape, type));
    };
    if (tagger.architecture() == "jtp_pilot2")
        return bytes({1, 3, kJTPImageSize, kJTPImageSize}, dtype);
    return checked_resource_add(bytes({1, kJTP3MaxSeqLen, kJTP3PatchInDim}, dtype),
        checked_resource_add(bytes({1, kJTP3MaxSeqLen, 2}, c10::kLong),
                             bytes({1, kJTP3MaxSeqLen}, c10::kBool)));
}
// Per card and tagger source, as tagger_seat_budget found them: the token
// grid (rows, columns) whose plan holds the most working memory (the picture
// the seat's first forward is run with), and the seat's plan.
// (one per card: a seat sized again, for another tagger source, replaces it. A card is a tagger card for the
// life of the process (main.cpp's mark_tagger), so a record is never orphaned; it holds the source it was sized
// from, through the plan's prepared model, only until the card sizes again, and the seat holds that source
// loaded meanwhile in any case)
struct SeatRecord {
    std::string source;   // the tagger source's payload digest
    std::pair<int, int> largest{1, 1};
    std::shared_ptr<const StageResourcePlan> plan;
    // (a load into the seat succeeded under this plan: only then do tag jobs commit it, so a plan sized for
    // another source is never committed to the tagger already on the card)
    bool loaded = false;
};
std::mutex seat_mutex;
// (function-local, made on first use: after CUDA. A record holds its tagger's prepared model through the plan,
// whose device copy must be freed while the CUDA runtime lives; a namespace-scope map is made before main, so
// destroyed after the runtime's own teardown, and its model's frees then cannot be fenced: 336 spans
// quarantined at exit, 12-17. Statics are destroyed in reverse order of construction. main's teardown empties
// it first in any case: release_tagger_seats.)
std::map<int, SeatRecord>& seat_records() {
    static std::map<int, SeatRecord> records;
    return records;
}
// Per card, the tagger source (payload digest) whose sizing found a defect of the trace (a std::logic_error,
// such as grids planning working memory in different layouts): the same source is not swept again (seconds on
// the tagger lane, every retry) until it changes; each retry says so instead.
std::map<int, std::string> failed_sizings;

// Each byte field of `into` raised to `grid`'s (one plan serves every picture, so it holds every grid's
// largest of each), and any operator plan `grid` holds that `into` has none matching (every grid's are the same
// geometries: none is expected; matched by geometry, not by pointer, so a re-prepared plan is not doubled).
// Every grid of one tagger has the same layout of working memory (StageResourcePlan::workspace_bytes: reused or
// not), so the raised plan's working memory is at least every grid's own; grids that differ there are a defect
// of the trace, said at once, never summed into a figure below one of them.
void raise_seat_plan(StageResourcePlan& into, const StageResourcePlan& grid, int cuda) {
    if ((into.workspace_reuse_bytes == 0) != (grid.workspace_reuse_bytes == 0))
        throw std::logic_error("tagger seat: token grids plan working memory in different layouts "
                               "(reused in one, not in another)");
    for (auto field : {&StageResourcePlan::resident_weights_bytes, &StageResourcePlan::streaming_ring_bytes,
                       &StageResourcePlan::graph_storage_bytes, &StageResourcePlan::workspace_reuse_bytes,
                       &StageResourcePlan::retained_input_bytes, &StageResourcePlan::input_copy_bytes,
                       &StageResourcePlan::output_bytes, &StageResourcePlan::activation_bytes,
                       &StageResourcePlan::library_workspace_bytes, &StageResourcePlan::transient_load_bytes,
                       &StageResourcePlan::external_bytes, &StageResourcePlan::first_run_code_bytes})
        into.*field = std::max(into.*field, grid.*field);
    const auto merge = [](auto& mine, const auto& theirs, const auto& same) {
        for (const auto& plan : theirs)
            if (std::none_of(mine.begin(), mine.end(), [&](const auto& held) { return same(*held, *plan); }))
                mine.push_back(plan);
    };
    merge(into.attention_plans, grid.attention_plans,
          [cuda](const AttentionPlan& a, const AttentionPlan& b) { return a.matches(cuda, b.geometry()); });
    merge(into.convolution_plans, grid.convolution_plans,
          [cuda](const ConvolutionPlan& a, const ConvolutionPlan& b) { return a.matches(cuda, b.geometry()); });
    merge(into.nvfp4_plans, grid.nvfp4_plans, [](const nvfp4::LinearPlan& a, const nvfp4::LinearPlan& b) {
        return a.cuda_index == b.cuda_index && a.m == b.m && a.n == b.n && a.k == b.k && a.with_bias == b.with_bias
            && a.workspace_bytes == b.workspace_bytes;
    });
    merge(into.sage_plans, grid.sage_plans, [](const SageAttentionPlan& a, const SageAttentionPlan& b) {
        return a.matches(b.cuda_index, b.geometry, b.return_lse);
    });
}
}  // namespace

void release_tagger_seats() noexcept {
    // (moved out under the lock, destroyed after it: a plan's last reference frees device memory)
    std::map<int, SeatRecord> dropped;
    try {
        std::lock_guard lock(seat_mutex);
        dropped.swap(seat_records());
    } catch (...) {}   // (a lock error: the records are left to the static's own destruction)
}

fb::VmmSpace::ExecutionBudget tagger_seat_budget(const std::shared_ptr<ModelBase>& prepared,
    const Gpu& card) {
    const auto model = std::dynamic_pointer_cast<TaggerModel>(prepared);
    if (!model) throw std::logic_error("a tagger seat is sized from the tagger's prepared source");
    const auto source = prepared->key().hash.digest.hex();
    {
        std::lock_guard lock(seat_mutex);
        if (const auto failed = failed_sizings.find(card.cuda_index());
            failed != failed_sizings.end() && failed->second == source)
            throw std::logic_error("tagger seat: this source's sizing found a defect before and the source is "
                                   "unchanged; not swept again until it changes");
    }
    const auto copies = tagger_input_copy_bytes(*model->blueprint(), model->master()->dtype());
    fb::VmmSpace::ExecutionBudget budget;
    std::pair<int, int> largest{1, 1};   // the grid whose plan holds the most working memory
    std::size_t largest_working = 0;
    std::size_t largest_rank = 0;          // (its place in rows-then-columns order: ties go to the earliest)
    std::optional<StageResourcePlan> seat;   // (the largest grid's plan, raised to every grid's fields)
    std::vector<StageResourcePlan> others;
    // (each grid's plan as a job of that grid gets it: evaluated from the key's template, never remembered)
    // (rank: the grid's place in rows-then-columns order, so the grid kept as largest is the same whatever the
    //  order the grids are visited in: the most working memory, then the earliest)
    const auto hold = [&](std::pair<int, int> grid, std::size_t rank) {
        auto plan = tagger_grid_plan(model, prepared, card, grid);
        plan.input_copy_bytes = checked_resource_add(plan.input_copy_bytes, copies);
        if (!seat || plan.workspace_bytes() > largest_working ||
            (plan.workspace_bytes() == largest_working && rank < largest_rank)) {
            largest = grid;
            largest_working = plan.workspace_bytes();
            largest_rank = rank;
            if (seat) others.push_back(std::move(*seat));
            seat = std::move(plan);
        } else {
            raise_seat_plan(*seat, plan, card.cuda_index());
        }
    };
    // (the seat's plan and budget, remembered for every tag job and the seat's first forward)
    const auto remember = [&] {
        for (const auto& other : others) raise_seat_plan(*seat, other, card.cuda_index());
        budget.bytes[0] = seat->durable_bytes();
        budget.bytes[1] = seat->workspace_bytes();
        budget.bytes[2] = seat->external_bytes;
        std::lock_guard lock(seat_mutex);
        seat_records()[card.cuda_index()] = SeatRecord{prepared->key().hash.digest.hex(), largest,
                                              std::make_shared<const StageResourcePlan>(std::move(*seat))};
    };
    if (model->blueprint()->architecture() == "jtp_pilot2") {
        // (one input shape, whatever the picture: one plan)
        hold({1, 1}, 0);
        remember();
        spdlog::info("[tagger] seat cuda={} jtp_pilot2: one grid; durable {} MiB, working {} MiB, external {} MiB",
                     card.cuda_index(), budget.bytes[0] >> 20, budget.bytes[1] >> 20, budget.bytes[2] >> 20);
        return budget;
    }
    // EVERY TOKEN GRID A PICTURE CAN MAKE, not a few shapes taken to be the
    // largest. A plan's working memory is not monotonic in the grid: the
    // position embedding is resized to the grid, and where those temporaries
    // fall among the blocks the forward reuses decides the total. (Sized from
    // a square, the widest and the tallest input, the seat was 1.2 MiB short
    // of what a 256x4096 picture's plan asked: glucose, 2026-10-08.)
    //
    // The grids are those of jtp3_grid_for_image: rows and columns of whole
    // patches, their product within the sequence, and neither side beyond
    // what the largest input edge the burrow reads can make.
    const int side = max_input_edge_limit() > 0
        ? std::clamp(max_input_edge_limit() / kJTP3PatchSize, 1, kJTP3MaxSeqLen)
        : kJTP3MaxSeqLen;
    const auto begin = std::chrono::steady_clock::now();
    std::size_t grids = 0;
    try {
        std::vector<std::pair<std::pair<int, int>, std::size_t>> order;   // (grid, rank)
        for (int rows = 1; rows <= side; ++rows)
            for (int columns = 1; columns <= side && rows * columns <= kJTP3MaxSeqLen; ++columns)
                order.push_back({{rows, columns}, order.size()});
        // Each key's symbols' extremes first, then the rest: R3 covers a symbol once it is verified at two values
        // and a value lies inside the verified range (E19), so the two extremes cover every value between, and
        // every symbol of every key is covered after a handful of full traces. A side of 1 is
        // a key count, not a symbol (PlanRequest::size, S3), so the grids are three keys: one row (the width a
        // symbol), one column (the height), and both sides 2 or more (both symbols). Each key's extremes are
        // taken with the other side at its least: 1 for the first two, 2 for the third (whose sides reach
        // maxseq / 2). The order is what this buys: swept rows-then-columns with nothing first, every new side
        // lies past the range verified so far and is traced in full (measured 12-17, before any spread: 1,670
        // full traces in a 5,044-grid sweep). The set of grids, the seat (each field's largest over every grid)
        // and the largest grid (ties by rank) are unchanged: only the order is.
        std::vector<std::pair<int, int>> first;
        const auto spread = [&](int least, int other) {
            const int most = std::min(side, kJTP3MaxSeqLen / other);
            if (most < least) return;
            // (each grid once: least == other names one grid both ways, and least == most one value)
            const auto add = [&](std::pair<int, int> grid) {
                if (std::find(first.begin(), first.end(), grid) == first.end()) first.push_back(grid);
            };
            for (const int value : {least, most}) {
                add({value, other});
                add({other, value});
            }
        };
        spread(2, 1);
        spread(2, 2);
        std::stable_partition(order.begin(), order.end(), [&](const auto& entry) {
            return std::find(first.begin(), first.end(), entry.first) != first.end();
        });
        for (const auto& [grid, rank] : order) {
            hold(grid, rank);
            ++grids;
        }
        remember();
    } catch (const std::logic_error&) {
        // (a defect of the trace, remembered for this source: above)
        std::lock_guard lock(seat_mutex);
        failed_sizings[card.cuda_index()] = source;
        throw;
    }
    // (working: the one plan's, which holds each part at its largest over every grid; the largest single
    // picture's beside it, so what serving every picture with one plan costs is in the log)
    spdlog::info("[tagger] seat cuda={} {}: {} grids sized in {:.0f} ms; durable {} MiB, working {} MiB "
                 "(largest picture {} MiB at {}x{}), external {} MiB", card.cuda_index(),
                 model->blueprint()->architecture(), grids,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(),
                 budget.bytes[0] >> 20, budget.bytes[1] >> 20, largest_working >> 20, largest.first, largest.second,
                 budget.bytes[2] >> 20);
    return budget;
}

std::shared_ptr<const StageResourcePlan> tagger_seat_plan(const Gpu& card) {
    std::lock_guard lock(seat_mutex);
    const auto found = seat_records().find(card.cuda_index());
    return found == seat_records().end() || !found->second.loaded ? nullptr : found->second.plan;
}

bool tagger_seat_sized_for(const Gpu& card, const ModelBase& prepared) {
    std::lock_guard lock(seat_mutex);
    const auto found = seat_records().find(card.cuda_index());
    return found != seat_records().end() && found->second.source == prepared.key().hash.digest.hex();
}

void load_seated_tagger(Gpu& card, const std::shared_ptr<ModelBase>& prepared,
    c10::cuda::CUDAStream stream) {
    const auto execution = card.tagger_execution();
    if (!execution || card.tagger_seat() != Gpu::TaggerSeat::Claimed)
        throw std::logic_error("a tagger is loaded only into the seat its card has claimed");
    const auto model = std::dynamic_pointer_cast<TaggerModel>(prepared);
    if (!model) throw std::logic_error("a tagger is loaded from its prepared source");
    const auto device = card.device();
    c10::cuda::CUDAStreamGuard stream_guard(stream);
    torch::NoGradGuard no_grad;
    // (Counted among what is executing on the card, for its contention clock
    // and its energy meter, like a running stage; and as the tagger's, so the
    // card's other runners do not take it for a second stage that should not
    // be there. What makes a teardown of the card wait for this load is the
    // caller: it keeps the tagger lane busy throughout.)
    struct TaggerRun {
        Gpu& card;
        explicit TaggerRun(Gpu& target) : card(target) { card.note_tagger_run(true); }
        ~TaggerRun() { card.note_tagger_run(false); }
    } tagger_run(card);
    Gpu::Occupancy occupancy(card, "tagger-seat cuda:" + std::to_string(card.cuda_index()));
    // Everything below is charged to the standing reservation: the weights
    // as its durable part, the forward's tensors as its working memory.
    // (the kernels this load's forward makes the driver load are the tagger's:
    // no stage running on the card meanwhile counts as alone, and they are
    // charged as it ends, not left for the next stage's accounting to pick up)
    const Gpu::ForeignActivity foreign(card);
    // (charged however the load leaves: a forward that threw may have loaded
    // them all the same)
    struct Account {
        int cuda;
        ~Account() {
            try {
                account_native_code(cuda, "tag", false);
            } catch (const std::exception& error) {
                try { spdlog::warn("[native-code] cuda:{} accounting after the tagger's load failed: {}", cuda, error.what()); }
                catch (...) {}
            } catch (...) {}
        }
    } account{card.cuda_index()};
    fb::ExecutionScope execution_scope(execution);
    const auto tagger = prepared->copy_on(card).ptr_as<Tagger>();
    if (!tagger) throw std::runtime_error("the tagger's device copy could not be made");
    // ONE FORWARD OF THE LARGEST INPUT: the picture whose token grid makes
    // the plan with the most working memory (tagger_seat_budget found it).
    // The working memory is then on the card, in the seat's workspace pool,
    // in the block sizes the largest tag job asks for; and a tagger that
    // cannot run here is found now, not by the first picture that asks.
    SeatRecord seat;
    {
        std::lock_guard lock(seat_mutex);
        const auto found = seat_records().find(card.cuda_index());
        if (found == seat_records().end() || found->second.source != prepared->key().hash.digest.hex())
            throw std::logic_error("a tagger's seat is sized (tagger_seat_budget) before it is loaded");
        seat = found->second;
    }
    // (rows and columns of whole patches: the grid of exactly this picture; jtp_pilot2's one input shape
    // takes any picture)
    const std::int64_t height = static_cast<std::int64_t>(seat.largest.first) * kJTP3PatchSize;
    const std::int64_t width = static_cast<std::int64_t>(seat.largest.second) * kJTP3PatchSize;
    // (the seat's plan, as every tag job on this card commits it)
    StageResourcePlanScope plan_scope(seat.plan);
    fb::LifetimeScope lifetime(fb::Lifetime::Transient);
    const auto picture = torch::zeros({height, width, 3},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    const auto scores = tagger->forward_image(picture, device, model->master()->dtype());
    stream.synchronize();
    if (!scores.defined() || !torch::isfinite(scores).all().item<bool>())
        throw std::runtime_error("the tagger's first forward on this card returned non-finite scores");
    // (the plan this tagger was loaded and run under is the one its tag jobs commit: tagger_seat_plan. A seat
    // sized again meanwhile is not this load's: the load fails, and the seat's ordinary failure path takes the
    // tagger off and sizes and loads again, never a Ready seat whose jobs are all refused)
    std::lock_guard lock(seat_mutex);
    const auto found = seat_records().find(card.cuda_index());
    if (found == seat_records().end() || found->second.plan != seat.plan)
        throw std::logic_error("the tagger's seat was sized again while the tagger was being loaded into it");
    found->second.loaded = true;
}

namespace {
// When a card's tagger last said that its unload was declined (see
// unload_seated_tagger): said once when it starts and then once a minute.
std::mutex decline_said_mutex;
std::map<int, std::chrono::steady_clock::time_point> decline_said;
}  // namespace

bool unload_seated_tagger(Gpu& card) {
    const auto name = card.tagger_model();
    const auto execution = card.tagger_execution();
    bool unloaded = true;
    for (const auto& row : card.residency_snapshot()) {
        if (row.family != "tagger" || row.label != name) continue;
        // The policy pin is what configuration put on the row; nothing else
        // releases it. Then the row's own unload drops the module.
        if (row.policy_pinned) card.pin_model(row.token, false, /*policy=*/true);
        bool forgotten = false;
        (void)card.unload_model(row.token, &forgotten);
        if (forgotten) continue;
        // DECLINED: something still holds the module, so the weights are
        // still on the card. They stay the tagger's: pinned again (the row as
        // it is NOW: it may have gone, or been renewed, since the snapshot),
        // and paid for by the reservation the caller then keeps.
        unloaded = false;
        if (row.policy_pinned)
            for (const auto& now : card.residency_snapshot())
                if (now.token == row.token && now.family == "tagger" && now.label == name)
                    card.pin_model(now.token, true, /*policy=*/true);
        // (said when it first happens and then once a minute: the caller asks
        // again every couple of seconds for as long as it lasts)
        bool say = false;
        {
            std::lock_guard lock(decline_said_mutex);
            const auto at = std::chrono::steady_clock::now();
            auto& last = decline_said[card.cuda_index()];
            say = last == std::chrono::steady_clock::time_point{} || at - last >= std::chrono::minutes(1);
            if (say) last = at;
        }
        if (say)
            spdlog::error("[tagger] cuda={} tagger '{}' declined its unload: its weights stay on the card, "
                          "and so does its reservation; asked again until it goes", card.cuda_index(), name);
    }
    if (!unloaded) return false;
    {
        // (it went: a later decline is a new one, and is said at once)
        std::lock_guard lock(decline_said_mutex);
        decline_said.erase(card.cuda_index());
    }
    if (auto* arena = card.arena(); arena && execution) {
        arena->retire_execution_pool(*execution);
        // What the unload released sits behind CUDA fences: settle it, so that
        // the work the seat was given up for finds the memory at once.
        (void)arena->reap_free_slots();
        (void)arena->settle_wait_all();
    }
    return true;
}

}  // namespace foxburrow
