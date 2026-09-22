#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/residency.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/size_class.hpp"
#include <ATen/Context.h>
#include <climits>
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"

#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/pth_loader.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_ESRGAN timing)

#include <spdlog/spdlog.h>

#include <algorithm>
#include <set>

namespace foxburrow {

// One immutable, funded host representation serves every physical GPU.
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
    void produce_host_master(ModelPool::Preparation& preparation) {
        if (master()) throw std::logic_error("upscaler master was already prepared");
        // Inspect pickle tensor geometry without reading any weight payload.
        // All source storages and final channels-last fp16 storage must fit
        // together before the first physical weight allocation or disk read.
        const auto plan = inspect_pth_state_dict(source_.path, source_.version);
        const auto shape = build_rrdbnet_from_state_dict(plan.tensors, label_);
        arch_ = Arch{shape->scale_, shape->num_feat_,
                     static_cast<int>(shape->body->size()), shape->num_grow_ch_};
        std::size_t destination_bytes = 0;
        const auto measure = [&](const auto& named) {
            for (const auto& kv : named) {
                const auto elements = static_cast<std::size_t>(kv.value().numel());
                if (elements > SIZE_MAX / sizeof(std::uint16_t))
                    throw std::overflow_error("upscaler master geometry overflow");
                const auto bytes = HostWeightSlab::aligned_bytes(elements * sizeof(std::uint16_t));
                if (bytes > SIZE_MAX - destination_bytes)
                    throw std::overflow_error("upscaler master layout overflow");
                destination_bytes += bytes;
            }
        };
        measure(shape->named_parameters());
        measure(shape->named_buffers());
        if (plan.storage_bytes > SIZE_MAX - destination_bytes)
            throw std::overflow_error("upscaler preparation peak overflow");
        preparation.reserve(plan.storage_bytes + destination_bytes);
        auto state = load_pth_state_dict(source_.path, source_.version,
            [&](std::size_t bytes) { return preparation.storage(bytes); });
        const auto net = build_rrdbnet_from_state_dict(state, label_);
        auto weights = std::make_shared<Weights>(label_, "", torch::kHalf, -1);
        weights->retain_preparation(preparation.storage(destination_bytes));
        if (!weights->reserve_storage(destination_bytes))
            throw std::runtime_error("upscaler master allocation failed");
        const auto stash = [&](const auto& named) {
            for (const auto& kv : named) {
                // Copy and convert directly into the final slab. NHWC staging
                // followed by a view produces channels-last without a second
                // fp16 tensor or an unfunded temporary layout conversion.
                const auto& tensor = kv.value();
                auto stored = tensor.dim() == 4
                    ? weights->stage_host(tensor.permute({0, 2, 3, 1}), torch::kHalf)
                        .permute({0, 3, 1, 2})
                    : weights->stage_host(tensor, torch::kHalf);
                weights->insert(kv.key(), std::move(stored));
            }
        };
        stash(net->named_parameters());
        stash(net->named_buffers());
        weights->finalize();
        set_master(std::move(weights));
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
        auto net = [&] {
            ShapeModuleConstructionScope shape;
            return std::make_shared<RRDBNet>(
                arch_.scale, 3, 3, arch_.num_feat, arch_.num_block, arch_.num_grow_ch);
        }();
        (*net)->eval();
        // Weights::load_into, NOT a hand-rolled copy_ loop: it DMAs through
        // PinnedStagingRing::copy_h2d (a copy_ loop bypasses the pinned staging
        // ring, which is the path this master exists to make fast) and reports
        // missing/unused so a master that disagrees with its module says so
        // instead of silently half-filling it.
        {
            torch::NoGradGuard ng;
            const auto source = master();
            for (auto& parameter : (*net)->named_parameters()) {
                const auto* tensor = source->get(parameter.key());
                TORCH_CHECK(tensor, "upscaler host source missing ", parameter.key());
                bind_inference_tensor(parameter.value(), at::empty_strided(tensor->sizes(), tensor->strides(),
                    tensor->options().device(dev)));
            }
            const auto st = source->load_into(**net, dev, torch::kHalf);
            TORCH_CHECK(st.missing.empty(),
                        "upscaler '", label_, "': host master is missing ",
                        st.missing.size(), " tensor(s), first '",
                        st.missing.front(), "' -- phase A and phase B disagree "
                        "about the module's shape");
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
            // weak_from_this(), not `this` — the pool can now reap a master, so a
            // raw capture would leave this hook calling into freed memory.
            std::weak_ptr<ModelBase> wself = this->weak_from_this();
            re.unload  = [wself, idx = g.cuda_index()]() -> bool {
                const auto self = wself.lock();
                return !self || self->drop_copy_idx(idx);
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

std::shared_ptr<ModelBase> UpscalerCache::prepare(const std::string& requested) {
    if (fb::ExecutionScope::current())
        throw std::logic_error("upscaler disk preparation cannot run inside a GPU execution");
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) throw std::runtime_error("no upscalers are installed");
        const auto preferred = std::find(names.begin(), names.end(), "RealESRGAN_x2plus");
        name = preferred == names.end() ? names.front() : *preferred;
    }
    const auto path = resolve(name);
    if (path.empty()) throw std::runtime_error("upscaler not found: " + name);
    if (path.extension() != ".pth" && path.extension() != ".pt")
        throw std::runtime_error("unsupported RRDB source format: " + path.string());

    // LIVE pin predicate, not a snapshot: the master outlives this call and is
    // reused across cards and across evict/reload cycles, so it must ask the
    // cache each time it materialises rather than carry whatever was true here.
    UpscalerModel::PinPredicate pin_pred =
        [this, name](int cuda_index) {
            const std::string kk = key_of(name, torch::Device(torch::kCUDA, cuda_index));
            std::shared_lock lk(meta_mu_);
            return pinned_.count(kk) > 0;
        };

    const auto source = file_content_identity(path);
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler, name};
    key.hash = payload_hash_of(source.sha256 + ":rrdbnet:fp16:channels-last");

    auto master = ModelCache::system().pool_for(key.type()).get_or_prepare(
        key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
            auto model = std::make_shared<UpscalerModel>(key, source, name, pin_pred);
            auto gate_token = model_loader_gate().acquire();
            model->produce_host_master(preparation);
            return model;
        });

    return master;
}

bool UpscalerCache::is_warm(const std::string& requested) {
    std::string name = requested;
    if (name.empty()) {
        const auto names = available_names();
        if (names.empty()) return false;
        const auto preferred = std::find(names.begin(), names.end(), "RealESRGAN_x2plus");
        name = preferred == names.end() ? names.front() : *preferred;
    }
    const auto path = resolve(name);
    if (path.empty()) return false;
    // "Warm" means this prep will not read the disk itself. A peer that is
    // hashing or producing the same master right now (the first hires jobs
    // after a boot arrive together) makes ours a latch wait, not a read;
    // counting it on the cpu_load lane parked a 67 MB upscaler behind 5 GB
    // checkpoint reads for 26 s (maltose 2026-09-22 05:09).
    if (file_content_identity_in_flight(path)) return true;
    const auto known = known_file_content_identity(path);
    if (!known) return false;
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler, name};
    key.hash = payload_hash_of(known->sha256 + ":rrdbnet:fp16:channels-last");
    auto& pool = ModelCache::system().pool_for(key.type());
    return static_cast<bool>(pool.get(key)) || pool.producing(key);
}

UpscalerSlot UpscalerCache::get_slot(const std::string& name, torch::Device device) {
    if (!device.is_cuda()) throw std::invalid_argument("upscaler device copy requires CUDA");
    std::shared_ptr<ModelBase> master;
    if (const auto plan = StageResourcePlanScope::current()) {
        for (const auto& candidate : plan->prepared_models) {
            if (candidate && candidate->key().ref.subkind == ModelSubkind::Upscaler &&
                (name.empty() || candidate->key().ref.label == name)) {
                master = candidate;
                break;
            }
        }
        if (!master) throw std::logic_error("upscaler GPU stage has no prepared source owner");
    } else {
        master = prepare(name);
    }
    auto& gpu = Gpus::instance().card(device.index());
    UpscalerSlot out;
    // OWNING copy — on() returns a reference into the master's map and releases
    // its lock at return, so reading through it races an eviction erasing the node.
    const DeviceCopy copy = master->copy_on(gpu);
    out.net            = copy.as<RRDBNet>();
    out.registry_token = copy.token();
    out.tenant         = component_tenant(master->key().ref.label, "rrdbnet");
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

std::vector<StageResourcePlan> upscaler_resource_plans(
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
    const std::vector<std::int64_t>& shape, c10::ScalarType caller_dtype,
    int tile_pad, int max_tile_batch, int tile_override, bool channels_last) {
    const auto model = std::dynamic_pointer_cast<Model<RRDBNet>>(prepared);
    const auto weights = model ? model->master() : nullptr;
    if (!weights) throw std::logic_error("RRDB planning requires its prepared host master");
    if (shape.size() != 4 || shape[1] != 3 || tile_pad < 0 || max_tile_batch < 1)
        throw std::invalid_argument("invalid RRDB stage geometry");
    for (const auto dimension : shape)
        if (dimension <= 0 || dimension > INT_MAX)
            throw std::invalid_argument("RRDB dimension outside native geometry range");
    const auto* first = weights->get("conv_first.weight");
    const auto* growth = weights->get("body.0.rdb1.conv1.weight");
    if (!first || !growth || first->dim() != 4 || growth->dim() != 4)
        throw std::logic_error("RRDB host master is missing architecture tensors");
    const auto f = first->size(0), g = growth->size(0);
    const int unshuffle = first->size(1) == 3 ? 1 : first->size(1) == 12 ? 2 : first->size(1) == 48 ? 4 : 0;
    if (!unshuffle) throw std::invalid_argument("unsupported RRDB input channel geometry");
    const int scale = 4 / unshuffle;
    const auto b = shape[0], h = shape[2], w = shape[3];
    const auto limit = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    struct CachedPlans { std::string key; std::vector<StageResourcePlan> plans; };
    static std::mutex cache_mutex;
    static std::map<int, CachedPlans> device_cache;
    std::string cache_key = prepared->key().hash.digest.hex();
    for (const auto value : {b, h, w, std::int64_t(caller_dtype), std::int64_t(tile_pad),
            std::int64_t(max_tile_batch), std::int64_t(tile_override), std::int64_t(channels_last),
            std::int64_t(at::globalContext().deterministicCuDNN()),
            std::int64_t(at::globalContext().allowTF32CuDNN()), std::int64_t(limit)})
        cache_key += ":" + std::to_string(value);
    {
        std::lock_guard lock(cache_mutex);
        const auto found = device_cache.find(card.cuda_index());
        if (found != device_cache.end() && found->second.key == cache_key) {
            auto result = found->second.plans;
            for (auto& plan : result) {
                plan.retained_components = {prepared->key()};
                plan.prepared_models = {prepared};
            }
            return result;
        }
    }
    torch::NoGradGuard no_grad;
    int blocks = 0;
    while (weights->get("body." + std::to_string(blocks) + ".rdb1.conv1.weight")) ++blocks;
    if (!blocks) throw std::logic_error("RRDB host master has no dense blocks");
    RRDBNet shape_model{nullptr};
    {
        ShapeModuleConstructionScope construction;
        shape_model = RRDBNet(scale, 3, 3, static_cast<int>(f), blocks, static_cast<int>(g));
        for (auto& parameter : shape_model->named_parameters()) {
            const auto* source = weights->get(parameter.key());
            if (!source || source->sizes() != parameter.value().sizes())
                throw std::logic_error("RRDB prepared shape mismatch: " + parameter.key());
            bind_inference_tensor(parameter.value(), at::empty_strided(source->sizes(), source->strides(),
                source->options().device(at::kMeta)));
        }
        shape_model->eval();
    }
    // The caller retains/transfers its input separately from this pool.
    const auto input = at::empty(shape, at::TensorOptions().dtype(caller_dtype).device(at::kMeta));
    std::vector<int> tiles;
    if (tile_override <= 0) {
        tiles.push_back(0);
        for (int tile = static_cast<int>(std::max(h, w) / 2); tile > 0; tile /= 2)
            tiles.push_back(tile);
    } else {
        tiles.push_back(tile_override);
    }
    std::vector<StageResourcePlan> alternatives;
    for (const int tile : tiles) {
        const bool tiled = tile > 0 && (h > tile || w > tile);
        const auto th = !tiled || h <= tile + std::int64_t(tile_pad) ? h : std::int64_t(tile);
        const auto tw = !tiled || w <= tile + std::int64_t(tile_pad) ? w : std::int64_t(tile);
        const auto ty = (h + th - 1) / th, tx = (w + tw - 1) / tw;
        const auto tile_count = checked_resource_mul(static_cast<std::size_t>(ty), static_cast<std::size_t>(tx));
        const auto pmy = tiled ? std::min<std::int64_t>(tile_pad, h - 1) : 0;
        const auto pmx = tiled ? std::min<std::int64_t>(tile_pad, w - 1) : 0;
        const auto tile_h = th + 2 * pmy, tile_w = tw + 2 * pmx;
        for (int tile_batch = static_cast<int>(std::min<std::size_t>(max_tile_batch, tile_count));;
             tile_batch = std::max(1, tile_batch / 2)) {
            StageResourcePlan plan;
            plan.representation = "rrdb-fp16";
            plan.retained_components = {prepared->key()};
            plan.prepared_models = {prepared};
            plan.resident_weights_bytes = 0;
            for (const auto& name : weights->keys())
                plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes,
                    aligned_device_tensor_bytes(weights->get(name)->nbytes()));
            plan.initial_h2d_bytes = weights->bytes();
            plan.tile_width = tiled ? tile : 0;
            plan.tile_height = tiled ? tile : 0;
            plan.tile_batch = tile_batch;
            plan.forward_count = (tile_count + tile_batch - 1) / tile_batch;
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, limit);
            const auto format = channels_last ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
            const auto to_compute = [&](const at::Tensor& value) {
                return value.to(weights->dtype()).contiguous(format);
            };
            auto output = [&]() -> at::Tensor {
                if (!tiled) return shape_model->forward(to_compute(input)).to(caller_dtype);
                namespace F = torch::nn::functional;
                const auto padded = F::pad(input, F::PadFuncOptions({pmx, tx * tw - w + pmx,
                    pmy, ty * th - h + pmy}).mode(torch::kReflect));
                auto canvas = at::empty({b, 3, ty * th * scale, tx * tw * scale},
                    input.options().dtype(weights->dtype()).memory_format(format));
                const auto group_forward = [&](std::size_t count) {
                    // All tile positions have this same strided slice geometry.
                    // cat allocates the batch; scatter copies into the existing
                    // canvas, so positions do not change device allocations.
                    std::vector<at::Tensor> slices(count,
                        padded.slice(2, 0, tile_h).slice(3, 0, tile_w));
                    const auto stacked = to_compute(at::cat(slices, 0));
                    const auto result = shape_model->forward(stacked);
                    (void)result;
                };
                const auto full_groups = tile_count / static_cast<std::size_t>(tile_batch);
                const auto before_work = plan.compute_operations;
                const auto before_calls = plan.operator_invocations;
                for (std::size_t group = 0; group < full_groups; ++group) {
                    const auto before_pool = trace.graph_pool_bytes();
                    group_forward(static_cast<std::size_t>(tile_batch));
                    if (before_pool == trace.graph_pool_bytes()) {
                        // All group temporaries have died. No new slot means
                        // the complete free-size multiset repeats thereafter.
                        const auto remaining = full_groups - group - 1;
                        plan.compute_operations += (plan.compute_operations - before_work)
                            / static_cast<double>(group + 1) * static_cast<double>(remaining);
                        plan.operator_invocations += (plan.operator_invocations - before_calls)
                            / (group + 1) * remaining;
                        break;
                    }
                }
                if (const auto remainder = tile_count % static_cast<std::size_t>(tile_batch))
                    group_forward(remainder);
                return canvas.slice(2, 0, h * scale).slice(3, 0, w * scale)
                    .contiguous().to(caller_dtype);
            }();
            output = output.clamp(0.0f, 1.0f);
            {
                const auto flag = at::empty({1}, input.options().dtype(at::kInt));
                const auto contiguous = output.contiguous();
                (void)flag; (void)contiguous;
            }
            plan.output_bytes = aligned_device_tensor_bytes(output.nbytes());
            plan.activation_bytes = trace.peak_bytes();
            plan.workspace_reuse_bytes = trace.graph_pool_bytes();
            plan.complete = true;
            alternatives.push_back(std::move(plan));
            if (!tiled || tile_batch == 1) break;
        }
    }
    // Keep the latest exact geometry per physical card. Replacing it drops
    // metadata outside the mutex; active stages retain their own selected plans.
    CachedPlans retired;
    CachedPlans cached{std::move(cache_key), alternatives};
    for (auto& plan : cached.plans) plan.prepared_models.clear();
    {
        std::lock_guard lock(cache_mutex);
        auto& slot = device_cache[card.cuda_index()];
        retired = std::move(slot);
        slot = std::move(cached);
    }
    return alternatives;
}

}  // namespace foxburrow
