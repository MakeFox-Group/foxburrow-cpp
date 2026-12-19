#include "foxburrow/plan_cache.hpp"
#include "foxburrow/plan_access.hpp"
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
#include <mutex>
#include <climits>
#include "foxburrow/gpus.hpp"
#include "foxburrow/model_cache.hpp"

#include "foxburrow/model_loader_gate.hpp"   // bound concurrent cold disk reads
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/pth_loader.hpp"
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope (LOAD_ESRGAN timing)
#include "foxburrow/tile_starts.hpp"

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
                const auto elements = static_cast<std::size_t>(fb::weight_numel(kv.value()));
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
                auto stored = fb::weight_sizes(tensor).size() == 4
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
                bind_inference_tensor(parameter.value(), at::empty_strided(fb::weight_sizes(*tensor), fb::weight_strides(*tensor),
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
    const auto first_sizes = first ? fb::weight_sizes(*first) : std::vector<std::int64_t>{};
    const auto growth_sizes = growth ? fb::weight_sizes(*growth) : std::vector<std::int64_t>{};
    if (first_sizes.size() != 4 || growth_sizes.size() != 4)
        throw std::logic_error("RRDB host master is missing architecture tensors");
    const auto f = first_sizes[0], g = growth_sizes[0];
    const int unshuffle = first_sizes[1] == 3 ? 1 : first_sizes[1] == 12 ? 2 : first_sizes[1] == 48 ? 4 : 0;
    if (!unshuffle) throw std::invalid_argument("unsupported RRDB input channel geometry");
    const int scale = 4 / unshuffle;
    const auto b = shape[0], h = shape[2], w = shape[3];
    // The alternatives: each tile candidate (the override, else untiled then tile_ladder's edges) with its
    // tile-batch halvings. Structure, from the request's sizes: each candidate is its own request (its tile,
    // its batch and its grid structure -- tiled; each axis one tile or many -- in its key, which the forward's
    // guards decide), planned at once (plan::plan_each): sizes whose ladders differ share every candidate
    // they have in common.
    std::vector<std::pair<int, int>> candidates;   // (tile, tile batch)
    std::vector<std::int64_t> structure;   // per candidate: tiled, single row/column, full row/column margin, tall, wide bits
    {
        std::vector<int> tiles;
        if (tile_override <= 0) {
            tiles.push_back(0);
            // (down to the tile halo and no further: a tile of side t computes (t + 2 pad)^2 pixels for t^2,
            // so below t = pad every smaller tile saves at most (3/2)^2 of memory in all while the work grows
            // from 9x without bound. The model's own halo, not a chosen number; a pad of 0 goes down to 1 px.)
            // (the shrinking fallback, tile_ladder: its smallest edge the first rung at or above the halo)
            for (const int tile : tile_ladder(std::max(h, w), std::max(tile_pad, 1))) tiles.push_back(tile);
        } else {
            tiles.push_back(tile_override);
        }
        for (const int tile : tiles) {
            const auto grid = rrdb_tile_grid(plan::Dim(h), plan::Dim(w), tile, tile_pad);
            const auto tile_count = (grid.y.tiles.count * grid.x.tiles.count).traced_value();
            const std::int64_t shape_of = (grid.tiled ? 1 : 0) + (grid.y.tiles.single ? 2 : 0) +
                                          (grid.x.tiles.single ? 4 : 0) + (grid.y.full_margin ? 8 : 0) +
                                          (grid.x.full_margin ? 16 : 0) + (grid.tall ? 32 : 0) +
                                          (grid.wide ? 64 : 0);
            for (int batch = static_cast<int>(std::min<std::int64_t>(max_tile_batch, tile_count));;
                 batch = std::max(1, batch / 2)) {
                candidates.emplace_back(tile, batch);
                structure.push_back(shape_of);
                if (!grid.tiled || batch == 1) break;
            }
        }
    }
    // The picture's sides are the template's symbols (their residue mod the unshuffle factor fixed: the
    // net pads to it); the rest are key counts.
    // (the batch limit and the override only choose the candidates: neither is in a candidate's key)
    // The net's module and its resident bytes, made once per call and only when some candidate is traced: the
    // candidates are planned at once (plan::plan_each), the first trace to ask makes it, the others wait for
    // it, and all read it after (as the SDXL VAE's, sdxl_resource_plan.cpp: the net's forward, realesrgan.cpp,
    // is convolutions over its parameters and writes no member).
    struct SharedShape {
        std::once_flag made;
        std::pair<RRDBNet, std::size_t> shape{RRDBNet{nullptr}, 0};
    };
    const auto shared = std::make_shared<SharedShape>();
    const auto model_shape = [shared, weights, scale, f, g]() -> const std::pair<RRDBNet, std::size_t>& {
        std::call_once(shared->made, [&] {
            // (the model's layout: constant work of the key's weights, never the trace or its pool)
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
            // (into locals: a throw leaves nothing half made for the candidate that asks next)
            RRDBNet shape_model{nullptr};
            std::size_t resident = 0;
            int blocks = 0;
            while (weights->get("body." + std::to_string(blocks) + ".rdb1.conv1.weight")) ++blocks;
            if (!blocks) throw std::logic_error("RRDB host master has no dense blocks");
            ShapeModuleConstructionScope construction;
            shape_model = RRDBNet(scale, 3, 3, static_cast<int>(f), blocks, static_cast<int>(g));
            for (auto& parameter : shape_model->named_parameters()) {
                const auto* source = weights->get(parameter.key());
                if (!source || fb::weight_sizes(*source) != fb::weight_sizes(parameter.value()))
                    throw std::logic_error("RRDB prepared shape mismatch: " + parameter.key());
                bind_inference_tensor(parameter.value(), fb::meta_like(*source));
            }
            shape_model->eval();
            for (const auto& name : weights->keys())
                resident = checked_resource_add(resident, aligned_device_tensor_bytes(fb::weight_bytes(*weights->get(name))));
            shared->shape = {shape_model, resident};
        });
        return shared->shape;
    };
    std::vector<plan::PlanRequest> requests;
    requests.reserve(candidates.size());
    for (std::size_t alternative = 0; alternative < candidates.size(); ++alternative) {
      const auto [tile, tile_batch] = candidates[alternative];
      const bool tiled = structure[alternative] & 1;   // (keyed: the grid's structure, never a guard in the trace)
      const ModelPlanShape sizes{{"batch", b}, {"height", h, unshuffle}, {"width", w, unshuffle},
                                 {"dtype", static_cast<std::int64_t>(caller_dtype)}, {"tile_pad", tile_pad},
                                 {"channels_last", channels_last}, {"tile", tile}, {"tile_batch", tile_batch},
                                 {"grid", structure[alternative]}};
      requests.push_back(shared_model_request("upscale", "rrdb", prepared, card, sizes,
        [=, &card](std::size_t limit, std::span<const plan::Dim> dims, std::deque<StageResourcePlan>& traced) {
        torch::NoGradGuard no_grad;
        const auto& made = model_shape();
        auto shape_model = made.first;   // (the holder: one module, read by every candidate's forward)
        const auto resident = made.second;
        // The caller retains/transfers its input separately from this pool.
        const auto input = fb::empty({dims[0], 3, dims[1], dims[2]},
                                     at::TensorOptions().dtype(caller_dtype).device(at::kMeta));
        std::vector<plan::PlanDraft> alternatives;
        {
            auto& plan = traced.emplace_back();
            plan.representation = "rrdb-fp16";
            plan.resident_weights_bytes = resident;
            plan.initial_h2d_bytes = weights->bytes();
            plan.tile_width = tiled ? tile : 0;
            plan.tile_height = tiled ? tile : 0;
            plan.tile_batch = tile_batch;
            plan.forward_count = 0;   // (the forward counts its own: fb::count_forwards)
            MetaAllocationTraceScope trace(512, true);
            MetaOperatorPlanningScope operators(card.cuda_index(), plan, limit);
            // The forward itself (its tile groups a repeat; its forwards counted), then esrgan_tiled_upscale's
            // clamp, its non-finite flag and the encoder's contiguous copy.
            RrdbnetTiledOptions options;
            options.tile_size = tile;
            options.tile_pad = tile_pad;
            options.tile_batch = tile_batch;
            options.channels_last = channels_last;
            auto output = rrdbnet_tiled_forward(shape_model, input, options).clamp(0.0f, 1.0f);
            {
                const auto flag = fb::empty({1}, input.options().dtype(at::kInt));
                const auto contiguous = output.contiguous();
                (void)flag; (void)contiguous;
            }
            auto draft = fb::draft_of(plan);
            fb::finish_trace(draft, trace, {output});
            alternatives.push_back(std::move(draft));
        }
        return alternatives;
      }));
    }
    std::vector<StageResourcePlan> plans;
    for (auto& answer : plan::plan_each(requests))
        plans.insert(plans.end(), std::make_move_iterator(answer.begin()), std::make_move_iterator(answer.end()));
    return plans;
}

}  // namespace foxburrow
