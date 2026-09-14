#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/cuda_arena.hpp"   // LifetimeScope / WeightTenantScope
#include "foxburrow/residency.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/convolution_plan.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/size_class.hpp"
#include <ATen/Context.h>
#include <climits>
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
            for (const auto& kv : named) {
                auto tensor = kv.value().detach().to(torch::kHalf);
                tensor = tensor.dim() == 4
                    ? tensor.contiguous(at::MemoryFormat::ChannelsLast) : tensor.contiguous();
                w->insert(kv.key(), std::move(tensor));
            }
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

    // The master lives in the [cache-3] forever pool: two files, ~134 MB on disk,
    // wanted constantly and cheap to hold. Before this it had NO host cache at
    // all -- build_rrdbnet_from_pth read the .pth from disk on every cold miss.
    //
    // The device copy is what the registry tracks, and its token is what the
    // callers' keep-sets use, so nothing above this line changes.
    const auto source = file_content_identity(path);
    ContentKey key;
    key.ref = ModelRef{ModelFamily::Unknown, ModelSubkind::Upscaler, name};
    key.hash = payload_hash_of(source.sha256 + ":rrdbnet:fp16:channels-last");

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

    return master;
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

namespace {
std::size_t rrdb_bytes(std::initializer_list<std::int64_t> dimensions, std::size_t element_size) {
    std::size_t value = element_size;
    for (const auto dimension : dimensions) {
        if (dimension <= 0) throw std::invalid_argument("invalid RRDB storage geometry");
        value = checked_resource_mul(value, static_cast<std::size_t>(dimension));
    }
    return value;
}
std::vector<std::int64_t> rrdb_nhwc(std::int64_t channels, std::int64_t h, std::int64_t w) {
    return {static_cast<std::int64_t>(rrdb_bytes({channels, h, w}, 1)), 1, w * channels, channels};
}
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
    const auto element = c10::elementSize(weights->dtype());
    const auto caller_element = c10::elementSize(caller_dtype);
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
            const auto output = rrdb_bytes({b, 3, h * scale, w * scale}, caller_element);
            plan.output_bytes = output;
            const auto padded_input = tiled
                ? rrdb_bytes({b, 3, ty * th + 2 * pmy, tx * tw + 2 * pmx}, caller_element) : 0;
            const auto padded_output = tiled
                ? rrdb_bytes({b, 3, ty * th * scale, tx * tw * scale}, element) : 0;
            // Each tile batch keeps its caller-dtype stack, compute conversion,
            // padded unshuffle source and the source itself through the forward.
            const auto nb = b * tile_batch;
            const auto ph = ((tile_h + unshuffle - 1) / unshuffle) * unshuffle;
            const auto pw = ((tile_w + unshuffle - 1) / unshuffle) * unshuffle;
            const auto ih = ph / unshuffle, iw = pw / unshuffle;
            std::size_t outside = checked_resource_add(padded_input, padded_output);
            for (const auto bytes : {
                    rrdb_bytes({nb, 3, tile_h, tile_w}, caller_element),
                    rrdb_bytes({nb, 3, tile_h, tile_w}, element),
                    rrdb_bytes({nb, 3, ph, pw}, element),
                    rrdb_bytes({nb, 3, ph, pw}, element)})
                outside = checked_resource_add(outside, bytes);
            // Dense blocks retain the enclosing network residual, the RRDB
            // residual, two nested RDB results and four growth outputs. The
            // largest convolution overlaps concatenated input, normalization
            // copy and its result. No count depends on checkpoint family lore.
            const auto residuals = rrdb_bytes({nb, 4 * f + 4 * g, ih, iw}, element);
            const auto dense_input = rrdb_bytes({nb, f + 4 * g, ih, iw}, element);
            const auto dense_output = rrdb_bytes({nb, f, ih, iw}, element);
            const auto dense_peak = checked_resource_add(residuals,
                checked_resource_add(checked_resource_mul(dense_input, 2), dense_output));
            // At the largest spatial scale, input, layout normalization and
            // output feature maps overlap. Pointwise activations are in-place.
            const auto up_peak = rrdb_bytes({nb, 3 * f, 4 * ih, 4 * iw}, element);
            const auto network_output = rrdb_bytes({nb, 3, 4 * ih, 4 * iw}, element);
            const auto crop_output = rrdb_bytes({nb, 3, tile_h * scale, tile_w * scale}, element);
            plan.activation_bytes = checked_resource_add(outside,
                checked_resource_add(std::max(dense_peak, up_peak),
                    checked_resource_add(network_output, crop_output)));
            // Canvas crop and clamp overlap two full caller-dtype outputs.
            // Non-finite validation uses one device int32 flag, without a
            // full-image mask or variable reduction workspace.
            const auto postprocess = checked_resource_add(checked_resource_mul(output, 2),
                aligned_device_tensor_bytes(sizeof(std::int32_t)));
            plan.activation_bytes = std::max(plan.activation_bytes,
                checked_resource_add(checked_resource_add(padded_input, padded_output), postprocess));
            std::vector<std::int64_t> batches{nb};
            const auto remainder = tile_count % tile_batch;
            if (remainder) batches.push_back(b * static_cast<std::int64_t>(remainder));
            for (const auto batch : batches) {
                for (const auto& name : weights->keys()) {
                    const auto* weight = weights->get(name);
                    if (!weight || weight->dim() != 4) continue;
                    std::int64_t ch = ih, cw = iw;
                    if (name.starts_with("conv_up1.")) { ch *= 2; cw *= 2; }
                    else if (name.starts_with("conv_up2.") || name.starts_with("conv_hr.") ||
                             name.starts_with("conv_last.")) { ch *= 4; cw *= 4; }
                    else if (!name.starts_with("conv_first.") && !name.starts_with("conv_body.") &&
                             !name.starts_with("body."))
                        throw std::logic_error("unrecognized RRDB convolution: " + name);
                    ConvolutionGeometry geometry;
                    geometry.input_shape = {batch, weight->size(1), ch, cw};
                    geometry.weight_shape = weight->sizes().vec();
                    geometry.input_strides = rrdb_nhwc(weight->size(1), ch, cw);
                    geometry.weight_strides = weight->strides().vec();
                    geometry.dtype = weights->dtype();
                    geometry.padding = {weight->size(2) / 2, weight->size(3) / 2};
                    geometry.deterministic = at::globalContext().deterministicCuDNN();
                    geometry.allow_tf32 = at::globalContext().allowTF32CuDNN();
                    const auto repeat = batch == nb ? tile_count / tile_batch : std::size_t{1};
                    plan.compute_operations += 2.0 * static_cast<double>(repeat) *
                        static_cast<double>(batch) * ch * cw * weight->numel();
                    plan.operator_invocations += repeat;
                    const auto selected = prepare_convolution(card.cuda_index(), geometry, limit);
                    if (std::find(plan.convolution_plans.begin(), plan.convolution_plans.end(), selected) ==
                        plan.convolution_plans.end())
                        plan.convolution_plans.push_back(selected);
                    plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, selected->workspace_bytes());
                }
            }
            // Weights are preformatted NHWC; convolution therefore normalizes
            // to NHWC regardless of the caller's initial image format.
            (void)channels_last;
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
