#include "foxburrow/sdxl_host_recipe.hpp"
#include "foxburrow/host_block_source.hpp"
#include "foxburrow/lora_master.hpp"
#include "foxburrow/lora_keys.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/vae_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <deque>
#include <mutex>
#include <future>
#include <chrono>

namespace foxburrow {
namespace {
constexpr std::array<const char*, 4> prefixes{
    "model.diffusion_model.", "conditioner.embedders.0.transformer.text_model.",
    "conditioner.embedders.1.model.", "first_stage_model."};

ContentKey lora_key(const SdxlRecipeLora& lora) {
    return {{ModelFamily::SDXL, ModelSubkind::Lora, lora.name},
        payload_hash_of(lora.source.sha256 + ":lora")};
}
ContentKey promise_key(const SdxlHostRecipe& recipe) {
    ContentDigest digest;
    digest.field("sdxl-compound-admission-v1");
    digest.field(recipe.seed.base.sha256);
    digest.field(recipe.seed.request_sig);
    digest.field(recipe.seed.vae_commitment);
    digest.integer(static_cast<int>(recipe.seed.inference_dtype));
    digest.integer(static_cast<int>(recipe.seed.vae_dtype));
    digest.integer(static_cast<bool>(recipe.seed.unet_blocks));
    for (const auto& lora : recipe.loras) {
        digest.field(lora.source.sha256);
        digest.integer(std::bit_cast<std::uint32_t>(lora.scale));
    }
    auto key = sdxl_checkpoint_pool_key(recipe.seed.base, recipe.seed.inference_dtype,
        recipe.seed.embedded_vae, {}, !recipe.seed.unet_blocks);
    // Admission metadata is never published as a model and cannot confer
    // warm derived-output credit. Actual bake identities remain unchanged.
    key.hash = payload_hash_of(digest.finish());
    return key;
}
// A LoRA's scalar tensors (.alpha / .on_input), keyed by the file's content
// digest. The plan needs them; the rest of the file is shapes only.
using LoraScalars = std::vector<std::pair<std::string, torch::Tensor>>;

// Scalars for `input`, WITHOUT reading the file whenever possible. The recipe
// is described in the CPU warm stage and again in the GPU bake stage, per job.
// Reading the scalars from disk each time was 600 tiny preads per LoRA until
// the selected-read bridge (2026-09-21); after it, each read spanned and
// FUNDED the whole file -- 217 MiB reserved in the host pool to fetch 2 KiB
// -- and on a full pool that reservation bounced the GPU bake off its card:
// 1,407 bounces on maltose in 24 h (2026-09-23), requested=227829760 each.
// Order: the resident master (always present at the bake: its warm stage
// holds it), then a process-lifetime scalar cache, then the disk once.
LoraScalars lora_scalars(const SdxlRecipeLora& input, const SafetensorsFile& header,
                         const std::vector<std::string>& names) {
    LoraScalars result;
    if (names.empty()) return result;
    // 1. Resident master: its keys are already normalised (comfy -> kohya).
    const auto key = lora_key(input);
    auto& pool = ModelCache::system().pool_for(key.type());
    if (const auto owner = std::dynamic_pointer_cast<LoraMasterModel>(pool.get(key))) {
        const auto& bag = *owner->bag();
        for (const auto& name : names) {
            const auto renamed = comfy_lora_key_to_kohya(name);   // nullopt: key unchanged
            const auto* tensor = bag.get(renamed ? *renamed : name);
            if (!tensor) { result.clear(); break; }
            result.emplace_back(name, tensor->to(torch::kCPU).clone());
        }
        if (!result.empty()) return result;
    }
    // 2. Cache by content digest.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::shared_ptr<const LoraScalars>> cache;
    static std::deque<std::string> order;
    constexpr std::size_t kMaxFiles = 8192;   // ~600 scalars each: a few MiB in all
    {
        std::lock_guard lock(mutex);
        if (const auto found = cache.find(input.source.sha256); found != cache.end()) return *found->second;
    }
    // 3. Disk, once per file.
    std::optional<ModelLoaderGate::Token> disk;
    auto file = SafetensorsFile::open_selected(input.source.path, names, input.source.version,
        [&](const SafetensorsFile&, std::size_t bytes) {
            auto funded = std::make_shared<ModelPool::HostReservation>(pool.reserve_host(bytes));
            disk.emplace(model_loader_gate().acquire());
            return funded;
        });
    for (const auto& name : names) result.emplace_back(name, file->materialize(name).clone());
    (void)header;
    std::lock_guard lock(mutex);
    if (cache.emplace(input.source.sha256, std::make_shared<const LoraScalars>(result)).second) {
        order.push_back(input.source.sha256);
        while (order.size() > kMaxFiles) { cache.erase(order.front()); order.pop_front(); }
    }
    return result;
}

std::shared_ptr<Weights> lora_metadata(const SdxlRecipeLora& input) {
    auto header = SafetensorsFile::open_header_selected(input.source.path, {""}, input.source.version);
    std::vector<std::string> scalars;
    for (const auto& name : header->keys())
        if (name.ends_with(".alpha") || name.ends_with(".on_input")) scalars.push_back(name);
    const auto values = lora_scalars(input, *header, scalars);
    std::unordered_map<std::string, const torch::Tensor*> by_name;
    for (const auto& [name, tensor] : values) by_name.emplace(name, &tensor);
    auto result = std::make_shared<Weights>(input.name, "", c10::kBFloat16, header->home_node());
    for (const auto& name : header->keys()) {
        const auto entry = header->get(name);
        if (const auto found = by_name.find(name); found != by_name.end())
            result->insert(name, *found->second);
        else result->insert(name, at::empty(entry->shape, at::TensorOptions()
            .device(at::kMeta).dtype(safetensors_dtype_to_torch(entry->dtype))));
    }
    // The SAME normalisation lora_master applies to the physical bag. The bake
    // refuses a row whose touched-ness differs from this plan, so a plan built
    // on the raw ComfyUI keys would fail every bake of such a LoRA.
    result->rename_keys([](const std::string& key) { return comfy_lora_key_to_kohya(key); });
    return result;
}
void hold_model(ModelSource::PreparationOutput::Quote& quote, const std::shared_ptr<ModelBase>& owner) {
    owner->for_each_host_alloc([&](const void* id, std::size_t, const void*) {
        if (id) quote.allocation_ids.push_back(id);
    });
    quote.holds.push_back(owner);
}
} // namespace

SdxlHostRecipe SdxlHostRecipe::describe(PreparedSdxlWeights seed,
    std::vector<SdxlRecipeLora> loras, SDXLCheckpointPayloads cached_payloads) {
    SdxlHostRecipe result;
    if (seed.checkpoint_master || seed.external_vae_master || seed.vae_representation
        || seed.unet_representation || !seed.stack.empty() || !seed.lora_masters.empty())
        throw std::logic_error("SDXL recipe metadata captured materialized source ownership");
    result.seed = std::move(seed);
    result.loras = std::move(loras);
    result.cached_payloads = cached_payloads;
    const auto build = [&] {
    result.header = SafetensorsFile::open_header_selected(result.seed.base.path, {""}, result.seed.base.version);
    SDXLCheckpoint metadata(Weights(result.seed.label, prefixes[0], result.seed.inference_dtype, -1),
        Weights(result.seed.label, prefixes[1], result.seed.inference_dtype, -1),
        Weights(result.seed.label, prefixes[2], result.seed.inference_dtype, -1));
    if (result.seed.embedded_vae)
        metadata.vae = std::make_shared<Weights>(result.seed.vae_label, prefixes[3], result.seed.inference_dtype, -1);
    const std::array<std::shared_ptr<Weights>, 4> components{metadata.unet, metadata.clip_l, metadata.clip_g, metadata.vae};
    bool convert_vae = false;
    std::size_t vae_destination = 0;
    for (const auto& name : result.header->keys()) for (std::size_t i = 0; i < components.size(); ++i) {
        if (!components[i] || !name.starts_with(prefixes[i])) continue;
        const auto entry = result.header->get(name);
        const auto stored = safetensors_dtype_to_torch(entry->dtype);
        const auto target = c10::isFloatingType(stored) ? result.seed.inference_dtype : stored;
        auto tensor = at::empty(entry->shape, at::TensorOptions().device(at::kMeta).dtype(target));
        result.component_bytes[i] = checked_resource_add(result.component_bytes[i], HostWeightSlab::aligned_bytes(tensor.nbytes()));
        if (i == 3) {
            const auto destination_dtype = c10::isFloatingType(target) ? result.seed.vae_dtype : target;
            convert_vae |= target != destination_dtype;
            vae_destination = checked_resource_add(vae_destination,
                HostWeightSlab::aligned_bytes(checked_resource_mul(tensor.numel(), c10::elementSize(destination_dtype))));
        }
        components[i]->insert(name.substr(std::char_traits<char>::length(prefixes[i])), std::move(tensor));
        break;
    }
    result.vae_conversion_bytes = convert_vae ? vae_destination : 0;
    if (!result.loras.empty()) {
        std::vector<std::pair<std::shared_ptr<const Weights>, float>> stack;
        for (const auto& lora : result.loras) stack.emplace_back(lora_metadata(lora), lora.scale);
        result.bake = plan_sdxl_host_bake(metadata, stack);
    }
    result.fp8 = plan_sdxl_fp8_host(*metadata.unet, result.seed.unet_tuning);
    if (!result.seed.embedded_vae) {
        const auto requests = result.external_sources();
        result.external_bytes = checked_resource_add(result.seed.verified_vae_source.header().selected_storage_bytes({""}),
            result.seed.verified_vae_source.header().planned_conversion_bytes(requests.front().tensors));
    }
    };
    // The no-LoRA metadata replay is identical across jobs. Cache only its
    // immutable declarations, never an attempt, physical owner or warm quote.
    // LoRA plans include bake-worker geometry and are kept per preparation
    // until their full cross-job key is separately defined.
    if (!result.loras.empty()) { build(); return result; }
    ContentDigest digest;
    digest.field("sdxl-host-metadata-v1");
    digest.field(result.seed.base.path.string());
    digest.field(result.seed.base.version.token());
    digest.field(result.seed.base.sha256);
    digest.integer(static_cast<int>(result.seed.inference_dtype));
    digest.integer(static_cast<int>(result.seed.vae_dtype));
    digest.integer(result.seed.embedded_vae);
    digest.integer(result.seed.unet_tuning.fp8_enabled);
    digest.integer(result.seed.unet_tuning.fp8_per_channel);
    digest.integer(result.seed.unet_tuning.fp8_protect_ffn_down);
    if (!result.seed.embedded_vae) {
        digest.field(result.seed.verified_vae_source.path().string());
        digest.field(result.seed.verified_vae_source.header().source_version().token());
        digest.field(result.seed.vae_commitment);
    }
    const auto key = digest.finish();
    struct Metadata {
        std::shared_ptr<const SafetensorsFile> header;
        std::array<std::size_t, 4> component_bytes;
        SdxlFp8HostPlan fp8;
        std::size_t vae_conversion_bytes, external_bytes;
    };
    using Shared = std::shared_ptr<const Metadata>;
    struct Entry { std::shared_future<Shared> ready; };
    static std::mutex mutex;
    static std::unordered_map<std::string, std::shared_ptr<Entry>> cache;
    constexpr std::size_t max_templates = 128;
    std::shared_ptr<Entry> entry;
    std::shared_ptr<std::promise<Shared>> producer;
    {
        std::lock_guard lock(mutex);
        if (const auto found = cache.find(key); found != cache.end()) entry = found->second;
        else {
            producer = std::make_shared<std::promise<Shared>>();
            entry = std::make_shared<Entry>();
            entry->ready = producer->get_future().share();
            if (cache.size() == max_templates) {
                const auto victim = std::find_if(cache.begin(), cache.end(), [](const auto& value) {
                    return value.second->ready.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
                });
                if (victim != cache.end()) cache.erase(victim);
            }
            if (cache.size() < max_templates) cache.emplace(key, entry);
        }
    }
    if (producer) {
        try {
            build();
            if (result.header->host_bytes()) throw std::logic_error("SDXL metadata template retained tensor payload");
            producer->set_value(std::make_shared<const Metadata>(Metadata{result.header,
                result.component_bytes, result.fp8, result.vae_conversion_bytes, result.external_bytes}));
        } catch (...) {
            producer->set_exception(std::current_exception());
            std::lock_guard lock(mutex);
            const auto found = cache.find(key);
            if (found != cache.end() && found->second == entry) cache.erase(found);
        }
    }
    const auto metadata = entry->ready.get();
    result.header = metadata->header;
    result.component_bytes = metadata->component_bytes;
    result.fp8 = metadata->fp8;
    result.vae_conversion_bytes = metadata->vae_conversion_bytes;
    result.external_bytes = metadata->external_bytes;
    return result;
}

std::vector<ModelSource::PreparationRequest> SdxlHostRecipe::external_sources() const {
    if (seed.embedded_vae) return {};
    SafetensorsFile::TensorPreparations conversions;
    for (const auto& name : seed.verified_vae_source.keys()) {
        const auto entry = seed.verified_vae_source.get(name);
        if (entry && c10::isFloatingType(safetensors_dtype_to_torch(entry->dtype)))
            conversions.emplace_back(name, seed.vae_dtype);
    }
    return {{seed.verified_vae_source, std::move(conversions), {}}};
}

std::size_t SdxlHostRecipe::minimum_full_peak() const {
    std::size_t sources = external_bytes;
    for (const auto bytes : component_bytes) sources = checked_resource_add(sources, bytes);
    std::unordered_set<std::string> seen;
    for (const auto& lora : loras) if (seen.insert(lora.source.sha256).second)
        sources = checked_resource_add(sources,
            SafetensorsFile::open_header_selected(lora.source.path, {""}, lora.source.version)->selected_storage_bytes({""}));
    const auto derived = derived_peak();
    bool needs_read_window = false;
    for (const auto& name : header->keys()) {
        const bool selected = std::any_of(prefixes.begin(), prefixes.begin() + (seed.embedded_vae ? 4 : 3),
            [&](const auto* prefix) { return name.starts_with(prefix); });
        if (!selected) continue;
        const auto stored = safetensors_dtype_to_torch(header->get(name)->dtype);
        needs_read_window |= c10::isFloatingType(stored) && stored != seed.inference_dtype;
    }
    return checked_resource_add(sources, std::max(derived,
        needs_read_window ? HostWeightSlab::aligned_bytes(1) : std::size_t{0}));
}

std::size_t SdxlHostRecipe::derived_peak() const {
    return std::max(bake.peak_bytes, checked_resource_add(bake.destination_bytes,
        checked_resource_add(vae_conversion_bytes, checked_resource_add(fp8.destination_bytes, fp8.scratch_bytes))));
}

ModelSource::PreparationOutput SdxlHostRecipe::output(SdxlHostReadOptions options) const {
    if (!options.threads || !options.chunk_bytes)
        throw std::logic_error("SDXL recipe read options must be explicit");
    ModelSource::PreparationOutput output;
    output.key = promise_key(*this);
    output.quote = [recipe = *this, options] {
        ModelSource::PreparationOutput::Quote quote;
        std::size_t retained = 0, peak = 0;
        const auto add = [&](std::size_t destination, std::size_t scratch = 0) {
            peak = std::max(peak, checked_resource_add(retained, checked_resource_add(destination, scratch)));
            retained = checked_resource_add(retained, destination);
        };
        std::vector<std::pair<std::shared_ptr<const Weights>, float>> warm_stack;
        bool all_loras_warm = true;
        std::unordered_set<ContentKey, ContentKeyHash> seen_loras;
        for (const auto& lora : recipe.loras) {
            const auto key = lora_key(lora);
            const auto owner = ModelCache::system().pool_for(key.type()).get(key);
            if (owner) {
                const auto typed = std::dynamic_pointer_cast<LoraMasterModel>(owner);
                if (!typed) throw std::logic_error("SDXL recipe LoRA pool type mismatch");
                warm_stack.emplace_back(typed->bag(), lora.scale);
                hold_model(quote, owner);
            } else {
                all_loras_warm = false;
                if (seen_loras.insert(key).second)
                    add(SafetensorsFile::open_header_selected(lora.source.path, {""}, lora.source.version)->selected_storage_bytes({""}));
            }
        }
        const auto checkpoint_key = sdxl_checkpoint_pool_key(recipe.seed.base, recipe.seed.inference_dtype,
            recipe.seed.embedded_vae, {}, !recipe.seed.unet_blocks);
        auto& checkpoint_pool = ModelCache::system().pool_for(checkpoint_key.type());
        std::shared_ptr<ModelBase> baked;
        if (!recipe.loras.empty() && all_loras_warm) {
            const auto key = sdxl_checkpoint_pool_key(recipe.seed.base, recipe.seed.inference_dtype,
                recipe.seed.embedded_vae, resolved_stack_sig(warm_stack));
            baked = ModelCache::system().pool_for(key.type()).get(key);
        }
        auto checkpoint = baked ? baked : checkpoint_pool.get(checkpoint_key);
        if (checkpoint) hold_model(quote, checkpoint);
        std::array<ComponentPayloadHash, 4> payloads{recipe.cached_payloads.unet, recipe.cached_payloads.clip_l,
            recipe.cached_payloads.clip_g, recipe.cached_payloads.vae};
        if (checkpoint) {
            const auto typed = std::dynamic_pointer_cast<SdxlCheckpointModel>(checkpoint);
            const auto physical = typed ? std::dynamic_pointer_cast<const SDXLCheckpoint>(typed->checkpoint()) : nullptr;
            if (!physical) throw std::logic_error("SDXL recipe checkpoint pool type mismatch");
            payloads = {physical->unet_payload, physical->clip_l_payload, physical->clip_g_payload, physical->vae_payload};
        }
        if (!checkpoint) {
            std::size_t missing = 0;
            std::vector<std::size_t> conversion_windows;
            const auto count = recipe.seed.embedded_vae ? 4u : 3u;
            const auto begin = recipe.seed.unet_blocks ? 1u : 0u;
            for (unsigned i = begin; i < count; ++i) {
                const auto domain = std::string("sdxl/") + prefixes[i] + "/" + std::to_string(static_cast<int>(recipe.seed.inference_dtype));
                if (const auto warm = WeightPreparation::lookup(domain, recipe.seed.base.sha256, payloads[i])) {
                    warm->weights->for_each_host_alloc([&](const void* id, std::size_t, const void*) {
                        if (id) quote.allocation_ids.push_back(id);
                    });
                    quote.holds.push_back(warm->weights);
                    payloads[i] = warm->payload;
                    continue;
                }
                missing = checked_resource_add(missing, recipe.component_bytes[i]);
                for (const auto& name : recipe.header->keys()) {
                    if (!name.starts_with(prefixes[i])) continue;
                    const auto entry = recipe.header->get(name);
                    const auto stored = safetensors_dtype_to_torch(entry->dtype);
                    if (c10::isFloatingType(stored) && stored != recipe.seed.inference_dtype)
                        conversion_windows.push_back(HostWeightSlab::aligned_bytes(std::min(entry->bytes, options.chunk_bytes)));
                }
            }
            // A peer may publish another component before execution changes
            // worker assignment. Largest distinct conversion windows bound any
            // such assignment without charging duplicate full source payloads.
            std::sort(conversion_windows.begin(), conversion_windows.end(), std::greater<>());
            std::size_t scratch = 0;
            for (std::size_t i = 0; i < std::min<std::size_t>(options.threads, conversion_windows.size()); ++i)
                scratch = checked_resource_add(scratch, conversion_windows[i]);
            add(missing, scratch);
        }
        if (!baked) add(recipe.bake.destination_bytes, recipe.bake.peak_bytes - recipe.bake.destination_bytes);
        if (recipe.vae_conversion_bytes) {
            ContentKey key{{ModelFamily::SDXL, ModelSubkind::VaeOverride, recipe.seed.vae_label}, {}};
            if (payloads[3].valid()) key.hash = payload_hash_of(vae_residency_payload(payloads[3],
                "embedded", recipe.seed.vae_dtype).digest.hex() + ":host-storage");
            const auto owner = key.valid() ? ModelCache::system().pool_for(key.type()).get(key) : nullptr;
            if (owner) hold_model(quote, owner);
            else add(recipe.vae_conversion_bytes);
        }
        std::shared_ptr<ModelBase> fp8;
        // The producer names a baked checkpoint's fp8 form with the bake label
        // (sdxl_unet_host_label on the prepared weights). The recipe's seed
        // never carries a stack (describe() rejects one), so the stack that
        // keyed `baked` above supplies the same signature here.
        const auto fp8_label = baked ? baked_label(recipe.seed.label, resolved_stack_sig(warm_stack))
                                     : recipe.seed.label;
        if (!recipe.seed.unet_blocks && (!recipe.bake.destination_bytes || baked) && payloads[0].valid())
            fp8 = find_sdxl_fp8_host(unet_content_key(payloads[0], {}, recipe.seed.inference_dtype, fp8_label),
                recipe.seed.unet_tuning);
        if (fp8) hold_model(quote, fp8);
        else if (!recipe.seed.unet_blocks) add(recipe.fp8.destination_bytes, recipe.fp8.scratch_bytes);
        if (recipe.seed.unet_blocks)
            add(recipe.seed.unet_blocks->funded_bytes(recipe.seed.unet_source_slots, recipe.seed.unet_source_window_bytes));
        quote.destination_bytes = retained;
        quote.peak_bytes = std::max(peak, retained);
        return quote;
    };
    return output;
}
} // namespace foxburrow
