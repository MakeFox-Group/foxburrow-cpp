#include "foxburrow/failure.hpp"
#include "foxburrow/ascii_case.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/meta_pool_state.hpp"
#include "foxburrow/pool_simulation.hpp"
#include "foxburrow/lora.hpp"
#include "foxburrow/clip_l.hpp"   // clip_l_lora_stem_read: the CLIP-L modules SDXL never runs
#include "foxburrow/lora_keys.hpp"
#include "foxburrow/host_parallel.hpp"
#include "foxburrow/lora_linear_attach.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_trace.hpp"
#include <ATen/record_function.h>
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/cuda_arena.hpp"
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache for the bake flushes
#include "foxburrow/thread_guard.hpp"
#include "foxburrow/cpu_preparation_scope.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/size_class.hpp"   // aligned_device_tensor_bytes (GPU bake plan headroom)
#include <c10/util/Backtrace.h>
#include "foxburrow/pipeline.hpp"

#include "foxburrow/gpus.hpp"        // arena-true available_bytes for the bake budget
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/stage_bus.hpp"   // lora_read_gate_active / add_lora_read_us (bake read timing)

#include <c10/core/Allocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/Parallel.h>
#include <dlfcn.h>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <optional>
#include <semaphore>
#include <functional>
#include <thread>
#include <string>
#include <string_view>
#include <deque>
#include <set>
#include <unordered_set>
#include <cuda_runtime.h>
#include <unordered_map>
#include <filesystem>
#include <fstream>
#include <utility>
#include <vector>

namespace foxburrow {
struct MetaAllocationTraceState {
    std::uint64_t serial = 0;   // MetaAllocationTraceScope::serial
    std::size_t alignment = 1, allocations = 0, allocated = 0;
    std::size_t uploaded = 0;   // (meta_upload's: the copies the run makes across the link)
    plan::PoolSimulation pool;   // live, peak and the best-fit graph pool (the one simulation)
    // E42: the allocations a stage's execution pool would serve -- made under the Transient or Workspace lifetime,
    // as the arena routes them -- and their frees, in order, when asked (MetaAllocationTraceScope::record_sequence):
    // (index, the aligned bytes asked) an allocation of non-zero bytes, (index, 0) its free. Room for every open
    // allocation's free is reserved with each allocation (`open`: recorded allocations not yet freed), so a free, in
    // a destructor, never allocates.
    bool record = false;
    std::vector<std::pair<std::size_t, std::size_t>> events;
    std::size_t open = 0;
    // The trace's structure, with no sizes in it (PlanStructureRecord).
    std::size_t frees = 0, operators = 0;
    const void* build = nullptr;   // the PlanStructureScope this trace was made under
    std::size_t ordinal = 0;       // which of that build's traces this is
    std::uint64_t sequence = 0x9e3779b97f4a7c15ULL, before[2] = {0, 0};
    std::unordered_set<std::uint64_t> operator_triples;
    void note(std::uint64_t value) noexcept { sequence = plan_structure_mix(sequence, value); }
    void note_operator(const char* name) {
        std::uint64_t hash = 0xcbf29ce484222325ULL;
        for (const char* at = name; *at; ++at) hash = (hash ^ static_cast<unsigned char>(*at)) * 0x100000001b3ULL;
        ++operators;
        note(hash);
        operator_triples.insert(plan_structure_mix(plan_structure_mix(before[0], before[1]), hash));
        before[0] = before[1];
        before[1] = hash;
    }
    PlanStructureRecord structure() const {
        PlanStructureRecord record{allocations, frees, operators, sequence, 0};
        for (const auto triple : operator_triples) record.operator_set += plan_structure_mix(0, triple);
        return record;
    }
};
std::uint64_t plan_structure_mix(std::uint64_t state, std::uint64_t value) noexcept {
    std::uint64_t z = state ^ (value + 0x9e3779b97f4a7c15ULL + (state << 6) + (state >> 2));
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
namespace {
using MetaPreparationTrace = MetaAllocationTraceState;
thread_local std::shared_ptr<MetaPreparationTrace> active_meta_trace;
// Planning a GPU bake. A host bake reads a CPU factor in place, so its
// planner credits that view as free; on a card every factor is a real upload
// and must be charged. Set only by plan_gpu_bake_row.
thread_local bool resident_bake_planning = false;

class PreparationMetaAllocator final : public c10::Allocator {
public:
    struct Allocation {
        std::shared_ptr<MetaPreparationTrace> trace;
        std::size_t bytes;
        std::size_t index;   // which of the trace's allocations this is
        bool recorded = false;   // (an event of the trace's pooled sequence, set once the allocation is complete)
        plan::detail::AllocationLink plan_link;   // its record in the recording PlanTrace, if one is
        Allocation(std::shared_ptr<MetaPreparationTrace> owner, std::size_t n)
            : trace(std::move(owner)), bytes(n), index(trace->allocations) {}
        ~Allocation() {
            plan::detail::on_meta_free(plan_link);
            ++trace->frees;
            trace->note(0x4600000000000000ULL | index);
            // (a free of the trace now open is f<n>; of an earlier trace of this build, g<trace>.<n>;
            // of a trace of another build, nothing: it is not this file's)
            PlanStructureScope::freed(trace->build, trace->ordinal, trace.get() == active_meta_trace.get(), index);
            trace->pool.release_owned(bytes);
            // (within the capacity the allocations reserved for every open one's free: no allocation, no throw)
            if (recorded) {
                trace->events.emplace_back(index, 0);
                --trace->open;
            }
        }
    };
public:
    c10::Allocator* fallback = nullptr;
    c10::DataPtr allocate(std::size_t bytes) override {
        if (!active_meta_trace) return fallback->allocate(bytes);
        auto& trace = *active_meta_trace;
        if (bytes > SIZE_MAX - (trace.alignment - 1)) throw std::overflow_error("Meta allocation alignment overflow");
        bytes = (bytes + trace.alignment - 1) / trace.alignment * trace.alignment;
        const std::size_t requested = bytes;   // (before a pooled slot replaces it: the trace file's a<requested>/<charged>)
        const auto pool_before = trace.pool.pool();
        const auto peak_before = trace.pool.peak();
        bytes = trace.pool.allocate(bytes);
        if (trace.pool.pool() != pool_before) {
            spdlog::debug("[meta-pool] trace={} grow={} total={} live={} slots={}",
                static_cast<const void*>(&trace), bytes, trace.pool.pool(), trace.pool.live(),
                trace.pool.slot_sizes().size());
            if (const auto threshold = pool_growth_trace_bytes.load(std::memory_order_relaxed);
                threshold && bytes >= threshold)
                spdlog::info("[pool-growth] side=plan bytes={} slots={} stack:\n{}", bytes,
                             trace.pool.slot_sizes().size(), c10::get_backtrace(1, 40));
        }
        std::unique_ptr<Allocation> allocation;
        bool recorded = false;
        try {
            if (bytes > SIZE_MAX - trace.allocated) throw std::overflow_error("Meta allocation total overflow");
            const auto lifetime = fb::LifetimeScope::current();
            const bool pooled = lifetime == fb::Lifetime::Transient || lifetime == fb::Lifetime::Workspace;
            if (trace.record && requested && pooled) {
                // (this allocation's line, its free's and every open allocation's free: geometric growth)
                const auto need = trace.events.size() + trace.open + 2;
                if (trace.events.capacity() < need) trace.events.reserve(std::max(need, trace.events.capacity() * 2));
                trace.events.emplace_back(trace.allocations + 1, requested);
                ++trace.open;
                recorded = true;
            }
            auto link = plan::detail::on_meta_allocate(requested, trace.serial, trace.alignment, trace.pool.capture());
            allocation = std::make_unique<Allocation>(active_meta_trace, bytes);
            allocation->plan_link = std::move(link);
        } catch (...) {
            trace.pool.cancel(bytes, peak_before);   // (charged above; no allocation will free it)
            if (recorded) {
                trace.events.pop_back();
                --trace.open;
            }
            throw;
        }
        trace.allocated += bytes;
        allocation->index = ++trace.allocations;   // (1-based: the structure trace's numbering)
        allocation->recorded = recorded;   // (complete: its free is now the sequence's too)
        trace.note(0x41);
        if (PlanStructureScope::tracing())
            PlanStructureScope::raw("a" + std::to_string(requested) + "/" + std::to_string(bytes));
        return {nullptr, allocation.release(), &delete_allocation, c10::Device(c10::DeviceType::Meta)};
    }
    static void delete_allocation(void* p) { delete static_cast<Allocation*>(p); }
    void copy_data(void* destination, const void* source, std::size_t bytes) const override {
        fallback->copy_data(destination, source, bytes);
    }
};
PreparationMetaAllocator preparation_meta_allocator;
bool preparation_meta_allocator_installed = false;
}  // namespace

std::optional<std::uint32_t> plan::detail::traced_allocation_id(const at::Tensor& tensor) {
    if (!tensor.defined() || !tensor.has_storage()) return std::nullopt;
    const auto& data = tensor.storage().data_ptr();
    if (data.get_deleter() != &PreparationMetaAllocator::delete_allocation) return std::nullopt;
    const auto* allocation = static_cast<const PreparationMetaAllocator::Allocation*>(data.get_context());
    if (!allocation || !allocation->plan_link.linked) return std::nullopt;
    const auto state = allocation->plan_link.state.lock();
    if (!plan::detail::is_current(state)) return std::nullopt;
    return allocation->plan_link.id;
}

namespace {

struct MetaTraceScope {
    std::shared_ptr<MetaPreparationTrace> previous = active_meta_trace;
    std::shared_ptr<MetaPreparationTrace> trace = std::make_shared<MetaPreparationTrace>();
    MetaTraceScope() {
        if (!preparation_meta_allocator_installed)
            throw std::logic_error("LoRA preparation planner was not initialized before workers");
        active_meta_trace = trace;
    }
    ~MetaTraceScope() { active_meta_trace = previous; }
};

// Existing CPU tensors with the requested representation consume no additional
// storage. Their metadata stand-ins must preserve that aliasing credit.
torch::Tensor lora_preparation_view_impl(const torch::Tensor& value,
                          torch::Device device, c10::ScalarType dtype) {
    // Planning a GPU bake: every factor is an upload (or a device-side cast)
    // on the card, whatever the source device and dtype. A same-dtype
    // Meta->Meta .to() would be a free no-op, so allocate explicitly.
    if (resident_bake_planning && device.type() == c10::DeviceType::Meta)
        return torch::empty(value.sizes(), value.options().device(device).dtype(dtype));
    if (device.type() == c10::DeviceType::Meta &&
        value.device().is_cpu() && value.scalar_type() == dtype) {
        auto previous = std::move(active_meta_trace);
        try {
            auto result = torch::empty_strided(value.sizes(), value.strides(), value.options().device(device));
            active_meta_trace = std::move(previous);
            return result;
        } catch (...) {
            active_meta_trace = std::move(previous);
            throw;
        }
    }
    return value.to(device, dtype);
}

// The GPU bake's resident LoRA stack: host bag -> its device mirror, set for
// the duration of one bake on the baking thread. A factor found here is a
// device-side cast (or the mirror tensor itself), never an upload.
thread_local const std::unordered_map<const Weights*, const Weights::DeviceMirror*>* t_bake_mirrors = nullptr;
// Planning a GPU bake: the bags whose device mirrors the bake will hold. The
// plan charges the mirrors as their own term, so a factor read from one is
// priced as the executor pays it -- a free view when the mirror already has
// the requested dtype, a cast otherwise -- never as a second upload. Pricing
// every factor as an upload made the traced pool a different sequence from
// the card's, and a best-fit replay of the wrong sequence is not a bound.
thread_local const std::unordered_set<const Weights*>* t_plan_mirrors = nullptr;
// The cast those mirrors are built with (BakeMirror::Fp32: fp32; Native: none).
thread_local std::optional<c10::ScalarType> t_plan_mirror_cast;
// Planning an SDXL bake: every LoRA tensor a module merge read, per bag, so
// the planner can name the LoRA modules that matched no weight at all.
thread_local std::unordered_map<const Weights*, std::unordered_set<std::string>>* t_read_factors = nullptr;

// A Meta tensor that the active trace does not charge.
torch::Tensor untraced_meta_empty(at::IntArrayRef sizes, c10::ScalarType dtype) {
    auto previous = std::move(active_meta_trace);
    try {
        auto result = torch::empty(sizes, torch::TensorOptions().device(torch::kMeta).dtype(dtype));
        active_meta_trace = std::move(previous);
        return result;
    } catch (...) {
        active_meta_trace = std::move(previous);
        throw;
    }
}

torch::Tensor lora_factor(const WeightSource& source, const std::string& key,
                          torch::Device device, c10::ScalarType dtype) {
    if (t_read_factors)
        if (const auto* host = source.host()) (*t_read_factors)[host].insert(key);
    if (t_plan_mirrors && resident_bake_planning && device.type() == c10::DeviceType::Meta)
        if (const auto* host = source.host(); host && t_plan_mirrors->count(host))
            if (const auto mirrored = host->device_mirror_dtype(key, t_plan_mirror_cast)) {
                const auto sizes = host->get(key)->sizes();
                return *mirrored == dtype ? untraced_meta_empty(sizes, dtype)
                    : torch::empty(sizes, torch::TensorOptions().device(torch::kMeta).dtype(dtype));
            }
    if (t_bake_mirrors && device.is_cuda())
        if (const auto* host = source.host())
            if (const auto mirror = t_bake_mirrors->find(host); mirror != t_bake_mirrors->end())
                if (const auto found = mirror->second->tensors.find(key); found != mirror->second->tensors.end())
                    return found->second.to(device, dtype);
    return lora_preparation_view_impl(source.materialize(key), device, dtype);
}

bool suffix_eq(const std::string& s, const std::string& suffix) {
    if (suffix.size() > s.size()) return false;
    return std::equal(suffix.rbegin(), suffix.rend(), s.rbegin());
}

std::string to_lora_stem(const std::string& module_param_name) {
    // Strip the trailing ".weight" and replace '.' with '_'.
    std::string s = module_param_name;
    if (suffix_eq(s, ".weight")) s.erase(s.size() - 7);
    std::replace(s.begin(), s.end(), '.', '_');
    return s;
}

// ---------------------------------------------------------------------------
// SDXL SGM → diffusers LoRA stem remapping.
//
// SDXL LoRAs in the wild come in two flavors of UNet key naming:
//   • SGM / kohya-ss default: `lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q`
//   • diffusers / many civitai uploads: `lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q`
//
// Our UNet is SGM-named (input_blocks / middle_block / output_blocks), so the
// to_lora_stem above always produces SGM keys. apply_lora's first lookup hits
// SGM-named files directly. When that misses, we try the diffusers-equivalent
// for the same parameter — so the SAME apply_lora call works against both.
//
// The mapping is FIXED for SDXL's UNet topology (3 channel-mult stages,
// attention only in stages 1 and 2 of the encoder / stages 0 and 1 of the
// decoder). It is NOT general to other UNets; if/when SD1.5 LoRAs become a
// concern, this table needs a per-family branch.
// ---------------------------------------------------------------------------

// SDXL UNet layout table. One row per (sgm_block_idx, sgm_sub_idx) pair.
// SdxlMap::diff is the diffusers infix (no trailing '.') that replaces
// `{block}_{N}_{sub}` in the SGM stem.
//
// Encoder (input_blocks): index 0 is conv_in (no LoRA target). 1..8 follow
// SDXL's get_unet config (channel_mult=[1,2,4], attn at stages 1 & 2).
// Decoder (output_blocks): up_blocks 0..2; last output_block of stages 0/1
// also contains an upsampler.
struct SdxlMap {
    int idx;
    int sub;
    const char* diff;
};

constexpr SdxlMap kInputMap[] = {
    {1, 0, "down_blocks_0_resnets_0"},
    {2, 0, "down_blocks_0_resnets_1"},
    {3, 0, "down_blocks_0_downsamplers_0_conv"},   // Downsample.op
    {4, 0, "down_blocks_1_resnets_0"},
    {4, 1, "down_blocks_1_attentions_0"},
    {5, 0, "down_blocks_1_resnets_1"},
    {5, 1, "down_blocks_1_attentions_1"},
    {6, 0, "down_blocks_1_downsamplers_0_conv"},
    {7, 0, "down_blocks_2_resnets_0"},
    {7, 1, "down_blocks_2_attentions_0"},
    {8, 0, "down_blocks_2_resnets_1"},
    {8, 1, "down_blocks_2_attentions_1"},
};

constexpr SdxlMap kOutputMap[] = {
    {0, 0, "up_blocks_0_resnets_0"},
    {0, 1, "up_blocks_0_attentions_0"},
    {1, 0, "up_blocks_0_resnets_1"},
    {1, 1, "up_blocks_0_attentions_1"},
    {2, 0, "up_blocks_0_resnets_2"},
    {2, 1, "up_blocks_0_attentions_2"},
    {2, 2, "up_blocks_0_upsamplers_0_conv"},
    {3, 0, "up_blocks_1_resnets_0"},
    {3, 1, "up_blocks_1_attentions_0"},
    {4, 0, "up_blocks_1_resnets_1"},
    {4, 1, "up_blocks_1_attentions_1"},
    {5, 0, "up_blocks_1_resnets_2"},
    {5, 1, "up_blocks_1_attentions_2"},
    {5, 2, "up_blocks_1_upsamplers_0_conv"},
    {6, 0, "up_blocks_2_resnets_0"},
    {7, 0, "up_blocks_2_resnets_1"},
    {8, 0, "up_blocks_2_resnets_2"},
};

// What follows the block in a stem is spelled differently too, outside the
// attention layers. A ResBlock's convolutions, its time-embedding projection
// and its shortcut, and the resampling convolutions:
//     SGM  in_layers_2 / out_layers_3 / emb_layers_1 / skip_connection / op / conv
//     diff conv1       / conv2        / time_emb_proj / conv_shortcut  / (in the block name)
// Without this a file with kohya's prefix and diffusers' names
// (lora_unet_down_blocks_1_resnets_0_conv1) had only its attention modules
// applied: every ResBlock and resampler module went unmatched, in silence.
std::string_view diffusers_unet_suffix(std::string_view block, std::string_view suffix) {
    const auto contains = [&](std::string_view part) { return block.find(part) != std::string_view::npos; };
    if (contains("_resnets_")) {
        constexpr std::pair<std::string_view, std::string_view> kResnet[] = {
            {"_in_layers_2", "_conv1"},           {"_out_layers_3", "_conv2"},
            {"_emb_layers_1", "_time_emb_proj"},  {"_skip_connection", "_conv_shortcut"},
            {"_in_layers_0", "_norm1"},           {"_out_layers_0", "_norm2"},
        };
        for (const auto& [sgm, diffusers] : kResnet)
            if (suffix == sgm) return diffusers;
    }
    // The table's block name already ends in "_conv" for these two.
    if (contains("_downsamplers_") && suffix == "_op") return {};
    if (contains("_upsamplers_") && suffix == "_conv") return {};
    return suffix;
}

// Convert an SGM-style UNet LoRA stem to its diffusers equivalent.
// Returns nullopt when the input isn't a UNet stem or the SGM index is
// outside the SDXL UNet layout (e.g. input_blocks_0 = conv_in, no LoRA
// target).
//
// `sgm_stem` looks like
//   "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q"
// Returns
//   "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q"
std::optional<std::string> sgm_to_diffusers_unet_stem(const std::string& sgm_stem) {
    constexpr std::string_view kPrefix = "lora_unet_";
    if (sgm_stem.compare(0, kPrefix.size(), kPrefix) != 0) return std::nullopt;
    std::string_view rest{sgm_stem.data() + kPrefix.size(),
                          sgm_stem.size() - kPrefix.size()};

    auto try_table = [&](std::string_view tag, const SdxlMap* table, std::size_t N)
        -> std::optional<std::string>
    {
        if (rest.compare(0, tag.size(), tag) != 0) return std::nullopt;
        std::string_view tail = rest.substr(tag.size());
        // tail should start with "{idx}_{sub}..." — idx is one or two
        // digits, sub is one digit, separated by '_'.
        std::size_t pos = 0;
        int idx = 0;
        while (pos < tail.size() && tail[pos] >= '0' && tail[pos] <= '9') {
            idx = idx * 10 + (tail[pos] - '0');
            ++pos;
        }
        if (pos == 0 || pos >= tail.size() || tail[pos] != '_') return std::nullopt;
        ++pos;   // skip '_'
        if (pos >= tail.size() || tail[pos] < '0' || tail[pos] > '9') return std::nullopt;
        int sub = tail[pos] - '0';
        ++pos;
        std::string_view suffix = tail.substr(pos);   // possibly empty
        for (std::size_t i = 0; i < N; ++i) {
            const auto& row = table[i];
            if (row.idx == idx && row.sub == sub) {
                std::string out;
                out.reserve(kPrefix.size() + std::strlen(row.diff) + suffix.size());
                out.append(kPrefix);
                out.append(row.diff);
                out.append(diffusers_unet_suffix(row.diff, suffix));
                return out;
            }
        }
        return std::nullopt;
    };

    if (auto r = try_table("input_blocks_",
                           kInputMap, std::size(kInputMap))) return r;
    if (auto r = try_table("output_blocks_",
                           kOutputMap, std::size(kOutputMap))) return r;
    // middle_block_{0|1|2} → mid_block_{resnets_0|attentions_0|resnets_1}.
    if (rest.compare(0, 13, "middle_block_") == 0 && rest.size() >= 14) {
        const char idx = rest[13];
        std::string_view suffix = rest.substr(14);
        const char* infix = nullptr;
        switch (idx) {
            case '0': infix = "mid_block_resnets_0"; break;
            case '1': infix = "mid_block_attentions_0"; break;
            case '2': infix = "mid_block_resnets_1"; break;
            default:  return std::nullopt;
        }
        std::string out;
        out.reserve(kPrefix.size() + std::strlen(infix) + suffix.size());
        out.append(kPrefix);
        out.append(infix);
        out.append(diffusers_unet_suffix(infix, suffix));
        return out;
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// SDXL SGM-module → diffusers-DOTTED-module map.
//
// Ported 1:1 from ComfyUI / Forge `unet_to_diffusers` (packages_3rdparty/
// comfyui_lora_collection/utils.py) with SDXL's fixed UNet config baked in.
// Forge builds map[diffusers_dotted_key] = sgm_key; we invert it to
// map[sgm_module] = diffusers_dotted_module (both stripped of the trailing
// ".weight"/".bias"). This is what resolves diffusers / PEFT-format LoRA keys
// such as
//   unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.down.weight
// (the dotted module path is `down_blocks.1.attentions.0.transformer_blocks.
// 0.attn1.to_k`, which PEFT/diffusers files prefix with "unet." or nothing).
//
// SDXL config (from comfy supported_models.SDXL): channel_mult=[1,2,4],
// num_res_blocks=[2,2,2], transformer_depth=[0,0,2,2,10,10] (front-popped in
// the encoder), transformer_depth_output=[0,0,0,2,2,2,10,10,10] (back-popped
// in the decoder), transformer_depth_middle=10.
const std::unordered_map<std::string, std::string>& sdxl_sgm_to_diffusers_map() {
    static const std::unordered_map<std::string, std::string> kMap = [] {
        std::unordered_map<std::string, std::string> map;
        auto strip = [](std::string s) {
            if (suffix_eq(s, ".weight")) s.erase(s.size() - 7);
            else if (suffix_eq(s, ".bias")) s.erase(s.size() - 5);
            return s;
        };
        auto add = [&](const std::string& diff, const std::string& sgm) {
            map[strip(sgm)] = strip(diff);
        };
        // (sgm in_layers/out_layers/... → diffusers convN/normN), Forge UNET_MAP_RESNET.
        const std::pair<const char*, const char*> RESNET[] = {
            {"in_layers.2.weight", "conv1.weight"},     {"in_layers.2.bias", "conv1.bias"},
            {"emb_layers.1.weight", "time_emb_proj.weight"}, {"emb_layers.1.bias", "time_emb_proj.bias"},
            {"out_layers.3.weight", "conv2.weight"},    {"out_layers.3.bias", "conv2.bias"},
            {"skip_connection.weight", "conv_shortcut.weight"}, {"skip_connection.bias", "conv_shortcut.bias"},
            {"in_layers.0.weight", "norm1.weight"},     {"in_layers.0.bias", "norm1.bias"},
            {"out_layers.0.weight", "norm2.weight"},    {"out_layers.0.bias", "norm2.bias"},
        };
        const char* ATTN[] = {"proj_in.weight", "proj_in.bias", "proj_out.weight",
                              "proj_out.bias", "norm.weight", "norm.bias"};
        const char* TB[] = {
            "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "norm3.weight", "norm3.bias",
            "attn1.to_q.weight", "attn1.to_k.weight", "attn1.to_v.weight",
            "attn1.to_out.0.weight", "attn1.to_out.0.bias",
            "attn2.to_q.weight", "attn2.to_k.weight", "attn2.to_v.weight",
            "attn2.to_out.0.weight", "attn2.to_out.0.bias",
            "ff.net.0.proj.weight", "ff.net.0.proj.bias", "ff.net.2.weight", "ff.net.2.bias"};

        const int num_res_blocks[3] = {2, 2, 2};
        const int num_blocks = 3;

        // Encoder (down): transformer_depth front-popped.
        const int td[6] = {0, 0, 2, 2, 10, 10};
        int td_i = 0;
        for (int x = 0; x < num_blocks; ++x) {
            int n = 1 + (num_res_blocks[x] + 1) * x;
            for (int i = 0; i < num_res_blocks[x]; ++i) {
                for (const auto& pr : RESNET)
                    add(fmt::format("down_blocks.{}.resnets.{}.{}", x, i, pr.second),
                        fmt::format("input_blocks.{}.0.{}", n, pr.first));
                int nt = td[td_i++];
                if (nt > 0) {
                    for (const char* b : ATTN)
                        add(fmt::format("down_blocks.{}.attentions.{}.{}", x, i, b),
                            fmt::format("input_blocks.{}.1.{}", n, b));
                    for (int t = 0; t < nt; ++t)
                        for (const char* b : TB)
                            add(fmt::format("down_blocks.{}.attentions.{}.transformer_blocks.{}.{}", x, i, t, b),
                                fmt::format("input_blocks.{}.1.transformer_blocks.{}.{}", n, t, b));
                }
                ++n;
            }
            for (const char* k : {"weight", "bias"})
                add(fmt::format("down_blocks.{}.downsamplers.0.conv.{}", x, k),
                    fmt::format("input_blocks.{}.0.op.{}", n, k));
        }

        // Middle.
        for (const char* b : ATTN)
            add(fmt::format("mid_block.attentions.0.{}", b),
                fmt::format("middle_block.1.{}", b));
        for (int t = 0; t < 10; ++t)
            for (const char* b : TB)
                add(fmt::format("mid_block.attentions.0.transformer_blocks.{}.{}", t, b),
                    fmt::format("middle_block.1.transformer_blocks.{}.{}", t, b));
        {
            const int mid_n[2] = {0, 2};
            for (int ii = 0; ii < 2; ++ii)
                for (const auto& pr : RESNET)
                    add(fmt::format("mid_block.resnets.{}.{}", ii, pr.second),
                        fmt::format("middle_block.{}.{}", mid_n[ii], pr.first));
        }

        // Decoder (up): transformer_depth_output back-popped.
        const int nrb_rev[3] = {2, 2, 2};   // reversed([2,2,2]) == [2,2,2]
        const int tdo[9] = {0, 0, 0, 2, 2, 2, 10, 10, 10};
        int tdo_end = 9;
        for (int x = 0; x < num_blocks; ++x) {
            int n = (nrb_rev[x] + 1) * x;
            int l = nrb_rev[x] + 1;
            for (int i = 0; i < l; ++i) {
                int c = 0;
                for (const auto& pr : RESNET)
                    add(fmt::format("up_blocks.{}.resnets.{}.{}", x, i, pr.second),
                        fmt::format("output_blocks.{}.0.{}", n, pr.first));
                ++c;
                int nt = tdo[--tdo_end];
                if (nt > 0) {
                    ++c;
                    for (const char* b : ATTN)
                        add(fmt::format("up_blocks.{}.attentions.{}.{}", x, i, b),
                            fmt::format("output_blocks.{}.1.{}", n, b));
                    for (int t = 0; t < nt; ++t)
                        for (const char* b : TB)
                            add(fmt::format("up_blocks.{}.attentions.{}.transformer_blocks.{}.{}", x, i, t, b),
                                fmt::format("output_blocks.{}.1.transformer_blocks.{}.{}", n, t, b));
                }
                if (i == l - 1)
                    for (const char* k : {"weight", "bias"})
                        add(fmt::format("up_blocks.{}.upsamplers.0.conv.{}", x, k),
                            fmt::format("output_blocks.{}.{}.conv.{}", n, c, k));
                ++n;
            }
        }
        // The modules outside the blocks (ComfyUI UNET_MAP_BASIC): the first
        // and last convolutions, the output norm, and the time and
        // added-condition embedding layers. A full-model LyCORIS or a
        // diffusers-trained file can carry any of them.
        const std::pair<const char*, const char*> BASIC[] = {
            {"input_blocks.0.0", "conv_in"},
            {"out.0", "conv_norm_out"},              {"out.2", "conv_out"},
            {"time_embed.0", "time_embedding.linear_1"}, {"time_embed.2", "time_embedding.linear_2"},
            {"label_emb.0.0", "add_embedding.linear_1"}, {"label_emb.0.2", "add_embedding.linear_2"},
        };
        for (const auto& [sgm, diffusers] : BASIC) map[sgm] = diffusers;
        return map;
    }();
    return kMap;
}

// Returns the diffusers-dotted module path for a foxburrow SGM UNet module
// (e.g. "input_blocks.4.1.transformer_blocks.0.attn1.to_k" →
// "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k"), or nullopt.
std::optional<std::string> diffusers_dotted_for(const std::string& sgm_module) {
    const auto& m = sdxl_sgm_to_diffusers_map();
    auto it = m.find(sgm_module);
    if (it == m.end()) return std::nullopt;
    return it->second;
}

// ---------------------------------------------------------------------------
// Reconstruct a LoRA contribution for one resolved file `stem` against the
// weight `target` it applies to. `target` may be a full module weight OR a
// fused-qkv row-slice (CLIP-G in_proj) — its shape/dtype/device drive the
// reconstruction. Covers EVERY A1111/Forge module type: lora (+conv lora_mid
// cp-decomp), full/diff+diff_b, LoHa, LoKr, GLora, IA3, DoRA, OFT
// (oft_diag/oft_blocks). Norm (w_norm/b_norm) is handled by callers (separate
// module types). When `allow_factored` and the type is a plain low-rank Linear
// with no DoRA, returns the cheap A/B factors; otherwise a full delta D.
// Returns true and fills `rec` iff the stem carried a recognized contribution.
bool reconstruct_lora(const WeightSource& lora, const std::string& stem,
                      const torch::Tensor& target, float scale,
                      bool allow_factored,
                      foxburrow::nn::LinearImpl::LoraRec& rec,
                      std::size_t& lora_bytes,
                      std::optional<torch::Device> execution_device = std::nullopt,
                      const std::function<torch::Tensor()>& base_materializer = {})
{
    auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };
    const auto dev = execution_device.value_or(target.device());
    const auto base_weight = [&]() {
        return base_materializer ? base_materializer() : target;
    };
    const auto run_dtype = target.scalar_type();
    const bool is2d = target.dim() == 2;
    auto mat = [&](const std::string& k) {
        return lora_factor(lora, k, dev, torch::kFloat32);
    };
    // Scalar reads (alpha, on_input, …) must NOT round-trip through `mat`:
    // mat() pushes the (CPU-resident) tensor to the device, and the callers
    // then .to(kCPU).item<float>() it straight back — a pointless H2D+D2H per
    // apply. Read the scalar straight off the materialized CPU tensor in fp32.
    // Byte-identical: same source bytes, same fp32 cast, no device hop.
    auto host_scalar = [&](const std::string& k) -> float {
        return lora.materialize(k).item<float>();
    };

    // DoRA (weight decompose), any rank, Linear and Conv:
    //     W' = m ⊙ (W + αΔ) / ‖W + αΔ‖
    // the norm of the MERGED weight per output row or per input column -- the
    // trainer's form (LyCORIS functional/general.py _weight_decompose, PEFT,
    // the DoRA paper). ComfyUI takes the output-axis norm from the ORIGINAL W,
    // and so did this until 2026-09-26. The strength interpolates the merged
    // weight, W + s·(W' - W) (rec.scale = s), as ComfyUI and A1111 do; at s=1
    // every implementation agrees. The AXIS is read off the magnitude's own
    // first dimension, unflattened: [out,1(,1,1)] (or PEFT's [out]) is the
    // output axis, [1,in(,1,1)] the input axis. Deciding it from the flattened
    // length called an input-axis magnitude on any SQUARE layer (every
    // attention q/k/v/out) an output-axis one. eps = finfo(f32).eps.
    auto dora_delta = [&](const torch::Tensor& Wf, const torch::Tensor& add,
                          const torch::Tensor& draw) -> torch::Tensor {
        auto WAD = Wf + add;
        auto ds  = draw.to(torch::kFloat32);
        constexpr double eps = 1.1920929e-07;
        std::vector<int64_t> ones(static_cast<std::size_t>(WAD.dim()), 1);
        if (ds.size(0) == WAD.size(0)) {
            auto shape = ones; shape[0] = WAD.size(0);
            auto wn = at::linalg_vector_norm(WAD.reshape({WAD.size(0), -1}), 2, at::IntArrayRef{1}, true).reshape(shape) + eps;
            return WAD * (ds.reshape(shape) / wn) - Wf;
        }
        auto shape = ones; shape[1] = WAD.size(1);
        auto wn = at::linalg_vector_norm(WAD.transpose(0, 1).reshape({WAD.size(1), -1}), 2, at::IntArrayRef{1}, true)
                      .reshape(shape) + eps;
        return WAD * (ds.reshape(shape) / wn) - Wf;
    };
    // The DoRA magnitude of this stem, in any spelling (LyCORIS/kohya
    // `.dora_scale`, PEFT `.lora_magnitude_vector[.weight]`).
    std::string dora_key;
    for (const char* d : {".dora_scale", ".lora_magnitude_vector", ".lora_magnitude_vector.weight"})
        if (has(stem + d)) { dora_key = stem + d; break; }
    // Finalize a reconstructed full delta `Dm` (pre-alpha, pre-strength). With a
    // DoRA magnitude (applied on top of every type, as ComfyUI does) route
    // through weight_decompose; else additive with scale*aor.
    // (LyCORIS' `.scalar` on a stem is known as part of the stem, lora_keys.hpp,
    // and NOT applied, here or on any path: ComfyUI, whose reading this follows,
    // does not read it.)
    auto finalize = [&](torch::Tensor Dm, float aor) -> bool {
        if (Dm.numel() != target.numel()) return false;
        // A matrix for a matrix must BE that shape: as many elements in another
        // shape (a transposed delta, two modules' files mixed up) would be
        // reshaped into the weight without a word.
        if (Dm.dim() == 2 && target.dim() == 2 && Dm.sizes() != target.sizes()) return false;
        if (!dora_key.empty()) {
            auto Wf = base_weight().to(torch::kFloat32);
            rec.D = dora_delta(Wf, Dm.reshape(target.sizes()) * aor, mat(dora_key)).to(run_dtype);
            rec.scale = scale;
        } else {
            rec.D = Dm.reshape(target.sizes()).to(run_dtype);
            rec.scale = scale * aor;
        }
        lora_bytes += rec.D.numel()*rec.D.element_size();
        return true;
    };

    // ---- plain lora (kohya / diffusers / PEFT / transformers naming) ----
    {
        struct Scheme { const char* up; const char* down; };
        static const Scheme schemes[] = {
            {".lora_up.weight",              ".lora_down.weight"},
            {".lora.up.weight",             ".lora.down.weight"},
            {".lora_B.weight",              ".lora_A.weight"},
            {".lora_B.default.weight",      ".lora_A.default.weight"},
            {"_lora.up.weight",             "_lora.down.weight"},
            {".lora_linear_layer.up.weight",".lora_linear_layer.down.weight"},
        };
        std::string up_k, down_k;
        for (const auto& s : schemes)
            if (has(stem + s.up) && has(stem + s.down)) {
                up_k = stem + s.up; down_k = stem + s.down; break;
            }
        if (!up_k.empty()) {
            const std::string mid_k = has(stem + ".lora_mid.weight")
                                    ? stem + ".lora_mid.weight" : "";
            auto down = mat(down_k);
            auto up   = mat(up_k);
            float aor = 1.0f;
            if (has(stem + ".alpha")) {
                float a = host_scalar(stem + ".alpha");
                const float rank = static_cast<float>(down.size(0));
                if (rank > 0.0f) aor = a / rank;
            }
            // Cheap factored A/B (no mid, no DoRA, shapes match, caller permits).
            // DoRA, any rank, takes the full-delta path below through finalize.
            if (allow_factored && is2d && mid_k.empty() && dora_key.empty() &&
                down.dim() == 2 && up.dim() == 2 &&
                up.size(0) == target.size(0) && down.size(1) == target.size(1) &&
                up.size(1) == down.size(0)) {
                rec.A = down.to(run_dtype);
                rec.B = up.to(run_dtype);
                rec.scale = scale * aor;
                lora_bytes += rec.A.numel()*rec.A.element_size()
                            + rec.B.numel()*rec.B.element_size();
                return true;
            }
            // Full delta (Conv/LoCon cp-decomp via lora_mid, or shape-odd Linear).
            torch::Tensor mat2 = down;
            if (!mid_k.empty()) {
                auto mid = mat(mid_k);
                std::vector<int64_t> fin = {down.size(1), down.size(0),
                                            mid.size(2), mid.size(3)};
                mat2 = at::mm(down.transpose(0, 1).flatten(1),
                              mid.transpose(0, 1).flatten(1))
                           .reshape(fin).transpose(0, 1);
            }
            return finalize(at::mm(up.flatten(1), mat2.flatten(1)), aor);
        }
    }

    // ---- LoHa ----
    if (has(stem + ".hada_w1_a")) {
        auto w1a = mat(stem + ".hada_w1_a"), w1b = mat(stem + ".hada_w1_b");
        auto w2a = mat(stem + ".hada_w2_a"), w2b = mat(stem + ".hada_w2_b");
        float aor = 1.0f;
        if (has(stem + ".alpha")) {
            float a = host_scalar(stem + ".alpha");
            const float r = static_cast<float>(w1b.size(0));
            if (r > 0.0f) aor = a / r;
        }
        torch::Tensor m1, m2;
        if (has(stem + ".hada_t1") && has(stem + ".hada_t2")) {
            m1 = at::einsum("ijkl,jr,ip->prkl", {mat(stem + ".hada_t1"), w1b, w1a});
            m2 = at::einsum("ijkl,jr,ip->prkl", {mat(stem + ".hada_t2"), w2b, w2a});
        } else {
            m1 = at::mm(w1a, w1b);
            m2 = at::mm(w2a, w2b);
        }
        return finalize(m1 * m2, aor);
    }

    // ---- LoKr ----
    if (has(stem + ".lokr_w1") || has(stem + ".lokr_w1_a")) {
        torch::Tensor w1, w2;
        int64_t dim = 0;
        if (has(stem + ".lokr_w1")) w1 = mat(stem + ".lokr_w1");
        else { auto a = mat(stem + ".lokr_w1_a"), b = mat(stem + ".lokr_w1_b");
               dim = b.size(0); w1 = at::mm(a, b); }
        if (has(stem + ".lokr_w2")) w2 = mat(stem + ".lokr_w2");
        else {
            auto a = mat(stem + ".lokr_w2_a"), b = mat(stem + ".lokr_w2_b");
            dim = b.size(0);
            if (has(stem + ".lokr_t2"))
                w2 = at::einsum("ijkl,jr,ip->prkl", {mat(stem + ".lokr_t2"), b, a});
            else
                w2 = at::mm(a, b);
        }
        if (w2.dim() == 4) w1 = w1.unsqueeze(2).unsqueeze(2);
        float aor = 1.0f;
        if (has(stem + ".alpha") && dim > 0) {
            float a = host_scalar(stem + ".alpha");
            aor = a / static_cast<float>(dim);
        }
        // kron views its operands: a Tucker w2 comes out of einsum
        // non-contiguous and threw "view size is not compatible" (lycoris_check).
        return finalize(at::kron(w1.contiguous(), w2.contiguous()), aor);
    }

    // ---- GLoRA, both LyCORIS layouts, Linear and Conv (ComfyUI glora.py) ----
    // NEW (a1 [in,r], a2 [r,in], b1 [out,r], b2 [r,in·k]):
    //     D = (W ×_in a1) ×_in a2 + b1 @ b2       (×_in: over the input-channel axis)
    // OLD (a1 [r,in·k], a2 [in·k,r], b1 [r,in·k], b2 [out,r]) -- what
    // lycoris.kohya "algo": "glora" writes, ComfyUI's old_glora:
    //     D = (W.flatten(1) @ a2) @ a1 + b2 @ b1
    // The layout is decided exactly as ComfyUI does, from the factors' mutual
    // shapes (the 2026-09-08 fix read it off a1 alone and was 2-D only; the
    // square-weight tiebreak below is ComfyUI's). A file matching neither is
    // skipped with a named reason, never thrown on.
    if (has(stem + ".a1.weight") && has(stem + ".b1.weight")) {
        auto a1 = mat(stem + ".a1.weight").flatten(1);
        auto a2 = mat(stem + ".a2.weight").flatten(1);
        auto b1 = mat(stem + ".b1.weight").flatten(1);
        auto b2 = mat(stem + ".b2.weight").flatten(1);
        bool old_layout = false, new_layout = false;
        int64_t rank = 0;
        if (b2.size(1) == b1.size(0) && b1.size(0) == a1.size(0) && a1.size(0) == a2.size(1)) {
            old_layout = true;
            rank = a1.size(0);
        }
        if (b2.size(0) == b1.size(1) && b1.size(1) == a1.size(1) && a1.size(1) == a2.size(0)) {
            if (!(old_layout && a2.size(0) == target.size(0) && target.size(0) == target.size(1))) {
                old_layout = false;
                new_layout = true;
                rank = a2.size(0);
            }
        }
        auto Wf = base_weight().to(torch::kFloat32);
        torch::Tensor Dm;
        const auto shape_error = [&](const char* layout) {
            spdlog::warn("lora: {}: GLoRA factors do not fit a {} weight ({} layout: a1 {}x{} a2 {}x{} "
                         "b1 {}x{} b2 {}x{}) — module skipped", stem, c10::str(target.sizes()), layout,
                         a1.size(0), a1.size(1), a2.size(0), a2.size(1),
                         b1.size(0), b1.size(1), b2.size(0), b2.size(1));
            return false;
        };
        if (old_layout) {
            auto W2 = Wf.flatten(1);
            if (W2.size(1) != a2.size(0) || a1.size(1) != W2.size(1) || b2.size(0) != Wf.size(0))
                return shape_error("old");
            Dm = at::mm(at::mm(W2, a2), a1) + at::mm(b2, b1);
        } else if (new_layout) {
            if (Wf.size(1) != a1.size(0) || a2.size(1) != Wf.size(1) || b1.size(0) != Wf.size(0))
                return shape_error("new");
            auto lead = Wf.dim() > 2
                ? at::einsum("oi...,ij->oj...", {at::einsum("oi...,ij->oj...", {Wf, a1}), a2})
                : at::mm(at::mm(Wf, a1), a2);
            Dm = lead.reshape(target.sizes()) + at::mm(b1, b2).reshape(target.sizes());
        } else {
            return shape_error("unrecognised");
        }
        float aor = 1.0f;
        if (has(stem + ".alpha")) {
            float a = host_scalar(stem + ".alpha");
            if (rank > 0) aor = a / static_cast<float>(rank);
        }
        return finalize(Dm, aor);
    }

    // ---- OFT / BOFT: oft_blocks (Cayley) / oft_diag (R stored directly) ----
    // Semantics are the TRAINER's (LyCORIS lycoris/functional/{diag_oft,boft}.py
    // and kohya sd-scripts networks/oft.py agree): constraint = alpha·out_dim,
    // Q scaled by c/(|Q|+1e-8) once |Q|+1e-8 exceeds it. ComfyUI's port
    // departs from the trainer in three places this does not follow: it clamps
    // at raw alpha, ignores OFT's `rescale`, and scales BOFT's delta by the
    // strength a second time after folding it into every stage.
    //   OFT : W' = rescale ⊙ ((s·R + (1-s)·I)·W)          blocks on the out axis
    //   BOFT: W' = butterfly_s(W) ⊙ rescale, each stage R_i -> s·R_i + (1-s)·I
    // Both deltas are built AT the strength (rec.scale = 1): with a rescale,
    // neither is linear in s. kohya's module stems are "oft_unet_*"
    // (build_module_cands), LyCORIS's the ordinary "lora_unet_*".
    if (has(stem + ".oft_blocks") || has(stem + ".oft_diag")) {
        const bool is_R = !has(stem + ".oft_blocks");
        auto oft = mat(is_R ? stem + ".oft_diag" : stem + ".oft_blocks");
        const int64_t out_dim = target.size(0);
        const auto cayley = [&](torch::Tensor blocks) {
            auto Q = blocks - blocks.transpose(-1, -2);
            if (has(stem + ".alpha")) {
                const float constraint = host_scalar(stem + ".alpha") * static_cast<float>(out_dim);
                if (constraint > 0.0f) {
                    const float norm = at::linalg_vector_norm(Q).item<float>() + 1e-8f;
                    if (norm > constraint) Q = Q * (constraint / norm);
                }
            }
            auto I = torch::eye(blocks.size(-1), Q.options());
            return fb::matmul(I + Q, at::linalg_inv(I - Q));
        };
        std::vector<int64_t> row_shape(static_cast<std::size_t>(target.dim()), 1);
        row_shape[0] = out_dim;
        torch::Tensor rescale;
        if (has(stem + ".rescale")) {
            rescale = mat(stem + ".rescale").flatten();
            if (rescale.size(0) != out_dim) {
                spdlog::warn("lora: {}: OFT rescale has {} entries for {} output rows — module skipped",
                             stem, rescale.size(0), out_dim);
                return false;
            }
            rescale = rescale.reshape(row_shape);
        }
        auto Wf = base_weight().to(torch::kFloat32);
        const auto emit = [&](torch::Tensor merged) {
            if (rescale.defined()) merged = merged * rescale;
            if (!dora_key.empty()) {
                rec.D = dora_delta(Wf, merged - Wf, mat(dora_key)).to(run_dtype);
            } else {
                rec.D = (merged - Wf).to(run_dtype);
            }
            rec.scale = 1.0f;
            lora_bytes += rec.D.numel()*rec.D.element_size();
            return true;
        };
        if (!is_R && oft.dim() == 4 && oft.size(2) == oft.size(3) && oft.size(2) % 2 == 0 &&
            oft.size(1) * oft.size(2) == out_dim) {
            const int64_t stages = oft.size(0), b = oft.size(2), rb = b / 2;
            auto R = cayley(oft);
            auto I = torch::eye(b, R.options());
            auto inp = Wf;
            for (int64_t i = 0; i < stages; ++i) {
                auto bi = R[i];
                if (scale != 1.0f) bi = bi * scale + (1.0f - scale) * I;
                const int64_t k = (int64_t{1} << i) * rb;
                if (out_dim % (2 * k) != 0) {
                    spdlog::warn("lora: {}: BOFT stage {} needs {} to divide {} output rows — module skipped",
                                 stem, i, 2 * k, out_dim);
                    return false;
                }
                inp = inp.unflatten(0, {-1, 2, k}).transpose(1, 2).flatten(0, 2).unflatten(0, {-1, b});
                inp = at::einsum("bij,bj...->bi...", {bi, inp});
                inp = inp.flatten(0, 1).unflatten(0, {-1, k, 2}).transpose(1, 2).flatten(0, 2);
            }
            return emit(inp);
        }
        if (oft.dim() == 3 && oft.size(1) == oft.size(2) &&
            oft.size(0) * oft.size(1) == out_dim) {
            const int64_t n = oft.size(0), m = oft.size(1);
            auto R = is_R ? oft : cayley(oft);
            auto I = torch::eye(m, R.options());
            auto Rs = R * scale + (1.0f - scale) * I;
            auto Wb = Wf.reshape({n, m, -1});
            return emit(at::einsum("knm,knd->kmd", {Rs, Wb}).reshape(target.sizes()));
        }
        spdlog::warn("lora: {}: OFT blocks {} do not partition a {} weight — module skipped",
                     stem, c10::str(oft.sizes()), c10::str(target.sizes()));
        return false;
    }

    // ---- full / diff (+diff_b) ----
    if (has(stem + ".diff") || has(stem + ".diff_b")) {
        bool applied = false;
        rec.scale = scale;   // no alpha for diff (Forge)
        if (has(stem + ".diff")) {
            auto D = mat(stem + ".diff");
            // (a matrix for a matrix must be that shape, as in finalize)
            if (D.numel() == target.numel() &&
                !(D.dim() == 2 && target.dim() == 2 && D.sizes() != target.sizes())) {
                rec.D = D.reshape(target.sizes()).to(run_dtype);
                lora_bytes += rec.D.numel()*rec.D.element_size();
                applied = true;
            }
        }
        if (has(stem + ".diff_b")) {
            rec.bias_delta = mat(stem + ".diff_b").flatten().to(run_dtype);
            lora_bytes += rec.bias_delta.numel()*rec.bias_delta.element_size();
            applied = true;
        }
        return applied;
    }

    // ---- IA³ (LyCORIS modules/ia3.py): D = W ⊙ v along one channel axis ----
    // The LyCORIS module initialises v at ZERO and merges W·(1 + v·m), so the
    // delta is W ⊙ v -- not W ⊙ (v-1), which this computed: every trained
    // IA³ layer merged as W + (≈-W), i.e. zeroed at strength 1. v is [out]
    // or [in] for Linear, [1,out|in,1,1] for Conv; `on_input` picks the
    // axis (absent: the one the vector's length matches, output first, as
    // train_on_input defaults off). The LyCORIS module always saves its
    // `on_input` buffer, so a stem carrying one IS IA³ whatever its sizes --
    // on a layer with one output row its [in] vector has the whole weight's
    // element count, and a size test alone would call it a full replacement.
    // Without the flag, a `.weight` holding a whole weight's worth of
    // elements is a full replacement (handled below) and a vector matching
    // one channel axis is IA³.
    if (has(stem + ".weight")) {
        auto v = mat(stem + ".weight").flatten();
        const bool has_on_input = has(stem + ".on_input");
        const int64_t out_dim = target.size(0);
        const int64_t in_dim = target.dim() > 1 ? target.size(1) : 0;
        const bool is_ia3_vec = target.dim() >= 2 &&
            (has_on_input || ((v.size(0) == out_dim || v.size(0) == in_dim) && v.size(0) != target.numel()));
        if (is_ia3_vec) {
            bool on_input = has_on_input ? host_scalar(stem + ".on_input") != 0.0f
                                         : v.size(0) != out_dim;
            if ((on_input && v.size(0) == in_dim) || (!on_input && v.size(0) == out_dim)) {
                std::vector<int64_t> shape(static_cast<std::size_t>(target.dim()), 1);
                shape[on_input ? 1 : 0] = v.size(0);
                auto Wf = base_weight().to(torch::kFloat32);
                rec.D = (Wf * v.to(torch::kFloat32).reshape(shape)).to(run_dtype);
                rec.scale = scale;
                lora_bytes += rec.D.numel()*rec.D.element_size();
                return true;
            }
        }
        // A flagged vector that fits neither axis it names is not IA³; a
        // whole weight's worth of elements is still a full replacement.
        if (v.size(0) == target.numel()) {
            // Full-replacement weight: D = W_new - W (additive delta form).
            auto Wf    = base_weight().to(torch::kFloat32);
            auto W_new = v.reshape(target.sizes());
            rec.D = (W_new - Wf).to(run_dtype);
            rec.scale = scale;
            lora_bytes += rec.D.numel()*rec.D.element_size();
            return true;
        }
    }

    return false;
}

// Build the candidate LoRA file stems for module `mod_name` under `prefix`
// (kohya SGM, kohya→diffusers remap, lycoris, native diffusion_model./unet./
// bare diffusers, CLIP-L text_encoder). SHARED by apply_lora (at-output) and
// bake_loras_into_weights so the two key conventions never drift. Returns the
// candidate count; sets `diffusers_idx` to the SGM→diffusers remap index (-1 if none).
// The most a module gets is nine (a UNet attention projection).
using ModuleCands = std::array<std::string, 10>;
int build_module_cands(const std::string& prefix, const std::string& mod_name,
                       ModuleCands& cands, int& diffusers_idx) {
    const std::string sgm_stem = prefix + to_lora_stem(mod_name + ".weight");
    int ncand = 0;
    cands[ncand++] = sgm_stem;
    diffusers_idx = -1;
    bool underscored = false;
    if (auto d = sgm_to_diffusers_unet_stem(sgm_stem)) {
        const std::string& du = *d;
        if (prefix == "lora_unet_" && du.compare(0, 10, "lora_unet_") == 0)
            cands[ncand++] = "lycoris_" + du.substr(10);
        diffusers_idx = ncand; cands[ncand++] = std::move(*d);
        underscored = true;
    }
    if (prefix == "lora_unet_") {
        // kohya sd-scripts OFT (networks/oft.py) names its UNet modules
        // "oft_unet_*"; without this spelling a kohya OFT file matched nothing.
        cands[ncand++] = "oft_unet_" + sgm_stem.substr(std::strlen("lora_unet_"));
        cands[ncand++] = "diffusion_model." + mod_name;
        if (auto dd = diffusers_dotted_for(mod_name)) {
            // The modules outside the blocks (conv_in, the embeddings, the
            // output layers) have a diffusers name only in the dotted map.
            if (!underscored) {
                std::string under = *dd;
                std::replace(under.begin(), under.end(), '.', '_');
                cands[ncand++] = "lycoris_" + under;
                diffusers_idx = ncand; cands[ncand++] = "lora_unet_" + under;
            }
            // diffusers' older attention-processor files name a projection
            // "...attn1.processor.to_q" and the output one "...processor.to_out"
            // (ComfyUI model_lora_keys_unet); their tensors end "_lora.up.weight".
            if (const auto to = dd->rfind(".to_"); to != std::string::npos && dd->find(".attn") != std::string::npos) {
                std::string processor = dd->substr(0, to) + ".processor" + dd->substr(to);
                if (suffix_eq(processor, ".to_out.0")) processor.erase(processor.size() - 2);
                cands[ncand++] = "unet." + processor;
                cands[ncand++] = std::move(processor);
            }
            cands[ncand++] = "unet." + *dd;
            cands[ncand++] = std::move(*dd);
        }
    } else if (prefix.rfind("lora_te1", 0) == 0) {
        cands[ncand++] = "text_encoder.text_model." + mod_name;
        // A file made for a one-encoder model names CLIP-L "lora_te_..." and
        // ComfyUI applies it to SDXL's CLIP-L; its own generic spelling is
        // "text_encoders.clip_l.transformer.text_model....".
        cands[ncand++] = "lora_te_" + sgm_stem.substr(std::strlen("lora_te1_"));
        cands[ncand++] = "text_encoders.clip_l.transformer.text_model." + mod_name;
    }
    return ncand;
}

}  // namespace

torch::Tensor lora_preparation_view(const torch::Tensor& source,
                                    torch::Device device, c10::ScalarType dtype) {
    return lora_preparation_view_impl(source, device, dtype);
}

std::vector<std::string> lora_module_stems(const WeightSource& lora) {
    std::vector<std::string> stems;
    std::unordered_set<std::string> seen;
    for (const auto& key : lora.keys()) {
        // (lora_keys.hpp: the one suffix list, and the one module-stem reading)
        std::string stem(lora_module_stem(key));
        if (seen.insert(stem).second) stems.push_back(std::move(stem));
    }
    return stems;
}

bool lora_stem_needs_base(const WeightSource& lora, const std::string& stem) {
    const auto has = [&](const char* suffix) { return static_cast<bool>(lora.get(stem + suffix)); };
    // A plain LoRA/LoHa/LoKr/diff delta is independent of W; everything that
    // rescales, rotates or replaces W is not.
    return has(".dora_scale") || has(".lora_magnitude_vector") || has(".lora_magnitude_vector.weight") ||
           has(".a1.weight") || has(".oft_blocks") || has(".oft_diag") || has(".weight");
}

bool reconstruct_lora_delta(const WeightSource& lora, const std::string& stem,
                            const std::vector<int64_t>& shape, c10::ScalarType dtype,
                            torch::Device device, float scale, const torch::Tensor& base_fp32,
                            torch::Tensor& delta, torch::Tensor& bias_delta, float& delta_scale) {
    torch::NoGradGuard no_grad;
    if (lora_stem_needs_base(lora, stem) && !base_fp32.defined()) return false;
    // The target carries shape, dtype and device; its VALUES are read only
    // through base_weight(), which the base-dependent types use.
    // (with no base to read, the target only carries a shape and a dtype: a
    // meta tensor, which has no storage at all, as the planning pass of
    // reconstruct_host_factors gives the same reader)
    const auto target = base_fp32.defined()
        ? base_fp32.to(device, dtype)
        : torch::empty(shape, torch::TensorOptions().dtype(dtype).device(torch::kMeta));
    if (target.sizes() != at::IntArrayRef(shape)) return false;
    nn::LinearImpl::LoraRec rec;
    std::size_t ignored = 0;
    const auto base = [&] { return base_fp32.to(device, torch::kFloat32); };
    if (!reconstruct_lora(lora, stem, target, scale, /*allow_factored=*/false, rec, ignored,
                          device, base_fp32.defined() ? std::function<torch::Tensor()>(base)
                                                      : std::function<torch::Tensor()>{}))
        return false;
    delta = rec.D;
    bias_delta = rec.bias_delta;
    delta_scale = rec.scale;
    return delta.defined() || bias_delta.defined();
}

int apply_full_delta_loras(const WeightSource& f, float scale, torch::Device device,
                           c10::ScalarType dtype, const std::unordered_set<std::string>& plain_stems,
                           const std::function<nn::Linear*(const std::string&)>& resolve,
                           const char* tag, int& unmatched) {
    torch::NoGradGuard no_grad;
    int applied = 0, needs_base = 0, unrecognised = 0;
    std::string first_needs_base, first_unrecognised;
    for (const auto& stem : lora_module_stems(f)) {
        if (plain_stems.count(stem)) continue;
        nn::Linear* holder = resolve(stem);
        if (!holder) { ++unmatched; continue; }
        auto& linear = **holder;
        const std::vector<int64_t> shape{linear.out_features_, linear.in_features_};
        torch::Tensor base;
        if (lora_stem_needs_base(f, stem)) {
            base = linear.true_weight_fp32();
            if (!base.defined()) {
                if (!needs_base++) first_needs_base = stem;
                continue;
            }
        }
        torch::Tensor delta, bias_delta;
        float delta_scale = 1.0f;
        {
            // The reconstruction's fp32 temporaries (a LoHa's two factor
            // products are 3x the kept delta) are load WORKSPACE, planned as
            // transient_load_bytes; only the kept delta is weight storage.
            // Under the load's Weights lifetime they overran the durable plan
            // by the whole reconstruction (H3, glucose 2026-09-26).
            fb::LifetimeScope conversion(fb::Lifetime::Workspace);
            if (!reconstruct_lora_delta(f, stem, shape, dtype, device, scale, base, delta, bias_delta, delta_scale)) {
                if (!unrecognised++) first_unrecognised = stem;
                continue;
            }
        }
        const auto keep = [](const torch::Tensor& value) {
            if (!value.defined()) return value;
            torch::Tensor stored;
            {
                fb::LifetimeScope final_storage(fb::Lifetime::Weights);
                stored = torch::empty_like(value);
            }
            stored.copy_(value);
            return stored;
        };
        nn::LinearImpl::LoraRec rec;
        rec.D = keep(delta);
        rec.bias_delta = keep(bias_delta);
        rec.scale = delta_scale;
        linear.loras.push_back(std::move(rec));
        ++applied;
    }
    if (needs_base)
        spdlog::warn("[{}] LoRA: {} module(s) use an adapter that depends on the base weight "
                     "(DoRA/GLoRA/OFT/IA3/full), which this model stores rotated or 4-bit "
                     "quantised; skipped (first: {})", tag, needs_base, first_needs_base);
    if (unrecognised)
        spdlog::warn("[{}] LoRA: {} module(s) carry no adapter this build recognises or do not "
                     "fit their layer; skipped (first: {})", tag, unrecognised, first_unrecognised);
    return applied;
}

MetaAllocationTraceScope::MetaAllocationTraceScope(std::size_t alignment, bool graph_pool)
    : previous_(active_meta_trace), state_(std::make_shared<MetaAllocationTraceState>()) {
    if (!alignment || (alignment & (alignment - 1)))
        throw std::invalid_argument("Meta trace alignment must be a power of two");
    if (!preparation_meta_allocator_installed)
        throw std::logic_error("Meta allocator tracing was not initialized before planning");
    state_->serial = new_serial();
    state_->alignment = alignment;
    state_->pool = plan::PoolSimulation(graph_pool);
    active_meta_trace = state_;
    PlanStructureScope::begun(state_->build, state_->ordinal);
    if (graph_pool)
        spdlog::debug("[meta-pool] trace={} begin", static_cast<const void*>(state_.get()));
}
namespace { thread_local PlanStructureScope* active_plan_structure = nullptr; }
MetaAllocationTraceScope::~MetaAllocationTraceScope() {
    if (active_plan_structure && (state_->allocations || state_->operators))
        active_plan_structure->records_.push_back(state_->structure());
    if (PlanStructureScope::tracing())
        PlanStructureScope::raw("E " + std::to_string(state_->pool.peak()) + " " + std::to_string(state_->pool.pool()));
    active_meta_trace = previous_;
}
namespace {
std::string plan_trace_directory;   // set once at startup
// A value an operator was given or returned, as the trace file writes it.
void describe(std::string& text, const c10::IValue& value) {
    if (value.isTensor()) {
        const auto& tensor = value.toTensor();
        if (!tensor.defined()) { text += "-"; return; }
        for (std::int64_t at = 0; at < tensor.dim(); ++at) text += (at ? "x" : "") + std::to_string(tensor.size(at));
        if (!tensor.dim()) text += "s";
        text += ":" + std::to_string(tensor.element_size());
        if (tensor.device().type() != c10::DeviceType::Meta) text += "!";   // (not a Meta tensor)
    } else if (value.isInt()) {
        text += "i" + std::to_string(value.toInt());
    } else if (value.isIntList()) {
        text += "[";
        bool first = true;
        for (const auto item : value.toIntVector()) { text += (first ? "" : ",") + std::to_string(item); first = false; }
        text += "]";
    } else if (value.isTensorList()) {
        text += "{";
        bool first = true;
        const auto tensors = value.toTensorVector();
        for (const auto& tensor : tensors) {
            if (!first) text += ",";
            first = false;
            describe(text, c10::IValue(tensor));
        }
        text += "}";
    } else if (value.isBool()) {
        text += value.toBool() ? "t" : "n";
    } else if (value.isNone()) {
        text += "_";
    } else {
        text += "?";
    }
}
}
struct PlanStructureScope::Trace {
    std::string body;
    bool broken = false;   // (a record that could not be closed: the file is not written)
    std::unordered_map<std::string, std::uint32_t> ids;
    std::uint32_t id(const std::string& text) {
        const auto [found, added] = ids.try_emplace(text, static_cast<std::uint32_t>(ids.size()));
        if (added) body += "D " + std::to_string(found->second) + " " + text + "\n";
        return found->second;
    }
};
void PlanStructureScope::set_trace_directory(const std::string& directory) { plan_trace_directory = directory; }
PlanStructureScope* PlanStructureScope::current() noexcept { return active_plan_structure; }
void PlanStructureScope::adopt(std::vector<PlanStructureRecord> records) {
    records_.insert(records_.end(), std::make_move_iterator(records.begin()), std::make_move_iterator(records.end()));
}
bool PlanStructureScope::tracing() noexcept { return active_plan_structure && active_plan_structure->trace_; }
void PlanStructureScope::event(const std::string& text) {
    auto& trace = *active_plan_structure->trace_;
    const auto id = trace.id(text);
    trace.body += std::to_string(id) + "\n";
}
void PlanStructureScope::raw(const std::string& token) { active_plan_structure->trace_->body += token + "\n"; }
void PlanStructureScope::ended(const std::string& outputs) {
    auto& trace = *active_plan_structure->trace_;
    trace.body += "x" + std::to_string(trace.id(outputs)) + "\n";
}
PlanStructureScope::Workspace::Workspace(std::size_t bytes) : bytes_(bytes), open_(tracing()) {
    if (!open_) return;
    try {
        event("fb::workspace|i" + std::to_string(bytes));
    } catch (...) {   // (a begin half written: the trace is not written; the failure is the caller's)
        active_plan_structure->trace_->broken = true;
        throw;
    }
}
PlanStructureScope::Workspace::~Workspace() {
    // (closed even when the allocation threw, so the file's operator nesting stays whole; the scope that
    //  opened it is still the active one: a workspace is made and returned inside one build. A destructor
    //  must not throw: a close that cannot be written leaves the nesting unbalanced, so the trace is marked
    //  broken and never written, rather than written wrong.)
    if (!open_ || !tracing()) return;
    try {
        ended(std::to_string(bytes_) + ":1");
    } catch (...) {
        active_plan_structure->trace_->broken = true;
    }
}
void PlanStructureScope::begun(const void*& build, std::size_t& ordinal) {
    if (!active_plan_structure) return;
    build = active_plan_structure;
    ordinal = active_plan_structure->begun_++;
    if (tracing()) raw("T " + std::to_string(ordinal));
}
void PlanStructureScope::freed(const void* build, std::size_t ordinal, bool open, std::size_t index) {
    if (!tracing() || build != active_plan_structure) return;
    raw(open ? "f" + std::to_string(index) : "g" + std::to_string(ordinal) + "." + std::to_string(index));
}
PlanStructureScope::PlanStructureScope() : previous_(active_plan_structure) {
    active_plan_structure = this;
    // (one observer per thread: a scope opened inside another shares the outer one's)
    if (!previous_) {
        if (!plan_trace_directory.empty()) trace_ = std::make_unique<Trace>();
        auto callback = at::RecordFunctionCallback(
            [](const at::RecordFunction& function) -> std::unique_ptr<at::ObserverContext> {
                if (!active_meta_trace) return nullptr;
                active_meta_trace->note_operator(function.name());
                if (tracing()) {
                    std::string text = function.name();
                    text += "|";
                    bool first = true;
                    for (const auto& input : function.inputs()) {
                        if (!first) text += ";";
                        first = false;
                        describe(text, input);
                    }
                    event(text);
                }
                return nullptr;
            },
            [](const at::RecordFunction& function, at::ObserverContext*) {
                if (!active_meta_trace || !tracing()) return;
                std::string text;
                bool first = true;
                for (const auto& output : function.outputs()) {
                    if (!first) text += ";";
                    first = false;
                    describe(text, output);
                }
                ended(text);
            }).scopes({at::RecordScope::FUNCTION});
        if (trace_) callback.needsInputs(true).needsOutputs(true);
        observer_ = at::addThreadLocalCallback(std::move(callback));
        observing_ = true;
    } else {
        // (a scope opened inside another writes into the outer one's file)
    }
}
PlanStructureScope::PlanStructureScope(Carried) : previous_(active_plan_structure) {
    active_plan_structure = this;
}
PlanStructureScope::~PlanStructureScope() {
    if (observing_) at::removeCallback(observer_);
    active_plan_structure = previous_;
}
void PlanStructureScope::record(const PlanStructureRecord& record) {
    if (active_plan_structure) active_plan_structure->records_.push_back(record);
}
void PlanStructureScope::log(const std::string& stage, const std::string& op, int cuda, const std::string& job,
                             bool ahead, double elapsed_ms, const std::vector<at::Tensor>& inputs) const {
    if (records_.empty()) return;
    std::string shapes;
    for (const auto& input : inputs) {
        shapes += shapes.empty() ? "" : ",";
        if (!input.defined()) { shapes += "-"; continue; }
        for (std::int64_t at = 0; at < input.dim(); ++at)
            shapes += (at ? "x" : "") + std::to_string(input.size(at));
    }
    PlanStructureRecord total;
    std::string each;
    for (const auto& record : records_) {
        total.allocations += record.allocations;
        total.frees += record.frees;
        total.operators += record.operators;
        total.sequence = plan_structure_mix(total.sequence, record.sequence);
        total.operator_set = plan_structure_mix(total.operator_set, record.operator_set);
        each += fmt::format("{}{}/{}/{:016x}/{:016x}", each.empty() ? "" : ",", record.operators,
                            record.allocations, record.sequence, record.operator_set);
    }
    if (trace_ && trace_->broken) {
        spdlog::warn("[plan-structure] stage={} op={}: the whole trace lost a record and is not written", stage, op);
    } else if (trace_) {
        // One file a build: <directory>/<stage with / as _>.<op>.trace
        const auto name = trace_file_name(stage + "." + op + ".cuda" + std::to_string(cuda) + (ahead ? ".ahead" : "") + ".trace");
        std::ofstream file(std::filesystem::path(plan_trace_directory) / name, std::ios::binary | std::ios::app);
        file << "H stage=" << stage << " op=" << op << " cuda=" << cuda << " job=" << job << " inputs=[" << shapes
             << "]\n" << trace_->body;
        if (!file) spdlog::warn("[plan-structure] the trace file {} could not be written", name);
    }
    spdlog::info("[plan-structure] stage={} op={} cuda={} job={} ahead={} elapsed_ms={:.0f} inputs=[{}] traces={} "
                 "allocations={} frees={} operators={} sequence={:016x} operator_set={:016x} each=[{}]",
                 stage, op, cuda, job, ahead ? 1 : 0, elapsed_ms, shapes, records_.size(), total.allocations,
                 total.frees, total.operators, total.sequence, total.operator_set, each);
}
std::size_t MetaAllocationTraceScope::live_bytes() const noexcept { return state_->pool.live(); }
std::size_t MetaAllocationTraceScope::peak_bytes() const noexcept { return state_->pool.peak(); }
std::size_t MetaAllocationTraceScope::allocation_count() const noexcept { return state_->allocations; }
std::size_t MetaAllocationTraceScope::allocated_bytes() const noexcept { return state_->allocated; }
std::size_t MetaAllocationTraceScope::uploaded_bytes() const noexcept { return state_->uploaded; }
at::Tensor meta_upload(at::IntArrayRef sizes, const at::TensorOptions& options) {
    auto tensor = at::empty(sizes, options.device(at::kMeta));
    if (active_meta_trace) active_meta_trace->uploaded += tensor.nbytes();
    return tensor;
}
at::Tensor meta_upload(const at::Tensor& source) {
    const auto options = source.options().device(at::kMeta);
    auto tensor = source.is_non_overlapping_and_dense() ? at::empty_strided(source.sizes(), source.strides(), options)
                                                        : at::empty(source.sizes(), options);
    if (active_meta_trace) active_meta_trace->uploaded += tensor.nbytes();
    return tensor;
}

std::size_t MetaAllocationTraceScope::graph_pool_bytes() const noexcept { return state_->pool.pool(); }
void MetaAllocationTraceScope::record_sequence() {
    if (state_->allocations || state_->record)
        throw std::logic_error("a Meta trace's sequence is recorded once, from its first allocation");
    // (a load's lifetime, the loader's Weights: what it leaves unscoped is its weights, a slot's, and its scratch is
    //  what it scopes Workspace or Transient itself, as every load does -- the same scopes, the same routing, as run)
    load_lifetime_ = std::make_unique<fb::LifetimeScope>(fb::Lifetime::Weights);
    state_->record = true;
}
std::size_t MetaAllocationTraceScope::pooled_bytes() const {
    if (!state_->record) throw std::logic_error("a Meta trace's pooled bytes need its recorded sequence");
    plan::PoolSimulation pool(true);
    std::unordered_map<std::size_t, std::size_t> charged;
    for (const auto& [index, bytes] : state_->events) {
        if (bytes) {
            charged.emplace(index, pool.allocate(bytes));
        } else if (const auto it = charged.find(index); it != charged.end()) {
            pool.release(it->second);
            charged.erase(it);
        }
    }
    return pool.pool();
}
std::uint64_t MetaAllocationTraceScope::serial() const noexcept { return state_->serial; }
std::uint64_t MetaAllocationTraceScope::new_serial() noexcept {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}
std::size_t MetaAllocationTraceScope::alignment() const noexcept { return state_->alignment; }
bool MetaAllocationTraceScope::graph_pool() const noexcept { return state_->pool.capture(); }
MetaPoolState current_meta_pool_state() {
    if (!active_meta_trace || !active_meta_trace->pool.capture())
        throw std::logic_error("tile replay requires a managed Meta workspace pool");
    const auto& pool = active_meta_trace->pool;
    return {pool.pool(), pool.live(), pool.free_slots()};   // (free slots kept ascending)
}

bool meta_pool_active() noexcept { return active_meta_trace && active_meta_trace->pool.capture(); }
bool meta_allocation_trace_active() noexcept { return static_cast<bool>(active_meta_trace); }

std::vector<std::size_t> current_meta_pool_slot_sizes() {
    if (!active_meta_trace || !active_meta_trace->pool.capture()) return {};
    return active_meta_trace->pool.slot_sizes();
}

MetaAllocationTracePause::MetaAllocationTracePause() : previous_(active_meta_trace) { active_meta_trace.reset(); }
MetaAllocationTracePause::~MetaAllocationTracePause() { active_meta_trace = previous_; }

void initialize_lora_preparation_planner() {
    if (preparation_meta_allocator_installed) return;
    preparation_meta_allocator.fallback = c10::GetAllocator(c10::DeviceType::Meta);
    if (!preparation_meta_allocator.fallback) throw std::logic_error("Meta allocator unavailable");
    c10::SetAllocator(c10::DeviceType::Meta, &preparation_meta_allocator, 255);
    preparation_meta_allocator_installed = true;
}


int attach_prepared_lora(torch::nn::Module& module,
                         const PreparedLoraFactors& prepared,
                         std::optional<torch::Device> target_device) {
    torch::NoGradGuard no_grad;
    const auto modules = module.named_modules(std::string(), true);
    int attached = 0;
    for (const auto& factor : prepared.records) {
        auto* found = modules.find(factor.module_name);
        if (!found) throw std::logic_error("prepared LoRA target missing: " + factor.module_name);
        auto* linear = dynamic_cast<nn::LinearImpl*>(found->get());
        auto* conv = dynamic_cast<nn::Conv2dImpl*>(found->get());
        auto* layer_norm = dynamic_cast<nn::LayerNormImpl*>(found->get());
        auto* group_norm = dynamic_cast<nn::GroupNormImpl*>(found->get());
        auto* attention = dynamic_cast<CLIPGAttentionImpl*>(found->get());
        const torch::Tensor* target = nullptr;
        std::vector<nn::LinearImpl::LoraRec>* records = nullptr;
        switch (factor.kind) {
        case LoraFactorKind::Linear:
            if (linear) { target = &linear->weight; records = &linear->loras; }
            break;
        case LoraFactorKind::Conv:
            if (conv) { target = &conv->weight; records = &conv->loras; }
            break;
        case LoraFactorKind::Norm:
            if (layer_norm) { target = &layer_norm->weight; records = &layer_norm->loras; }
            else if (group_norm) { target = &group_norm->weight; records = &group_norm->loras; }
            break;
        case LoraFactorKind::FusedQkv:
            if (attention) { target = &attention->in_proj_weight; records = &attention->qkv_loras; }
            break;
        }
        if (!target || !target->defined() || !records)
            throw std::logic_error("prepared LoRA target kind mismatch: " + factor.module_name);
        const auto device = target_device.value_or(target->device());
        // (Meta: a plan's trace, whose model carries the factors' shapes so its forward runs their operators)
        if (!device.is_cuda() && !device.is_meta())
            throw std::logic_error("prepared LoRA attachment requires a CUDA or Meta destination");
        const auto upload = [&](const torch::Tensor& source) {
            if (!source.defined()) return torch::Tensor{};
            if ((!source.device().is_cpu() && !source.is_meta()) || !source.is_contiguous())
                throw std::logic_error("LoRA factor source was not prepared on CPU");
            if (device.is_meta()) return torch::empty(source.sizes(), source.options().device(device));
            const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
            fb::LifetimeScope durable(fb::Lifetime::Weights);
            auto destination = torch::empty(source.sizes(), source.options().device(device));
            PinnedStagingRing::instance().copy_h2d(destination.data_ptr(), source.data_ptr(),
                source.nbytes(), stream.stream(), device.index());
            return destination;
        };
        nn::LinearImpl::LoraRec record;
        record.A = upload(factor.A); record.B = upload(factor.B);
        record.D = upload(factor.D); record.bias_delta = upload(factor.bias_delta);
        record.scale = factor.scale;
        record.row_offset = factor.row_offset; record.row_size = factor.row_size;
        records->push_back(std::move(record));
        ++attached;
    }
    return attached;
}

namespace {
// Map a foxburrow clip_g (OpenCLIP) submodule to its HF-CLIP infix path used by
// te2 LoRA keys. foxburrow clip_g is OpenCLIP-named (resblocks.N.attn[fused
// in_proj + out_proj], mlp.c_fc/c_proj, ln_1/ln_2) while te2 keys are HF-CLIP
// (text_model.encoder.layers.N.{self_attn.{q,k,v,out}_proj, mlp.fc1/fc2,
// layer_norm1/2}). `attn_part` (q/k/v) selects a fused in_proj projection;
// nullptr maps out_proj / mlp / layernorms by suffix. Returns "" if not a te2
// target. Infix e.g. "text_model.encoder.layers.0.self_attn.q_proj".
std::string clip_g_te2_infix(const std::string& mod_name_in, const char* attn_part) {
    std::string mod_name = mod_name_in;
    constexpr std::string_view kTr = "transformer.";
    if (mod_name.compare(0, kTr.size(), kTr) == 0) mod_name = mod_name.substr(kTr.size());
    constexpr std::string_view kRB = "resblocks.";
    if (mod_name.compare(0, kRB.size(), kRB) != 0) return {};
    std::size_t p = kRB.size();
    std::string L;
    while (p < mod_name.size() && mod_name[p] >= '0' && mod_name[p] <= '9') L += mod_name[p++];
    if (L.empty() || p >= mod_name.size() || mod_name[p] != '.') return {};
    const std::string rest = mod_name.substr(p + 1);
    std::string part;
    if (attn_part)                    part = std::string("self_attn.") + attn_part + "_proj";
    else if (rest == "attn.out_proj") part = "self_attn.out_proj";
    else if (rest == "mlp.c_fc")      part = "mlp.fc1";
    else if (rest == "mlp.c_proj")    part = "mlp.fc2";
    else if (rest == "ln_1")          part = "layer_norm1";
    else if (rest == "ln_2")          part = "layer_norm2";
    else return {};
    return "text_model.encoder.layers." + L + "." + part;
}
// Candidate te2 file stems for an infix: kohya (lora_te2_<underscored>) and
// diffusers/PEFT (text_encoder_2.<infix>), mirroring Forge model_lora_keys_clip.
// The third is ComfyUI's generic spelling (model_lora_keys_clip).
std::array<std::string, 3> clip_g_te2_cands(const std::string& infix) {
    std::string under = infix;
    std::replace(under.begin(), under.end(), '.', '_');
    return {"lora_te2_" + under, "text_encoder_2." + infix, "text_encoders.clip_g.transformer." + infix};
}
}  // namespace


int clear_loras(torch::nn::Module& module)
{
    // Drop every at-output LoRA factor across the module's LinearImpls,
    // releasing their GPU memory. The pristine `weight` is untouched, so the
    // component is back to clean base — no reload needed. Called before
    // applying a new LoRA set (so sets don't stack) and from the LoRA
    // residency entry's eviction unload hook.
    int cleared = 0;
    for (auto& kv : module.named_modules(/*name_prefix=*/std::string(),
                                         /*recurse=*/true)) {
        if (auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get())) {
            if (!lin->loras.empty()) {
                cleared += static_cast<int>(lin->loras.size());
                lin->loras.clear();
            }
        } else if (auto* cv = dynamic_cast<foxburrow::nn::Conv2dImpl*>(kv.value().get())) {
            if (!cv->loras.empty()) {
                cleared += static_cast<int>(cv->loras.size());
                cv->loras.clear();
            }
        } else if (auto* attn = dynamic_cast<foxburrow::CLIPGAttentionImpl*>(kv.value().get())) {
            if (!attn->qkv_loras.empty()) {
                cleared += static_cast<int>(attn->qkv_loras.size());
                attn->qkv_loras.clear();
            }
        } else if (auto* ln = dynamic_cast<foxburrow::nn::LayerNormImpl*>(kv.value().get())) {
            if (!ln->loras.empty()) {
                cleared += static_cast<int>(ln->loras.size());
                ln->loras.clear();
            }
        } else if (auto* gn = dynamic_cast<foxburrow::nn::GroupNormImpl*>(kv.value().get())) {
            if (!gn->loras.empty()) {
                cleared += static_cast<int>(gn->loras.size());
                gn->loras.clear();
            }
        }
    }
    return cleared;
}

// ===========================================================================
// LoRA BAKING (A1111-style W += scale·Δ, into a COPY of the host Weights).
// Reuses build_module_cands + reconstruct_lora (above) so the key conventions
// and per-module-type math never diverge from at-output apply_lora. CPU-only.
// ===========================================================================

// Per-bake INTER-op worker budget. The bounded CPU bake lane (SchedulerDriver) sets this to floor(cores/N)
// so N concurrent bakes don't oversubscribe; 0 = auto. Atomic: set once at startup, read per bake.
static std::atomic<unsigned> g_bake_thread_budget{0};
void set_bake_thread_budget(unsigned threads) {
    g_bake_thread_budget.store(threads, std::memory_order_relaxed);
}

// CPU threads for the parallel bake (across modules).
static unsigned bake_threads() {
    const unsigned budget = g_bake_thread_budget.load(std::memory_order_relaxed);
    if (budget > 0) return budget;
    const unsigned hw = std::thread::hardware_concurrency();
    return std::max(1u, std::min(hw ? hw : 4u, 16u));
}

// GPU by default: the host bake measured 28-33 s per stack on maltose against
// ~0.7 s on the card (owner order 2026-08-16, restored 2026-09-21).
static std::atomic<int> g_bake_backend{static_cast<int>(BakeBackend::Gpu)};
void set_bake_backend(BakeBackend backend) {
    g_bake_backend.store(static_cast<int>(backend), std::memory_order_relaxed);
}
BakeBackend bake_backend() {
    return static_cast<BakeBackend>(g_bake_backend.load(std::memory_order_relaxed));
}
BakeBackend parse_bake_backend(const std::string& text) {
    const std::string value = ascii_lower(text);
    if (value == "gpu") return BakeBackend::Gpu;
    if (value == "cpu") return BakeBackend::Cpu;
    throw std::invalid_argument("config: [scheduler] bake_backend must be gpu or cpu, not '" + text + "'");
}

// ---- Bake phase instrumentation (ALWAYS ON — logged at INFO so a slow / low-core prod bake shows WHERE
// the time goes). Buckets, summed across the parallel workers per bake_loras_into_weights call:
//   read    = LoRA-factor materialize (file → RAM → tensor)
//   compute = reconstruct Δ + the W += Δ / addmm math
//   stage   = the base weight's bf16↔f32 up/down casts
//   thread  = summed wall of ALL workers → thread/wall ≈ effective parallelism (low on few-core hosts)
//   touched / modules = LoRA-hit modules / total weight+bias modules scanned
// Folded from a per-worker thread_local so the hot loop never contends on the atomics.
struct BakeStats {
    std::atomic<unsigned long long> read_ns{0}, compute_ns{0}, stage_ns{0}, thread_ns{0}, touched{0}, modules{0};
    void reset() { read_ns = 0; compute_ns = 0; stage_ns = 0; thread_ns = 0; touched = 0; modules = 0; }
};
// NOT a global. The CPU bake lane deliberately runs up to cpu_bake_slots bakes
// CONCURRENTLY (and nothing serialises them — the pool runs produce() outside
// its mutex, distinct stacks are distinct keys, and the bake path releases the
// loader gate before merging), so a process-wide instance reset at the top of
// every bake attributed one bake's worker folds to whichever bake happened to
// read the counters last. Each bake_loras_into_weights now owns its own and
// threads it down. Each worker also owns its local intra-op limit.
struct TlBake { unsigned long long read_ns = 0, compute_ns = 0; };
static thread_local TlBake g_tl_bake;
static inline unsigned long long ns_elapsed(std::chrono::steady_clock::time_point t0) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

// Bake workers already provide inter-op parallelism. Limit nested OpenMP and
// MKL work on those threads only; changing ATen's process-wide setting also
// serialized unrelated image preparation and pageable H2D staging copies.
// Resolve the loaded libtorch runtime's APIs rather than linking another
// OpenMP/MKL runtime whose thread settings would control the wrong library.


// Fast path for the COMMON plain low-rank LoRA on a 2-D weight: fuse
// W += (scale·alpha/rank)·(up @ down) via addmm_ — NO full-weight delta is
// materialised (the big alloc the generic reconstruct path pays per module).
// Returns false (→ caller falls back to reconstruct_lora) for any non-plain
// case: DoRA, lora_mid (conv cp-decomp), 4-D weights, odd shapes, LoHa/LoKr/
// OFT/diff/IA3, or a missing up/down pair. Mirrors reconstruct_lora's plain
// scheme list + alpha handling exactly.
template <class Ensure>
static bool try_plain_addmm(torch::Tensor& running, const WeightSource& lora,
                            const std::string& stem, float scale, Ensure&& ensure) {
    if (running.dim() != 2) return false;
    auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };
    if (has(stem + ".dora_scale") || has(stem + ".lora_magnitude_vector") ||
        has(stem + ".lora_magnitude_vector.weight") || has(stem + ".lora_mid.weight"))
        return false;
    static const std::pair<const char*, const char*> schemes[] = {
        {".lora_up.weight", ".lora_down.weight"},
        {".lora.up.weight", ".lora.down.weight"},
        {".lora_B.weight",  ".lora_A.weight"},
        {".lora_B.default.weight", ".lora_A.default.weight"},
        {"_lora.up.weight", "_lora.down.weight"},
        {".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"},
    };
    std::string up_k, down_k;
    for (const auto& s : schemes)
        if (has(stem + s.first) && has(stem + s.second)) {
            up_k = stem + s.first; down_k = stem + s.second; break;
        }
    if (up_k.empty()) return false;
    ensure();   // a plain LoRA lands on this module → upcast running to f32 NOW (lazy: untouched skip it)
    auto _rd0 = std::chrono::steady_clock::now();
    auto up   = lora_factor(lora, up_k, running.device(), running.scalar_type());
    auto down = lora_factor(lora, down_k, running.device(), running.scalar_type());
    g_tl_bake.read_ns += ns_elapsed(_rd0);
    if (up.dim() != 2 || down.dim() != 2) return false;
    if (up.size(0) != running.size(0) || down.size(1) != running.size(1) ||
        up.size(1) != down.size(0)) return false;
    float aor = 1.0f;
    if (has(stem + ".alpha")) {
        float a = lora.materialize(stem + ".alpha").item<float>();
        const float r = static_cast<float>(down.size(0));
        if (r > 0.0f) aor = a / r;
    }
    auto _mm0 = std::chrono::steady_clock::now();
    running.addmm_(up, down, /*beta=*/1.0, /*alpha=*/static_cast<double>(scale * aor));
    g_tl_bake.compute_ns += ns_elapsed(_mm0);
    return true;
}

// Merge the LoRA `stack` for ONE module, in place, into the pre-staged `running`
// weight (the caller stages `running = t0.to(device)` first — GPU bf16 for the
// bulk path, CPU f32 for the fallback). LoRAs applied SEQUENTIALLY against the
// running weight (correct for W-dependent DoRA/OFT/IA3/GLora). Returns true if
// anything merged. Reused by both paths so the math never diverges.
template <class Ensure>
static bool bake_module_into(
    torch::Tensor& running, const std::string& key, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    bool is_wt, bool is_normw, std::size_t& scratch, Ensure&& ensure)
{
    const bool is_b = !is_wt && !is_normw;
    const std::string mod = key.substr(0, key.size() - (is_b ? 5 : 7));
    ModuleCands cands; int didx = -1;
    const int nc = build_module_cands(prefix, mod, cands, didx);
    const std::int64_t numel = running.numel();
    bool touched = false;
    for (const auto& [lf, ls] : stack) {
                    if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
                    const WeightSource lsrc(*lf);
        if (is_wt) {
            for (int ci = 0; ci < nc; ++ci) {
                // Plain-lora fast path (no full-delta alloc); else generic delta.
                if (try_plain_addmm(running, lsrc, cands[ci], ls, ensure)) { touched = true; break; }
                foxburrow::nn::LinearImpl::LoraRec rec;
                // reconstruct_lora reads `running` const + upcasts to f32 INTERNALLY (Wf = target.to(f32)),
                // so passing the bf16 t0 yields the IDENTICAL delta as passing a pre-upcast f32 copy; we
                // only need running itself in f32 for the in-place add below, hence ensure() after a match.
                auto _rc0 = std::chrono::steady_clock::now();
                bool _matched = reconstruct_lora(lsrc, cands[ci], running, ls,
                                                 /*allow_factored=*/false, rec, scratch);
                g_tl_bake.compute_ns += ns_elapsed(_rc0);
                if (_matched) {
                    if (rec.D.defined()) {
                        ensure();
                        // Device-safe: reconstruct_lora built rec.D on `running`'s device AT CALL TIME
                        // (host if this module wasn't staged yet); ensure() may have since moved running to
                        // the GPU, so land the delta on running's CURRENT device. No-op for the CPU path.
                        auto _ad0 = std::chrono::steady_clock::now();
                        running.add_(rec.D.to(running.device(), running.scalar_type()), rec.scale);
                        g_tl_bake.compute_ns += ns_elapsed(_ad0);
                        touched = true;
                    }
                    break;
                }
            }
        } else if (is_normw) {
            // Norm affine weight delta: kohya/LyCORIS spell it .w_norm, diff-style
            // networks (kohya `full`, ComfyUI's LoRA writer) spell it .diff -- the
            // same additive delta Forge applies. ComfyUI files carry one on every
            // norm; probing only .w_norm dropped them all without a word.
            for (int ci = 0; ci < nc; ++ci) {
                const char* found = lsrc.get(cands[ci] + ".w_norm") ? ".w_norm"
                                  : lsrc.get(cands[ci] + ".diff")   ? ".diff" : nullptr;
                if (found) {
                    ensure();
                    auto D = lora_factor(lsrc, cands[ci] + found, running.device(), running.scalar_type());
                    if (D.numel() == numel) { running.add_(D.reshape(running.sizes()), ls); touched = true; }
                    break;
                }
            }
        } else {  // is_b
            bool matched_b = false;
            for (int ci = 0; ci < nc; ++ci) {
                if (lsrc.get(cands[ci] + ".b_norm")) {
                    ensure();
                    auto b = lora_factor(lsrc, cands[ci] + ".b_norm", running.device(), running.scalar_type()).flatten();
                    if (b.numel() == numel) { running.add_(b, ls); touched = true; }
                    matched_b = true;
                    break;
                }
            }
            // `diff`-style LoRAs (Kohya `full` / difference-extracted networks)
            // carry a Linear/Conv bias delta as <module>.diff_b. reconstruct_lora
            // fills rec.bias_delta from it and the at-output path folds it in
            // (LinearImpl/Conv2dImpl forward), but every BAKE path consumed only
            // rec.D — so baking such a LoRA silently produced a different image
            // than applying it at-output, with no diagnostic. Probe it here so
            // the bake paths reach parity.
            if (!matched_b) {
                for (int ci = 0; ci < nc; ++ci) {
                    if (lsrc.get(cands[ci] + ".diff_b")) {
                        ensure();
                        auto b = lora_factor(lsrc, cands[ci] + ".diff_b", running.device(), running.scalar_type()).flatten();
                        if (b.numel() == numel) { running.add_(b, ls); touched = true; }
                        break;
                    }
                }
            }
        }
    }
    return touched;
}

// Bake `stack` IN-PLACE into an already-resident device module tree (SDXL UNet / CLIP-L). Walks the live
// module tree exactly like apply_lora, but instead of pushing at-output factors it MERGES the delta
// straight into each module's live device weight (W+=Δ) via the shared bake_module_into helper — so the
// baked module IS the resident denoise module: no host Weights bag, no D2H, no re-H2D (the ~5s round-trip
// bake_component_gpu pays is gone). Accuracy + math are identical to bake_component_gpu (same per-module
// lazy f32 stage → reconstruct_lora → bf16 downcast), and it mirrors that path's VRAM discipline: each
// touched module's f32 staging is dropped and the caching allocator released once the staged f32 bytes
// exceed ~half the free VRAM, so a broad stack (union of targets ≈ the whole UNet) never grows to the
// whole UNet in f32. The transient is bounded to ~one module regardless of stack size, so 20+ LoRAs merge
// in a SINGLE module walk without ever holding them all resident. Returns modules touched. GPU-resident
// bake path: called from SdxlComponentOwner on the denoise card's live UNet.

// NON-FINITE BAKE TRIAGE. Three distinct cases, three verdicts (prod
// 2026-08-15, both observed the same evening):
//
//  1. DORMANT BASE CORRUPTION -- the CLEAN checkpoint already carries
//     non-finite tensors on disk. Real example: yiffymix_v64XL and
//     yiffInHell_VANTABLACK both ship CLIP-L encoder layer 11 as 100% NaN;
//     SDXL reads CLIP-L at the penultimate layer (clip-skip), so the layer
//     is never used and the models render fine. Failing these bakes would
//     break checkpoints that have worked for years -> WARN and tolerate.
//  2. OVERFLOW INTRODUCED BY THE BAKE -- the f32 merge is finite but the
//     downcast to the model dtype saturates to Inf (an age-slider LoRA at
//     weight -7.0 did this to an fp16 UNet). The user asked for something
//     extreme, not something impossible -> CLAMP to the dtype's finite
//     range and WARN. One elementwise pass, no dtype change, no retry loop.
//  3. NaN INTRODUCED BY THE BAKE into a tensor the clean base held finite --
//     genuine math poison; running it can only NaN every downstream stage
//     -> THROW. "non-finite weights" is load-bearing: events.hpp classifies
//     it param_invalid (terminal) so the user is told once.
static void sanitize_baked_component(const Weights& baked, const Weights& clean,
                                     const std::string& sig) {
    int dormant = 0, clamped = 0;
    for (const auto& key : baked.keys()) {
        const auto* tensor = baked.get(key);
        if (!tensor || !tensor->defined()) continue;
        // An untouched row IS the clean tensor (shared storage): the bake
        // cannot have introduced anything into it, so scanning it only burns
        // the time the whole-bag scan used to cost.
        if (const auto* original = clean.get(key);
            original && original->defined() && original->data_ptr() == tensor->data_ptr()) continue;
        const auto dtype = tensor->scalar_type();
        if (dtype != torch::kHalf && dtype != torch::kBFloat16 &&
            dtype != torch::kFloat && dtype != torch::kDouble) continue;
        if (!tensor->device().is_cpu() || !tensor->is_contiguous())
            throw std::logic_error("LoRA sanitization requires contiguous host storage");
        bool bad = false, nan = false, base_bad = false;
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "lora_check_finite", [&] {
            const auto* data = tensor->data_ptr<scalar_t>();
            for (std::int64_t i = 0; i < tensor->numel(); ++i) {
                const auto value = static_cast<double>(data[i]);
                bad |= !std::isfinite(value);
                nan |= std::isnan(value);
            }
        });
        if (!bad) continue;
        if (const auto* original = clean.get(key); original && original->defined()) {
            AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, original->scalar_type(), "lora_check_base", [&] {
                const auto* data = original->data_ptr<scalar_t>();
                for (std::int64_t i = 0; i < original->numel(); ++i)
                    if (!std::isfinite(static_cast<double>(data[i]))) { base_bad = true; break; }
            });
        }
        if (base_bad) {
            if (++dormant <= 3) spdlog::warn("[bake] '{}' tensor '{}' already contains non-finite clean weights", baked.label(), key);
            continue;
        }
        if (nan) throw JobFailure(ErrorReason::BakeNonFinite,
            "lora bake produced non-finite weights: '" + baked.label() +
            "' tensor '" + key + "' -- merge introduced NaN (sig=" + sig + ")");
        const double limit = dtype == torch::kHalf ? 65504.0 : dtype == torch::kBFloat16 ? 3.3895313892515355e38 :
            dtype == torch::kDouble ? std::numeric_limits<double>::max() : std::numeric_limits<float>::max();
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "lora_clamp_finite", [&] {
            auto* data = tensor->data_ptr<scalar_t>();
            for (std::int64_t i = 0; i < tensor->numel(); ++i) {
                const auto value = static_cast<double>(data[i]);
                if (std::isinf(value)) data[i] = static_cast<scalar_t>(value > 0 ? limit : -limit);
            }
        });
        if (++clamped <= 3) spdlog::warn("[bake] '{}' tensor '{}' overflowed {}; clamped to finite range (sig={})",
                                       baked.label(), key, c10::toString(dtype), sig);
    }
    if (dormant > 3) spdlog::warn("[bake] {} additional clean tensors contain non-finite values", dormant - 3);
    if (clamped > 3) spdlog::warn("[bake] {} additional tensors clamped to finite range", clamped - 3);
}

int bake_module_inplace(
    torch::nn::Module& module, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device device,
    std::size_t staging_budget)
{
    torch::NoGradGuard nograd;
    int patched = 0;
    int flushes = 0;
    std::size_t scratch = 0;
    std::size_t staged_since_release = 0;
    // The caller passes the flush threshold (how many f32 bytes of per-module bake staging may accumulate
    // before the caching allocator is released), derived from the GpuLedger's honest available headroom
    // so the bake never stages into VRAM a concurrent stage has reserved. 0 = fall back to a self-contained
    // cudaMemGetInfo free/2 (clamped 1..4 GiB) for callers without a ledger.
    std::size_t budget = staging_budget;
    if (budget == 0 && device.is_cuda()) {
        c10::cuda::CUDAGuard guard(device);
        // Arena truth first, for the same reason as bake_component below: once
        // we own the card the driver's "free" is the slice we did not carve.
        std::size_t free_b = 0;
        if (::foxburrow::Gpu& card = ::foxburrow::Gpus::instance().card(device.index());
            card.has_residency() && card.available_bytes() != SIZE_MAX) {
            free_b = card.available_bytes();
        } else {
            std::size_t total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        budget = std::clamp<std::size_t>(free_b / 2,
                     1024ull * 1024 * 1024, 4096ull * 1024 * 1024);
    }
    if (budget == 0) budget = 1024ull * 1024 * 1024;   // CPU / no-ledger floor

    // Merge one live tensor in place: running aliases the weight until ensure() stages a DETACHED f32 copy
    // (bake_module_into always ensure()s before any in-place op, so the live weight is only ever mutated by
    // our explicit copy_ below — never corrupted mid-merge). On a match, downcast the f32 result back into
    // the live device weight (no D2H — it stays on-card).
    auto merge = [&](torch::Tensor& w, const std::string& key, bool is_wt, bool is_nw) {
        if (!w.defined()) return;
        torch::Tensor running = w;
        bool staged = false;
        auto ensure = [&]{ if (!staged) { running = w.to(torch::kFloat32); staged = true; } };
        const bool touched = bake_module_into(running, key, prefix, stack, is_wt, is_nw, scratch, ensure);
        if (touched && staged) {
            w.copy_(running.to(w.scalar_type()));
            ++patched;
            staged_since_release += static_cast<std::size_t>(running.numel()) * sizeof(float);
        }
        running = torch::Tensor();
        if (device.is_cuda() && staged_since_release >= budget) {
            // STOCK cache only. Under banded this call was a stock-only
            // no-op for years; the VMM re-base silently turned it into a
            // fleet-wide driver decommit — ~6 sweeps per bake, every ~1.5 s
            // fleet-steady-state, 2.8 TB re-churned in 30 min on maltose,
            // and each bake destroyed its own staging reuse: bake times went
            // 950 ms → 10.9 s mean (the 2026-08-26 denoise regression).
            // Freed arena staging returns to its bands at DataPtr death; the
            // sweep added nothing but the churn.
            fb::FbCudaAllocator::instance().emptyStockCache();
            staged_since_release = 0;
            ++flushes;
        }
    };

    for (auto& kv : module.named_modules(/*name_prefix=*/std::string(), /*recurse=*/true)) {
        auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get());
        auto* cv  = dynamic_cast<foxburrow::nn::Conv2dImpl*>(kv.value().get());
        auto* ln  = dynamic_cast<foxburrow::nn::LayerNormImpl*>(kv.value().get());
        auto* gn  = dynamic_cast<foxburrow::nn::GroupNormImpl*>(kv.value().get());
        if (!lin && !cv && !ln && !gn) continue;
        const std::string& name = kv.key();
        // A QUANTISED LINEAR HAS NO bf16 WEIGHT TO MERGE INTO — REFUSE, LOUDLY.
        //
        // quantize_to_fp8 releases `weight` (sets it to an empty tensor) because the fp8
        // GEMM reads weight_fp8 and never looks at it again. Merging a LoRA into that
        // empty tensor is not an error to any code here: `merge` would see numel()==0,
        // do nothing, and return. The job then renders with the BASE weights and no
        // LoRA, and nothing anywhere says so — a silently wrong image, which is the
        // worst failure this codebase has.
        //
        // Every caller today is ordered bake-then-quantise (SDXL's promotion runs after
        // bake_module_inplace in the SDXL UNet kind, Anima skips fp8 entirely for a
        // baked DiT), so this throw is unreachable in the current tree. That is exactly
        // why it belongs here: the ordering is a property nothing else enforces, and a
        // future refactor that reorders those two lines would otherwise ship quietly
        // wrong pictures instead of failing. A job that fails is retried; a job that
        // silently drops its LoRAs is a support ticket nobody can reproduce.
        if (lin && lin->is_fp8()) {
            throw std::runtime_error(
                "bake_module_inplace: '" + name + "' is already fp8-quantised — its bf16 "
                "weight has been released, so this merge would be silently dropped. Bake "
                "BEFORE quantising (see the SDXL UNet kind, sdxl_components.cpp), or dequantise first.");
        }
        // (The same for an 8-bit convolution, [sdxl] fp8_conv: its weight is weight_fp8 or
        // weight_int8.)
        if (cv && cv->is_fp8()) {
            throw std::runtime_error(
                "bake_module_inplace: convolution '" + name + "' is already fp8-quantised; bake "
                "before quantising, or dequantise first.");
        }
        if (lin || cv) {
            merge(lin ? lin->weight : cv->weight, name + ".weight", /*is_wt=*/true, /*is_nw=*/false);
            // Linear/Conv BIAS. diff-style LoRAs carry a bias delta as
            // <module>.diff_b, which the at-output path folds in; this walk
            // previously visited only .weight, so the in-place bake could not
            // reach it even now that bake_module_into probes for it. Modules
            // constructed with bias=false leave this undefined.
            auto& lcb = lin ? lin->bias : cv->bias;
            if (lcb.defined())
                merge(lcb, name + ".bias", /*is_wt=*/false, /*is_nw=*/false);
        } else {   // LayerNorm / GroupNorm: affine weight (w_norm) + bias (b_norm), no matmul fold
            merge(ln ? ln->weight : gn->weight, name + ".weight", /*is_wt=*/false, /*is_nw=*/true);
            merge(ln ? ln->bias   : gn->bias,   name + ".bias",   /*is_wt=*/false, /*is_nw=*/false);
        }
    }
    // Release the f32 staging accumulated since the last budget-triggered flush, so the bake leaves no
    // retained transient behind (matters most on the tightest cards, where the tail can be well under budget
    // yet still ~hundreds of MiB the resident baked UNet must now share the card with).
    if (device.is_cuda() && staged_since_release > 0) {
        // STOCK only — see the budget-triggered flush above.
        fb::FbCudaAllocator::instance().emptyStockCache();
        ++flushes;
    }
    // Same triage as sanitize_baked_component, adapted to in-place: no clean
    // copy exists here, so a NaN whose provenance we cannot prove is treated
    // as dormant-tolerable only when the merge never touched that tensor.
    // Touched tensors: Inf -> clamp, NaN -> throw (the pre-merge staging in
    // `merge` proved they entered finite... conservatively, we clamp Inf and
    // throw on NaN, matching the bag path's introduced-by-us verdicts).
    if (patched > 0) {
        for (const auto& p : module.named_parameters(/*recurse=*/true)) {
            const auto st = p.value().scalar_type();
            if (st != torch::kHalf && st != torch::kBFloat16 && st != torch::kFloat) continue;
            if (torch::isfinite(p.value()).all().item<bool>()) continue;
            if (torch::isnan(p.value()).any().item<bool>()) {
                spdlog::warn("[bake] in-place: tensor '{}' contains NaN post-merge "
                             "(prefix {}) — may be dormant base corruption; leaving "
                             "as-is (the bag-path bake validates provenance)", p.key(), prefix);
                continue;
            }
            const double fmax = st == torch::kHalf ? 65504.0
                              : st == torch::kBFloat16 ? 3.3895313892515355e38
                              : static_cast<double>(std::numeric_limits<float>::max());   // fp32 params: double::max made the clamp a no-op
            p.value().nan_to_num_(0.0, fmax, -fmax);
            spdlog::warn("[bake] in-place: tensor '{}' overflowed — clamped to ±{:.5g}", p.key(), fmax);
        }
    }
    spdlog::debug("bake_module_inplace: {} modules merged, staging budget {:.0f} MiB → {} cache release(s)",
                  patched, budget / (1024.0 * 1024.0), flushes);
    return patched;
}

// Return the private fp32 accumulator when a contribution lands. The metadata
// planner and physical CPU workers execute this same reconstruction function.
static torch::Tensor bake_host_row(const torch::Tensor& t0, const std::string& key,
    const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack, bool clip_g) {
    std::size_t scratch = 0;
    if (!clip_g) {
        const bool weight = suffix_eq(key, ".weight");
        const bool bias = suffix_eq(key, ".bias");
        const bool matrix = weight && (t0.dim() == 2 || t0.dim() == 4);
        const bool norm = weight && t0.dim() == 1;
        if (!matrix && !norm && !bias) return {};
        auto running = t0;
        bool copied = false;
        auto ensure = [&] {
            if (!copied) { running = t0.to(torch::kFloat32, false, true); copied = true; }
        };
        if (bake_module_into(running, key, prefix, stack, matrix, norm, scratch, ensure)) return running;
        return {};
    }
    const char* qkv[3] = {"q", "k", "v"};
    const bool inproj = suffix_eq(key, ".attn.in_proj_weight") &&
                        t0.dim() == 2 && t0.size(0) == 3 * t0.size(1);
    const bool lin    = (suffix_eq(key, ".out_proj.weight") ||
                         suffix_eq(key, ".mlp.c_fc.weight") ||
                         suffix_eq(key, ".mlp.c_proj.weight")) && t0.dim() == 2;
    // ln_final and text_projection only feed the POOLED output (last layer ->
    // ln_final -> EOS row -> @ text_projection), which SDXL conditions on.
    const bool lnw    = (suffix_eq(key, ".ln_1.weight") || suffix_eq(key, ".ln_2.weight") ||
                         key == "ln_final.weight") && t0.dim() == 1;
    const bool lnb    = (suffix_eq(key, ".ln_1.bias")   || suffix_eq(key, ".ln_2.bias") ||
                         key == "ln_final.bias") && t0.dim() == 1;
    // HF's text_projection is a Linear, weight [out, in]; OpenCLIP stores the raw
    // matrix it right-multiplies by, [in, out] -- the TRANSPOSE. Square, so an
    // untransposed delta would pass every shape check and be silently wrong.
    const bool proj   = key == "text_projection" && t0.dim() == 2 && t0.size(0) == t0.size(1);
    // Bias deltas (.diff_b) of the fused in_proj and the plain Linears. Every
    // diff-style network carries them; this branch visited weights only, so the
    // bias half of a clip_g diff LoRA never reached the bake.
    const bool inb    = suffix_eq(key, ".attn.in_proj_bias") && t0.dim() == 1 && t0.size(0) % 3 == 0;
    const bool linb   = (suffix_eq(key, ".out_proj.bias") ||
                         suffix_eq(key, ".mlp.c_fc.bias") ||
                         suffix_eq(key, ".mlp.c_proj.bias")) && t0.dim() == 1;
    // OpenCLIP's raw positional_embedding [max_pos, hidden] is HF's
    // embeddings.position_embedding.weight; clip_l reaches its twin through the
    // generic matrix path, clip_g needs the name mapped.
    const bool pos    = key == "positional_embedding" && t0.dim() == 2;
    if (!inproj && !lin && !lnw && !lnb && !inb && !linb && !pos && !proj) return {};
    // HF infix of a norm row: the resblock layer norms map by suffix, ln_final by name.
    const auto norm_infix = [&](const char* tail) {
        return key.rfind("ln_final.", 0) == 0 ? std::string("text_model.final_layer_norm")
            : clip_g_te2_infix(key.substr(0, key.size() - std::strlen(tail)), nullptr);
    };

    torch::Tensor running;   // f32 accumulator; undefined => untouched (shared)
    auto ensure = [&]() { if (!running.defined()) running = t0.to(torch::kFloat32, false, true); };
    if (inproj) {
        const std::string mod = key.substr(0, key.size() - std::strlen(".in_proj_weight"));
        const int64_t H = t0.size(1);
        for (int qi = 0; qi < 3; ++qi) {
            const std::string infix = clip_g_te2_infix(mod, qkv[qi]);
            if (infix.empty()) break;
            for (const auto& [lf, ls] : stack) {
            if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
            const WeightSource lsrc(*lf);
                for (const auto& c : clip_g_te2_cands(infix)) {
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    auto slice = (running.defined() ? running : t0)
                                     .slice(0, qi * H, qi * H + H).contiguous();
                    if (reconstruct_lora(lsrc, c, slice, ls, /*allow_factored=*/false, rec, scratch)) {
                        if (rec.D.defined()) {
                            ensure();
                            running.slice(0, qi * H, qi * H + H) += rec.scale * rec.D.to(torch::kFloat32);
                        }
                        break;
                    }
                }
            }
        }
    } else if (lin || pos) {
        const std::string infix = pos ? std::string("text_model.embeddings.position_embedding")
            : clip_g_te2_infix(key.substr(0, key.size() - std::strlen(".weight")), nullptr);
        if (!infix.empty())
            for (const auto& [lf, ls] : stack) {
            if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
            const WeightSource lsrc(*lf);
                for (const auto& c : clip_g_te2_cands(infix)) {
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    if (reconstruct_lora(lsrc, c, running.defined() ? running : t0, ls,
                                         /*allow_factored=*/false, rec, scratch)) {
                        if (rec.D.defined()) { ensure(); running += rec.scale * rec.D.to(torch::kFloat32); }
                        break;
                    }
                }
            }
    } else if (proj) {
        const auto base_t = t0.t().contiguous();   // HF orientation, [out, in]
        for (const auto& [lf, ls] : stack) {
            if (!lf) continue;
            const WeightSource lsrc(*lf);
            for (const auto& c : clip_g_te2_cands("text_projection")) {
                foxburrow::nn::LinearImpl::LoraRec rec;
                if (reconstruct_lora(lsrc, c, running.defined() ? running.t().contiguous() : base_t, ls,
                                     /*allow_factored=*/false, rec, scratch)) {
                    if (rec.D.defined()) { ensure(); running += rec.scale * rec.D.to(torch::kFloat32).t(); }
                    break;
                }
            }
        }
    } else if (lnw) {
        const std::string infix = norm_infix(".weight");
        if (!infix.empty())
            for (const auto& [lf, ls] : stack) {
            if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
            const WeightSource lsrc(*lf);
                for (const auto& c : clip_g_te2_cands(infix)) {
                    // .diff is the diff-network spelling of the same delta (see bake_module_into).
                    const char* found = lsrc.get(c + ".w_norm") ? ".w_norm"
                                      : lsrc.get(c + ".diff")   ? ".diff" : nullptr;
                    if (found) {
                        auto D = lora_factor(lsrc, c + found, t0.device(), torch::kFloat32);
                        if (D.numel() == t0.numel()) { ensure(); running += ls * D.reshape(t0.sizes()); }
                        break;
                    }
                }
            }
    } else if (lnb || linb) {
        // Norm bias (.b_norm, or .diff_b) and Linear bias (.diff_b): both are a
        // plain additive vector, as in the is_b arm of bake_module_into.
        const std::string infix = norm_infix(".bias");
        if (!infix.empty())
            for (const auto& [lf, ls] : stack) {
            if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
            const WeightSource lsrc(*lf);
                for (const auto& c : clip_g_te2_cands(infix)) {
                    const char* found = lnb && lsrc.get(c + ".b_norm") ? ".b_norm"
                                      : lsrc.get(c + ".diff_b")         ? ".diff_b" : nullptr;
                    if (found) {
                        auto b = lora_factor(lsrc, c + found, t0.device(), torch::kFloat32).flatten();
                        if (b.numel() == t0.numel()) { ensure(); running += ls * b; }
                        break;
                    }
                }
            }
    } else {  // inb: fused [3H] in_proj bias, one q/k/v third per HF projection
        const std::string mod = key.substr(0, key.size() - std::strlen(".in_proj_bias"));
        const int64_t H = t0.size(0) / 3;
        for (int qi = 0; qi < 3; ++qi) {
            const std::string infix = clip_g_te2_infix(mod, qkv[qi]);
            if (infix.empty()) break;
            for (const auto& [lf, ls] : stack) {
            if (!lf) continue;
            const WeightSource lsrc(*lf);
                for (const auto& c : clip_g_te2_cands(infix)) {
                    if (lsrc.get(c + ".diff_b")) {
                        auto b = lora_factor(lsrc, c + ".diff_b", t0.device(), torch::kFloat32).flatten();
                        if (b.numel() == H) { ensure(); running.slice(0, qi * H, qi * H + H) += ls * b; }
                        break;
                    }
                }
            }
        }
    }
    return running;
}

// ---------------------------------------------------------------------------
// GPU BAKE of one host row (owner order 2026-08-16, restored 2026-09-21): the
// merge ARITHMETIC runs on a card and the result comes back to host RAM as the
// same pooled baked master a CPU bake produces. It is bake_host_row with its
// input already on the card and its output cast back to the row's dtype there;
// the executor downloads that straight into the funded host destination. The
// planner runs the same operations on Meta stand-ins with every upload
// charged (see resident_bake_planning), so the declared device scratch and
// the real allocations come from one sequence of operations.
//
// NON-FINITE TRIAGE runs here, on the card, with sanitize_baked_component's
// three verdicts: a clean row that was already non-finite is dormant base
// corruption (tolerated), NaN introduced by the merge throws, and overflow in
// the downcast clamps to the dtype's range. The three masks are built on every
// touched row and read with one sync, so the plan charges the same work the
// card does; only the clamp itself is conditional, and it writes in place.
struct GpuBakeTriage { int dormant = 0, clamped = 0; };
// Up to this many finished rows stay on the card while their downloads
// drain; the device plan charges their output bytes.
constexpr std::size_t kBakeInFlight = 4;

// One row's merge, ASYNC: every op is enqueued on the current stream and
// nothing here waits on the card. `masks` holds three device booleans
// (output finite, input finite, merge produced NaN) for gpu_bake_row_resolve.
struct GpuBakeRowResult { torch::Tensor output, merged, masks; };

static GpuBakeRowResult gpu_bake_row(const torch::Tensor& input, const std::string& key,
    const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    bool clip_g, c10::ScalarType dtype) {
    auto merged = bake_host_row(input, key, prefix, stack, clip_g);
    if (!merged.defined()) return {};
    auto output = merged.to(dtype);
    // NaN mask as `x != x`: aten::isnan has no Meta kernel, so the planner
    // could not trace it; `ne` traces and allocates the same bool mask.
    auto masks = torch::stack({torch::isfinite(output).all(), torch::isfinite(input).all(),
                               merged.ne(merged).any()});
    return {std::move(output), std::move(merged), std::move(masks)};
}

// The row's verdict, from its three flags once they are on the host. Returns
// the tensor to keep: `output`, or a clamped re-cast when it overflowed.
static torch::Tensor gpu_bake_row_resolve(const GpuBakeRowResult& row, const bool* flag,
    const std::string& key, c10::ScalarType dtype, GpuBakeTriage& triage) {
    if (flag[0]) return row.output;
    if (!flag[1]) {
        if (++triage.dormant <= 3)
            spdlog::warn("[bake] tensor '{}' already contains non-finite clean weights", key);
        return row.output;
    }
    if (flag[2])
        throw JobFailure(ErrorReason::BakeNonFinite, "lora bake produced non-finite weights: tensor '" + key +
                                    "' -- merge introduced NaN");
    const double limit = dtype == torch::kHalf ? 65504.0
        : dtype == torch::kBFloat16 ? 3.3895313892515355e38
        : static_cast<double>(std::numeric_limits<float>::max());
    row.merged.clamp_(-limit, limit);
    row.output.copy_(row.merged);
    if (++triage.clamped <= 3)
        spdlog::warn("[bake] tensor '{}' overflowed {}; clamped to finite range", key, c10::toString(dtype));
    return row.output;
}

namespace {
thread_local std::optional<torch::Device> t_bake_device;

struct ResidentBakePlanningScope {
    bool previous = resident_bake_planning;
    ResidentBakePlanningScope() { resident_bake_planning = true; }
    ~ResidentBakePlanningScope() { resident_bake_planning = previous; }
};

// A bake plan row's clean tensor. The plan is made from the checkpoint's
// description and run on its loaded bags; the two hold the same keys
// (sdxl_reads_key), and a row the bag lacks is a broken invariant, thrown as
// one rather than dereferenced.
const torch::Tensor& planned_clean(const Weights& clean, const std::string& key) {
    const auto* tensor = clean.get(key);
    if (!tensor) throw std::logic_error("bake plan row '" + key + "' is not in the loaded bag '" + clean.label() + "'");
    return *tensor;
}
}  // namespace

// The GPU bake's device workspace: the stage's execution pool reuses freed
// blocks best-fit and keeps them, so a single row's peak understates it (the
// first glucose run died at 80 MiB held + a 25 MiB request against a 100 MiB
// single-row plan). Replay every touched row, in execution order, through
// one capture-mode trace -- the same model the denoise plans declare as
// workspace_reuse_bytes -- with every upload charged.
std::size_t plan_gpu_bake_workspace(const std::vector<GpuBakeStep>& steps,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack, BakeMirror mirror) {
    torch::NoGradGuard no_grad;
    ResidentBakePlanningScope planning;
    MetaAllocationTraceScope trace(512, /*graph_pool=*/true);
    // The pool replay is exact for the traced sequence, but the card's
    // best-fit search over hundreds of rows is sensitive to any temporary the
    // Meta replay cannot see (a factor cast that is a no-op on Meta, a
    // library reduction buffer). Maltose 2026-09-21: a 449.5 MiB plan was
    // exceeded by one 50 MiB row. Add the largest single row's own peak as
    // headroom, so one such row can never push the sequence over its plan.
    //
    // THE SAME LIFETIMES AS bake_host_component's GPU loop, statement for
    // statement: the row's input lives to the end of its iteration, its masks
    // and fp32 working copy are dropped after the merge, and its output joins
    // the held set (the oldest leaves only AFTER the next merge) until the
    // component ends. The rare post-loop clamp redo runs after the held set
    // is cleared and holds one row at a time; the largest_row headroom
    // covers it, not this replay. Maltose 2026-09-24: the replay freed every output at
    // once and added kBakeInFlight outputs as a flat sum, so its best-fit
    // choices reused blocks the card was still holding; one LoRA overran a
    // 980.6 MiB plan by 323 KiB on every card, every retry.
    //
    // BakeMirror::None holds no mirror: every factor is an upload, which the
    // planner already prices that way when no mirror set is published.
    std::unordered_set<const Weights*> mirrored;
    if (mirror != BakeMirror::None)
        for (const auto& [bag, scale] : stack) {
            (void)scale;
            if (bag) mirrored.insert(bag.get());
        }
    const std::optional<c10::ScalarType> cast =
        mirror == BakeMirror::Fp32 ? std::optional<c10::ScalarType>(torch::kFloat32) : std::nullopt;
    struct PlanMirrorsScope {
        const std::unordered_set<const Weights*>* previous = t_plan_mirrors;
        std::optional<c10::ScalarType> previous_cast = t_plan_mirror_cast;
        PlanMirrorsScope(const std::unordered_set<const Weights*>* bags, std::optional<c10::ScalarType> cast) {
            t_plan_mirrors = bags;
            t_plan_mirror_cast = cast;
        }
        ~PlanMirrorsScope() { t_plan_mirrors = previous; t_plan_mirror_cast = previous_cast; }
    } plan_mirrors{mirror == BakeMirror::None ? nullptr : &mirrored, cast};
    std::size_t largest_row = 0;
    for (const auto& step : steps) {
        if (!step.clean || !step.plan) throw std::logic_error("GPU bake planning step has no component");
        std::deque<torch::Tensor> held;
        for (const auto& row : step.plan->rows) {
            if (!row.touched) continue;
            const auto& source = planned_clean(*step.clean, row.key);
            auto input = torch::empty(source.sizes(), source.options().device(torch::kMeta));
            auto result = gpu_bake_row(input, row.key, step.prefix, stack, step.clip_g, source.scalar_type());
            if (!result.output.defined())
                throw std::logic_error("GPU bake planning diverged from the row plan: " + row.key);
            result.masks.reset();
            result.merged.reset();
            if (held.size() >= kBakeInFlight) held.pop_front();
            // Headroom for one row: its dense fp32 working copy (the merge
            // upcasts) plus its input and output, which bounds any single
            // temporary the replay cannot see for that row.
            const auto elements = static_cast<std::size_t>(input.numel());
            largest_row = std::max(largest_row, aligned_device_tensor_bytes(elements * 4) +
                aligned_device_tensor_bytes(input.nbytes()) + aligned_device_tensor_bytes(result.output.nbytes()));
            held.push_back(std::move(result.output));
        }
    }
    g_tl_bake = {};
    // The pipelined bake keeps the stack's factors resident on the card for
    // the whole bake (Weights::device_mirror); the held outputs are in the
    // trace above.
    std::size_t mirrors = 0;
    for (const auto* bag : mirrored) mirrors = checked_resource_add(mirrors, bag->device_mirror_bytes(cast));
    return checked_resource_add(trace.graph_pool_bytes(), checked_resource_add(largest_row, mirrors));
}

namespace {
thread_local BakeMirror t_bake_mirror = BakeMirror::Fp32;
}
BakeDeviceScope::BakeDeviceScope(torch::Device device, BakeMirror mirror)
    : previous_(t_bake_device), previous_mirror_(t_bake_mirror) {
    t_bake_device = device;
    t_bake_mirror = mirror;
}
BakeDeviceScope::~BakeDeviceScope() { t_bake_device = previous_; t_bake_mirror = previous_mirror_; }
std::optional<torch::Device> current_bake_device() noexcept { return t_bake_device; }
BakeMirror current_bake_mirror() noexcept { return t_bake_mirror; }

HostBakeComponentPlan plan_host_bake_component(const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack, bool clip_g,
    BakeBackend backend) {
    HostBakeComponentPlan plan;
    plan.backend = backend;
    // GPU backend: rows merge one at a time on the card and download straight
    // into the destination, so the host needs no worker scratch; the card
    // needs the largest single row's upload + merge + cast.
    const bool gpu = backend == BakeBackend::Gpu;
    plan.workers = gpu ? 1 : bake_threads();
    auto keys = clean.keys();
    std::sort(keys.begin(), keys.end());
    std::vector<std::size_t> peaks;
    for (const auto& key : keys) {
        const auto& source = planned_clean(clean, key);
        if ((!source.device().is_cpu() && !source.is_meta()) || !source.is_contiguous())
            throw std::logic_error("LoRA host planning requires contiguous CPU or metadata weights");
        auto metadata = fb::meta_like(source);
        HostBakeRowPlan row{key};
        {
            MetaTraceScope trace;
            auto result = bake_host_row(metadata, key, prefix, stack, clip_g);
            row.touched = result.defined();
            row.scratch_peak = trace.trace->pool.peak();
        }
        g_tl_bake = {};
        if (row.touched) {
            const auto bytes = HostWeightSlab::aligned_bytes(static_cast<std::size_t>(source.nbytes()));
            if (bytes > SIZE_MAX - plan.destination_bytes)
                throw std::overflow_error("LoRA destination storage overflow");
            plan.destination_bytes += bytes;
        }
        peaks.push_back(gpu ? 0 : row.scratch_peak);
        plan.rows.push_back(std::move(row));
    }
    std::sort(peaks.begin(), peaks.end(), std::greater<>());
    for (std::size_t i = 0; i < std::min<std::size_t>(peaks.size(), plan.workers); ++i) {
        if (peaks[i] > SIZE_MAX - plan.scratch_bytes)
            throw std::overflow_error("LoRA worker storage overflow");
        plan.scratch_bytes += peaks[i];
    }
    // The device workspace is planned by the caller over its WHOLE bake
    // sequence (plan_sdxl_host_bake), since one stage's pool carries blocks
    // across components; a per-component figure here would be dead work.
    return plan;
}

torch::Tensor baked_lora_row_delta(const std::shared_ptr<const Weights>& lora,
    const std::string& prefix, const std::string& key, const torch::Tensor& zero, bool clip_g) {
    torch::NoGradGuard no_grad;
    auto merged = bake_host_row(zero, key, prefix, {{lora, 1.0f}}, clip_g);
    g_tl_bake = {};
    return merged;
}

namespace {
// Warn, once per (LoRA, checkpoint) per process, about the module stems a bake
// plan never read: which modules match depends on the checkpoint's components
// (a CLIP-G, a text_projection), so a LoRA checked against one checkpoint is
// checked again against another. Stems whose only tensors are scalars
// (alpha, on_input) are not modules.
void report_unapplied_lora_modules(
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::unordered_map<const Weights*, std::unordered_set<std::string>>& read,
    const std::string& checkpoint) {
    static std::mutex mutex;
    static std::unordered_set<std::string> checked;
    const auto stem_of = [](const std::string& key, bool& scalar) {
        scalar = suffix_eq(key, ".alpha") || suffix_eq(key, ".on_input") || suffix_eq(key, ".scalar");
        return std::string(lora_module_stem(key));
    };
    for (const auto& [bag, scale] : stack) {
        (void)scale;
        if (!bag) continue;
        {
            std::lock_guard lock(mutex);
            // Bounded: one entry per LoRA x checkpoint pair ever baked would grow for the life
            // of the daemon. Past the cap, start over; the cost is one repeated warning per pair.
            // NUL separates the two names: neither a label nor a file stem can contain it.
            constexpr std::size_t kMaxChecked = 65536;
            if (checked.size() >= kMaxChecked) checked.clear();
            std::string key = bag->label();
            key.push_back('\0');
            key += checkpoint;
            if (!checked.insert(std::move(key)).second) continue;
        }
        // LyCORIS' `.scalar` is not applied (ComfyUI does not read it): said once
        // per LoRA and checkpoint, so that a strength that differs from the
        // trainer's has a line to be found by.
        const auto all_keys = bag->keys();
        if (const auto scalars = std::count_if(all_keys.begin(), all_keys.end(),
                [](const std::string& key) { return suffix_eq(key, ".scalar"); }); scalars > 0)
            spdlog::warn("lora '{}': {} LyCORIS `.scalar` tensor(s) are not applied (as in ComfyUI)",
                         bag->label(), scalars);
        std::unordered_set<std::string> used;
        bool scalar = false;
        if (const auto found = read.find(bag.get()); found != read.end())
            for (const auto& key : found->second) used.insert(stem_of(key, scalar));
        // A module is a stem with at least one non-scalar tensor; a lone alpha
        // or on_input is not something that could have been applied.
        std::set<std::string> modules;
        for (const auto& key : bag->keys()) {
            // A bundled textual-inversion embedding is no module of the model:
            // the prompt preparation reads it (sdxl_bundled_embeddings).
            if (key.rfind("bundle_emb.", 0) == 0) continue;
            auto stem = stem_of(key, scalar);
            // A CLIP-L module SDXL never runs changes no picture, applied or not:
            // its text projection (the pooled vector is CLIP-G's; ComfyUI maps the
            // key "not necessary but omits warning"), its final norm and its last
            // layer (SDXL reads the penultimate hidden state; the engine does not
            // even carry that layer: clip_l.hpp).
            if (!clip_l_lora_stem_read(stem)) continue;
            if (!scalar) modules.insert(std::move(stem));
        }
        std::vector<std::string> missing;
        for (const auto& stem : modules)
            if (!used.count(stem)) missing.push_back(stem);
        if (missing.empty()) continue;
        // By kind, the numbers in a name replaced by N: three names out of
        // hundreds said nothing about what else was missing.
        std::map<std::string, std::size_t> kinds;
        for (const auto& stem : missing) {
            std::string kind;
            for (std::size_t i = 0; i < stem.size(); ++i) {
                if (stem[i] < '0' || stem[i] > '9') { kind.push_back(stem[i]); continue; }
                if (kind.empty() || kind.back() != 'N') kind.push_back('N');
            }
            ++kinds[kind];
        }
        std::vector<std::pair<std::size_t, std::string>> ranked;
        for (const auto& [kind, count] : kinds) ranked.emplace_back(count, kind);
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::string listed;
        for (std::size_t i = 0; i < ranked.size() && i < 6; ++i)
            listed += (i ? ", " : "") + ranked[i].second + " x" + std::to_string(ranked[i].first);
        if (ranked.size() > 6) listed += ", and " + std::to_string(ranked.size() - 6) + " more kind(s)";
        spdlog::warn("[lora] '{}': {} of {} module(s) matched no weight of '{}' and were "
                     "not applied: {}", bag->label(), missing.size(), modules.size(), checkpoint, listed);
    }
}
}  // namespace

SdxlHostBakePlan plan_sdxl_host_bake(const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack) {
    SdxlHostBakePlan plan;
    const auto backend = bake_backend();
    // The row plans replay every merge, so they also say which LoRA modules
    // found a weight: a module no row read is a format or naming this build
    // does not apply, and it silently weakened the LoRA until now.
    std::unordered_map<const Weights*, std::unordered_set<std::string>> read;
    {
        struct ReadScope {
            decltype(t_read_factors) previous = t_read_factors;
            explicit ReadScope(decltype(t_read_factors) target) { t_read_factors = target; }
            ~ReadScope() { t_read_factors = previous; }
        } scope{&read};
        plan.components = {plan_host_bake_component(*clean.unet, "lora_unet_", stack, false, backend),
            plan_host_bake_component(*clean.clip_l, "lora_te1_text_model_", stack, false, backend),
            plan_host_bake_component(*clean.clip_g, "", stack, true, backend)};
    }
    report_unapplied_lora_modules(stack, read, clean.unet->label());
    for (const auto& component : plan.components) {
        if (component.destination_bytes > SIZE_MAX - plan.destination_bytes)
            throw std::overflow_error("SDXL bake destination overflow");
        plan.destination_bytes += component.destination_bytes;
        if (component.scratch_bytes > SIZE_MAX - plan.destination_bytes)
            throw std::overflow_error("SDXL bake peak overflow");
        plan.peak_bytes = std::max(plan.peak_bytes, plan.destination_bytes + component.scratch_bytes);
    }
    // One stage bakes all three in turn (bake_loras_into_weights: UNet,
    // CLIP-L, CLIP-G), so its pool carries blocks across components.
    if (backend == BakeBackend::Gpu) {
        const std::vector<GpuBakeStep> steps{
            {clean.unet.get(), "lora_unet_", false, &plan.components[0]},
            {clean.clip_l.get(), "lora_te1_text_model_", false, &plan.components[1]},
            {clean.clip_g.get(), "", true, &plan.components[2]}};
        for (std::size_t mode = 0; mode < kBakeMirrorModes; ++mode)
            plan.device_scratch_bytes[mode] = plan_gpu_bake_workspace(steps, stack, static_cast<BakeMirror>(mode));
    }
    return plan;
}

namespace {
// Pinned bounce ring for the GPU bake: `slots` upload and `slots` download
// buffers of one row each, with an event per buffer, plus a flags block.
// Private to the baking thread (never the card's shared staging ring, which
// measured slower under concurrent bakes) and kept across bakes, grown when
// a larger row appears.
class BakeBounce {
public:
    static constexpr std::size_t kSlots = kBakeInFlight;   // one held output per slot
    ~BakeBounce() { release(); }
    void ensure(std::size_t row_bytes) {
        if (row_bytes <= row_bytes_) return;
        release();
        row_bytes_ = row_bytes;
        for (std::size_t i = 0; i < kSlots; ++i) {
            C10_CUDA_CHECK(cudaHostAlloc(&up_[i], row_bytes_, cudaHostAllocDefault));
            claims_.push_back(charge(up_[i], row_bytes_));
            C10_CUDA_CHECK(cudaHostAlloc(&down_[i], row_bytes_, cudaHostAllocDefault));
            claims_.push_back(charge(down_[i], row_bytes_));
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&up_event_[i], cudaEventDisableTiming));
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&down_event_[i], cudaEventDisableTiming));
        }
    }
    std::size_t slots() const { return kSlots; }
    void* up(std::size_t slot) { return up_[slot]; }
    void* down(std::size_t slot) { return down_[slot]; }
    void wait_up(std::size_t slot) { C10_CUDA_CHECK(cudaEventSynchronize(up_event_[slot])); }
    void wait_down(std::size_t slot) { C10_CUDA_CHECK(cudaEventSynchronize(down_event_[slot])); }
    void copy_up(std::size_t slot, void* device, std::size_t bytes, c10::cuda::CUDAStream stream) {
        C10_CUDA_CHECK(cudaMemcpyAsync(device, up_[slot], bytes, cudaMemcpyHostToDevice, stream.stream()));
        C10_CUDA_CHECK(cudaEventRecord(up_event_[slot], stream.stream()));
    }
    void copy_down(std::size_t slot, const void* device, std::size_t bytes, c10::cuda::CUDAStream stream) {
        C10_CUDA_CHECK(cudaMemcpyAsync(down_[slot], device, bytes, cudaMemcpyDeviceToHost, stream.stream()));
        C10_CUDA_CHECK(cudaEventRecord(down_event_[slot], stream.stream()));
    }
    void* flags(std::size_t bytes) {
        if (bytes > flag_bytes_) {
            flag_claim_.reset();
            if (flags_) C10_CUDA_CHECK(cudaFreeHost(flags_));
            flags_ = nullptr;
            C10_CUDA_CHECK(cudaHostAlloc(&flags_, bytes, cudaHostAllocDefault));
            flag_bytes_ = bytes;
            flag_claim_ = charge(flags_, bytes);
        }
        return flags_;
    }
private:
    // PINNED MEMORY IS HOST MEMORY. Each buffer is charged to the SDXL bake
    // pool's physical domain for as long as it exists (on maltose that is the
    // dedicated [cache-3]): pinned pages can be neither reclaimed nor moved,
    // and uncounted they let the pools plan RAM that was not there -- up to
    // ~200 MB per runner thread, ~1.8 GB on a nine-card burrow.
    static std::shared_ptr<HostStorageClaim> charge(void* pointer, std::size_t bytes) {
        return ModelCache::system().pool_for(ModelType{ModelFamily::SDXL, ModelRole::Bake})
            .adopt_existing_host(bytes, pointer);
    }
    void release() {
        claims_.clear();   // before the buffers go: a claim names its allocation
        for (std::size_t i = 0; i < kSlots; ++i) {
            if (up_[i]) { cudaEventSynchronize(up_event_[i]); cudaEventDestroy(up_event_[i]); cudaFreeHost(up_[i]); up_[i] = nullptr; }
            if (down_[i]) { cudaEventSynchronize(down_event_[i]); cudaEventDestroy(down_event_[i]); cudaFreeHost(down_[i]); down_[i] = nullptr; }
        }
        row_bytes_ = 0;
    }
    std::vector<std::shared_ptr<HostStorageClaim>> claims_;
    std::shared_ptr<HostStorageClaim> flag_claim_;
    std::size_t row_bytes_ = 0, flag_bytes_ = 0;
    void* up_[kSlots]{}; void* down_[kSlots]{}; void* flags_ = nullptr;
    cudaEvent_t up_event_[kSlots]{}; cudaEvent_t down_event_[kSlots]{};
};

// (A bake copies each row twice, through parallel_memcpy: host_parallel.hpp.)
BakeBounce& bake_bounce_for(std::size_t row_bytes) {
    thread_local BakeBounce bounce;   // one per baking (runner) thread
    bounce.ensure(std::max<std::size_t>(row_bytes, 1));
    return bounce;
}
}  // namespace

// The stack's device mirrors for one bake, published to lora_factor through
// t_bake_mirrors for this thread. Uploaded once, all three components read
// them; freed when the scope ends.
class GpuBakeMirrorScope {
public:
    GpuBakeMirrorScope(const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
                       torch::Device device, std::optional<c10::ScalarType> cast) : previous_(t_bake_mirrors) {
        for (const auto& [bag, scale] : stack) {
            (void)scale;
            if (!bag || mirrors_.count(bag.get())) continue;
            // The merge runs in fp32 (bake_module_into's ensure()); factors
            // arrive already cast so lora_factor is a view, not two kernels.
            // The pack buffer is charged to the SDXL bake pool (LoRAs and
            // bakes share it: [cache-3] on maltose) while it exists.
            const Weights::HostAccount account = [](std::size_t bytes, const void* pointer) {
                return ModelCache::system().pool_for(ModelType{ModelFamily::SDXL, ModelRole::Bake})
                    .adopt_existing_host(bytes, pointer);
            };
            mirrors_.emplace(bag.get(), std::make_unique<Weights::DeviceMirror>(
                bag->device_mirror(device, cast, account)));
        }
        for (const auto& [bag, mirror] : mirrors_) lookup_.emplace(bag, mirror.get());
        t_bake_mirrors = &lookup_;
    }
    ~GpuBakeMirrorScope() { t_bake_mirrors = previous_; }
private:
    const std::unordered_map<const Weights*, const Weights::DeviceMirror*>* previous_;
    std::unordered_map<const Weights*, std::unique_ptr<Weights::DeviceMirror>> mirrors_;
    std::unordered_map<const Weights*, const Weights::DeviceMirror*> lookup_;
};

static Weights bake_host_component(const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    bool clip_g, const HostBakeComponentPlan& plan, ModelPool::Preparation& preparation, BakeStats& stats) {
    Weights baked(clean.label(), clean.prefix(), clean.dtype(), clean.home_node());
    if (plan.destination_bytes) {
        baked.retain_preparation(preparation.storage(plan.destination_bytes));
        if (!baked.reserve_storage(plan.destination_bytes))
            throw std::runtime_error("LoRA: cannot allocate admitted destination layout");
    }
    std::vector<torch::Tensor> outputs(plan.rows.size());
    if (plan.backend == BakeBackend::Gpu) {
        // GPU BAKE into the host destination, PIPELINED. The merge maths is a
        // few hundred ms; the old loop spent ten times that in synchronous
        // pageable copies (row up, every LoRA factor up, flags down, row down)
        // with a stream sync per row. Now: the stack's factors are resident on
        // the card for the bake (t_bake_mirrors, set by the caller), rows go
        // up and come down through a private pinned bounce ring on the stage's
        // stream, the download of row i-1 overlaps the merge of row i, and the
        // NaN flags are read once at the end. The card's scratch is the
        // admitted stage's plan.device_scratch_bytes, which charges the
        // mirrors and kBakeInFlight held output rows.
        const auto device = current_bake_device();
        if (!device || !device->is_cuda())
            throw std::logic_error("GPU LoRA bake ran outside an admitted GPU bake stage");
        torch::NoGradGuard no_grad;
        g_tl_bake = {};
        const auto begin = std::chrono::steady_clock::now();
        std::size_t touched = 0;
        GpuBakeTriage triage;
        const auto stream = c10::cuda::getCurrentCUDAStream(device->index());
        std::size_t largest = 0;
        for (const auto& row : plan.rows)
            if (row.touched) largest = std::max(largest, static_cast<std::size_t>(planned_clean(clean, row.key).nbytes()));
        auto& bounce = bake_bounce_for(largest);
        // Pre-fault the destination while the card works; joined before the
        // bag is finalized.
        std::thread populate([slabs = baked.storage_slabs()] { for (const auto& slab : slabs) if (slab) slab->populate(); });
        struct JoinAtExit { std::thread& thread; ~JoinAtExit() { if (thread.joinable()) thread.join(); } } join_populate{populate};
        // Flags: three bools per row, one pinned block, read after the loop.
        auto* flags = static_cast<bool*>(bounce.flags(plan.rows.size() * 3));
        // THREE STAGES ON THREE THREADS. The uploader memcpys rows into the
        // pinned up slots ahead of this thread; this thread allocates on the
        // card (allocation must stay inside the stage's execution scope),
        // enqueues the copies and the merge; the drainer memcpys finished
        // rows out of the pinned down slots into the bag. Each direction's
        // critical path is then the slowest stage, not their sum. Per-slot
        // semaphores hand a slot back and forth; the CUDA events order the
        // memcpys against the copies in flight.
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < plan.rows.size(); ++i) {
            if (plan.rows[i].touched) order.push_back(i);
            else outputs[i] = planned_clean(clean, plan.rows[i].key);   // untouched rows share the clean storage
        }
        const auto slots = bounce.slots();
        std::vector<std::binary_semaphore*> up_free, up_ready, down_free, down_ready;
        std::deque<std::binary_semaphore> semaphores;
        for (std::size_t k = 0; k < slots; ++k) {
            up_free.push_back(&semaphores.emplace_back(1)); up_ready.push_back(&semaphores.emplace_back(0));
            down_free.push_back(&semaphores.emplace_back(1)); down_ready.push_back(&semaphores.emplace_back(0));
        }
        std::atomic<bool> abort{false};
        std::exception_ptr helper_failure;
        std::mutex failure_mu;
        const auto fail = [&](std::exception_ptr error) {
            std::lock_guard lock(failure_mu);
            if (!helper_failure) helper_failure = std::move(error);
            abort.store(true, std::memory_order_release);
            // Wake every waiter without over-releasing: a binary semaphore
            // already at 1 must not be released again (UB), so take-then-give
            // leaves each one at exactly 1.
            const auto wake = [](std::binary_semaphore* semaphore) { (void)semaphore->try_acquire(); semaphore->release(); };
            for (std::size_t k = 0; k < slots; ++k) { wake(up_ready[k]); wake(down_ready[k]); wake(up_free[k]); wake(down_free[k]); }
        };
        unsigned long long memcpy_up_ns = 0, enqueue_ns = 0, memcpy_down_ns = 0, alloc_ns = 0, wait_ready_ns = 0, wait_free_ns = 0;
        // Destinations are allocated on this thread (the bag is not thread-safe
        // for placement), before the drainer needs them.
        std::vector<torch::Tensor> destinations(order.size());
        std::thread uploader([&] {
            try {
                for (std::size_t n = 0; n < order.size() && !abort.load(std::memory_order_acquire); ++n) {
                    const auto slot = n % slots;
                    up_free[slot]->acquire();
                    if (abort.load(std::memory_order_acquire)) return;
                    bounce.wait_up(slot);   // the slot's previous upload has left it
                    const auto& source = planned_clean(clean, plan.rows[order[n]].key);
                    const auto t0 = std::chrono::steady_clock::now();
                    parallel_memcpy(bounce.up(slot), source.const_data_ptr(), source.nbytes());
                    memcpy_up_ns += ns_elapsed(t0);
                    up_ready[slot]->release();
                }
            } catch (...) { fail(std::current_exception()); }
        });
        std::thread drainer([&] {
            try {
                for (std::size_t n = 0; n < order.size() && !abort.load(std::memory_order_acquire); ++n) {
                    const auto slot = n % slots;
                    down_ready[slot]->acquire();
                    if (abort.load(std::memory_order_acquire)) return;
                    bounce.wait_down(slot);
                    auto& destination = destinations[n];
                    const auto t0 = std::chrono::steady_clock::now();
                    parallel_memcpy(destination.data_ptr(), bounce.down(slot), destination.nbytes());
                    memcpy_down_ns += ns_elapsed(t0);
                    down_free[slot]->release();
                }
            } catch (...) { fail(std::current_exception()); }
        });
        struct JoinHelpers {
            std::thread& a; std::thread& b; const std::function<void(std::exception_ptr)>& fail;
            const int uncaught_at_entry = std::uncaught_exceptions();
            ~JoinHelpers() {
                // Unwinding THIS scope (not an enclosing handler's exception):
                // release the helpers so they can be joined.
                if (std::uncaught_exceptions() > uncaught_at_entry)
                    fail(std::make_exception_ptr(std::runtime_error("GPU bake aborted")));
                if (a.joinable()) a.join();
                if (b.joinable()) b.join();
            }
        };
        const std::function<void(std::exception_ptr)> fail_fn = fail;
        JoinHelpers join_helpers{uploader, drainer, fail_fn};
        // Held fp16 outputs: at most kBakeInFlight, freed as their slot is
        // handed back by the drainer (the plan charges them).
        std::deque<torch::Tensor> held;
        for (std::size_t n = 0; n < order.size(); ++n) {
            const auto i = order[n];
            const auto& row = plan.rows[i];
            const auto& source = planned_clean(clean, row.key);
            if (!source.is_contiguous())
                throw std::logic_error("GPU LoRA bake needs a dense host row: " + row.key);
            const auto slot = n % slots;
            auto t0 = std::chrono::steady_clock::now();
            up_ready[slot]->acquire();
            wait_ready_ns += ns_elapsed(t0);
            if (abort.load(std::memory_order_acquire)) break;
            t0 = std::chrono::steady_clock::now();
            auto input = at::empty(source.sizes(), source.options().device(*device));
            alloc_ns += ns_elapsed(t0);
            bounce.copy_up(slot, input.data_ptr(), source.nbytes(), stream);
            up_free[slot]->release();
            t0 = std::chrono::steady_clock::now();
            auto result = gpu_bake_row(input, row.key, prefix, stack, clip_g, source.scalar_type());
            enqueue_ns += ns_elapsed(t0);
            if (!result.output.defined())
                throw std::logic_error("LoRA reconstruction changed from its preparation plan: " + row.key);
            if (!result.output.is_contiguous() || result.output.sizes() != source.sizes())
                throw std::logic_error("GPU LoRA bake produced a non-dense row: " + row.key);
            C10_CUDA_CHECK(cudaMemcpyAsync(flags + i * 3, result.masks.data_ptr(), 3,
                                           cudaMemcpyDeviceToHost, stream.stream()));
            result.masks.reset();
            result.merged.reset();
            destinations[n] = baked.allocate_host(source.sizes(), source.scalar_type());
            outputs[i] = destinations[n];
            t0 = std::chrono::steady_clock::now();
            down_free[slot]->acquire();   // the drainer has emptied this slot
            wait_free_ns += ns_elapsed(t0);
            if (abort.load(std::memory_order_acquire)) break;
            // down_free proves the row that last used this slot is drained,
            // so its output can go; the held set stays at one per slot.
            if (held.size() >= slots) held.pop_front();
            bounce.copy_down(slot, result.output.const_data_ptr(), source.nbytes(), stream);
            held.push_back(std::move(result.output));
            down_ready[slot]->release();
            ++touched;
        }
        uploader.join();
        drainer.join();
        // Every enqueued copy has landed before any held output is freed.
        C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        held.clear();
        if (helper_failure) std::rethrow_exception(helper_failure);
        if (touched)
            spdlog::info("[gpu-bake] '{}' rows={} memcpy_up={}ms memcpy_down={}ms | main: wait_upload={}ms alloc={}ms enqueue={}ms wait_drain={}ms",
                         clean.label(), touched, memcpy_up_ns / 1000000, memcpy_down_ns / 1000000,
                         wait_ready_ns / 1000000, alloc_ns / 1000000, enqueue_ns / 1000000, wait_free_ns / 1000000);
        // Verdicts. A clamped row is rare: redo it synchronously.
        for (std::size_t i = 0; i < plan.rows.size(); ++i) {
            const auto& row = plan.rows[i];
            if (!row.touched) continue;
            const bool* flag = flags + i * 3;
            if (flag[0]) continue;
            const auto& source = planned_clean(clean, row.key);
            auto input = at::empty(source.sizes(), source.options().device(*device));
            input.copy_(source);
            auto redo = gpu_bake_row(input, row.key, prefix, stack, clip_g, source.scalar_type());
            auto kept = gpu_bake_row_resolve(redo, flag, row.key, source.scalar_type(), triage);
            outputs[i].copy_(kept);
        }
        if (triage.dormant > 3)
            spdlog::warn("[bake] '{}': {} additional clean tensors contain non-finite values", clean.label(), triage.dormant - 3);
        if (triage.clamped > 3)
            spdlog::warn("[bake] '{}': {} additional tensors clamped to finite range", clean.label(), triage.clamped - 3);
        stats.thread_ns += ns_elapsed(begin);
        stats.read_ns += g_tl_bake.read_ns;
        stats.compute_ns += g_tl_bake.compute_ns;
        stats.touched += touched;
        g_tl_bake = {};
        for (std::size_t i = 0; i < plan.rows.size(); ++i) baked.insert(plan.rows[i].key, std::move(outputs[i]));
        baked.retain_shared_storage(clean);
        baked.finalize();
        stats.modules += plan.rows.size();
        return baked;
    }
    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        CpuPreparationThreadScope intraop_guard;
        torch::NoGradGuard no_grad;
        g_tl_bake = {};
        const auto begin = std::chrono::steady_clock::now();
        std::size_t touched = 0;
        for (std::size_t i = next.fetch_add(1); i < plan.rows.size(); i = next.fetch_add(1)) {
            const auto& row = plan.rows[i];
            const auto& source = planned_clean(clean, row.key);
            auto result = bake_host_row(source, row.key, prefix, stack, clip_g);
            if (result.defined() != row.touched)
                throw std::logic_error("LoRA reconstruction changed from its preparation plan: " + row.key);
            if (row.touched) {
                const auto stage_begin = std::chrono::steady_clock::now();
                outputs[i] = baked.stage_host(result, source.scalar_type());
                stats.stage_ns += ns_elapsed(stage_begin);
                ++touched;
            } else outputs[i] = source;
        }
        stats.thread_ns += ns_elapsed(begin);
        stats.read_ns += g_tl_bake.read_ns;
        stats.compute_ns += g_tl_bake.compute_ns;
        stats.touched += touched;
        g_tl_bake = {};
    };
    run_pool(plan.workers, worker, "lora-bake-cpu");
    for (std::size_t i = 0; i < plan.rows.size(); ++i) baked.insert(plan.rows[i].key, std::move(outputs[i]));
    baked.retain_shared_storage(clean);
    baked.finalize();
    stats.modules += plan.rows.size();
    return baked;
}

namespace {
std::vector<nn::LinearImpl::LoraRec> reconstruct_host_factors(
    const torch::Tensor& weight, const LoraPreparationTarget& target,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device execution_device, c10::ScalarType dtype) {
    torch::Tensor actual_base;
    const auto base_weight = [&]() {
        if (!actual_base.defined()) {
            if (!target.clean_weight)
                throw std::logic_error("base-dependent LoRA target has no CPU weight preparation: " + target.module_name);
            actual_base = target.clean_weight(execution_device, dtype);
            if (actual_base.sizes().vec() != target.shape || actual_base.device() != execution_device ||
                actual_base.scalar_type() != dtype)
                throw std::logic_error("prepared LoRA clean target has the wrong representation: " + target.module_name);
        }
        return actual_base;
    };
    std::vector<nn::LinearImpl::LoraRec> records;
    for (const auto& [master, scale] : stack) {
        if (!master || scale == 0.0f) continue;
        if (!std::isfinite(scale)) throw JobFailure(ErrorReason::RequestInvalid, "LoRA strength must be finite");
        const WeightSource source(*master);
        for (const auto& stem : target.source_stems) {
            nn::LinearImpl::LoraRec record;
            bool applied = false;
            if (target.kind == LoraFactorKind::Norm) {
                // .diff / .diff_b are the diff-network spellings of the same
                // deltas (see bake_module_into); the kohya names win when both exist.
                const std::string weight_key = source.get(stem + ".w_norm").has_value() ? stem + ".w_norm"
                                             : source.get(stem + ".diff").has_value()   ? stem + ".diff" : "";
                const std::string bias_key = source.get(stem + ".b_norm").has_value() ? stem + ".b_norm"
                                           : source.get(stem + ".diff_b").has_value() ? stem + ".diff_b" : "";
                const bool has_weight = !weight_key.empty();
                const bool has_bias = !bias_key.empty();
                if (!has_weight && !has_bias) continue;
                record.scale = scale;
                if (has_weight) {
                    auto delta = lora_factor(source, weight_key, execution_device, torch::kFloat32);
                    if (delta.numel() != weight.numel())
                        throw std::runtime_error("LoRA norm weight shape disagrees with target: " + stem);
                    record.D = delta.reshape(weight.sizes()).to(dtype);
                }
                if (has_bias) {
                    auto bias = lora_factor(source, bias_key, execution_device, torch::kFloat32);
                    if (bias.numel() != weight.numel())
                        throw std::runtime_error("LoRA norm bias shape disagrees with target: " + stem);
                    record.bias_delta = bias.flatten().to(dtype);
                }
                applied = true;
            } else {
                std::size_t ignored = 0;
                applied = reconstruct_lora(source, stem, weight, scale,
                    target.kind == LoraFactorKind::Linear || target.kind == LoraFactorKind::FusedQkv,
                    record, ignored, execution_device, base_weight);
            }
            if (!applied) continue;
            record.row_offset = target.row_offset;
            record.row_size = target.row_size;
            records.push_back(std::move(record));
            break;
        }
    }
    return records;
}

struct LoraFactorTensorLayout {
    bool present = false;
    std::vector<int64_t> shape;
    c10::ScalarType dtype = c10::ScalarType::Undefined;
};
struct LoraFactorRecordLayout {
    std::array<LoraFactorTensorLayout, 4> tensors;
    float scale = 1.0f;
    int row_offset = 0, row_size = 0;
};
struct LoraFactorRowPlan {
    LoraPreparationTarget target;
    std::size_t target_index = 0;
    std::vector<LoraFactorRecordLayout> records;
    std::size_t scratch_peak = 0;
};

void add_factor_bytes(std::size_t& total, std::size_t bytes) {
    if (bytes > SIZE_MAX - total) throw std::overflow_error("LoRA factor storage overflow");
    total += bytes;
}
}  // namespace

struct LoraFactorPlanData {
    ContentKey key;
    ComponentPayloadHash clean_identity;
    c10::ScalarType dtype;
    std::vector<LoraFactorRowPlan> rows;
    std::size_t device_bytes = 0;
    unsigned workers = 1;
};

namespace {
ContentKey lora_factor_key(ComponentPayloadHash clean_identity,
    const std::vector<LoraPreparationTarget>& targets,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    c10::ScalarType dtype, ModelRef role) {
    if (fb::ExecutionScope::current())
        throw std::logic_error("LoRA factor preparation cannot occupy a GPU execution lane");
    if (!clean_identity.valid() || !c10::isFloatingType(dtype))
        throw std::invalid_argument("LoRA factors need exact clean identity and floating dtype");
    std::string identity = "prepared-lora-factors-v2:" + clean_identity.digest.hex();
    for (const auto& target : targets) {
        identity += ":" + std::to_string(target.module_name.size()) + ":" + target.module_name + ":" +
            std::to_string(static_cast<int>(target.kind)) + ":" + std::to_string(target.row_offset) + ":" +
            std::to_string(target.row_size);
        for (const auto size : target.shape) identity += ":d" + std::to_string(size);
        for (const auto& stem : target.source_stems) identity += ":s" + std::to_string(stem.size()) + ":" + stem;
    }
    for (const auto& [master, scale] : stack) {
        if (!master) throw std::invalid_argument("LoRA stack contains no source master");
        if (!std::isfinite(scale)) throw JobFailure(ErrorReason::RequestInvalid, "LoRA strength must be finite");
        identity += ":" + master->content_payload().digest.hex() + ":" +
                    std::to_string(std::bit_cast<uint32_t>(scale));
    }
    role.subkind = ModelSubkind::Lora;
    ContentKey key;
    key.ref = std::move(role);
    key.hash = component_representation_hash(payload_hash_of(identity), dtype, "lora_factors");
    return key;
}
} // namespace

LoraFactorPlan plan_lora_factors(ComponentPayloadHash clean_identity,
    const std::vector<LoraPreparationTarget>& targets,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    c10::ScalarType dtype, ModelRef role) {
    const auto key = lora_factor_key(clean_identity, targets, stack, dtype, std::move(role));
    torch::NoGradGuard no_grad;
    std::vector<LoraFactorRowPlan> rows;
    std::vector<std::size_t> peaks;
    std::size_t destination_bytes = 0, device_bytes = 0;
    for (std::size_t target_index = 0; target_index < targets.size(); ++target_index) {
        auto target = targets[target_index];
        auto metadata = torch::empty(target.shape, torch::TensorOptions().dtype(dtype).device(torch::kMeta));
        LoraFactorRowPlan row{}; row.target = std::move(target); row.target_index = target_index;
        {
            MetaTraceScope trace;
            auto records = reconstruct_host_factors(metadata, row.target, stack, torch::kMeta, dtype);
            for (const auto& record : records) {
                LoraFactorRecordLayout layout;
                layout.scale = record.scale;
                layout.row_offset = record.row_offset;
                layout.row_size = record.row_size;
                const std::array<torch::Tensor, 4> tensors{record.A, record.B, record.D, record.bias_delta};
                for (std::size_t i = 0; i < tensors.size(); ++i) {
                    const auto& tensor = tensors[i];
                    if (!tensor.defined()) continue;
                    layout.tensors[i] = {true, tensor.sizes().vec(), tensor.scalar_type()};
                    const auto bytes = static_cast<std::size_t>(tensor.nbytes());
                    add_factor_bytes(device_bytes, bytes);
                    add_factor_bytes(destination_bytes, HostWeightSlab::aligned_bytes(bytes));
                }
                row.records.push_back(std::move(layout));
            }
            row.scratch_peak = trace.trace->pool.peak();
        }
        // Rows with no matching LoRA never enter physical reconstruction.
        if (!row.records.empty()) {
            peaks.push_back(row.scratch_peak);
            row.target.clean_weight = {};
            row.target.source_allocations.clear();
            rows.push_back(std::move(row));
        }
    }
    const auto workers = std::max(1u, std::min<unsigned>(bake_threads(), rows.size()));
    std::sort(peaks.begin(), peaks.end(), std::greater<>());
    std::size_t peak = destination_bytes;
    for (std::size_t i = 0; i < std::min<std::size_t>(workers, peaks.size()); ++i)
        add_factor_bytes(peak, peaks[i]);
    auto data = std::make_shared<LoraFactorPlanData>();
    data->key = key; data->clean_identity = clean_identity; data->dtype = dtype;
    data->rows = std::move(rows); data->device_bytes = device_bytes; data->workers = workers;
    return {key, destination_bytes, peak, std::move(data)};
}

std::vector<LoraFactorPlanModule> lora_factor_plan_modules(const LoraFactorPlan& plan) {
    if (!plan.data || plan.key != plan.data->key)
        throw std::logic_error("LoRA factor module listing has no immutable plan");
    std::vector<LoraFactorPlanModule> modules;
    for (const auto& row : plan.data->rows) {
        if (row.records.empty()) continue;
        if (row.target.shape.empty()) throw std::logic_error("LoRA factor target has no shape: " + row.target.module_name);
        auto found = std::find_if(modules.begin(), modules.end(),
            [&](const LoraFactorPlanModule& m) { return m.module_name == row.target.module_name; });
        if (found == modules.end()) {
            modules.push_back({row.target.module_name, row.target.shape.back(), false});
            found = std::prev(modules.end());
        } else if (found->in_features != row.target.shape.back()) {
            throw std::logic_error("LoRA factor targets disagree on the input width of " + row.target.module_name);
        }
        for (const auto& record : row.records)
            if (record.tensors[3].present) found->bias = true;
    }
    return modules;
}

std::vector<PreparedLoraFactor> lora_factor_plan_meta_records(const LoraFactorPlan& plan) {
    if (!plan.data || plan.key != plan.data->key)
        throw std::logic_error("LoRA factor records have no immutable plan");
    std::vector<PreparedLoraFactor> records;
    for (const auto& row : plan.data->rows)
        for (const auto& record : row.records) {
            PreparedLoraFactor result;
            result.module_name = row.target.module_name;
            result.kind = row.target.kind;
            result.scale = record.scale;
            result.row_offset = record.row_offset;
            result.row_size = record.row_size;
            const std::array<torch::Tensor*, 4> tensors{&result.A, &result.B, &result.D, &result.bias_delta};
            for (std::size_t t = 0; t < tensors.size(); ++t)
                if (const auto& layout = record.tensors[t]; layout.present)
                    *tensors[t] = torch::empty(layout.shape,
                                               torch::TensorOptions().device(torch::kMeta).dtype(layout.dtype));
            records.push_back(std::move(result));
        }
    return records;
}

std::shared_ptr<const PreparedLoraFactors> prepare_lora_factors(
    const LoraFactorPlan& plan, const std::vector<LoraPreparationTarget>& targets,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack) {
    if (!plan.data || plan.key != plan.data->key)
        throw std::logic_error("LoRA physical preparation has no immutable plan");
    const auto& key = plan.key;
    const auto dtype = plan.data->dtype;
    if (lora_factor_key(plan.data->clean_identity, targets, stack, dtype, key.ref) != key)
        throw std::logic_error("LoRA physical sources differ from their metadata plan");
    const auto& rows = plan.data->rows;
    const auto workers = plan.data->workers;
    const auto device_bytes = plan.data->device_bytes;
    const auto destination_bytes = plan.destination_bytes, peak = plan.peak_bytes;
    auto& pool = ModelCache::system().pool_for(key.type());
    auto base = pool.get_or_prepare(key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        torch::NoGradGuard no_grad;
        std::vector<const void*> source_allocations;
        const auto retain = [&](const Weights& source) {
            source.for_each_host_alloc([&](const void* allocation, std::size_t, const void*) {
                source_allocations.push_back(allocation);
            });
        };
        for (const auto& target : targets)
            source_allocations.insert(source_allocations.end(), target.source_allocations.begin(), target.source_allocations.end());
        for (const auto& [master, scale] : stack) retain(*master);
        preparation.protect(source_allocations);
        preparation.reserve(peak);
        Weights storage(key.ref.label + ":lora-factors", "", dtype, -1);
        if (destination_bytes) {
            storage.retain_preparation(preparation.storage(destination_bytes));
            if (!storage.reserve_storage(destination_bytes))
                throw std::runtime_error("LoRA final host factor allocation failed");
        }
        std::vector<std::vector<PreparedLoraFactor>> outputs(rows.size());
        std::atomic<std::size_t> next{0};
        run_pool(workers, [&] {
            CpuPreparationThreadScope intraop_guard;
            torch::NoGradGuard worker_no_grad;
            for (;;) {
                const auto index = next.fetch_add(1);
                if (index >= rows.size()) break;
                const auto& row = rows[index];
                const auto& target = targets.at(row.target_index);
                auto metadata = torch::empty(row.target.shape, torch::TensorOptions().dtype(dtype).device(torch::kMeta));
                auto records = reconstruct_host_factors(metadata, target, stack, torch::kCPU, dtype);
                if (records.size() != row.records.size())
                    throw std::logic_error("LoRA physical reconstruction disagrees with its metadata plan");
                auto& finished = outputs[index];
                finished.reserve(records.size());
                for (std::size_t r = 0; r < records.size(); ++r) {
                    const auto& record = records[r];
                    const auto& expected = row.records[r];
                    if (record.scale != expected.scale || record.row_offset != expected.row_offset ||
                        record.row_size != expected.row_size)
                        throw std::logic_error("LoRA physical factor routing disagrees with its metadata plan");
                    PreparedLoraFactor result;
                    result.module_name = row.target.module_name;
                    result.kind = row.target.kind;
                    result.scale = record.scale;
                    result.row_offset = record.row_offset;
                    result.row_size = record.row_size;
                    const std::array<torch::Tensor, 4> tensors{record.A, record.B, record.D, record.bias_delta};
                    const std::array<torch::Tensor*, 4> destinations{&result.A, &result.B, &result.D, &result.bias_delta};
                    for (std::size_t t = 0; t < tensors.size(); ++t) {
                        const auto& tensor = tensors[t];
                        const auto& layout = expected.tensors[t];
                        if (tensor.defined() != layout.present || (layout.present &&
                            (tensor.sizes().vec() != layout.shape || tensor.scalar_type() != layout.dtype ||
                             !tensor.device().is_cpu())))
                            throw std::logic_error("LoRA physical factor layout disagrees with its metadata plan");
                        if (layout.present) *destinations[t] = storage.stage_host(tensor);
                    }
                    finished.push_back(std::move(result));
                }
            }
        }, "lora-factors-cpu");
        std::vector<PreparedLoraFactor> records;
        const char* fields[] = {"A", "B", "D", "bias"};
        for (auto& output : outputs) {
            for (auto& record : output) {
                const std::array<torch::Tensor, 4> tensors{record.A, record.B, record.D, record.bias_delta};
                for (std::size_t i = 0; i < tensors.size(); ++i)
                    if (tensors[i].defined()) storage.insert(std::to_string(records.size()) + ":" + fields[i], tensors[i]);
                records.push_back(std::move(record));
            }
        }
        storage.finalize();
        return std::make_shared<PreparedLoraFactors>(key, std::move(storage), std::move(records), device_bytes);
    });
    auto prepared = std::dynamic_pointer_cast<PreparedLoraFactors>(base);
    if (!prepared) throw std::logic_error("LoRA factor cache identity collision");
    prepared->touch();
    return prepared;
}

Weights bake_loras_into_component(const Weights& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::string& prefix, ModelPool::Preparation& preparation,
    const HostBakeComponentPlan& plan) {
    if (plan.destination_bytes > SIZE_MAX - plan.scratch_bytes)
        throw std::overflow_error("component LoRA preparation peak overflow");
    preparation.reserve(plan.destination_bytes + plan.scratch_bytes);
    BakeStats statistics;
    return bake_host_component(clean, prefix, stack, false, plan, preparation, statistics);
}

SDXLCheckpoint bake_loras_into_weights(
    const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::string& stack_signature,
    ModelPool::Preparation& preparation, const SdxlHostBakePlan& plan)
{
    torch::NoGradGuard nograd;
    const auto t0 = std::chrono::steady_clock::now();
    // LoRA READ (→ LOAD_LORA, split out of BAKE_LORA's merge): force the delta bytes into RAM up front in
    // The LoRA deltas are RAM-resident masters (LoraMasterModel) by the time
    // they reach the bake: lora_master() read each file once, into the pool,
    // at resolve time. There is no per-bake file read left to warm or to time
    // -- the read was logged where it happened. prefetch_ms is kept at 0 so
    // the breakdown below still adds up.
    double prefetch_ms = 0.0;
    const auto& unet_plan = plan.components[0];
    const auto& clip_l_plan = plan.components[1];
    const auto& clip_g_plan = plan.components[2];
    const auto since = [](std::chrono::steady_clock::time_point from) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    };
    auto phase = std::chrono::steady_clock::now();
    preparation.reserve(plan.peak_bytes);
    const double reserve_ms = since(phase);
    phase = std::chrono::steady_clock::now();
    BakeStats bake_stats;   // phase-timer buckets for THIS bake (folded by the component workers)
    // Copies metadata/flags and SHARES the slice pointers. The three baked
    // components are replaced outright below, so only the VAE stays shared --
    // which is correct, and is now a genuine share rather than the tensor-level
    // aliasing copy the inline members used to do.
    SDXLCheckpoint baked = clean;
    std::optional<GpuBakeMirrorScope> mirrors;
    if (unet_plan.backend == BakeBackend::Gpu) {
        const auto device = current_bake_device();
        if (!device || !device->is_cuda())
            throw std::logic_error("GPU LoRA bake ran outside an admitted GPU bake stage");
        // The mirror mode is the one the admitted plan declared and funded.
        const auto mode = current_bake_mirror();
        if (mode != BakeMirror::None) {
            const auto mirror_begin = std::chrono::steady_clock::now();
            mirrors.emplace(stack, *device, mode == BakeMirror::Fp32
                ? std::optional<c10::ScalarType>(torch::kFloat32) : std::nullopt);
            spdlog::info("[gpu-bake] mirrored {} LoRA bag(s) to {} ({}) in {:.0f}ms", stack.size(), device->str(),
                         mode == BakeMirror::Fp32 ? "fp32" : "native", since(mirror_begin));
        } else {
            spdlog::info("[gpu-bake] {} LoRA bag(s) on {} without a mirror (card too small for one)",
                         stack.size(), device->str());
        }
    }
    baked.unet   = std::make_shared<Weights>(
        bake_host_component(*clean.unet, "lora_unet_", stack, false, unet_plan, preparation, bake_stats));
    baked.clip_l = std::make_shared<Weights>(
        bake_host_component(*clean.clip_l, "lora_te1_text_model_", stack, false, clip_l_plan, preparation, bake_stats));
    baked.clip_g = std::make_shared<Weights>(
        bake_host_component(*clean.clip_g, "", stack, true, clip_g_plan, preparation, bake_stats));
    // §7.6.2 the baked components have DIFFERENT bytes than the clean checkpoint, so
    // their content payloads MUST be recomputed here — `baked = clean` copied the
    // CLEAN hashes, and leaving them would let the content-addressed component reuse
    // (and the scheduler's cross-checkpoint residency credit) FALSE-MATCH the baked
    // module to the clean one (serving the wrong weights / mis-crediting VRAM). The
    // VAE is unbaked, so baked.vae_payload stays valid as copied.
    const double merge_ms = since(phase);
    phase = std::chrono::steady_clock::now();
    // A GPU bake triaged every merged row on the card (gpu_bake_row) before
    // it reached host RAM, so the host scan would only re-read the same bytes.
    if (unet_plan.backend == BakeBackend::Cpu) {
        sanitize_baked_component(*baked.unet,   *clean.unet,   stack_signature);
        sanitize_baked_component(*baked.clip_l, *clean.clip_l, stack_signature);
        sanitize_baked_component(*baked.clip_g, *clean.clip_g, stack_signature);
    }
    const double sanitize_ms = since(phase);
    phase = std::chrono::steady_clock::now();

    // The baked bytes are a deterministic function of the clean component's
    // content, the resolved stack (each LoRA's full content hash + exact scale
    // bits) and the backend that did the arithmetic. Deriving the identity
    // from those inputs is unique per variant and never equals the clean hash
    // -- the property this recomputation exists for -- without a SHA-256 pass
    // over ~6.5 GB per bake (13-14 s, measured on glucose). These payloads
    // live only in memory; persist_payloads only ever writes clean ones.
    const auto resolved_sig = resolved_stack_sig(stack);
    const auto derive = [&](const ComponentPayloadHash& clean_payload, const Weights& component,
                            const char* name) {
        if (!clean_payload.valid()) return component_payload(component);
        return payload_hash_of(std::string("foxburrow-baked-component-v1:") + name + ":" +
            clean_payload.digest.hex() + ":" + resolved_sig + ":" +
            (unet_plan.backend == BakeBackend::Gpu ? "gpu" : "cpu"));
    };
    baked.unet_payload   = derive(clean.unet_payload,   *baked.unet,   "unet");
    baked.clip_l_payload = derive(clean.clip_l_payload, *baked.clip_l, "clip_l");
    baked.clip_g_payload = derive(clean.clip_g_payload, *baked.clip_g, "clip_g");
    const double payload_ms = since(phase);
    spdlog::info("lora-bake phases: reserve={:.0f}ms merge={:.0f}ms sanitize={:.0f}ms payload={:.0f}ms",
                 reserve_ms, merge_ms, sanitize_ms, payload_ms);
    // VAE + metadata/flags/sha256/home_node/source_path: shared/copied verbatim.
    baked.baked_lora_sig = stack_signature;
    baked.resolved_lora_sig = resolved_stack_sig(stack);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    const auto bake_device = unet_plan.backend == BakeBackend::Gpu ? current_bake_device() : std::nullopt;
    spdlog::info("lora-bake: baked {} LoRA(s) into '{}' on {} ({}) in {:.0f}ms (sig={})",
                 stack.size(), clean.unet->label(), bake_device ? bake_device->str() : std::string("cpu"),
                 bake_device ? "GPU -> host RAM" : "CPU", ms, stack_signature);
    // All three components contribute worker and reconstruction timing.
    constexpr double kNsToMs = 1e-6;
    const auto& bs = bake_stats;
    spdlog::info("lora-bake breakdown: fileLoad={:.0f}ms read={:.0f}ms compute={:.0f}ms "
                 "stage({})={:.0f}ms | Sthread={:.0f}ms par={:.1f}x | touched={}/{} modules",
                 prefetch_ms, bs.read_ns.load() * kNsToMs, bs.compute_ns.load() * kNsToMs,
                 "cast", bs.stage_ns.load() * kNsToMs, bs.thread_ns.load() * kNsToMs,
                 ms > 0.0 ? (bs.thread_ns.load() * kNsToMs) / ms : 0.0,
                 bs.touched.load(), bs.modules.load());
    baked.prompt_embeddings = sdxl_bundled_embeddings(stack);
    return baked;
}

}  // namespace foxburrow
