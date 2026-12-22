#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/aggregate_fields.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/model_base.hpp"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include "foxburrow/pipeline.hpp"
#include "foxburrow/prepared_sdxl_model.hpp"
#include "foxburrow/native_kernel_residency.hpp"
#include "foxburrow/cuda_thread.hpp"

#include "foxburrow/broker.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/demand_tracker.hpp"
#include "foxburrow/gpu.hpp"
#include "foxburrow/pcie_topology.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_op.hpp"
#include "foxburrow/train_job.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/scheduler.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/measurement_table.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/tile_starts.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>

#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <fstream>
#include <mutex>
#include <optional>
#include <tuple>
#include <spdlog/spdlog.h>
#include <unordered_map>

namespace foxburrow {
namespace {
thread_local std::shared_ptr<const StageResourcePlan> current_plan;
// A stage representation's measured compute on one card TYPE, by the hardware
// that sets its speed (owner, 2026-12-16): architecture, SM count, memory size
// and memory bus width -- never the name. Cards of one architecture differ in
// SMs (an RTX 5090 has 170, a 5080 84) and one name is sold with several
// memories (an RTX 3060 of 8 or 12 GB); cards alike in all four share their
// measurements, whatever they are called. Kept across restarts in
// compute_fits.tsv (configure_compute_fits).
struct ComputeFit {
    std::uint64_t n = 0;   // observations
    double work2 = 0.0, calls2 = 0.0, cross = 0.0, work_time = 0.0, calls_time = 0.0;
};
using ComputeFitKey = std::pair<std::string, std::string>;   // card model, representation
std::mutex compute_fit_mu;
std::map<ComputeFitKey, ComputeFit> compute_fits;
std::unordered_map<int, double> arithmetic_priors;
// Effective service time per declared operator from completed real stages,
// by card model. The fastest observation is a transferable cold prior, not a
// memory bound or a claim that kernel dispatch itself has been separately
// measured.
std::map<std::string, double> operator_priors;
// (compute_fit_mu) This run's own operator observations per card type: how
// many, and the fastest. A prior read from the table may fall at once, and
// is replaced by this run's fastest, even when higher, from this run's second
// observation (the first after a start may carry its lazy kernel loads).
std::map<std::string, std::pair<std::uint64_t, double>> operators_measured;
std::filesystem::path compute_fits_file;   // (compute_fit_mu) empty: kept in memory only
std::string card_type(int device) {
    // (asked for every plan priced: made once per device and thread)
    thread_local std::vector<std::string> known;
    if (device >= 0 && static_cast<std::size_t>(device) < known.size() && !known[device].empty())
        return known[device];
    const auto* properties = at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(device));
    auto type = "sm" + std::to_string(properties->major) + std::to_string(properties->minor)
        + " x" + std::to_string(properties->multiProcessorCount)
        + ' ' + std::to_string(properties->totalGlobalMem >> 20) + "MiB"
        + ' ' + std::to_string(properties->memoryBusWidth) + "bit";
    if (device >= 0) {
        if (known.size() <= static_cast<std::size_t>(device)) known.resize(device + 1);
        known[device] = type;
    }
    return type;
}
ComputeFitKey compute_fit_key(int device, const std::string& representation) {
    return {card_type(device), representation};
}
std::string exact(double value) { return fmt::format("{:.17g}", value); }
std::vector<std::string> fit_line(const ComputeFitKey& key, const ComputeFit& fit) {
    return {"fit", measurement_table::cuda_versions(), key.first, key.second, std::to_string(fit.n),
            exact(fit.work2), exact(fit.calls2), exact(fit.cross), exact(fit.work_time), exact(fit.calls_time)};
}
std::vector<std::string> operator_line(const std::string& model, double ms) {
    return {"operator", measurement_table::cuda_versions(), model, exact(ms)};
}
// A whole field as a finite number (a line cut short mid-number is no number).
std::optional<double> number(const std::string& field) {
    std::size_t used = 0;
    const double value = std::stod(field, &used);
    if (used != field.size() || !std::isfinite(value)) return std::nullopt;
    return value;
}
}

void configure_compute_fits(const std::filesystem::path& file) {
    std::lock_guard lock(compute_fit_mu);
    compute_fits_file = file;
    if (file.empty()) return;
    std::error_code ec;
    if (std::filesystem::exists(file, ec) && !std::ifstream(file)) {
        // (never compacted from nothing: a table that cannot be read is left as it is)
        spdlog::warn("[compute-fits] cannot read {}: kept in memory only, every card priced from its "
                     "hardware until it measures", file.string());
        compute_fits_file.clear();
        return;
    }
    const auto version = measurement_table::cuda_versions();
    std::vector<std::vector<std::string>> kept;   // another CUDA's lines, kept as they are
    // (the line of most observations wins: each holds all its fit's sums so far, and two stages ending
    // together may append theirs in either order)
    std::map<ComputeFitKey, double> counts;
    for (const auto& fields : measurement_table::read(file)) {
        if (fields.size() < 2 || (fields[0] != "fit" && fields[0] != "operator")) continue;
        if (fields[1] != version) { kept.push_back(fields); continue; }
        try {
            if (fields[0] == "fit" && fields.size() == 10) {
                const auto work2 = number(fields[5]), calls2 = number(fields[6]), cross = number(fields[7]),
                    work_time = number(fields[8]), calls_time = number(fields[9]);
                // (a count is a whole number: written by to_string, anything else is a damaged line)
                std::size_t used = 0;
                const bool digits = !fields[4].empty() && std::isdigit(static_cast<unsigned char>(fields[4][0]));
                const auto whole = digits ? std::stoull(fields[4], &used) : 0ull;
                const std::optional<double> n = digits && used == fields[4].size() && whole >= 1
                    ? std::optional<double>(static_cast<double>(whole)) : std::nullopt;
                if (!work2 || !calls2 || !cross || !work_time || !calls_time || !n) continue;
                // AN EARLIER RUN'S FIT COUNTS AS ONE OBSERVATION: its sums are
                // divided by its count, which leaves its answer exactly as it was
                // and weighs it as one stage. A restart starts from what was
                // measured, and this run's own stages outweigh it from the second
                // on: a deploy that changed a stage's speed is learned at once,
                // never against all that came before it.
                auto& count = counts[{fields[2], fields[3]}];
                if (*n < count) continue;
                count = *n;
                ComputeFit fit;
                fit.n = 1;
                fit.work2 = *work2 / *n; fit.calls2 = *calls2 / *n; fit.cross = *cross / *n;
                fit.work_time = *work_time / *n; fit.calls_time = *calls_time / *n;
                compute_fits[{fields[2], fields[3]}] = fit;
            } else if (fields[0] == "operator" && fields.size() == 4) {
                const auto ms = number(fields[3]);
                if (ms && *ms > 0.0) operator_priors[fields[2]] = *ms;
            }
        } catch (const std::exception&) {}
    }
    // (one line per measurement of this CUDA left, the latest)
    auto lines = std::move(kept);
    const auto other = lines.size();
    for (const auto& [model, ms] : operator_priors) lines.push_back(operator_line(model, ms));
    for (const auto& [key, fit] : compute_fits) lines.push_back(fit_line(key, fit));
    // (a table left uncompacted would hold an earlier run's long fit, and the line of most
    // observations wins: this run then keeps its fits in memory only)
    if (!measurement_table::rewrite(file, lines, "compute-fits")) compute_fits_file.clear();
    spdlog::info("[compute-fits] table {}: {} stage compute fits, {} operator priors{}", file.string(),
                 compute_fits.size(), operator_priors.size(),
                 other ? ", " + std::to_string(other) + " lines for another CUDA kept" : std::string{});
}

std::vector<ComponentTransferDemand> Stage::cached_component_transfer_demand(
    const std::string& key,
    const std::function<std::vector<ComponentTransferDemand>()>& builder) const {
    std::lock_guard lock(transfer_demand_mu_);
    if (transfer_demand_key_ != key) {
        auto built = builder();
        transfer_demand_cache_ = std::move(built);
        transfer_demand_key_ = key;
        known_transfer_demands_.clear();
    }
    return transfer_demand_cache_;
}

std::vector<ComponentTransferDemand> Stage::known_component_transfer_demand(int cuda_index) const {
    std::lock_guard lock(transfer_demand_mu_);
    const auto found = known_transfer_demands_.find(cuda_index);
    return found == known_transfer_demands_.end() ? std::vector<ComponentTransferDemand>{} : found->second;
}

std::shared_ptr<const ComponentDemandSnapshot> capture_component_demand(const Stage& candidate) {
    // Families without declarations must not pay for a queue walk merely
    // because another family opted into demand-aware transfer pricing.
    if (candidate.component_transfer_demand().empty()) return {};
    auto snapshot = std::make_shared<ComponentDemandSnapshot>();
    snapshot->entries = WorkQueue::instance().unfinished_component_consumers();
    for (auto& entry : snapshot->entries)
        entry.components = entry.stage->component_transfer_demand();
    std::erase_if(snapshot->entries, [](const auto& entry) { return entry.components.empty(); });
    return snapshot;
}

std::vector<StageResourcePlan> Stage::resource_plans(
    const Gpu&, const std::vector<torch::Tensor>&) const {
    return {};
}

namespace {
thread_local bool plan_worker = false;
thread_local bool plan_no_trace = false;
thread_local DeferredPlanChecks* deferred_checks = nullptr;
}
PlanWorkerScope::PlanWorkerScope() : previous_(plan_worker) { plan_worker = true; }
PlanWorkerScope::~PlanWorkerScope() { plan_worker = previous_; }
bool PlanWorkerScope::active() { return plan_worker; }

namespace {
thread_local bool plan_ahead = false;
}
PlanAheadScope::PlanAheadScope(bool ahead) : previous_(plan_ahead) { plan_ahead = ahead; }
PlanAheadScope::~PlanAheadScope() { plan_ahead = previous_; }
bool PlanAheadScope::active() { return plan_ahead; }

PlanNoTraceScope::PlanNoTraceScope() : previous_(plan_no_trace) { plan_no_trace = true; }
PlanNoTraceScope::~PlanNoTraceScope() { plan_no_trace = previous_; }
bool PlanNoTraceScope::active() { return plan_no_trace; }

namespace {
thread_local PlanBook* plan_book_recording = nullptr;
thread_local const PlanBook* plan_book_reading = nullptr;
}  // namespace
PlanBookRecording::PlanBookRecording(PlanBook& book) : previous_(plan_book_recording) { plan_book_recording = &book; }
PlanBookRecording::~PlanBookRecording() { plan_book_recording = previous_; }
PlanBook* PlanBookRecording::current() { return plan_book_recording; }
PlanBookReading::PlanBookReading(const PlanBook* book) : previous_(plan_book_reading) { plan_book_reading = book; }
PlanBookReading::~PlanBookReading() { plan_book_reading = previous_; }
const PlanBook* PlanBookReading::current() { return plan_book_reading; }

DeferredPlanChecks::DeferredPlanChecks() : previous_(deferred_checks) { deferred_checks = this; }
DeferredPlanChecks::~DeferredPlanChecks() {
    deferred_checks = previous_;
    for (const auto& due : due_) {
        try {
            if (due.abandon) due.abandon();
        } catch (...) {}
    }
}
DeferredPlanChecks* DeferredPlanChecks::current() noexcept { return deferred_checks; }
DeferredPlanChecks::Carried::Carried(DeferredPlanChecks* checks) : previous_(deferred_checks) {
    deferred_checks = checks;
}
DeferredPlanChecks::Carried::~Carried() { deferred_checks = previous_; }
bool DeferredPlanChecks::note(const std::string& key, std::uint64_t generation, std::function<void()> abandon) {
    if (running()) return false;
    std::lock_guard lock(mu_);
    due_.push_back({key, generation, std::move(abandon)});
    return true;
}
bool DeferredPlanChecks::take(const std::string& key, std::uint64_t generation) {
    if (!running()) return false;
    std::lock_guard lock(mu_);
    const auto noted = std::ranges::find_if(due_, [&](const Due& due) {
        return due.key == key && due.generation == generation;
    });
    if (noted == due_.end()) return false;
    due_.erase(noted);
    return true;
}
void DeferredPlanChecks::run(const std::function<void()>& replay) {
    if (empty()) return;
    // (this scope is the thread's current one again for the replay, inline checks and all)
    auto* const outer = deferred_checks;
    deferred_checks = this;
    running_ = true;
    try {
        replay();
    } catch (const std::exception& error) {
        spdlog::warn("[resource-template] a deferred check's replay failed; its plans are kept unchecked: {}",
                     error.what());
    } catch (...) {
        spdlog::warn("[resource-template] a deferred check's replay failed; its plans are kept unchecked");
    }
    running_ = false;
    deferred_checks = outer;
}

std::vector<StageResourcePlan> shared_model_plans(std::string_view family, const std::string& op,
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card, const ModelPlanShape& shape,
    const ModelPlanBuilder& builder, bool memoize) {
    return plan::plan_stage(shared_model_request(family, op, prepared, card, shape, builder, memoize));
}

plan::PlanRequest shared_model_request(std::string_view family, const std::string& op,
    const std::shared_ptr<ModelBase>& prepared, const Gpu& card, const ModelPlanShape& shape,
    ModelPlanBuilder builder, bool memoize) {
    if (!prepared) throw std::logic_error("a standalone model's plan requires its prepared model");
    const auto key = prepared->key();
    const auto master = prepared->plan_master();
    if (!master) throw std::logic_error("a standalone model's plan requires its prepared master");
    const auto workspace = fb::FbCudaAllocator::instance().workspace_grant(card.cuda_index());
    plan::PlanRequest request{plan::PlanKey(family, op, card.cuda_index(), workspace)};
    request.memoize = memoize;
    request.alignment = 512;   // (its builders' own scopes: MetaAllocationTraceScope(512, true))
    request.graph_pool = true;
    // The master's layout: every builder restores its module from it (its contents, and the model's key, are
    // the components finish attaches per job). Two checkpoints of one architecture share their plans.
    request.key.layout("model", plan::layout_of(master));
    std::vector<plan::PlanSize> sizes;
    bool symbols = false;
    for (const auto& size : shape) {
        if (size.modulus > 0) {
            sizes.push_back(request.size(size.name, size.value, size.modulus));
            symbols = true;
        } else {
            request.key.count(size.name, size.value);
            sizes.push_back({-1, size.value});
        }
        request.detail += (request.detail.empty() ? "" : " ") + size.name + "=" + std::to_string(size.value);
    }
    // (a size of 0 or 1 is a key count even when asked as a symbol: PlanRequest::size)
    // Always a template, with no symbol too (a model whose sizes are all key counts: birefnet): a compiled
    // trace answered by evaluation, its operators prepared again from its uses, and kept on disk, as the
    // SDXL text encoder's is. (Exact-tier plans have no program to prepare operators from and are not
    // stored: such a model was traced again after every restart.) The key's flag keeps its meaning.
    request.templated = true;
    request.key.flag("sized_by_symbols", symbols && !request.symbols.empty());
    // (the drafts' plans, the request's own, alive with it: several requests may be traced at once)
    request.trace = [builder = std::move(builder), sizes, workspace,
                     traced = std::make_shared<std::deque<StageResourcePlan>>()](std::span<const plan::Dim> values) {
        traced->clear();   // (each trace of the request from nothing)
        std::vector<plan::Dim> dims;
        for (const auto& size : sizes) dims.push_back(size.in(values));
        auto built = builder(workspace, dims, *traced);
        for (auto& draft : built) {
            draft.plan.prepared_models.clear();
            draft.plan.retained_components.clear();
        }
        return built;
    };
    request.finish = [prepared, key](std::vector<StageResourcePlan>& plans) {
        for (auto& plan : plans) {
            plan.prepared_models = {prepared};
            plan.retained_components = {key};
        }
    };
    return request;
}

namespace {
// The plan class of every GenerateParams field (design §5.6, P1a), in the struct's order. Exactly one of:
//   Key        a typed key field (its type says how: a string a choice, a number a count, a float a real, a
//              picture its presence, a picture list its count and each presence, a name list its count and
//              names' digest);
//   Size       a size a templated family takes as a symbol (PlanRequest::size): keyed only when `sizes`,
//              else only whether it is set;
//   Irrelevant the request key need not hold it: the reason beside it. This key serves the families that
//              key the job itself (Anima and MOSS, image_family_resource_plan.cpp), which key what such a
//              field selects from their prepared bundle, LoRAs and prompt (key_source, key_loras,
//              key_anima_text, key_moss_text); H3, LTX and SDXL key their own requests.
// Its third column is the field's read group (ParamGroup, E32): who consumes it, so a stage step keys only the
// groups it reads (stage_param_reads); None exactly for an Irrelevant field (checked below).
// The list is checked against the struct below: every name is a field, no name twice, and as many entries as
// the struct has fields (aggregate_fields). A field added to GenerateParams does not compile until it is
// classed here.
#define FB_GENERATE_PARAMS_PLAN(X)                                                                         \
    /* the asking namespace: which files the names resolve to, never a shape (they are keyed as files) */  \
    X(ns, Irrelevant, None)                                                                                 \
    /* the prompt text: each family keys its prepared prompts (token counts; a template's symbols) */      \
    X(positive_prompt, Irrelevant, None) X(negative_prompt, Irrelevant, None)                              \
    /* the files chosen: the families key the prepared models' layouts (and their own content keys) */    \
    X(model, Irrelevant, None) X(model_sha256, Irrelevant, None) X(vae_override, Irrelevant, None)        \
    X(vae_dtype, Key, Vae)                                                                                  \
    X(text_encoder_override, Irrelevant, None)                                                             \
    X(fbcache_override, Key, Guidance)                                                                      \
    /* the LoRA names: resolved_loras are keyed by the families (plan::key_loras: their layouts) */        \
    X(loras, Irrelevant, None)                                                                              \
    X(embeddings, Key, Prompt)                                                                              \
    /* the embeddings' vectors: selected by `embeddings`, keyed above */                                   \
    X(embedding_vectors, Irrelevant, None)                                                                  \
    X(resolved_loras, Irrelevant, None)                                                                     \
    /* the per-attempt preparation handoff: each family keys what its plans read of it */                  \
    X(prepared_sdxl, Irrelevant, None) X(prepared_inpaint, Irrelevant, None)                               \
    X(prepared_anima_image, Irrelevant, None) X(prepared_prompts, Irrelevant, None)                        \
    X(prepared_host, Irrelevant, None)                                                                      \
    X(width, Size, Canvas) X(height, Size, Canvas)                                                          \
    X(frames, Key, Video) X(fps, Key, Video) X(video_cq, Key, Video) X(flow_shift, Key, Schedule)          \
    X(passes, Key, Guidance) X(refine_steps, Key, Guidance) X(refine_sigma, Key, Guidance)                 \
    X(steps, Key, Schedule) X(cfg_scale, Key, Guidance)                                                     \
    /* the seeds: the noise's values, never its shape (the variation's strength is keyed) */               \
    X(seed, Irrelevant, None) X(subseed, Irrelevant, None)                                                  \
    X(subseed_strength, Key, Noise) X(regional_mode, Key, Guidance) X(regional_base_ratio, Key, Guidance)  \
    X(init_image, Key, Sources) X(end_image, Key, Sources) X(ref_images, Key, Sources)                     \
    X(ref_max_edge, Key, Sources) X(denoising_strength, Key, Schedule)                                     \
    X(init_mask, Key, Mask) X(inpaint_fill, Key, Mask) X(mask_blur, Key, Mask)                             \
    X(inpaint_full_res, Key, Mask) X(inpaint_full_res_padding, Key, Mask) X(mask_invert, Key, Mask)        \
    X(soft_inpainting, Key, Mask) X(soft_mask_blend_power, Key, Mask) X(soft_mask_blend_scale, Key, Mask)  \
    X(soft_inpaint_detail_preservation, Key, Mask) X(soft_composite_mask_influence, Key, Mask)             \
    X(soft_composite_difference_threshold, Key, Mask) X(soft_composite_difference_contrast, Key, Mask)     \
    X(vae_tile_size, Key, Vae) X(vae_tile_overlap, Key, Vae) X(vae_tile_batch, Key, Vae)                   \
    X(vae_enc_tile_batch, Key, Vae) X(upscale_tile_batch, Key, Upscale)                                    \
    X(hires_upscale, Key, Canvas) X(hires_width, Size, Canvas) X(hires_height, Size, Canvas)                \
    X(hires_steps, Key, Schedule) X(hires_denoise, Key, Schedule) X(hires_upscaler, Key, Upscale)          \
    X(cache_interval, Key, Guidance) X(cache_branch_id, Key, Guidance)                                     \
    X(hires_cache_interval, Key, Guidance) X(prediction, Key, Guidance) X(zsnr, Key, Guidance)             \
    X(sampler, Word, Schedule) X(sampler_word, Word, Schedule) X(scheduler, Word, Schedule)                \
    X(scheduler_word, Word, Schedule)

// Word: a parsed vocabulary and the word it was given as, keyed together by key_word (below).
enum class ParamPlan { Key, Size, Word, Irrelevant };
// (an Irrelevant field has no reader, group None; every other field names the group that reads it)
#define FB_PARAM_GROUP_CHECK(name, how, group)                                                              \
    static_assert((ParamPlan::how == ParamPlan::Irrelevant) == (ParamGroup::group == ParamGroup::None),     \
                  #name ": an Irrelevant field's group is None, and only an Irrelevant field's");
FB_GENERATE_PARAMS_PLAN(FB_PARAM_GROUP_CHECK)
#undef FB_PARAM_GROUP_CHECK

#define FB_PARAM_NAME(name, how, group) std::string_view{#name},
constexpr std::string_view kGenerateParamNames[] = {FB_GENERATE_PARAMS_PLAN(FB_PARAM_NAME)};
#undef FB_PARAM_NAME
constexpr bool names_distinct() {
    for (std::size_t i = 0; i < std::size(kGenerateParamNames); ++i)
        for (std::size_t j = i + 1; j < std::size(kGenerateParamNames); ++j)
            if (kGenerateParamNames[i] == kGenerateParamNames[j]) return false;
    return true;
}
static_assert(names_distinct(), "FB_GENERATE_PARAMS_PLAN names a field twice");
static_assert(std::size(kGenerateParamNames) == aggregate_fields<GenerateParams>,
              "a GenerateParams field has no plan class: add it to FB_GENERATE_PARAMS_PLAN");

// A key field, by its type.
void key_param(plan::PlanKey& key, std::string_view name, const std::string& v) { key.choice(name, v); }
void key_param(plan::PlanKey& key, std::string_view name, float v) { key.real(name, static_cast<double>(v)); }
template <class T>
    requires(std::is_integral_v<T> || std::is_enum_v<T>)
void key_param(plan::PlanKey& key, std::string_view name, T v) { key.count(name, static_cast<std::int64_t>(v)); }
void key_param(plan::PlanKey& key, std::string_view name, const EncodedImageBytes& v) { key.flag(name, !v.empty()); }
// A sampler or schedule as one text: its canonical word, else the word no vocabulary names, else `unnamed`'s.
// (Unnamed and the named default are one key, as they were when the request carried the default's text. The
// defaults are the k-diffusion families': SDXL's Euler a with Karras; Anima and MOSS also run Euler a unnamed,
// and their schedule's default is keyed by `unnamed` alike. H3 and LTX key their own reading in their plans.)
template <class T>
void key_word(plan::PlanKey& key, std::string_view name, const std::optional<T>& value, const std::string& word,
              T unnamed) {
    key.choice(name, std::string(value ? to_string(*value) : !word.empty() ? word.c_str() : to_string(unnamed)));
}
void key_param(plan::PlanKey& key, std::string_view name, const std::vector<EncodedImageBytes>& v) {
    key.count(name, static_cast<std::int64_t>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) key.flag(std::string(name) + "." + std::to_string(i), !v[i].empty());
}
void key_param(plan::PlanKey& key, std::string_view name, const std::vector<std::string>& v) {
    // (names select contents: free text, their digest)
    key.count(name, static_cast<std::int64_t>(v.size()));
    ContentDigest names;
    for (const auto& n : v) names.field(n);
    key.digest(std::string(name) + ".names", names.finish());
}
// One field by its class (a template, so an irrelevant field's type is never asked to be keyed).
template <ParamPlan How, class T>
void key_field(plan::PlanKey& key, std::string_view name, const T& value, bool sizes) {
    if constexpr (How == ParamPlan::Key) {
        key_param(key, name, value);
    } else if constexpr (How == ParamPlan::Size) {
        static_assert(std::is_same_v<T, int>, "a Size field is a pixel count");
        if (sizes) key.count(name, value);
        else key.flag(std::string(name) + ".set", value > 0);
    }
}
}  // namespace

void key_generate_request(plan::PlanKey& key, const GenerateParams& r, bool sizes, ParamReads reads) {
    key.flag("sizes", sizes);
#define FB_PARAM_KEY(name, how, group) \
    if (reads.has(ParamGroup::group)) key_field<ParamPlan::how>(key, #name, r.name, sizes);
    FB_GENERATE_PARAMS_PLAN(FB_PARAM_KEY)
#undef FB_PARAM_KEY
    if (reads.has(ParamGroup::Schedule)) {
        key_word(key, "sampler", r.sampler, r.sampler_word, Sampler::EulerA);
        key_word(key, "scheduler", r.scheduler, r.scheduler_word, SigmaScheduler::Karras);
    }
}
#undef FB_GENERATE_PARAMS_PLAN

ParamReads stage_param_reads(StageStep step) {
    using G = ParamGroup;
    const auto canvas = ParamReads{} | G::Canvas;
    switch (step) {
        // (the prepared prompts and the text factors only: MOSS's stage_text_encode)
        case StageStep::TextEncode: return ParamReads{} | G::Prompt;
        // (the noise at the canvas and its variation, a source's encode, the mask's fill and blur, the first sigma)
        case StageStep::InitLatent: return canvas | G::Sources | G::Mask | G::Schedule | G::Noise | G::Vae;
        // (the source and mask at the canvas; a decode's "only masked" paste reads the mask's blur and box)
        case StageStep::InpaintEncode:
        case StageStep::VaeDecode:
        case StageStep::VaeDecodeFinal: return canvas | G::Sources | G::Mask | G::Vae;
        // (the hires picture's encode and the hires pass's first sigma)
        case StageStep::HiresEncode: return canvas | G::Schedule | G::Vae;
        case StageStep::HiresLatent: return canvas | G::Schedule;
        // (a source or reference picture at its own size, and its encode)
        case StageStep::EnhanceSource:
        case StageStep::EnhanceEncode:
        case StageStep::RefEncode: return canvas | G::Sources | G::Vae;
        default: return ParamReads::all();
    }
}

void key_schedule(plan::PlanKey& key, const std::string& name, const std::vector<std::pair<int, std::size_t>>& entries) {
    key.count(name, static_cast<std::int64_t>(entries.size()));
    for (std::size_t i = 0; i < entries.size(); ++i)
        key.count(name + "." + std::to_string(i) + ".end", entries[i].first)
           .count(name + "." + std::to_string(i) + ".prompt", static_cast<std::int64_t>(entries[i].second));
}

namespace {
const Dispatcher& planning_dispatcher() {
    const auto* dispatcher = dispatcher_for_generate();
    if (!dispatcher) throw std::logic_error("resource planning has no dispatcher configuration");
    return *dispatcher;
}
}  // namespace

GpuConfig card_gpu_config(const Gpu& card) {
    if (card.lane_indices().empty())
        throw std::logic_error("cuda:" + std::to_string(card.cuda_index()) + " has no lane configuration");
    return planning_dispatcher().gpu_config(card.lane_indices().front());
}

int card_vae_tile_batch(const Gpu& card) {
    return eff_vae_tile_batch(card_gpu_config(card), planning_dispatcher().defaults());
}

std::size_t card_ring_granule(const Gpu& card) {
    const auto* arena = card.arena();
    return arena ? std::max<std::size_t>(1, arena->granule()) : 1;
}

StreamingDepths card_streaming_depths(const Gpu& card, int family_ceiling) {
    const auto granule = card_ring_granule(card);
    if (const int forced = runtime_tuning().prefetch_depth_override; forced > 0) return {forced, true, granule};
    // (a card's 0, the old "auto", names no ceiling: the family's or [defaults]' then)
    if (const auto own = card_gpu_config(card).prefetch_depth; own && *own > 0) return {*own, false, granule};
    return {std::max(1, family_ceiling > 0 ? family_ceiling : planning_dispatcher().defaults().prefetch_depth), false,
            granule};
}

int vae_tile_batch_limit(const GenerateParams& request, const Gpu& card, bool encode) {
    if (encode && request.vae_enc_tile_batch > 0) return request.vae_enc_tile_batch;
    if (request.vae_tile_batch > 0) return request.vae_tile_batch;
    return card_vae_tile_batch(card);
}

std::size_t streaming_ring_bytes(const std::vector<StreamingLayoutPlan>& layouts, int depth, std::size_t granule) {
    if (depth < 1) throw std::logic_error("a streaming ring needs a prefetch depth");
    if (granule == 0) throw std::logic_error("a streaming ring needs its card's granule");
    std::size_t bytes = 0;
    for (const auto& layout : layouts) {
        const auto span = checked_resource_mul(aligned_device_tensor_bytes(layout.entry_bytes),
                                               static_cast<std::size_t>(depth + 1));
        const auto whole = checked_resource_mul(checked_resource_add(span, granule - 1) / granule, granule);
        // (and one granule more where the card funds granules: a span that does not start on a granule covers one
        //  beyond its bytes; a card funding bytes, granule 1, has no edge)
        bytes = checked_resource_add(bytes, granule > 1 ? checked_resource_add(whole, granule) : whole);
    }
    return bytes;
}

void stream_blocks(StageResourcePlan& plan, int depth, std::size_t ring_granule,
                   std::vector<StreamingLayoutPlan> layouts, std::size_t block_storage, std::size_t block_upload) {
    if (block_storage > plan.resident_weights_bytes || block_upload > plan.initial_h2d_bytes)
        throw std::logic_error("streamed blocks exceed the resident representation of " + plan.representation);
    plan.streamed = true;
    plan.prefetch_depth = depth;
    plan.resident_weights_bytes -= block_storage;
    plan.initial_h2d_bytes -= block_upload;
    plan.h2d_bytes_per_forward = block_upload;
    plan.streaming_ring_bytes = streaming_ring_bytes(layouts, depth, ring_granule);
    plan.streaming_layouts = std::move(layouts);
}

std::vector<TileCandidate> tile_candidates(const std::vector<int>& tiles, int maximum_batch) {
    std::vector<TileCandidate> candidates;
    for (const int tile : tiles)
        for (int batch = tile ? std::max(1, maximum_batch) : 1;; batch = std::max(1, batch / 2)) {
            candidates.push_back({tile, batch});
            if (batch == 1) break;
        }
    return candidates;
}

std::vector<int> vae_tile_ladder(const GenerateParams& request, int width, int height, int minimum) {
    if (request.vae_tile_size > 0) return {request.vae_tile_size};
    const int latent_w = std::max(1, (width > 0 ? width : request.width) / 8);
    const int latent_h = std::max(1, (height > 0 ? height : request.height) / 8);
    std::vector<int> tiles{0};
    for (const int tile : tile_ladder(std::max(latent_w, latent_h), minimum)) tiles.push_back(tile);
    return tiles;
}

void Stage::probe_resource_plans(const Gpu& card, const std::vector<torch::Tensor>& inputs,
                                 const plan::PlanProbe&) const {
    (void)resource_plans(card, inputs);
}

std::vector<StageResourcePlan> Stage::resource_plans_for_inputs(
    const Gpu& card, const std::vector<torch::Tensor>& inputs, const plan::PlanProbe* probe) const {
    auto* arena = fb::FbCudaAllocator::instance().arena(card.cuda_index());
    TORCH_CHECK(arena, "stage resource planning requires a managed physical device");
    auto device_claim = arena->device_claim();
    FB_CHECK_REASON(device_claim, ::foxburrow::ErrorReason::CardUnavailable,
                    "stage resource planning device is unavailable");
    // A fresh planning thread has no current context (attach_cuda_thread).
    // Preserve the normal guard's restoration when a context already exists.
    TORCH_CHECK(attach_cuda_thread(card.cuda_index()), "could not query stage planning CUDA context");
    const c10::cuda::CUDAGuard device(card.device());
    C10_CUDA_CHECK(cudaSetDevice(card.cuda_index()));
    // (each input's layout as it arrives on this stage's device: fb::input_layout)
    std::vector<at::Device> arrival;
    for (std::size_t i = 0; i < inputs.size(); ++i) arrival.push_back(input_device(card, i));
    const fb::PlanInputArrival arriving(inputs, arrival);
    if (probe) {
        const plan::PlanProbeScope probing(probe);
        probe_resource_plans(card, inputs, *probe);
        return {};
    }
    auto plans = [&] {
        if (PlanNoTraceScope::active()) {
            // (each key the plan cache no longer remembers answered from this card's book, if a worker built
            // that key here: PlanBook; never a trace on this thread)
            std::shared_ptr<const PlanBook> book;
            {
                std::lock_guard lk(plan_mu_);
                if (const auto found = plan_books_.find(card.cuda_index()); found != plan_books_.end())
                    book = found->second;
            }
            const PlanBookReading reading(book.get());
            return resource_plans(card, inputs);
        }
        if (!PlanWorkerScope::active()) return resource_plans(card, inputs);
        auto book = std::make_shared<PlanBook>();
        std::vector<StageResourcePlan> built;
        {
            const PlanBookRecording recording(*book);
            built = resource_plans(card, inputs);
        }
        std::shared_ptr<const PlanBook> replaced;   // (let go after the lock)
        std::lock_guard lk(plan_mu_);
        auto& slot = plan_books_[card.cuda_index()];
        // (a training segment's replay made ahead adds to the book the current build answers from)
        if (ahead_plan_replay() && slot)
            for (const auto& [key, answer] : slot->answers) book->answers.emplace(key, answer);
        replaced = std::exchange(slot, std::move(book));
        return built;
    }();
    std::unordered_set<const void*> retained;
    std::size_t retained_bytes = 0, copy_bytes = 0;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto& input = inputs[index];
        if (!input.defined() || input.numel() == 0) continue;
        if (input.device() == card.device()) {
            const auto storage = input.storage();
            if (retained.insert(storage.unsafeGetStorageImpl()).second)
                retained_bytes = checked_resource_add(retained_bytes, aligned_device_tensor_bytes(storage.nbytes()));
        } else if (input_device(card, index) == card.device()) {
            // Distinct bus inputs may be separate views of one source. Each
            // migration produces its own contiguous destination tensor.
            copy_bytes = checked_resource_add(copy_bytes, aligned_device_tensor_bytes(input.nbytes()));
        }
    }
    const auto demands = component_transfer_demand();
    // The code this op's first run on the card will make the driver load, kept
    // free by admission as external bytes (lazy native code:
    // native_kernel_residency.hpp). Nothing once the op has run here. (A tag
    // stage is never planned: it commits its seat's plan, Gpu::claim_tag_stage.)
    const auto native_code = native_code_forecast(card.cuda_index(), op());
    const auto placeable = card.placeable_vram();
    for (auto& plan : plans) {
        if (!demands.empty()) {
            // A complete single-component declaration can turn its minimum
            // future forward bound into the actual committed branch count.
            if (demands.size() != 1)
                throw std::logic_error("multi-component transfer plans require explicit per-component counts");
            plan.component_transfers = demands;
            auto& component = plan.component_transfers.front();
            component.forwards = plan.forward_count;
            component.minimum_forward_bound = false;
            if ((!plan.streamed && component.resident_upload_bytes != plan.initial_h2d_bytes)
                || (plan.streamed && component.streamed_forward_bytes != plan.h2d_bytes_per_forward))
                throw std::logic_error("component transfer declaration differs from executable representation");
        }
        plan.retained_input_bytes = checked_resource_add(plan.retained_input_bytes, retained_bytes);
        plan.input_copy_bytes = checked_resource_add(plan.input_copy_bytes, copy_bytes);
        // The first run's code room, after everything of the stage's own is in
        // the plan (its inputs too), and never more than the card has beside
        // that: placement calls a card able to hold a stage by its own bytes
        // (structural_bytes), and what it calls able an idle card must admit.
        // A plan that fills the card so gets less room than the forecast, and
        // its first run's code loads into the driver fence the boot seal keeps
        // outside the budget (main.cpp), as every load did before a table
        // existed; the charge after the stage takes it from the budget.
        const auto own = plan.total_bytes();
        const auto code = placeable == 0 ? native_code
            : std::min(native_code, placeable > own ? placeable - own : std::size_t{0});
        plan.external_bytes = checked_resource_add(plan.external_bytes, code);
        plan.first_run_code_bytes = code;
    }
    if (!demands.empty() && !plans.empty()) {
        std::vector<ComponentTransferDemand> known;
        for (const auto& plan : plans) {
            if (!plan.complete) continue;
            for (const auto& component : plan.component_transfers) {
                const auto found = std::find_if(known.begin(), known.end(), [&](const auto& prior) {
                    return prior.resident_key == component.resident_key && prior.copy_lane == component.copy_lane;
                });
                if (found == known.end()) known.push_back(component);
                else {
                    // Alternative tile geometries may execute different
                    // counts. Until commitment, retain the measured minimum
                    // across those executable alternatives, explicitly bounded.
                    found->minimum_forward_bound |= component.minimum_forward_bound
                        || found->forwards != component.forwards;
                    found->forwards = std::min(found->forwards, component.forwards);
                }
            }
        }
        std::lock_guard lock(transfer_demand_mu_);
        known_transfer_demands_[card.cuda_index()] = std::move(known);
    }
    // THE TAGGER COMES FIRST: a training stage is offered only the plans that
    // fit its card beside the card's tagger (train_stages.cpp). Here, where
    // every stage's plans pass with their final totals, so that no training
    // stage, present or future, is planned around it.
    if (sched_class_ == SchedulingClass::Train)
        plans = training_plans_beside_tagger(*this, card, std::move(plans));
    return plans;
}

void observe_stage_resource_cost(int device, const StageResourcePlan& plan,
                                 double elapsed_compute_ms) {
    if (!(elapsed_compute_ms > 0.0) || !std::isfinite(elapsed_compute_ms) ||
        plan.compute_operations < 0.0 || !std::isfinite(plan.compute_operations) ||
        (!(plan.compute_operations > 0.0) && !plan.operator_invocations)) return;
    const double work = plan.compute_operations / 1e9;
    const double calls = static_cast<double>(plan.operator_invocations);
    const auto key = compute_fit_key(device, plan.representation);
    // (written once the lock is let go: the scheduler prices plans under it)
    std::vector<std::vector<std::string>> lines;
    std::filesystem::path file;
    std::unique_lock lock(compute_fit_mu);
    file = compute_fits_file;
    // A plan that runs captured graphs counts one invocation for a whole
    // replayed step: thousands of launches. That is no price of an operator.
    // (As the first observation on a card it was the card's only one, 125 ms
    // an operator, and every plan there was priced by it until an ordinary
    // stage finished.)
    if (calls > 0.0 && !plan.graph_storage_bytes) {
        const auto per_operator = elapsed_compute_ms / calls;
        // (a minimum carried across deploys forever would never rise again: see operators_measured)
        auto& [seen, fastest] = operators_measured[key.first];
        fastest = seen ? std::min(fastest, per_operator) : per_operator;
        ++seen;
        const auto [found, fresh] = operator_priors.try_emplace(key.first, per_operator);
        const double wanted = seen >= 2 ? fastest : std::min(found->second, per_operator);
        if (fresh || wanted != found->second) {
            found->second = wanted;
            lines.push_back(operator_line(key.first, wanted));
        }
    }
    auto& fit = compute_fits[key];
    ++fit.n;
    fit.work2 += work * work;
    fit.calls2 += calls * calls;
    fit.cross += work * calls;
    fit.work_time += work * elapsed_compute_ms;
    fit.calls_time += calls * elapsed_compute_ms;
    // Kept at the 1st, 2nd, 4th, 8th... observation: a line for each doubling of
    // what is known, so the file grows by the logarithm of the stages run. (A
    // restart reads the latest as one observation: configure_compute_fits.)
    if (std::has_single_bit(fit.n)) lines.push_back(fit_line(key, fit));
    lock.unlock();
    for (const auto& line : lines) measurement_table::append(file, line, "compute-fits");
}

double stage_compute_cost_ms(const Gpu& card, const StageResourcePlan& plan) {
    const double work = std::max(0.0, plan.compute_operations) / 1e9;
    const double calls = static_cast<double>(plan.operator_invocations);
    std::optional<double> operator_ms;
    double estimate = std::numeric_limits<double>::quiet_NaN();
    {
        std::lock_guard lock(compute_fit_mu);
        const auto key = compute_fit_key(card.cuda_index(), plan.representation);
        if (const auto prior = operator_priors.find(key.first); prior != operator_priors.end())
            operator_ms = prior->second;
        const auto found = compute_fits.find(key);
        if (found != compute_fits.end()) {
            const auto& fit = found->second;
            const double determinant = fit.work2 * fit.calls2 - fit.cross * fit.cross;
            // (independent geometries, beyond rounding: identical observations
            // leave a determinant of a few ulps, which a machine-epsilon test
            // passed about one time in five, and then two coefficients drawn
            // from rounding priced every other geometry)
            if (determinant > 1e-9 * fit.work2 * fit.calls2) {
                double arithmetic = (fit.work_time * fit.calls2 - fit.calls_time * fit.cross) / determinant;
                double dispatch = (fit.calls_time * fit.work2 - fit.work_time * fit.cross) / determinant;
                if (arithmetic < 0.0) { arithmetic = 0.0; dispatch = fit.calls_time / fit.calls2; }
                if (dispatch < 0.0) { dispatch = 0.0; arithmetic = fit.work_time / fit.work2; }
                estimate = arithmetic * work + dispatch * calls;
            } else if (fit.work2 > 0.0 && fit.calls2 > 0.0) {
                // One observed work/call ratio cannot distinguish arithmetic
                // from per-operator service cost. Treating it as all arithmetic
                // makes tiny tiles look cheap despite their repeated launches.
                // These are the two nonnegative endpoint fits; their maximum
                // bounds the unidentifiable model using only measured costs.
                // Independent geometries enable the two-term fit above.
                estimate = std::max(fit.work_time / fit.work2 * work,
                                    fit.calls_time / fit.calls2 * calls);
            } else if (fit.work2 > 0.0) estimate = fit.work_time / fit.work2 * work;
            else if (fit.calls2 > 0.0) estimate = fit.calls_time / fit.calls2 * calls;
        }
        if (std::isnan(estimate)) {
            const auto prior = arithmetic_priors.find(card.cuda_index());
            if (prior != arithmetic_priors.end()) estimate = work * prior->second;
        }
    }
    if (!(work > 0.0) && std::isnan(estimate)) estimate = std::max(0.0, plan.compute_ms);
    else if (std::isnan(estimate)) {
        // Hardware arithmetic is only a cold cost prior. Without a completed
        // operator observation, launch/service cost remains explicitly unknown.
        int clock_khz = 0;
        const auto status = cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, card.cuda_index());
        if (status != cudaSuccess || clock_khz <= 0)
            return std::numeric_limits<double>::infinity();
        const double operations_per_second = static_cast<double>(card.properties().multiProcessorCount)
            * clock_khz * 1000.0 * 128.0 * 2.0;
        const double milliseconds_per_gigaflop = 1e12 / operations_per_second;
        {
            std::lock_guard lock(compute_fit_mu);
            arithmetic_priors[card.cuda_index()] = milliseconds_per_gigaflop;
        }
        estimate = work * milliseconds_per_gigaflop;
    }
    // Service observations already include arithmetic and host dispatch, so
    // max avoids counting that work twice while refusing free repeated calls.
    double result = operator_ms ? std::max(estimate, calls * *operator_ms) : estimate;
    const auto floor_from = [&](const std::string& name) {
        if (name.empty() || name == plan.representation) return;
        bool measured_reference = false;
        {
            std::lock_guard lock(compute_fit_mu);
            measured_reference = compute_fits.count(compute_fit_key(card.cuda_index(), name)) != 0;
        }
        if (!measured_reference) return;
        StageResourcePlan reference;
        reference.representation = name;
        reference.compute_operations = plan.compute_operations;
        reference.operator_invocations = plan.operator_invocations;
        reference.compute_ms = plan.compute_ms;
        // Operators, geometry, precision, and invocation count are copied
        // unchanged. Only the storage/load strategy differs. Do not add
        // this prediction to the streamed fit: both describe the same math.
        result = std::max(result, stage_compute_cost_ms(card, reference));
    };
    floor_from(plan.compute_reference);
    for (const auto& name : plan.compute_floors) floor_from(name);
    return result;
}

double stage_transfer_cost_ms(const Gpu& card, std::size_t bytes) {
    if (!bytes) return 0.0;
    const auto& topology = PcieTopology::instance();
    const int device = card.cuda_index();
    const double ceiling = topology.leaf_ceiling_bpms(device);
    const double observed = broker_instance().switch_raw_low(topology.switch_of(device));
    const double bandwidth = observed > 0.0
        ? (ceiling > 0.0 ? std::min(observed, ceiling) : observed) : ceiling;
    if (!(bandwidth > 0.0) || !std::isfinite(bandwidth))
        return std::numeric_limits<double>::infinity();
    return static_cast<double>(bytes) / bandwidth;
}

// How many queued stages still need this resident on the card (0 without a count).
static int upcoming_uses_of(const ResidentComponent& row, const UpcomingComponentUses* upcoming) {
    if (!upcoming || !row.payload.valid()) return 0;
    const auto found = upcoming->find(row.payload);
    return found == upcoming->end() ? 0 : found->second;
}

double stage_eviction_cost_ms(const Gpu& card, std::size_t bytes,
    const std::unordered_set<std::uint64_t>& protected_tokens, bool stage_pins_released,
    const UpcomingComponentUses* upcoming) {
    if (!bytes) return 0.0;
    struct Option { std::size_t bytes; double cost; };
    std::vector<Option> frontier{{0, 0.0}};
    const double now_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    for (const auto& row : card.residency_snapshot()) {
        // A stage pin is skipped unless the caller prices the moment after
        // every running peer has finished (see select_stage_resource_plan).
        if (!row.bytes || row.policy_pinned || protected_tokens.count(row.token)
            || (row.pinned && !stage_pins_released))
            continue;
        const double reload = stage_transfer_cost_ms(card, row.bytes);
        const double demand = broker_instance().heat_bias_ms(row.label, now_ms, false);
        // A stage already queued for this resident (a job's hires pass after its base) reloads it
        // if it goes: one measured reload each, on top of this eviction's own.
        const double cost = reload * (1 + upcoming_uses_of(row, upcoming)) + std::max(0.0, demand);
        const auto count = frontier.size();
        for (std::size_t i = 0; i < count; ++i) {
            if (frontier[i].bytes == bytes) continue;
            const auto freed = std::min(bytes,
                checked_resource_add(frontier[i].bytes, row.bytes));
            frontier.push_back({freed, frontier[i].cost + cost});
        }
        // Exact Pareto reduction: an option freeing at least as much for no
        // greater cost dominates the other for every remaining resident.
        std::sort(frontier.begin(), frontier.end(), [](const auto& a, const auto& b) {
            return a.bytes != b.bytes ? a.bytes > b.bytes : a.cost < b.cost;
        });
        double cheapest = std::numeric_limits<double>::infinity();
        std::size_t kept = 0;
        for (const auto& option : frontier) {
            if (option.cost < cheapest) {
                cheapest = option.cost;
                frontier[kept++] = option;
            }
        }
        frontier.resize(kept);
    }
    double cost = std::numeric_limits<double>::infinity();
    for (const auto& option : frontier)
        if (option.bytes >= bytes) cost = std::min(cost, option.cost);
    return cost;
}

std::optional<StagePlanSelection> select_stage_resource_plan(const Gpu& card,
    const std::vector<StageResourcePlan>& alternatives,
    int copy_lane,
    const std::unordered_set<std::uint64_t>& protected_tokens,
    bool consider_peer_completion, const ComponentDemandSnapshot* demand,
    const std::string& stage_id, const UpcomingComponentUses* upcoming_given,
    const std::shared_ptr<const std::string>& credited_execution) {
    auto* arena = fb::FbCudaAllocator::instance().arena(card.cuda_index());
    if (!arena) return std::nullopt;
    StagePlanSelection best;
    best.total_cost_ms = std::numeric_limits<double>::infinity();
    bool found = false;
    bool priced_operators;
    {
        std::lock_guard lock(compute_fit_mu);
        priced_operators = operator_priors.count(card_type(card.cuda_index())) != 0;
    }
    const auto residency = card.residency_snapshot();
    // The queued stages' certain next uses of this card's residents, counted once per decision
    // (by the caller when it prices several lanes or alternatives).
    const auto upcoming_own = upcoming_given ? UpcomingComponentUses{}
                                             : WorkQueue::instance().upcoming_component_uses(card, stage_id);
    const auto& upcoming = upcoming_given ? *upcoming_given : upcoming_own;
    // Resolve each row's physical references at most once for this decision.
    // Tiling and streaming alternatives often name the same component dozens
    // of times. Keep this snapshot local: actual claim admission still checks
    // allocation identity/generation against the current arena state.
    using AllocationRefs = std::vector<fb::VmmSpace::SharedAllocation>;
    std::vector<std::optional<AllocationRefs>> physical_refs(residency.size());
    const auto refs_for_row = [&](std::size_t index) -> const AllocationRefs& {
        auto& refs = physical_refs[index];
        if (!refs) {
            const auto& row = residency[index];
            refs = residency_of(card.cuda_index()).allocation_refs(row.token, row.payload);
        }
        return *refs;
    };
    struct PendingDemand {
        std::size_t stream_bytes = 0, consumers = 0;
        bool minimum_bound = false;
    };
    std::unordered_map<ContentKey, PendingDemand, ContentKeyHash> pending;
    // Queue ownership was captured once before card scoring. Index only this
    // card's eligible consumers once, not once per tiling/streaming candidate.
    if (demand) for (const auto& entry : demand->entries) {
        if (entry.stage->id() == stage_id) continue;
        const auto state = entry.stage->state();
        if (state != StageState::Pending && state != StageState::Ready
            && state != StageState::Assigned) continue;
        const auto owner_state = entry.owner->state();
        if (owner_state == JobState::Done || owner_state == JobState::Failed
            || owner_state == JobState::Cancelled) continue;
        const auto scheduling = entry.owner->scheduling_snapshot();
        const auto allowed_lane = [&](int lane) {
            return (!scheduling.pinned_gpu || *scheduling.pinned_gpu == lane)
                && (entry.assigned_lane < 0 || entry.assigned_lane == lane)
                && gpu_stage_allowed(lane, *entry.stage);
        };
        if (std::none_of(card.lane_indices().begin(), card.lane_indices().end(), allowed_lane)) continue;
        if (card.max_output_edge() > 0
            && entry.stage->footprint_edge() > static_cast<std::size_t>(card.max_output_edge())) continue;
        // Committed work cannot change representation. Its streaming uploads
        // are not avoidable by this choice, and resident producers are priced
        // separately below. Neither belongs in flexible future demand.
        if (entry.stage->committed_resource_plan(card.cuda_index())) continue;
        const auto known = entry.stage->known_component_transfer_demand(card.cuda_index());
        const auto& components = known.empty() ? entry.components : known;
        for (const auto& component : components) {
            if (!component.resident_key.valid() || !component.resident_allowed
                || (component.copy_lane >= 0 && component.copy_lane != copy_lane)) continue;
            auto& sum = pending[component.resident_key];
            sum.stream_bytes = checked_resource_add(sum.stream_bytes,
                checked_resource_mul(component.streamed_forward_bytes, component.forwards));
            ++sum.consumers;
            sum.minimum_bound |= component.minimum_forward_bound;
        }
    }
    std::unordered_map<ComponentPayloadHash, double> producer_waits;
    for (const auto& producer : card.component_producer_quotes()) {
        if (producer.stage == stage_id || !producer.payload.valid()
            || (producer.copy_lane >= 0 && producer.copy_lane != copy_lane)) continue;
        auto [position, inserted] = producer_waits.emplace(producer.payload,
                                                          producer.remaining_upload_ms);
        if (!inserted) position->second = std::min(position->second, producer.remaining_upload_ms);
    }
    std::unordered_map<ContentKey, bool, ContentKeyHash> resident_components;
    for (const auto& alternative : alternatives) for (const auto& component : alternative.component_transfers) {
        if (resident_components.count(component.resident_key)) continue;
        bool present = false;
        for (std::size_t row_index = 0; row_index < residency.size(); ++row_index) {
            const auto& row = residency[row_index];
            if (row.payload == component.resident_key.hash && row.bytes > 0
                && (row.copy_lane < 0 || row.copy_lane == copy_lane)
                && !refs_for_row(row_index).empty()) {
                present = true;
                break;
            }
        }
        resident_components.emplace(component.resident_key, present);
    }
    const auto peers = consider_peer_completion && priced_operators
        ? card.stage_completion_quotes() : std::vector<Gpu::StageCompletionQuote>{};
    for (std::size_t index = 0; index < alternatives.size(); ++index) {
        const auto& plan = alternatives[index];
        if (!plan.complete) continue;
        std::vector<fb::VmmSpace::SharedAllocation> allocations;
        auto protected_here = protected_tokens;
        for (const auto& key : plan.retained_components) {
            if (!key.valid()) continue;
            for (std::size_t row_index = 0; row_index < residency.size(); ++row_index) {
                const auto& row = residency[row_index];
                if (!row.payload.valid() || row.payload != key.hash) continue;
                if (row.copy_lane >= 0 && row.copy_lane != copy_lane) continue;
                const auto& refs = refs_for_row(row_index);
                if (refs.empty()) continue;
                allocations.insert(allocations.end(), refs.begin(), refs.end());
                protected_here.insert(row.token);
                break;
            }
        }
        // Phase exclusions are mandatory even when the card has spare space.
        // Price them once and remove them from the optional eviction market.
        std::size_t mandatory_bytes = 0;
        double mandatory_cost = 0.0;
        bool phase_blocked = false;
        const double now_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        for (const auto& row : residency) {
            if (std::find(plan.required_absent_subkinds.begin(),
                          plan.required_absent_subkinds.end(), row.subkind)
                == plan.required_absent_subkinds.end()) continue;
            if (row.pinned || row.policy_pinned || protected_here.count(row.token)) {
                phase_blocked = true;
                break;
            }
            mandatory_bytes = checked_resource_add(mandatory_bytes, row.bytes);
            mandatory_cost += stage_transfer_cost_ms(card, row.bytes) * (1 + upcoming_uses_of(row, &upcoming))
                + std::max(0.0, broker_instance().heat_bias_ms(row.label, now_ms, false));
            protected_here.insert(row.token);
        }
        // A completion quote cannot promise release of a conflicting cache
        // owner. Retry from actual residency after that owner has finished.
        if (phase_blocked) continue;
        const fb::VmmSpace::ExecutionBudget budget{{plan.durable_bytes(), plan.workspace_bytes(), plan.external_bytes}};
        const double compute_cost = stage_compute_cost_ms(card, plan);
        const auto transferred = plan.h2d_bytes();
        std::vector<std::shared_ptr<const std::string>> completed;
        // (a claim already held FOR these plans -- an encode's hold -- is not counted against them)
        if (credited_execution) completed.push_back(credited_execution);
        for (std::size_t future = 0; future <= peers.size(); ++future) {
            const double wait = future ? peers[future - 1].remaining_ms : 0.0;
            if (future) completed.push_back(peers[future - 1].execution);
            const auto projected = arena->project_execution(budget, allocations, completed);
            if (!projected.valid) continue;
            const auto shared = std::min(projected.shared_bytes, plan.resident_weights_bytes);
            const auto deficit = projected.deficit_bytes > mandatory_bytes
                ? projected.deficit_bytes - mandatory_bytes : 0;
            auto evict_cost = stage_eviction_cost_ms(card, deficit, protected_here,
                                                     /*stage_pins_released=*/false, &upcoming);
            // STAGE PINS ARE TEMPORARY. A row a running peer has pinned is not
            // evictable now, but once every peer has finished (the last
            // completion candidate) every stage pin is released and the row
            // is ordinary evictable weight. Pricing it as unevictable made the
            // resident plan INFINITE whenever peers held another model, and
            // the selector fell through to a streamed alternative it should
            // never prefer (sucrose 2026-09-21 23:07: a 4.9 GB SDXL UNet on a
            // 32 GB card streamed for 47 s while two lanes ran another UNet).
            // Policy pins (tagger pools) are permanent and stay excluded.
            if (!std::isfinite(evict_cost) && deficit && future == peers.size() && !peers.empty()) {
                std::unordered_set<std::uint64_t> after_peers = protected_tokens;
                for (const auto& row : residency)
                    if (row.policy_pinned) after_peers.insert(row.token);
                for (const auto& key : plan.retained_components)
                    for (const auto& row : residency)
                        if (key.valid() && row.payload.valid() && row.payload == key.hash) after_peers.insert(row.token);
                evict_cost = stage_eviction_cost_ms(card, deficit, after_peers,
                                                    /*stage_pins_released=*/true, &upcoming);
            }
            // A released execution can remain physically charged until its CUDA
            // fence retires. Those bytes are reclaimable by the claim path's one
            // bounded settle, but they are not resident rows and therefore cannot
            // appear in stage_eviction_cost_ms. Treating that gap as infinity
            // discarded structurally fitting resident plans and selected block
            // streaming after the preceding stage had already released its pool.
            if (!std::isfinite(evict_cost) && deficit) {
                std::size_t resident_reclaimable = 0;
                for (const auto& row : residency) {
                    if (!row.bytes || row.pinned || row.policy_pinned
                        || protected_here.count(row.token)) continue;
                    resident_reclaimable = checked_resource_add(resident_reclaimable, row.bytes);
                }
                const auto immediate = std::min(deficit, resident_reclaimable);
                const auto unsettled = checked_resource_add(arena->pending_free_bytes(),
                                                            arena->fenced_slot_bytes());
                if (deficit - immediate <= unsettled)
                    evict_cost = stage_eviction_cost_ms(card, immediate, protected_here,
                                                        /*stage_pins_released=*/false, &upcoming);
            }
            evict_cost += mandatory_cost;
            const auto warm_credit = std::min(shared, plan.initial_h2d_bytes);
            std::size_t transfer_bytes = transferred - warm_credit;
            double demand_h2d = 0.0, producer_wait = 0.0;
            std::size_t demand_consumers = 0;
            bool minimum_bound = false;
            for (const auto& component : plan.component_transfers) {
                const bool resident_present = resident_components.at(component.resident_key);
                const auto producer = producer_waits.find(component.resident_key.hash);
                if (!plan.streamed && !resident_present && producer != producer_waits.end()) {
                    // This is only single-flight transfer pricing. The full
                    // cold execution budget remains charged until publication.
                    transfer_bytes -= std::min(transfer_bytes, component.resident_upload_bytes);
                    producer_wait = std::max(producer_wait, producer->second);
                }
                const auto found = pending.find(component.resident_key);
                if (found == pending.end()) continue;
                demand_consumers += found->second.consumers;
                minimum_bound |= found->second.minimum_bound;
                if (plan.streamed && !resident_present && producer == producer_waits.end()) {
                    // Future consumers may stream independently or upload one
                    // reusable resident. Price the smaller aggregate movement;
                    // a resident current candidate already pays that upload.
                    demand_h2d += stage_transfer_cost_ms(card,
                        std::min(found->second.stream_bytes, component.resident_upload_bytes));
                }
            }
            const double transfer = stage_transfer_cost_ms(card, transfer_bytes);
            const double cost = std::max(wait, producer_wait) + compute_cost + transfer + evict_cost + demand_h2d;
            if (!std::isfinite(cost)) continue;
            const bool equal_simpler = cost == best.total_cost_ms &&
                std::pair{plan.streamed, plan.tiled()} < std::pair{best.plan.streamed, best.plan.tiled()};
            // With no successful device observation there is no launch price.
            // Compare known movement cost, then the amount of unpriced operator
            // work, then arithmetic. This can choose tiling to avoid reloads, but
            // cannot choose thousands of free launches over a fitting full stage.
            const auto cold_order = std::tuple{transfer + evict_cost + demand_h2d + std::max(wait, producer_wait),
                plan.operator_invocations, compute_cost};
            const auto best_cold_order = std::tuple{best.transfer_cost_ms + best.eviction_cost_ms
                    + best.demand_h2d_ms + std::max(best.completion_wait_ms, best.producer_wait_ms),
                best.plan.operator_invocations, best.plan.compute_ms};
            const bool better = priced_operators ? cost < best.total_cost_ms : cold_order < best_cold_order;
            const bool equal = priced_operators ? cost == best.total_cost_ms : cold_order == best_cold_order;
            if (!found || better || (equal && equal_simpler)) {
                best = {plan, cost, checked_resource_add(deficit, mandatory_bytes),
                        index, shared, transfer, evict_cost, wait, demand_h2d, producer_wait,
                        demand_consumers, minimum_bound};
                best.plan.compute_ms = compute_cost;
                found = true;
            }
        }
    }
    if (found && !priced_operators && best.plan.operator_invocations)
        spdlog::debug("[stage-cost] dev={} representation={} operator_service=unknown calls={} "
                      "known_movement_ms={} arithmetic_ms={}", card.cuda_index(), best.plan.representation,
                      best.plan.operator_invocations, best.transfer_cost_ms + best.eviction_cost_ms,
                      best.plan.compute_ms);
    return found ? std::optional<StagePlanSelection>(std::move(best)) : std::nullopt;
}

namespace {
thread_local std::string current_plan_stage_op;
}
StageResourcePlanScope::StageResourcePlanScope(std::shared_ptr<const StageResourcePlan> plan, std::string stage_op)
    : previous_(std::move(current_plan)), previous_op_(std::move(current_plan_stage_op)) {
    current_plan = std::move(plan);
    current_plan_stage_op = std::move(stage_op);
}
StageResourcePlanScope::~StageResourcePlanScope() {
    current_plan = std::move(previous_);
    current_plan_stage_op = std::move(previous_op_);
}
std::shared_ptr<const StageResourcePlan> StageResourcePlanScope::current() { return current_plan; }
const std::string& StageResourcePlanScope::current_stage_op() { return current_plan_stage_op; }

}  // namespace foxburrow
