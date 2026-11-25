// MOSS-Image pipeline (moss_pipeline.hpp).
//
// Reference: OpenMOSS pipeline_moss_image.py (the release pipeline) and
// ComfyUI's native MOSS support. The structure is Anima's: prepared host masters
// in the model pools, content-addressed per-card component stores, stage
// methods that run identically on a card and on the Meta device, and resource
// plans that are an exact Meta replay of those methods.

#include "foxburrow/moss_pipeline.hpp"

#include "foxburrow/block_prefetcher.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/component_model.hpp"
#include "foxburrow/dispatcher.hpp"
#include "foxburrow/dtype.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/esrgan_common.hpp"
#include "foxburrow/versioned_file_cache.hpp"
#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/inpaint_common.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/moss_dit.hpp"
#include "foxburrow/moss_int8_layout.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/prepared_generate_model.hpp"
#include "foxburrow/qwen35_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_bus.hpp"
#include "foxburrow/stage_kind.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae_tile_selector.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/job.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <charconv>
#include <c10/util/ScopeExit.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <thread>
#include <nlohmann/json.hpp>
#include <cctype>
#include <chrono>
#include <cmath>
#include <future>
#include <random>
#include <sstream>
#include <unordered_map>
#include <mutex>
#include <sys/stat.h>
#include <set>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <tuple>
#include <unistd.h>
#include <unordered_set>

namespace foxburrow {

// ---- settings ----------------------------------------------------------------

namespace {
std::mutex g_settings_mu;
MossSettings g_settings;
constexpr std::int64_t kMaxPromptTokens = 4096;
constexpr int kLatentStride = 16;        // pixels per latent cell (VAE /8, then the 2x2 patch)
constexpr int kMossMinVaeTile = 32;      // smallest VAE tile, in /8 latent units (256 px)
}

void set_moss_settings(MossSettings settings) {
    std::lock_guard lock(g_settings_mu);
    g_settings = std::move(settings);
}

MossSettings moss_settings() {
    std::lock_guard lock(g_settings_mu);
    return g_settings;
}

std::filesystem::path moss_path(const std::string& relative) {
    const auto& settings = moss_settings();
    if (settings.dir.empty()) throw std::runtime_error("MOSS: [dirs] moss is not configured");
    return settings.dir / relative;
}

bool moss_distill_available() {
    const auto& settings = moss_settings();
    if (settings.dir.empty() || settings.distill_dir.empty() || settings.distill_suffix.empty()) return false;
    const auto dir = settings.dir / settings.distill_dir;
    return std::filesystem::exists(dir / "lora.safetensors") &&
           std::filesystem::exists(dir / "time_embedding.safetensors") &&
           std::filesystem::exists(dir / "dataspace.safetensors");
}

int moss_baked_steps(const ModelSource& dit) {
    const auto& meta = dit.metadata();
    const auto it = meta.find("foxburrow_moss_steps");
    if (it == meta.end()) return 0;
    int steps = 0;
    const auto* end = it->second.data() + it->second.size();
    if (std::from_chars(it->second.data(), end, steps).ptr != end || steps < 1 || steps > 64)
        throw std::runtime_error("MOSS: " + dit.path().filename().string() + " names an invalid foxburrow_moss_steps '" +
                                 it->second + "'");
    return steps;
}

std::optional<int> moss_offered_steps(const std::filesystem::path& dit) {
    // Asked on every status frame (the ops advertisement) and inventory: a
    // successful read is kept per file until its device, inode, size or
    // modification time changes. A failed read is never kept (it may be
    // passing: an I/O error, a file being copied in) and is read again next
    // time, but reported once per version of the file, not per frame.
    struct Version {
        dev_t device = 0;
        ino_t inode = 0;
        off_t size = 0;
        std::int64_t modified_ns = 0;
        bool operator==(const Version&) const = default;
    };
    struct stat st {};
    Version version;
    const bool versioned = ::stat(dit.c_str(), &st) == 0;
    if (versioned)
        version = Version{st.st_dev, st.st_ino, st.st_size,
                          static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec};
    static std::mutex mu;
    static std::unordered_map<std::string, std::pair<Version, int>> known;
    static std::unordered_map<std::string, Version> reported;
    const auto key = dit.string();
    if (versioned) {
        std::lock_guard lock(mu);
        if (const auto it = known.find(key); it != known.end() && it->second.first == version)
            return it->second.second;
    }
    try {
        const int steps = moss_baked_steps(ModelSource(dit));
        std::lock_guard lock(mu);
        // (kept only under a real version: a file that could not be stat'ed
        // is read again next time)
        if (versioned) known[key] = {version, steps};
        else known.erase(key);
        reported.erase(key);
        return steps;
    } catch (const std::exception& error) {
        bool report = false;
        {
            std::lock_guard lock(mu);
            known.erase(key);
            const auto it = reported.find(key);
            report = it == reported.end() || !(it->second == version);
            reported[key] = version;
        }
        if (report) spdlog::warn("moss: {} is not offered: {}", dit.filename().string(), error.what());
        return std::nullopt;
    }
}

bool moss_variant_offered(const std::filesystem::path& dit) {
    if (!moss_distill_available()) return false;
    const auto steps = moss_offered_steps(dit);
    return steps && *steps == 0;
}

std::string moss_distilled_base(const std::string& name) {
    const auto suffix = moss_settings().distill_suffix;
    if (suffix.empty() || name.size() <= suffix.size()) return {};
    // Case-insensitive, as checkpoint names are matched elsewhere.
    for (std::size_t i = 0; i < suffix.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(name[name.size() - suffix.size() + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i])))
            return {};
    return name.substr(0, name.size() - suffix.size());
}

std::shared_ptr<const Qwen3Tokenizer> moss_tokenizer() {
    static std::mutex mutex;
    static std::shared_ptr<const Qwen3Tokenizer> cached;
    static std::filesystem::path cached_path;
    static std::optional<FileVersion> cached_version;
    const auto path = moss_path(moss_settings().tokenizer);
    const auto version = FileVersion::read(path);
    if (!version) throw std::runtime_error("MOSS tokenizer file is unavailable: " + path.string());
    std::lock_guard lock(mutex);
    if (cached && cached_path == path && cached_version == version) return cached;
    auto tokenizer = std::make_shared<Qwen3Tokenizer>(Qwen3Tokenizer::load(path, version));
    cached_path = path; cached_version = version; cached = std::move(tokenizer);
    return cached;
}

const MossDistillSpace& moss_distill_space() {
    static std::mutex mutex;
    static std::optional<MossDistillSpace> cached;
    std::lock_guard lock(mutex);
    if (cached) return *cached;
    const auto path = moss_path(moss_settings().distill_dir) / "dataspace.safetensors";
    const auto file = SafetensorsFile::open(path);
    MossDistillSpace space;
    space.mix = file->materialize("latent_mix.Q").to(torch::kFloat32).clone();
    const auto codes = file->materialize("step_codes").to(torch::kFloat32).contiguous();
    for (int64_t i = 0; i < codes.numel(); ++i) space.step_codes.push_back(codes.data_ptr<float>()[i]);
    if (space.mix.sizes() != at::IntArrayRef({128, 128}) || space.step_codes.empty())
        throw std::runtime_error("MOSS distillation data space has unexpected geometry");
    cached = std::move(space);
    return *cached;
}

// ---- schedules ------------------------------------------------------------------

namespace {
bool distilled_request(const GenerateParams& req) {
    return req.prepared_host && static_cast<bool>(req.prepared_host->bundle.moss_distill_time);
}

// The release scheduler (MOSSImageScheduler.set_timesteps): the shift-5 grid,
// each sigma snapped to the nearest point of the 1000-step training grid,
// duplicates removed, then the terminal 0. In float32, as torch computes it.
std::vector<float> release_sigmas(int steps) {
    constexpr int kTrain = 1000;
    const float shift = 5.0f;
    const auto linspace = [](float start, float end, int count) {
        // torch.linspace: start + i*step for the first half, end - (n-1-i)*step after.
        std::vector<float> out(static_cast<std::size_t>(count));
        if (count == 1) { out[0] = start; return out; }
        const float step = (end - start) / static_cast<float>(count - 1);
        const int halfway = count / 2;
        for (int i = 0; i < count; ++i)
            out[static_cast<std::size_t>(i)] = i < halfway ? start + step * static_cast<float>(i)
                                                           : end - step * static_cast<float>(count - 1 - i);
        return out;
    };
    const auto grid = [&](int count, float s) {
        const float lower = s / (static_cast<float>(kTrain) + s - 1.0f);
        auto values = linspace(1.0f, lower, count);
        for (auto& v : values) v = s * v / (1.0f + (s - 1.0f) * v);
        return values;
    };
    auto sigmas = grid(steps, shift);
    auto training = grid(kTrain, 1.0f);
    std::reverse(training.begin(), training.end());          // ascending
    std::vector<float> snapped;
    for (const float sigma : sigmas) {
        const auto upper_it = std::lower_bound(training.begin(), training.end(), sigma);
        int upper = std::min<int>(static_cast<int>(upper_it - training.begin()), kTrain - 1);
        int lower = std::max(upper - 1, 0);
        const int nearest = std::abs(sigma - training[static_cast<std::size_t>(lower)]) <=
                            std::abs(training[static_cast<std::size_t>(upper)] - sigma) ? lower : upper;
        const float value = training[static_cast<std::size_t>(nearest)];
        if (snapped.empty() || snapped.back() != value) snapped.push_back(value);
    }
    snapped.push_back(0.0f);
    return snapped;
}

std::vector<double> truncate_schedule(std::vector<double> sig, float strength) {
    // Forge t_enc, as SDXL/Anima: strength 1 keeps the whole schedule.
    const float s = std::clamp(strength, 0.0f, 1.0f);
    const int count = static_cast<int>(sig.size());
    const int steps = count - 1;
    const int t_enc = static_cast<int>(std::min(s, 0.999f) * static_cast<float>(steps));
    const int start = std::clamp(steps - t_enc - 1, 0, count - 1);
    sig.erase(sig.begin(), sig.begin() + start);
    return sig;
}

// A baked distilled DiT's step count, from the prepared text every stage shares
// (each stage holds its own copy of the request, unaltered).
int fixed_steps_of(const GenerateParams& req) {
    return req.prepared_host && req.prepared_host->moss_text ? req.prepared_host->moss_text->fixed_steps : 0;
}

int requested_steps(const GenerateParams& req, bool hires) {
    // A baked distilled DiT runs its own steps in every pass (base, hires, enhance).
    if (const int fixed = fixed_steps_of(req); fixed > 0) return fixed;
    if (hires) return req.hires_steps > 0 ? req.hires_steps : (req.steps > 0 ? req.steps : 50);
    return req.steps > 0 ? req.steps : 50;
}

// The guidance scale and sampler a request runs at: a baked distilled DiT
// runs CFG 1 and Euler, as it was distilled.
float moss_cfg(const GenerateParams& req) { return fixed_steps_of(req) > 0 ? 1.0f : req.cfg_scale; }
std::string moss_sampler(const GenerateParams& req) { return fixed_steps_of(req) > 0 ? "euler" : req.sampler; }
}  // namespace

std::vector<double> moss_schedule(const GenerateParams& req, bool hires) {
    const auto floats = release_sigmas(std::max(1, requested_steps(req, hires)));
    std::vector<double> sig(floats.begin(), floats.end());
    if (hires) return truncate_schedule(std::move(sig), req.hires_denoise);
    if (!req.init_image.empty()) return truncate_schedule(std::move(sig), req.denoising_strength);
    return sig;
}

// ---- prompt preparation -------------------------------------------------------

std::shared_ptr<const PreparedMossText> prepare_moss_text(const GenerateParams& req,
                                                          const Qwen3Tokenizer& tokenizer, bool distilled,
                                                          int fixed_steps) {
    auto result = std::make_shared<PreparedMossText>();
    result->fixed_steps = fixed_steps;
    std::unordered_map<std::string, std::size_t> indices;
    const auto prefix = tokenizer.encode("<|im_start|>user\n");
    const auto suffix = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n");
    const auto add = [&](const std::string& prompt) -> std::size_t {
        if (const auto found = indices.find(prompt); found != indices.end()) return found->second;
        PreparedMossPrompt tokens;
        tokens.text = prompt;
        // A1111 emphasis: each weighted run tokenised on its own (the BPE never
        // merges across a weight boundary), its tokens' attention logits
        // biased by log(weight). An unweighted prompt is one run: exactly the
        // release's tokenisation of the templated prompt.
        auto fragments = parse_attention(prompt);
        std::vector<PromptFragment> runs;
        for (auto& fragment : fragments) {
            if (fragment.text == "BREAK") fragment.text = " ";
            if (fragment.text.empty()) continue;
            runs.push_back(std::move(fragment));
        }
        // The template trims the user turn: drop leading/trailing whitespace of the whole.
        const auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
        while (!runs.empty()) {
            auto& text = runs.front().text;
            std::size_t cut = 0;
            while (cut < text.size() && is_space(text[cut])) ++cut;
            text.erase(0, cut);
            if (!text.empty()) break;
            runs.erase(runs.begin());
        }
        while (!runs.empty()) {
            auto& text = runs.back().text;
            while (!text.empty() && is_space(text.back())) text.pop_back();
            if (!text.empty()) break;
            runs.pop_back();
        }
        const bool weighted = std::any_of(runs.begin(), runs.end(),
            [](const PromptFragment& run) { return std::abs(run.weight - 1.0f) > 1e-6f; });
        if (!weighted) {
            std::string content;
            for (const auto& run : runs) content += run.text;
            tokens.ids = tokenizer.encode(moss_prompt_template(content));
        } else {
            tokens.ids = prefix;
            tokens.bias.assign(prefix.size(), 0.0f);
            for (const auto& run : runs) {
                const auto ids = tokenizer.encode(run.text);
                const float bias = std::log(std::max(run.weight, 1e-4f));
                tokens.ids.insert(tokens.ids.end(), ids.begin(), ids.end());
                tokens.bias.insert(tokens.bias.end(), ids.size(), bias);
            }
            tokens.ids.insert(tokens.ids.end(), suffix.begin(), suffix.end());
            tokens.bias.insert(tokens.bias.end(), suffix.size(), 0.0f);
        }
        // The release truncates the templated prompt at 4096 tokens.
        if (static_cast<std::int64_t>(tokens.ids.size()) > kMaxPromptTokens) {
            tokens.ids.resize(kMaxPromptTokens);
            if (!tokens.bias.empty()) tokens.bias.resize(kMaxPromptTokens);
        }
        tokens.offset = result->tokens;
        result->tokens += static_cast<std::int64_t>(tokens.ids.size());
        const auto index = result->prompts.size();
        result->prompts.push_back(std::move(tokens));
        indices.emplace(prompt, index);
        return index;
    };
    if (detect_regional_keywords(req.positive_prompt))
        throw std::invalid_argument("invalid prompt: regional prompting (ADDCOL/ADDROW) is not supported by MOSS-Image");
    // The run-time distilled variant (distill_dir; off by default, superseded by
    // baked files) samples from pure noise: its data-space walk has no partial
    // schedule and no hires pass, so it cannot run those at all. Its step count
    // is enforced below, never refused (owner, 2026-11-24).
    if (distilled && !req.init_image.empty())
        throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant does not support img2img, enhance or inpaint");
    if (distilled && req.hires_upscale > 1.001f)
        throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant has no hires pass");
    result->positive = add(req.positive_prompt);
    result->negative = add(req.negative_prompt);
    const auto schedule = [&](int steps, PreparedMossSchedule& target) {
        target.steps = steps;
        const auto positive = parse_prompt_schedule(req.positive_prompt, steps);
        const auto negative = parse_prompt_schedule(req.negative_prompt, steps);
        if (positive.size() > 1 || negative.size() > 1) {
            for (const auto& entry : positive) target.positive.emplace_back(entry.end_at_step, add(entry.text));
            for (const auto& entry : negative) target.negative.emplace_back(entry.end_at_step, add(entry.text));
        }
    };
    // A baked file's request arrives with steps already set to its fixed count
    // (Dispatcher), so the schedule here is that count, shortened for img2img
    // exactly as the sampler walks it.
    const int base_steps = distilled && fixed_steps <= 0
        ? kMossDistillSteps
        : std::max(1, static_cast<int>(moss_schedule(req, false).size()) - 1);
    schedule(base_steps, result->base);
    if (req.hires_upscale > 1.001f)
        schedule(std::max(1, static_cast<int>(moss_schedule(req, true).size()) - 1), result->hires);
    const auto subprompts = parse_composable(req.positive_prompt);
    result->composable = subprompts.size() > 1;
    if (result->composable) {
        float sum = 0;
        for (const auto& prompt : subprompts) sum += prompt.weight;
        if (sum <= 0) sum = 1;
        for (const auto& prompt : subprompts)
            result->composable_prompts.emplace_back(prompt.weight / sum, add(prompt.text));
    }
    return result;
}

// ---- host masters ---------------------------------------------------------------

namespace {
// A module key's file tensor: the quantised buffers read the file's own names.
std::string file_key_for(const std::string& module_key) {
    static const std::pair<std::string_view, std::string_view> renames[] = {
        {".weight_int8_scale", ".weight_scale"}, {".weight_int8", ".weight"},
        {".weight_w4_schannel", ".weight_s_channel"}, {".weight_w4_srel", ".weight_s_rel"},
        {".weight_w4_codebook", ".weight_codebook"}, {".weight_w4", ".weight"}};
    for (const auto& [from, to] : renames)
        if (module_key.size() > from.size() && module_key.ends_with(from))
            return module_key.substr(0, module_key.size() - from.size()) + std::string(to);
    return module_key;
}

std::string dtype_of(const ModelSource& source, const std::string& key) {
    const auto entry = source.get(key);
    return entry ? entry->dtype : std::string{};
}

MossDitConfig dit_config_of(const ModelSource& source) {
    return MossDitConfig::from_names(source.keys(), dtype_of(source, "layers.0.proj.qkv.weight"));
}

Qwen35Config text_config_of(const ModelSource& source) {
    return Qwen35Config::from_names(source.keys(), [&](const std::string& key) { return dtype_of(source, key); });
}

MossDiT shape_dit(const MossDitConfig& config) {
    ShapeModuleConstructionScope shape;
    MossDiT model(config);
    model->prepare_int8_shell();
    model->sage = moss_settings().sage;
    return model;
}

Qwen35TextEncoder shape_text(const Qwen35Config& config) {
    ShapeModuleConstructionScope shape;
    Qwen35TextEncoder model(config);
    model->prepare_quantized_shell();
    return model;
}

// Every non-empty tensor of a shape module, by name.
std::vector<std::pair<std::string, torch::Tensor>> module_tensors(torch::nn::Module& module) {
    std::vector<std::pair<std::string, torch::Tensor>> out;
    for (const auto& kv : module.named_parameters(true))
        if (kv.value().defined() && kv.value().numel()) out.emplace_back(kv.key(), kv.value());
    for (const auto& kv : module.named_buffers(true))
        if (kv.value().defined() && kv.value().numel()) out.emplace_back(kv.key(), kv.value());
    return out;
}

ContentKey dit_master_key(const PreparedGenerateHost& prepared) {
    // The distilled variant shares this master: its time MLP and modulation
    // biases are a per-stage override (MossTimeOverride), not a second DiT.
    std::string identity = prepared.bundle.primary.content_tag() + ":moss-dit-master";
    return {ModelRef{ModelFamily::Moss, ModelSubkind::MossDit, prepared.label}, payload_hash_of(identity)};
}

ContentKey text_master_key(const PreparedGenerateHost& prepared) {
    return {ModelRef{ModelFamily::Moss, ModelSubkind::MossText, prepared.label},
            payload_hash_of(prepared.bundle.text_encoder.content_tag() + ":moss-text-master")};
}

// Whether a module tensor is an INT8 GEMM weight (read as [Kp, Np]).
bool gemm_int8_weight(const std::string& key, const torch::Tensor& like) {
    return key.ends_with(".weight_int8") && like.scalar_type() == torch::kInt8;
}

// A file with INT8 GEMM weights must be in the converted layout: nothing is
// rebuilt at load (owner, 2026-11-23). Checked at planning, before any read.
void require_converted_layout(const std::string& label, const ModelSource& source, torch::nn::Module& shape) {
    bool any = false;
    for (const auto& [key, like] : module_tensors(shape))
        if (gemm_int8_weight(key, like)) { any = true; break; }
    if (!any) return;
    const auto& meta = source.metadata();
    const auto it = meta.find(std::string(kMossInt8LayoutKey));
    if (it == meta.end() || it->second != kMossInt8LayoutValue)
        throw std::runtime_error("MOSS " + label + ": " + source.path().filename().string() +
                                 " is in the published INT8 layout; convert it once with "
                                 "moss_int8_layout (weights are never rebuilt at load)");
}

// Builds a master over the prepared source storage: every tensor ALIASES the
// source, the INT8 weights included (the converted file already stores the
// GEMM's [Kp, Np] layout). `pick` returns the (file, key) a module tensor
// comes from.
template <class Pick>
Weights alias_master(const std::string& label, torch::nn::Module& shape, Pick&& pick,
                     ModelPool::Preparation& preparation, std::size_t reserve_bytes = 0) {
    const auto tensors = module_tensors(shape);
    std::vector<SafetensorsFile*> files;
    for (const auto& [module_key, like] : tensors) {
        auto* file = pick(module_key).first;
        if (std::find(files.begin(), files.end(), file) == files.end()) files.push_back(file);
    }
    if (files.empty()) throw std::logic_error("MOSS " + label + ": empty master");
    std::vector<const void*> protected_sources;
    for (auto* file : files)
        file->for_each_host_alloc([&](const void* allocation, std::size_t, const void*) {
            protected_sources.push_back(allocation);
        });
    preparation.protect(protected_sources);
    // The pool requires every preparation to declare its new host storage:
    // none for the master itself, which aliases the file's own (a LoRA bake
    // built on it declares its own peak here).
    preparation.reserve(reserve_bytes);
    auto weights = std::make_unique<Weights>(label, "", c10::kBFloat16, files.front()->home_node());
    weights->set_storage_allocator(files.front()->storage_allocator());
    for (const auto& [module_key, like] : tensors) {
        auto [file, file_key] = pick(module_key);
        const auto entry = file->get(file_key);
        const auto stored = entry ? safetensors_dtype_to_torch(entry->dtype) : c10::kByte;
        if (gemm_int8_weight(module_key, like)) {
            const auto it = file->metadata().find(std::string(kMossInt8LayoutKey));
            if (it == file->metadata().end() || it->second != kMossInt8LayoutValue)
                throw std::runtime_error("MOSS " + label + ": " + file->path().filename().string() +
                                         " is in the published INT8 layout; convert it once with moss_int8_layout");
            if (!entry || stored != torch::kInt8)
                throw std::runtime_error("MOSS " + label + ": INT8 weight missing: " + file_key);
        }
        if (!entry || entry->shape != like.sizes().vec())
            throw std::runtime_error("MOSS " + label + ": tensor missing or of the wrong shape: " + file_key);
        auto tensor = file->materialize_ready(file_key, stored);
        weights->retain_storage(file->storage_for(tensor.const_data_ptr()));
        weights->insert(module_key, std::move(tensor));
    }
    return std::move(*weights);
}
}  // namespace

bool moss_bakes_dit_loras(const PreparedGenerateHost& prepared) {
    return !prepared.loras.empty() && !prepared.bundle.moss_distill_time;
}

// ---- LoRA bake -------------------------------------------------------------------
//
// A full DiT takes its LoRAs merged into its own weights, as SDXL does: the card
// that runs the DiT holds one DiT the size of the clean one, with no factors
// beside it (rank-384 factors for one FurryPlus were ~1.8 GB on the card at run
// time, which is what kept a 1152x1792 job off a 12 GB card).
//
// Merged on the GPU, as SDXL's bakes are, with the fewest PCIe crossings: the
// DiT's CPU storage preparation warms the clean master and the stack's factors
// and funds the baked master's host RAM. The job's DiT stage restores the clean
// DiT on its card, merges the stack into it module by module as it loads (only
// the factors cross; a stack larger than the card's free memory still merges,
// one module at a time), runs the job on that merged copy under the baked
// identity, and pulls the merged modules back to the funded host storage once.
// The baked master is a pool entry of its own (role Bake, "<label>#bake=<16
// hex>", so a config can give MOSS bakes their own small pool as it does
// SDXL's); later jobs with the stack load it from there. Every baked master is also written to the disk store ([moss]
// bake_dir), one file per stack, whose modification time is set on every use:
// a stack not in RAM is read back from there (no merge), and the store drops its
// least recently used files past [moss] bake_dir_gib.
//
// An INT8 ConvRot weight is stored rotated: W_rot = W R, R the normalised
// regular Hadamard per 256-column group (symmetric, R R = I), one fp32 scale per
// output row. The merge stays in that basis: W_rot + delta R, with delta = s B A
// rotated through A (r x K, cheap) rather than through the product. The row is
// then quantised again exactly as the file was: scale = row absmax / 127, round
// half to even, clamp to +-127 (kromoss: every row reaches 127). A bf16 linear
// takes the delta as it is.
namespace {
constexpr std::size_t kBakePlacement = 256;   // HostWeightSlab's placement alignment
std::size_t placed_bytes(std::size_t bytes) { return (bytes + kBakePlacement - 1) / kBakePlacement * kBakePlacement; }

struct MossBakeModule {
    std::string name;
    std::int64_t out = 0, in = 0;     // N, K: the true (unpadded) linear
    bool int8 = false, bias = false;
    std::size_t destination = 0;      // host bytes of its merged tensors
    std::size_t device = 0;           // card working set of its merge
};

std::vector<MossBakeModule> moss_bake_modules(torch::nn::Module& shape, const LoraFactorPlan& factors) {
    std::unordered_map<std::string, torch::Tensor> tensors;
    for (auto& [key, like] : module_tensors(shape)) tensors.emplace(key, like);
    const auto find = [&](const std::string& key) -> const torch::Tensor* {
        const auto it = tensors.find(key);
        return it == tensors.end() ? nullptr : &it->second;
    };
    std::vector<MossBakeModule> modules;
    for (const auto& listed : lora_factor_plan_modules(factors)) {
        MossBakeModule m;
        m.name = listed.module_name;
        m.in = listed.in_features;
        m.bias = listed.bias;
        if (find(m.name + ".weight_w4"))
            throw std::runtime_error("MOSS LoRA bake: " + m.name + " is a W4 weight, which a LoRA cannot be merged into");
        std::size_t weight_bytes = 0, scale_bytes = 0, bias_bytes = 0;
        if (const auto* q = find(m.name + ".weight_int8")) {
            const auto* scale = find(m.name + ".weight_int8_scale");
            if (!scale) throw std::logic_error("MOSS LoRA bake: " + m.name + " has an INT8 weight without its scale");
            m.int8 = true;
            m.out = scale->numel();
            if (q->dim() != 2 || q->size(0) != moss_int8_pad8(m.in) || q->size(1) != moss_int8_pad8(m.out))
                throw std::logic_error("MOSS LoRA bake: " + m.name + " is not the [Kp, Np] layout of its targets");
            if (m.in % int8cr::kGroupSize)
                throw std::logic_error("MOSS LoRA bake: " + m.name + " input width is not whole rotation groups");
            weight_bytes = static_cast<std::size_t>(q->numel());
            scale_bytes = scale->nbytes();
        } else if (const auto* w = find(m.name + ".weight")) {
            if (w->dim() != 2 || w->size(1) != m.in)
                throw std::logic_error("MOSS LoRA bake: " + m.name + " weight does not match its targets");
            m.out = w->size(0);
            weight_bytes = w->nbytes();
        } else {
            throw std::logic_error("MOSS LoRA bake: no DiT weight for LoRA target " + m.name);
        }
        if (m.bias) {
            const auto* b = find(m.name + ".bias");
            if (!b) throw std::runtime_error("MOSS LoRA bake: the LoRA changes the bias of " + m.name + ", which has none");
            bias_bytes = b->nbytes();
        }
        m.destination = placed_bytes(weight_bytes) + placed_bytes(scale_bytes) + placed_bytes(bias_bytes);
        // On the card, beside the resident DiT: the fp32 rows, the fp32 |rows|
        // the scale is reduced from, the int8 rows, every factor as uploaded
        // (at most fp32) and at fp32 rotated, the scale and bias at fp32.
        const auto cells = static_cast<std::size_t>(m.out) * static_cast<std::size_t>(m.in);
        m.device = cells * sizeof(float) * 2 + cells + listed.factor_fp32_bytes * 3
                 + scale_bytes * 2 + bias_bytes * 3 + static_cast<std::size_t>(m.out) * sizeof(float) * 2;
        modules.push_back(std::move(m));
    }
    return modules;
}

torch::Tensor rotate_rows(const torch::Tensor& x, std::int64_t in) {
    const auto& h = int8cr::hadamard_regular(int8cr::kGroupSize, x.device(), torch::kFloat32);
    const auto rows = x.to(torch::kFloat32).contiguous();
    return at::matmul(rows.reshape({rows.size(0), in / int8cr::kGroupSize, int8cr::kGroupSize}), h)
        .reshape({rows.size(0), in});
}

struct BakedModule { torch::Tensor weight, scale, bias; };

// One module of the resident DiT, merged in place on its card: the stack's
// factors for it are uploaded for the merge only, and nothing is copied back.
void merge_module(nn::LinearImpl& linear, const MossBakeModule& m,
                  const std::vector<const PreparedLoraFactor*>& records, torch::Device device) {
    const auto up = [&](const torch::Tensor& t) {
        return device.is_meta() ? t.to(device) : transfer_prepared_tensor(t, device);
    };
    torch::Tensor rows;   // [N, K] fp32, in the stored basis
    if (m.int8) {
        if (linear.weight_int8.dim() != 2 || linear.weight_int8.size(0) != moss_int8_pad8(m.in) ||
            linear.weight_int8.size(1) != moss_int8_pad8(m.out) || linear.weight_int8_scale.numel() != m.out)
            throw std::logic_error("MOSS LoRA bake: resident " + m.name + " is not its [Kp, Np] INT8 layout");
        rows = linear.weight_int8.narrow(0, 0, m.in).narrow(1, 0, m.out).t().to(torch::kFloat32).contiguous();
        rows.mul_(linear.weight_int8_scale.reshape({m.out, 1}).to(torch::kFloat32));
    } else {
        rows = linear.weight.to(torch::kFloat32).contiguous().clone();
    }
    torch::Tensor bias;
    if (m.bias) {
        if (!linear.bias.defined()) throw std::logic_error("MOSS LoRA bake: resident " + m.name + " has no bias");
        bias = linear.bias.to(torch::kFloat32).clone();
    }
    for (const auto* f : records) {
        auto target = f->row_size > 0 ? rows.narrow(0, f->row_offset, f->row_size) : rows;
        if (f->A.defined() && f->B.defined() && !f->D.defined()) {
            const auto a = m.int8 ? rotate_rows(up(f->A), m.in) : up(f->A).to(torch::kFloat32);
            target.addmm_(up(f->B).to(torch::kFloat32), a, 1.0, f->scale);
        } else if (f->D.defined()) {
            const auto d = m.int8 ? rotate_rows(up(f->D), m.in) : up(f->D).to(torch::kFloat32);
            target.add_(d, f->scale);
        } else if (!f->bias_delta.defined()) {
            throw std::logic_error("MOSS LoRA bake: a factor of " + m.name + " carries no delta");
        }
        if (f->bias_delta.defined()) {
            if (!bias.defined()) throw std::logic_error("MOSS LoRA bake: unplanned bias delta on " + m.name);
            auto part = f->row_size > 0 ? bias.narrow(0, f->row_offset, f->row_size) : bias;
            part.add_(up(f->bias_delta).to(torch::kFloat32).reshape(part.sizes()), f->scale);
        }
    }
    if (m.int8) {
        auto scale = rows.abs().amax(1).div_(127.0f).clamp_min_(std::numeric_limits<float>::min());
        rows.div_(scale.unsqueeze(1)).round_().clamp_(-127.0, 127.0);
        linear.weight_int8.narrow(0, 0, m.in).narrow(1, 0, m.out).copy_(rows.to(torch::kInt8).t());
        linear.weight_int8_scale.copy_(scale.reshape(linear.weight_int8_scale.sizes()));
    } else {
        linear.weight.copy_(rows.to(linear.weight.scalar_type()));
    }
    if (bias.defined()) linear.bias.copy_(bias.to(linear.bias.scalar_type()));
}

// A merged module's tensors, pulled back once from the card into `baked`.
BakedModule pull_module(nn::LinearImpl& linear, const MossBakeModule& m, Weights& baked) {
    const auto pull = [&](const torch::Tensor& source) {
        auto host = baked.allocate_host(source.sizes(), source.scalar_type());
        host.copy_(source);
        return host;
    };
    BakedModule out;
    out.weight = pull(m.int8 ? linear.weight_int8 : linear.weight);
    if (m.int8) out.scale = pull(linear.weight_int8_scale);
    if (m.bias) out.bias = pull(linear.bias);
    return out;
}

// The tensor names a module's merge replaces.
std::vector<std::string> replaced_names(const MossBakeModule& m) {
    std::vector<std::string> names{m.name + (m.int8 ? ".weight_int8" : ".weight")};
    if (m.int8) names.push_back(m.name + ".weight_int8_scale");
    if (m.bias) names.push_back(m.name + ".bias");
    return names;
}

// A baked master over `clean`: the replaced tensors from `replaced`, every other
// tensor `clean`'s own (aliasing the DiT file's storage).
Weights assemble_baked(const Weights& clean, Weights baked,
                       const std::unordered_map<std::string, torch::Tensor>& replaced) {
    for (const auto& key : clean.keys()) {
        const auto it = replaced.find(key);
        baked.insert(key, it != replaced.end() ? it->second : *clean.get(key));
    }
    if (baked.param_count() != clean.param_count())
        throw std::logic_error("MOSS LoRA bake: the baked master lost tensors");
    baked.retain_shared_storage(clean);
    return baked;
}

Weights funded_storage(const Weights& clean, std::size_t destination, ModelPool::Preparation& preparation) {
    Weights baked(clean.label(), clean.prefix(), clean.dtype(), clean.home_node());
    if (destination) {
        baked.retain_preparation(preparation.storage(destination));
        if (!baked.reserve_storage(destination))
            throw std::runtime_error("MOSS LoRA bake: cannot allocate the admitted destination");
    }
    return baked;
}

struct MossStoredBakeRejected : std::runtime_error {
    MossStoredBakeRejected() : std::runtime_error("MOSS stored bake rejected") {}
};

// ---- disk store --------------------------------------------------------------------
//
// One safetensors file per baked master, named by its content key, holding only
// the merged tensors (the rest is the clean DiT file's). Written to a temporary
// name and renamed, so a reader never sees a partial file. Its modification time
// is set on every use: the store drops the oldest past its cap.

std::optional<std::filesystem::path> bake_file(const ContentKey& key) {
    const auto& dir = moss_settings().bake_dir;
    if (dir.empty()) return std::nullopt;
    return dir / (key.hash.digest.hex() + ".safetensors");
}

const char* safetensors_dtype_name(c10::ScalarType type) {
    switch (type) {
        case torch::kInt8: return "I8";
        case torch::kFloat32: return "F32";
        case torch::kBFloat16: return "BF16";
        case torch::kFloat16: return "F16";
        default: throw std::logic_error("MOSS bake store: unsupported tensor dtype");
    }
}

// What the disk store holds, by file name: the (checkpoint, display stack
// signature) each file was written with. Filled at start from the files' headers
// and kept as files are written, dropped and refused; the status advert reads it.
struct BakeStoreIndex {
    std::mutex mu;
    std::unordered_map<std::string, std::pair<std::string, std::string>> files;
    static BakeStoreIndex& instance() {
        static auto* index = new BakeStoreIndex();
        return *index;
    }
    void add(const std::filesystem::path& path, std::string checkpoint, std::string sig) {
        if (checkpoint.empty() || sig.empty()) return;
        std::lock_guard lock(mu);
        files[path.filename().string()] = {std::move(checkpoint), std::move(sig)};
    }
    void remove(const std::filesystem::path& path) {
        std::lock_guard lock(mu);
        files.erase(path.filename().string());
    }
};

void trim_bake_store(const std::filesystem::path& keep) {
    const auto settings = moss_settings();
    const auto cap = static_cast<std::uintmax_t>(settings.bake_dir_gib) << 30;
    std::vector<std::tuple<std::filesystem::file_time_type, std::filesystem::path, std::uintmax_t>> files;
    std::uintmax_t total = 0;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(settings.bake_dir, ec)) {
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry.path().extension() != ".safetensors") continue;
        // A file gone between the listing and its stat (a reader rejected it) is skipped,
        // never counted as its error value.
        const auto size = entry.file_size(entry_ec);
        if (entry_ec) continue;
        const auto when = entry.last_write_time(entry_ec);
        if (entry_ec) continue;
        total += size;
        files.emplace_back(when, entry.path(), size);
    }
    std::sort(files.begin(), files.end());
    for (const auto& [when, path, size] : files) {
        if (total <= cap) break;
        if (path == keep) continue;
        if (std::filesystem::remove(path, ec)) {
            BakeStoreIndex::instance().remove(path);
            total -= std::min(total, size);
            spdlog::info("[moss-bake] disk store over {} GiB: dropped least recently used {}",
                         settings.bake_dir_gib, path.filename().string());
        }
    }
}

// A word-wise checksum of the stored tensor bytes, kept in the file's metadata: a
// file of the right length holding the wrong bytes (a crash before the data
// reached the disk) is refused on read. Not cryptographic; it catches zeroed or
// stale blocks, at memory speed.
struct BakeChecksum {
    std::uint64_t h = 0x9e3779b97f4a7c15ull;
    void add(const void* data, std::size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        std::size_t i = 0;
        for (; i + 8 <= bytes; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 0x100000001b3ull;
            h ^= h >> 29;
        }
        for (; i < bytes; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
        h ^= bytes;
    }
    std::string hex() const {
        char out[17];
        std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
        return out;
    }
};

void write_all(int fd, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const char*>(data);
    while (bytes) {
        const auto n = ::write(fd, p, std::min<std::size_t>(bytes, 1u << 30));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("write: ") + std::strerror(errno));
        }
        p += n;
        bytes -= static_cast<std::size_t>(n);
    }
}

void write_bake_file(const std::filesystem::path& path, const ContentKey& key, const PreparedMossWeights& master,
                     const std::vector<std::string>& names) {
    nlohmann::json header;
    std::size_t offset = 0;
    std::vector<const torch::Tensor*> tensors;
    BakeChecksum sum;
    for (const auto& name : names) {
        const auto* tensor = master.weights.get(name);
        if (!tensor || !tensor->is_contiguous()) throw std::logic_error("baked tensor " + name + " is not storable");
        header[name] = {{"dtype", safetensors_dtype_name(tensor->scalar_type())},
                        {"shape", tensor->sizes().vec()},
                        {"data_offsets", {offset, offset + tensor->nbytes()}}};
        offset += tensor->nbytes();
        tensors.push_back(tensor);
        sum.add(tensor->const_data_ptr(), tensor->nbytes());
    }
    header["__metadata__"] = {{"foxburrow_moss_bake", key.hash.digest.hex()}, {"foxburrow_checksum", sum.hex()},
                              {"foxburrow_checkpoint", master.baked_checkpoint},
                              {"foxburrow_stack_sig", master.baked_lora_sig}};
    const auto text = header.dump();
    // Named per process: two burrows sharing a store never write one temporary.
    const auto temporary = path.string() + "." + std::to_string(::getpid()) + ".partial";
    int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("open " + temporary + ": " + std::strerror(errno));
    try {
        const std::uint64_t length = text.size();
        write_all(fd, &length, sizeof(length));
        write_all(fd, text.data(), text.size());
        for (const auto* tensor : tensors) write_all(fd, tensor->const_data_ptr(), tensor->nbytes());
        // On the disk before the name says it is whole.
        if (::fsync(fd) != 0) throw std::runtime_error(std::string("fsync: ") + std::strerror(errno));
        const int closed = ::close(fd);
        fd = -1;   // released even when close fails: never closed twice
        if (closed != 0) throw std::runtime_error(std::string("close: ") + std::strerror(errno));
    } catch (...) {
        if (fd >= 0) ::close(fd);
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        throw;
    }
    try {
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(temporary, ec);
        throw;
    }
    const int dir = ::open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir >= 0) {
        (void)::fsync(dir);
        ::close(dir);
    }
}

// The disk store's one writer: a long-lived thread over a short queue. Each
// pending bake (queued or being written) holds its host master until written, so
// at most two are pending: a bake that finds the writer full is not stored now,
// and is offered again the next time a job finds it in RAM without its file
// (only then: a file the store dropped is not rewritten). stop() (daemon
// shutdown, before static teardown) drops what is queued and joins the thread
// after the write in progress; a write cut short by a crash leaves only a
// .partial file, which the next start removes.
class BakeStoreWriter {
public:
    static BakeStoreWriter& instance() {
        static auto* writer = new BakeStoreWriter();
        return *writer;
    }
    void enqueue(const std::filesystem::path& path, const ContentKey& key,
                 std::shared_ptr<const PreparedMossWeights> master, std::vector<std::string> names) {
        std::lock_guard lock(mu_);
        if (stopping_) return;
        const auto name = path.filename().string();
        if (queued_.count(name)) return;
        if (queue_.size() + (writing_ ? 1 : 0) >= kMaxPending) {
            refused_.insert(name);
            spdlog::warn("[moss-bake] disk store writer busy ({} bakes pending): {} not stored now, offered again on its next use",
                         queue_.size() + (writing_ ? 1 : 0), name);
            return;
        }
        refused_.erase(name);
        queued_.insert(name);
        queue_.push_back({path, key, std::move(master), std::move(names)});
        if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        cv_.notify_one();
    }
    // True once for a bake the writer turned away while full.
    bool take_refused(const std::string& name) {
        std::lock_guard lock(mu_);
        return refused_.erase(name) > 0;
    }
    void stop() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
            queue_.clear();
            cv_.notify_all();
        }
        if (thread_.joinable()) thread_.join();
    }
private:
    static constexpr std::size_t kMaxPending = 2;
    struct Job {
        std::filesystem::path path;
        ContentKey key;
        std::shared_ptr<const PreparedMossWeights> master;
        std::vector<std::string> names;
    };
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (stopping_) return;
                job = std::move(queue_.front());
                queue_.pop_front();
                writing_ = true;
            }
            const auto name = job.path.filename().string();
            const auto begin = std::chrono::steady_clock::now();
            try {
                std::error_code ec;
                const bool present = std::filesystem::exists(job.path, ec);
                if (!present) write_bake_file(job.path, job.key, *job.master, job.names);
                // Indexed once the file is whole (one already there, written by another burrow
                // sharing the store, too).
                BakeStoreIndex::instance().add(job.path, job.master->baked_checkpoint, job.master->baked_lora_sig);
                if (!present) {
                    spdlog::info("[moss-bake] stored {} in {:.1f}s", name,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
                    trim_bake_store(job.path);
                }
            } catch (const std::exception& e) {
                spdlog::warn("[moss-bake] could not store {}: {}", name, e.what());
            }
            job.master.reset();
            std::lock_guard lock(mu_);
            queued_.erase(name);
            writing_ = false;
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    std::unordered_set<std::string> queued_, refused_;
    std::thread thread_;
    bool writing_ = false, stopping_ = false;
};

}  // namespace

void stop_moss_bake_store() { BakeStoreWriter::instance().stop(); }

void scan_moss_bake_store() {
    const auto& dir = moss_settings().bake_dir;
    if (dir.empty()) return;
    std::size_t indexed = 0;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry.path().extension() != ".safetensors") continue;
        // The header only (the tensors are checked when the file is read for a job).
        std::ifstream in(entry.path(), std::ios::binary);
        std::uint64_t length = 0;
        in.read(reinterpret_cast<char*>(&length), sizeof(length));
        if (!in || length == 0 || length > (64u << 20)) continue;
        std::string text(length, '\0');
        in.read(text.data(), static_cast<std::streamsize>(length));
        if (!in) continue;
        const auto header = nlohmann::json::parse(text, nullptr, false);
        if (!header.is_object()) continue;
        const auto metadata = header.find("__metadata__");
        if (metadata == header.end() || !metadata->is_object()) continue;
        const auto checkpoint = metadata->find("foxburrow_checkpoint");
        const auto sig = metadata->find("foxburrow_stack_sig");
        if (checkpoint == metadata->end() || sig == metadata->end() || !checkpoint->is_string() || !sig->is_string())
            continue;
        BakeStoreIndex::instance().add(entry.path(), checkpoint->get<std::string>(), sig->get<std::string>());
        ++indexed;
    }
    spdlog::info("[moss-bake] disk store holds {} merged stack(s) it can advertise", indexed);
}

std::vector<std::pair<std::string, std::string>> moss_baked_variants() {
    std::set<std::pair<std::string, std::string>> variants;
    ModelCache::system().pool_for(ModelType{ModelFamily::Moss, ModelRole::Bake})
        .snapshot_values([&](const std::shared_ptr<ModelBase>& model) {
            const auto* baked = dynamic_cast<const PreparedMossWeights*>(model.get());
            if (baked && !baked->baked_lora_sig.empty())
                variants.emplace(baked->baked_checkpoint, baked->baked_lora_sig);
        });
    {
        // Only files still there: one removed by hand, or by another burrow sharing the
        // store, is dropped from the index here rather than advertised.
        const auto dir = moss_settings().bake_dir;
        auto& index = BakeStoreIndex::instance();
        std::lock_guard lock(index.mu);
        for (auto it = index.files.begin(); it != index.files.end();) {
            std::error_code ec;
            if (std::filesystem::exists(dir / it->first, ec)) {
                variants.insert(it->second);
                ++it;
            } else {
                it = index.files.erase(it);
            }
        }
    }
    return {variants.begin(), variants.end()};
}

namespace {
void store_bake(const ContentKey& key, std::shared_ptr<const PreparedMossWeights> master,
                std::vector<std::string> names) {
    const auto path = bake_file(key);
    if (!path) return;
    std::error_code ec;
    if (std::filesystem::exists(*path, ec)) return;
    BakeStoreWriter::instance().enqueue(*path, key, std::move(master), std::move(names));
}

struct StoredBakeInvalid : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Reads a stored bake's merged tensors into `baked`'s host storage; empty when
// the store has no file for the key. A file that does not hold exactly the
// expected tensors, for this key, with their checksum, is removed (and the stack
// is merged again).
std::optional<std::unordered_map<std::string, torch::Tensor>> load_stored_bake(
    const std::filesystem::path& path, const ContentKey& key, const Weights& clean, Weights& baked,
    const std::vector<MossBakeModule>& modules) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    try {
        std::uint64_t length = 0;
        in.read(reinterpret_cast<char*>(&length), sizeof(length));
        if (!in || length == 0 || length > (64u << 20)) throw StoredBakeInvalid("has no readable header");
        std::string text(length, '\0');
        in.read(text.data(), static_cast<std::streamsize>(length));
        if (!in) throw StoredBakeInvalid("has a truncated header");
        const auto header = nlohmann::json::parse(text);
        if (!header.is_object()) throw StoredBakeInvalid("has an unreadable header");
        const auto& metadata = header.at("__metadata__");
        if (metadata.at("foxburrow_moss_bake").get<std::string>() != key.hash.digest.hex())
            throw StoredBakeInvalid("belongs to another stack");
        const auto checksum = metadata.at("foxburrow_checksum").get<std::string>();
        const auto base = static_cast<std::uint64_t>(sizeof(length)) + length;
        std::unordered_map<std::string, torch::Tensor> replaced;
        std::vector<std::pair<std::uint64_t, std::string>> order;
        std::size_t expected = 0;
        for (const auto& m : modules) {
            for (const auto& name : replaced_names(m)) {
                ++expected;
                const auto* like = clean.get(name);
                if (!like || !header.contains(name)) throw StoredBakeInvalid("lacks " + name);
                const auto& entry = header.at(name);
                const auto shape = entry.at("shape").get<std::vector<std::int64_t>>();
                const auto dtype = entry.at("dtype").get<std::string>();
                const auto offsets = entry.at("data_offsets").get<std::vector<std::uint64_t>>();
                if (shape != like->sizes().vec() || dtype != safetensors_dtype_name(like->scalar_type()) ||
                    offsets.size() != 2 || offsets[1] < offsets[0] || offsets[1] - offsets[0] != like->nbytes())
                    throw StoredBakeInvalid("does not match " + name);
                auto tensor = baked.allocate_host(like->sizes(), like->scalar_type());
                in.seekg(static_cast<std::streamoff>(base + offsets[0]));
                in.read(static_cast<char*>(tensor.data_ptr()), static_cast<std::streamsize>(tensor.nbytes()));
                if (!in) throw StoredBakeInvalid("is truncated at " + name);
                order.emplace_back(offsets[0], name);
                replaced.emplace(name, std::move(tensor));
            }
        }
        if (header.size() != expected + 1) throw StoredBakeInvalid("holds tensors this stack does not merge");
        // The checksum runs in the order the writer wrote: by offset.
        std::sort(order.begin(), order.end());
        BakeChecksum sum;
        for (const auto& [offset, name] : order) {
            const auto& tensor = replaced.at(name);
            sum.add(tensor.const_data_ptr(), tensor.nbytes());
        }
        if (sum.hex() != checksum) throw StoredBakeInvalid("fails its checksum");
        return replaced;
    } catch (const std::exception& e) {
        // A bad file (its header malformed, wrong types included) is removed, never
        // left to fail every job with this stack. Anything else (allocation, an
        // accounting fault) is not the file's: it propagates, the file kept.
        const bool invalid = dynamic_cast<const StoredBakeInvalid*>(&e) != nullptr;
        if (!invalid && !dynamic_cast<const nlohmann::json::exception*>(&e)) throw;
        in.close();
        std::error_code ec;
        std::filesystem::remove(path, ec);
        BakeStoreIndex::instance().remove(path);
        spdlog::warn("[moss-bake] stored {} {}: removed, the stack is merged again", path.filename().string(),
                     invalid ? std::string(e.what()) : std::string("is malformed: ") + e.what());
        return std::nullopt;
    }
}

void touch(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}
}  // namespace

namespace {
// What a card needs to merge a stack as it loads the clean DiT: registered by
// each DiT stage that merges it, by the baked master's key. The loader carries
// only that key (no job's state: the component store builds a copy's host
// master once, from whichever job got there first) and looks these up when it
// runs: the baked host master when the pool holds one (restored as it is), else
// any live registration (the clean master merged on the card), else an error --
// never the clean DiT under the baked identity. Each stage removes only its own
// registration (two jobs may merge one stack at once).
struct MossMergeSource {
    std::uint64_t owner = 0;
    std::weak_ptr<PreparedMossWeights> clean;
    std::weak_ptr<const PreparedLoraFactors> factors;
    std::vector<MossBakeModule> modules;
};
std::mutex& merge_sources_mutex() { static std::mutex m; return m; }
std::unordered_map<std::string, std::vector<MossMergeSource>>& merge_sources() {
    static auto* sources = new std::unordered_map<std::string, std::vector<MossMergeSource>>();
    return *sources;
}
std::uint64_t register_merge_source(const std::string& key, MossMergeSource source) {
    static std::atomic<std::uint64_t> next{1};
    source.owner = next.fetch_add(1);
    const auto owner = source.owner;
    std::lock_guard lock(merge_sources_mutex());
    merge_sources()[key].push_back(std::move(source));
    return owner;
}
void unregister_merge_source(const std::string& key, std::uint64_t owner) {
    std::lock_guard lock(merge_sources_mutex());
    const auto found = merge_sources().find(key);
    if (found == merge_sources().end()) return;
    std::erase_if(found->second, [&](const MossMergeSource& source) { return source.owner == owner; });
    if (found->second.empty()) merge_sources().erase(found);
}

// The stack's merge, in place on a restored clean DiT.
void merge_dit(MossDiTImpl& model, const PreparedLoraFactors& factors, const std::vector<MossBakeModule>& modules,
               torch::Device device) {
    torch::NoGradGuard no_grad;
    const auto begin = std::chrono::steady_clock::now();
    std::unordered_map<std::string, std::vector<const PreparedLoraFactor*>> by_module;
    for (const auto& record : factors.records) by_module[record.module_name].push_back(&record);
    std::unordered_map<std::string, nn::LinearImpl*> linears;
    for (const auto& [name, linear] : model.named_linears()) linears.emplace(name, linear);
    for (const auto& m : modules) {
        const auto records = by_module.find(m.name);
        const auto linear = linears.find(m.name);
        if (records == by_module.end() || linear == linears.end())
            throw std::logic_error("MOSS LoRA bake: planned module " + m.name + " has no factors or linear");
        merge_module(*linear->second, m, records->second, device);
        by_module.erase(records);
    }
    if (!by_module.empty())
        throw std::logic_error("MOSS LoRA bake: factors for " + by_module.begin()->first + " were not planned");
    if (!device.is_meta())
        spdlog::info("[moss-bake] {} DiT modules merged on {} in {:.1f}s", modules.size(), device.str(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

// The card's merge is done: the merged modules are pulled back ONCE from the
// resident DiT into the host RAM the storage preparation funded, as the baked
// master, which the job holds and publishes and the disk store keeps.
std::shared_ptr<PreparedMossWeights> publish_merged_dit(const PreparedGenerateHost& prepared, MossPendingBake& pending,
    const std::shared_ptr<PreparedMossWeights>& clean, const std::vector<MossBakeModule>& modules, MossDiTImpl& model) {
    const auto& plan = pending.plan;
    std::unordered_map<std::string, nn::LinearImpl*> linears;
    for (const auto& [name, linear] : model.named_linears()) linears.emplace(name, linear);
    auto& pool = ModelCache::system().pool_for(ModelType::of(plan.key.ref));
    std::shared_ptr<PreparedMossWeights> typed;
    bool pulled = false;
    // The credit the storage preparation funded (one shot: a retry reserves afresh).
    auto fund = std::exchange(pending.fund, nullptr);
    (void)ModelSource::prepare_batch({}, plan.key.ref, nullptr,
        {ModelSource::PreparationOutput{plan.key, plan.destination_bytes, plan.peak_bytes}}, [&] {
        auto result = pool.get_or_prepare(plan.key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
            preparation.reserve(plan.peak_bytes);
            const auto begin = std::chrono::steady_clock::now();
            auto storage = funded_storage(clean->weights, plan.destination_bytes, preparation);
            std::unordered_map<std::string, torch::Tensor> replaced;
            for (const auto& m : modules) {
                const auto found = linears.find(m.name);
                if (found == linears.end()) throw std::logic_error("MOSS LoRA bake: the DiT has no linear " + m.name);
                auto out = pull_module(*found->second, m, storage);
                const auto names = replaced_names(m);
                replaced.emplace(names[0], std::move(out.weight));
                if (m.int8) replaced.emplace(names[1], std::move(out.scale));
                if (out.bias.defined()) replaced.emplace(names.back(), std::move(out.bias));
            }
            auto baked = assemble_baked(clean->weights, std::move(storage), replaced);
            baked.finalize();
            pulled = true;
            spdlog::info("[moss-bake] {}: merged modules pulled back to host ({:.2f} GiB) in {:.1f}s",
                         prepared.label, plan.destination_bytes / double(1ull << 30),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
            auto master = std::make_shared<PreparedMossWeights>(plan.key, std::move(baked));
            master->baked_checkpoint = prepared.label;
            master->baked_lora_sig = prepared.display_stack_sig;
            return master;
        });
        typed = std::dynamic_pointer_cast<PreparedMossWeights>(result);
    }, std::move(fund));
    if (!typed) throw std::logic_error("MOSS baked master key collided with another model type");
    // The job's later stages run the baked master, and nothing applies the
    // factors again (they were merged).
    prepared.moss_bake->complete(typed);
    prepared.moss_dit_weights->publish(typed);
    prepared.dit_lora_factors->publish(nullptr);
    if (pulled) {
        std::vector<std::string> names;
        for (const auto& m : modules)
            for (auto& name : replaced_names(m)) names.push_back(std::move(name));
        store_bake(plan.key, typed, std::move(names));
    }
    return typed;
}
}  // namespace

MossHostPlan plan_moss_dit_weights(const PreparedGenerateHost& prepared) {
    MossHostPlan plan;
    plan.clean_key = plan.key = dit_master_key(prepared);
    auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
    require_converted_layout("DiT", prepared.bundle.primary, *shape);
    plan.destination_bytes = plan.peak_bytes = 0;   // the master aliases the file
    if (!moss_bakes_dit_loras(prepared)) return plan;
    plan.bake = plan_moss_dit_lora(prepared);
    const auto hash = payload_hash_of(plan.key.hash.digest.hex() + ":lora-bake-v2:" + plan.bake->key.hash.digest.hex());
    plan.key = {ModelRef{ModelFamily::Moss, ModelSubkind::MossDit,
                         prepared.label + "#bake=" + hash.digest.hex().substr(0, 16)}, hash};
    for (const auto& m : moss_bake_modules(*shape, *plan.bake)) {
        plan.destination_bytes = checked_resource_add(plan.destination_bytes, m.destination);
        plan.device_bytes = std::max(plan.device_bytes, m.device);
    }
    if (plan.destination_bytes) plan.destination_bytes = checked_resource_add(plan.destination_bytes, kBakePlacement);
    plan.peak_bytes = plan.destination_bytes;
    return plan;
}

std::shared_ptr<PreparedMossWeights> prepare_moss_dit_weights(const PreparedGenerateHost& prepared) {
    const auto key = dit_master_key(prepared);
    auto& pool = ModelCache::system().pool_for(ModelType::of(key.ref));
    auto result = pool.get_or_prepare(key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        const auto base = prepared.bundle.primary.read();
        auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
        auto weights = alias_master("dit", *shape, [&](const std::string& module_key) {
            return std::pair{base.get(), file_key_for(module_key)};
        }, preparation);
        weights.finalize();
        return std::make_shared<PreparedMossWeights>(key, std::move(weights));
    });
    auto typed = std::dynamic_pointer_cast<PreparedMossWeights>(result);
    if (!typed) throw std::logic_error("MOSS DiT master key collided with another model type");
    return typed;
}

std::shared_ptr<PreparedMossWeights> find_moss_baked_dit(const PreparedGenerateHost& prepared,
                                                         const MossHostPlan& plan) {
    if (!plan.bake) throw std::logic_error("MOSS baked master lookup without a stack");
    auto& pool = ModelCache::system().pool_for(ModelType::of(plan.key.ref));
    auto typed = std::dynamic_pointer_cast<PreparedMossWeights>(pool.get(plan.key));
    if (!typed) return nullptr;
    if (const auto path = bake_file(plan.key)) {
        std::error_code ec;
        if (std::filesystem::exists(*path, ec)) {
            touch(*path);
        } else if (BakeStoreWriter::instance().take_refused(path->filename().string())) {
            // In RAM without its file because the writer was full when it was made: offered again.
            auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
            std::vector<std::string> names;
            for (const auto& m : moss_bake_modules(*shape, *plan.bake))
                for (auto& name : replaced_names(m)) names.push_back(std::move(name));
            store_bake(plan.key, typed, std::move(names));
        }
    }
    return typed;
}

std::shared_ptr<PreparedMossWeights> load_moss_baked_dit(const PreparedGenerateHost& prepared,
                                                         const MossHostPlan& plan) {
    if (!plan.bake) throw std::logic_error("MOSS stored bake read without a stack");
    const auto path = bake_file(plan.key);
    std::error_code ec;
    if (!path || !std::filesystem::is_regular_file(*path, ec)) return nullptr;
    touch(*path);
    const auto clean = prepare_moss_dit_weights(prepared);
    if (clean->key() != plan.clean_key) throw std::logic_error("MOSS stored bake planned on another clean master");
    auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
    const auto modules = moss_bake_modules(*shape, *plan.bake);
    auto& pool = ModelCache::system().pool_for(ModelType::of(plan.key.ref));
    std::shared_ptr<ModelBase> result;
    try {
    result = pool.get_or_prepare(plan.key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        preparation.reserve(plan.peak_bytes);
        const auto begin = std::chrono::steady_clock::now();
        auto storage = funded_storage(clean->weights, plan.destination_bytes, preparation);
        auto replaced = load_stored_bake(*path, plan.key, clean->weights, storage, modules);
        if (!replaced) throw MossStoredBakeRejected{};
        auto baked = assemble_baked(clean->weights, std::move(storage), *replaced);
        baked.finalize();
        spdlog::info("[moss-bake] {}: read stored {} ({} modules, {:.2f} GiB) in {:.1f}s", prepared.label,
                     path->filename().string(), modules.size(), plan.destination_bytes / double(1ull << 30),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
        auto master = std::make_shared<PreparedMossWeights>(plan.key, std::move(baked));
        master->baked_checkpoint = prepared.label;
        master->baked_lora_sig = prepared.display_stack_sig;
        return master;
    });
    } catch (const MossStoredBakeRejected&) {
        return nullptr;   // (removed and logged by the reader; the stack is merged again)
    }
    auto typed = std::dynamic_pointer_cast<PreparedMossWeights>(result);
    if (!typed) throw std::logic_error("MOSS baked master key collided with another model type");
    return typed;
}


MossHostPlan plan_moss_text_weights(const PreparedGenerateHost& prepared) {
    MossHostPlan plan;
    plan.key = text_master_key(prepared);
    auto shape = shape_text(text_config_of(prepared.bundle.text_encoder));
    require_converted_layout("text encoder", prepared.bundle.text_encoder, *shape);
    plan.destination_bytes = plan.peak_bytes = 0;   // the master aliases the file
    return plan;
}

std::shared_ptr<PreparedMossWeights> prepare_moss_text_weights(const PreparedGenerateHost& prepared,
                                                               const MossHostPlan& plan) {
    if (plan.key != text_master_key(prepared))
        throw std::logic_error("MOSS text master differs from its preparation identity");
    auto& pool = ModelCache::system().pool_for(ModelType::of(plan.key.ref));
    auto result = pool.get_or_prepare(plan.key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        const auto file = prepared.bundle.text_encoder.read();
        const auto config = text_config_of(prepared.bundle.text_encoder);
        auto shape = shape_text(config);
        auto weights = alias_master("text", *shape, [&](const std::string& module_key) {
            return std::pair{file.get(), std::string(kQwen35Prefix) + file_key_for(module_key)};
        }, preparation);
        // The embedding table, read row by row on the host (never uploaded whole).
        for (const auto* name : {"embed_tokens.weight", "embed_tokens.weight_scale"}) {
            const auto key = std::string(kQwen35Prefix) + name;
            const auto entry = file->get(key);
            if (!entry) {
                if (std::string(name) == "embed_tokens.weight")
                    throw std::runtime_error("MOSS text encoder has no embedding table");
                continue;
            }
            auto tensor = file->materialize_ready(key, safetensors_dtype_to_torch(entry->dtype));
            weights.retain_storage(file->storage_for(tensor.const_data_ptr()));
            weights.insert(name, std::move(tensor));
        }
        if (const auto quant = file->get(std::string(kQwen35Prefix) + "embed_tokens.comfy_quant")) {
            const auto blob = file->materialize_ready(std::string(kQwen35Prefix) + "embed_tokens.comfy_quant",
                                                      c10::kByte).contiguous();
            const auto group = int8cr::convrot_group_from_json(reinterpret_cast<const char*>(blob.const_data_ptr()),
                static_cast<std::size_t>(blob.numel()), "moss embed_tokens");
            if (group != int8cr::kGroupSize)
                throw std::runtime_error("MOSS text encoder embedding ConvRot group is not 256");
        }
        weights.finalize();
        return std::make_shared<PreparedMossWeights>(plan.key, std::move(weights));
    });
    auto typed = std::dynamic_pointer_cast<PreparedMossWeights>(result);
    if (!typed) throw std::logic_error("MOSS text master key collided with another model type");
    return typed;
}

c10::ScalarType moss_host_tensor_dtype(const PreparedGenerateHost& prepared, const ModelSource& source,
                                       const std::string& key, c10::ScalarType stored) {
    // Everything is used at its stored representation, except the VAE (fp32).
    if (&source == &prepared.bundle.vae && c10::isFloatingType(stored)) return torch::kFloat32;
    (void)key;
    return stored;
}

// ---- LoRA ------------------------------------------------------------------------

namespace {
std::vector<LoraPreparationTarget> dit_lora_targets(const PreparedGenerateHost& prepared, bool metadata_only) {
    const auto config = dit_config_of(prepared.bundle.primary);
    std::shared_ptr<SafetensorsFile> resident;
    if (!metadata_only) resident = prepared.bundle.primary.read();
    std::function<torch::Tensor(const std::string&, torch::Device, c10::ScalarType)> clean;
    // Base-dependent adapters (DoRA, OFT, GLoRA, IA3) read the true weight: an
    // INT8 projection is dequantised (rotated back) for them.
    const auto& source = prepared.bundle.primary;
    // A converted file stores each INT8 weight as [K, N] (moss_int8_layout).
    const auto layout = source.metadata().find(std::string(kMossInt8LayoutKey));
    const bool transposed = layout != source.metadata().end() && layout->second == kMossInt8LayoutValue;
    clean = [resident, metadata_only, transposed, &source](const std::string& module, torch::Device device,
                                                           c10::ScalarType dtype) -> torch::Tensor {
        const auto key = module + ".weight";
        const auto entry = source.get(key);
        if (!entry) throw std::runtime_error("MOSS LoRA target has no weight: " + key);
        const bool int8 = entry->dtype == "I8";
        if (metadata_only) {
            auto shape = entry->shape;
            if (int8 && transposed && shape.size() == 2) std::swap(shape[0], shape[1]);
            return torch::empty(shape, torch::TensorOptions().device(torch::kMeta).dtype(dtype));
        }
        if (int8) {
            auto weight = resident->materialize(key).to(device);
            if (transposed) weight = weight.t().contiguous();
            auto scale = resident->materialize(module + ".weight_scale").to(device);
            return int8cr::dequantize_weight(weight, scale, int8cr::kGroupSize, dtype);
        }
        return lora_preparation_view(resident->materialize(key), device, dtype);
    };
    auto targets = moss_dit_lora_targets(config, clean);
    std::vector<const void*> allocations;
    if (resident)
        resident->for_each_host_alloc([&](const void* identity, std::size_t, const void*) { allocations.push_back(identity); });
    for (auto& target : targets) target.source_allocations = allocations;
    return targets;
}

c10::ScalarType factor_dtype(const PreparedGenerateHost& prepared) {
    // The distillation adapter's delta is finer than bf16 resolves: its factors
    // and products stay fp32 (the release card's own instruction).
    return prepared.bundle.moss_distill_time ? torch::kFloat32 : torch::kBFloat16;
}
}  // namespace

LoraFactorPlan plan_moss_dit_lora(const PreparedGenerateHost& prepared) {
    return plan_lora_factors(payload_hash_of(prepared.bundle.primary.content_tag() + ":moss-dit-lora"),
        dit_lora_targets(prepared, true), prepared.loras, factor_dtype(prepared),
        ModelRef{ModelFamily::Moss, ModelSubkind::Lora, prepared.label + ":dit"});
}

std::shared_ptr<const PreparedLoraFactors> prepare_moss_dit_lora(const PreparedGenerateHost& prepared,
                                                                 const LoraFactorPlan& plan) {
    return prepare_lora_factors(plan, dit_lora_targets(prepared, false), prepared.loras);
}

// ---- component stores --------------------------------------------------------------

namespace {
ComponentStore<Qwen35TextEncoder>& moss_text_cache() { static ComponentStore<Qwen35TextEncoder> s; return s; }
ComponentStore<MossDiT>& moss_dit_cache() { static ComponentStore<MossDiT> s; return s; }
ComponentStore<Flux2VAE>& moss_vae_cache() { static ComponentStore<Flux2VAE> s; return s; }

ComponentPayloadHash dit_payload(const ContentKey& master, bool streamed, int depth) {
    return streamed ? payload_hash_of(master.hash.digest.hex() + ":streamed:" + std::to_string(depth)) : master.hash;
}

ComponentPayloadHash vae_payload(const ModelSource& vae) {
    return payload_hash_of(vae.content_tag() + ":moss-vae");
}

template <class T>
std::shared_ptr<T> plan_owner(const std::shared_ptr<const StageResourcePlan>& plan) {
    if (plan)
        for (const auto& owner : plan->prepared_models)
            if (auto typed = std::dynamic_pointer_cast<T>(owner)) return typed;
    return nullptr;
}

std::shared_ptr<PreparedMossWeights> plan_master(const std::shared_ptr<const StageResourcePlan>& plan,
                                                 ModelSubkind subkind) {
    if (plan)
        for (const auto& owner : plan->prepared_models)
            if (auto typed = std::dynamic_pointer_cast<PreparedMossWeights>(owner);
                typed && typed->key().ref.subkind == subkind) return typed;
    return nullptr;
}

std::shared_ptr<const PreparedLoraFactors> plan_factors(const std::shared_ptr<const StageResourcePlan>& plan) {
    if (plan)
        for (const auto& owner : plan->prepared_models)
            if (auto typed = std::dynamic_pointer_cast<const PreparedLoraFactors>(owner)) return typed;
    return nullptr;
}

// The VAE's master: the file at fp32, without the batch-norm step counter.
Weights vae_master(const ModelSource& source) {
    const auto file = source.read();
    Weights prepared("MOSS-VAE", "", torch::kFloat32, file->home_node());
    prepared.set_storage_allocator(file->storage_allocator());
    for (const auto& name : file->keys()) {
        if (name == "bn.num_batches_tracked") continue;
        auto tensor = file->materialize_ready(name, torch::kFloat32);
        prepared.retain_storage(file->storage_for(tensor.const_data_ptr()));
        prepared.insert(name, std::move(tensor));
    }
    prepared.finalize();
    return prepared;
}
}  // namespace

// ---- the pipeline ---------------------------------------------------------------------

struct MossPipeline::Impl {
    torch::Device device;
    c10::ScalarType dtype;
    Bundle bundle;
    Qwen35TextEncoder text{nullptr};
    MossDiT dit{nullptr};
    Flux2VAE vae{nullptr};
    std::shared_ptr<std::shared_mutex> text_mu, dit_mu, vae_mu;
    ComponentPayloadHash dit_payload_held;
    // The held DiT carries its LoRA stack merged in: no factors are applied at run time.
    bool dit_merged = false;
    Impl(torch::Device d, c10::ScalarType t) : device(d), dtype(t) {}
};

MossPipeline::MossPipeline(torch::Device device, c10::ScalarType dtype)
    : impl_(std::make_unique<Impl>(device, dtype)) {}
MossPipeline::~MossPipeline() = default;

torch::Device MossPipeline::device() const { return impl_->device; }

void MossPipeline::set_bundle(Bundle bundle) {
    const auto& current = impl_->bundle;
    const bool same = current.primary == bundle.primary && current.vae == bundle.vae &&
                      current.text_encoder == bundle.text_encoder &&
                      current.moss_distill_time == bundle.moss_distill_time;
    impl_->bundle = std::move(bundle);
    if (!same) invalidate_loaded();
}

void MossPipeline::invalidate_loaded() {
    impl_->text = Qwen35TextEncoder{nullptr};
    impl_->dit = MossDiT{nullptr};
    impl_->vae = Flux2VAE{nullptr};
    impl_->dit_payload_held = ComponentPayloadHash{};
}

void MossPipeline::release_text() { if (!impl_->device.is_meta()) impl_->text = Qwen35TextEncoder{nullptr}; }
void MossPipeline::release_dit() {
    if (impl_->device.is_meta()) return;
    impl_->dit = MossDiT{nullptr};
    impl_->dit_payload_held = ComponentPayloadHash{};
}
void MossPipeline::release_vae() { if (!impl_->device.is_meta()) impl_->vae = Flux2VAE{nullptr}; }

Qwen35TextEncoder& MossPipeline::load_text(const PreparedGenerateHost& prepared) {
    if (impl_->text) return impl_->text;
    const auto plan = StageResourcePlanScope::current();
    const auto master = plan_master(plan, ModelSubkind::MossText);
    if (!master) throw std::logic_error("MOSS text loading has no prepared master");
    const auto config = text_config_of(prepared.bundle.text_encoder);
    ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER, stage_model_or("MOSS-Qwen3.5"));
    auto loaded = moss_text_cache().get(master->key().hash, impl_->device, impl_->dtype, "moss_text",
        stage_model_or("MOSS-Qwen3.5"), 0.4, prepared.bundle.text_encoder.path(),
        [config](Qwen35TextEncoder& model, torch::Device device, c10::ScalarType dtype,
                 const std::shared_ptr<const Weights>& host) {
            if (!host) throw std::logic_error("MOSS text encoder has no prepared master");
            model = shape_text(config);
            const auto stats = restore_module_from_host(*model, *host, device, dtype);
            if (!stats.missing.empty() || !stats.shape_mismatches.empty())
                throw std::logic_error("MOSS text master and module disagree");
            model->set_embedding_source(host);
        }, "moss", nullptr, {}, {}, 0,
        [owner = std::weak_ptr<PreparedMossWeights>(master)](torch::Device, c10::ScalarType) {
            const auto current = owner.lock();
            if (!current) throw std::logic_error("MOSS text master expired before loading");
            return current->weights;
        }, lane_slot());
    impl_->text = loaded.model;
    impl_->text_mu = loaded.mu;
    return impl_->text;
}

MossDiT& MossPipeline::load_dit(const PreparedGenerateHost& prepared) {
    const auto plan = StageResourcePlanScope::current();
    const bool streamed = plan && plan->streamed;
    const int depth = streamed ? plan->prefetch_depth : 0;
    auto master = plan_master(plan, ModelSubkind::MossDit);
    if (!master) throw std::logic_error("MOSS DiT loading has no prepared master");
    // A pending bake: this plan carries the clean master and the stack's factors;
    // the DiT is merged here, on this card, as it loads, and kept as the baked
    // master's copy (the job runs on it; nothing is uploaded twice).
    const auto pending = prepared.moss_bake ? prepared.moss_bake->pending() : nullptr;
    const bool merge = pending && master->key() == pending->plan.clean_key;
    // A stage planned on the clean master before this job's merge finished runs
    // the merged master (never the clean DiT again with its factors folded).
    if (!pending && prepared.moss_bake)
        if (auto done = prepared.moss_bake->baked_for(master->key())) master = std::move(done);
    std::vector<MossBakeModule> merge_modules;
    std::shared_ptr<const PreparedLoraFactors> merge_factors;
    std::optional<ContentKey> baked_key;
    // The stack's modules, listed on a shape DiT: never counted by a planning
    // replay's allocation trace (the shape is the whole DiT at full precision).
    const auto list_merge_modules = [&] {
        MetaAllocationTracePause untraced;
        auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
        return moss_bake_modules(*shape, *pending->plan.bake);
    };
    if (merge) {
        if (streamed) throw std::logic_error("MOSS LoRA bake planned on a streamed DiT");
        merge_factors = plan_factors(plan);
        if (!merge_factors) throw std::logic_error("MOSS LoRA bake plan carries no factors");
        baked_key = pending->plan.key;
    } else if (ModelType::of(master->key().ref).role == ModelRole::Bake) {
        baked_key = master->key();
    }
    const auto payload = dit_payload(baked_key ? *baked_key : master->key(), streamed, depth);
    if (impl_->dit && impl_->dit_payload_held == payload) {
        // Already holding the merged copy (another job's merge of this stack on
        // this lane): its master is pulled from it as the merge would have.
        // (A planning replay holds a shape DiT: nothing is published from it.)
        if (merge && !impl_->device.is_meta())
            publish_merged_dit(prepared, *pending, master, list_merge_modules(), *impl_->dit);
        return impl_->dit;
    }
    if (merge) merge_modules = list_merge_modules();
    std::uint64_t merge_owner = 0;
    if (merge)
        merge_owner = register_merge_source(baked_key->hash.digest.hex(), {0, master, merge_factors, merge_modules});
    const auto registration = c10::make_scope_exit([&] {
        if (merge_owner) unregister_merge_source(baked_key->hash.digest.hex(), merge_owner);
    });
    impl_->dit = MossDiT{nullptr};
    const auto config = dit_config_of(prepared.bundle.primary);
    std::size_t streamed_bytes = 0;
    if (streamed)
        for (const auto& key : master->weights.keys())
            if (key.starts_with("layers.")) streamed_bytes = checked_resource_add(streamed_bytes,
                master->weights.get(key)->nbytes());
    ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("MOSS-DiT"));
    auto loaded = moss_dit_cache().get(payload, impl_->device, impl_->dtype, "moss_dit",
        stage_model_or("MOSS-DiT"), 0.5, prepared.bundle.primary.path(),
        [config, streamed, baked_key](MossDiT& model, torch::Device device, c10::ScalarType dtype,
                           const std::shared_ptr<const Weights>& host) {
            if (!host) throw std::logic_error("MOSS DiT has no prepared master");
            model = shape_dit(config);
            if (!streamed) {
                // A baked identity: its host master when the pool holds it,
                // else the clean master merged here from its registered stack.
                std::shared_ptr<PreparedMossWeights> baked, clean;
                std::shared_ptr<const PreparedLoraFactors> factors;
                std::vector<MossBakeModule> modules;
                if (baked_key) {
                    baked = std::dynamic_pointer_cast<PreparedMossWeights>(
                        ModelCache::system().pool_for(ModelType::of(baked_key->ref)).get(*baked_key));
                    if (!baked) {
                        std::lock_guard lock(merge_sources_mutex());
                        const auto found = merge_sources().find(baked_key->hash.digest.hex());
                        if (found != merge_sources().end())
                            for (const auto& source : found->second) {
                                clean = source.clean.lock();
                                factors = source.factors.lock();
                                if (clean && factors) {
                                    modules = source.modules;
                                    break;
                                }
                            }
                        if (!clean || !factors)
                            throw std::logic_error("MOSS baked DiT " + baked_key->ref.label +
                                                   " has neither its host master nor its stack to merge");
                    }
                }
                const Weights& source = baked ? baked->weights : clean ? clean->weights : *host;
                const auto stats = restore_module_from_host(*model, source, device, dtype);
                if (!stats.missing.empty() || !stats.shape_mismatches.empty())
                    throw std::logic_error("MOSS DiT master and module disagree");
                if (clean) {
                    // The merge's scratch is the stage's, not the component's weights.
                    fb::LifetimeScope scratch(fb::Lifetime::Transient);
                    merge_dit(*model, *factors, modules, device);
                }
                return;
            }
            // Streamed (dense representation only): everything but the blocks resident.
            for (const auto& [key, target] : module_tensors(*model)) {
                if (key.starts_with("layers.")) continue;
                const auto* source = host->get(key);
                if (!source || source->sizes() != target.sizes())
                    throw std::logic_error("MOSS streamed DiT source differs: " + key);
                bind_inference_tensor(target, at::empty(source->sizes(), source->options().device(device)));
                PinnedStagingRing::instance().copy_h2d(target.data_ptr(), source->const_data_ptr(),
                    source->nbytes(), at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
            }
            model->set_streaming_source(host, device, dtype, fb::WeightTenantScope::current());
        }, "moss", nullptr, {}, {}, streamed_bytes,
        [owner = std::weak_ptr<PreparedMossWeights>(master)](torch::Device, c10::ScalarType) {
            const auto current = owner.lock();
            if (!current) throw std::logic_error("MOSS DiT master expired before loading");
            return current->weights;
        }, lane_slot(), streamed);
    impl_->dit = loaded.model;
    impl_->dit_mu = loaded.mu;
    impl_->dit_payload_held = payload;
    impl_->dit_merged = baked_key.has_value();
    // The merged copy's master pulled back to the host (a no-op when another
    // lane or card already published it).
    if (merge && !impl_->device.is_meta()) publish_merged_dit(prepared, *pending, master, merge_modules, *impl_->dit);
    spdlog::info("[moss-dit-plan] job={} representation={} weights={} depth={} cuda={}",
        stage_load_job_id(), streamed ? "streamed" : "resident", config.int8 ? "int8-convrot" : "dense",
        depth, impl_->device.index());
    return impl_->dit;
}

Flux2VAE& MossPipeline::load_vae() {
    if (impl_->vae) return impl_->vae;
    const auto source = impl_->bundle.vae;
    if (!source) throw std::logic_error("MOSS has no VAE source");
    ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("MOSS-VAE"));
    auto loaded = moss_vae_cache().get(vae_payload(source), impl_->device, torch::kFloat32, "moss_vae",
        stage_model_or("MOSS-VAE"), 1.0, source.path(),
        [](Flux2VAE& model, torch::Device device, c10::ScalarType dtype, const std::shared_ptr<const Weights>& host) {
            if (!host) throw std::logic_error("MOSS VAE has no prepared master");
            ShapeModuleConstructionScope shape;
            model = Flux2VAE();
            const auto stats = restore_module_from_host(*model, *host, device, dtype);
            if (!stats.missing.empty() || !stats.shape_mismatches.empty())
                throw std::logic_error("MOSS VAE master and module disagree");
        }, "moss", nullptr, {}, {}, 0,
        [source](torch::Device, c10::ScalarType) { return vae_master(source); }, lane_slot());
    impl_->vae = loaded.model;
    impl_->vae_mu = loaded.mu;
    return impl_->vae;
}

// ---- stage methods ------------------------------------------------------------------

torch::Tensor MossPipeline::stage_text_encode(const GenerateParams& req) {
    torch::NoGradGuard no_grad;
    if (!req.prepared_host || !req.prepared_host->moss_text)
        throw std::logic_error("MOSS text execution requires prepared prompt tokens");
    const auto& text = *req.prepared_host->moss_text;
    auto model = load_text(*req.prepared_host);
    SharedModuleGuard guard(impl_->text_mu, impl_->device, SharedModuleGuard::Mode::Shared);
    record_module_stream(*model, impl_->device);
    auto packed = torch::empty({1, text.tokens, model->config.hidden},
        torch::TensorOptions().device(impl_->device).dtype(impl_->dtype));
    for (const auto& prompt : text.prompts) {
        auto hidden = model->encode(prompt.ids, impl_->device, impl_->dtype);
        packed.narrow(1, prompt.offset, static_cast<int64_t>(prompt.ids.size())).copy_(hidden);
    }
    release_text();
    return packed;
}

std::pair<int, int> MossPipeline::hires_size(const GenerateParams& req) {
    // (the client's exact target when it sent one: one float ratio cannot always land
    // both sides on the 16-pixel grid)
    if (req.hires_width > 0 && req.hires_height > 0)
        return {req.hires_width, req.hires_height};
    return {static_cast<int>(std::lround(req.width * req.hires_upscale / 16.0) * 16),
            static_cast<int>(std::lround(req.height * req.hires_upscale / 16.0) * 16)};
}

namespace {
int latent_extent(int pixels) { return std::max(1, (pixels + kLatentStride / 2) / kLatentStride); }

const PreparedAnimaImage& image_inputs(const GenerateParams& req, int width = 0, int height = 0) {
    if (!req.prepared_anima_image) throw std::logic_error("MOSS image GPU stage has no CPU-prepared inputs");
    const auto& prepared = *req.prepared_anima_image;
    if ((width && prepared.width != width) || (height && prepared.height != height))
        throw std::logic_error("MOSS prepared image geometry differs from its GPU stage");
    return prepared;
}

std::int64_t request_seed(const GenerateParams& req) {
    return req.seed == -1 ? static_cast<std::int64_t>(std::random_device{}()) : req.seed;
}

// [1,128,h,w] patched latent <-> [1,32,2h,2w] VAE latent (the 2x2 patch).
torch::Tensor unpatch(const torch::Tensor& z) {
    const auto b = z.size(0), c = z.size(1) / 4, h = z.size(2), w = z.size(3);
    return z.reshape({b, c, 2, 2, h, w}).permute({0, 1, 4, 2, 5, 3}).reshape({b, c, h * 2, w * 2});
}
torch::Tensor patch(const torch::Tensor& z) {
    const auto b = z.size(0), c = z.size(1), h = z.size(2) / 2, w = z.size(3) / 2;
    return z.reshape({b, c, h, 2, w, 2}).permute({0, 1, 3, 5, 2, 4}).reshape({b, c * 4, h, w});
}
}  // namespace

torch::Tensor MossPipeline::encode_pixels(const torch::Tensor& pixels) {
    torch::NoGradGuard no_grad;
    set_stage_kind(StageKind::VAE_ENCODE);
    auto vae = load_vae();
    const auto release = c10::make_scope_exit([this] { try { release_vae(); } catch (...) {} });
    SharedModuleGuard guard(impl_->vae_mu, impl_->device, SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, impl_->device);
    const auto tiles = selected_vae_tiles();
    auto z32 = tiled_vae_encode_mean(vae, pixels.to(impl_->device, torch::kFloat32), tiles.tile_size, 8, tiles.tile_batch);
    auto z = patch(z32.to(torch::kFloat32));
    const auto mean = vae->bn->running_mean.reshape({1, -1, 1, 1}).to(torch::kFloat32);
    const auto std = torch::sqrt(vae->bn->running_var.reshape({1, -1, 1, 1}).to(torch::kFloat32) + Flux2VAEImpl::bn_eps);
    return (z - mean) / std;
}

MossPipeline::InitLatentOutput MossPipeline::stage_init_latent(const GenerateParams& req) {
    torch::NoGradGuard no_grad;
    const int h = latent_extent(req.height), w = latent_extent(req.width);
    auto generator = make_job_generator(impl_->device, static_cast<std::uint64_t>(request_seed(req)));
    auto noise = build_init_noise_for(generator, req.subseed, req.subseed_strength, {1, 128, h, w}, impl_->device);
    if (req.init_image.empty()) return {noise, {}};
    if (distilled_request(req))
        throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant does not take a source image");
    InpaintConditioning inpaint;
    if (!req.init_mask.empty()) inpaint = stage_inpaint_encode(req, w * kLatentStride, h * kLatentStride);
    const auto& pixels = image_inputs(req, w * kLatentStride, h * kLatentStride);
    auto image = transfer_prepared_tensor(pixels.cropped, impl_->device);
    torch::Tensor repaint;
    if (!req.init_mask.empty() && req.inpaint_fill != 1) {
        repaint = transfer_prepared_tensor(pixels.mask_cropped, impl_->device);
        if (req.mask_blur > 0) repaint = mask_feather(repaint, static_cast<double>(req.mask_blur));
        if (req.inpaint_fill == 0) image = masking_fill(image, repaint, /*clamp01=*/false);
    }
    auto z0 = inpaint.clean.defined() && req.inpaint_fill != 0 ? inpaint.clean : encode_pixels(image);
    if (!req.init_mask.empty() && (req.inpaint_fill == 2 || req.inpaint_fill == 3) && repaint.defined()) {
        auto mask = torch::nn::functional::interpolate(repaint, torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>{h, w}).mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f).to(z0.dtype());
        auto seed = req.inpaint_fill == 2 ? at::randn(z0.sizes(), generator, z0.options()) : torch::zeros_like(z0);
        z0 = z0 * (1.0 - mask) + seed * mask;
    }
    const double sigma = moss_schedule(req, false).front();
    return {static_cast<float>(sigma) * noise + static_cast<float>(1.0 - sigma) * z0, std::move(inpaint)};
}

MossPipeline::InpaintConditioning MossPipeline::stage_inpaint_encode(const GenerateParams& req, int width, int height) {
    torch::NoGradGuard no_grad;
    if (req.init_image.empty() || req.init_mask.empty())
        throw std::logic_error("MOSS inpaint conditioning requires an image and mask");
    const int h = height / kLatentStride, w = width / kLatentStride;
    const auto& pixels = image_inputs(req, w * kLatentStride, h * kLatentStride);
    InpaintConditioning result;
    result.clean = encode_pixels(transfer_prepared_tensor(pixels.cropped, impl_->device));
    auto repaint = transfer_prepared_tensor(pixels.mask_cropped, impl_->device);
    if (req.mask_blur > 0) repaint = mask_feather(repaint, static_cast<double>(req.mask_blur));
    auto mask = torch::nn::functional::interpolate(repaint, torch::nn::functional::InterpolateFuncOptions()
        .size(std::vector<int64_t>{h, w}).mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f);
    result.keep = (1.0 - mask).to(impl_->device, result.clean.dtype()).contiguous();
    result.clean = result.clean.to(result.keep.dtype());
    return result;
}

torch::Tensor MossPipeline::run_sampler(const GenerateParams& req, const torch::Tensor& text,
                                        const torch::Tensor& x_init, const InpaintConditioning& inpaint, bool hires) {
    torch::NoGradGuard no_grad;
    if (!req.prepared_host || !req.prepared_host->moss_text)
        throw std::logic_error("MOSS denoise requires prepared text conditioning");
    const auto& prepared = *req.prepared_host->moss_text;
    const bool meta = impl_->device.is_meta();
    auto dit = load_dit(*req.prepared_host);
    SharedModuleGuard guard(impl_->dit_mu, impl_->device,
        dit->streamed() ? SharedModuleGuard::Mode::Exclusive : SharedModuleGuard::Mode::Shared);
    record_module_stream(*dit, impl_->device);
    const bool streamed = dit->streamed();
    const auto stream_release = c10::make_scope_exit([&dit, streamed] { if (streamed) dit->end_stream_session(); });
    if (streamed) dit->begin_stream_session();

    // LoRA factors: uploaded for this stage, applied from its scope only.
    MossAdapterScope::Records adapters;
    if (const auto factors = plan_factors(StageResourcePlanScope::current());
        factors && !factors->records.empty() && !impl_->dit_merged)
        adapters = moss_adapter_records(*dit, *factors, impl_->device);
    MossAdapterScope adapter_scope(adapters.empty() ? nullptr : &adapters);

    if (text.dim() != 3 || text.size(1) != prepared.tokens)
        throw std::logic_error("MOSS prepared text layout disagrees with execution");
    std::vector<std::optional<MossTextTokens>> tokens(prepared.prompts.size());
    const auto conditioning = [&](std::size_t index) -> const MossTextTokens& {
        auto& slot = tokens.at(index);
        if (!slot) {
            const auto& prompt = prepared.prompts.at(index);
            torch::Tensor bias;
            if (!prompt.bias.empty()) {
                auto host = torch::from_blob(const_cast<float*>(prompt.bias.data()),
                    {static_cast<int64_t>(prompt.bias.size())}, torch::TensorOptions().dtype(torch::kFloat32));
                bias = meta ? host.to(impl_->device) : transfer_prepared_tensor(host, impl_->device);
            }
            slot = dit->embed_text(text.narrow(1, prompt.offset, static_cast<int64_t>(prompt.ids.size())), bias);
        }
        return *slot;
    };
    const auto& schedule = hires ? prepared.hires : prepared.base;
    if (meta) {
        // The replay walks two steps only; every prompt the full walk embeds
        // (each embedding lives for the whole stage) is embedded up front so
        // the trace prices them all.
        const bool uses_negative = !distilled_request(req) && std::abs(moss_cfg(req) - 1.0f) > 1e-3f;
        if (prepared.composable)
            for (const auto& entry : prepared.composable_prompts) (void)conditioning(entry.second);
        else {
            (void)conditioning(prepared.positive);
            for (const auto& entry : schedule.positive) (void)conditioning(entry.second);
        }
        if (uses_negative) {
            (void)conditioning(prepared.negative);
            for (const auto& entry : schedule.negative) (void)conditioning(entry.second);
        }
    }
    const auto pick = [&](const std::vector<std::pair<int, std::size_t>>& entries, std::size_t fallback, int step) {
        for (const auto& [end, index] : entries) if (step + 1 <= end) return index;
        return fallback;
    };

    // ---- the distilled 8-step data-space sampler ----
    if (distilled_request(req)) {
        if (hires) throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant has no hires pass");
        const auto& space = moss_distill_space();
        const int steps = std::min<int>(schedule.steps, static_cast<int>(space.step_codes.size()));
        // The distillation's fp32 time MLP and modulation biases, for this stage.
        MossTimeOverride time;
        {
            const auto file = req.prepared_host->bundle.moss_distill_time.read();
            const auto take = [&](const char* key) {
                auto host = file->materialize_ready(key, torch::kFloat32);
                return meta ? host.to(impl_->device) : transfer_prepared_tensor(host, impl_->device);
            };
            time.first_weight = take("time_embedding.0.weight");
            time.first_bias = take("time_embedding.0.bias");
            time.second_weight = take("time_embedding.2.weight");
            time.second_bias = take("time_embedding.2.bias");
            time.modulation_bias = take("shared_block_modulation.bias");
            time.head_bias = take("video_head_modulation.bias");
        }
        auto mix = meta ? space.mix.to(impl_->device) : transfer_prepared_tensor(space.mix, impl_->device);
        auto z = x_init.to(torch::kFloat32);
        auto x0 = torch::zeros_like(z);
        const int replayed = meta ? std::min(steps, 2) : steps;
        for (int r = 0; r < replayed; ++r) {
            auto x = z + torch::einsum("oc,bchw->bohw", {mix, x0});
            torch::Tensor v;
            if (prepared.composable) {
                for (const auto& [weight, index] : prepared.composable_prompts) {
                    auto part = dit->forward(x, space.step_codes[static_cast<std::size_t>(r)], conditioning(index), {}, &time);
                    v = v.defined() ? v + weight * part : weight * part;
                }
            } else {
                v = dit->forward(x, space.step_codes[static_cast<std::size_t>(r)],
                                 conditioning(pick(schedule.positive, prepared.positive, r)), {}, &time);
            }
            x0 = z - v;
        }
        release_dit();
        return x0;
    }

    // ---- the release sampler (and the flow sampler menu) ----
    auto sig = moss_schedule(req, hires);
    const float cfg = moss_cfg(req);
    const bool guided = std::abs(cfg - 1.0f) > 1e-3f;
    const auto settings = moss_settings();
    // Whether any step of the full walk falls inside the guidance interval: the
    // two-step replay then runs the negative branch, so its peak holds it.
    bool any_guided_step = false;
    for (std::size_t i = 0; guided && i + 1 < sig.size(); ++i) {
        const double fraction = static_cast<double>(i) / static_cast<double>(sig.size() - 1);
        if (fraction >= settings.cfg_interval_low && fraction <= settings.cfg_interval_high) any_guided_step = true;
    }
    if (meta && sig.size() > 3) sig = {sig[0], sig[1], sig.back()};   // every step allocates alike
    const int count = static_cast<int>(sig.size());
    const bool inpaint_active = !req.init_mask.empty() && !req.init_image.empty();
    if (inpaint_active && (!inpaint.clean.defined() || !inpaint.keep.defined()))
        throw std::logic_error("MOSS inpaint denoise requires staged clean latent and keep mask");
    auto inpaint_generator = make_job_generator(impl_->device,
        static_cast<std::uint64_t>((req.seed == -1 ? 0x51A7 : req.seed) ^ 0x1717));
    DenoiseFn denoise = [&](const torch::Tensor& x, double sigma) -> torch::Tensor {
        int index = 0; double best = 1e300;
        for (int i = 0; i < count; ++i)
            if (const double d = std::abs(sig[static_cast<std::size_t>(i)] - sigma); d < best) { best = d; index = i; }
        const double fraction = count > 1 ? static_cast<double>(index) / (count - 1) : 0.0;
        torch::Tensor input = x;
        if (inpaint_active) {
            auto noise = at::randn(inpaint.clean.sizes(), inpaint_generator, inpaint.clean.options());
            auto noised = inpaint.clean * (1.0 - sigma) + noise * sigma;
            input = x * (1.0 - inpaint.keep) + noised * inpaint.keep;
        }
        // The model's time: diffusers' timestep, sigma * 1000 in float32.
        const double timestep = static_cast<double>(static_cast<float>(sigma) * 1000.0f);
        torch::Tensor v;
        if (prepared.composable) {
            for (const auto& [weight, idx] : prepared.composable_prompts) {
                auto part = dit->forward(input, timestep, conditioning(idx));
                v = v.defined() ? v + weight * part : weight * part;
            }
        } else {
            v = dit->forward(input, timestep, conditioning(pick(schedule.positive, prepared.positive, index)));
        }
        const bool apply_cfg = meta ? any_guided_step
            : guided && fraction >= settings.cfg_interval_low && fraction <= settings.cfg_interval_high;
        if (apply_cfg) {
            auto uncond = dit->forward(input, timestep, conditioning(pick(schedule.negative, prepared.negative, index)),
                                       settings.uncond_skip_layers);
            v = uncond + cfg * (v - uncond);
        }
        auto denoised = input - static_cast<float>(sigma) * v;
        if (!inpaint_active) return denoised;
        return apply_inpaint_blend(denoised, inpaint.clean, inpaint.keep, sigma, req.soft_inpainting,
            std::max(0.0, static_cast<double>(req.soft_mask_blend_power)),
            std::max(0.0, static_cast<double>(req.soft_mask_blend_scale)),
            std::max(0.01, static_cast<double>(req.soft_inpaint_detail_preservation)));
    };
    const auto sampler_name = moss_sampler(req);
    if (!sampler_supported("moss", sampler_name))
        throw std::runtime_error("invalid sampler '" + sampler_name + "' for MOSS-Image models");
    const auto key = normalize_sampler_key(sampler_name);
    const std::vector<float> floats(sig.begin(), sig.end());
    auto sigmas = torch::tensor(floats, torch::TensorOptions().dtype(torch::kFloat32));
    auto generator = make_job_generator(impl_->device, static_cast<std::uint64_t>(request_seed(req)) + 1);
    const double noise_scale = hires ? 0.0 : 1.0;
    torch::Tensor out;
    const auto x = x_init.to(torch::kFloat32);
    if (key == "ersde")
        out = sample_er_sde_rf(x, sigmas, denoise, &generator, noise_scale, 3, sig.front());
    else if (key == "eulera")
        out = sample_euler_ancestral_rf(x, sigmas, denoise, &generator, noise_scale, noise_scale);
    else
        out = sample(parse_sampler(sampler_name).value_or(Sampler::Euler), x, sigmas, denoise, &generator,
                     noise_scale, noise_scale);
    release_dit();
    return out;
}

torch::Tensor MossPipeline::stage_dit_sample(const GenerateParams& req, const torch::Tensor& text,
                                             const torch::Tensor& x_init, const InpaintConditioning& inpaint) {
    return run_sampler(req, text, x_init, inpaint, false);
}

torch::Tensor MossPipeline::stage_dit_sample_hires(const GenerateParams& req, const torch::Tensor& text,
                                                   const torch::Tensor& x_init, const InpaintConditioning& inpaint) {
    return run_sampler(req, text, x_init, inpaint, true);
}

torch::Tensor MossPipeline::stage_vae_decode(const GenerateParams& req, const torch::Tensor& latent) {
    torch::NoGradGuard no_grad;
    auto vae = load_vae();
    const auto release = c10::make_scope_exit([this] { try { release_vae(); } catch (...) {} });
    SharedModuleGuard guard(impl_->vae_mu, impl_->device, SharedModuleGuard::Mode::Shared);
    record_module_stream(*vae, impl_->device);
    const auto tiles = selected_vae_tiles();
    const auto mean = vae->bn->running_mean.reshape({1, -1, 1, 1}).to(torch::kFloat32);
    const auto std = torch::sqrt(vae->bn->running_var.reshape({1, -1, 1, 1}).to(torch::kFloat32) + Flux2VAEImpl::bn_eps);
    auto z32 = unpatch(latent.to(torch::kFloat32) * std + mean);
    set_stage_kind(tiles.tile_size > 0 && (tiles.tile_size < z32.size(2) || tiles.tile_size < z32.size(3))
        ? StageKind::VAE_DECODE_TILED : StageKind::VAE_DECODE);
    auto decoded = tiled_vae_decode(vae, z32, tiles.tile_size, 8, tiles.tile_batch).clamp(-1.0f, 1.0f);
    // Inpaint "only masked": paste the processed box back into the original.
    const int height = static_cast<int>(latent.size(2)) * kLatentStride;
    const int width = static_cast<int>(latent.size(3)) * kLatentStride;
    if (!req.init_image.empty() && !req.init_mask.empty() && req.inpaint_full_res && req.hires_upscale <= 1.001f) {
        const auto& pixels = image_inputs(req, width, height);
        if (pixels.box.full_res) {
            namespace F = torch::nn::functional;
            auto original = transfer_prepared_tensor(pixels.original, impl_->device);
            auto overlay = transfer_prepared_tensor(pixels.mask_original, impl_->device);
            if (req.mask_blur > 0) overlay = mask_feather(overlay, static_cast<double>(req.mask_blur));
            overlay = overlay.clamp(0.0f, 1.0f);
            const auto& box = pixels.box;
            auto patched = F::interpolate(decoded.to(torch::kFloat32), F::InterpolateFuncOptions()
                .size(std::vector<int64_t>{box.y2 - box.y1, box.x2 - box.x1}).mode(torch::kBicubic)
                .align_corners(false)).clamp(-1.0f, 1.0f);
            auto pasted = original.clone();
            pasted.slice(2, box.y1, box.y2).slice(3, box.x1, box.x2).copy_(patched);
            decoded = original * (1.0 - overlay) + pasted * overlay;
        }
    }
    return decoded;
}

GeneratedImage MossPipeline::stage_pack_image(const GenerateParams&, const torch::Tensor& image) {
    auto normalized = image.clamp(-1.0, 1.0);
    normalized.add_(1.0).mul_(127.5).round_().clamp_(0.0, 255.0);
    auto bytes = transfer_prepared_tensor(normalized.to(torch::kByte), torch::kCPU);
    bytes = bytes.squeeze(0).permute({1, 2, 0}).contiguous();
    GeneratedImage out;
    out.height = static_cast<int>(bytes.size(0));
    out.width = static_cast<int>(bytes.size(1));
    out.rgb.assign(bytes.data_ptr<uint8_t>(), bytes.data_ptr<uint8_t>() + bytes.numel());
    return out;
}

torch::Tensor MossPipeline::stage_decode_init_pixels(const GenerateParams& req) {
    if (req.init_image.empty()) throw std::runtime_error("MOSS enhance: no init_image");
    return transfer_prepared_tensor(image_inputs(req).original, impl_->device);
}

torch::Tensor MossPipeline::stage_esrgan_upscale(const GenerateParams& req, const torch::Tensor& base) {
    torch::NoGradGuard no_grad;
    const auto device = impl_->device;
    const auto [hr_w, hr_h] = hires_size(req);
    auto image01 = ((base.to(device, torch::kFloat32).clamp(-1.0f, 1.0f) + 1.0f) * 0.5f).contiguous();
    const std::string name = req.hires_upscaler.empty() || req.hires_upscaler == "latent"
        ? std::string("RealESRGAN_x2plus") : req.hires_upscaler;
    auto slot = global_upscaler_cache().get_slot(name, device);
    auto& net = slot.net;
    auto result = esrgan_tiled_upscale(device, device.is_cuda() ? &Gpus::instance().card(device.index()) : nullptr,
        slot, net, image01, {}, 0, 1, 10, false);
    auto up = result.img01;
    if (static_cast<int>(up.size(2)) != hr_h || static_cast<int>(up.size(3)) != hr_w) {
        namespace F = torch::nn::functional;
        up = F::interpolate(up, F::InterpolateFuncOptions().size(std::vector<int64_t>{hr_h, hr_w})
            .mode(torch::kBicubic).align_corners(false)).clamp(0.0f, 1.0f);
    }
    return up.mul(2.0f).sub(1.0f);
}

torch::Tensor MossPipeline::stage_hires_encode(const GenerateParams& req, const torch::Tensor& upscaled) {
    torch::NoGradGuard no_grad;
    auto z = encode_pixels(upscaled.to(impl_->device, torch::kFloat32).contiguous());
    auto generator = make_job_generator(impl_->device,
        static_cast<std::uint64_t>(request_seed(req)) ^ 0x9E3779B97F4A7C15ULL);
    auto noise = torch::randn(z.sizes(), generator, z.options());
    const double sigma = moss_schedule(req, true).front();
    return static_cast<float>(sigma) * noise + static_cast<float>(1.0 - sigma) * z;
}

torch::Tensor MossPipeline::stage_hires_init(const GenerateParams& req, const torch::Tensor& base_latent) {
    torch::NoGradGuard no_grad;
    const auto [hr_w, hr_h] = hires_size(req);
    // Interpolate the VAE's own 32-channel /8 latent (the batch norm is a
    // per-channel affine map, so it commutes), then patch again.
    namespace F = torch::nn::functional;
    auto z32 = F::interpolate(unpatch(base_latent.to(torch::kFloat32)), F::InterpolateFuncOptions()
        .size(std::vector<int64_t>{hr_h / 8, hr_w / 8}).mode(torch::kBilinear).align_corners(false));
    auto z = patch(z32);
    auto generator = make_job_generator(impl_->device,
        static_cast<std::uint64_t>(request_seed(req)) ^ 0x9E3779B97F4A7C15ULL);
    auto noise = torch::randn(z.sizes(), generator, z.options());
    const double sigma = moss_schedule(req, true).front();
    return static_cast<float>(sigma) * noise + static_cast<float>(1.0 - sigma) * z;
}

torch::Tensor MossPipeline::stage_encode_init_only(const GenerateParams& req) {
    if (req.init_image.empty()) throw std::runtime_error("MOSS enhance: no init_image");
    const int h = latent_extent(req.height), w = latent_extent(req.width);
    const auto& pixels = image_inputs(req, w * kLatentStride, h * kLatentStride);
    return encode_pixels(transfer_prepared_tensor(pixels.original, impl_->device));
}

// ---- resource planning ------------------------------------------------------------

namespace {
std::size_t module_bytes(torch::nn::Module& module) {
    std::size_t bytes = 0;
    for (const auto& [key, tensor] : module_tensors(module))
        bytes = checked_resource_add(bytes, aligned_device_tensor_bytes(tensor.nbytes()));
    return bytes;
}

std::size_t master_bytes(const Weights& weights, const std::function<bool(const std::string&)>& include) {
    std::size_t bytes = 0;
    for (const auto& key : weights.keys())
        if (!include || include(key)) bytes = checked_resource_add(bytes, weights.get(key)->nbytes());
    return bytes;
}

}  // namespace

std::vector<StageResourcePlan> MossPipeline::resource_plans(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& inputs, const GenerateParams& request, int width, int height) {
    if (!request.prepared_host) throw std::logic_error("MOSS planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    const auto op = stage.op_tag();
    const auto dtype = c10::kBFloat16;
    const bool text = op == "moss_text_encode";
    const bool denoise = op.find("dit_sample") != std::string::npos;
    const bool decode = op.find("vae_decode") != std::string::npos;
    const bool encode = op == "moss_hires_encode" || op == "moss_enhance_encode" || op == "moss_inpaint_encode" ||
                        (op == "moss_init_latent" && !request.init_image.empty());
    const bool vae = decode || encode;
    std::vector<torch::Tensor> metadata;
    for (const auto& value : inputs)
        metadata.push_back(torch::empty_strided(value.sizes(), value.strides(), value.options().device(torch::kMeta)));

    auto dit_master = prepared.moss_dit_weights ? prepared.moss_dit_weights->snapshot() : nullptr;
    const auto text_master = prepared.moss_text_weights ? prepared.moss_text_weights->snapshot() : nullptr;
    auto factors = prepared.dit_lora_factors ? prepared.dit_lora_factors->snapshot() : nullptr;
    if (denoise && !dit_master) throw std::logic_error("MOSS DiT planning preceded weight preparation");
    // A pending bake: this stage merges the stack on its card as it loads the
    // clean DiT, and its card copy is the baked master's.
    const auto pending_bake = denoise && prepared.moss_bake ? prepared.moss_bake->pending() : nullptr;
    const bool merging = pending_bake && dit_master->key() == pending_bake->plan.clean_key;
    // Snapshots taken across the merge's publish: once merged, the merged master
    // runs (as load_dit does), with no factors.
    if (denoise && !pending_bake && prepared.moss_bake)
        if (auto done = prepared.moss_bake->baked_for(dit_master->key())) {
            dit_master = std::move(done);
            factors = nullptr;
        }
    const auto dit_identity = !denoise ? ContentKey{} : merging ? pending_bake->plan.key : dit_master->key();
    if (text && !text_master) throw std::logic_error("MOSS text planning preceded weight preparation");

    const int latent_w = std::max(1, (width > 0 ? width : request.width) / 8);
    const int latent_h = std::max(1, (height > 0 ? height : request.height) / 8);
    std::vector<int> tiles{0};
    if (vae && request.vae_tile_size > 0) tiles = {request.vae_tile_size};
    else if (vae) {
        const int extent = std::max(latent_w, latent_h);
        // Never below 32 latent units (256 px): the FLUX.2 VAE's mid-block
        // attention sees one tile at a time, and smaller tiles (whose 8-unit
        // overlap collapses to a sliver) leave a visible square grid. Memory
        // short of a 32 tile is made by eviction, not by smaller tiles.
        for (int tile = extent / 2; tile >= kMossMinVaeTile; tile /= 2) tiles.push_back(tile);
    }
    const auto* dispatcher = dispatcher_for_generate();
    int maximum_batch = request.vae_tile_batch > 0 ? request.vae_tile_batch
        : (dispatcher ? std::max(1, dispatcher->defaults().vae_tile_batch) : 1);
    if (encode && request.vae_enc_tile_batch > 0) maximum_batch = request.vae_enc_tile_batch;

    // Weights are the same for every tile candidate: measured once on Meta.
    std::size_t text_resident = 0, text_upload = 0;
    std::size_t dit_resident = 0, dit_upload = 0, dit_blocks = 0, dit_block_upload = 0;
    std::size_t vae_resident = 0, vae_upload = 0;
    MossDitConfig dit_config;
    std::vector<StreamingLayoutPlan> block_layouts;
    if (text) {
        MetaAllocationTraceScope weights(512);
        auto shape = shape_text(text_config_of(prepared.bundle.text_encoder));
        const auto loaded = restore_module_from_host(*shape, text_master->weights, torch::kMeta, dtype);
        if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
            throw std::logic_error("MOSS text master does not match its module");
        text_resident = weights.live_bytes();
        text_upload = master_bytes(text_master->weights, [](const std::string& key) {
            return !key.starts_with("embed_tokens."); });
    }
    if (denoise) {
        dit_config = dit_config_of(prepared.bundle.primary);
        // A daemon config fault, refused before any GPU work (not a request error).
        for (const int layer : moss_settings().uncond_skip_layers)
            if (layer >= static_cast<int>(dit_config.layers))
                throw std::runtime_error("MOSS config: [moss] uncond_skip_layers block " + std::to_string(layer) +
                                         " is outside the DiT's " + std::to_string(dit_config.layers) + " blocks");
        MetaAllocationTraceScope weights(512);
        auto shape = shape_dit(dit_config);
        const auto loaded = restore_module_from_host(*shape, dit_master->weights, torch::kMeta, dtype);
        if (!loaded.missing.empty() || !loaded.shape_mismatches.empty())
            throw std::logic_error("MOSS DiT master does not match its module");
        dit_resident = weights.live_bytes();
        dit_upload = master_bytes(dit_master->weights, {});
        dit_block_upload = master_bytes(dit_master->weights, [](const std::string& key) { return key.starts_with("layers."); });
        for (std::size_t index = 0; index < shape->layers->size(); ++index) {
            const auto layout = module_layout(*shape->layers[index], dtype);
            dit_blocks = checked_resource_add(dit_blocks, layout.bytes);
            if (std::none_of(block_layouts.begin(), block_layouts.end(),
                             [&](const auto& existing) { return existing.layout_hash == layout.hash; }))
                block_layouts.push_back({"moss-block-" + std::to_string(index), layout.hash, layout.bytes});
        }
    }
    if (vae) {
        ShapeModuleConstructionScope shape;
        Flux2VAE model;
        for (const auto& [key, tensor] : module_tensors(*model)) {
            const auto source = prepared.bundle.vae.get(key);
            if (!source || source->shape != tensor.sizes().vec())
                throw std::logic_error("MOSS VAE source differs from module: " + key);
            const auto bytes = ResourceLiveness::bytes(tensor.sizes().vec(), torch::kFloat32);
            vae_resident = checked_resource_add(vae_resident, aligned_device_tensor_bytes(bytes));
            vae_upload = checked_resource_add(vae_upload, bytes);
        }
    }

    std::vector<StageResourcePlan> alternatives;
    for (const auto tile : tiles) {
      for (int batch = tile ? maximum_batch : 1;; batch = std::max(1, batch / 2)) {
        auto plan = std::make_shared<StageResourcePlan>();
        plan->representation = "moss:" + op + ":" + std::to_string(tile) + ":" + std::to_string(batch);
        plan->tile_width = plan->tile_height = tile;
        plan->tile_batch = batch;
        plan->complete = true;
        if (vae) plan->forward_count = 0;
        auto reference = stage.model_ref();
        if (text) {
            reference.subkind = ModelSubkind::MossText;
            plan->retained_components.push_back({reference,
                component_representation_hash(text_master->key().hash, dtype, "moss_text")});
            plan->resident_weights_bytes = text_resident;
            plan->initial_h2d_bytes = text_upload;
        }
        if (denoise) {
            reference.subkind = ModelSubkind::MossDit;
            plan->retained_components.push_back({reference,
                component_representation_hash(dit_identity.hash, dtype, "moss_dit")});
            plan->resident_weights_bytes = dit_resident;
            plan->initial_h2d_bytes = dit_upload;
            if (factors) {
                // Factors upload per stage, to fold on the card at run time or
                // to merge as the DiT loads: the replay's trace prices the fold's
                // device bytes (the merge's are added below); only the copy is
                // declared here.
                for (const auto& record : factors->records)
                    for (const auto& tensor : {record.A, record.B, record.D, record.bias_delta})
                        if (tensor.defined())
                            plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, tensor.nbytes());
            }
        }
        if (vae) {
            reference.subkind = ModelSubkind::MossVae;
            plan->retained_components.push_back({reference,
                component_representation_hash(vae_payload(prepared.bundle.vae), torch::kFloat32, "moss_vae")});
            plan->resident_weights_bytes = checked_resource_add(plan->resident_weights_bytes, vae_resident);
            plan->initial_h2d_bytes = checked_resource_add(plan->initial_h2d_bytes, vae_upload);
        }

        MossPipeline pipeline(torch::Device(torch::kMeta), dtype);
        pipeline.set_bundle(prepared.bundle);
        {
            // The components the replay runs, shape-only, bound to Meta storage.
            ShapeModuleConstructionScope shape;
            if (text) {
                pipeline.impl_->text = shape_text(text_config_of(prepared.bundle.text_encoder));
                (void)restore_module_from_host(*pipeline.impl_->text, text_master->weights, torch::kMeta, dtype);
            }
            if (denoise) {
                pipeline.impl_->dit = shape_dit(dit_config);
                (void)restore_module_from_host(*pipeline.impl_->dit, dit_master->weights, torch::kMeta, dtype);
                pipeline.impl_->dit_payload_held = dit_identity.hash;
                pipeline.impl_->dit_merged = merging || ModelType::of(dit_master->key().ref).role == ModelRole::Bake;
            }
            if (vae) {
                pipeline.impl_->vae = Flux2VAE();
                pipeline.impl_->vae->to(torch::kMeta, torch::kFloat32);
            }
        }
        // The replay's loaders read the prepared masters from the committed
        // plan, as execution does; the cached declaration carries none (the
        // caller attaches them per attempt).
        auto replay_plan = std::make_shared<StageResourcePlan>(*plan);
        if (text) replay_plan->prepared_models.push_back(text_master);
        if (denoise) {
            replay_plan->prepared_models.push_back(dit_master);
            if (factors) replay_plan->prepared_models.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors));
        }
        StageResourcePlanScope selection(replay_plan);
        MetaOperatorPlanningScope operators(card.cuda_index(), *plan, card.total_vram_bytes());
        torch::AutoGradMode grad(false);
        MetaAllocationTraceScope trace(512, true);
        torch::Tensor output;
        InpaintConditioning inpaint_output;
        auto meta_request = request;
        if (denoise) {
            const bool has_inpaint = !request.init_image.empty() && !request.init_mask.empty();
            if (metadata.size() != (has_inpaint ? std::size_t{4} : std::size_t{2}))
                throw std::logic_error("MOSS denoise retained-input declaration is incomplete");
            InpaintConditioning inpaint;
            if (has_inpaint) inpaint = {metadata[2], metadata[3]};
            output = op.find("hires") != std::string::npos
                ? pipeline.stage_dit_sample_hires(meta_request, metadata[0], metadata[1], inpaint)
                : pipeline.stage_dit_sample(meta_request, metadata[0], metadata[1], inpaint);
        } else if (text) output = pipeline.stage_text_encode(meta_request);
        else if (decode) output = pipeline.stage_vae_decode(meta_request, metadata.at(0));
        else if (op == "moss_hires_encode") output = pipeline.stage_hires_encode(meta_request, metadata.at(0));
        else if (op == "moss_enhance_encode") output = pipeline.stage_encode_init_only(meta_request);
        else if (op == "moss_init_latent") {
            auto initial = pipeline.stage_init_latent(meta_request);
            output = std::move(initial.noise);
            inpaint_output = std::move(initial.inpaint);
        } else if (op == "moss_inpaint_encode") {
            inpaint_output = pipeline.stage_inpaint_encode(meta_request, width, height);
            output = inpaint_output.clean;
        } else if (op == "moss_hires_latent") output = pipeline.stage_hires_init(meta_request, metadata.at(0));
        else if (op == "moss_enhance_source") output = pipeline.stage_decode_init_pixels(meta_request);
        else throw std::logic_error("MOSS operation has no resource implementation: " + op);
        plan->output_bytes = output.defined() ? aligned_device_tensor_bytes(output.nbytes()) : 0;
        if (inpaint_output.clean.defined() && !inpaint_output.clean.is_alias_of(output))
            plan->output_bytes = checked_resource_add(plan->output_bytes,
                aligned_device_tensor_bytes(inpaint_output.clean.nbytes()));
        if (inpaint_output.keep.defined())
            plan->output_bytes = checked_resource_add(plan->output_bytes,
                aligned_device_tensor_bytes(inpaint_output.keep.nbytes()));
        const auto peak = trace.peak_bytes();
        const auto described = checked_resource_add(plan->output_bytes, plan->library_workspace_bytes);
        plan->activation_bytes = peak > described ? peak - described : 0;
        // The merge runs as the DiT loads, before any forward: the larger of the two.
        if (merging) plan->activation_bytes = std::max(plan->activation_bytes, pending_bake->plan.device_bytes);
        plan->workspace_reuse_bytes = trace.graph_pool_bytes();
        if (denoise) {
            // The replay ran two steps (each allocates alike); every forward is priced.
            const auto& moss_text = *request.prepared_host->moss_text;
            const auto& schedule = op.find("hires") != std::string::npos ? moss_text.hires : moss_text.base;
            const std::uint64_t branches = moss_text.composable ? moss_text.composable_prompts.size() : 1;
            const bool guided = std::abs(moss_cfg(request) - 1.0f) > 1e-3f && !distilled_request(request);
            const auto steps = static_cast<std::uint64_t>(std::max(1, schedule.steps));
            std::uint64_t guided_steps = 0;
            if (guided) {
                // As run_sampler: step i's fraction is i / steps over the schedule's points.
                const auto settings = moss_settings();
                for (std::uint64_t i = 0; i < steps; ++i) {
                    const double fraction = static_cast<double>(i) / static_cast<double>(steps);
                    if (fraction >= settings.cfg_interval_low && fraction <= settings.cfg_interval_high) ++guided_steps;
                }
            }
            plan->forward_count = steps * branches + guided_steps;
            const auto replayed = pipeline.impl_->dit->metadata_forward_count;
            if (!replayed) throw std::logic_error("MOSS metadata sampling executed no forwards");
            plan->compute_operations *= static_cast<double>(plan->forward_count) / static_cast<double>(replayed);
            plan->operator_invocations = static_cast<std::uint64_t>(
                static_cast<double>(plan->operator_invocations) * plan->forward_count / replayed);
        }
        if (text) plan->forward_count = request.prepared_host->moss_text->prompts.size();
        if (denoise && factors)
            spdlog::info("[moss-bake] plan {} on cuda:{}: merging={} merged={} resident={:.1f} MiB activation={:.1f} MiB "
                         "merge_working_set={:.1f} MiB h2d={:.1f} MiB",
                         plan->representation, card.cuda_index(), merging, pipeline.impl_->dit_merged,
                         plan->resident_weights_bytes / 1048576.0, plan->activation_bytes / 1048576.0,
                         merging ? pending_bake->plan.device_bytes / 1048576.0 : 0.0,
                         plan->initial_h2d_bytes / 1048576.0);
        alternatives.push_back(*plan);
        // A merge runs on the resident DiT (the whole of it, as it loads): never streamed.
        const bool stream_dit = denoise && runtime_tuning().stream_always("moss_dit") && !merging;
        if (stream_dit) {
            if (dit_config.int8)
                throw std::runtime_error("MOSS: always_stream moss_dit requires the dense DiT (INT8 streams are not implemented)");
            alternatives.pop_back();
            const int max_depth = std::min(static_cast<int>(dit_config.layers),
                std::max(1, dispatcher ? dispatcher->defaults().prefetch_depth : 1));
            for (int depth = 1; depth <= max_depth; ++depth) {
                auto streamed = *plan;
                streamed.compute_reference = plan->representation;
                streamed.representation += ":streamed:" + std::to_string(depth);
                streamed.streamed = true;
                streamed.prefetch_depth = depth;
                streamed.streaming_layouts = block_layouts;
                streamed.resident_weights_bytes -= std::min(streamed.resident_weights_bytes, dit_blocks);
                streamed.initial_h2d_bytes -= std::min(streamed.initial_h2d_bytes, dit_block_upload);
                streamed.h2d_bytes_per_forward = dit_block_upload;
                streamed.streaming_ring_bytes = 0;
                for (const auto& layout : block_layouts)
                    streamed.streaming_ring_bytes = checked_resource_add(streamed.streaming_ring_bytes,
                        checked_resource_mul(static_cast<std::size_t>(depth + 1), layout.entry_bytes));
                auto ref = stage.model_ref(); ref.subkind = ModelSubkind::MossDit;
                streamed.retained_components = {{ref, component_representation_hash(
                    dit_payload(dit_master->key(), true, depth), dtype, "moss_dit")}};
                alternatives.push_back(std::move(streamed));
            }
        }
        if (batch == 1) break;
      }
    }
    return alternatives;
}

}  // namespace foxburrow
