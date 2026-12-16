// MOSS-Image pipeline (moss_pipeline.hpp).
//
// Reference: OpenMOSS pipeline_moss_image.py (the release pipeline) and
// ComfyUI's native MOSS support. The structure is Anima's: prepared host masters
// in the model pools, content-addressed per-card component stores, stage
// methods that run identically on a card and on the Meta device, and resource
// plans that are an exact Meta replay of those methods.

#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/fp_cache.hpp"
#include "foxburrow/versioned_file_cache.hpp"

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
#include "foxburrow/fbcache.hpp"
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
#include <cstring>
#include <cctype>
#include <chrono>
#include <cmath>
#include <future>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <mutex>
#include <sys/stat.h>
#include <set>
#include <atomic>

namespace foxburrow {

// ---- settings ----------------------------------------------------------------

namespace {
std::mutex g_settings_mu;
MossSettings g_settings;
constexpr std::int64_t kMaxPromptTokens = 4096;
constexpr int kLatentStride = 16;        // pixels per latent cell (VAE /8, then the 2x2 patch)
constexpr int kMossMinVaeTile = 32;      // smallest VAE tile, in /8 latent units (256 px)
// The overlap of two VAE tiles, in /8 latent units: a quarter of the tile (at
// least 8). Tiles are now the fallback only (the streamed VAE fits a whole
// picture most of the time); when they run, a wider overlap gives the cosine
// blend more room to hide what tone difference is left.
constexpr int moss_vae_overlap(int tile) { return std::max(8, tile / 4); }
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

std::filesystem::path moss_edit_adapter() { return moss_path(moss_settings().edit_adapter); }

std::shared_ptr<const MossFullPrecision> moss_full_precision_of(const std::filesystem::path& dit) {
    const auto settings = moss_settings();
    const auto found = settings.full_precision.find(dit.filename().string());
    if (found == settings.full_precision.end()) return nullptr;
    const auto resolve = [&](const std::string& file) {
        const std::filesystem::path path(file);
        if (path.is_absolute()) return path;
        if (settings.dir.empty())
            throw std::runtime_error("MOSS: [moss-full-precision] " + file + " is relative and [dirs] moss is not set");
        return settings.dir / path;
    };
    auto full = std::make_shared<MossFullPrecision>();
    // Only the blocks: a stack merges into nothing else at full precision.
    full->weights = ModelSource(resolve(found->second.weights)).selected({"layers."});
    for (const auto& [file, strength] : found->second.loras)
        full->loras.emplace_back(ModelSource(resolve(file)), strength);
    return full;
}

std::shared_ptr<const MossFullPrecisionFiles> read_moss_full_precision(const PreparedGenerateHost& prepared) {
    if (!prepared.moss_full_precision) throw std::logic_error("MOSS job has no full-precision source to read");
    auto full = std::make_shared<MossFullPrecisionFiles>();
    full->sources = prepared.moss_full_precision;
    full->weights = prepared.moss_full_precision->weights.read();
    for (const auto& [lora, strength] : prepared.moss_full_precision->loras) full->loras.push_back(lora.read());
    return full;
}

namespace {
// A full-precision source's content identity, kept across starts in an
// .fpcache beside it (the registry's rows, schema 3: a digest is reused only at
// the exact file version it was computed for), so a start hashes a file once.
// Adopts the digest stored for this exact version of `file`; false when there is none.
bool adopt_full_precision_identity(const std::filesystem::path& file) {
    const auto version = FileVersion::read(file);
    if (!version) throw std::runtime_error("cannot read " + file.string());
    const auto stamp = [](const std::string& token) {   // (the device is not compared: see the registry)
        const auto colon = token.find(':');
        return colon == std::string::npos ? token : token.substr(colon + 1);
    };
    FpCache cache(file.parent_path());
    cache.load();
    const auto row = cache.get(file.filename().string());
    if (!row || row->sha256.empty()) return false;
    const auto v = row->extras.find("v");
    const auto stored = row->extras.find("file_version");
    if (v == row->extras.end() || v->second != "3" || stored == row->extras.end() ||
        stamp(stored->second) != stamp(version->token()))
        return false;
    remember_file_content_identity(file, *version, row->sha256);
    return true;
}

// Hashes `file` and stores the digest beside it.
void hash_full_precision_identity(const std::filesystem::path& file, spdlog::logger& log) {
    const auto name = file.filename().string();
    const auto begin = std::chrono::steady_clock::now();
    const auto identity = file_content_identity(file);
    FpRow row;
    row.file = name;
    row.size = static_cast<std::uintmax_t>(identity.version.size);
    row.mtime_ns = static_cast<std::int64_t>(identity.version.modified.tv_sec) * 1000000000LL +
                   identity.version.modified.tv_nsec;
    row.sha256 = identity.sha256;
    row.extras = {{"v", "3"}, {"file_version", identity.version.token()}};
    FpCache cache(file.parent_path());
    cache.load();
    cache.put(row);
    log.info("[moss-bake] full-precision source {} hashed in {:.1f}s", file.string(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}
}  // namespace

void check_moss_full_precision() {
    const auto settings = moss_settings();
    if (settings.dir.empty()) return;
    std::error_code error;
    if (!std::filesystem::is_directory(settings.dir, error)) return;   // (no MOSS files on this burrow)
    // The MOSS DiTs the registry serves: INT8 block weights by their header (a
    // full-precision source, a LoRA or an adapter kept beside them is none).
    std::vector<std::filesystem::path> files;
    for (auto it = std::filesystem::recursive_directory_iterator(
             settings.dir, std::filesystem::directory_options::skip_permission_denied, error);
         !error && it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
        std::error_code entry_error;
        if (!it->is_regular_file(entry_error) || it->path().extension() != ".safetensors") continue;
        bool dit = false;
        try {
            const auto entry = ModelSource(it->path()).get("layers.0.proj.qkv.weight");
            dit = entry && entry->dtype == "I8";
        } catch (const std::exception&) {
            continue;   // (not a readable safetensors file: the registry reports it)
        }
        if (!dit) continue;
        const auto full = moss_full_precision_of(it->path());
        if (!full)
            throw std::runtime_error("[moss-full-precision] has no entry for the MOSS DiT " +
                it->path().filename().string() + " (the full-precision weights a LoRA or an edit is merged into)");
        files.push_back(full->weights.path());
        for (const auto& [lora, strength] : full->loras) files.push_back(lora.path());
    }
    if (error) throw std::runtime_error("cannot list [dirs] moss " + settings.dir.string() + ": " + error.message());
    for (const auto& file : files)
        if (!std::filesystem::is_regular_file(file, error))
            throw std::runtime_error("[moss-full-precision] names " + file.string() + ", which is not there");
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    // Known digests are taken at once; a file not hashed before is hashed in
    // the background (the first merge would otherwise wait on it). The thread
    // holds its own logger: spdlog's registry may be shut down before it ends.
    std::vector<std::filesystem::path> unknown;
    auto log = spdlog::default_logger();
    for (const auto& file : files)
        if (!adopt_full_precision_identity(file)) unknown.push_back(file);
    if (unknown.empty()) return;
    std::thread([unknown, log] {
        for (const auto& file : unknown) {
            try {
                hash_full_precision_identity(file, *log);
            } catch (const std::exception& e) {
                log->error("[moss-bake] full-precision source {} cannot be hashed: {}", file.string(), e.what());
            }
        }
    }).detach();
}

std::string moss_full_precision_identity(const MossFullPrecision& full) {
    std::string identity = full.weights.content_tag();
    for (const auto& [source, strength] : full.loras) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &strength, sizeof bits);
        identity += "+" + source.content_tag() + "@" + std::to_string(bits);
    }
    return identity;
}

bool moss_edit_available() {
    const auto& settings = moss_settings();
    if (settings.dir.empty() || settings.edit_adapter.empty()) return false;
    // (an unreadable or missing adapter is an absent one, never a throw: plan keys ask too; but never
    // silently: a configured adapter that is not there, or not readable, is logged once per cause)
    std::error_code error;
    const auto path = settings.dir / settings.edit_adapter;
    const bool found = std::filesystem::exists(path, error);
    if (!found) {
        static std::mutex mutex;
        static std::set<std::string> logged;
        const auto message = path.string() + ": " + (error ? error.message() : std::string("not found"));
        std::lock_guard lock(mutex);
        if (logged.insert(message).second)
            spdlog::error("[moss] the configured edit adapter is unavailable, so MOSS /edit is off: {}", message);
    }
    return found;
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
    // successful read is kept per version of the file (VersionedFileCache). A
    // failed read is never kept (it may be passing: an I/O error, a file being
    // copied in) and is read again next time, but reported once per version of
    // the file, not per frame.
    static VersionedFileCache<int> known;
    static std::mutex mu;
    static std::unordered_map<std::string, std::optional<FileVersion>> reported;
    const auto key = dit.string();
    std::string failure;
    try {
        std::error_code error;
        const auto steps = known.get(dit, [](const std::filesystem::path& file) {
            return VersionedFileCache<int>::Loaded{std::make_shared<const int>(moss_baked_steps(ModelSource(file))), 0};
        }, &error);
        if (steps) {
            std::lock_guard lock(mu);
            reported.erase(key);
            return *steps;
        }
        failure = "cannot be read (" + error.message() + ")";
    } catch (const std::exception& error) {
        failure = error.what();
    }
    const auto version = FileVersion::read(dit);
    bool report = false;
    {
        std::lock_guard lock(mu);
        const auto it = reported.find(key);
        report = it == reported.end() || it->second != version;
        reported[key] = version;
    }
    if (report) spdlog::warn("moss: {} is not offered: {}", dit.filename().string(), failure);
    return std::nullopt;
}

std::vector<std::string> moss_offered_names(const std::string& name, const std::filesystem::path& dit) {
    const auto steps = moss_offered_steps(dit);
    if (!steps) return {};
    std::vector<std::string> names{name};
    // A baked file is already distilled: no run-time variant of it.
    if (*steps == 0 && moss_distill_available()) names.push_back(name + moss_settings().distill_suffix);
    return names;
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
    static VersionedFileCache<Qwen3Tokenizer> cache;
    const auto path = moss_path(moss_settings().tokenizer);
    std::error_code error;
    auto tokenizer = cache.get(path, [](const std::filesystem::path& file) {
        return VersionedFileCache<Qwen3Tokenizer>::Loaded{
            std::make_shared<const Qwen3Tokenizer>(Qwen3Tokenizer::load(file, FileVersion::read(file))), 0};
    }, &error);
    if (!tokenizer)
        throw std::runtime_error("MOSS tokenizer file is unavailable: " + path.string() + " (" + error.message() + ")");
    return tokenizer;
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
    for (int64_t i = 0; i < fb::weight_numel(codes); ++i) space.step_codes.push_back(codes.data_ptr<float>()[i]);
    if (fb::weight_sizes(space.mix) != std::vector<std::int64_t>{128, 128} || space.step_codes.empty())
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

// The schedule a full MOSS request names: the release's (none, "normal" or its
// aliases) or "sgm_uniform"; any other name is refused, not run on another. A
// distilled DiT (baked: `fixed_steps` > 0, or the run-time variant) always walks
// the release grid it was distilled on. `fixed_steps` is passed in because the
// prompt is prepared before the request carries its prepared bundle.
static bool moss_sgm_uniform(const GenerateParams& req, int fixed_steps, bool distilled) {
    if (fixed_steps > 0 || distilled) return false;
    std::string name = req.scheduler_requested ? req.scheduler : "";
    const auto first = name.find_first_not_of(" \t"), last = name.find_last_not_of(" \t");
    name = first == std::string::npos ? "" : name.substr(first, last - first + 1);
    for (auto& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (name == "sgm_uniform" || name == "sgm uniform") return true;
    if (name.empty() || name == "normal" || name == "default" || name == "linear" || name == "linspace") return false;
    throw std::invalid_argument("invalid request: MOSS runs the scheduler 'normal' or 'sgm_uniform', not '" + req.scheduler + "'");
}

static std::vector<double> moss_schedule_for(const GenerateParams& req, bool hires, int fixed_steps, bool distilled) {
    const int steps = std::max(1, requested_steps(req, hires));
    std::vector<double> sig;
    if (moss_sgm_uniform(req, fixed_steps, distilled)) {
        sig = flow_sgm_uniform_sigmas(steps, 5.0);   // ComfyUI's sgm_uniform at MOSS's shift 5
    } else {
        const auto floats = release_sigmas(steps);
        sig.assign(floats.begin(), floats.end());
    }
    if (hires) return truncate_schedule(std::move(sig), req.hires_denoise);
    if (!req.init_image.empty()) return truncate_schedule(std::move(sig), req.denoising_strength);
    return sig;
}

std::vector<double> moss_schedule(const GenerateParams& req, bool hires) {
    return moss_schedule_for(req, hires, fixed_steps_of(req), distilled_request(req));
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
    const auto subprompts = parse_composable(req.positive_prompt);
    result->composable = subprompts.size() > 1;
    // (the positive prompt as one text: what a prompt that is not composed runs
    // on. A composed one runs on its parts, and this is not tokenised for it.)
    if (!result->composable) result->positive = add(req.positive_prompt);
    result->negative = add(req.negative_prompt);
    // Whether a prompt's schedule is anything but the prompt as written: more
    // than one prompt over the steps, or one that is not the text itself (an
    // edit whose change falls outside the steps, [a:b:40] in 30, is one prompt,
    // "a", and its brackets are still not text for the tokenizer).
    const auto edited = [](const std::vector<ScheduledPrompt>& scheduled, const std::string& written) {
        return scheduled.size() > 1 || (scheduled.size() == 1 && scheduled.front().text != written);
    };
    const auto schedule = [&](int steps, PreparedMossSchedule& target) {
        target.steps = steps;
        const auto negative = parse_prompt_schedule(req.negative_prompt, steps);
        if (result->composable) {
            // Each part of a composed prompt has its own schedule ([a:b:0.5] AND c):
            // the brackets are prompt editing in a part as they are in a whole prompt,
            // never text for the tokenizer.
            for (const auto& part : subprompts) {
                auto& entries = target.composed.emplace_back();
                const auto scheduled = parse_prompt_schedule(part.text, steps);
                if (edited(scheduled, part.text))
                    for (const auto& entry : scheduled) entries.emplace_back(entry.end_at_step, add(entry.text));
            }
            if (edited(negative, req.negative_prompt))
                for (const auto& entry : negative) target.negative.emplace_back(entry.end_at_step, add(entry.text));
            return;
        }
        const auto positive = parse_prompt_schedule(req.positive_prompt, steps);
        if (edited(positive, req.positive_prompt) || edited(negative, req.negative_prompt)) {
            for (const auto& entry : positive) target.positive.emplace_back(entry.end_at_step, add(entry.text));
            for (const auto& entry : negative) target.negative.emplace_back(entry.end_at_step, add(entry.text));
        }
    };
    // A baked file's request arrives with steps already set to its fixed count
    // (Dispatcher), so the schedule here is that count, shortened for img2img
    // exactly as the sampler walks it.
    const int base_steps = distilled && fixed_steps <= 0
        ? kMossDistillSteps
        : std::max(1, static_cast<int>(moss_schedule_for(req, false, fixed_steps, distilled).size()) - 1);
    schedule(base_steps, result->base);
    if (req.hires_upscale > 1.001f)
        schedule(std::max(1, static_cast<int>(moss_schedule_for(req, true, fixed_steps, distilled).size()) - 1),
                 result->hires);
    if (result->composable) {
        float sum = 0;
        for (const auto& prompt : subprompts) sum += prompt.weight;
        if (sum <= 0) sum = 1;
        for (std::size_t part = 0; part < subprompts.size(); ++part) {
            // (a part with a schedule is never run as its unparsed text: where no
            // schedule entry covers a step, it is the part's last prompt)
            const auto& entries = result->base.composed.at(part);
            result->composable_prompts.emplace_back(subprompts[part].weight / sum,
                entries.empty() ? add(subprompts[part].text) : entries.back().second);
        }
        result->positive = result->composable_prompts.front().second;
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

// MOSS's grouped-int8 layers are the 4-bit form with one scale per 16 columns (the
// released files; the module shells are built that way: qwen35_encoder.cpp,
// moss_dit.cpp). A row of any other width -- 6-bit (w6a8_int8) is 3K/4, another
// group another K -- would be sized wrong by those shells, so it is refused here,
// from the shapes, before anything is planned or loaded.
void require_moss_w4_rows(const ModelSource& source) {
    static constexpr std::string_view kSrel = ".weight_s_rel";
    for (const auto& key : source.keys()) {
        if (key.size() <= kSrel.size() || !key.ends_with(kSrel)) continue;
        const auto base = key.substr(0, key.size() - kSrel.size());
        const auto srel = source.get(key);
        const auto weight = source.get(base + ".weight");
        if (!srel || !weight || srel->shape.size() != 2 || weight->shape.size() != 2
            || weight->shape[1] * 2 != srel->shape[1] * 16)
            throw std::runtime_error("MOSS: " + base + " is not a 4-bit grouped-int8 layer with 16-column groups"
                                     " (MOSS runs W4A8 g16 only; a 6-bit w6a8_int8 row is 3K/4 wide)");
    }
}

MossDitConfig dit_config_of(const ModelSource& source) {
    require_moss_w4_rows(source);
    return MossDitConfig::from_names(source.keys(), dtype_of(source, "layers.0.proj.qkv.weight"));
}

Qwen35Config text_config_of(const ModelSource& source) {
    require_moss_w4_rows(source);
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
        if (kv.value().defined() && fb::weight_numel(kv.value())) out.emplace_back(kv.key(), kv.value());
    for (const auto& kv : module.named_buffers(true))
        if (kv.value().defined() && fb::weight_numel(kv.value())) out.emplace_back(kv.key(), kv.value());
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

// Whether a module tensor is an INT8 GEMM weight (read as stored, [N, K]).
bool gemm_int8_weight(const std::string& key, const torch::Tensor& like) {
    return key.ends_with(".weight_int8") && like.scalar_type() == torch::kInt8;
}

// A file with INT8 GEMM weights must store them as published, [N, K]: nothing
// is rebuilt at load (owner, 2026-11-23), and a file of the retired transposed
// layout (moss_int8_layout.hpp) would be multiplied as garbage. Checked at
// planning, before any read.
std::string retired_layout_refusal(const std::string& label, const std::filesystem::path& file) {
    return "MOSS " + label + ": " + file.filename().string() +
           " is in the retired transposed INT8 layout; restore it once with "
           "`moss_int8_layout --published IN OUT` (weights are never rebuilt at load)";
}

template <class Metadata>
bool in_retired_layout(const Metadata& metadata) {
    return metadata.find(std::string(kMossInt8LayoutKey)) != metadata.end();
}

void require_published_layout(const std::string& label, const ModelSource& source, torch::nn::Module& shape) {
    bool any = false;
    for (const auto& [key, like] : module_tensors(shape))
        if (gemm_int8_weight(key, like)) { any = true; break; }
    if (!any) return;
    if (in_retired_layout(source.metadata()))
        throw std::runtime_error(retired_layout_refusal(label, source.path()));
}

// Builds a master over the prepared source storage: every tensor ALIASES the
// source, the INT8 weights included (the file stores the GEMM's [N, K]
// layout). `pick` returns the (file, key) a module tensor comes from.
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
            if (in_retired_layout(file->metadata()))
                throw std::runtime_error(retired_layout_refusal(label, file->path()));
            if (!entry || stored != torch::kInt8)
                throw std::runtime_error("MOSS " + label + ": INT8 weight missing: " + file_key);
        }
        if (!entry || entry->shape != fb::weight_sizes(like))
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
// SDXL's); later jobs with the stack load it from there. Every baked master is
// also offered to the disk cache of derived weights (weight_disk_cache.hpp,
// [caches] moss_bake_disk_cache_gib), one entry per stack: a stack not in RAM is
// read back from there with no merge, and the cache drops its least recently
// used entries past its budget.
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

// The quantiser's scale floor (quantize_convrot.py: clamp(min=1e-30)): an
// all-zero row quantises to the scale the file holds.
constexpr float kScaleFloor = 1e-30f;
// Rows merged at a time: 8 Mi cells (32 MiB at fp32) of one linear, at least one row.
constexpr std::int64_t kMergeChunkCells = std::int64_t{8} << 20;
std::int64_t merge_chunk_rows(std::int64_t out, std::int64_t in) {
    return std::min<std::int64_t>(out, std::max<std::int64_t>(1, kMergeChunkCells / std::max<std::int64_t>(1, in)));
}

struct MossBakeModule {
    std::string name;
    std::int64_t out = 0, in = 0;     // N, K of the linear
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
            m.out = fb::weight_numel(*scale);
            if (fb::weight_sizes(*q) != std::vector<std::int64_t>{m.out, m.in})
                throw std::logic_error("MOSS LoRA bake: " + m.name + " is not the [N, K] weight of its targets");
            if (m.in % int8cr::kGroupSize)
                throw std::logic_error("MOSS LoRA bake: " + m.name + " input width is not whole rotation groups");
            weight_bytes = static_cast<std::size_t>(fb::weight_numel(*q));
            scale_bytes = fb::weight_bytes(*scale);
        } else if (const auto* w = find(m.name + ".weight")) {
            if (fb::weight_sizes(*w).size() != 2 || fb::weight_sizes(*w)[1] != m.in)
                throw std::logic_error("MOSS LoRA bake: " + m.name + " weight does not match its targets");
            m.out = fb::weight_sizes(*w)[0];
            weight_bytes = fb::weight_bytes(*w);
        } else {
            throw std::logic_error("MOSS LoRA bake: no DiT weight for LoRA target " + m.name);
        }
        if (m.bias) {
            const auto* b = find(m.name + ".bias");
            if (!b) throw std::runtime_error("MOSS LoRA bake: the LoRA changes the bias of " + m.name + ", which has none");
            bias_bytes = fb::weight_bytes(*b);
        }
        m.destination = placed_bytes(weight_bytes) + placed_bytes(scale_bytes) + placed_bytes(bias_bytes);
        if (m.int8) {
            // On the card, beside the resident DiT, per chunk of rows (merge_module):
            // the bf16 source rows, their fp32 copy and its rotation, a full
            // delta's rows as uploaded and rotated, |rows| for the scale, the
            // int8 result; every factor as uploaded and rotated; the scale and
            // bias at fp32.
            const auto chunk = static_cast<std::size_t>(merge_chunk_rows(m.out, m.in)) * static_cast<std::size_t>(m.in);
            m.device = chunk * 24 + listed.factor_fp32_bytes * 3
                     + scale_bytes * 2 + bias_bytes * 3 + static_cast<std::size_t>(m.out) * sizeof(float) * 4;
        } else {
            // The fp32 rows, the factors as uploaded and at fp32, scale and bias.
            const auto cells = static_cast<std::size_t>(m.out) * static_cast<std::size_t>(m.in);
            m.device = cells * sizeof(float) * 2 + cells + listed.factor_fp32_bytes * 3
                     + scale_bytes * 2 + bias_bytes * 3 + static_cast<std::size_t>(m.out) * sizeof(float) * 2;
        }
        modules.push_back(std::move(m));
    }
    return modules;
}

torch::Tensor rotate_rows(const torch::Tensor& x, std::int64_t in) {
    const auto& h = int8cr::hadamard_regular(int8cr::kGroupSize, x.device(), torch::kFloat32);
    const auto rows = x.to(torch::kFloat32).contiguous();
    return at::matmul(rows.reshape({fb::weight_sizes(rows)[0], in / int8cr::kGroupSize, int8cr::kGroupSize}), h)
        .reshape({fb::weight_sizes(rows)[0], in});
}

struct BakedModule { torch::Tensor weight, scale, bias; };

// One part of a block linear as tools/moss_bake_lora.py names a LoRA on it:
// layers.N.proj.qkv holds q, k and v in thirds; every other linear is one part.
struct SourcePart { std::string stem; std::int64_t row0 = 0, rows = 0; };
std::vector<SourcePart> source_parts(const std::string& module, std::int64_t out) {
    constexpr std::string_view fused = "qkv";
    if (module.ends_with(".proj.qkv")) {
        const auto base = "diffusion_model." + module.substr(0, module.size() - fused.size());
        const auto width = out / 3;
        return {{base + "q", 0, width}, {base + "k", width, width}, {base + "v", 2 * width, width}};
    }
    return {{"diffusion_model." + module, 0, out}};
}

// Rows [r0, r0 + n) of `module` at full precision, fp32 on `device`, unrotated:
// the bf16 source's rows with the source's own LoRAs merged exactly as
// tools/moss_bake_lora.py merged them before quantising the file (fp32,
// strength * alpha / rank). A planning replay (meta device) allocates the same
// tensors from the headers.
torch::Tensor full_precision_rows(const MossFullPrecisionFiles& full, const std::string& module, std::int64_t out,
                                  std::int64_t in, std::int64_t r0, std::int64_t n, torch::Device device) {
    const bool meta = device.is_meta();
    const auto& sources = *full.sources;
    const auto key = module + ".weight";
    const auto entry = sources.weights.get(key);
    if (!entry || entry->shape != std::vector<std::int64_t>{out, in})
        throw std::runtime_error("MOSS full-precision source " + sources.weights.path().string() + " has no [" +
                                 std::to_string(out) + ", " + std::to_string(in) + "] " + key);
    const auto stored_dtype = safetensors_dtype_to_torch(entry->dtype);
    torch::Tensor rows;
    if (meta) {
        rows = torch::empty({n, in}, torch::TensorOptions().device(device).dtype(stored_dtype)).to(torch::kFloat32);
    } else {
        if (!full.weights) throw std::logic_error("MOSS LoRA bake: the full-precision source was not read");
        const auto& stored = full.weights->materialize_ready(key, stored_dtype);
        rows = transfer_prepared_tensor(stored.narrow(0, r0, n), device).to(torch::kFloat32);
    }
    for (std::size_t index = 0; index < sources.loras.size(); ++index) {
        const auto& [source, strength] = sources.loras[index];
        for (const auto& part : source_parts(module, out)) {
            const auto lo = std::max(r0, part.row0), hi = std::min(r0 + n, part.row0 + part.rows);
            if (lo >= hi) continue;
            const auto down_entry = source.get(part.stem + ".lora_down.weight");
            const auto up_entry = source.get(part.stem + ".lora_up.weight");
            if (!down_entry && !up_entry) continue;   // (this LoRA leaves the part alone)
            if (!down_entry || !up_entry || down_entry->shape.size() != 2 || up_entry->shape.size() != 2 ||
                down_entry->shape[1] != in || up_entry->shape[0] != part.rows || up_entry->shape[1] != down_entry->shape[0])
                throw std::runtime_error("MOSS full-precision LoRA " + source.path().string() + " does not fit " + part.stem);
            const auto rank = down_entry->shape[0];
            float alpha = static_cast<float>(rank);
            torch::Tensor down, up;
            if (meta) {
                const auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
                down = torch::empty({rank, in}, options);
                up = torch::empty({hi - lo, rank}, options);
            } else {
                auto& file = *full.loras.at(index);
                const auto down_key = part.stem + ".lora_down.weight", up_key = part.stem + ".lora_up.weight";
                down = transfer_prepared_tensor(file.materialize_ready(down_key, safetensors_dtype_to_torch(down_entry->dtype)),
                                                device).to(torch::kFloat32);
                up = transfer_prepared_tensor(file.materialize_ready(up_key, safetensors_dtype_to_torch(up_entry->dtype))
                                                  .narrow(0, lo - part.row0, hi - lo), device).to(torch::kFloat32);
                if (const auto alpha_entry = source.get(part.stem + ".alpha"))
                    alpha = file.materialize_ready(part.stem + ".alpha", safetensors_dtype_to_torch(alpha_entry->dtype))
                                .to(torch::kFloat32).item<float>();
            }
            rows.narrow(0, lo - r0, hi - lo).addmm_(up, down, 1.0, strength * alpha / static_cast<float>(rank));
        }
    }
    return rows;
}

// The card bytes a chunk's source LoRAs add (full_precision_rows): each part's
// down factor as stored and at fp32, and its chunk of the up factor likewise.
std::size_t full_precision_lora_device_bytes(const MossFullPrecision& full, const MossBakeModule& m) {
    std::size_t bytes = 0;
    const auto rows = static_cast<std::size_t>(merge_chunk_rows(m.out, m.in));
    for (const auto& [source, strength] : full.loras)
        for (const auto& part : source_parts(m.name, m.out))
            if (const auto down = source.get(part.stem + ".lora_down.weight"); down && !down->shape.empty()) {
                const auto rank = static_cast<std::size_t>(down->shape[0]);
                bytes = checked_resource_add(bytes, rank * (static_cast<std::size_t>(m.in) + rows) * sizeof(float) * 2);
            }
    return bytes;
}

// One module of the resident DiT, merged in place on its card. An INT8 linear
// is rebuilt from its full-precision source a chunk of rows at a time (its
// scales are per row, so a chunk quantises exactly as the whole would): the
// source rows are uploaded and rotated, the stack added in the rotated basis,
// and the rows quantised once, as the file was. Only the source rows and the
// stack's factors cross.
void merge_module(nn::LinearImpl& linear, const MossBakeModule& m,
                  const std::vector<const PreparedLoraFactor*>& records, const MossFullPrecisionFiles* full,
                  torch::Device device) {
    const auto up = [&](const torch::Tensor& t) {
        return device.is_meta() ? t.to(device) : transfer_prepared_tensor(t, device);
    };
    torch::Tensor bias;
    if (m.bias) {
        if (!linear.bias.defined()) throw std::logic_error("MOSS LoRA bake: resident " + m.name + " has no bias");
        bias = linear.bias.to(torch::kFloat32).clone();
    }
    for (const auto* f : records) {
        if (!f->bias_delta.defined() && !f->D.defined() && !(f->A.defined() && f->B.defined()))
            throw std::logic_error("MOSS LoRA bake: a factor of " + m.name + " carries no delta");
        if (f->bias_delta.defined()) {
            if (!bias.defined()) throw std::logic_error("MOSS LoRA bake: unplanned bias delta on " + m.name);
            auto part = f->row_size > 0 ? bias.narrow(0, f->row_offset, f->row_size) : bias;
            part.add_(up(f->bias_delta).to(torch::kFloat32).reshape(fb::weight_sizes(part)), f->scale);
        }
    }
    if (m.int8) {
        if (fb::weight_sizes(linear.weight_int8) != std::vector<std::int64_t>{m.out, m.in} ||
            fb::weight_numel(linear.weight_int8_scale) != m.out)
            throw std::logic_error("MOSS LoRA bake: resident " + m.name + " is not its [N, K] INT8 weight");
        if (!full) throw std::logic_error("MOSS LoRA bake: " + m.name + " has no full-precision source to merge into");
        const auto scales = linear.weight_int8_scale.view({m.out});
        // Each low-rank record's A, rotated once (r x K).
        std::vector<torch::Tensor> rotated(records.size());
        for (std::size_t i = 0; i < records.size(); ++i)
            if (records[i]->A.defined() && records[i]->B.defined() && !records[i]->D.defined())
                rotated[i] = rotate_rows(up(records[i]->A), m.in);
        const auto step = merge_chunk_rows(m.out, m.in);
        for (std::int64_t r0 = 0; r0 < m.out; r0 += step) {
            const auto n = std::min(step, m.out - r0);
            auto rows = rotate_rows(full_precision_rows(*full, m.name, m.out, m.in, r0, n, device), m.in);
            auto stored = linear.weight_int8.narrow(0, r0, n);
            auto stored_scale = scales.narrow(0, r0, n);
            for (std::size_t i = 0; i < records.size(); ++i) {
                const auto* f = records[i];
                const auto first = f->row_size > 0 ? static_cast<std::int64_t>(f->row_offset) : 0;
                const auto count = f->row_size > 0 ? static_cast<std::int64_t>(f->row_size) : m.out;
                const auto lo = std::max(r0, first), hi = std::min(r0 + n, first + count);
                if (lo >= hi) continue;
                auto target = rows.narrow(0, lo - r0, hi - lo);
                if (rotated[i].defined())
                    target.addmm_(up(f->B.narrow(0, lo - first, hi - lo)).to(torch::kFloat32), rotated[i], 1.0, f->scale);
                else if (f->D.defined())
                    target.add_(rotate_rows(up(f->D.narrow(0, lo - first, hi - lo)), m.in), f->scale);
            }
            auto scale = rows.abs().amax(1).div_(127.0f).clamp_min_(kScaleFloor);
            rows.div_(scale.unsqueeze(1)).round_().clamp_(-127.0, 127.0);
            stored.copy_(rows.to(torch::kInt8));
            stored_scale.copy_(scale.to(stored_scale.scalar_type()));
        }
    } else {
        auto rows = linear.weight.to(torch::kFloat32).contiguous().clone();
        for (const auto* f : records) {
            auto target = f->row_size > 0 ? rows.narrow(0, f->row_offset, f->row_size) : rows;
            if (f->A.defined() && f->B.defined() && !f->D.defined())
                target.addmm_(up(f->B).to(torch::kFloat32), up(f->A).to(torch::kFloat32), 1.0, f->scale);
            else if (f->D.defined())
                target.add_(up(f->D).to(torch::kFloat32), f->scale);
        }
        linear.weight.copy_(rows.to(linear.weight.scalar_type()));
    }
    if (bias.defined()) linear.bias.copy_(bias.to(linear.bias.scalar_type()));
}

// A merged module's tensors, pulled back once from the card into `baked`.
BakedModule pull_module(nn::LinearImpl& linear, const MossBakeModule& m, Weights& baked) {
    // Through the boot-owned pinned ring, as every restore goes up through it
    // (PinnedStagingRing::copy_d2h): DMA into pinned buffers, copied out by the
    // ring's workers. A plain copy_ is a synchronous pageable transfer.
    const auto pull = [&](const torch::Tensor& source) {
        auto host = baked.allocate_host(fb::weight_sizes(source), source.scalar_type());
        if (!fb::is_contiguous(source) || !fb::is_contiguous(host) || fb::weight_bytes(host) != fb::weight_bytes(source))
            throw std::logic_error("MOSS LoRA bake: " + m.name + " is not dense storage to pull back");
        if (fb::weight_bytes(source))
            PinnedStagingRing::instance().copy_d2h(host.data_ptr(), source.const_data_ptr(), fb::weight_bytes(source),
                at::cuda::getCurrentCUDAStream(source.device().index()).stream(), source.device().index());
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

// ---- disk cache ---------------------------------------------------------------------
//
// The baked masters' third level, under the card and the host pool: an instance
// of the shared cache of derived weights (weight_disk_cache.hpp). An entry holds
// only the merged tensors (the rest is the clean DiT file's), is read by the
// loader every model is read with, straight into the host storage its
// preparation funded, and carries the checkpoint and the stack's display
// signature the status advert names it by.

WeightDiskCache::Id bake_cache_id(const MossHostPlan& plan) {
    return {plan.clean_key.hash.digest.hex(), "dit", plan.key.hash.digest.hex()};
}

// Offers a baked master's merged tensors to the disk cache, in the background
// (the master is held until written).
void store_bake(const MossHostPlan& plan, const std::shared_ptr<const PreparedMossWeights>& master,
                std::vector<std::string> names) {
    WeightDiskCache::Metadata described{{"checkpoint", master->baked_checkpoint},
                                        {"stack_sig", master->baked_lora_sig}};
    moss_bake_cache().save_async(bake_cache_id(plan),
        [master, names = std::move(names)] {
            WeightDiskCache::Tensors tensors;
            for (const auto& name : names) {
                const auto* tensor = master->weights.get(name);
                if (!tensor) throw std::logic_error("baked tensor " + name + " is missing");
                tensors.emplace(name, *tensor);
            }
            return tensors;
        }, std::move(described));
}
}  // namespace

WeightDiskCache& moss_bake_cache() {
    // Never destroyed: a background save may still be running when static
    // teardown starts (drain() is what shutdown waits on). Durable: an entry is
    // trusted for good once its identity matches.
    // (version 3: merged at full precision and quantised once; version 2 merged
    // into the INT8 weights and lost most of every LoRA; version 1 stored the
    // retired [Kp, Np])
    static auto* cache = new WeightDiskCache("mossbake", "foxburrow-moss-bake", "3", /*durable=*/true);
    return *cache;
}

std::vector<std::pair<std::string, std::string>> moss_baked_variants() {
    std::set<std::pair<std::string, std::string>> variants;
    ModelCache::system().pool_for(ModelType{ModelFamily::Moss, ModelRole::Bake})
        .snapshot_values([&](const std::shared_ptr<ModelBase>& model) {
            const auto* baked = dynamic_cast<const PreparedMossWeights*>(model.get());
            if (baked && !baked->baked_lora_sig.empty())
                variants.emplace(baked->baked_checkpoint, baked->baked_lora_sig);
        });
    for (const auto& described : moss_bake_cache().entries()) {
        const auto checkpoint = described.find("checkpoint");
        const auto sig = described.find("stack_sig");
        if (checkpoint != described.end() && sig != described.end() && !checkpoint->second.empty() &&
            !sig->second.empty())
            variants.emplace(checkpoint->second, sig->second);
    }
    return {variants.begin(), variants.end()};
}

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
    std::shared_ptr<const MossFullPrecisionFiles> full;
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
               const MossFullPrecisionFiles* full, torch::Device device) {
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
        merge_module(*linear->second, m, records->second, full, device);
        by_module.erase(records);
    }
    if (!by_module.empty())
        throw std::logic_error("MOSS LoRA bake: factors for " + by_module.begin()->first + " were not planned");
    if (!device.is_meta())
        spdlog::info("[moss-bake] {} DiT modules merged from full precision on {} in {:.1f}s", modules.size(),
                     device.str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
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
            // Pre-fault the destination while the card sends (as the SDXL GPU
            // bake does); joined before the bag is finalized.
            std::thread populate([slabs = storage.storage_slabs()] { for (const auto& slab : slabs) if (slab) slab->populate(); });
            struct JoinAtExit { std::thread& thread; ~JoinAtExit() { if (thread.joinable()) thread.join(); } } join_populate{populate};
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
            populate.join();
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
        store_bake(plan, typed, std::move(names));
    }
    return typed;
}
}  // namespace

MossHostPlan plan_moss_dit_weights(const PreparedGenerateHost& prepared) {
    MossHostPlan plan;
    plan.clean_key = plan.key = dit_master_key(prepared);
    auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
    require_published_layout("DiT", prepared.bundle.primary, *shape);
    plan.destination_bytes = plan.peak_bytes = 0;   // the master aliases the file
    if (!moss_bakes_dit_loras(prepared)) return plan;
    plan.bake = plan_moss_dit_lora(prepared);
    if (!prepared.moss_full_precision)
        throw std::logic_error("MOSS LoRA bake planned without its full-precision source");
    // v3: merged into the full-precision weights and quantised once (v2 merged
    // into the INT8 weights and lost most of every LoRA).
    const auto hash = payload_hash_of(plan.key.hash.digest.hex() + ":lora-bake-v3:" + plan.bake->key.hash.digest.hex() +
                                      ":" + moss_full_precision_identity(*prepared.moss_full_precision));
    plan.key = {ModelRef{ModelFamily::Moss, ModelSubkind::MossDit,
                         prepared.label + "#bake=" + hash.digest.hex().substr(0, 16)}, hash};
    for (const auto& m : moss_bake_modules(*shape, *plan.bake)) {
        plan.destination_bytes = checked_resource_add(plan.destination_bytes, m.destination);
        plan.device_bytes = std::max(plan.device_bytes,
            checked_resource_add(m.device, full_precision_lora_device_bytes(*prepared.moss_full_precision, m)));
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
    // Marked used in the disk cache; one the cache turned away while it was busy
    // writing (so in RAM without its file) is offered again.
    auto& cache = moss_bake_cache();
    const auto id = bake_cache_id(plan);
    if (!cache.touch(id) && cache.take_turned_away(id)) {
        auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
        std::vector<std::string> names;
        for (const auto& m : moss_bake_modules(*shape, *plan.bake))
            for (auto& name : replaced_names(m)) names.push_back(std::move(name));
        store_bake(plan, typed, std::move(names));
    }
    return typed;
}

std::shared_ptr<PreparedMossWeights> load_moss_baked_dit(const PreparedGenerateHost& prepared,
                                                         const MossHostPlan& plan) {
    if (!plan.bake) throw std::logic_error("MOSS stored bake read without a stack");
    auto& cache = moss_bake_cache();
    const auto id = bake_cache_id(plan);
    if (!cache.touch(id)) return nullptr;   // (not on disk, or no disk cache)
    const auto clean = prepare_moss_dit_weights(prepared);
    if (clean->key() != plan.clean_key) throw std::logic_error("MOSS stored bake planned on another clean master");
    auto shape = shape_dit(dit_config_of(prepared.bundle.primary));
    const auto modules = moss_bake_modules(*shape, *plan.bake);
    auto& pool = ModelCache::system().pool_for(ModelType::of(plan.key.ref));
    std::shared_ptr<ModelBase> result;
    try {
    result = pool.get_or_prepare(plan.key, [&](ModelPool::Preparation& preparation) -> std::shared_ptr<ModelBase> {
        preparation.reserve(plan.peak_bytes);
        const auto& source = clean->weights;
        // Read by the loader every model is read with, into the storage funded here.
        const auto stored = cache.load(id, source.label(), source.prefix(), source.dtype(),
            [&](std::size_t bytes) { return preparation.storage(bytes); });
        if (!stored) throw MossStoredBakeRejected{};
        // Exactly the tensors this stack merges, as this DiT holds them; an entry
        // that is anything else is removed (left, it would be a miss for good).
        std::unordered_map<std::string, torch::Tensor> replaced;
        const auto refuse = [&](const std::string& why) {
            cache.discard(id, why);
            throw MossStoredBakeRejected{};
        };
        for (const auto& m : modules)
            for (const auto& name : replaced_names(m)) {
                const auto* like = source.get(name);
                const auto* tensor = stored->get(name);
                if (!like || !tensor || fb::weight_sizes(*tensor) != fb::weight_sizes(*like) || tensor->scalar_type() != like->scalar_type())
                    refuse("does not hold " + name + " as this DiT does");
                replaced.emplace(name, *tensor);
            }
        if (stored->param_count() != replaced.size()) refuse("holds tensors this stack does not merge");
        auto baked = assemble_baked(source, Weights(source.label(), source.prefix(), source.dtype(), source.home_node()),
                                    replaced);
        baked.retain_shared_storage(*stored);
        baked.finalize();
        spdlog::info("[moss-bake] {}: merged stack read from the disk cache ({} modules, no merge)", prepared.label,
                     modules.size());
        auto master = std::make_shared<PreparedMossWeights>(plan.key, std::move(baked));
        master->baked_checkpoint = prepared.label;
        master->baked_lora_sig = prepared.display_stack_sig;
        return master;
    });
    } catch (const MossStoredBakeRejected&) {
        return nullptr;   // (logged by the cache; the stack is merged again)
    }
    auto typed = std::dynamic_pointer_cast<PreparedMossWeights>(result);
    if (!typed) throw std::logic_error("MOSS baked master key collided with another model type");
    return typed;
}


MossHostPlan plan_moss_text_weights(const PreparedGenerateHost& prepared) {
    MossHostPlan plan;
    plan.key = text_master_key(prepared);
    auto shape = shape_text(text_config_of(prepared.bundle.text_encoder));
    require_published_layout("text encoder", prepared.bundle.text_encoder, *shape);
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
                static_cast<std::size_t>(fb::weight_numel(blob)), "moss embed_tokens");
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
    // (the file stores each INT8 weight [N, K]; a file of the retired
    // transposed layout is refused at planning, require_published_layout)
    if (in_retired_layout(source.metadata()))
        throw std::runtime_error(retired_layout_refusal("DiT", source.path()));
    // With a stack to merge, the INT8 weights' full-precision source is their true weight.
    std::shared_ptr<const MossFullPrecisionFiles> full;
    if (!metadata_only && prepared.moss_full_precision) full = read_moss_full_precision(prepared);
    clean = [resident, metadata_only, &source, full](const std::string& module, torch::Device device,
                                                     c10::ScalarType dtype) -> torch::Tensor {
        const auto key = module + ".weight";
        const auto entry = source.get(key);
        if (!entry) throw std::runtime_error("MOSS LoRA target has no weight: " + key);
        const bool int8 = entry->dtype == "I8";
        if (metadata_only)
            return torch::empty(entry->shape, torch::TensorOptions().device(torch::kMeta).dtype(dtype));
        if (int8 && full) {
            const auto out = entry->shape.at(0), in = entry->shape.at(1);
            return full_precision_rows(*full, module, out, in, 0, out, device).to(dtype);
        }
        if (int8) {
            auto weight = resident->materialize(key).to(device);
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
    // (base-dependent adapters are built from the full-precision source: it is part of the key)
    const auto source = prepared.moss_full_precision
        ? ":fp=" + moss_full_precision_identity(*prepared.moss_full_precision) : std::string();
    return plan_lora_factors(payload_hash_of(prepared.bundle.primary.content_tag() + ":moss-dit-lora" + source),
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
    // MossStageSizes: a plan's (resource_plans sets its trace's symbols), else the request's own. Every size a
    // stage takes from its request or prepared prompt is read through it.
    std::optional<MossStageSizes> plan_sizes;
    MossStageSizes sizes(const GenerateParams& req) const {
        return plan_sizes ? *plan_sizes : MossPipeline::request_sizes(req);
    }
    // A planning replay's count of the reference pass (prepare_references):
    // it runs once a stage, so the plan scales the forwards around it and adds
    // it once (resource_plans).
    double reference_operations = 0.0;
    std::uint64_t reference_invocations = 0;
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
    const auto retire_merge_scratch = [&] {
        // THE MERGE'S SCRATCH MUST BE GONE BEFORE THE FIRST FORWARD. The stage's plan
        // holds the larger of the merge's working set and the sampling's peak, not
        // their sum. The merge's freed blocks do not leave on their own: they sit
        // cached in the stage's workspace pool, still funded, for a reuse the
        // sampling never makes (its tensors are other sizes). Measured 2026-11-26 with
        // the pool's spans listed at the first overdraft: 192, 192, 108 and 108 MiB of
        // fp32 rows, the feed-forward's and the attention's, in a 630 MiB plan with
        // 8 MiB left at the first forward; the job finished 166 MiB over plan across 16
        // allocations. The pool is closed here and its cached blocks retire; the first
        // forward opens a fresh one (as the tagger does between jobs,
        // retire_execution_pool). Called after the pull-back, which waited for the
        // lane's transfers: its stream is quiet. (Also where the lane already held
        // the merged copy and only the pull-back ran: its temporaries are scratch
        // of the same kind.)
        if (auto* arena = Gpus::instance().card(impl_->device.index()).arena(); arena != nullptr) {
            if (const auto& execution = fb::ExecutionScope::current()) arena->retire_execution_pool(*execution);
            const auto settled = arena->settle_wait_all();
            spdlog::info("[moss-bake] merge scratch retired before sampling ({} MiB settled)", settled >> 20);
        }
    };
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
        if (merge && !impl_->device.is_meta()) {
            publish_merged_dit(prepared, *pending, master, list_merge_modules(), *impl_->dit);
            retire_merge_scratch();
        }
        return impl_->dit;
    }
    if (merge) merge_modules = list_merge_modules();
    std::uint64_t merge_owner = 0;
    if (merge)
        merge_owner = register_merge_source(baked_key->hash.digest.hex(),
                                            {0, master, merge_factors, merge_modules, pending->full});
    const auto registration = c10::make_scope_exit([&] {
        if (merge_owner) unregister_merge_source(baked_key->hash.digest.hex(), merge_owner);
    });
    impl_->dit = MossDiT{nullptr};
    const auto config = dit_config_of(prepared.bundle.primary);
    std::size_t streamed_bytes = 0;
    if (streamed)
        for (const auto& key : master->weights.keys())
            if (key.starts_with("layers.")) streamed_bytes = checked_resource_add(streamed_bytes,
                fb::weight_bytes(*master->weights.get(key)));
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
                std::shared_ptr<const MossFullPrecisionFiles> full;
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
                                    full = source.full;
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
                    if (!full && !device.is_meta())
                        throw std::logic_error("MOSS LoRA bake of " + baked_key->ref.label +
                                               " has no full-precision source to merge into");
                    merge_dit(*model, *factors, modules, full.get(), device);
                }
                return;
            }
            // Streamed (dense representation only): everything but the blocks resident.
            for (const auto& [key, target] : module_tensors(*model)) {
                if (key.starts_with("layers.")) continue;
                const auto* source = host->get(key);
                if (!source || fb::weight_sizes(*source) != fb::weight_sizes(target))
                    throw std::logic_error("MOSS streamed DiT source differs: " + key);
                bind_inference_tensor(target, at::empty(fb::weight_sizes(*source), source->options().device(device)));
                PinnedStagingRing::instance().copy_h2d(target.data_ptr(), source->const_data_ptr(),
                    fb::weight_bytes(*source), at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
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
    if (merge && !impl_->device.is_meta()) {
        publish_merged_dit(prepared, *pending, master, merge_modules, *impl_->dit);
        retire_merge_scratch();
    }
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
    const auto sizes = impl_->sizes(req);
    auto packed = fb::empty({1, sizes.offset(text.prompts.size()), model->config.hidden},
        torch::TensorOptions().device(impl_->device).dtype(impl_->dtype));
    for (std::size_t index = 0; index < text.prompts.size(); ++index) {
        const auto& tokens = sizes.prompt_tokens.at(index);
        auto hidden = model->encode(text.prompts[index].ids, tokens, impl_->device, impl_->dtype);
        fb::narrow(packed, 1, sizes.offset(index), tokens).copy_(hidden);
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
    const auto shape = fb::shape(z);
    const auto b = shape[0], c = plan::floordiv(shape[1], 4), h = shape[2], w = shape[3];
    return fb::reshape(fb::reshape(z, {b, c, 2, 2, h, w}).permute({0, 1, 4, 2, 5, 3}), {b, c, h * 2, w * 2});
}
torch::Tensor patch(const torch::Tensor& z) {
    const auto shape = fb::shape(z);
    const auto b = shape[0], c = shape[1], h = plan::floordiv(shape[2], 2), w = plan::floordiv(shape[3], 2);
    return fb::reshape(fb::reshape(z, {b, c, h, 2, w, 2}).permute({0, 1, 3, 5, 2, 4}), {b, c * 4, h, w});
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
    auto z32 = tiled_vae_encode_mean(vae, pixels.to(impl_->device, torch::kFloat32), tiles.tile_size,
        moss_vae_overlap(tiles.tile_size), tiles.tile_batch);
    auto z = patch(z32.to(torch::kFloat32));
    const auto mean = vae->bn->running_mean.reshape({1, -1, 1, 1}).to(torch::kFloat32);
    const auto std = torch::sqrt(vae->bn->running_var.reshape({1, -1, 1, 1}).to(torch::kFloat32) + Flux2VAEImpl::bn_eps);
    return (z - mean) / std;
}

std::pair<int, int> MossPipeline::reference_size(int width, int height, int limit) {
    if (limit <= 0) limit = kReferenceEdge;
    limit = limit / kLatentStride * kLatentStride;
    const double scale = std::min(1.0, static_cast<double>(limit) / std::max(1, std::max(width, height)));
    const auto aligned = [&](int value) {
        return std::min(limit, std::max(kLatentStride,
            static_cast<int>(std::floor(value * scale / kLatentStride + 0.5)) * kLatentStride));
    };
    return {aligned(width), aligned(height)};
}

std::string MossPipeline::reference_op(std::size_t index) { return "moss_ref_encode" + std::to_string(index); }

int MossPipeline::reference_index(const std::string& op) {
    constexpr std::string_view stem = "moss_ref_encode";
    if (!op.starts_with(stem) || op.size() != stem.size() + 1) return -1;
    const char digit = op.back();
    return digit >= '0' && digit < static_cast<char>('0' + kMaxReferences) ? digit - '0' : -1;
}

torch::Tensor MossPipeline::stage_ref_encode(const GenerateParams& req) {
    torch::NoGradGuard no_grad;
    return encode_pixels(transfer_prepared_tensor(image_inputs(req).original, impl_->device));
}

MossPipeline::InitLatentOutput MossPipeline::stage_init_latent(const GenerateParams& req) {
    torch::NoGradGuard no_grad;
    const auto sizes = impl_->sizes(req);
    const auto& latent_w = sizes.latent_w;
    const auto& latent_h = sizes.latent_h;
    auto generator = make_job_generator(impl_->device, static_cast<std::uint64_t>(request_seed(req)));
    auto noise = build_init_noise_for(generator, req.subseed, req.subseed_strength, {1, 128, latent_h, latent_w},
                                      impl_->device);
    if (req.init_image.empty()) return {noise, {}};
    if (distilled_request(req))
        throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant does not take a source image");
    // (the source picture is CPU-prepared at the job's own size: its plan is the exact tier's)
    fb::exact_only("a MOSS init latent from a source picture");
    const int h = static_cast<int>(latent_h.value()), w = static_cast<int>(latent_w.value());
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
        auto seed = req.inpaint_fill == 2 ? fb::randn(fb::shape(z0), generator, z0.options()) : torch::zeros_like(z0);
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
                                        const torch::Tensor& x_init, const InpaintConditioning& inpaint, bool hires,
                                        const std::vector<torch::Tensor>& references) {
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

    // (the preparation's invariant: a plain exception, as traced, no guard)
    if (fb::rank(text) != 3 || fb::dim(text, 1).traced_value() != prepared.tokens)
        throw std::logic_error("MOSS prepared text layout disagrees with execution");
    std::vector<std::optional<MossTextTokens>> tokens(prepared.prompts.size());
    const auto conditioning = [&](std::size_t index) -> const MossTextTokens& {
        auto& slot = tokens.at(index);
        if (!slot) {
            const auto& prompt = prepared.prompts.at(index);
            const auto& length = sizes.prompt_tokens.at(index);
            torch::Tensor bias;
            if (!prompt.bias.empty()) {
                // (one per token: a plan's is its length's, the values the run's)
                bias = meta ? fb::empty({length}, torch::TensorOptions().device(impl_->device).dtype(torch::kFloat32))
                    : transfer_prepared_tensor(torch::from_blob(const_cast<float*>(prompt.bias.data()),
                          {static_cast<int64_t>(prompt.bias.size())}, torch::TensorOptions().dtype(torch::kFloat32)),
                          impl_->device);
            }
            slot = dit->embed_text(fb::narrow(text, 1, sizes.offset(index), length), bias);
        }
        return *slot;
    };
    const auto& schedule = hires ? prepared.hires : prepared.base;
    if (meta) {
        // The replay walks two steps only; every prompt the full walk embeds
        // (each embedding lives for the whole stage) is embedded up front so
        // the trace prices them all.
        const bool uses_negative = !distilled_request(req) && std::abs(moss_cfg(req) - 1.0f) > 1e-3f;
        if (prepared.composable) {
            for (const auto& entry : prepared.composable_prompts) (void)conditioning(entry.second);
            for (const auto& part : schedule.composed)
                for (const auto& entry : part) (void)conditioning(entry.second);
        } else {
            (void)conditioning(prepared.positive);
            for (const auto& entry : schedule.positive) (void)conditioning(entry.second);
        }
        if (uses_negative) {
            (void)conditioning(prepared.negative);
            for (const auto& entry : schedule.negative) (void)conditioning(entry.second);
        }
    }
    // (a schedule's prompt at a step; past its last entry, its last prompt: never
    // the prompt as written, whose brackets are not text. `fallback` is the
    // prompt of a branch that has no schedule.)
    const auto pick = [&](const std::vector<std::pair<int, std::size_t>>& entries, std::size_t fallback, int step) {
        for (const auto& [end, index] : entries) if (step + 1 <= end) return index;
        return entries.empty() ? fallback : entries.back().second;
    };
    // A composed prompt's part at a step: its schedule's prompt, or its one prompt.
    const auto composed_at = [&](std::size_t part, int step) {
        const std::size_t fixed = prepared.composable_prompts.at(part).second;
        return part < schedule.composed.size() ? pick(schedule.composed[part], fixed, step) : fixed;
    };
    // The prompts of a composed part that a walk of `walked` steps does not reach.
    static const std::vector<std::pair<int, std::size_t>> kNoSchedule;
    const auto composed_schedule = [&](std::size_t part) -> const std::vector<std::pair<int, std::size_t>>& {
        return part < schedule.composed.size() ? schedule.composed[part] : kNoSchedule;
    };
    // The replay walks its first steps only, and a scheduled prompt changes the
    // prompt part-way: another embedding, usually of another length, and so
    // another attention geometry, which a stage may run only if its plan
    // declared it. On the replay's first step every prompt the walk does not
    // reach is run through the model once as well, its output dropped: the plan
    // then holds each one's geometry and the largest one's working memory.
    // (A request failed at its change of prompt for want of this, job 34958022.)
    const auto unreached = [&](const std::vector<std::pair<int, std::size_t>>& entries, std::size_t fallback,
                               int walked) {
        std::vector<std::size_t> reached, rest;
        for (int step = 0; step < walked; ++step) reached.push_back(pick(entries, fallback, step));
        const auto add = [&](std::size_t index) {
            if (std::find(reached.begin(), reached.end(), index) == reached.end()
                && std::find(rest.begin(), rest.end(), index) == rest.end())
                rest.push_back(index);
        };
        for (const auto& entry : entries) add(entry.second);
        return rest;
    };

    if (!references.empty() && distilled_request(req))
        throw std::invalid_argument("invalid request: the run-time 8-step MOSS variant takes no reference pictures");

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
                for (std::size_t k = 0; k < prepared.composable_prompts.size(); ++k) {
                    auto part = dit->forward(x, space.step_codes[static_cast<std::size_t>(r)],
                                             conditioning(composed_at(k, r)), {}, &time);
                    const float weight = prepared.composable_prompts[k].first;
                    v = v.defined() ? v + weight * part : weight * part;
                }
            } else {
                v = dit->forward(x, space.step_codes[static_cast<std::size_t>(r)],
                                 conditioning(pick(schedule.positive, prepared.positive, r)), {}, &time);
            }
            // (after this step's own forwards, with what they hold still held: as a step of the run)
            if (meta && r == 0) {
                if (!prepared.composable)
                    for (const std::size_t index : unreached(schedule.positive, prepared.positive, replayed))
                        (void)dit->forward(x, space.step_codes[0], conditioning(index), {}, &time);
                else
                    for (std::size_t k = 0; k < prepared.composable_prompts.size(); ++k)
                        for (const std::size_t index : unreached(composed_schedule(k), prepared.composable_prompts[k].second, replayed))
                            (void)dit->forward(x, space.step_codes[0], conditioning(index), {}, &time);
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

    // The reference pictures: every block's keys and values for them, once
    // (inside the adapter scope: the edit LoRA shapes them as it shapes the rest).
    // The negative branch skips blocks, and its references skip them with it:
    // it reads its own cache (one settings copy names the blocks for both).
    auto* reference_planning = meta ? MetaOperatorPlanningScope::current() : nullptr;
    const double operations_before = reference_planning ? reference_planning->plan().compute_operations : 0.0;
    const auto invocations_before = reference_planning ? reference_planning->plan().operator_invocations : 0;
    // (an edit has its own list: [moss] edit_uncond_skip_layers)
    const auto& uncond_skip = references.empty() ? settings.uncond_skip_layers : settings.edit_uncond_skip_layers;
    const bool negative_skips = any_guided_step && !uncond_skip.empty();
    MossReferenceCache negative_reference_cache;
    const auto reference_cache = dit->prepare_references(references, settings.edit_layout == "image_frame",
        negative_skips ? uncond_skip : std::vector<int>{},
        negative_skips ? &negative_reference_cache : nullptr);
    if (reference_planning) {
        impl_->reference_operations = reference_planning->plan().compute_operations - operations_before;
        impl_->reference_invocations = reference_planning->plan().operator_invocations - invocations_before;
    }
    const auto* refs = reference_cache.defined() ? &reference_cache : nullptr;
    const auto* negative_refs = negative_reference_cache.defined() ? &negative_reference_cache : refs;
    if (refs && !meta) {
        // What the references' keys and values hold on the card for the whole stage.
        std::size_t bytes = 0, negative_bytes = 0;
        for (const auto& block : reference_cache.blocks)
            bytes += (block.keys.defined() ? fb::weight_bytes(block.keys) : 0) +
                     (block.values.defined() ? fb::weight_bytes(block.values) : 0);
        for (std::size_t i = 0; i < negative_reference_cache.blocks.size(); ++i) {
            const auto& block = negative_reference_cache.blocks[i];
            // (the blocks before the first skipped one are the other cache's own)
            if (block.keys.defined() && i < reference_cache.blocks.size()
                && block.keys.unsafeGetTensorImpl() == reference_cache.blocks[i].keys.unsafeGetTensorImpl()) continue;
            negative_bytes += (block.keys.defined() ? fb::weight_bytes(block.keys) : 0) +
                              (block.values.defined() ? fb::weight_bytes(block.values) : 0);
        }
        spdlog::info("[moss] {} reference picture(s), {} tokens, read by every forward: {} MiB of keys and values ({}){}",
                     references.size(), refs->tokens.scalar().as_scalar_argument(), bytes >> 20,
                     reference_cache.blocks.empty() || !reference_cache.blocks.front().keys.defined()
                         ? "-" : c10::toString(reference_cache.blocks.front().keys.scalar_type()),
                     negative_bytes ? ", and " + std::to_string(negative_bytes >> 20) + " MiB for the negative branch" : "");
    }
    const auto sampler_name = moss_sampler(req);
    if (!sampler_supported(ModelFamily::Moss, sampler_name))
        throw std::runtime_error("invalid sampler '" + sampler_name + "' for MOSS-Image models");
    const auto key = normalize_sampler_key(sampler_name);
    // First-Block-Cache ([moss] fbcache*, or the request's own "fbcache"): the
    // samplers that evaluate the model once per step, one prompt per branch.
    FBCache fbc;
    int forwards = 0;   // the single-prompt forwards of this run, for the cache's own log line
    const bool fbcache_wanted = req.fbcache_override >= 0 ? req.fbcache_override == 1 : settings.fbcache;
    const bool single_evaluation = key == "euler" || key == "eulera" || key == "ersde";
    // One prompt per branch for the whole run: the cache compares and forecasts
    // from step to step, so a scheduled prompt (another embedding, usually of
    // another length, part-way) would be compared against the one before it.
    const bool scheduled = !schedule.positive.empty() || !schedule.negative.empty();
    // The decision is read from block 0. A branch that skips it shows no change
    // there and would skip the stack on every step it is allowed to.
    const bool skips_first_block = std::find(uncond_skip.begin(), uncond_skip.end(), 0) != uncond_skip.end();
    fbc.active = fbcache_wanted && single_evaluation && !prepared.composable && !scheduled && !skips_first_block;
    fbc.threshold = static_cast<float>(settings.fbcache_threshold);
    fbc.warmup_steps = settings.fbcache_warmup;
    fbc.max_consec_skips = settings.fbcache_max_consec_skips;
    fbc.taylor_order = settings.fbcache_taylor_order;
    fbc.total_steps = static_cast<int>(sig.size()) - 1;
    if (fbcache_wanted && !fbc.active && !meta)
        spdlog::info("[moss] fbcache not used: sampler '{}'{}{}{}", sampler_name,
                     prepared.composable ? ", composed prompts" : "", scheduled ? ", scheduled prompts" : "",
                     !skips_first_block ? "" : references.empty() ? ", [moss] uncond_skip_layers holds block 0"
                                                                    : ", [moss] edit_uncond_skip_layers holds block 0");
    if (meta) {
        // Every step allocates alike. With the cache, the replay walks far
        // enough to hold what a run holds at its peak (each branch's whole
        // history and one forecast): four steps, none of them a warm-up.
        const std::size_t walked = fbc.active ? 4 : 2;
        if (sig.size() > walked + 1) { sig.resize(walked); sig.push_back(0.0); }
        fbc.warmup_steps = 0;
        fbc.total_steps = static_cast<int>(sig.size());   // the replay's last step is not the run's
    }
    FBCacheScope fbcache_scope(fbc.active ? &fbc : nullptr);
    MossRopeScope rope_scope;
    const int count = static_cast<int>(sig.size());
    const bool inpaint_active = !req.init_mask.empty() && !req.init_image.empty();
    if (inpaint_active && (!inpaint.clean.defined() || !inpaint.keep.defined()))
        throw std::logic_error("MOSS inpaint denoise requires staged clean latent and keep mask");
    auto inpaint_generator = make_job_generator(impl_->device,
        static_cast<std::uint64_t>((req.seed == -1 ? 0x51A7 : req.seed) ^ 0x1717));
    bool scheduled_replayed = false;   // (the replay's one pass over the prompts it does not reach)
    DenoiseFn denoise = [&](const torch::Tensor& x, double sigma) -> torch::Tensor {
        int index = 0; double best = 1e300;
        for (int i = 0; i < count; ++i)
            if (const double d = std::abs(sig[static_cast<std::size_t>(i)] - sigma); d < best) { best = d; index = i; }
        const double fraction = count > 1 ? static_cast<double>(index) / (count - 1) : 0.0;
        torch::Tensor input = x;
        if (inpaint_active) {
            auto noise = fb::randn(fb::shape(inpaint.clean), inpaint_generator, inpaint.clean.options());
            auto noised = inpaint.clean * (1.0 - sigma) + noise * sigma;
            input = x * (1.0 - inpaint.keep) + noised * inpaint.keep;
        }
        // The model's time: diffusers' timestep, sigma * 1000 in float32.
        const double timestep = static_cast<double>(static_cast<float>(sigma) * 1000.0f);
        torch::Tensor v;
        if (prepared.composable) {
            for (std::size_t k = 0; k < prepared.composable_prompts.size(); ++k) {
                auto part = dit->forward(input, timestep, conditioning(composed_at(k, index)), {}, nullptr, refs);
                const float weight = prepared.composable_prompts[k].first;
                v = v.defined() ? v + weight * part : weight * part;
            }
        } else {
            fbc.branch = 0; fbc.step = index; ++forwards;
            v = dit->forward(input, timestep, conditioning(pick(schedule.positive, prepared.positive, index)),
                             {}, nullptr, refs);
        }
        const bool apply_cfg = meta ? any_guided_step
            : guided && fraction >= settings.cfg_interval_low && fraction <= settings.cfg_interval_high;
        if (meta && index == 0 && !scheduled_replayed) {
            // (see `unreached`: the prompts a schedule changes to after the steps the replay walks)
            scheduled_replayed = true;
            if (!prepared.composable)
                for (const std::size_t other : unreached(schedule.positive, prepared.positive, count - 1))
                    (void)dit->forward(input, timestep, conditioning(other), {}, nullptr, refs);
            else
                for (std::size_t k = 0; k < prepared.composable_prompts.size(); ++k)
                    for (const std::size_t other : unreached(composed_schedule(k), prepared.composable_prompts[k].second, count - 1))
                        (void)dit->forward(input, timestep, conditioning(other), {}, nullptr, refs);
            if (apply_cfg)
                for (const std::size_t other : unreached(schedule.negative, prepared.negative, count - 1))
                    (void)dit->forward(input, timestep, conditioning(other), uncond_skip, nullptr, negative_refs);
        }
        if (apply_cfg) {
            fbc.branch = 1; fbc.step = index; ++forwards;
            auto uncond = dit->forward(input, timestep, conditioning(pick(schedule.negative, prepared.negative, index)),
                                       uncond_skip, nullptr, negative_refs);
            v = uncond + cfg * (v - uncond);
        }
        auto denoised = input - static_cast<float>(sigma) * v;
        if (!inpaint_active) return denoised;
        return apply_inpaint_blend(denoised, inpaint.clean, inpaint.keep, sigma, req.soft_inpainting,
            std::max(0.0, static_cast<double>(req.soft_mask_blend_power)),
            std::max(0.0, static_cast<double>(req.soft_mask_blend_scale)),
            std::max(0.01, static_cast<double>(req.soft_inpaint_detail_preservation)));
    };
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
    if (fbc.active && !meta)
        spdlog::info("[moss] fbcache: {} of {} forwards skipped the stack (thr={:.3f} warmup={} maxskip={} taylor={})",
                     fbc.skipped, forwards, fbc.threshold, fbc.warmup_steps,
                     fbc.max_consec_skips, fbc.taylor_order);
    release_dit();
    return out;
}

torch::Tensor MossPipeline::stage_dit_sample(const GenerateParams& req, const torch::Tensor& text,
                                             const torch::Tensor& x_init, const InpaintConditioning& inpaint,
                                             const std::vector<torch::Tensor>& references) {
    return run_sampler(req, text, x_init, inpaint, false, references);
}

torch::Tensor MossPipeline::stage_dit_sample_hires(const GenerateParams& req, const torch::Tensor& text,
                                                   const torch::Tensor& x_init, const InpaintConditioning& inpaint,
                                                   const std::vector<torch::Tensor>& references) {
    return run_sampler(req, text, x_init, inpaint, true, references);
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
    // (guards: the tile against the latent decides the tiling, as the tile list the key holds does)
    set_stage_kind(tiles.tile_size > 0 && (plan::Dim(tiles.tile_size) < fb::dim(z32, 2)
                                           || plan::Dim(tiles.tile_size) < fb::dim(z32, 3))
        ? StageKind::VAE_DECODE_TILED : StageKind::VAE_DECODE);
    auto decoded = tiled_vae_decode(vae, z32, tiles.tile_size, moss_vae_overlap(tiles.tile_size),
        tiles.tile_batch).clamp(-1.0f, 1.0f);
    // Inpaint "only masked": paste the processed box back into the original.
    if (decode_pastes_inpaint(req)) {
        // (the original picture is CPU-prepared at the job's own size: the exact tier's)
        fb::exact_only("the MOSS decode's inpaint paste");
        const int height = static_cast<int>(fb::raw_size(latent, 2)) * kLatentStride;
        const int width = static_cast<int>(fb::raw_size(latent, 3)) * kLatentStride;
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
    const auto sizes = fb::weight_sizes(bytes);   // (the host picture's)
    out.height = static_cast<int>(sizes.at(0));
    out.width = static_cast<int>(sizes.at(1));
    out.rgb.assign(bytes.data_ptr<uint8_t>(), bytes.data_ptr<uint8_t>() + fb::weight_numel(bytes));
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
    if (fb::dim(up, 2) != hr_h || fb::dim(up, 3) != hr_w) {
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
    auto noise = fb::randn(fb::shape(z), generator, z.options());
    const double sigma = moss_schedule(req, true).front();
    return static_cast<float>(sigma) * noise + static_cast<float>(1.0 - sigma) * z;
}

torch::Tensor MossPipeline::stage_hires_init(const GenerateParams& req, const torch::Tensor& base_latent) {
    torch::NoGradGuard no_grad;
    const auto sizes = impl_->sizes(req);
    // Interpolate the VAE's own 32-channel /8 latent (the batch norm is a
    // per-channel affine map, so it commutes), then patch again.
    auto z32 = fb::interpolate(unpatch(base_latent.to(torch::kFloat32)), {sizes.hires_h * 2, sizes.hires_w * 2},
                               "bilinear");
    auto z = patch(z32);
    auto generator = make_job_generator(impl_->device,
        static_cast<std::uint64_t>(request_seed(req)) ^ 0x9E3779B97F4A7C15ULL);
    auto noise = fb::randn(fb::shape(z), generator, z.options());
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
std::size_t master_bytes(const Weights& weights, const std::function<bool(const std::string&)>& include) {
    std::size_t bytes = 0;
    for (const auto& key : weights.keys())
        if (!include || include(key)) bytes = checked_resource_add(bytes, fb::weight_bytes(*weights.get(key)));
    return bytes;
}

// The run's DiT forwards of a denoise stage: every step's branches (one prompt, or each composed part), and the
// negative branch on the steps inside the guidance interval (run_sampler: step i's fraction is i / steps).
std::uint64_t denoise_forwards(const GenerateParams& request, bool hires) {
    const auto& text = *request.prepared_host->moss_text;
    const auto& schedule = hires ? text.hires : text.base;
    const std::uint64_t branches = text.composable ? text.composable_prompts.size() : 1;
    const bool guided = std::abs(moss_cfg(request) - 1.0f) > 1e-3f && !distilled_request(request);
    const auto steps = static_cast<std::uint64_t>(std::max(1, schedule.steps));
    std::uint64_t guided_steps = 0;
    if (guided) {
        const auto settings = moss_settings();
        for (std::uint64_t i = 0; i < steps; ++i) {
            const double fraction = static_cast<double>(i) / static_cast<double>(steps);
            if (fraction >= settings.cfg_interval_low && fraction <= settings.cfg_interval_high) ++guided_steps;
        }
    }
    return steps * branches + guided_steps;
}
}  // namespace

plan::Dim MossStageSizes::offset(std::size_t prompt) const {
    plan::Dim offset = 0;   // (packed in order: PreparedMossPrompt::offset)
    for (std::size_t i = 0; i < prompt; ++i) offset += prompt_tokens.at(i);
    return offset;
}

MossStageSizes MossPipeline::request_sizes(const GenerateParams& req) {
    MossStageSizes sizes;
    sizes.latent_w = latent_extent(req.width);
    sizes.latent_h = latent_extent(req.height);
    const auto [hires_w, hires_h] = hires_size(req);
    sizes.hires_w = hires_w / kLatentStride;
    sizes.hires_h = hires_h / kLatentStride;
    if (req.prepared_host && req.prepared_host->moss_text)
        for (const auto& prompt : req.prepared_host->moss_text->prompts)
            sizes.prompt_tokens.emplace_back(static_cast<std::int64_t>(prompt.ids.size()));
    return sizes;
}

bool MossPipeline::decode_pastes_inpaint(const GenerateParams& req) {
    return !req.init_image.empty() && !req.init_mask.empty() && req.inpaint_full_res && req.hires_upscale <= 1.001f;
}

std::vector<int> MossPipeline::vae_tiles(const GenerateParams& request, int width, int height) {
    if (request.vae_tile_size > 0) return {request.vae_tile_size};
    const int latent_w = std::max(1, (width > 0 ? width : request.width) / 8);
    const int latent_h = std::max(1, (height > 0 ? height : request.height) / 8);
    // The whole picture first: the streamed VAE (row_streaming.hpp) needs only a few full activations, so it
    // fits most of the time and gives the untiled result. Tiles are the fallback, never below 32 latent units
    // (256 px): every tile still has its own GroupNorm statistics and middle block, so many small tiles show
    // more seams.
    std::vector<int> tiles{0};
    for (int tile = std::max(latent_w, latent_h) / 2; tile >= kMossMinVaeTile; tile /= 2) tiles.push_back(tile);
    return tiles;
}

int MossPipeline::vae_tile_batch(const GenerateParams& request, bool encode) {
    if (encode && request.vae_enc_tile_batch > 0) return request.vae_enc_tile_batch;
    if (request.vae_tile_batch > 0) return request.vae_tile_batch;
    const auto* dispatcher = dispatcher_for_generate();
    return dispatcher ? std::max(1, dispatcher->defaults().vae_tile_batch) : 1;
}

void MossPipeline::scale_denoise_plans(std::vector<StageResourcePlan>& plans, const GenerateParams& request,
                                       bool hires) {
    const auto forwards = denoise_forwards(request, hires);
    for (auto& plan : plans) {
        const auto replayed = plan.forward_count;
        if (!replayed) throw std::logic_error("MOSS metadata sampling executed no forwards");
        const double scale = static_cast<double>(forwards) / static_cast<double>(replayed);
        plan.compute_operations *= scale;
        plan.operator_invocations = static_cast<std::uint64_t>(static_cast<double>(plan.operator_invocations) * scale);
        plan.forward_count = forwards;
    }
}

std::vector<plan::PlanDraft> MossPipeline::resource_plans(const Stage& stage, const Gpu& card,
    const std::vector<torch::Tensor>& metadata, const MossStageSizes* sizes, const GenerateParams& request,
    int width, int height, std::deque<StageResourcePlan>& traced) {
    if (!request.prepared_host) throw std::logic_error("MOSS planning has no prepared host metadata");
    const auto& prepared = *request.prepared_host;
    const auto op = stage.op_tag();
    const auto dtype = c10::kBFloat16;
    const bool text = op == "moss_text_encode";
    const bool denoise = op.find("dit_sample") != std::string::npos;
    const bool hires = op.find("hires") != std::string::npos;
    const bool decode = op.find("vae_decode") != std::string::npos;
    const bool is_reference = reference_index(op) >= 0;
    const bool encode = op == "moss_hires_encode" || op == "moss_enhance_encode" || op == "moss_inpaint_encode" ||
                        is_reference || (op == "moss_init_latent" && !request.init_image.empty());
    // A reference is encoded at its own size (the CPU stage's prepared picture), not the request's.
    if (is_reference) {
        if (!request.prepared_anima_image) throw std::logic_error("MOSS reference planning has no prepared picture");
        width = request.prepared_anima_image->width;
        height = request.prepared_anima_image->height;
    }
    const bool vae = decode || encode;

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

    const std::vector<int> tiles = vae ? vae_tiles(request, width, height) : std::vector<int>{0};
    const int maximum_batch = vae_tile_batch(request, encode);
    const auto* dispatcher = dispatcher_for_generate();

    // Weights are the same for every tile candidate: measured once on Meta, constant work of the key's layouts
    // (never the stage's trace or pool: paused, as every family's loads are).
    std::size_t text_resident = 0, text_upload = 0;
    std::size_t dit_resident = 0, dit_upload = 0, dit_blocks = 0, dit_block_upload = 0;
    std::size_t vae_resident = 0, vae_upload = 0;
    MossDitConfig dit_config;
    std::vector<StreamingLayoutPlan> block_layouts;
    {
        const plan::PlanTracePause untraced;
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
            const auto skip_settings = moss_settings();
            for (const auto* layers : {&skip_settings.uncond_skip_layers, &skip_settings.edit_uncond_skip_layers})
                for (const int layer : *layers)
                    if (layer >= static_cast<int>(dit_config.layers))
                        throw std::runtime_error("MOSS config: [moss] uncond_skip_layers / edit_uncond_skip_layers block " +
                                                 std::to_string(layer) + " is outside the DiT's " +
                                                 std::to_string(dit_config.layers) + " blocks");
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
                const auto sizes = fb::weight_sizes(tensor);
                if (!source || source->shape != sizes)
                    throw std::logic_error("MOSS VAE source differs from module: " + key);
                const auto bytes = ResourceLiveness::bytes(sizes, torch::kFloat32);
                vae_resident = checked_resource_add(vae_resident, aligned_device_tensor_bytes(bytes));
                vae_upload = checked_resource_add(vae_upload, bytes);
            }
        }
    }

    std::vector<plan::PlanDraft> alternatives;
    for (const auto tile : tiles) {
      for (int batch = tile ? maximum_batch : 1;; batch = std::max(1, batch / 2)) {
        auto& plan = traced.emplace_back();
        plan.representation = "moss:" + op + ":" + std::to_string(tile) + ":" + std::to_string(batch);
        plan.tile_width = plan.tile_height = tile;
        plan.tile_batch = batch;
        plan.complete = true;
        if (vae) plan.forward_count = 0;
        auto reference = stage.model_ref();
        if (text) {
            reference.subkind = ModelSubkind::MossText;
            plan.retained_components.push_back({reference,
                component_representation_hash(text_master->key().hash, dtype, "moss_text")});
            plan.resident_weights_bytes = text_resident;
            plan.initial_h2d_bytes = text_upload;
        }
        if (denoise) {
            reference.subkind = ModelSubkind::MossDit;
            plan.retained_components.push_back({reference,
                component_representation_hash(dit_identity.hash, dtype, "moss_dit")});
            plan.resident_weights_bytes = dit_resident;
            plan.initial_h2d_bytes = dit_upload;
            if (factors) {
                // Factors upload per stage, to fold on the card at run time or
                // to merge as the DiT loads: the replay's trace prices the fold's
                // device bytes (the merge's are added below); only the copy is
                // declared here.
                for (const auto& record : factors->records)
                    for (const auto& tensor : {record.A, record.B, record.D, record.bias_delta})
                        if (tensor.defined())
                            plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, fb::weight_bytes(tensor));
            }
        }
        if (vae) {
            reference.subkind = ModelSubkind::MossVae;
            plan.retained_components.push_back({reference,
                component_representation_hash(vae_payload(prepared.bundle.vae), torch::kFloat32, "moss_vae")});
            plan.resident_weights_bytes = checked_resource_add(plan.resident_weights_bytes, vae_resident);
            plan.initial_h2d_bytes = checked_resource_add(plan.initial_h2d_bytes, vae_upload);
        }

        MossPipeline pipeline(torch::Device(torch::kMeta), dtype);
        pipeline.set_bundle(prepared.bundle);
        pipeline.impl_->plan_sizes = sizes ? std::optional<MossStageSizes>(*sizes) : std::nullopt;
        {
            // The components the replay runs, shape-only, bound to Meta storage: constant work of the key's
            // layouts (paused: never the stage's trace or pool).
            const plan::PlanTracePause untraced;
            const MetaAllocationTracePause unpooled;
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
        auto replay_plan = std::make_shared<StageResourcePlan>(plan);
        if (text) replay_plan->prepared_models.push_back(text_master);
        if (denoise) {
            replay_plan->prepared_models.push_back(dit_master);
            if (factors) replay_plan->prepared_models.push_back(std::const_pointer_cast<PreparedLoraFactors>(factors));
        }
        StageResourcePlanScope selection(replay_plan);
        MetaOperatorPlanningScope operators(card.cuda_index(), plan, card.total_vram_bytes());
        torch::AutoGradMode grad(false);
        MetaAllocationTraceScope trace(512, true);
        torch::Tensor output;
        InpaintConditioning inpaint_output;
        auto meta_request = request;
        if (denoise) {
            const bool has_inpaint = !request.init_image.empty() && !request.init_mask.empty();
            const std::size_t fixed = has_inpaint ? 4 : 2;
            if (metadata.size() != fixed + request.ref_images.size())
                throw std::logic_error("MOSS denoise retained-input declaration is incomplete");
            InpaintConditioning inpaint;
            if (has_inpaint) inpaint = {metadata[2], metadata[3]};
            const std::vector<torch::Tensor> references(metadata.begin() + static_cast<std::ptrdiff_t>(fixed), metadata.end());
            output = hires
                ? pipeline.stage_dit_sample_hires(meta_request, metadata[0], metadata[1], inpaint, references)
                : pipeline.stage_dit_sample(meta_request, metadata[0], metadata[1], inpaint, references);
        } else if (text) output = pipeline.stage_text_encode(meta_request);
        else if (decode) output = pipeline.stage_vae_decode(meta_request, metadata.at(0));
        else if (op == "moss_hires_encode") output = pipeline.stage_hires_encode(meta_request, metadata.at(0));
        else if (op == "moss_enhance_encode") output = pipeline.stage_encode_init_only(meta_request);
        else if (is_reference) output = pipeline.stage_ref_encode(meta_request);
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
        // (the one output / pool / activation arithmetic; each storage once)
        auto draft = fb::draft_of(plan);
        fb::finish_trace(draft, trace, {output, inpaint_output.clean, inpaint_output.keep});
        // The merge runs as the DiT loads, before any forward: the larger of the two.
        if (merging)
            draft.set(plan::PlanField::activation_bytes,
                      plan::max(draft.get(plan::PlanField::activation_bytes),
                                plan::Dim(static_cast<std::int64_t>(pending_bake->plan.device_bytes))));
        if (denoise) {
            const auto replayed = pipeline.impl_->dit->metadata_forward_count;
            if (!replayed) throw std::logic_error("MOSS metadata sampling executed no forwards");
            if (request.ref_images.empty()) {
                // The replay's own work and forwards: scale_denoise_plans scales them to the run in the plan's
                // finish, a fresh trace's and a template's answer alike.
                draft.plan.forward_count = replayed;
            } else {
                // The reference pass is once a stage, not a forward: the forwards around it are scaled and it
                // is added once (the exact tier: the key is never templated with reference pictures).
                const auto forwards = denoise_forwards(request, hires);
                const double once = pipeline.impl_->reference_operations;
                const auto once_calls = pipeline.impl_->reference_invocations;
                auto& counted = draft.plan;
                counted.forward_count = forwards;
                counted.compute_operations = (counted.compute_operations - once)
                    * static_cast<double>(forwards) / static_cast<double>(replayed) + once;
                counted.operator_invocations = static_cast<std::uint64_t>(
                    static_cast<double>(counted.operator_invocations - once_calls) * forwards / replayed) + once_calls;
            }
        }
        if (text) draft.plan.forward_count = request.prepared_host->moss_text->prompts.size();
        if (denoise && factors)
            spdlog::info("[moss-bake] plan {} on cuda:{}: merging={} merged={} resident={:.1f} MiB activation={:.1f} MiB "
                         "merge_working_set={:.1f} MiB h2d={:.1f} MiB",
                         draft.plan.representation, card.cuda_index(), merging, pipeline.impl_->dit_merged,
                         draft.plan.resident_weights_bytes / 1048576.0, draft.plan.activation_bytes / 1048576.0,
                         merging ? pending_bake->plan.device_bytes / 1048576.0 : 0.0,
                         draft.plan.initial_h2d_bytes / 1048576.0);
        // A merge runs on the resident DiT (the whole of it, as it loads): never streamed.
        const bool stream_dit = denoise && runtime_tuning().stream_always("moss_dit") && !merging;
        if (!stream_dit) {
            alternatives.push_back(std::move(draft));
        } else {
            if (dit_config.int8)
                throw std::runtime_error("MOSS: always_stream moss_dit requires the dense DiT (INT8 streams are not implemented)");
            const int max_depth = std::min(static_cast<int>(dit_config.layers),
                std::max(1, dispatcher ? dispatcher->defaults().prefetch_depth : 1));
            for (int depth = 1; depth <= max_depth; ++depth) {
                // (plain fields only: the resident draft's expressions carry over)
                auto streamed = draft;
                auto& p = streamed.plan;
                p.compute_reference = draft.plan.representation;
                p.representation += ":streamed:" + std::to_string(depth);
                p.streamed = true;
                p.prefetch_depth = depth;
                p.streaming_layouts = block_layouts;
                p.resident_weights_bytes -= std::min(p.resident_weights_bytes, dit_blocks);
                p.initial_h2d_bytes -= std::min(p.initial_h2d_bytes, dit_block_upload);
                // (the reference pass walks the blocks once before the first forward)
                if (!request.ref_images.empty())
                    p.initial_h2d_bytes = checked_resource_add(p.initial_h2d_bytes, dit_block_upload);
                p.h2d_bytes_per_forward = dit_block_upload;
                p.streaming_ring_bytes = 0;
                for (const auto& layout : block_layouts)
                    p.streaming_ring_bytes = checked_resource_add(p.streaming_ring_bytes,
                        checked_resource_mul(static_cast<std::size_t>(depth + 1), layout.entry_bytes));
                auto ref = stage.model_ref(); ref.subkind = ModelSubkind::MossDit;
                p.retained_components = {{ref, component_representation_hash(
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
