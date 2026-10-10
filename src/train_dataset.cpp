#include "foxburrow/train_job.hpp"
#include "foxburrow/train_state.hpp"   // which requests run their text inside the step

#include "foxburrow/checksum.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/content_digest.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace foxburrow {

namespace {

std::filesystem::path g_train_root;
std::filesystem::path g_private_lora_dir;   // guarded by g_train_root_mu
std::mutex g_train_root_mu;

std::uint64_t mix(std::uint64_t value) {
    // splitmix64 finaliser: a full-avalanche hash for deriving per-use seeds.
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

template <class T>
T field(const nlohmann::json& object, const char* name, T fallback) {
    const auto found = object.find(name);
    if (found == object.end() || found->is_null()) return fallback;
    try { return found->get<T>(); }
    catch (const std::exception&) {
        throw std::runtime_error(std::string("invalid training parameter '") + name + "'");
    }
}

const nlohmann::json& section(const nlohmann::json& object, const char* name) {
    static const nlohmann::json empty = nlohmann::json::object();
    const auto found = object.find(name);
    if (found == object.end() || found->is_null()) return empty;
    if (!found->is_object())
        throw std::runtime_error(std::string("invalid training parameter section '") + name + "'");
    return *found;
}

std::vector<std::string> split_tags(const std::string& caption) {
    std::vector<std::string> tags;
    std::size_t begin = 0;
    while (begin <= caption.size()) {
        auto end = caption.find(',', begin);
        if (end == std::string::npos) end = caption.size();
        auto first = begin, last = end;
        while (first < last && std::isspace(static_cast<unsigned char>(caption[first]))) ++first;
        while (last > first && std::isspace(static_cast<unsigned char>(caption[last - 1]))) --last;
        if (last > first) tags.push_back(caption.substr(first, last - first));
        begin = end + 1;
    }
    return tags;
}

std::string join_tags(const std::vector<std::string>& tags) {
    std::string result;
    for (const auto& tag : tags) {
        if (!result.empty()) result += ", ";
        result += tag;
    }
    return result;
}

// Bucket shapes of roughly constant area around resolution^2, on the family's
// pixel grid, as the reference trainers build them. The request's bucket
// range is stated for its own `resolution`; at another of its resolutions the
// range is in the same proportion to it.
std::vector<std::pair<int, int>> bucket_shapes(const TrainParams& params, int grid, int resolution) {
    std::vector<std::pair<int, int>> shapes;
    const auto area = static_cast<std::int64_t>(resolution) * resolution;
    const auto in_proportion = [&](int edge) {
        return static_cast<int>(static_cast<std::int64_t>(edge) * resolution / params.resolution);
    };
    const int bucket_min = resolution == params.resolution ? params.bucket_min
        : std::max(grid, in_proportion(params.bucket_min));
    const int bucket_max = resolution == params.resolution ? params.bucket_max : in_proportion(params.bucket_max);
    const auto add = [&](int width, int height) {
        if (width < bucket_min || height < bucket_min || width > bucket_max || height > bucket_max) return;
        if (std::find(shapes.begin(), shapes.end(), std::pair{width, height}) == shapes.end())
            shapes.emplace_back(width, height);
    };
    const int square = (resolution / grid) * grid;
    add(square, square);
    // A coarser step still starts from a width on the grid.
    const int step = params.bucket_step > 0 ? params.bucket_step : grid;
    for (int width = ((bucket_min + grid - 1) / grid) * grid; width <= bucket_max; width += step) {
        // (clamped to the range, as the reference trainers do: a narrow
        // range then still has a bucket per width, not the square alone)
        const int height = std::min((bucket_max / grid) * grid,
                                    static_cast<int>((area / width) / grid) * grid);
        if (height <= 0) continue;
        add(width, height);
        add(height, width);
    }
    if (shapes.empty()) throw std::runtime_error("training bucket range admits no shape");
    return shapes;
}

TrainImage manifest_image(const nlohmann::json& entry);
void schedule_dataset(TrainDataset& dataset, std::vector<TrainImage> sources, const TrainParams& params);

}  // namespace

TrainingTuning& training_tuning() {
    static TrainingTuning tuning;
    return tuning;
}

namespace {
std::mutex g_step_time_mu;
// By what sets a step's length: the family, the batch, the resolutions, and
// whether the text encoders (or Anima's LLM adapter) run inside the step. (A
// job that trains them took its segment length from one that does not, and
// the other way round: 327 ms a step against 290 on Anima.)
using StepTimeKey = std::tuple<ModelFamily, int, std::vector<int>, bool>;
std::map<StepTimeKey, double> g_step_time_ms;

StepTimeKey step_time_key(const TrainParams& params) {
    // (a request built in code, not parsed, names its one resolution only)
    return {params.family, params.batch,
            params.resolutions.empty() ? std::vector<int>{params.resolution} : params.resolutions,
            train::trains_text_encoders(params) || train::anima_text_in_step(params)};
}
}  // namespace

void note_train_step_ms(const TrainParams& params, double ms_per_step) {
    if (!(ms_per_step > 0.0)) return;
    std::lock_guard lock(g_step_time_mu);
    g_step_time_ms[step_time_key(params)] = ms_per_step;
}

double observed_train_step_ms(const TrainParams& params) {
    std::lock_guard lock(g_step_time_mu);
    const auto found = g_step_time_ms.find(step_time_key(params));
    return found == g_step_time_ms.end() ? 0.0 : found->second;
}

void set_train_data_root(std::filesystem::path root) {
    std::lock_guard lock(g_train_root_mu);
    g_train_root = std::move(root);
}

std::filesystem::path train_data_root() {
    std::lock_guard lock(g_train_root_mu);
    if (g_train_root.empty()) throw std::logic_error("training data directory is not configured");
    return g_train_root;
}

void set_private_lora_dir(std::filesystem::path dir) {
    std::lock_guard lock(g_train_root_mu);
    g_private_lora_dir = std::move(dir);
}

std::string install_private_lora(const std::filesystem::path& source) {
    std::filesystem::path dir;
    {
        std::lock_guard lock(g_train_root_mu);
        dir = g_private_lora_dir;
    }
    if (dir.empty()) return {};
    const auto sha256 = sha256_file(source);
    if (sha256.empty()) throw std::runtime_error("cannot hash " + source.string());
    const auto destination = dir / (sha256 + ".safetensors");
    const auto size = std::filesystem::file_size(source);
    std::error_code ec;
    // Already there with the same bytes (the name is their hash; a file of
    // another size under it is not what it says, and is replaced).
    if (std::filesystem::file_size(destination, ec) == size && !ec) return sha256;
    // Under a name the registry ignores until the copy is whole: the rename is
    // what it sees, so it never hashes a partial file. The name is this
    // call's own, so two jobs that end with the same bytes each copy their
    // own file and the second rename replaces the first with its equal.
    static std::atomic<std::uint64_t> sequence{0};
    const auto partial = dir / ("." + sha256 + "." + std::to_string(::getpid()) + "."
                                + std::to_string(sequence.fetch_add(1)) + ".partial");
    try {
        std::filesystem::copy_file(source, partial, std::filesystem::copy_options::overwrite_existing);
        std::filesystem::rename(partial, destination);
    } catch (...) {
        std::filesystem::remove(partial, ec);
        throw;
    }
    return sha256;
}

std::filesystem::path private_lora_destination(const std::string& sha256) {
    std::filesystem::path dir;
    {
        std::lock_guard lock(g_train_root_mu);
        dir = g_private_lora_dir;
    }
    if (dir.empty()) throw std::runtime_error("this burrow has no private LoRA directory");
    if (!is_sha256_digest(sha256))
        throw std::runtime_error("invalid LoRA sha256 (expected 64 lowercase hex characters)");
    return dir / (sha256 + ".safetensors");
}

std::filesystem::path installed_private_lora(const std::string& sha256) {
    std::filesystem::path dir;
    {
        std::lock_guard lock(g_train_root_mu);
        dir = g_private_lora_dir;
    }
    if (dir.empty() || !is_sha256_digest(sha256)) return {};
    const auto path = dir / (sha256 + ".safetensors");
    std::error_code error;
    return std::filesystem::is_regular_file(path, error) ? path : std::filesystem::path{};
}

std::filesystem::path train_dataset_path(const std::string& sha256) {
    if (sha256.size() != 64 || !std::all_of(sha256.begin(), sha256.end(), [](unsigned char c) {
            return std::isdigit(c) || (c >= 'a' && c <= 'f'); }))
        throw std::runtime_error("invalid dataset sha256 (expected 64 lowercase hex characters)");
    return train_data_root() / "datasets" / (sha256 + ".fbds");
}

std::filesystem::path train_job_directory(const std::string& job_id) {
    const bool plain = !job_id.empty() && job_id.size() <= 128
        && std::all_of(job_id.begin(), job_id.end(), [](unsigned char c) {
               return std::isalnum(c) || c == '-' || c == '_'; });
    if (!plain)
        throw std::runtime_error("invalid training job id (letters, digits, '-' and '_' only)");
    return train_data_root() / "jobs" / job_id;
}

void remove_train_job_files(const std::string& job_id, const std::vector<std::filesystem::path>& files) {
    namespace fs = std::filesystem;
    std::error_code ignored;
    for (const auto& file : files) fs::remove(file, ignored);
    // An earlier attempt of the same job (one that failed and was resumed)
    // wrote into the same two directories and its record is gone: what is
    // still in them is this job's too. Regular files only, each by its path.
    const auto directory = train_job_directory(job_id);
    for (const auto& owned : {directory / "previews", directory}) {
        std::vector<fs::path> leftovers;
        for (fs::directory_iterator entry(owned, ignored), end; !ignored && entry != end;
             entry.increment(ignored))
            if (entry->is_regular_file(ignored)) leftovers.push_back(entry->path());
        for (const auto& file : leftovers) fs::remove(file, ignored);
        // remove() takes a directory only when it is empty.
        fs::remove(owned, ignored);
    }
}

void remove_train_dataset(const std::string& sha256) {
    std::error_code ignored;
    std::filesystem::remove(train_dataset_path(sha256), ignored);
}

std::size_t sweep_train_data(std::chrono::seconds retention, const std::set<std::string>& live_jobs,
                             const std::set<std::string>& live_datasets,
                             const std::set<std::string>& live_pictures) {
    namespace fs = std::filesystem;
    const auto root = train_data_root();
    const auto cutoff = fs::file_time_type::clock::now() - retention;
    std::size_t removed = 0;
    std::error_code error;
    const auto stale = [&](const fs::path& file) {
        const auto written = fs::last_write_time(file, error);
        return !error && written < cutoff;
    };
    for (fs::directory_iterator entry(root / "datasets", error), end; !error && entry != end;
         entry.increment(error)) {
        const auto path = entry->path();
        if (!entry->is_regular_file(error) || live_datasets.count(path.stem().string())) continue;
        if (stale(path) && fs::remove(path, error)) ++removed;
    }
    // (A picture's time is when a claim last listed it. A partial one that
    // was never finished goes by the same rule.)
    for (fs::directory_iterator entry(root / "pictures", error), end; !error && entry != end;
         entry.increment(error)) {
        const auto path = entry->path();
        if (!entry->is_regular_file(error) || live_pictures.count(path.filename().string())) continue;
        if (stale(path) && fs::remove(path, error)) ++removed;
    }
    for (fs::directory_iterator entry(root / "jobs", error), end; !error && entry != end;
         entry.increment(error)) {
        const auto directory = entry->path();
        if (!entry->is_directory(error) || live_jobs.count(directory.filename().string())) continue;
        // A job directory goes as a whole, once nothing in it is recent.
        std::vector<fs::path> files, directories{directory};
        bool recent = false;
        for (fs::recursive_directory_iterator inner(directory, error), inner_end;
             !error && inner != inner_end; inner.increment(error)) {
            if (inner->is_directory(error)) directories.push_back(inner->path());
            else {
                files.push_back(inner->path());
                recent = recent || !stale(inner->path());
            }
        }
        if (recent || (files.empty() && !stale(directory))) continue;
        for (const auto& file : files)
            if (fs::remove(file, error)) ++removed;
        for (auto inner = directories.rbegin(); inner != directories.rend(); ++inner)
            fs::remove(*inner, error);
    }
    return removed;
}

TrainParams parse_train_params(const nlohmann::json& p) {
    TrainParams out;
    const auto family = field<std::string>(p, "family", "sdxl");
    if (family == "sdxl") out.family = ModelFamily::SDXL;
    else if (family == "anima") out.family = ModelFamily::Anima;
    else throw std::runtime_error("invalid training family '" + family + "'");
    out.model = field<std::string>(p, "model", "");
    if (out.model.empty()) throw std::runtime_error("invalid training request: model is required");
    out.dataset_sha256 = field<std::string>(p, "dataset_sha256", "");
    // (A request that lists its pictures has no container: the list itself,
    // which is part of what the digest below is taken over, is its dataset.)
    if (const auto dataset = p.find("dataset"); dataset != p.end() && !dataset->is_null()) {
        if (!dataset->is_object() || !dataset->contains("images") || !(*dataset)["images"].is_array())
            throw std::runtime_error("invalid training request: dataset is an object with a list of images");
        if (!out.dataset_sha256.empty())
            throw std::runtime_error("invalid training request: dataset and dataset_sha256 are one or the other");
        // (what stands for the container's hash wherever one is recorded:
        // the hash of the list, which names every picture by its own)
        ContentDigest identity;
        identity.field("foxburrow-train-pictures-v1");
        identity.field((*dataset)["images"].dump());
        out.dataset_sha256 = identity.finish();
        out.dataset_pictures = true;
    }
    out.output_name = field<std::string>(p, "output_name", "");
    out.epochs = field<int>(p, "epochs", out.epochs);
    out.max_steps = field<int>(p, "max_steps", 0);
    out.prior_weight = field<double>(section(p, "regularisation"), "weight", out.prior_weight);
    out.repeats = field<int>(p, "repeats", out.repeats);
    out.batch = field<int>(p, "batch", out.batch);
    if (const auto resolutions = p.find("resolutions"); resolutions != p.end() && !resolutions->is_null()) {
        if (!resolutions->is_array() || resolutions->empty() || resolutions->size() > 4)
            throw std::runtime_error("invalid training request: resolutions is a list of one to four resolutions");
        for (const auto& entry : *resolutions) {
            if (!entry.is_number_integer())
                throw std::runtime_error("invalid training request: resolutions is a list of whole numbers");
            const auto resolution = entry.get<std::int64_t>();
            if (resolution < 256 || resolution > 2048)
                throw std::runtime_error("invalid training request: resolution out of range");
            if (std::find(out.resolutions.begin(), out.resolutions.end(), static_cast<int>(resolution))
                    != out.resolutions.end())
                throw std::runtime_error("invalid training request: resolutions names one twice");
            out.resolutions.push_back(static_cast<int>(resolution));
        }
    }
    const int largest = out.resolutions.empty() ? 1024
        : *std::max_element(out.resolutions.begin(), out.resolutions.end());
    out.resolution = field<int>(p, "resolution", largest);
    // (The bucket range is stated for `resolution` and scaled down to the
    // others, and the base model is planned at it: it is the largest.)
    if (!out.resolutions.empty() && out.resolution != largest)
        throw std::runtime_error("invalid training request: resolution, named beside resolutions, must be the "
                                 "largest of them");
    if (out.resolutions.empty()) out.resolutions.push_back(out.resolution);
    out.flip = field<bool>(p, "flip", out.flip);
    out.seed = field<std::uint64_t>(p, "seed", 0);
    out.deterministic = field<bool>(p, "deterministic", false);
    out.segment_steps = field<int>(p, "segment_steps", 0);
    out.resume_job = field<std::string>(section(p, "resume"), "job", "");
    out.resume_if_any = field<bool>(section(p, "resume"), "if_any", false);
    out.start_step = field<std::int64_t>(section(p, "start"), "step", 0);
    out.start_ramp_steps = field<int>(section(p, "start"), "ramp_steps", 0);
    if (out.start_step < 0 || out.start_ramp_steps < 0 || out.start_ramp_steps > 100000)
        throw std::runtime_error("invalid training request: start step / ramp_steps out of range");
    out.init_lora = field<std::string>(p, "init_lora", "");
    out.save_epoch_loras = field<bool>(p, "save_epoch_loras", false);
    if (!out.init_lora.empty() && !is_sha256_digest(out.init_lora))
        throw std::runtime_error("invalid training request: init_lora is a full sha256 (64 lower-case hex characters)");
    {
        // What a step does is fixed by everything but these: where to resume
        // from, the previews, what is saved along the way, and how the steps
        // are cut into segments.
        auto defining = p;
        if (defining.is_object()) {
            // (Nor by where a run that is sent to another burrow goes on from,
            // and the LoRA it goes on from: `start`, and `init_lora` beside it.
            // A request that continues a LoRA from its first step names
            // init_lora without `start`, and that one does define it.)
            //
            // The bot names the LoRA the run was STARTED from, if any, in
            // `origin_lora` on every claim of the run (null for none), and
            // that is what defines it: `init_lora` itself becomes the last
            // epoch's LoRA once the run has one. Without that, a run started
            // from a LoRA would be one request before its first epoch and
            // another after it, and could not go on from its own state.
            if (defining.contains("origin_lora")) {
                const auto origin = defining["origin_lora"];
                defining.erase("origin_lora");
                if (origin.is_string() && !origin.get<std::string>().empty()) defining["init_lora"] = origin;
                else defining.erase("init_lora");
            } else if (defining.contains("start") && defining["start"].is_object()
                       && defining["start"].contains("step") && defining["start"]["step"].is_number_integer()
                       && defining["start"]["step"].get<std::int64_t>() > 0) {
                // (a bot that does not say: a start past the first step means
                // the LoRA is an epoch of this run, not what it began from)
                defining.erase("init_lora");
            }
            // (Nor by the card the bot names for it, `gpu`: a run found
            // again on its burrow is claimed with none, and one that
            // continues from its state may be given another.)
            for (const char* key : {"resume", "start", "gpu", "samples", "sample_baseline", "sample_every_epochs",
                                    "segment_steps", "output_name", "save_epoch_loras"})
                defining.erase(key);
        }
        // (How many images are held out for validation decides the steps;
        // the levels they are measured at do not, and a request that holds
        // none out is the request without the section.)
        if (defining.is_object() && defining.contains("validation")) {
            auto& validation = defining["validation"];
            if (validation.is_object()) validation.erase("levels");
            // (the parser below takes whole numbers only, so 0 is 0 here)
            const bool none = validation.is_null() || (validation.is_object()
                && (!validation.contains("images") || validation["images"].is_null()
                    || (validation["images"].is_number_integer() && validation["images"].get<std::int64_t>() == 0)));
            if (none) defining.erase("validation");
        }
        // (a request that asks for no mask is the request without the section)
        if (defining.is_object() && defining.contains("mask")) {
            const auto& mask = defining["mask"];
            const bool none = mask.is_null() || (mask.is_object()
                && (!mask.contains("source") || mask["source"].is_null()
                    || (mask["source"].is_string() && mask["source"].get<std::string>() == "none")));
            if (none) defining.erase("mask");
            // (`model` named the background remover of the burrow-made masks
            // there once were: it is read no more and decides nothing)
            else if (defining["mask"].is_object()) defining["mask"].erase("model");
        }
        out.request_digest = payload_hash_of(defining.dump()).digest.hex();
    }

    const auto& bucket = section(p, "bucket");
    out.bucket_min = field<int>(bucket, "min", out.resolution / 2);
    out.bucket_max = field<int>(bucket, "max", out.resolution * 2);

    const auto& adapter = section(p, "adapter");
    out.adapter.type = field<std::string>(adapter, "type", out.adapter.type);
    out.adapter.rank = field<int>(adapter, "rank", out.adapter.rank);
    out.adapter.alpha = field<double>(adapter, "alpha", static_cast<double>(out.adapter.rank));
    out.adapter.rslora = field<bool>(adapter, "rslora", false);
    out.adapter.dora = field<bool>(adapter, "dora", false);
    out.adapter.lokr_factor = field<int>(adapter, "lokr_factor", out.adapter.lokr_factor);
    out.adapter.conv_rank = field<int>(adapter, "conv_rank", 0);
    out.adapter.conv_alpha = field<double>(adapter, "conv_alpha", 0.0);
    out.adapter.loraplus_ratio = field<double>(adapter, "loraplus_ratio", 1.0);
    out.adapter.rank_dropout = field<double>(adapter, "rank_dropout", 0.0);
    out.adapter.module_dropout = field<double>(adapter, "module_dropout", 0.0);
    if (const auto targets = adapter.find("targets"); targets != adapter.end() && targets->is_array())
        out.adapter.targets = targets->get<std::vector<std::string>>();

    const auto& optimizer = section(p, "optimizer");
    out.optimizer.name = field<std::string>(optimizer, "name", out.optimizer.name);
    // Each optimizer's own defaults where they differ from AdamW's.
    if (out.optimizer.name == "adopt") {
        out.optimizer.beta2 = 0.9999;
        out.optimizer.eps = 1e-6;
    } else if (out.optimizer.name == "adafactor" || out.optimizer.name == "came") {
        out.optimizer.eps = 1e-30;
        out.optimizer.weight_decay = 0.0;
    } else if (out.optimizer.name == "prodigy") {
        out.optimizer.weight_decay = 0.0;   // the reference's
    } else if (out.optimizer.name == "prodigy_schedulefree") {
        // The reference's: and no gradient clipping, which it warns against
        // (its update is already scaled per tensor).
        out.optimizer.beta2 = 0.99;
        out.optimizer.weight_decay = 0.0;
        out.optimizer.max_grad_norm = 0.0;
    }
    out.optimizer.beta3 = field<double>(optimizer, "beta3", out.optimizer.beta3);
    out.optimizer.eps2 = field<double>(optimizer, "eps2", out.optimizer.eps2);
    out.optimizer.clip_threshold = field<double>(optimizer, "clip_threshold", out.optimizer.clip_threshold);
    out.optimizer.decay_rate = field<double>(optimizer, "decay_rate", out.optimizer.decay_rate);
    out.optimizer.lr = field<double>(optimizer, "lr", out.optimizer.lr);
    out.optimizer.te_lr = field<double>(optimizer, "te_lr", 0.0);
    out.optimizer.llm_lr = field<double>(optimizer, "llm_lr", 0.0);
    out.optimizer.ema_decay = field<double>(p, "ema", 0.0);
    out.optimizer.weight_decay = field<double>(optimizer, "weight_decay", out.optimizer.weight_decay);
    out.optimizer.beta1 = field<double>(optimizer, "beta1", out.optimizer.beta1);
    out.optimizer.beta2 = field<double>(optimizer, "beta2", out.optimizer.beta2);
    out.optimizer.eps = field<double>(optimizer, "eps", out.optimizer.eps);
    out.optimizer.schedule = field<std::string>(optimizer, "schedule", out.optimizer.schedule);
    out.optimizer.warmup_steps = field<int>(optimizer, "warmup_steps", 0);
    out.optimizer.max_grad_norm = field<double>(optimizer, "max_grad_norm", out.optimizer.max_grad_norm);
    out.optimizer.d0 = field<double>(optimizer, "d0", out.optimizer.d0);
    out.optimizer.d_coef = field<double>(optimizer, "d_coef", out.optimizer.d_coef);
    out.optimizer.growth_rate = field<double>(optimizer, "growth_rate", out.optimizer.growth_rate);
    out.optimizer.bias_correction = field<bool>(optimizer, "use_bias_correction", out.optimizer.bias_correction);
    out.optimizer.safeguard_warmup = field<bool>(optimizer, "safeguard_warmup", out.optimizer.safeguard_warmup);

    const auto& noise = section(p, "noise");
    out.noise.offset = field<double>(noise, "offset", 0.0);
    out.noise.multires_iterations = field<int>(noise, "multires_iterations", 0);
    out.noise.multires_discount = field<double>(noise, "multires_discount", out.noise.multires_discount);
    out.noise.min_snr_gamma = field<double>(noise, "min_snr_gamma", out.noise.min_snr_gamma);
    out.noise.input_perturbation = field<double>(noise, "input_perturbation", 0.0);
    out.noise.timestep = field<std::string>(noise, "timestep",
        out.family == ModelFamily::Anima ? "sigmoid" : "uniform");
    out.noise.sigmoid_scale = field<double>(noise, "sigmoid_scale", 1.0);
    out.noise.shift = field<double>(noise, "shift", out.family == ModelFamily::Anima ? 3.0 : 1.0);
    out.noise.min_timestep = field<int>(noise, "min_timestep", 0);
    out.noise.max_timestep = field<int>(noise, "max_timestep", 1000);
    out.noise.p2_gamma = field<double>(noise, "p2_gamma", 0.0);
    out.noise.loss = field<std::string>(noise, "loss", "l2");
    out.noise.huber_schedule = field<std::string>(noise, "huber_schedule",
        out.family == ModelFamily::Anima ? "exponential" : "snr");
    out.noise.huber_c = field<double>(noise, "huber_c", 0.1);
    out.noise.huber_scale = field<double>(noise, "huber_scale", 1.0);
    out.noise.logit_mean = field<double>(noise, "logit_mean", out.noise.logit_mean);
    out.noise.logit_std = field<double>(noise, "logit_std", out.noise.logit_std);
    out.noise.mode_scale = field<double>(noise, "mode_scale", out.noise.mode_scale);
    out.noise.weighting = field<std::string>(noise, "weighting", out.noise.weighting);
    out.noise.debiased = field<bool>(noise, "debiased", false);
    out.noise.v_pred_like_loss = field<double>(noise, "v_pred_like_loss", 0.0);
    out.noise.scale_v_pred_loss = field<bool>(noise, "scale_v_pred_loss", false);
    out.optimizer.restarts = field<int>(optimizer, "restarts", out.optimizer.restarts);
    out.bucket_step = field<int>(bucket, "step", 0);
    out.allow_fp8_base = field<bool>(section(p, "precision"), "allow_fp8_base", true);

    const auto& caption = section(p, "caption");
    out.caption_mode = field<std::string>(caption, "mode", out.caption_mode);
    out.trigger = field<std::string>(caption, "trigger", "");
    out.shuffle_tags = field<bool>(caption, "shuffle", true);
    out.keep_tokens = field<int>(caption, "keep_tokens", 0);
    // (Off unless asked for, whatever the family: a request's captions must
    // not change under a job that is resumed, and a resume is matched by the
    // request as sent. The bot asks for it on Anima jobs.)
    out.caption_sections = field<bool>(caption, "sections", false);
    out.caption_variants = field<int>(caption, "variants", out.caption_variants);
    out.caption_dropout = field<double>(caption, "dropout", out.caption_dropout);
    out.tag_dropout = field<double>(caption, "tag_dropout", out.tag_dropout);
    out.max_chunks = field<int>(caption, "max_chunks", out.max_chunks);

    const auto bad = [](const std::string& what) {
        throw std::runtime_error("invalid training request: " + what);
    };
    {
        const auto& validation = section(p, "validation");
        // (a whole number, written as one: 2 and 2.0 would be one request
        // with two digests)
        if (const auto images = validation.find("images");
            images != validation.end() && !images->is_null() && !images->is_number_integer())
            bad("validation images is a whole number");
        out.validation_images = field<int>(validation, "images", 0);
        if (out.validation_images < 0 || out.validation_images > 64) bad("validation images out of range (0 to 64)");
        if (const auto levels = validation.find("levels"); levels != validation.end() && !levels->is_null()) {
            if (!levels->is_array() || levels->empty() || levels->size() > 16)
                bad("validation levels is a list of one to sixteen noise levels");
            out.validation_levels.clear();
            for (const auto& level : *levels) {
                if (!level.is_number()) bad("validation levels is a list of numbers");
                const double value = level.get<double>();
                if (!(value > 0.0) || !(value < 1.0)) bad("a validation level is above 0 and below 1");
                out.validation_levels.push_back(value);
            }
        }
    }
    {
        const auto& mask = section(p, "mask");
        out.mask_source = field<std::string>(mask, "source", "none");
        if (out.mask_source != "none" && out.mask_source != "alpha")
            bad("unknown mask source '" + out.mask_source + "' (none, alpha)");
        out.mask_unmasked_weight = field<double>(mask, "unmasked_weight", out.mask_unmasked_weight);
        if (!(out.mask_unmasked_weight >= 0.0) || !(out.mask_unmasked_weight <= 1.0))
            bad("mask unmasked_weight is between 0 and 1");
    }
    out.sample_baseline = field<bool>(p, "sample_baseline", true);
    out.sample_every_epochs = field<int>(p, "sample_every_epochs", 0);
    if (const auto samples = p.find("samples"); samples != p.end() && samples->is_array()) {
        for (const auto& entry : *samples) {
            if (!entry.is_object()) bad("samples must be objects");
            TrainSample sample;
            sample.prompt = field<std::string>(entry, "prompt", "");
            sample.negative = field<std::string>(entry, "negative", "");
            sample.width = field<int>(entry, "width", out.resolution);
            sample.height = field<int>(entry, "height", out.resolution);
            sample.steps = field<int>(entry, "steps", sample.steps);
            sample.cfg = field<double>(entry, "cfg", sample.cfg);
            sample.seed = field<std::uint64_t>(entry, "seed", out.seed);
            const int grid = out.family == ModelFamily::SDXL ? 64 : 16;
            if (sample.width < 256 || sample.height < 256 || sample.width > 2048 || sample.height > 2048
                || sample.width % grid || sample.height % grid)
                bad("sample dimensions must be 256..2048 on the model's pixel grid");
            if (sample.steps < 1 || sample.steps > 100) bad("sample steps out of range");
            if (sample.cfg < 1.0 || sample.cfg > 30.0) bad("sample cfg out of range");
            out.samples.push_back(std::move(sample));
        }
    }
    if (out.samples.size() > 16) bad("at most 16 sample prompts");
    if (out.sample_every_epochs < 0) bad("sample_every_epochs out of range");
    if (out.epochs < 1 || out.epochs > 10000) bad("epochs out of range");
    if (out.max_steps < 0 || out.max_steps > 10000000) bad("max_steps out of range");
    if (out.prior_weight < 0.0 || out.prior_weight > 100.0) bad("regularisation weight out of range");
    if (out.noise.offset < 0.0 || out.noise.offset > 1.0) bad("noise offset out of range");
    if (out.noise.multires_iterations < 0 || out.noise.multires_iterations > 16)
        bad("multires_iterations out of range");
    if (!(out.noise.multires_discount > 0.0) || out.noise.multires_discount > 1.0)
        bad("multires_discount out of range");
    if (out.repeats < 1 || out.repeats > 1000) bad("repeats out of range");
    if (out.batch < 1 || out.batch > 64) bad("batch out of range");
    if (out.resolution < 256 || out.resolution > 2048) bad("resolution out of range");
    if (out.bucket_min < 64 || out.bucket_max < out.bucket_min || out.bucket_max > 4096)
        bad("bucket range is invalid");
    if (out.adapter.rank < 1 || out.adapter.rank > 512) bad("adapter rank out of range");
    if (!(out.adapter.alpha > 0.0)) bad("adapter alpha must be positive");
    if (out.adapter.type != "lora" && out.adapter.type != "locon" &&
        out.adapter.type != "loha" && out.adapter.type != "lokr") bad("unknown adapter type");
    if (out.adapter.targets.empty()) bad("adapter targets are empty");
    for (const auto& target : out.adapter.targets) {
        if (target != "attn" && target != "ff" && target != "proj" && target != "conv" && target != "te"
            && target != "llm")
            bad("unknown adapter target '" + target + "'");
        if (target == "llm" && out.family != ModelFamily::Anima)
            bad("the llm adapter target exists only for Anima");
        if (target == "te" && out.family != ModelFamily::SDXL && out.family != ModelFamily::Anima)
            bad("the te adapter target exists only for SDXL and Anima");
        if (target == "conv" && out.family != ModelFamily::SDXL)
            bad("the conv adapter target exists only for SDXL");
        if (target == "conv" && out.adapter.type != "lora" && out.adapter.type != "locon")
            bad("the conv adapter target needs the lora or locon adapter type");
    }
    if (out.adapter.conv_rank < 0 || out.adapter.conv_rank > 512) bad("adapter conv_rank out of range");
    if (out.adapter.conv_alpha < 0.0) bad("adapter conv_alpha must not be negative");
    if (!(out.adapter.loraplus_ratio > 0.0) || out.adapter.loraplus_ratio > 256.0)
        bad("adapter loraplus_ratio out of range (above 0, at most 256)");
    if (out.adapter.loraplus_ratio != 1.0 && out.adapter.type != "lora" && out.adapter.type != "locon")
        bad("loraplus_ratio needs the lora or locon adapter type");
    if (out.adapter.rank_dropout < 0.0 || out.adapter.rank_dropout > 0.9 || out.adapter.module_dropout < 0.0
        || out.adapter.module_dropout > 0.9)
        bad("adapter rank_dropout and module_dropout out of range (0 to 0.9)");
    if ((out.adapter.rank_dropout > 0.0 || out.adapter.module_dropout > 0.0) && out.adapter.type != "lora"
        && out.adapter.type != "locon")
        bad("rank_dropout and module_dropout need the lora or locon adapter type");
    // (DoRA rescales the layer by its magnitude over the adapted weight's
    // norm: with an adapter or some of its ranks left out the layer would
    // still not be the base layer, and the magnitude would train against a
    // norm that changes with every draw.)
    if ((out.adapter.rank_dropout > 0.0 || out.adapter.module_dropout > 0.0) && out.adapter.dora)
        bad("rank_dropout and module_dropout are not trained with dora");
    if (!(out.optimizer.lr > 0.0) || out.optimizer.lr > 1.0) bad("learning rate out of range");
    if (out.optimizer.te_lr < 0.0 || out.optimizer.te_lr > 1.0) bad("text-encoder learning rate out of range");
    if (out.optimizer.llm_lr < 0.0 || out.optimizer.llm_lr > 1.0) bad("LLM-adapter learning rate out of range");
    if (out.optimizer.ema_decay < 0.0 || out.optimizer.ema_decay >= 1.0) bad("ema must be a decay in [0, 1)");
    if (out.optimizer.name != "adamw" && out.optimizer.name != "adamw_schedulefree" &&
        out.optimizer.name != "prodigy" && out.optimizer.name != "prodigy_schedulefree" &&
        out.optimizer.name != "adopt" &&
        out.optimizer.name != "adafactor" && out.optimizer.name != "came")
        bad("unknown optimizer '" + out.optimizer.name + "'");
    if (!(out.optimizer.d0 > 0.0) || !(out.optimizer.d_coef > 0.0) || out.optimizer.growth_rate < 0.0)
        bad("prodigy parameters out of range");
    if (!(out.optimizer.beta1 > 0.0) || out.optimizer.beta1 >= 1.0 ||
        !(out.optimizer.beta2 > 0.0) || out.optimizer.beta2 >= 1.0 ||
        !(out.optimizer.beta3 > 0.0) || out.optimizer.beta3 >= 1.0) bad("optimizer betas out of range");
    if (!(out.optimizer.eps > 0.0) || !(out.optimizer.eps2 > 0.0)) bad("optimizer eps must be positive");
    if (!(out.optimizer.clip_threshold > 0.0)) bad("optimizer clip_threshold must be positive");
    if (!(out.optimizer.decay_rate < 0.0) || out.optimizer.decay_rate < -1.0)
        bad("adafactor decay_rate must be in [-1, 0)");
    if (out.optimizer.weight_decay < 0.0 || out.optimizer.max_grad_norm < 0.0)
        bad("optimizer weight_decay and max_grad_norm must not be negative");
    if (out.optimizer.schedule != "constant" && out.optimizer.schedule != "cosine" &&
        out.optimizer.schedule != "linear") bad("unknown learning-rate schedule");
    if (out.optimizer.restarts < 1 || out.optimizer.restarts > 1000) bad("schedule restarts out of range");
    {
        const bool anima = out.family == ModelFamily::Anima;
        const auto& sampler = out.noise.timestep;
        if (anima ? sampler != "sigmoid" && sampler != "uniform" && sampler != "shift" && sampler != "flux_shift"
                    && sampler != "logit_normal" && sampler != "mode"
                  : sampler != "uniform" && sampler != "logit_normal" && sampler != "cubic_high"
                    && sampler != "cubic_low")
            bad("unknown timestep sampler '" + sampler + "'");
        if (out.noise.min_timestep < 0 || out.noise.max_timestep > 1000
            || out.noise.min_timestep >= out.noise.max_timestep)
            bad("noise min_timestep / max_timestep out of range (0 <= min < max <= 1000)");
        if (anima && (out.noise.min_timestep != 0 || out.noise.max_timestep != 1000))
            bad("noise min_timestep / max_timestep are SDXL's");
        if (out.noise.input_perturbation < 0.0 || out.noise.input_perturbation > 1.0)
            bad("noise input_perturbation out of range (0 to 1)");
        if (anima && out.noise.input_perturbation > 0.0) bad("noise input_perturbation is SDXL's");
        if (out.noise.p2_gamma < 0.0 || out.noise.p2_gamma > 10.0) bad("noise p2_gamma out of range (0 to 10)");
        if (anima && out.noise.p2_gamma > 0.0) bad("noise p2_gamma is SDXL's");
        const auto& loss = out.noise.loss;
        if (loss != "l2" && loss != "l1" && loss != "huber" && loss != "smooth_l1")
            bad("unknown loss '" + loss + "' (l2, l1, huber, smooth_l1)");
        const auto& schedule = out.noise.huber_schedule;
        if (schedule != "constant" && schedule != (anima ? "exponential" : "snr"))
            bad("unknown Huber schedule '" + schedule + (anima ? "' (constant, exponential)" : "' (constant, snr)"));
        // (the floors keep a sample's threshold, held in fp32, above zero at
        // every noise level: at zero the Huber kinds have no gradient)
        if (out.noise.huber_c < 1e-6 || out.noise.huber_c > 1.0 || out.noise.huber_scale < 1e-6
            || out.noise.huber_scale > 100.0)
            bad("noise huber_c (1e-6 to 1) or huber_scale (1e-6 to 100) out of range");
        const auto& weighting = out.noise.weighting;
        if (weighting != "none" && (!anima || (weighting != "sigma_sqrt" && weighting != "cosmap")))
            bad("unknown loss weighting '" + weighting + "'");
        if (!(out.noise.sigmoid_scale > 0.0) || !(out.noise.shift > 0.0) || !(out.noise.logit_std > 0.0))
            bad("sigmoid_scale, shift and logit_std must be positive");
        if (!std::isfinite(out.noise.logit_mean) || out.noise.mode_scale < -2.0 || out.noise.mode_scale > 2.0)
            bad("logit_mean or mode_scale out of range");
        if (out.noise.v_pred_like_loss < 0.0 || out.noise.v_pred_like_loss > 100.0)
            bad("v_pred_like_loss out of range");
        if (anima && (out.noise.debiased || out.noise.v_pred_like_loss > 0.0 || out.noise.scale_v_pred_loss))
            bad("debiased, v_pred_like_loss and scale_v_pred_loss are SDXL options");
    }
    {
        const int grid = out.family == ModelFamily::SDXL ? 64 : 16;
        if (out.bucket_step < 0 || out.bucket_step > 1024 || out.bucket_step % grid)
            bad("bucket step must be a multiple of the model's pixel grid (" + std::to_string(grid) + ")");
    }
    // Options that would otherwise be dropped without a word.
    if (out.adapter.rslora && (out.adapter.type == "loha" || out.adapter.type == "lokr"))
        bad("rslora applies to LoRA adapters, not " + out.adapter.type);
    if (out.adapter.dora && std::find(out.adapter.targets.begin(), out.adapter.targets.end(), "conv")
            != out.adapter.targets.end())
        bad("dora is trained on linear layers only: leave the convolution layers out, or dora off");
    if (out.caption_mode != "tags" && out.caption_mode != "natural" && out.caption_mode != "both")
        bad("unknown caption mode '" + out.caption_mode + "'");
    if (out.caption_variants < 1 || out.caption_variants > 64) bad("caption variants out of range");
    if (out.caption_dropout < 0.0 || out.caption_dropout >= 1.0) bad("caption dropout out of range");
    if (out.tag_dropout < 0.0 || out.tag_dropout > 0.9) bad("caption tag_dropout out of range (0 to 0.9)");
    if (out.max_chunks < 1 || out.max_chunks > 8) bad("max_chunks out of range");
    if (out.segment_steps < 0) bad("segment_steps out of range");
    return out;
}

TrainDataset load_train_dataset(const std::filesystem::path& path, const TrainParams& params) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("training dataset is not present on this burrow");
    char magic[6];
    in.read(magic, sizeof magic);
    if (!in || std::string(magic, sizeof magic) != "FBDS1\n")
        throw std::runtime_error("invalid training dataset container");
    std::uint8_t length_bytes[8];
    in.read(reinterpret_cast<char*>(length_bytes), 8);
    std::uint64_t manifest_length = 0;
    for (int i = 7; i >= 0; --i) manifest_length = (manifest_length << 8) | length_bytes[i];
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(path, ec);
    if (!in || ec || manifest_length == 0 || manifest_length > (64ULL << 20) ||
        14 + manifest_length > file_size)
        throw std::runtime_error("invalid training dataset manifest length");
    std::string text(manifest_length, '\0');
    in.read(text.data(), static_cast<std::streamsize>(manifest_length));
    if (!in) throw std::runtime_error("truncated training dataset manifest");
    const auto manifest = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (manifest.is_discarded() || !manifest.is_object() || !manifest.contains("images") ||
        !manifest["images"].is_array())
        throw std::runtime_error("invalid training dataset manifest");

    TrainDataset dataset;
    dataset.path = path;
    dataset.blob_offset = 14 + manifest_length;
    const auto blob_size = file_size - dataset.blob_offset;
    std::vector<TrainImage> sources;
    for (const auto& entry : manifest["images"]) {
        auto image = manifest_image(entry);
        image.offset = field<std::uint64_t>(entry, "offset", 0);
        image.length = field<std::uint64_t>(entry, "length", 0);
        if (image.length == 0 || image.offset > blob_size || image.length > blob_size - image.offset)
            throw std::runtime_error("invalid training dataset: image bytes are out of range");
        image.source = static_cast<int>(sources.size());
        sources.push_back(std::move(image));
    }
    schedule_dataset(dataset, std::move(sources), params);
    return dataset;
}

std::filesystem::path train_picture_path(const std::string& sha256) {
    if (!is_sha256_digest(sha256))
        throw std::runtime_error("invalid picture sha256 (expected 64 lowercase hex characters)");
    return train_data_root() / "pictures" / sha256;
}

std::vector<std::string> missing_train_pictures(const std::vector<std::string>& hashes) {
    std::vector<std::string> missing;
    std::unordered_set<std::string> asked;
    for (const auto& sha256 : hashes) {
        const auto path = train_picture_path(sha256);
        if (!asked.insert(sha256).second) continue;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error)) missing.push_back(sha256);
    }
    return missing;
}

void store_train_picture(const std::string& sha256, const std::uint8_t* data, std::size_t size) {
    namespace fs = std::filesystem;
    const auto destination = train_picture_path(sha256);
    if (!size) throw std::runtime_error("a picture of no bytes");
    std::error_code error;
    if (fs::file_size(destination, error) == size && !error) return;
    fs::create_directories(destination.parent_path());
    // Under a name of this call's own until it is whole and is what its name
    // says: two sessions may send the same picture at once, and each renames
    // its own equal file into place.
    static std::atomic<std::uint64_t> sequence{0};
    const auto partial = destination.parent_path()
        / ("." + sha256 + "." + std::to_string(::getpid()) + "." + std::to_string(sequence.fetch_add(1))
           + ".partial");
    try {
        {
            std::ofstream out(partial, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
            out.flush();
            if (!out) throw std::runtime_error("cannot write a picture to the training data directory");
        }
        if (sha256_file(partial) != sha256)
            throw std::runtime_error("the picture's bytes are not the ones its sha256 names");
        fs::rename(partial, destination);
    } catch (...) {
        fs::remove(partial, error);
        throw;
    }
}

TrainDataset train_dataset_from_pictures(const nlohmann::json& images, const TrainParams& params) {
    if (!images.is_array()) throw std::runtime_error("invalid training request: dataset.images is a list");
    TrainDataset dataset;
    std::vector<TrainImage> sources;
    std::size_t absent = 0;
    const auto now = std::filesystem::file_time_type::clock::now();
    for (const auto& entry : images) {
        if (!entry.is_object()) throw std::runtime_error("invalid training request: dataset.images holds objects");
        auto image = manifest_image(entry);
        image.sha256 = field<std::string>(entry, "sha256", "");
        const auto path = train_picture_path(image.sha256);
        std::error_code error;
        const auto size = std::filesystem::file_size(path, error);
        if (error) {
            ++absent;
            continue;
        }
        if (!size) throw std::runtime_error("invalid training dataset: a picture of no bytes");
        image.offset = 0;
        image.length = size;
        // (in use from now: the retention sweep goes by this)
        std::filesystem::last_write_time(path, now, error);
        image.source = static_cast<int>(sources.size());
        sources.push_back(std::move(image));
    }
    if (absent)
        throw TrainPicturesMissing(std::to_string(absent) + " of the dataset's " + std::to_string(images.size())
            + " pictures are not on this burrow");
    schedule_dataset(dataset, std::move(sources), params);
    return dataset;
}

namespace {

// One image of a manifest, without where its bytes are.
TrainImage manifest_image(const nlohmann::json& entry) {
    TrainImage image;
    image.width = field<int>(entry, "width", 0);
    image.height = field<int>(entry, "height", 0);
    image.repeats = field<int>(entry, "repeats", 0);
    image.regularisation = field<bool>(entry, "regularisation", false);
    if (const auto captions = entry.find("captions"); captions != entry.end() && captions->is_array())
        image.captions = captions->get<std::vector<std::string>>();
    else if (const auto caption = entry.find("caption"); caption != entry.end() && caption->is_string())
        image.captions.push_back(caption->get<std::string>());
    if (image.captions.empty()) image.captions.emplace_back();
    if (const auto natural = entry.find("natural"); natural != entry.end() && natural->is_array())
        image.natural = natural->get<std::vector<std::string>>();
    else if (natural != entry.end() && natural->is_string())
        image.natural.push_back(natural->get<std::string>());
    image.timestep_offset = field<double>(entry, "timestep_offset", 0.0);
    if (!std::isfinite(image.timestep_offset) || std::abs(image.timestep_offset) > 16.0)
        throw std::runtime_error("invalid training dataset: timestep_offset is out of range");
    if (image.width < 64 || image.height < 64 || image.width > 16384 || image.height > 16384)
        throw std::runtime_error("invalid training dataset: image dimensions are out of range");
    if (image.repeats < 0 || image.repeats > 1000)
        throw std::runtime_error("invalid training dataset: image repeats are out of range");
    return image;
}

// The rest of a dataset from its images in manifest order: the held-out
// ones, an entry per resolution, the buckets and the whole run's steps.
void schedule_dataset(TrainDataset& dataset, std::vector<TrainImage> sources, const TrainParams& params) {
    // An image is in the dataset once for each resolution it is trained at:
    // every entry is an image of its own from here on (its own bucket, latent
    // and caption variants), one after the other so that the preparation
    // decodes the file once for all of them.
    // (a request built in code, not parsed, names its one resolution only)
    const auto resolutions = params.resolutions.empty() ? std::vector<int>{params.resolution} : params.resolutions;
    if (sources.empty()) throw std::runtime_error("invalid training dataset: no images");
    if (static_cast<int>(sources.size()) > training_tuning().max_images)
        throw std::runtime_error("invalid training dataset: more than "
            + std::to_string(training_tuning().max_images) + " images");
    // THE HELD-OUT IMAGES: validation_images of the training images, drawn by
    // the seed. They are measured at the request's own resolution only, so
    // each is one entry whatever the resolutions trained at.
    if (params.validation_images > 0) {
        std::vector<std::size_t> candidates;
        for (std::size_t index = 0; index < sources.size(); ++index)
            if (!sources[index].regularisation) candidates.push_back(index);
        if (candidates.size() <= static_cast<std::size_t>(params.validation_images))
            throw std::runtime_error("invalid training request: validation.images ("
                + std::to_string(params.validation_images) + ") leaves no image to train on (the dataset has "
                + std::to_string(candidates.size()) + ")");
        std::mt19937_64 rng(mix(params.seed ^ 0x7a11da7e5e7ULL));
        std::shuffle(candidates.begin(), candidates.end(), rng);
        for (int held = 0; held < params.validation_images; ++held)
            sources[candidates[static_cast<std::size_t>(held)]].validation = true;
    }
    for (auto& image : sources) {
        if (image.validation) {
            image.resolution = params.resolution;
            dataset.validation.push_back(static_cast<int>(dataset.images.size()));
            dataset.images.push_back(image);
            continue;
        }
        for (const int resolution : resolutions) {
            image.resolution = resolution;
            dataset.images.push_back(image);
        }
    }

    // SDXL's UNet halves the latent three times, so pixels are on a 64 grid;
    // Anima patches a /8 latent by 2, so pixels are on a 16 grid.
    const int grid = params.family == ModelFamily::SDXL ? 64 : 16;
    std::map<int, std::vector<std::pair<int, int>>> shapes_at;
    for (const int resolution : resolutions) shapes_at[resolution] = bucket_shapes(params, grid, resolution);
    std::map<std::pair<int, int>, int> bucket_index;
    for (std::size_t index = 0; index < dataset.images.size(); ++index) {
        auto& image = dataset.images[index];
        const auto& shapes = shapes_at.at(image.resolution);
        const double aspect = std::log(static_cast<double>(image.width) / image.height);
        std::pair<int, int> best = shapes.front();
        double best_error = std::numeric_limits<double>::infinity();
        for (const auto& shape : shapes) {
            const double error = std::abs(std::log(static_cast<double>(shape.first) / shape.second) - aspect);
            if (error < best_error) { best_error = error; best = shape; }
        }
        // Resize to cover the bucket, then centre-crop the overhang.
        const double scale = std::max(static_cast<double>(best.first) / image.width,
                                      static_cast<double>(best.second) / image.height);
        image.resized_width = std::max(best.first, static_cast<int>(std::lround(image.width * scale)));
        image.resized_height = std::max(best.second, static_cast<int>(std::lround(image.height * scale)));
        image.crop_left = (image.resized_width - best.first) / 2;
        image.crop_top = (image.resized_height - best.second) / 2;
        auto [slot, inserted] = bucket_index.try_emplace(best, static_cast<int>(dataset.buckets.size()));
        if (inserted) dataset.buckets.push_back({best.first, best.second, {}});
        image.bucket = slot->second;
        dataset.buckets[static_cast<std::size_t>(slot->second)].images.push_back(static_cast<int>(index));
    }

    // How often each image is used per epoch. Training images: their repeats.
    // Regularisation images: together as many uses as the training images
    // have, each first at its own repeats and then one more at a time in
    // manifest order, as the reference trainers balance them.
    std::vector<int> uses(dataset.images.size(), 0);
    std::int64_t training_uses = 0;
    for (std::size_t index = 0; index < dataset.images.size(); ++index) {
        const auto& image = dataset.images[index];
        if (image.regularisation || image.validation) continue;
        uses[index] = image.repeats > 0 ? image.repeats : params.repeats;
        training_uses += uses[index];
    }
    if (training_uses == 0)
        throw std::runtime_error("invalid training dataset: every image is a regularisation image");
    if (params.prior_weight > 0.0) {
        std::vector<std::size_t> regular;
        for (std::size_t index = 0; index < dataset.images.size(); ++index)
            if (dataset.images[index].regularisation) regular.push_back(index);
        // (An image trained at several resolutions is topped up at all of
        // them or none: the round stops between images, not between one
        // image's entries.)
        std::int64_t assigned = 0;
        for (bool first = true; !regular.empty() && assigned < training_uses; first = false) {
            for (std::size_t at = 0; at < regular.size(); ++at) {
                const auto index = regular[at];
                const auto& image = dataset.images[index];
                const int step = first ? (image.repeats > 0 ? image.repeats : params.repeats) : 1;
                uses[index] += step;
                assigned += step;
                const bool image_done = at + 1 == regular.size()
                    || dataset.images[regular[at + 1]].source != image.source;
                if (assigned >= training_uses && image_done) break;
            }
        }
    }

    // The whole run's steps, fixed by the seed: which images, which caption
    // variant, which flips and which noise seed every optimizer step uses.
    std::uint64_t step_number = 0;
    const auto wanted = static_cast<std::size_t>(std::max(0, params.max_steps));
    for (int epoch = 0; wanted ? dataset.steps.size() < wanted : epoch < params.epochs; ++epoch) {
        std::vector<TrainStep> epoch_steps;
        for (std::size_t b = 0; b < dataset.buckets.size(); ++b) {
            std::vector<int> order;
            for (const int image : dataset.buckets[b].images)
                order.insert(order.end(), static_cast<std::size_t>(uses[static_cast<std::size_t>(image)]), image);
            std::mt19937_64 rng(mix(params.seed ^ mix(static_cast<std::uint64_t>(epoch) * 1000003ULL + b)));
            std::shuffle(order.begin(), order.end(), rng);
            for (std::size_t begin = 0; begin < order.size(); begin += static_cast<std::size_t>(params.batch)) {
                TrainStep step;
                step.epoch = epoch;
                step.bucket = static_cast<int>(b);
                const auto end = std::min(order.size(), begin + static_cast<std::size_t>(params.batch));
                step.images.assign(order.begin() + static_cast<std::ptrdiff_t>(begin),
                                   order.begin() + static_cast<std::ptrdiff_t>(end));
                epoch_steps.push_back(std::move(step));
            }
        }
        std::mt19937_64 rng(mix(params.seed ^ mix(0x5eedULL + static_cast<std::uint64_t>(epoch))));
        std::shuffle(epoch_steps.begin(), epoch_steps.end(), rng);
        if (epoch == 0) dataset.steps_per_epoch = static_cast<int>(epoch_steps.size());
        for (auto& step : epoch_steps) {
            step.seed = mix(params.seed ^ mix(0xa11ceULL + step_number));
            std::mt19937_64 choice(step.seed);
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            for (std::size_t i = 0; i < step.images.size(); ++i) {
                const bool dropped = unit(choice) < params.caption_dropout;
                const int variant = static_cast<int>(choice() % static_cast<std::uint64_t>(params.caption_variants));
                step.variants.push_back(dropped ? -1 : variant);
                step.flipped.push_back(params.flip && (choice() & 1U) ? 1 : 0);
            }
            dataset.steps.push_back(std::move(step));
            ++step_number;
        }
    }
    if (wanted && dataset.steps.size() > wanted) dataset.steps.resize(wanted);
}

}  // namespace

// Which section of an Anima caption a tag belongs in (see
// train_caption_variants): 0 quality, meta, year and safety tags; 1 the
// subject count; 2 everything after (the general tags). The lists are the
// model card's: its quality and score tags, its safety tags, its year and
// period tags, Danbooru's resolution meta tags.
int caption_section(const std::string& tag) {
    static const std::unordered_set<std::string> leading{
        "masterpiece", "best quality", "good quality", "normal quality", "low quality", "worst quality",
        "safe", "sensitive", "nsfw", "explicit", "questionable", "general",
        "newest", "recent", "mid", "early", "old",
        "highres", "absurdres", "lowres", "incredibly absurdres"};
    if (leading.count(tag)) return 0;
    if (tag.rfind("score_", 0) == 0) return 0;
    if (tag.rfind("year ", 0) == 0) return 0;
    // 1girl, 2boys, 6+girls, 1other, ...
    std::size_t digits = 0;
    while (digits < tag.size() && std::isdigit(static_cast<unsigned char>(tag[digits]))) ++digits;
    if (digits) {
        auto rest = tag.substr(digits);
        if (!rest.empty() && rest.front() == '+') rest.erase(0, 1);
        if (!rest.empty() && rest.back() == 's') rest.pop_back();
        if (rest == "girl" || rest == "boy" || rest == "other") return 1;
    }
    return 2;
}

// The caption text of every cached variant of one image. Variant 0 is the
// caption as supplied (with at least eight variants; in Anima's section order
// when the request asks for that); later variants shuffle the tags after the
// trigger and the kept leading tags, cycling through the image's alternative
// captions.
std::vector<std::string> train_caption_variants(const TrainParams& params, const TrainImage& image,
                                                std::uint64_t image_index) {
    // The captions the variants cycle through, and whether each is a tag
    // list: a sentence is never split at its commas. An image without
    // natural captions trains on its tags in every mode.
    std::vector<std::pair<const std::string*, bool>> bases;
    const bool sentences = params.caption_mode != "tags" && !image.natural.empty();
    const bool tagged = image.captions.size() > 1 || !image.captions.front().empty();
    if (sentences && (params.caption_mode == "natural" || !tagged)) {
        for (const auto& caption : image.natural) bases.emplace_back(&caption, false);
    } else if (sentences) {
        for (std::size_t i = 0; i < std::max(image.captions.size(), image.natural.size()); ++i) {
            bases.emplace_back(&image.captions[i % image.captions.size()], true);
            bases.emplace_back(&image.natural[i % image.natural.size()], false);
        }
    } else {
        for (const auto& caption : image.captions) bases.emplace_back(&caption, true);
    }
    std::vector<std::string> variants;
    for (int variant = 0; variant < params.caption_variants; ++variant) {
        const auto& [caption, is_tags] = bases[static_cast<std::size_t>(variant) % bases.size()];
        const auto& base = *caption;
        auto tags = is_tags ? split_tags(base) : std::vector<std::string>{};
        const bool tag_caption = tags.size() > 1;
        // The caption as supplied is one of the variants only where there are
        // enough of them that it is a small share: with few, every variant
        // is shuffled and thinned, or a quarter of all draws would be the
        // one full caption (and a single variant would switch both off).
        const bool later = variant >= static_cast<int>(bases.size()) || params.caption_variants < 8;
        // (A held-out image is measured with its caption as supplied, in
        // every variant: neither shuffled nor thinned.)
        if (tag_caption && later && !image.validation && (params.shuffle_tags || params.tag_dropout > 0.0)) {
            const auto keep = std::min<std::size_t>(tags.size(),
                static_cast<std::size_t>(std::max(0, params.keep_tokens)));
            std::mt19937_64 rng(mix(params.seed ^ mix(image_index * 131ULL + static_cast<std::uint64_t>(variant))));
            if (params.shuffle_tags)
                std::shuffle(tags.begin() + static_cast<std::ptrdiff_t>(keep), tags.end(), rng);
            // TAG DROPOUT. A model trained only on full tag lists answers
            // only to prompts that look like one: a 20-tag dataset trained a
            // character that "trigger, solo, sitting, park bench, ..." drew
            // exactly and "trigger, sitting on a park bench" did not draw at
            // all. So the variants differ in length as prompts do: each
            // draws its own rate from the widest range centred on the
            // setting (none to twice it for a setting up to a half, so the
            // setting is the mean) and drops each tag after the kept ones at
            // that rate. One variant keeps nearly everything, another little
            // more than the trigger. A caption is never emptied (that is
            // caption dropout's to do, and is counted there), and a
            // regularisation image's caption is not thinned: it says what
            // the class is.
            if (params.tag_dropout > 0.0 && !image.regularisation) {
                std::uniform_real_distribution<double> unit(0.0, 1.0);
                const double half = std::min(params.tag_dropout, 1.0 - params.tag_dropout);
                const double rate = params.tag_dropout - half + 2.0 * half * unit(rng);
                std::vector<std::string> kept(tags.begin(), tags.begin() + static_cast<std::ptrdiff_t>(keep));
                for (std::size_t i = keep; i < tags.size(); ++i)
                    if (unit(rng) >= rate) kept.push_back(tags[i]);
                if (kept.empty()) kept.push_back(tags.front());
                tags = std::move(kept);
            }
        }
        // THE ORDER THE MODEL WAS TRAINED ON. Anima's captions were written
        // "[quality/meta/year/safety tags] [1girl/1boy/1other etc]
        // [character] [series] [artist] [general tags]", in any order only
        // WITHIN a section (its model card). A shuffle of the whole list put
        // "1boy" and "masterpiece" anywhere and the trigger in front of all
        // of it, which is no caption that model has seen. So the leading
        // sections are moved back to the front in the order they came (after
        // the shuffle and the dropout, which then act within the general
        // tags as far as order goes), and the trigger takes the place of the
        // character, series and artist: after the subject count. Every
        // variant, the one "as supplied" included (its tags are as supplied;
        // the order is the model's). keep_tokens then holds within the
        // general tags. A regularisation image's caption is left alone.
        const bool sectioned = params.caption_sections && is_tags && !image.regularisation;
        std::size_t lead = 0;
        if (sectioned) {
            const auto first_general = std::stable_partition(tags.begin(), tags.end(),
                [](const std::string& tag) { return caption_section(tag) < 2; });
            std::stable_sort(tags.begin(), first_general, [](const std::string& a, const std::string& b) {
                return caption_section(a) < caption_section(b);
            });
            lead = static_cast<std::size_t>(first_general - tags.begin());
        }
        // A regularisation image teaches what the class looks like without
        // the trigger: its caption stays as supplied.
        const bool triggered = !params.trigger.empty() && !image.regularisation;
        std::string text;
        if (sectioned) {
            if (triggered) tags.insert(tags.begin() + static_cast<std::ptrdiff_t>(lead), params.trigger);
            text = join_tags(tags);
        } else {
            text = tag_caption ? join_tags(tags) : base;
            if (triggered) text = text.empty() ? params.trigger : params.trigger + ", " + text;
        }
        variants.push_back(std::move(text));
    }
    return variants;
}

}  // namespace foxburrow
