#include "foxburrow/train_state.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/train_autograd.hpp"
#include "foxburrow/weights.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace foxburrow::train {

namespace {

bool wants(const TrainParams& params, const char* target) {
    return std::find(params.adapter.targets.begin(), params.adapter.targets.end(), target)
        != params.adapter.targets.end();
}

bool contains(const std::string& text, const char* needle) {
    return text.find(needle) != std::string::npos;
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
        text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Which Linear modules of a denoiser the requested target groups name.
bool linear_targeted(const TrainParams& params, const std::string& path) {
    if (params.family == ModelFamily::SDXL) {
        const bool block = contains(path, "transformer_blocks.");
        if (block && (contains(path, ".attn1.") || contains(path, ".attn2."))) return wants(params, "attn");
        if (block && contains(path, ".ff.")) return wants(params, "ff");
        if (ends_with(path, ".proj_in") || ends_with(path, ".proj_out")) return wants(params, "proj");
        return false;
    }
    if (params.family == ModelFamily::Anima) {
        if (path.rfind("blocks.", 0) != 0) return false;   // the DiT blocks; not the LLM adapter
        if (contains(path, ".self_attn.") || contains(path, ".cross_attn.")) return wants(params, "attn");
        if (contains(path, ".mlp.")) return wants(params, "ff");
        if (contains(path, ".adaln_modulation_")) return wants(params, "proj");
        return false;
    }
    return false;
}

// Which Conv2d modules of a denoiser the conv target names: the residual
// blocks' convolutions and shortcuts and the resamplers. The model's first
// and last convolutions are never adapted.
bool conv_targeted(const TrainParams& params, const std::string& path) {
    if (params.family != ModelFamily::SDXL || !wants(params, "conv")) return false;
    return contains(path, ".in_layers.") || contains(path, ".out_layers.")
        || ends_with(path, ".skip_connection") || ends_with(path, ".op") || ends_with(path, ".conv");
}

std::string file_stem(const std::string& path) {
    std::string stem = "lora_unet_" + path;
    std::replace(stem.begin(), stem.end(), '.', '_');
    return stem;
}

std::int64_t elements(const std::vector<std::int64_t>& shape) {
    std::int64_t count = 1;
    for (const auto extent : shape) count *= extent;
    return count;
}

// LoKr factorisation of a dimension: the largest divisor not above `factor`
// (or, for factor <= 0, not above sqrt(dimension)) and its cofactor.
std::pair<std::int64_t, std::int64_t> lokr_split(std::int64_t dimension, int factor) {
    std::int64_t limit = factor > 0 ? factor
        : static_cast<std::int64_t>(std::sqrt(static_cast<double>(dimension)));
    limit = std::max<std::int64_t>(1, std::min(limit, dimension));
    for (std::int64_t divisor = limit; divisor >= 1; --divisor)
        if (dimension % divisor == 0) return {divisor, dimension / divisor};
    return {1, dimension};
}

}  // namespace

void layout_adapters(torch::nn::Module& denoiser, const TrainParams& params, TrainState& state) {
    state.slots.clear();
    state.adapters.clear();
    state.numel = 0;
    const auto rank = static_cast<std::int64_t>(params.adapter.rank);
    const auto add_slot = [&](TrainAdapterEntry& entry, const char* role, const std::string& suffix,
                              std::vector<std::int64_t> shape, bool decay) {
        TrainSlot slot;
        slot.key = entry.stem + suffix;
        slot.shape = std::move(shape);
        slot.offset = state.numel;
        slot.decay = decay;
        state.numel += elements(slot.shape);
        entry.slots.emplace(role, state.slots.size());
        state.slots.push_back(std::move(slot));
    };
    for (const auto& item : denoiser.named_modules()) {
        if (auto* conv = dynamic_cast<nn::Conv2dImpl*>(item.value().get())) {
            if (!conv_targeted(params, item.key()) || conv->groups_ != 1) continue;
            const auto in = conv->in_channels_, out = conv->out_channels_;
            const auto conv_rank = static_cast<std::int64_t>(
                params.adapter.conv_rank > 0 ? params.adapter.conv_rank : params.adapter.rank);
            const double conv_alpha = params.adapter.conv_alpha > 0.0 ? params.adapter.conv_alpha
                : params.adapter.conv_rank > 0 ? static_cast<double>(params.adapter.conv_rank)
                : params.adapter.alpha;
            TrainAdapterEntry entry;
            entry.module = item.key();
            entry.stem = file_stem(item.key());
            entry.in = in;
            entry.out = out;
            entry.kernel = conv->kernel_size_;
            entry.stride = conv->stride_;
            entry.padding = conv->padding_;
            entry.dilation = conv->dilation_;
            const auto r = std::min({conv_rank, in, out});
            entry.kind = Adapter::Kind::LoCon;
            entry.scale = params.adapter.rslora ? conv_alpha / std::sqrt(static_cast<double>(r))
                                                : conv_alpha / static_cast<double>(r);
            entry.alpha = entry.scale * static_cast<double>(r);
            add_slot(entry, "down", ".lora_down.weight", {r, in, entry.kernel, entry.kernel}, true);
            add_slot(entry, "up", ".lora_up.weight", {out, r, 1, 1}, true);
            state.adapters.push_back(std::move(entry));
            continue;
        }
        auto* linear = dynamic_cast<nn::LinearImpl*>(item.value().get());
        if (!linear || !linear_targeted(params, item.key())) continue;
        const auto in = linear->in_features_, out = linear->out_features_;
        TrainAdapterEntry entry;
        entry.module = item.key();
        entry.stem = file_stem(item.key());
        entry.in = in;
        entry.out = out;
        entry.alpha = params.adapter.alpha;
        if (params.adapter.type == "lora" || params.adapter.type == "locon") {
            const auto r = std::min({rank, in, out});
            entry.kind = Adapter::Kind::Lora;
            entry.scale = params.adapter.rslora ? params.adapter.alpha / std::sqrt(static_cast<double>(r))
                                                : params.adapter.alpha / static_cast<double>(r);
            // A loader applies alpha / rank; the file's alpha carries the
            // rank-stabilised scale in that convention.
            entry.alpha = entry.scale * static_cast<double>(r);
            add_slot(entry, "down", ".lora_down.weight", {r, in}, true);
            add_slot(entry, "up", ".lora_up.weight", {out, r}, true);
        } else if (params.adapter.type == "loha") {
            const auto r = std::min({rank, in, out});
            entry.kind = Adapter::Kind::LoHa;
            entry.scale = params.adapter.alpha / static_cast<double>(r);
            add_slot(entry, "w1a", ".hada_w1_a", {out, r}, true);
            add_slot(entry, "w1b", ".hada_w1_b", {r, in}, true);
            add_slot(entry, "w2a", ".hada_w2_a", {out, r}, true);
            add_slot(entry, "w2b", ".hada_w2_b", {r, in}, true);
        } else {
            const auto [out_small, out_large] = lokr_split(out, params.adapter.lokr_factor);
            const auto [in_small, in_large] = lokr_split(in, params.adapter.lokr_factor);
            entry.kind = Adapter::Kind::LoKr;
            add_slot(entry, "w1", ".lokr_w1", {out_small, in_small}, true);
            if (rank < std::min(out_large, in_large) / 2) {
                entry.scale = params.adapter.alpha / static_cast<double>(rank);
                add_slot(entry, "w2a", ".lokr_w2_a", {out_large, rank}, true);
                add_slot(entry, "w2b", ".lokr_w2_b", {rank, in_large}, true);
            } else {
                entry.scale = 1.0;   // a full second factor carries no rank scaling
                add_slot(entry, "w2", ".lokr_w2", {out_large, in_large}, true);
            }
        }
        if (params.adapter.dora)
            add_slot(entry, "magnitude", ".dora_scale", {out, 1}, false);
        state.adapters.push_back(std::move(entry));
    }
    if (state.adapters.empty())
        throw std::runtime_error("invalid training request: adapter targets match no layer of this model");
}

void initialise_state(TrainState& state, const TrainOptimizerSpec& spec, std::uint64_t seed) {
    if (state.numel <= 0) throw std::logic_error("training state has no layout");
    state.params = torch::zeros({state.numel}, torch::kFloat32);
    state.m = torch::zeros({state.numel}, torch::kFloat32);
    state.v = torch::zeros({state.numel}, torch::kFloat32);
    auto generator = at::make_generator<at::CPUGeneratorImpl>(seed);
    const auto slice = [&](std::size_t slot) {
        const auto& s = state.slots[slot];
        return state.params.narrow(0, s.offset, elements(s.shape)).view(s.shape);
    };
    // Kaiming-uniform with a = sqrt(5), i.e. U(-1/sqrt(fan_in), 1/sqrt(fan_in)),
    // for the factor that reads the input; zero for the factor that writes the
    // output, so the adapter starts as an exact no-op.
    const auto kaiming = [&](std::size_t slot) {
        auto target = slice(slot);
        // fan_in: the input features, times the kernel taps for a convolution.
        const double fan_in = static_cast<double>(target.numel()) / static_cast<double>(target.size(0));
        const double bound = 1.0 / std::sqrt(fan_in);
        target.uniform_(-bound, bound, generator);
    };
    for (const auto& entry : state.adapters) {
        const auto at = [&](const char* role) { return entry.slots.at(role); };
        switch (entry.kind) {
            case Adapter::Kind::Lora:
            case Adapter::Kind::LoCon:
                kaiming(at("down"));
                break;
            case Adapter::Kind::LoHa:
                // LyCORIS initialisation; (w1a w1b) * (w2a w2b) is zero while w2a is zero.
                slice(at("w1a")).normal_(0.0, 0.1, generator);
                slice(at("w1b")).normal_(0.0, 1.0, generator);
                slice(at("w2b")).normal_(0.0, 1.0, generator);
                break;
            case Adapter::Kind::LoKr:
                // LyCORIS initialisation: w1 and w2_a Kaiming, w2_b (or a full w2) zero.
                kaiming(at("w1"));
                if (entry.slots.count("w2a")) kaiming(at("w2a"));
                break;
            case Adapter::Kind::Full:
                break;
        }
    }
    initialise_optimizer_state(state, spec);
    state.step = 0;
    state.initialised = true;
}

void initialise_optimizer_state(TrainState& state, const TrainOptimizerSpec& spec) {
    // The optimizer's own start. Schedule-free: z starts at the parameters and
    // the weight sum and largest rate at zero. Prodigy: s at zero, p0 the
    // starting point, and d, d_max at d0 with a zero numerator.
    state.m = torch::zeros({state.numel}, torch::kFloat32);
    state.v = torch::zeros({state.numel}, torch::kFloat32);
    state.aux.clear();
    state.scalars.clear();
    if (spec.name == "adamw_schedulefree") {
        state.m = state.params.clone();
        state.scalars = {0.0, 0.0};
    } else if (spec.name == "prodigy") {
        state.aux = {torch::zeros({state.numel}, torch::kFloat32), state.params.clone()};
        state.scalars = {spec.d0, spec.d0, 0.0};
    }
}

OptimizerLayout optimizer_layout(const TrainOptimizerSpec& spec) {
    if (spec.name == "adamw_schedulefree") return {0, 2};
    if (spec.name == "prodigy") return {2, 3};
    return {0, 0};
}

at::Tensor inference_params(const TrainOptimizerSpec& spec, const TrainState& state) {
    // Schedule-free trains at y and is evaluated at x = y + (z - y)(1 - 1/beta1).
    if (spec.name == "adamw_schedulefree")
        return state.params + (state.m - state.params) * (1.0 - 1.0 / spec.beta1);
    return state.params;
}

DeviceState make_device_state(const TrainState& state, const torch::Device& device) {
    if (!state.initialised) throw std::logic_error("training state was not initialised");
    DeviceState result;
    at::AutoGradMode no_grad(false);
    const auto options = at::TensorOptions().device(device).dtype(at::kFloat);
    result.params = transfer_prepared_tensor(state.params, device);
    result.m = transfer_prepared_tensor(state.m, device);
    result.v = transfer_prepared_tensor(state.v, device);
    for (const auto& aux : state.aux) result.aux.push_back(transfer_prepared_tensor(aux, device));
    if (!state.scalars.empty())
        result.scalars = transfer_prepared_tensor(
            torch::tensor(state.scalars, torch::kFloat64), device);
    result.grads = at::zeros({state.numel}, options);
    result.hyper = at::zeros({5}, options.dtype(at::kDouble));
    auto decay = at::zeros({state.numel}, at::kFloat);
    for (const auto& slot : state.slots)
        if (slot.decay) decay.narrow(0, slot.offset, elements(slot.shape)).fill_(1.0);
    result.decay = transfer_prepared_tensor(decay, device);
    result.params.set_requires_grad(true);
    result.params.mutable_grad() = result.grads;
    return result;
}

DeviceState make_meta_state(const TrainState& state, const TrainOptimizerSpec& spec) {
    DeviceState result;
    at::AutoGradMode no_grad(false);
    const auto options = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
    result.params = at::empty({state.numel}, options);
    result.m = at::empty({state.numel}, options);
    result.v = at::empty({state.numel}, options);
    const auto extra = optimizer_layout(spec);
    for (int index = 0; index < extra.aux; ++index)
        result.aux.push_back(at::empty({state.numel}, options));
    if (extra.scalars) result.scalars = at::empty({extra.scalars}, options.dtype(at::kDouble));
    result.hyper = at::empty({5}, options.dtype(at::kDouble));
    result.grads = at::empty({state.numel}, options);
    result.decay = at::empty({state.numel}, options);
    result.params.set_requires_grad(true);
    result.params.mutable_grad() = result.grads;
    return result;
}

void commit_device_state(TrainState& state, const DeviceState& device) {
    at::AutoGradMode no_grad(false);
    const torch::Device host(torch::kCPU);
    state.params = transfer_prepared_tensor(device.params.detach(), host);
    state.m = transfer_prepared_tensor(device.m, host);
    state.v = transfer_prepared_tensor(device.v, host);
    state.aux.clear();
    for (const auto& aux : device.aux) state.aux.push_back(transfer_prepared_tensor(aux, host));
    state.scalars.clear();
    if (device.scalars.defined()) {
        const auto scalars = transfer_prepared_tensor(device.scalars, host);
        for (std::int64_t index = 0; index < scalars.numel(); ++index)
            state.scalars.push_back(scalars[index].item<double>());
    }
}

std::unordered_map<std::string, const void*> adapter_modules(torch::nn::Module& denoiser,
                                                              const TrainState& state) {
    std::unordered_map<std::string, const void*> wanted;
    for (const auto& entry : state.adapters) wanted.emplace(entry.module, nullptr);
    for (const auto& item : denoiser.named_modules()) {
        const auto found = wanted.find(item.key());
        if (found != wanted.end()) found->second = item.value().get();
    }
    for (const auto& [path, module] : wanted)
        if (!module) throw std::logic_error("training adapter target is missing from the model: " + path);
    return wanted;
}

AdapterTable bind_adapters(const TrainState& state, const DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, c10::ScalarType dtype,
    GradientSink* sink) {
    const auto slot_count = state.slots.size();
    const auto slots = &state.slots;
    const auto numel = state.numel;
    // One cast of every parameter, then a view per slot. The backward
    // concatenates the per-slot gradients in slot order, which is flat order,
    // and returns the fp32 gradient of the flat parameter vector.
    auto views = differentiable("adapter_views", {device.params},
        [&]() -> std::vector<at::Tensor> {
            const auto cast = device.params.to(dtype);
            std::vector<at::Tensor> out;
            out.reserve(slot_count);
            for (const auto& slot : *slots)
                out.push_back(cast.narrow(0, slot.offset, elements(slot.shape)).view(slot.shape));
            return out;
        },
        [slots, numel, dtype](const std::vector<at::Tensor>& outputs) -> Backward {
            const auto options = outputs.front().options();
            return [slots, numel, dtype, options](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                // Every adapter gradient may already be in the flat gradient
                // (checkpointed blocks put theirs there directly).
                if (std::none_of(grads.begin(), grads.end(),
                                 [](const at::Tensor& grad) { return grad.defined(); }))
                    return {at::Tensor()};
                std::vector<at::Tensor> pieces;
                pieces.reserve(grads.size());
                for (std::size_t index = 0; index < grads.size(); ++index) {
                    const auto count = elements((*slots)[index].shape);
                    if (grads[index].defined()) pieces.push_back(grads[index].reshape({count}));
                    else pieces.push_back(at::zeros({count}, options.dtype(dtype)));
                }
                auto flat = at::cat(pieces, 0);
                if (flat.numel() != numel)
                    throw std::logic_error("adapter gradient does not cover the parameter vector");
                return {flat.to(at::kFloat)};
            };
        });
    if (sink) {
        sink->flat = device.grads;
        sink->offsets.clear();
        for (std::size_t index = 0; index < slot_count; ++index)
            sink->offsets.emplace(views[index].unsafeGetTensorImpl(), state.slots[index].offset);
    }
    AdapterTable table;
    std::int64_t norm_place = 0;
    for (const auto& entry : state.adapters) {
        Adapter adapter;
        adapter.kind = entry.kind;
        adapter.scale = entry.scale;
        const auto get = [&](const char* role) -> at::Tensor {
            const auto found = entry.slots.find(role);
            return found == entry.slots.end() ? at::Tensor() : views[found->second];
        };
        adapter.down = get("down"); adapter.up = get("up");
        adapter.w1 = get("w1"); adapter.w1a = get("w1a"); adapter.w1b = get("w1b");
        adapter.w2 = get("w2"); adapter.w2a = get("w2a"); adapter.w2b = get("w2b");
        if (auto magnitude = get("magnitude"); magnitude.defined()) {
            adapter.magnitude = magnitude.view({-1});
            if (sink)
                sink->offsets.emplace(adapter.magnitude.unsafeGetTensorImpl(),
                                      state.slots[entry.slots.at("magnitude")].offset);
            if (device.base_norm_sq.defined())
                adapter.base_norm_sq = device.base_norm_sq.narrow(0, norm_place, entry.out);
            norm_place += entry.out;
        }
        table.emplace(modules.at(entry.module), std::move(adapter));
    }
    return table;
}

void prepare_dora(const TrainState& state, const TrainOptimizerSpec& spec, DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, bool initialise) {
    at::AutoGradMode no_grad(false);
    std::int64_t features = 0;
    for (const auto& entry : state.adapters)
        if (entry.slots.count("magnitude")) features += entry.out;
    if (!features) return;
    device.base_norm_sq = at::empty({features}, device.params.options().dtype(at::kFloat).requires_grad(false));
    std::int64_t place = 0;
    for (const auto& entry : state.adapters) {
        const auto found = entry.slots.find("magnitude");
        if (found == entry.slots.end()) continue;
        const auto* linear = dynamic_cast<const nn::LinearImpl*>(
            static_cast<const torch::nn::Module*>(modules.at(entry.module)));
        if (!linear || !linear->weight.defined() || linear->weight.dim() != 2)
            throw std::logic_error("DoRA requires the dense weight of " + entry.module);
        const auto& slot = state.slots[found->second];
        auto squared = device.base_norm_sq.narrow(0, place, entry.out);
        place += entry.out;
        squared.copy_(linear->weight.to(at::kFloat).square().sum(std::vector<std::int64_t>{1}));
        if (!initialise) continue;
        const auto norm = squared.sqrt();
        device.params.detach().narrow(0, slot.offset, entry.out).copy_(norm);
        // The optimizer's own record of where the parameters started.
        if (spec.name == "adamw_schedulefree") device.m.narrow(0, slot.offset, entry.out).copy_(norm);
        if (spec.name == "prodigy") device.aux.at(1).narrow(0, slot.offset, entry.out).copy_(norm);
    }
}

namespace {

std::string layout_digest(const TrainState& state) {
    std::string text = std::to_string(state.numel);
    for (const auto& slot : state.slots) {
        text += "|" + slot.key + "@" + std::to_string(slot.offset);
        for (const auto extent : slot.shape) text += "x" + std::to_string(extent);
    }
    return payload_hash_of(text).digest.hex();
}

const std::string& state_field(const SafetensorsFile& file, const char* name) {
    const auto found = file.metadata().find(name);
    if (found == file.metadata().end())
        throw std::runtime_error(std::string("training state file has no '") + name + "'");
    return found->second;
}

}  // namespace

std::filesystem::path train_state_path(const std::string& job_id) {
    return train_job_directory(job_id) / "state.safetensors";
}

void write_train_state(const std::string& job_id, const TrainParams& params, const TrainState& state) {
    const auto path = train_state_path(job_id);
    std::filesystem::create_directories(path.parent_path());
    std::ostringstream scale;
    scale.precision(17);
    scale << state.loss_scale;
    std::ostringstream ema;
    ema.precision(17);
    ema << state.loss_ema;
    std::map<std::string, torch::Tensor> tensors{{"params", state.params}, {"m", state.m}, {"v", state.v}};
    for (std::size_t index = 0; index < state.aux.size(); ++index)
        tensors["aux" + std::to_string(index)] = state.aux[index];
    // The optimizer's scalars as text with every significant digit: Prodigy
    // compares d with d0 for equality.
    std::ostringstream scalars;
    scalars.precision(17);
    for (const auto value : state.scalars) scalars << value << ' ';
    safetensors_write(path, tensors, {
        {"optimizer_scalars", scalars.str()},
        {"step", std::to_string(state.step)},
        {"loss_scale", scale.str()},
        {"scale_growth", std::to_string(state.scale_growth)},
        {"loss_ema", ema.str()},
        {"request_digest", params.request_digest},
        {"layout_digest", layout_digest(state)},
    });
}

std::int64_t read_train_state_step(const TrainParams& params) {
    const auto path = train_state_path(params.resume_job);
    std::error_code error;
    if (!std::filesystem::exists(path, error))
        throw std::runtime_error("no committed training state for job '" + params.resume_job + "'");
    const auto file = SafetensorsFile::open_header(path);
    if (!file) throw std::runtime_error("training state of job '" + params.resume_job + "' is unreadable");
    if (state_field(*file, "request_digest") != params.request_digest)
        throw std::runtime_error("the committed training state of job '" + params.resume_job
            + "' belongs to a different request");
    return std::stoll(state_field(*file, "step"));
}

void load_train_state(const TrainParams& params, TrainState& state) {
    const auto file = SafetensorsFile::open(train_state_path(params.resume_job));
    if (!file) throw std::runtime_error("training state of job '" + params.resume_job + "' is unreadable");
    if (state_field(*file, "request_digest") != params.request_digest
        || state_field(*file, "layout_digest") != layout_digest(state))
        throw std::runtime_error("the committed training state does not match this training's layout");
    const auto take = [&](const char* name) {
        auto value = file->materialize(name).to(torch::kFloat32).clone();
        if (value.dim() != 1 || value.numel() != state.numel)
            throw std::runtime_error("the committed training state has the wrong size");
        return value;
    };
    state.params = take("params");
    state.m = take("m");
    state.v = take("v");
    const auto extra = optimizer_layout(params.optimizer);
    state.aux.clear();
    for (int index = 0; index < extra.aux; ++index)
        state.aux.push_back(take(("aux" + std::to_string(index)).c_str()));
    state.scalars.clear();
    {
        std::istringstream scalars(state_field(*file, "optimizer_scalars"));
        for (double value = 0.0; scalars >> value;) state.scalars.push_back(value);
        if (static_cast<int>(state.scalars.size()) != extra.scalars)
            throw std::runtime_error("the committed training state has the wrong optimizer scalars");
    }
    state.step = std::stoll(state_field(*file, "step"));
    state.loss_scale = std::stod(state_field(*file, "loss_scale"));
    state.scale_growth = std::stoi(state_field(*file, "scale_growth"));
    state.loss_ema = std::stod(state_field(*file, "loss_ema"));
}

double learning_rate(const TrainOptimizerSpec& spec, std::int64_t step, std::int64_t total) {
    if (spec.warmup_steps > 0 && step < spec.warmup_steps)
        return spec.lr * static_cast<double>(step + 1) / static_cast<double>(spec.warmup_steps);
    const auto span = std::max<std::int64_t>(1, total - spec.warmup_steps);
    const double progress = std::clamp(
        static_cast<double>(step - spec.warmup_steps) / static_cast<double>(span), 0.0, 1.0);
    // Schedule-free replaces the schedule with its own averaging.
    if (spec.name == "adamw_schedulefree") return spec.lr;
    if (spec.schedule == "cosine") return spec.lr * 0.5 * (1.0 + std::cos(M_PI * progress));
    if (spec.schedule == "linear") return spec.lr * (1.0 - progress);
    return spec.lr;
}

namespace {

// Schedule-free AdamW (facebookresearch/schedule_free, AdamWScheduleFree.step
// with r = 0, weight_lr_power = 2, no inner momentum). params is y, m is z.
// The per-step values every update reads from device.hyper (see
// set_step_hyper): fp64 scalars and their fp32 casts.
struct Hyper {
    at::Tensor lr, inverse_scale, correction1, correction2, prodigy_correction;
    at::Tensor lr32, inverse_scale32, correction1_32, correction2_32;
    explicit Hyper(const at::Tensor& hyper)
        : lr(hyper.select(0, 0)), inverse_scale(hyper.select(0, 1)),
          correction1(hyper.select(0, 2)), correction2(hyper.select(0, 3)),
          prodigy_correction(hyper.select(0, 4)),
          lr32(lr.to(at::kFloat)), inverse_scale32(inverse_scale.to(at::kFloat)),
          correction1_32(correction1.to(at::kFloat)), correction2_32(correction2.to(at::kFloat)) {}
};

void schedulefree_update(const TrainOptimizerSpec& spec, DeviceState& device, const Hyper& hyper,
                         const at::Tensor& finite) {
    const auto& g = device.grads;
    auto y = device.params.detach();
    auto weight_sum = device.scalars.select(0, 0);
    auto lr_max = device.scalars.select(0, 1);
    const auto gate = finite.to(at::kDouble);
    const auto new_lr_max = at::maximum(lr_max, hyper.lr);
    const auto weight = new_lr_max * new_lr_max;
    const auto new_weight_sum = weight_sum + weight;
    const auto ckp1 = (weight / new_weight_sum).to(at::kFloat);

    device.v.add_((g * g - device.v) * finite, 1.0 - spec.beta2);
    const auto denominator = (device.v / hyper.correction2_32).sqrt_().add_(spec.eps);
    auto normalized = g / denominator;
    if (spec.weight_decay > 0.0) normalized.add_(y * device.decay, spec.weight_decay);
    // y <- lerp(y, z, c) + lr (beta1 (1 - c) - 1) n ;  z <- z - lr n
    const auto moved = (device.m - y) * ckp1
        + normalized * (((1.0 - ckp1) * spec.beta1 - 1.0) * hyper.lr32);
    y.add_(moved * finite);
    device.m.sub_(normalized * (finite * hyper.lr32));
    lr_max.add_((new_lr_max - lr_max) * gate);
    weight_sum.add_(weight * gate);
}

// Prodigy (konstmish/prodigy, Prodigy.step with decoupled weight decay and
// slice_p = 1). m and v are its exp_avg and exp_avg_sq, already scaled by d
// and d^2; aux[0] is s and aux[1] the starting point p0.
void prodigy_update(const TrainOptimizerSpec& spec, DeviceState& device, const Hyper& hyper,
                    const at::Tensor& finite) {
    const auto& g = device.grads;
    const double beta3 = std::sqrt(spec.beta2);
    auto p = device.params.detach();
    auto& s = device.aux.at(0);
    const auto& p0 = device.aux.at(1);
    auto d = device.scalars.select(0, 0);
    auto d_max = device.scalars.select(0, 1);
    auto numerator = device.scalars.select(0, 2);
    const auto gate = finite.to(at::kDouble);
    const auto d32 = d.to(at::kFloat);
    const auto dlr = d * (hyper.lr * hyper.prodigy_correction);   // with the d this step started from
    const auto dlr32 = dlr.to(at::kFloat);
    const auto ratio = d / spec.d0;

    const auto new_numerator = numerator * beta3
        + ratio * dlr * (g * (p0 - p)).sum().to(at::kDouble);
    device.m.add_((g * d32 - device.m) * finite, 1.0 - spec.beta1);
    device.v.add_((g * g * (d32 * d32) - device.v) * finite, 1.0 - spec.beta2);
    const auto s_gain = (ratio * (spec.safeguard_warmup ? d : dlr)).to(at::kFloat);
    s.add_((g * s_gain - s * (1.0 - beta3)) * finite);
    const auto denominator_sum = s.abs().sum().to(at::kDouble);
    // No signal yet (every gradient so far was zero): the reference returns
    // before touching d or the parameters.
    const auto live = gate * (denominator_sum > 0).to(at::kDouble);

    const auto d_hat = new_numerator * spec.d_coef / denominator_sum.clamp_min(1e-300);
    const auto first = (d == spec.d0).to(at::kDouble);
    const auto raised = at::maximum(d, d_hat) * first + d * (1.0 - first);
    const auto new_d_max = at::maximum(d_max, d_hat);
    // d <- min(d_max, d * growth_rate); with no growth limit that is d_max.
    const auto new_d = spec.growth_rate > 0.0
        ? at::minimum(new_d_max, raised * spec.growth_rate) : new_d_max;

    const auto live32 = live.to(at::kFloat);
    const auto denominator = device.v.sqrt().add_((new_d * spec.eps).to(at::kFloat));
    auto update = device.m / denominator;
    if (spec.weight_decay > 0.0) update.add_(p * device.decay, spec.weight_decay);
    p.add_(update * (dlr32 * live32), -1.0);

    numerator.add_((new_numerator - numerator) * live);
    d_max.add_((new_d_max - d_max) * live);
    d.add_((new_d - d) * live);
}

}  // namespace

void set_step_hyper(const TrainOptimizerSpec& spec, DeviceState& device, double lr,
                    std::int64_t step, double loss_scale) {
    at::AutoGradMode no_grad(false);
    const double t = static_cast<double>(step + 1);
    const double correction1 = 1.0 - std::pow(spec.beta1, t);
    const double correction2 = 1.0 - std::pow(spec.beta2, t);
    const std::vector<double> values{
        lr, 1.0 / loss_scale, correction1, correction2,
        spec.bias_correction ? std::sqrt(correction2) / correction1 : 1.0};
    const auto host = torch::tensor(values, torch::kFloat64);
    if (!device.hyper.defined()) throw std::logic_error("training device state has no step values");
    if (device.hyper.is_meta()) {
        // The staged upload the device path makes.
        [[maybe_unused]] const auto staged = at::empty({5}, device.hyper.options());
        return;
    }
    // Into the same device words every step: a captured update reads them there.
    device.hyper.copy_(device.hyper.is_cuda() ? transfer_prepared_tensor(host, device.hyper.device()) : host);
}

void optimizer_step(const TrainOptimizerSpec& spec, DeviceState& device, double lr,
                    std::int64_t step, double loss_scale, at::Tensor& finite) {
    set_step_hyper(spec, device, lr, step, loss_scale);
    optimizer_step(spec, device, finite);
}

void optimizer_step(const TrainOptimizerSpec& spec, DeviceState& device, at::Tensor& finite) {
    at::AutoGradMode no_grad(false);
    const Hyper hyper(device.hyper);
    auto& g = device.grads;
    // 1 when every element is finite. A non-finite gradient is replaced by
    // zero and the whole update is multiplied by 0, so the step is a no-op
    // without a host read.
    finite = at::isfinite(g).all().to(at::kFloat);
    g.nan_to_num_(0.0, 0.0, 0.0);
    g.mul_(hyper.inverse_scale32);
    if (spec.max_grad_norm > 0.0) {
        const auto norm = g.norm();
        g.mul_((spec.max_grad_norm / (norm + 1e-6)).clamp_max(1.0));
    }
    g.mul_(finite);
    if (spec.name == "adamw_schedulefree") {
        schedulefree_update(spec, device, hyper, finite);
        g.zero_();
        return;
    }
    if (spec.name == "prodigy") {
        prodigy_update(spec, device, hyper, finite);
        g.zero_();
        return;
    }
    // A skipped step must not decay the moments either: m' = m + f*(1-b1)*(g-m).
    device.m.add_((g - device.m) * finite, 1.0 - spec.beta1);
    device.v.add_((g * g - device.v) * finite, 1.0 - spec.beta2);
    const auto denominator = (device.v / hyper.correction2_32).sqrt_().add_(spec.eps);
    auto update = (device.m / hyper.correction1_32).div_(denominator);
    if (spec.weight_decay > 0.0) update.add_(device.params.detach() * device.decay, spec.weight_decay);
    device.params.detach().sub_(update * (finite * hyper.lr32));
    g.zero_();
}

}  // namespace foxburrow::train
