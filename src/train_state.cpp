#include "foxburrow/train_state.hpp"

#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/component_id.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/train_autograd.hpp"
#include "foxburrow/weights.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>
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
        // The LLM adapter's blocks are a target group of their own.
        if (path.rfind("llm_adapter.blocks.", 0) == 0) return wants(params, "llm");
        if (path.rfind("blocks.", 0) != 0) return false;   // the DiT blocks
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

bool trains_text_encoders(const TrainParams& params) {
    return (params.family == ModelFamily::SDXL || params.family == ModelFamily::Anima) && wants(params, "te");
}

bool anima_text_in_step(const TrainParams& params) {
    return params.family == ModelFamily::Anima && (wants(params, "te") || wants(params, "llm"));
}

std::string adapter_key(const TrainAdapterEntry& entry) {
    switch (entry.component) {
        case TrainComponent::ClipL: return "te1:" + entry.module;
        case TrainComponent::ClipG: return "te2:" + entry.module;
        case TrainComponent::Qwen3: return "te:" + entry.module;
        default: return entry.module;
    }
}

void layout_adapters(const TrainModules& modules, const TrainParams& params, TrainState& state) {
    if (!modules.denoiser) throw std::logic_error("adapter layout needs the denoiser");
    auto& denoiser = *modules.denoiser;
    state.slots.clear();
    state.adapters.clear();
    state.numel = 0;
    const auto rank = static_cast<std::int64_t>(params.adapter.rank);
    // A text encoder's adapters train at optimizer.te_lr, the adapters of
    // Anima's LLM adapter at optimizer.llm_lr.
    const double text_rate = params.optimizer.te_lr > 0.0 ? params.optimizer.te_lr / params.optimizer.lr : 1.0;
    const double llm_rate = params.optimizer.llm_lr > 0.0 ? params.optimizer.llm_lr / params.optimizer.lr : 1.0;
    const auto add_slot = [&](TrainAdapterEntry& entry, const char* role, const std::string& suffix,
                              std::vector<std::int64_t> shape, bool decay) {
        TrainSlot slot;
        slot.key = entry.stem + suffix;
        slot.shape = std::move(shape);
        slot.offset = state.numel;
        slot.decay = decay;
        slot.lr_scale = entry.component != TrainComponent::Denoiser ? text_rate
            : entry.module.rfind("llm_adapter.", 0) == 0 ? llm_rate : 1.0;
        // LoRA+ (Hayou et al. 2024): the up matrix, which starts at zero and
        // is the one the output is linear in, trains at a multiple of the rate.
        if (std::string_view(role) == "up") slot.lr_scale *= params.adapter.loraplus_ratio;
        state.numel += elements(slot.shape);
        entry.slots.emplace(role, state.slots.size());
        state.slots.push_back(std::move(slot));
    };
    // One adapter of the requested type on a linear layer [out, in].
    const auto add_linear = [&](TrainComponent component, const std::string& module, const std::string& stem,
                                std::int64_t in, std::int64_t out) {
        TrainAdapterEntry entry;
        entry.component = component;
        entry.module = module;
        entry.stem = stem;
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
            // (the reference's rule, so a file of ours is the shape its
            // loaders expect at every rank)
            if (rank < std::max(out_large, in_large) / 2) {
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
        add_linear(TrainComponent::Denoiser, item.key(), file_stem(item.key()),
                   linear->in_features_, linear->out_features_);
    }
    // The text encoders (SDXL `te`): every attention projection and MLP
    // linear of both, under the names the LoRA loader reads them by. CLIP-G
    // keeps q, k and v as one fused projection; they are three adapters.
    const auto underscored = [](std::string path) {
        std::replace(path.begin(), path.end(), '.', '_');
        return path;
    };
    // Anima's text encoder (`te`): the four attention projections and the
    // three MLP linears of every Qwen3 layer, under the names the reference
    // trainer writes and the generator reads them by ("lora_te_" and the
    // module's path). Every layer: Anima reads the last one's output. After
    // the denoiser's, so a request without `te` lays out as it always did.
    if (trains_text_encoders(params) && params.family == ModelFamily::Anima) {
        if (!modules.qwen)
            throw std::logic_error("text-encoder adapters were requested without the text encoder");
        for (const auto& item : modules.qwen->named_modules()) {
            auto* linear = dynamic_cast<nn::LinearImpl*>(item.value().get());
            if (!linear || item.key().rfind("layers.", 0) != 0) continue;
            add_linear(TrainComponent::Qwen3, item.key(), "lora_te_" + underscored(item.key()),
                       linear->in_features_, linear->out_features_);
        }
    }
    if (trains_text_encoders(params) && params.family == ModelFamily::SDXL) {
        if (!modules.clip_l || !modules.clip_g)
            throw std::logic_error("text-encoder adapters were requested without the text encoders");
        const auto* clip_l = dynamic_cast<const CLIPLEncoderImpl*>(modules.clip_l);
        if (!clip_l) throw std::logic_error("text-encoder adapters were given a CLIP-L of another type");
        const int last_clip_l_layer = clip_l->num_layers_ - 1;
        for (const auto& item : modules.clip_l->named_modules()) {
            auto* linear = dynamic_cast<nn::LinearImpl*>(item.value().get());
            if (!linear || item.key().rfind("encoder.layers.", 0) != 0) continue;
            // SDXL reads CLIP-L's penultimate hidden state: the last layer
            // never runs, and an adapter on it would never train.
            if (item.key().rfind("encoder.layers." + std::to_string(last_clip_l_layer) + ".", 0) == 0) continue;
            add_linear(TrainComponent::ClipL, item.key(), "lora_te1_text_model_" + underscored(item.key()),
                       linear->in_features_, linear->out_features_);
        }
        const std::string resblocks = "transformer.resblocks.";
        for (const auto& item : modules.clip_g->named_modules()) {
            if (item.key().rfind(resblocks, 0) != 0) continue;
            const auto dot = item.key().find('.', resblocks.size());
            if (dot == std::string::npos) continue;
            const auto layer = item.key().substr(resblocks.size(), dot - resblocks.size());
            const auto rest = item.key().substr(dot + 1);
            const std::string stem = "lora_te2_text_model_encoder_layers_" + layer + "_";
            if (auto* attention = dynamic_cast<CLIPGAttentionImpl*>(item.value().get())) {
                const std::int64_t hidden = attention->in_proj_weight.size(1);
                for (const char* part : {"q", "k", "v"})
                    add_linear(TrainComponent::ClipG, item.key() + "#" + part,
                               stem + "self_attn_" + part + "_proj", hidden, hidden);
                continue;
            }
            auto* linear = dynamic_cast<nn::LinearImpl*>(item.value().get());
            if (!linear) continue;
            const char* name = rest == "attn.out_proj" ? "self_attn_out_proj"
                : rest == "mlp.c_fc" ? "mlp_fc1" : rest == "mlp.c_proj" ? "mlp_fc2" : nullptr;
            if (name) add_linear(TrainComponent::ClipG, item.key(), stem + name,
                                 linear->in_features_, linear->out_features_);
        }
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
    // starting point, and d, d_max at d0 with a zero numerator. Prodigy
    // schedule-free: both.
    // Adafactor and CAME: zero row and column statistics (CAME keeps a second
    // pair for its instability estimate).
    state.m = torch::zeros({state.numel}, torch::kFloat32);
    state.v = torch::zeros({state.numel}, torch::kFloat32);
    state.aux.clear();
    state.scalars.clear();
    const auto layout = optimizer_layout(spec, state);
    for (const auto length : layout.aux) state.aux.push_back(torch::zeros({length}, torch::kFloat32));
    if (spec.name == "adamw_schedulefree") {
        state.m = state.params.clone();
        state.scalars = {0.0, 0.0};
    } else if (spec.name == "prodigy") {
        state.aux.at(1) = state.params.clone();
        state.scalars = {spec.d0, spec.d0, 0.0};
    } else if (spec.name == "prodigy_schedulefree") {
        // z and p0 start at the parameters, d at d0, with a zero numerator
        // and weight sum.
        state.m = state.params.clone();
        state.aux.at(1) = state.params.clone();
        state.scalars = {spec.d0, 0.0, 0.0};
    }
    // The weight average starts at the weights.
    state.ema = spec.ema_decay > 0.0 ? state.params.clone() : torch::Tensor();
}

FactorGeometry factor_geometry(const TrainSlot& slot) {
    if (slot.shape.size() < 2)
        throw std::logic_error("a trained tensor has fewer than two dimensions: " + slot.key);
    FactorGeometry geometry;
    geometry.cols = slot.shape.back();
    geometry.rows = slot.shape[slot.shape.size() - 2];
    geometry.lead = elements(slot.shape) / (geometry.rows * geometry.cols);
    return geometry;
}

OptimizerLayout optimizer_layout(const TrainOptimizerSpec& spec, const TrainState& state) {
    OptimizerLayout layout;
    if (spec.name == "adamw_schedulefree") {
        layout.scalars = 2;
    } else if (spec.name == "prodigy") {
        layout.aux = {state.numel, state.numel};
        layout.scalars = 3;
    } else if (spec.name == "prodigy_schedulefree") {
        layout.aux = {state.numel, state.numel};
        layout.scalars = 3;
        // One update scale per tensor, and the slot table to find a tensor by element.
        layout.scratch = {static_cast<std::int64_t>(state.slots.size())};
        layout.factored = true;
    } else if (spec.name == "adafactor" || spec.name == "came") {
        std::int64_t rows = 0, cols = 0, groups = 0;
        for (const auto& slot : state.slots) {
            const auto geometry = factor_geometry(slot);
            rows += geometry.lead * geometry.rows;
            cols += geometry.lead * geometry.cols;
            groups += geometry.lead;
        }
        layout.aux = {rows, cols};
        if (spec.name == "came") {
            layout.aux.push_back(rows);
            layout.aux.push_back(cols);
        }
        // Mean row statistic per (tensor, lead) group; squared update per
        // row; clip per tensor.
        layout.scratch = {groups, rows, static_cast<std::int64_t>(state.slots.size())};
        layout.factored = true;
    }
    return layout;
}

at::Tensor inference_params(const TrainOptimizerSpec& spec, const TrainState& state) {
    // The average, where one is kept, is an average of exactly these.
    if (spec.ema_decay > 0.0) {
        if (!state.ema.defined()) throw std::logic_error("training state has no weight average");
        return state.ema;
    }
    // Schedule-free trains at y and is evaluated at x = y + (z - y)(1 - 1/beta1).
    if (spec.name == "adamw_schedulefree" || spec.name == "prodigy_schedulefree")
        return state.params + (state.m - state.params) * (1.0 - 1.0 / spec.beta1);
    return state.params;
}

namespace {

// One row per trained tensor: where it sits in the flat vectors and where its
// row, column and group statistics sit in theirs (train_optimizer.hpp).
torch::Tensor slot_table(const TrainState& state) {
    auto table = torch::zeros({static_cast<std::int64_t>(state.slots.size()), kTableColumns}, torch::kLong);
    auto* row = table.data_ptr<std::int64_t>();
    std::int64_t rows = 0, cols = 0, groups = 0;
    for (const auto& slot : state.slots) {
        const auto geometry = factor_geometry(slot);
        row[kTableOffset] = slot.offset;
        row[kTableNumel] = elements(slot.shape);
        row[kTableLead] = geometry.lead;
        row[kTableRows] = geometry.rows;
        row[kTableCols] = geometry.cols;
        row[kTableRowBase] = rows;
        row[kTableColBase] = cols;
        row[kTableGroupBase] = groups;
        rows += geometry.lead * geometry.rows;
        cols += geometry.lead * geometry.cols;
        groups += geometry.lead;
        row += kTableColumns;
    }
    return table;
}

}  // namespace

DeviceState make_device_state(const TrainState& state, const TrainOptimizerSpec& spec,
                              const torch::Device& device, bool scaled) {
    if (!state.initialised) throw std::logic_error("training state was not initialised");
    DeviceState result;
    at::AutoGradMode no_grad(false);
    const auto options = at::TensorOptions().device(device).dtype(at::kFloat);
    const auto layout = optimizer_layout(spec, state);
    if (state.aux.size() != layout.aux.size()
        || static_cast<int>(state.scalars.size()) != layout.scalars)
        throw std::logic_error("training state does not hold this optimizer's vectors");
    result.scaled = scaled;
    result.layout = &state;
    result.params = transfer_prepared_tensor(state.params, device);
    result.m = transfer_prepared_tensor(state.m, device);
    result.v = transfer_prepared_tensor(state.v, device);
    for (std::size_t index = 0; index < state.aux.size(); ++index) {
        if (state.aux[index].numel() != layout.aux[index])
            throw std::logic_error("training state holds an optimizer vector of the wrong length");
        result.aux.push_back(transfer_prepared_tensor(state.aux[index], device));
    }
    for (const auto length : layout.scratch) result.scratch.push_back(at::zeros({length}, options));
    if (!state.scalars.empty())
        result.scalars = transfer_prepared_tensor(
            torch::tensor(state.scalars, torch::kFloat64), device);
    result.grads = at::zeros({state.numel}, options);
    result.hyper = at::zeros({kHyperWords}, options.dtype(at::kDouble));
    std::vector<double> status(kStatusWords, 0.0);
    status[kStatusLossScale] = scaled ? state.loss_scale : 1.0;
    status[kStatusGrowth] = scaled ? static_cast<double>(state.scale_growth) : 0.0;
    status[kStatusLossEma] = state.loss_ema;
    result.status = transfer_prepared_tensor(torch::tensor(status, torch::kFloat64), device);
    result.partial = at::zeros({kReduceBlocks * kPartialWords}, options.dtype(at::kDouble));
    result.derived = at::zeros({kDerivedWords}, options.dtype(at::kDouble));
    if (layout.factored) result.table = transfer_prepared_tensor(slot_table(state), device);
    auto decay = at::zeros({state.numel}, at::kFloat);
    for (const auto& slot : state.slots)
        if (slot.decay) decay.narrow(0, slot.offset, elements(slot.shape)).fill_(1.0);
    result.decay = transfer_prepared_tensor(decay, device);
    if (std::any_of(state.slots.begin(), state.slots.end(),
                    [](const TrainSlot& slot) { return slot.lr_scale != 1.0; })) {
        auto rate = at::ones({state.numel}, at::kFloat);
        for (const auto& slot : state.slots)
            rate.narrow(0, slot.offset, elements(slot.shape)).fill_(slot.lr_scale);
        result.rate = transfer_prepared_tensor(rate, device);
    }
    if (spec.ema_decay > 0.0) {
        if (!state.ema.defined() || state.ema.numel() != state.numel)
            throw std::logic_error("training state does not hold the weight average");
        result.ema = transfer_prepared_tensor(state.ema, device);
    }
    result.params.set_requires_grad(true);
    result.params.mutable_grad() = result.grads;
    return result;
}

DeviceState make_meta_state(const TrainState& state, const TrainOptimizerSpec& spec) {
    DeviceState result;
    at::AutoGradMode no_grad(false);
    const auto options = at::TensorOptions().device(at::kMeta).dtype(at::kFloat);
    const auto layout = optimizer_layout(spec, state);
    // The same tensors in the order make_device_state creates them.
    result.layout = &state;
    result.params = at::empty({state.numel}, options);
    result.m = at::empty({state.numel}, options);
    result.v = at::empty({state.numel}, options);
    for (const auto length : layout.aux) result.aux.push_back(at::empty({length}, options));
    for (const auto length : layout.scratch) result.scratch.push_back(at::empty({length}, options));
    if (layout.scalars) result.scalars = at::empty({layout.scalars}, options.dtype(at::kDouble));
    result.grads = at::empty({state.numel}, options);
    result.hyper = at::empty({kHyperWords}, options.dtype(at::kDouble));
    result.status = at::empty({kStatusWords}, options.dtype(at::kDouble));
    result.partial = at::empty({kReduceBlocks * kPartialWords}, options.dtype(at::kDouble));
    result.derived = at::empty({kDerivedWords}, options.dtype(at::kDouble));
    if (layout.factored)
        result.table = at::empty({static_cast<std::int64_t>(state.slots.size()), kTableColumns},
                                 options.dtype(at::kLong));
    result.decay = at::empty({state.numel}, options);
    if (std::any_of(state.slots.begin(), state.slots.end(),
                    [](const TrainSlot& slot) { return slot.lr_scale != 1.0; }))
        result.rate = at::empty({state.numel}, options);
    if (spec.ema_decay > 0.0) result.ema = at::empty({state.numel}, options);
    result.params.set_requires_grad(true);
    result.params.mutable_grad() = result.grads;
    return result;
}

StepStatus read_status(const DeviceState& device) {
    at::AutoGradMode no_grad(false);
    const auto words = transfer_prepared_tensor(device.status, torch::Device(torch::kCPU));
    const auto* value = words.const_data_ptr<double>();
    StepStatus status;
    status.loss_scale = value[kStatusLossScale];
    status.growth = static_cast<std::int64_t>(value[kStatusGrowth]);
    status.loss_ema = value[kStatusLossEma];
    status.loss = value[kStatusLoss];
    status.skipped = static_cast<std::int64_t>(value[kStatusSkipped]);
    status.taken = static_cast<std::int64_t>(value[kStatusTaken]);
    return status;
}

void commit_device_state(TrainState& state, const DeviceState& device) {
    at::AutoGradMode no_grad(false);
    const torch::Device host(torch::kCPU);
    state.params = transfer_prepared_tensor(device.params.detach(), host);
    state.m = transfer_prepared_tensor(device.m, host);
    state.v = transfer_prepared_tensor(device.v, host);
    state.aux.clear();
    for (const auto& aux : device.aux) state.aux.push_back(transfer_prepared_tensor(aux, host));
    if (device.ema.defined()) state.ema = transfer_prepared_tensor(device.ema, host);
    state.scalars.clear();
    if (device.scalars.defined()) {
        const auto scalars = transfer_prepared_tensor(device.scalars, host);
        for (std::int64_t index = 0; index < scalars.numel(); ++index)
            state.scalars.push_back(scalars[index].item<double>());
    }
    const auto status = read_status(device);
    state.loss_scale = status.loss_scale;
    state.scale_growth = static_cast<int>(status.growth);
    state.loss_ema = status.loss_ema;
}

std::unordered_map<std::string, const void*> adapter_modules(const TrainModules& modules,
                                                              const TrainState& state) {
    std::unordered_map<std::string, const void*> wanted;
    for (const auto& entry : state.adapters) wanted.emplace(adapter_key(entry), nullptr);
    const auto resolve = [&](torch::nn::Module* root, const std::string& prefix) {
        if (!root) return;
        for (const auto& item : root->named_modules()) {
            if (const auto found = wanted.find(prefix + item.key()); found != wanted.end())
                found->second = item.value().get();
            // CLIP-G's fused projection: one lookup object per part.
            if (auto* attention = dynamic_cast<CLIPGAttentionImpl*>(item.value().get())) {
                const char* parts[3] = {"#q", "#k", "#v"};
                for (int part = 0; part < 3; ++part)
                    if (const auto found = wanted.find(prefix + item.key() + parts[part]); found != wanted.end())
                        found->second = &attention->adapter_tags[static_cast<std::size_t>(part)];
            }
        }
    };
    resolve(modules.denoiser, "");
    resolve(modules.clip_l, "te1:");
    resolve(modules.clip_g, "te2:");
    resolve(modules.qwen, "te:");
    for (const auto& [path, module] : wanted)
        if (!module) throw std::logic_error("training adapter target is missing from the model: " + path);
    return wanted;
}

namespace {

// The low-rank adapters dropout acts on, in adapter order: each one's rank,
// where its ranks' words begin in the draw, and its two tensors' slots.
struct DropoutAdapter {
    std::int64_t rank = 0, first = 0;
    std::size_t down = 0, up = 0;          // TrainState::slots indices
};

std::vector<DropoutAdapter> dropout_adapters(const TrainState& state) {
    std::vector<DropoutAdapter> adapters;
    std::int64_t first = 0;
    for (const auto& entry : state.adapters) {
        if (entry.kind != Adapter::Kind::Lora && entry.kind != Adapter::Kind::LoCon) continue;
        const auto down = entry.slots.find("down"), up = entry.slots.find("up");
        if (down == entry.slots.end() || up == entry.slots.end())
            throw std::logic_error("a low-rank adapter has no down or up tensor: " + entry.module);
        DropoutAdapter adapter;
        adapter.down = down->second;
        adapter.up = up->second;
        const auto& down_shape = state.slots.at(adapter.down).shape;
        const auto& up_shape = state.slots.at(adapter.up).shape;
        // down is [r, in, ...]: a rank is a row. up is [out, r, ...]: a column.
        if (down_shape.empty() || down_shape[0] <= 0 || up_shape.size() < 2 || up_shape[1] != down_shape[0])
            throw std::logic_error("a low-rank adapter's tensors are not [r, in, ...] and [out, r, ...]: "
                                   + entry.module);
        adapter.rank = down_shape[0];
        adapter.first = first;
        first += adapter.rank;
        adapters.push_back(adapter);
    }
    return adapters;
}

}  // namespace

void prepare_dropout(const TrainAdapterSpec& spec, const TrainState& state, DeviceState& device) {
    if (!(spec.rank_dropout > 0.0) && !(spec.module_dropout > 0.0)) return;
    if (!device.params.defined()) throw std::logic_error("dropout is prepared on a made training state");
    at::AutoGradMode no_grad(false);
    std::int64_t ranks = 0;
    for (const auto& adapter : dropout_adapters(state)) ranks += adapter.rank;
    if (ranks == 0) return;   // (no low-rank adapter: nothing to leave out)
    device.dropout_scale = 1.0 / (1.0 - spec.rank_dropout);
    // (the same tensor on Meta as on a device)
    device.dropout_keep = device.params.is_meta()
        ? at::empty({ranks}, at::TensorOptions().device(at::kMeta).dtype(at::kFloat))
        : transfer_prepared_tensor(torch::ones({ranks}, torch::kFloat32), device.params.device());
}

at::Tensor perturbed_latents(const at::Tensor& clean, const std::vector<float>& sigmas, double gamma,
                             std::uint64_t seed) {
    if (clean.dim() != 4 || static_cast<std::size_t>(clean.size(0)) != sigmas.size())
        throw std::logic_error("input perturbation takes a batch of latents and a noise level for each");
    at::AutoGradMode no_grad(false);
    // (the generator is seeded with 32 bits: both halves of the seed go in)
    const std::uint64_t mixed = seed ^ 0x1b5eedULL;
    auto generator = at::make_generator<at::CPUGeneratorImpl>((mixed ^ (mixed >> 32)) & 0xffffffffULL);
    const auto xi = torch::randn(clean.sizes(), generator, torch::TensorOptions().dtype(torch::kFloat32));
    const auto scale = (torch::tensor(sigmas) * gamma).view({clean.size(0), 1, 1, 1});
    return clean.to(torch::kFloat32) + xi * scale;
}

void set_step_dropout(const TrainAdapterSpec& spec, const TrainState& state, DeviceState& device,
                      std::uint64_t seed) {
    if (!device.dropout_keep.defined()) return;
    at::AutoGradMode no_grad(false);
    if (device.dropout_keep.is_meta()) {
        // The staged upload the device path makes.
        [[maybe_unused]] const auto staged = at::empty(device.dropout_keep.sizes(), device.dropout_keep.options());
        return;
    }
    std::vector<float> keep(static_cast<std::size_t>(device.dropout_keep.numel()), 1.0f);
    std::mt19937_64 rng(seed ^ 0xd20b0a7ULL);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::size_t place = 0;
    for (const auto& adapter : dropout_adapters(state)) {
        const bool whole = unit(rng) < spec.module_dropout;
        for (std::int64_t rank = 0; rank < adapter.rank; ++rank) {
            const bool left_out = unit(rng) < spec.rank_dropout;
            keep.at(place++) = whole || left_out ? 0.0f : 1.0f;
        }
    }
    if (place != keep.size()) throw std::logic_error("the dropout words do not match the adapters' ranks");
    // Into the same device words every step: a captured step reads them there.
    const auto host = torch::tensor(keep, torch::kFloat32);
    device.dropout_keep.copy_(device.dropout_keep.is_cuda()
        ? transfer_prepared_tensor(host, device.dropout_keep.device()) : host);
}

AdapterTable bind_adapters(const TrainState& state, const DeviceState& device,
    const std::unordered_map<std::string, const void*>& modules, c10::ScalarType dtype,
    GradientSink* sink) {
    const auto slot_count = state.slots.size();
    const auto slots = &state.slots;
    const auto numel = state.numel;
    // Rank and module dropout: a low-rank adapter's down tensor times this
    // step's draw for its ranks (1 or 0) by row, its up tensor by column. A
    // rank left out is then a zero row of down and a zero column of up, so
    // it adds nothing to the layer, and the gradients the adapter's backward
    // forms for it are zero as well (dB's column is G^T times a zero column
    // of x A^T, dA's row is a zero column of G B times x): nothing else has
    // to know. Which axis of which slot, and where its ranks' words begin:
    const bool dropout = device.dropout_keep.defined();
    struct SlotMask { std::int64_t rank = 0, first = 0; std::size_t axis = 0; };
    std::vector<SlotMask> masks(dropout ? slot_count : 0);
    if (dropout) {
        for (const auto& adapter : dropout_adapters(state)) {
            masks.at(adapter.down) = {adapter.rank, adapter.first, 0};
            masks.at(adapter.up) = {adapter.rank, adapter.first, 1};
        }
    }
    // One cast of every parameter, then a view per slot. The backward
    // concatenates the per-slot gradients in slot order, which is flat order,
    // and returns the fp32 gradient of the flat parameter vector.
    auto views = differentiable("adapter_views", {device.params},
        [&]() -> std::vector<at::Tensor> {
            const auto cast = device.params.to(dtype);
            at::Tensor keep;
            if (dropout) keep = device.dropout_keep.to(dtype);
            std::vector<at::Tensor> out;
            out.reserve(slot_count);
            for (std::size_t index = 0; index < slot_count; ++index) {
                const auto& slot = (*slots)[index];
                auto view = cast.narrow(0, slot.offset, elements(slot.shape)).view(slot.shape);
                if (dropout && masks[index].rank > 0) {
                    std::vector<std::int64_t> along(slot.shape.size(), 1);
                    along[masks[index].axis] = masks[index].rank;
                    view = view * keep.narrow(0, masks[index].first, masks[index].rank).view(along);
                }
                out.push_back(std::move(view));
            }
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
        // (with rank dropout, what the ranks kept add is scaled up to what
        // all of them add on average)
        if (dropout && (entry.kind == Adapter::Kind::Lora || entry.kind == Adapter::Kind::LoCon))
            adapter.scale *= device.dropout_scale;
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
        table.emplace(modules.at(adapter_key(entry)), std::move(adapter));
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
        at::Tensor weight;
        if (entry.component == TrainComponent::ClipG && entry.module.find('#') != std::string::npos) {
            // One part of CLIP-G's fused projection: its rows of the weight.
            const auto* tag = static_cast<const CLIPGAttentionImpl::AdapterTag*>(modules.at(adapter_key(entry)));
            const auto hidden = tag->owner->in_proj_weight.size(1);
            weight = tag->owner->in_proj_weight.narrow(0, tag->part * hidden, hidden).to(at::kFloat);
        } else {
            const auto* linear = dynamic_cast<const nn::LinearImpl*>(
                static_cast<const torch::nn::Module*>(modules.at(adapter_key(entry))));
            if (!linear) throw std::logic_error("DoRA adapter on a module that is not a linear layer: " + entry.module);
            // The layer's dense weight, or its dequantised one where the base
            // is held quantised (transient: one layer at a time).
            const bool dense = linear->weight.defined() && linear->weight.dim() == 2 && linear->weight.numel() > 0;
            weight = dense ? linear->weight.to(at::kFloat) : linear->true_weight_fp32();
        }
        if (!weight.defined() || weight.dim() != 2)
            throw std::runtime_error("invalid training request: DoRA needs the base weight of " + entry.module
                + ", which this model's stored format does not give");
        const auto& slot = state.slots[found->second];
        auto squared = device.base_norm_sq.narrow(0, place, entry.out);
        place += entry.out;
        squared.copy_(weight.square().sum(std::vector<std::int64_t>{1}));
        if (!initialise) continue;
        const auto norm = squared.sqrt();
        device.params.detach().narrow(0, slot.offset, entry.out).copy_(norm);
        // The optimizer's own record of where the parameters started.
        if (spec.name == "adamw_schedulefree" || spec.name == "prodigy_schedulefree")
            device.m.narrow(0, slot.offset, entry.out).copy_(norm);
        if (spec.name == "prodigy" || spec.name == "prodigy_schedulefree")
            device.aux.at(1).narrow(0, slot.offset, entry.out).copy_(norm);
        if (device.ema.defined()) device.ema.narrow(0, slot.offset, entry.out).copy_(norm);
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
    if (state.ema.defined()) tensors["ema"] = state.ema;
    // The optimizer's scalars as text with every significant digit: Prodigy
    // compares d with d0 for equality.
    std::ostringstream scalars;
    scalars.precision(17);
    for (const auto value : state.scalars) scalars << value << ' ';
    safetensors_write(path, tensors, {
        {"optimizer_scalars", scalars.str()},
        {"step", std::to_string(state.step)},
        {"optimizer_born", std::to_string(state.optimizer_born)},
        {"optimizer_ramp", std::to_string(state.optimizer_ramp)},
        {"loss_scale", scale.str()},
        {"scale_growth", std::to_string(state.scale_growth)},
        {"loss_ema", ema.str()},
        {"request_digest", params.request_digest},
        {"layout_digest", layout_digest(state)},
    }, /*durable=*/true);   // what a run is picked up from after a crash: never half a file
}

std::int64_t read_train_state_step(const TrainParams& params) {
    const auto path = train_state_path(params.resume_job);
    std::error_code error;
    if (!std::filesystem::exists(path, error))
        throw std::runtime_error("no committed training state for job '" + params.resume_job + "'");
    const auto file = read_own_file([&] { return SafetensorsFile::open_header(path); });
    if (!file) throw std::runtime_error("training state of job '" + params.resume_job + "' is unreadable");
    if (state_field(*file, "request_digest") != params.request_digest)
        throw std::runtime_error("the committed training state of job '" + params.resume_job
            + "' belongs to a different request");
    const auto step = std::stoll(state_field(*file, "step"));
    // (Asked here too, where a claim is still being decided: a state that
    // load_train_state would refuse is one there is nothing to continue
    // from, and the claim says so or starts the run afresh. Found only at
    // preparation, it would fail the job after the base model was loaded,
    // and every claim after it the same way.)
    if (const auto born = file->metadata().find("optimizer_born"); born != file->metadata().end()) {
        const auto began = std::stoll(born->second);
        if (began < 0 || began > step)
            throw std::runtime_error("the committed training state of job '" + params.resume_job
                + "' has an optimizer start outside its steps");
    }
    return step;
}

void load_train_state(const TrainParams& params, TrainState& state) {
    const auto file = read_own_file([&] { return SafetensorsFile::open(train_state_path(params.resume_job)); });
    if (!file) throw std::runtime_error("training state of job '" + params.resume_job + "' is unreadable");
    if (state_field(*file, "request_digest") != params.request_digest
        || state_field(*file, "layout_digest") != layout_digest(state))
        throw std::runtime_error("the committed training state does not match this training's layout");
    const auto take = [&](const std::string& name, std::int64_t length) {
        auto value = file->materialize(name).to(torch::kFloat32).clone();
        if (value.dim() != 1 || value.numel() != length)
            throw std::runtime_error("the committed training state has the wrong size");
        return value;
    };
    state.params = take("params", state.numel);
    state.m = take("m", state.numel);
    state.v = take("v", state.numel);
    const auto extra = optimizer_layout(params.optimizer, state);
    state.aux.clear();
    for (std::size_t index = 0; index < extra.aux.size(); ++index)
        state.aux.push_back(take("aux" + std::to_string(index), extra.aux[index]));
    state.ema = params.optimizer.ema_decay > 0.0 ? take("ema", state.numel) : torch::Tensor();
    state.scalars.clear();
    {
        std::istringstream scalars(state_field(*file, "optimizer_scalars"));
        for (double value = 0.0; scalars >> value;) state.scalars.push_back(value);
        if (static_cast<int>(state.scalars.size()) != extra.scalars)
            throw std::runtime_error("the committed training state has the wrong optimizer scalars");
    }
    state.step = std::stoll(state_field(*file, "step"));
    // (a state written before this was kept is one whose optimizer began at 0)
    const auto born = file->metadata().find("optimizer_born");
    state.optimizer_born = born == file->metadata().end() ? 0 : std::stoll(born->second);
    // (the optimizer cannot have begun before the run or after the step the
    // state is of: a file that says so is not this trainer's)
    if (state.optimizer_born < 0 || state.optimizer_born > state.step)
        throw std::runtime_error("the committed training state has an optimizer start outside its steps");
    const auto ramp = file->metadata().find("optimizer_ramp");
    state.optimizer_ramp = ramp == file->metadata().end() ? 0 : std::max<std::int64_t>(0, std::stoll(ramp->second));
    state.loss_scale = std::stod(state_field(*file, "loss_scale"));
    state.scale_growth = std::stoi(state_field(*file, "scale_growth"));
    state.loss_ema = std::stod(state_field(*file, "loss_ema"));
}

void load_initial_adapter(const TrainParams& params, TrainState& state, const std::filesystem::path& lora) {
    const auto file = SafetensorsFile::open(lora);
    if (!file) throw std::runtime_error("the LoRA to continue from cannot be read");
    std::set<std::string> present;
    for (const auto& key : file->keys()) present.insert(key);
    // A LoRA is the difference from one base model (a DoRA's magnitudes are
    // that model's weight norms outright): one that names its base continues
    // on that base only.
    if (const auto base = file->metadata().find("ss_base_model");
        base != file->metadata().end() && !base->second.empty() && base->second != params.model)
        throw std::runtime_error("the LoRA to continue from was trained on " + base->second
            + ", this request trains on " + params.model + ": continue it on the model it was trained on");
    // Every trained tensor from the tensor of its own name: a LoRA of another
    // rank, type, scale or set of layers is not this adapter, and is refused
    // whole rather than continued in part. That holds both ways: a tensor of
    // the file that this adapter does not train is a layer it would drop.
    std::set<std::string> expected;
    for (const auto& slot : state.slots) expected.insert(slot.key);
    for (const auto& adapter : state.adapters) {
        const auto key = adapter.stem + ".alpha";
        expected.insert(key);
        // (a file without it means alpha = rank by convention, which this
        // adapter's alpha may not be: the scale must be stated to be continued)
        if (!present.count(key))
            throw std::runtime_error("the LoRA to continue from has no '" + key
                + "': the scale it was trained with is not recorded");
        const double alpha = file->materialize(key).to(torch::kFloat32).item<float>();
        if (std::abs(alpha - adapter.alpha) > 1e-3 * std::max(1.0, std::abs(adapter.alpha)))
            throw std::runtime_error("the LoRA to continue from was trained with alpha "
                + std::to_string(alpha) + ", this request asks for " + std::to_string(adapter.alpha)
                + ": continue it with the alpha it has");
    }
    for (const auto& key : present)
        if (!expected.count(key))
            throw std::runtime_error("the LoRA to continue from has '" + key
                + "', which this request does not train: it was trained with other adapter settings (layers or type)");
    for (const auto& slot : state.slots) {
        if (!present.count(slot.key))
            throw std::runtime_error("the LoRA to continue from has no '" + slot.key
                + "': it was trained with other adapter settings (type, rank or layers)");
        const auto value = file->materialize(slot.key).to(torch::kFloat32);
        if (value.sizes().vec() != slot.shape)
            throw std::runtime_error("the LoRA to continue from has another shape for '" + slot.key
                + "': it was trained with other adapter settings (rank or type)");
        if (!torch::isfinite(value).all().item<bool>())
            throw std::runtime_error("the LoRA to continue from has values that are not numbers in '"
                + slot.key + "'");
        state.params.narrow(0, slot.offset, elements(slot.shape)).view(slot.shape).copy_(value);
    }
    // The optimizer starts from these weights as it would from fresh ones
    // (schedule-free and Prodigy keep copies of their starting point, and the
    // weight average starts at the weights).
    initialise_optimizer_state(state, params.optimizer);
    state.step = 0;
}

double learning_rate(const TrainOptimizerSpec& spec, std::int64_t step, std::int64_t total) {
    if (spec.warmup_steps > 0 && step < spec.warmup_steps)
        return spec.lr * static_cast<double>(step + 1) / static_cast<double>(spec.warmup_steps);
    const auto span = std::max<std::int64_t>(1, total - spec.warmup_steps);
    const double progress = std::clamp(
        static_cast<double>(step - spec.warmup_steps) / static_cast<double>(span), 0.0, 1.0);
    // Schedule-free replaces the schedule with its own averaging.
    if (spec.name == "adamw_schedulefree" || spec.name == "prodigy_schedulefree") return spec.lr;
    if (spec.schedule == "cosine") {
        // With restarts the decay runs that many times, each from the full
        // rate; the run still ends at zero.
        const double cycle = progress >= 1.0 ? 1.0 : std::fmod(progress * spec.restarts, 1.0);
        return spec.lr * 0.5 * (1.0 + std::cos(M_PI * cycle));
    }
    if (spec.schedule == "linear") return spec.lr * (1.0 - progress);
    return spec.lr;
}

}  // namespace foxburrow::train
