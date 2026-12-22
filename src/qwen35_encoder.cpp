// Qwen3.5 language model as a diffusion text encoder (qwen35_encoder.hpp).
//
// Reference: transformers' Qwen3_5 text model (and ComfyUI's qwen35.py, which
// ports it). Every norm except the DeltaNet's gated output norm is
// Qwen3.5's (1 + w) RMSNorm; the gated norm is w * norm * silu(z). Prefill
// only: the DeltaNet recurrence runs as one fused kernel per layer
// (moss_kernels.cu), the full-attention layers through managed attention with
// a causal mask.

#include "foxburrow/rope_ops.hpp"
#include "foxburrow/block_prefetcher.hpp"   // run_blocks: the layer stack as a plan repeat
#include "foxburrow/qwen35_encoder.hpp"
#include "foxburrow/plan_access.hpp"

#include "foxburrow/attention_plan.hpp"
#include "foxburrow/int8_convrot.hpp"
#include "foxburrow/moss_kernels.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/weights.hpp"

#include <cmath>
#include <stdexcept>

namespace foxburrow {

namespace {

// Qwen3.5 RMSNorm: fp32 math, (1 + w), one rounding to x's dtype.
torch::Tensor rms_one_plus(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
    const auto x32 = x.to(torch::kFloat32);
    const auto inverse = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + eps);
    return (x32 * inverse * (1.0 + weight.to(torch::kFloat32))).to(x.scalar_type());
}


void shell_linear(nn::Linear& linear, const std::string& representation, int64_t w4_group) {
    torch::NoGradGuard no_grad;
    const auto meta = torch::TensorOptions().device(torch::kMeta);
    const auto sizes = fb::weight_sizes(linear->weight);
    const auto n = sizes.at(0), k = sizes.at(1);
    if (representation == "I8") {
        // [N, K], as the file stores and the prepared master holds it; the
        // hand-written s8 GEMM multiplies (int8_convrot.hpp).
        linear->use_int8_convrot(torch::empty({n, k}, meta.dtype(torch::kInt8)),
                                 torch::empty({n, 1}, meta.dtype(torch::kFloat32)), int8cr::kGroupSize);
        linear->use_int8_gemm(int8cr::Int8Gemm::HandWritten);
    } else if (representation == "W4A8") {
        linear->use_w4a8(torch::empty({n, k / 2}, meta.dtype(torch::kInt8)),
                         torch::empty({n, k / w4_group}, meta.dtype(torch::kFloat8_e4m3fn)),
                         torch::empty({n}, meta.dtype(torch::kFloat32)),
                         torch::empty({16}, meta.dtype(torch::kFloat32)), w4_group, int8cr::kGroupSize);
    } else {
        return;
    }
    bind_inference_tensor(linear->weight, torch::empty({0}, linear->weight.options()));
}

}  // namespace

Qwen35Config Qwen35Config::from_names(const std::vector<std::string>& names,
                                      const std::function<std::string(const std::string&)>& dtype_of) {
    Qwen35Config config;
    int64_t layers = 0;
    const std::string prefix = std::string(kQwen35Prefix) + "layers.";
    for (const auto& name : names) {
        if (!name.starts_with(prefix)) continue;
        const auto dot = name.find('.', prefix.size());
        if (dot == std::string::npos) continue;
        layers = std::max<int64_t>(layers, std::stoll(name.substr(prefix.size(), dot - prefix.size())) + 1);
    }
    if (layers == 0) throw std::runtime_error("Qwen3.5 text encoder has no language-model layers");
    config.layers = layers;
    const auto probe = std::string(kQwen35Prefix) + "layers.0.mlp.gate_proj.";
    const auto weight = dtype_of(probe + "weight");
    if (weight.empty()) throw std::runtime_error("Qwen3.5 text encoder has no layer-0 MLP");
    if (!dtype_of(probe + "weight_s_rel").empty()) config.representation = "W4A8";
    else config.representation = weight;
    if (config.representation != "I8" && config.representation != "W4A8" && config.representation != "BF16" &&
        config.representation != "F16" && config.representation != "F32")
        throw std::runtime_error("Qwen3.5 text encoder representation is not supported: " + config.representation);
    for (int64_t i = 0; i < layers; ++i) {
        const auto base = std::string(kQwen35Prefix) + "layers." + std::to_string(i) + ".";
        const bool full = !dtype_of(base + "self_attn.o_proj.weight").empty();
        if (full != config.full_attention(i))
            throw std::runtime_error("Qwen3.5 layer " + std::to_string(i) + " is not the expected attention kind");
    }
    return config;
}

Qwen35NormImpl::Qwen35NormImpl(int64_t dim) {
    weight = register_parameter("weight", nn::construction_empty({dim}), /*requires_grad=*/false);
}

Qwen35ConvImpl::Qwen35ConvImpl(int64_t channels, int64_t width) {
    weight = register_parameter("weight", nn::construction_empty({channels, 1, width}), /*requires_grad=*/false);
}

Qwen35DeltaNetImpl::Qwen35DeltaNetImpl(const Qwen35Config& c) {
    const auto value = c.linear_value_heads * c.linear_head;
    in_proj_qkv = register_module("in_proj_qkv", nn::Linear(c.hidden, c.conv_channels(), false));
    in_proj_z = register_module("in_proj_z", nn::Linear(c.hidden, value, false));
    in_proj_a = register_module("in_proj_a", nn::Linear(c.hidden, c.linear_value_heads, false));
    in_proj_b = register_module("in_proj_b", nn::Linear(c.hidden, c.linear_value_heads, false));
    out_proj = register_module("out_proj", nn::Linear(value, c.hidden, false));
    conv1d = register_module("conv1d", Qwen35Conv(c.conv_channels(), c.conv_width));
    A_log = register_parameter("A_log", nn::construction_empty({c.linear_value_heads}), false);
    dt_bias = register_parameter("dt_bias", nn::construction_empty({c.linear_value_heads}), false);
    norm = register_module("norm", Qwen35Norm(c.linear_head));
}

Qwen35AttentionImpl::Qwen35AttentionImpl(const Qwen35Config& c) {
    q_proj = register_module("q_proj", nn::Linear(c.hidden, 2 * c.heads * c.head_dim, false));
    k_proj = register_module("k_proj", nn::Linear(c.hidden, c.kv_heads * c.head_dim, false));
    v_proj = register_module("v_proj", nn::Linear(c.hidden, c.kv_heads * c.head_dim, false));
    o_proj = register_module("o_proj", nn::Linear(c.heads * c.head_dim, c.hidden, false));
    q_norm = register_module("q_norm", Qwen35Norm(c.head_dim));
    k_norm = register_module("k_norm", Qwen35Norm(c.head_dim));
}

Qwen35MlpImpl::Qwen35MlpImpl(const Qwen35Config& c) {
    gate_proj = register_module("gate_proj", nn::Linear(c.hidden, c.intermediate, false));
    up_proj = register_module("up_proj", nn::Linear(c.hidden, c.intermediate, false));
    down_proj = register_module("down_proj", nn::Linear(c.intermediate, c.hidden, false));
}

Qwen35LayerImpl::Qwen35LayerImpl(const Qwen35Config& c, int64_t index) : full(c.full_attention(index)) {
    if (full) self_attn = register_module("self_attn", Qwen35Attention(c));
    else linear_attn = register_module("linear_attn", Qwen35DeltaNet(c));
    mlp = register_module("mlp", Qwen35Mlp(c));
    input_layernorm = register_module("input_layernorm", Qwen35Norm(c.hidden));
    post_attention_layernorm = register_module("post_attention_layernorm", Qwen35Norm(c.hidden));
}

Qwen35TextEncoderImpl::Qwen35TextEncoderImpl(Qwen35Config c) : config(std::move(c)) {
    layers = register_module("layers", torch::nn::ModuleList());
    for (int64_t i = 0; i < config.layers; ++i) layers->push_back(Qwen35Layer(config, i));
    norm = register_module("norm", Qwen35Norm(config.hidden));
}

std::vector<std::pair<std::string, nn::LinearImpl*>> Qwen35TextEncoderImpl::named_linears() {
    std::vector<std::pair<std::string, nn::LinearImpl*>> out;
    for (const auto& item : named_modules("", /*include_self=*/false))
        if (auto* linear = dynamic_cast<nn::LinearImpl*>(item.value().get())) out.emplace_back(item.key(), linear);
    return out;
}

void Qwen35TextEncoderImpl::prepare_quantized_shell() {
    if (config.representation != "I8" && config.representation != "W4A8") return;
    for (std::size_t i = 0; i < layers->size(); ++i) {
        auto layer = layers->ptr<Qwen35LayerImpl>(i);
        std::vector<nn::Linear*> linears{&layer->mlp->gate_proj, &layer->mlp->up_proj, &layer->mlp->down_proj};
        if (layer->full) {
            for (auto* l : {&layer->self_attn->q_proj, &layer->self_attn->k_proj,
                            &layer->self_attn->v_proj, &layer->self_attn->o_proj}) linears.push_back(l);
        } else {
            // in_proj_a / in_proj_b stay dense in every released file.
            for (auto* l : {&layer->linear_attn->in_proj_qkv, &layer->linear_attn->in_proj_z,
                            &layer->linear_attn->out_proj}) linears.push_back(l);
        }
        // W4A8: one fp8 scale per 16 input columns (the released file's group).
        for (auto* linear : linears) shell_linear(*linear, config.representation, 16);
    }
}

void Qwen35TextEncoderImpl::set_embedding_source(std::shared_ptr<const Weights> host) {
    embedding_ = std::move(host);
}

torch::Tensor Qwen35TextEncoderImpl::embed(const std::vector<int64_t>& ids, const plan::Dim& tokens,
                                           torch::Device device, c10::ScalarType dtype) const {
    // (the count stands for the ids: no guard, it decides nothing a plan reads)
    // (a plain exception, never a c10::Error, which a withdrawn job's runner reads as the card's)
    if (tokens.traced_value() != static_cast<int64_t>(ids.size()))
        throw std::logic_error("Qwen3.5 token count differs from its ids");
    // (one path on both sides: the rows gathered on the host, ARRIVING as the stage's inputs (fb::prepared_input:
    //  the plan's meta_input at the token count, the run's upload into its input sites), then the same
    //  dequantisation -- the plan once imitated it with five allocations of its own, which the card's path did not
    //  make in that order or kind: moss_text_encode's run-only residual and its loop stops, 9.6 (c10'))
    if (!embedding_) throw std::logic_error("Qwen3.5 text encoder has no embedding source");
    const auto* table = embedding_->get("embed_tokens.weight");
    if (!table || !table->defined()) throw std::logic_error("Qwen3.5 master has no embedding table");
    const auto vocabulary = fb::weight_sizes(*table).at(0);
    for (const auto id : ids)
        if (id < 0 || id >= vocabulary)
            throw std::invalid_argument("Qwen3.5 token id outside the vocabulary");
    const auto index = torch::from_blob(const_cast<int64_t*>(ids.data()), {static_cast<int64_t>(ids.size())},
                                        torch::TensorOptions().dtype(torch::kInt64));
    auto rows = table->index_select(0, index);
    const plan::Dim hidden(fb::weight_sizes(*table).at(1));
    if (rows.scalar_type() == torch::kInt8) {
        const auto* scale = embedding_->get("embed_tokens.weight_scale");
        if (!scale || !scale->defined()) throw std::logic_error("Qwen3.5 INT8 embedding has no scale");
        auto scales = scale->index_select(0, index);
        // (the gathered scales' sizes: the token count, then the table's own trailing sizes)
        const auto table_sizes = fb::weight_sizes(*scale);
        plan::Shape scale_sizes{tokens};
        for (std::size_t d = 1; d < table_sizes.size(); ++d) scale_sizes.emplace_back(table_sizes[d]);
        // (rows first, then scales: the order both sides' inputs arrive in, fixed by these statements)
        const auto device_rows = fb::prepared_input(rows, device, {tokens, hidden});
        const auto device_scales = fb::prepared_input(scales, device, scale_sizes);
        return int8cr::dequantize_weight(device_rows, device_scales, int8cr::kGroupSize, dtype);
    }
    return fb::prepared_input(rows, device, {tokens, hidden}).to(dtype);
}

torch::Tensor Qwen35TextEncoderImpl::encode(const std::vector<int64_t>& ids, const plan::Dim& tokens,
                                            torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard no_grad;
    if (ids.empty()) throw std::invalid_argument("Qwen3.5 encode needs at least one token");
    auto x = embed(ids, tokens, device, dtype);                           // [T, hidden]

    // Rotary tables for the first `rotary` dims of each head (text-only
    // positions: Qwen3.5's interleaved M-RoPE reduces to plain RoPE).
    torch::Tensor cosine, sine;
    if (device.is_meta()) {
        // (a plan's tables: their sizes; the values are the run's)
        const auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
        cosine = fb::empty({tokens, config.rotary}, options).to(dtype);
        sine = fb::empty({tokens, config.rotary}, options).to(dtype);
    } else {
        const auto half = config.rotary / 2;
        const auto count = tokens.value();
        auto host_cos = torch::empty({count, config.rotary}, torch::TensorOptions().dtype(torch::kFloat32));
        auto host_sin = torch::empty({count, config.rotary}, torch::TensorOptions().dtype(torch::kFloat32));
        float* c = host_cos.data_ptr<float>();
        float* s = host_sin.data_ptr<float>();
        for (int64_t i = 0; i < half; ++i) {
            const float inverse = 1.0f / std::pow(static_cast<float>(config.rope_theta),
                static_cast<float>(2 * i) / static_cast<float>(config.rotary));
            for (int64_t t = 0; t < count; ++t) {
                const float phase = static_cast<float>(t) * inverse;
                c[t * config.rotary + i] = c[t * config.rotary + i + half] = std::cos(phase);
                s[t * config.rotary + i] = s[t * config.rotary + i + half] = std::sin(phase);
            }
        }
        cosine = transfer_prepared_tensor(host_cos, device).to(dtype);
        sine = transfer_prepared_tensor(host_sin, device).to(dtype);
    }

    // (the layer stack: one plan repeat, run_blocks)
    run_blocks(nullptr, 0, layers->size(), [&](std::size_t index) {
        auto layer = layers->ptr<Qwen35LayerImpl>(index);
        auto h = rms_one_plus(x, layer->input_layernorm->weight, config.eps);
        torch::Tensor update;
        if (layer->full) {
            auto& attn = layer->self_attn;
            auto qg = fb::view(attn->q_proj->forward(h), {tokens, config.heads, 2 * config.head_dim});
            auto q = qg.narrow(2, 0, config.head_dim);
            auto gate = fb::reshape(qg.narrow(2, config.head_dim, config.head_dim), {tokens, config.heads * config.head_dim});
            auto k = fb::view(attn->k_proj->forward(h), {tokens, config.kv_heads, config.head_dim});
            auto v = fb::view(attn->v_proj->forward(h), {tokens, config.kv_heads, config.head_dim});
            q = rms_one_plus(q, attn->q_norm->weight, config.eps).transpose(0, 1).unsqueeze(0);   // [1,H,T,D]
            k = rms_one_plus(k, attn->k_norm->weight, config.eps).transpose(0, 1).unsqueeze(0);
            v = v.transpose(0, 1).unsqueeze(0);
            const auto rotary = config.rotary;
            const auto rope = [&](const torch::Tensor& t) {
                auto rot = t.narrow(-1, 0, rotary);
                auto rest = t.narrow(-1, rotary, config.head_dim - rotary);
                return torch::cat({apply_split_half_rope(rot, cosine, sine), rest}, -1);
            };
            q = rope(q);
            k = rope(k);
            auto attended = managed_attention(q, k, v.contiguous(), {}, 0.0, /*causal=*/true, {}, /*gqa=*/true);
            auto merged = fb::reshape(attended.squeeze(0).transpose(0, 1), {tokens, config.heads * config.head_dim});
            update = attn->o_proj->forward(merged * torch::sigmoid(gate));
        } else {
            auto& lin = layer->linear_attn;
            auto qkv = lin->in_proj_qkv->forward(h);                       // [T, conv_channels]
            auto z = lin->in_proj_z->forward(h);                           // [T, Hv*Dv]
            auto ab = torch::cat({lin->in_proj_a->forward(h), lin->in_proj_b->forward(h)}, 1);
            auto conv = moss::causal_conv_silu(qkv, lin->conv1d->weight);
            qkv = torch::Tensor{};
            auto core = moss::gated_delta_prefill(conv, ab.to(torch::kBFloat16).contiguous(), z,
                lin->A_log, lin->dt_bias, lin->norm->weight,
                config.linear_key_heads, config.linear_value_heads, config.eps);
            update = lin->out_proj->forward(core.to(dtype));
        }
        x = x + update;
        h = rms_one_plus(x, layer->post_attention_layernorm->weight, config.eps);
        auto& mlp = layer->mlp;
        x = x + mlp->down_proj->forward(torch::silu(mlp->gate_proj->forward(h)) * mlp->up_proj->forward(h));
    });
    return rms_one_plus(x, norm->weight, config.eps).unsqueeze(0);
}

std::string moss_prompt_template(const std::string& prompt) {
    // transformers' Jinja `content | trim`: Python str.strip() whitespace.
    const auto is_space = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                                                       c == '\v' || c == '\f'; };
    std::size_t begin = 0, end = prompt.size();
    while (begin < end && is_space(static_cast<unsigned char>(prompt[begin]))) ++begin;
    while (end > begin && is_space(static_cast<unsigned char>(prompt[end - 1]))) --end;
    return "<|im_start|>user\n" + prompt.substr(begin, end - begin) +
           "<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

}  // namespace foxburrow
