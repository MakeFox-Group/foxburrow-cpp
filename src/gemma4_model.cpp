#include "foxburrow/rope_ops.hpp"
#include "foxburrow/gemma4_model.hpp"

#include "foxburrow/fused_norm.hpp"
#include "foxburrow/gemma4_gemv.hpp"
#include "foxburrow/gemma4_ops.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/plan_access.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace foxburrow::gemma4 {

namespace {

constexpr int kGroup = 32;
const std::string kLm = "model.language_model.";

[[noreturn]] void refuse(const std::string& what) {
    throw std::runtime_error("gemma4: " + what);
}

template <class T>
void expect(const nlohmann::json& c, const char* key, const T& want) {
    if (!c.contains(key) || c[key].get<T>() != want)
        refuse(std::string("config ") + key + " is not the value this engine implements");
}

using ops::linear;
using ops::rms_norm;
using ops::rope;

Linear take_linear(std::map<std::string, torch::Tensor>& t, const std::string& base, std::int64_t out, std::int64_t in) {
    Linear l;
    l.out = out;
    l.in = in;
    if (const auto packed = t.find(base + ".weight_packed"); packed != t.end()) {
        const auto scale = t.find(base + ".weight_scale");
        const auto shape = t.find(base + ".weight_shape");
        if (scale == t.end() || shape == t.end()) refuse("incomplete int4 tensor " + base);
        const auto s = shape->second.to(torch::kCPU);
        if (s.numel() != 2 || s[0].item<std::int64_t>() != out || s[1].item<std::int64_t>() != in)
            refuse("unexpected shape for " + base);
        if (packed->second.sizes() != torch::IntArrayRef({out, in / 8}) || packed->second.scalar_type() != torch::kInt32
            || scale->second.sizes() != torch::IntArrayRef({out, in / kGroup}) || scale->second.scalar_type() != torch::kBFloat16)
            refuse("unexpected int4 layout for " + base);
        l.packed = packed->second;
        l.scales = scale->second;
        t.erase(packed);
        t.erase(base + ".weight_scale");
        t.erase(base + ".weight_shape");
        return l;
    }
    const auto dense = t.find(base + ".weight");
    if (dense == t.end()) refuse("missing weight " + base);
    if (dense->second.sizes() != torch::IntArrayRef({out, in}) || dense->second.scalar_type() != torch::kBFloat16)
        refuse("unexpected bf16 layout for " + base);
    l.dense = dense->second;
    t.erase(dense);
    return l;
}

torch::Tensor take(std::map<std::string, torch::Tensor>& t, const std::string& key, torch::IntArrayRef shape) {
    const auto found = t.find(key);
    if (found == t.end()) refuse("missing tensor " + key);
    if (found->second.sizes() != shape) refuse("unexpected shape for " + key);
    auto value = found->second;
    t.erase(found);
    return value;
}

}  // namespace

TextConfig TextConfig::from_checkpoint(const std::filesystem::path& dir) {
    std::ifstream in(dir / "config.json");
    if (!in) refuse("cannot read " + (dir / "config.json").string());
    const auto root = nlohmann::json::parse(in);
    const auto& c = root.at("text_config");
    TextConfig t;
    expect(c, "hidden_size", t.hidden);
    expect(c, "num_hidden_layers", t.layers);
    expect(c, "num_attention_heads", t.heads);
    expect(c, "num_key_value_heads", t.sliding_kv_heads);
    expect(c, "head_dim", t.sliding_head_dim);
    expect(c, "num_global_key_value_heads", t.global_kv_heads);
    expect(c, "global_head_dim", t.global_head_dim);
    expect(c, "sliding_window", t.window);
    expect(c, "intermediate_size", t.dense_intermediate);
    expect(c, "num_experts", t.experts);
    expect(c, "moe_intermediate_size", t.expert_intermediate);
    expect(c, "top_k_experts", t.top_k);
    expect(c, "vocab_size", t.vocab);
    expect(c, "attention_k_eq_v", true);
    expect(c, "enable_moe_block", true);
    expect(c, "attention_bias", false);
    expect(c, "hidden_size_per_layer_input", 0);
    expect(c, "num_kv_shared_layers", 0);
    expect(c, "use_double_wide_mlp", false);
    expect(c, "tie_word_embeddings", true);
    expect(c, "hidden_activation", std::string("gelu_pytorch_tanh"));
    if (c.at("rms_norm_eps").get<double>() != t.rms_eps || c.at("final_logit_softcapping").get<double>() != t.final_softcap)
        refuse("config norm epsilon or soft-cap differs");
    const auto& rope = c.at("rope_parameters");
    if (rope.at("sliding_attention").at("rope_type") != "default"
        || rope.at("sliding_attention").at("rope_theta").get<double>() != t.sliding_theta
        || rope.at("full_attention").at("rope_type") != "proportional"
        || rope.at("full_attention").at("rope_theta").get<double>() != t.global_theta
        || rope.at("full_attention").at("partial_rotary_factor").get<double>() != t.global_rotary_fraction)
        refuse("config RoPE differs");
    const auto& types = c.at("layer_types");
    if (static_cast<int>(types.size()) != t.layers) refuse("config layer_types length");
    for (const auto& type : types) {
        if (type == "full_attention") t.global_layer.push_back(true);
        else if (type == "sliding_attention") t.global_layer.push_back(false);
        else refuse("config layer type " + type.get<std::string>());
    }
    return t;
}

std::size_t Linear::bytes() const {
    auto n = [](const torch::Tensor& x) { return x.defined() ? static_cast<std::size_t>(x.nbytes()) : std::size_t{0}; };
    return n(packed) + n(scales) + n(dense);
}

std::size_t Weights::device_bytes() const {
    auto n = [](const torch::Tensor& x) { return x.defined() ? static_cast<std::size_t>(x.nbytes()) : std::size_t{0}; };
    std::size_t total = embed.bytes() + n(final_norm) + n(vision_projection);
    for (const auto& l : layers) {
        total += l.q.bytes() + l.k.bytes() + l.v.bytes() + l.o.bytes() + l.gate.bytes() + l.up.bytes() + l.down.bytes();
        for (const auto* x : {&l.q_norm, &l.k_norm, &l.input_norm, &l.post_attention_norm, &l.pre_ffw_norm,
                              &l.post_ffw_norm, &l.post_ffw_norm_1, &l.pre_ffw_norm_2, &l.post_ffw_norm_2,
                              &l.router_proj, &l.router_scale, &l.per_expert_scale, &l.experts_gate_up_packed,
                              &l.experts_gate_up_scales, &l.experts_down_packed, &l.experts_down_scales})
            total += n(*x);
    }
    return total;
}

torch::Tensor dequantize_int4(const torch::Tensor& packed, const torch::Tensor& scales) {
    if (packed.is_cuda() && scales.scalar_type() == torch::kBFloat16 && scales.device() == packed.device())
        return dequantize_int4_cuda(packed.contiguous(), scales.contiguous());
    return dequantize_int4_reference(packed, scales);
}

torch::Tensor dequantize_int4_reference(const torch::Tensor& packed, const torch::Tensor& scales) {
    const auto shifts = torch::arange(0, 32, 4, packed.options());
    const auto nibbles = packed.unsqueeze(-1).bitwise_right_shift(shifts).bitwise_and(0xF);   // [..., in/8, 8]
    auto sizes = packed.sizes().vec();
    const auto in = sizes.back() * 8;
    auto grouped_sizes = sizes;
    grouped_sizes.back() = in / kGroup;
    grouped_sizes.push_back(kGroup);
    const auto q = nibbles.reshape(grouped_sizes).to(torch::kFloat32) - 8.0f;
    sizes.back() = in;
    return (q * scales.to(torch::kFloat32).unsqueeze(-1)).reshape(sizes).to(torch::kBFloat16);
}

Q4Result quantize_q4_0_grid(const torch::Tensor& weight) {
    if (weight.dim() != 2 || weight.size(1) % kGroup != 0) refuse("q4_0 conversion needs [out, 32k]");
    const auto out = weight.size(0), in = weight.size(1);
    Q4Result result;
    result.packed = torch::empty({out, in / 8}, weight.options().dtype(torch::kInt32));
    result.scales = torch::empty({out, in / kGroup}, weight.options().dtype(torch::kBFloat16));
    const auto shifts = torch::arange(0, 32, 4, weight.options().dtype(torch::kInt32));
    constexpr std::int64_t kRows = 8192;   // bounds the fp32 temporaries
    for (std::int64_t r0 = 0; r0 < out; r0 += kRows) {
        const auto rows = std::min(kRows, out - r0);
        const auto g = weight.narrow(0, r0, rows).to(torch::kFloat32).reshape({rows, in / kGroup, kGroup});
        const auto am = g.abs().amax(-1, true);
        auto best_s = torch::zeros_like(am);
        auto found = torch::zeros_like(am, torch::kBool);
        for (int k = 1; k <= 8; ++k) {
            const auto s = am / static_cast<double>(k);
            const auto q = torch::round(g / s.clamp_min(1e-30));
            const auto fits = (g - q * s).abs().le(0.06 * s + 1e-12).all(-1, true)
                .logical_and(q.amin(-1, true).ge(-8)).logical_and(q.amax(-1, true).le(7));
            const auto take = fits.logical_and(found.logical_not());
            best_s = torch::where(take, s, best_s);
            found = found.logical_or(fits);
        }
        const auto m = torch::gather(g, -1, g.abs().argmax(-1, true));
        auto d = torch::where(found, best_s, m / -8.0);
        const auto inv = torch::where(d.ne(0), 1.0 / d, torch::zeros_like(d));
        const auto qf = torch::clamp(torch::round(g * inv), -8, 7);
        const auto qq = (qf * qf).sum(-1, true);
        const auto s_ls = torch::where(qq.gt(0), (qf * g).sum(-1, true) / qq.clamp_min(1), d);
        d = torch::where(found, s_ls, d);
        const auto unsigned_q = (qf.to(torch::kInt8).reshape({rows, in}).to(torch::kInt32) + 8).reshape({rows, in / 8, 8});
        result.packed.narrow(0, r0, rows).copy_(unsigned_q.bitwise_left_shift(shifts).sum(2, false, torch::kInt32));
        result.scales.narrow(0, r0, rows).copy_(d.squeeze(-1).to(torch::kBFloat16));
        result.groups += found.numel();
        result.on_grid += found.sum().item<std::int64_t>();
    }
    return result;
}

Weights load_gemma4_weights_direct(const std::filesystem::path& dir, torch::Device device) {
    Weights w;
    w.config = TextConfig::from_checkpoint(dir);
    const auto& c = w.config;

    std::ifstream index_in(dir / "model.safetensors.index.json");
    if (!index_in) refuse("cannot read the safetensors index");
    const auto index = nlohmann::json::parse(index_in).at("weight_map");
    std::set<std::string> shards;
    for (auto it = index.begin(); it != index.end(); ++it) shards.insert(it.value().get<std::string>());

    // Every language-model tensor, on the card; expert tensors go straight
    // into their stacks so no per-expert tensor stays allocated.
    std::map<std::string, torch::Tensor> t;
    w.layers.resize(static_cast<std::size_t>(c.layers));
    const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
    const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    const std::int64_t E = c.experts, I = c.expert_intermediate, H = c.hidden;
    for (auto& layer : w.layers) {
        layer.experts_gate_up_packed = torch::empty({E, 2 * I, H / 8}, i32);
        layer.experts_gate_up_scales = torch::empty({E, 2 * I, H / kGroup}, bf16);
        layer.experts_down_packed = torch::empty({E, H, I / 8}, i32);
        layer.experts_down_scales = torch::empty({E, H, I / kGroup}, bf16);
    }
    std::vector<std::int64_t> expert_parts(static_cast<std::size_t>(c.layers), 0);
    for (const auto& shard : shards) {
        spdlog::info("gemma4: reading {}", shard);
        auto file = SafetensorsFile::open(dir / shard);
        for (const auto& key : file->keys()) {
            if (key.rfind(kLm, 0) != 0) {
                if (key == "model.embed_vision.embedding_projection.weight")
                    w.vision_projection = file->materialize(key).to(device);
                continue;   // the vision tower runs on EMBED cards
            }
            const auto name = key.substr(kLm.size());
            // layers.L.experts.E.{gate,up,down}_proj.weight_{packed,scale,shape}
            if (name.rfind("layers.", 0) == 0 && name.find(".experts.") != std::string::npos) {
                std::size_t layer = 0, expert = 0;
                char proj[8] = {}, part[8] = {};
                if (std::sscanf(name.c_str(), "layers.%zu.experts.%zu.%7[a-z]_proj.weight_%7[a-z]", &layer, &expert, proj, part) != 4
                    || layer >= w.layers.size() || static_cast<std::int64_t>(expert) >= E)
                    refuse("unexpected expert tensor " + key);
                const std::string p = proj, kind = part;
                if (kind == "shape") continue;
                auto value = file->materialize(key).to(device);
                auto& L = w.layers[layer];
                const auto e = static_cast<std::int64_t>(expert);
                torch::Tensor dst;
                if (p == "gate" || p == "up") {
                    const auto rows = (p == "gate") ? 0 : I;
                    dst = (kind == "packed" ? L.experts_gate_up_packed : L.experts_gate_up_scales)[e].narrow(0, rows, I);
                } else if (p == "down") {
                    dst = (kind == "packed" ? L.experts_down_packed : L.experts_down_scales)[e];
                } else {
                    refuse("unexpected expert tensor " + key);
                }
                if (dst.sizes() != value.sizes() || dst.scalar_type() != value.scalar_type()
                    || value.size(0) % kExpertTileRows != 0 || (value.size(1) * (kind == "packed" ? 8 : 32)) % 64 != 0)
                    refuse("unexpected expert layout " + key);
                // (gate, up and down each a whole number of 16-row blocks: each
                // part goes into the expert layout on its own)
                dst.copy_(to_expert_layout(value));
                ++expert_parts[layer];
                continue;
            }
            // The projections held stacked (q, k, v; gate, up: see Layer) wait
            // on the host, copied out of the shard, until their stack is built
            // below: each stack reaches the card in one piece, and no freed
            // projection is left as a gap between the tensors that stay.
            const bool stacked_later = name.rfind("layers.", 0) == 0
                && (name.find(".self_attn.q_proj.weight_") != std::string::npos
                    || name.find(".self_attn.k_proj.weight_") != std::string::npos
                    || name.find(".self_attn.v_proj.weight_") != std::string::npos
                    || name.find(".mlp.gate_proj.weight_") != std::string::npos
                    || name.find(".mlp.up_proj.weight_") != std::string::npos);
            t.emplace(name, stacked_later ? file->materialize(key).clone() : file->materialize(key).to(device));
        }
    }
    for (std::size_t l = 0; l < w.layers.size(); ++l) {
        if (expert_parts[l] != E * 6) refuse("incomplete experts in layer " + std::to_string(l));
    }

    {
        const auto embed = take(t, "embed_tokens.weight", {c.vocab, H});
        auto q = quantize_q4_0_grid(embed);
        spdlog::info("gemma4: embedding on the int4 grid: {} of {} groups ({:.3f}%)",
                     q.on_grid, q.groups, 100.0 * static_cast<double>(q.on_grid) / static_cast<double>(q.groups));
        w.embed.packed = q.packed;
        w.embed.scales = q.scales;
        w.embed.out = c.vocab;
        w.embed.in = H;
    }
    w.final_norm = take(t, "norm.weight", {H});
    for (int l = 0; l < c.layers; ++l) {
        auto& L = w.layers[static_cast<std::size_t>(l)];
        const std::string p = "layers." + std::to_string(l) + ".";
        L.global = c.global_layer[static_cast<std::size_t>(l)];
        const std::int64_t D = L.global ? c.global_head_dim : c.sliding_head_dim;
        const std::int64_t kvh = L.global ? c.global_kv_heads : c.sliding_kv_heads;
        L.q = take_linear(t, p + "self_attn.q_proj", c.heads * D, H);
        L.k = take_linear(t, p + "self_attn.k_proj", kvh * D, H);
        if (!L.global) L.v = take_linear(t, p + "self_attn.v_proj", kvh * D, H);
        L.o = take_linear(t, p + "self_attn.o_proj", H, c.heads * D);
        L.q_norm = take(t, p + "self_attn.q_norm.weight", {D});
        L.k_norm = take(t, p + "self_attn.k_norm.weight", {D});
        L.input_norm = take(t, p + "input_layernorm.weight", {H});
        L.post_attention_norm = take(t, p + "post_attention_layernorm.weight", {H});
        L.pre_ffw_norm = take(t, p + "pre_feedforward_layernorm.weight", {H});
        L.post_ffw_norm = take(t, p + "post_feedforward_layernorm.weight", {H});
        L.post_ffw_norm_1 = take(t, p + "post_feedforward_layernorm_1.weight", {H});
        L.pre_ffw_norm_2 = take(t, p + "pre_feedforward_layernorm_2.weight", {H});
        L.post_ffw_norm_2 = take(t, p + "post_feedforward_layernorm_2.weight", {H});
        L.gate = take_linear(t, p + "mlp.gate_proj", c.dense_intermediate, H);
        L.up = take_linear(t, p + "mlp.up_proj", c.dense_intermediate, H);
        L.down = take_linear(t, p + "mlp.down_proj", H, c.dense_intermediate);
        // (q, k, v and gate, up each read one input: held stacked, see Layer)
        // (their int4 tensors are still on the host: stacked there, then moved
        // to the card once; a set not all int4 is moved part by part)
        const auto stack = [&device](std::initializer_list<Linear*> parts) {
            Linear s;
            bool all_int4 = true;
            for (const auto* l : parts) all_int4 = all_int4 && l->int4();
            if (!all_int4) {
                for (auto* l : parts) {
                    if (!l->int4()) continue;
                    l->packed = l->packed.to(device);
                    l->scales = l->scales.to(device);
                }
                return s;
            }
            std::vector<torch::Tensor> packed, scales;
            for (const auto* l : parts) {
                packed.push_back(l->packed);
                scales.push_back(l->scales);
                s.out += l->out;
            }
            s.in = (*parts.begin())->in;
            s.packed = torch::cat(packed, 0).to(device);
            s.scales = torch::cat(scales, 0).to(device);
            std::int64_t row = 0;
            for (auto* l : parts) {
                l->packed = s.packed.narrow(0, row, l->out);
                l->scales = s.scales.narrow(0, row, l->out);
                row += l->out;
            }
            return s;
        };
        L.qkv = L.global ? stack({&L.q, &L.k}) : stack({&L.q, &L.k, &L.v});
        L.gate_up = stack({&L.gate, &L.up});
        L.router_proj = take(t, p + "router.proj.weight", {E, H});
        L.router_scale = take(t, p + "router.scale", {H});
        L.per_expert_scale = take(t, p + "router.per_expert_scale", {E});
        L.layer_scalar = take(t, p + "layer_scalar", {1}).to(torch::kFloat32).item<float>();
    }
    if (!t.empty()) refuse("unused checkpoint tensor " + t.begin()->first);
    if (!w.vision_projection.defined() || w.vision_projection.sizes() != torch::IntArrayRef({H, 1152}))
        refuse("missing or unexpected vision projection");
    return w;
}

ReferenceModel::ReferenceModel(const Weights& weights) : w_(weights) {
    sliding_inv_freq_ = ops::sliding_inv_freq(w_.config, w_.final_norm.device());
    global_inv_freq_ = ops::global_inv_freq(w_.config, w_.final_norm.device());
}

ReferenceCache ReferenceModel::new_cache(std::int64_t capacity) const {
    const auto& c = w_.config;
    ReferenceCache cache;
    cache.capacity = capacity;
    const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(w_.final_norm.device());
    for (const auto& L : w_.layers) {
        const std::int64_t D = L.global ? c.global_head_dim : c.sliding_head_dim;
        const std::int64_t kvh = L.global ? c.global_kv_heads : c.sliding_kv_heads;
        cache.k.push_back(torch::empty({capacity, kvh, D}, bf16));
        cache.v.push_back(torch::empty({capacity, kvh, D}, bf16));
    }
    return cache;
}

torch::Tensor ReferenceModel::embed(std::span<const std::int32_t> ids) const {
    const auto index = torch::tensor(std::vector<std::int64_t>(ids.begin(), ids.end()), torch::kInt64);
    return ops::embed(w_, index.to(w_.final_norm.device()));
}

torch::Tensor ReferenceModel::attention(const Layer& L, std::size_t index, const torch::Tensor& x,
                                        ReferenceCache& cache, std::int64_t start) const {
    const auto& c = w_.config;
    const std::int64_t T = x.size(0);
    const std::int64_t D = L.global ? c.global_head_dim : c.sliding_head_dim;
    const std::int64_t kvh = L.global ? c.global_kv_heads : c.sliding_kv_heads;
    const auto& inv_freq = L.global ? global_inv_freq_ : sliding_inv_freq_;
    const auto positions = torch::arange(start, start + T, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));

    auto q = rope(rms_norm(linear(x, L.q).view({T, c.heads, D}), L.q_norm, c.rms_eps), positions, inv_freq);
    const auto t = linear(x, L.k).view({T, kvh, D});
    const auto k = rope(rms_norm(t, L.k_norm, c.rms_eps), positions, inv_freq);
    const auto v = rms_norm(L.global ? t : linear(x, L.v).view({T, kvh, D}), torch::Tensor(), c.rms_eps);
    if (start + T > cache.capacity) refuse("reference cache capacity exceeded");
    cache.k[index].narrow(0, start, T).copy_(k);
    cache.v[index].narrow(0, start, T).copy_(v);

    const std::int64_t S = start + T;
    const auto keys = cache.k[index].narrow(0, 0, S).to(torch::kFloat32).repeat_interleave(c.heads / kvh, 1);   // [S, H, D]
    const auto values = cache.v[index].narrow(0, 0, S).to(torch::kFloat32).repeat_interleave(c.heads / kvh, 1);
    const auto key_pos = torch::arange(S, positions.options());
    auto out = torch::empty({T, c.heads, D}, x.options());
    constexpr std::int64_t kChunk = 1024;   // bounds the [heads, chunk, S] score matrix
    for (std::int64_t t0 = 0; t0 < T; t0 += kChunk) {
        const auto n = std::min(kChunk, T - t0);
        const auto qc = q.narrow(0, t0, n).to(torch::kFloat32);
        auto scores = torch::einsum("thd,shd->hts", {qc, keys});   // scaling 1.0: q/k norms replace 1/sqrt(d)
        const auto qpos = positions.narrow(0, t0, n).unsqueeze(1);
        auto allowed = key_pos.unsqueeze(0).le(qpos);
        if (!L.global) allowed = allowed.logical_and((qpos - key_pos.unsqueeze(0)).lt(c.window));
        scores = scores.masked_fill(allowed.logical_not().unsqueeze(0), -std::numeric_limits<float>::infinity());
        const auto probs = torch::softmax(scores, -1);
        out.narrow(0, t0, n).copy_(torch::einsum("hts,shd->thd", {probs, values}));
    }
    return linear(out.reshape({T, c.heads * D}), L.o);
}

namespace ops {

torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
    // One fused kernel on the card (fp32 accumulation, the weight multiplied
    // directly): the same arithmetic as the op chain below, in one launch.
    // On the meta device too, so a planning replay allocates what the card does.
    if (x.is_cuda() || x.is_meta()) return fused::rms_norm_w_fused(x.contiguous(), weight, eps);
    auto xf = x.to(torch::kFloat32);
    auto y = xf * torch::pow(xf.pow(2).mean(-1, true) + eps, -0.5);
    if (weight.defined()) y = y * weight.to(torch::kFloat32);
    return y.to(x.scalar_type());
}

torch::Tensor linear(const torch::Tensor& x, const Linear& l, bool fast) {
    if (fast && l.int4() && x.dim() == 2 && x.size(0) <= kGemvChunkTokens) {
        const auto xc = x.contiguous();
        if (xc.size(0) <= kGemvWideTokens) return int4_gemv(xc, l.packed, l.scales);
        std::vector<torch::Tensor> parts;
        for (std::int64_t r = 0; r < xc.size(0); r += kGemvWideTokens)
            parts.push_back(int4_gemv(xc.narrow(0, r, std::min(kGemvWideTokens, xc.size(0) - r)), l.packed, l.scales));
        return torch::cat(parts, 0);
    }
    // (a bf16 matrix and a decode step's few tokens: a GEMV that reads it at
    // the card's rate, where cuBLAS's GEMM read it at 570 GB/s)
    if (fast && !l.int4() && bf16_gemv_fits(x, l.dense)) return bf16_gemv(x, l.dense);
    return fb::matmul(x, (l.int4() ? dequantize_int4(l.packed, l.scales) : l.dense).t());
}

torch::Tensor rope(const torch::Tensor& x, const torch::Tensor& positions, const torch::Tensor& inv_freq) {
    const auto freqs = positions.to(torch::kFloat32).unsqueeze(1) * inv_freq.unsqueeze(0);   // [T, D/2]
    const auto emb = torch::cat({freqs, freqs}, -1).unsqueeze(1);                            // [T, 1, D]
    const auto xf = x.to(torch::kFloat32);
    const auto cos = emb.cos();
    const auto sin = emb.sin();
    return apply_split_half_rope(xf, cos, sin).to(x.scalar_type());
}

torch::Tensor sliding_inv_freq(const TextConfig& c, torch::Device device) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    return 1.0 / torch::pow(c.sliding_theta, torch::arange(0, c.sliding_head_dim, 2, f32) / static_cast<double>(c.sliding_head_dim));
}

torch::Tensor global_inv_freq(const TextConfig& c, torch::Device device) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const double gd = c.global_head_dim;
    // "Proportional": only the first fraction of the frequency pairs rotate,
    // with exponents over the full head width; the rest have frequency 0.
    const auto rotated = static_cast<std::int64_t>(c.global_rotary_fraction * gd / 2);
    auto inv = torch::zeros({c.global_head_dim / 2}, f32);
    inv.narrow(0, 0, rotated).copy_(1.0 / torch::pow(c.global_theta, torch::arange(0, 2 * rotated, 2, f32) / gd));
    return inv;
}

torch::Tensor embed(const Weights& w, const torch::Tensor& ids) {
    const auto rows = dequantize_int4(w.embed.packed.index_select(0, ids), w.embed.scales.index_select(0, ids));
    // sqrt(hidden), rounded to the weight dtype first, as the reference does
    // (53.0 for 2816). A scalar, not a tensor: no host-to-card copy, so the
    // step can be captured in a CUDA graph.
    const double scale = static_cast<float>(c10::BFloat16(static_cast<float>(std::sqrt(static_cast<double>(w.config.hidden)))));
    return rows * scale;
}

torch::Tensor routed_experts(const Weights& w, const Layer& L, const torch::Tensor& residual, const torch::Tensor& u, bool fast,
                             const torch::Tensor& routed, const torch::Tensor& live, const ExpertScratch* scratch) {
    const auto& c = w.config;
    // Router, in the reference's dtypes: bf16 through the projection, fp32
    // from the softmax on (a flipped top-8 choice is the error that matters).
    // Few tokens on the card: the same arithmetic in two launches, the first
    // a projection alone when the input is made already.
    torch::Tensor top_w, top_i;
    if (fast && residual.is_cuda() && residual.size(0) <= kGemvChunkTokens
        && router_few_fits(c.experts, c.top_k, c.hidden)) {
        std::tie(top_i, top_w) = routed.defined()
            ? router_routed(routed.contiguous(), L.router_proj, L.per_expert_scale, static_cast<int>(c.top_k))
            : router_few(residual.contiguous(), L.router_scale, L.router_proj, L.per_expert_scale,
                         static_cast<int>(c.top_k), c.rms_eps);
    } else {
        const auto normed = rms_norm(residual, torch::Tensor(), c.rms_eps) * L.router_scale
                          * (1.0 / std::sqrt(static_cast<double>(c.hidden)));
        const auto probs = torch::softmax(fb::matmul(normed, L.router_proj.t()).to(torch::kFloat32), -1);
        std::tie(top_w, top_i) = fb::topk(probs, c.top_k, -1);   // (a traceable forward: the planned topk)
        top_w = top_w / top_w.sum(-1, true);
        top_w = top_w * L.per_expert_scale.index_select(0, top_i.reshape(-1)).reshape(top_i.sizes()).to(torch::kFloat32);
    }

    if (fast && residual.size(0) <= kGemvChunkTokens) {
        // Few tokens: on the card, no host round trip; from kExpertsTcFrom
        // tokens on by expert on the tensor cores (each routed expert's
        // weights read once, not once a pair), or else every (token, slot)
        // pair.
        const auto uc = u.contiguous(), ic = top_i.contiguous(), wc = top_w.contiguous();
        if (uc.size(0) >= kExpertsTcFrom && uc.size(0) <= kExpertsTcTokens && L.experts_gate_up_packed.size(0) <= 256
            && ic.size(1) <= 8
            && reinterpret_cast<std::uintptr_t>(uc.data_ptr()) % 16 == 0)
            return int4_experts_tc(uc, ic, wc, L.experts_gate_up_packed, L.experts_gate_up_scales,
                                   L.experts_down_packed, L.experts_down_scales, live, 0);
        std::vector<torch::Tensor> parts;
        for (std::int64_t r = 0; r < uc.size(0); r += kGemvMaxTokens) {
            const auto n = std::min(kGemvMaxTokens, uc.size(0) - r);
            parts.push_back(int4_experts(uc.narrow(0, r, n), ic.narrow(0, r, n), wc.narrow(0, r, n),
                                         L.experts_gate_up_packed, L.experts_gate_up_scales,
                                         L.experts_down_packed, L.experts_down_scales, live, r));
        }
        return parts.size() == 1 ? parts[0] : torch::cat(parts, 0);
    }
    // A prompt chunk: one grouped GEMM per projection, routed on the card.
    if (fast && residual.is_cuda() && int4_experts_grouped_fits(c.hidden, c.expert_intermediate))
        return int4_experts_grouped(u.contiguous(), top_i.contiguous(), top_w.contiguous(),
                                    L.experts_gate_up_packed, L.experts_gate_up_scales,
                                    L.experts_down_packed, L.experts_down_scales, scratch);
    auto out = torch::zeros({residual.size(0), residual.size(1)}, residual.options().dtype(torch::kFloat32));
    const auto flat = top_i.reshape(-1).to(torch::kCPU);
    const auto* chosen = flat.data_ptr<std::int64_t>();
    std::vector<std::vector<std::int64_t>> slots(static_cast<std::size_t>(c.experts));
    // (an id outside [0, E) is no expert's: its slot adds nothing, as in the kernels)
    for (std::int64_t i = 0; i < flat.numel(); ++i)
        if (chosen[i] >= 0 && chosen[i] < c.experts) slots[static_cast<std::size_t>(chosen[i])].push_back(i);
    const std::int64_t I = c.expert_intermediate;
    for (std::int64_t e = 0; e < c.experts; ++e) {
        const auto& s = slots[static_cast<std::size_t>(e)];
        if (s.empty()) continue;
        const auto slot = torch::tensor(s, torch::kInt64).to(residual.device());
        const auto token = slot.floor_divide(c.top_k);
        // (each expert's rows out of the expert layout first)
        const auto gate_up = fb::matmul(u.index_select(0, token),
            dequantize_int4(from_expert_layout(L.experts_gate_up_packed[e]), from_expert_layout(L.experts_gate_up_scales[e])).t());
        const auto h = torch::gelu(gate_up.narrow(1, 0, I), "tanh") * gate_up.narrow(1, I, I);
        const auto y = fb::matmul(
            h, dequantize_int4(from_expert_layout(L.experts_down_packed[e]), from_expert_layout(L.experts_down_scales[e])).t());
        out.index_add_(0, token, y.to(torch::kFloat32) * top_w.reshape(-1).index_select(0, slot).unsqueeze(1));
    }
    return out.to(residual.scalar_type());
}

std::optional<std::vector<torch::Tensor>> linear_parts(const torch::Tensor& x, const Linear& stacked,
                                                       const std::vector<std::int64_t>& sizes) {
    if (!stacked.int4() || !x.is_cuda() || x.dim() != 2 || x.size(0) < 1 || x.size(0) > kGemvChunkTokens)
        return std::nullopt;
    const auto xc = x.contiguous();
    if (xc.size(0) <= kGemvWideTokens) return int4_gemv_split(xc, stacked.packed, stacked.scales, sizes);
    // (in slices of kGemvWideTokens rows, as linear does, each part joined)
    std::vector<std::vector<torch::Tensor>> slices(sizes.size());
    for (std::int64_t r = 0; r < xc.size(0); r += kGemvWideTokens) {
        auto parts = int4_gemv_split(xc.narrow(0, r, std::min(kGemvWideTokens, xc.size(0) - r)), stacked.packed,
                                     stacked.scales, sizes);
        for (std::size_t p = 0; p < parts.size(); ++p) slices[p].push_back(std::move(parts[p]));
    }
    std::vector<torch::Tensor> out;
    for (auto& s : slices) out.push_back(torch::cat(s, 0));
    return out;
}

torch::Tensor dense_mlp(const Layer& L, const torch::Tensor& m, bool fast) {
    // Few tokens on the card: gate and up in one launch over their stacked
    // rows, GELU times up in one more (matching the ops below: the engine
    // check compares them bit for bit).
    if (fast) {
        if (const auto parts = linear_parts(m, L.gate_up, {L.gate.out, L.up.out}))
            return linear(gelu_tanh_mul((*parts)[0], (*parts)[1]), L.down, fast);
    }
    return linear(torch::gelu(linear(m, L.gate, fast), "tanh") * linear(m, L.up, fast), L.down, fast);
}

torch::Tensor feed_forward(const Weights& w, const Layer& L, const torch::Tensor& residual, bool fast) {
    const auto& c = w.config;
    const auto m = rms_norm(residual, L.pre_ffw_norm, c.rms_eps);
    const auto u = rms_norm(residual, L.pre_ffw_norm_2, c.rms_eps);
    // The dense MLP and the experts run side by side on the same residual.
    const auto mixed = rms_norm(dense_mlp(L, m, fast), L.post_ffw_norm_1, c.rms_eps)
                     + rms_norm(routed_experts(w, L, residual, u, fast), L.post_ffw_norm_2, c.rms_eps);
    return rms_norm(mixed, L.post_ffw_norm, c.rms_eps);
}

torch::Tensor logits(const Weights& w, const torch::Tensor& hidden) {
    const auto& c = w.config;
    // A step whose prompt chunks all end mid-prompt samples nothing.
    if (hidden.size(0) == 0) return torch::empty({0, c.vocab}, hidden.options().dtype(torch::kFloat32));
    // A few rows (decode): the int4 table read once a slice of
    // kGemvWideTokens rows, in registers. (Past 16 rows these went to the
    // dequantised path below: the whole table widened to fp32 a step.)
    if (hidden.is_cuda() && hidden.size(0) <= kGemvChunkTokens) {
        const auto h = hidden.to(torch::kBFloat16).contiguous();
        torch::Tensor out;
        if (h.size(0) <= kGemvWideTokens) {
            out = int4_gemv(h, w.embed.packed, w.embed.scales, true);
        } else {
            std::vector<torch::Tensor> parts;
            for (std::int64_t r = 0; r < h.size(0); r += kGemvWideTokens)
                parts.push_back(int4_gemv(h.narrow(0, r, std::min(kGemvWideTokens, h.size(0) - r)), w.embed.packed,
                                          w.embed.scales, true));
            out = torch::cat(parts, 0);
        }
        return torch::tanh(out / c.final_softcap) * c.final_softcap;
    }
    auto out = torch::empty({hidden.size(0), c.vocab}, hidden.options().dtype(torch::kFloat32));
    const auto h = hidden.to(torch::kFloat32);
    constexpr std::int64_t kRows = 16384;   // bounds the dequantised slice of the head
    for (std::int64_t r0 = 0; r0 < c.vocab; r0 += kRows) {
        const auto rows = std::min(kRows, static_cast<std::int64_t>(c.vocab) - r0);
        const auto weight = dequantize_int4(w.embed.packed.narrow(0, r0, rows), w.embed.scales.narrow(0, r0, rows));
        out.narrow(1, r0, rows).copy_(fb::matmul(h, weight.to(torch::kFloat32).t()));
    }
    return torch::tanh(out / c.final_softcap) * c.final_softcap;
}

}  // namespace ops

torch::Tensor ReferenceModel::forward(std::span<const std::int32_t> ids, ReferenceCache& cache, bool want_logits) const {
    torch::NoGradGuard no_grad;
    const auto& c = w_.config;
    const std::int64_t start = cache.length;
    auto x = embed(ids);
    for (std::size_t l = 0; l < w_.layers.size(); ++l) {
        const auto& L = w_.layers[l];
        auto residual = x;
        auto h = attention(L, l, rms_norm(x, L.input_norm, c.rms_eps), cache, start);
        x = residual + rms_norm(h, L.post_attention_norm, c.rms_eps);

        residual = x;
        x = (residual + ops::feed_forward(w_, L, residual)) * static_cast<double>(L.layer_scalar);
        if (trace_) trace_->push_back(x);
    }
    cache.length = start + static_cast<std::int64_t>(ids.size());
    const auto hidden = rms_norm(x, w_.final_norm, c.rms_eps);
    return want_logits ? logits(hidden) : hidden;
}

torch::Tensor ReferenceModel::logits(const torch::Tensor& hidden) const {
    torch::NoGradGuard no_grad;
    return ops::logits(w_, hidden);
}

}  // namespace foxburrow::gemma4
