#include "foxburrow/rope_ops.hpp"
#include "foxburrow/block_prefetcher.hpp"   // run_blocks: the layer stack as a plan repeat
#include "foxburrow/weights.hpp"
#include "foxburrow/shape_module_construction.hpp"
#include "foxburrow/attention_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/gemma3_encoder.hpp"
#include "foxburrow/plan_access.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient
#include "foxburrow/nvfp4.hpp"
#include "foxburrow/nvfp4_native.hpp"
#include "foxburrow/pinned_staging.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ScalarOps.h>

#include "foxburrow/gemma3_tokenizer.hpp"

#include <spdlog/spdlog.h>

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
torch::Tensor Gemma3NormImpl::forward(const torch::Tensor& x) {
    const auto dt = x.scalar_type();
    auto x32 = x.to(torch::kFloat32);
    auto r = torch::rsqrt(reduce_tensor(x32.pow(2).contiguous(), fb::rank(x) - 1, Fp32Reduction::Mean, true) + eps_);
    // (1 + w), not w — see the header. The gain is applied in fp32 so a
    // near-cancelling (1 + w) does not lose bits in bf16.
    return (x32 * r * (1.0 + weight.to(torch::kFloat32))).to(dt);
}

// ---------------------------------------------------------------------------
namespace {


}  // namespace

Gemma3AttentionImpl::Gemma3AttentionImpl(const Gemma3Config& cfg) : cfg_(cfg) {
    const int64_t inner = cfg.heads * cfg.head_dim;        // 4096, != hidden
    const int64_t kvin  = cfg.kv_heads * cfg.head_dim;     // 2048
    q_proj = register_module("q_proj", nn::Linear(cfg.hidden, inner, false));
    k_proj = register_module("k_proj", nn::Linear(cfg.hidden, kvin,  false));
    v_proj = register_module("v_proj", nn::Linear(cfg.hidden, kvin,  false));
    o_proj = register_module("o_proj", nn::Linear(inner, cfg.hidden, false));
    q_norm = register_module("q_norm", Gemma3Norm(cfg.head_dim, cfg.eps));
    k_norm = register_module("k_norm", Gemma3Norm(cfg.head_dim, cfg.eps));
}

torch::Tensor Gemma3AttentionImpl::forward(const torch::Tensor& x, const torch::Tensor& cos,
                                           const torch::Tensor& sin, const torch::Tensor& mask) {
    const auto B = fb::dim(x, 0), T = fb::dim(x, 1);
    const int64_t H = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;

    auto q = fb::view(q_proj->forward(x), {B, T, H,  D}).transpose(1, 2);
    auto k = fb::view(k_proj->forward(x), {B, T, KV, D}).transpose(1, 2);
    auto v = fb::view(v_proj->forward(x), {B, T, KV, D}).transpose(1, 2);

    // Per-head normalisation happens BEFORE the rotary, not after.
    q = q_norm->forward(q);
    k = k_norm->forward(k);
    q = apply_split_half_rope(q, cos, sin);
    k = apply_split_half_rope(k, cos, sin);

    // GQA: 8 kv heads feeding 16 q heads. At T<=1024 the explicit expansion
    // costs less than the branchiness of a grouped kernel path.
    if (H != KV) {
        const int64_t rep = H / KV;
        k = fb::reshape(fb::expand(k.unsqueeze(2), {B, KV, rep, T, D}), {B, H, T, D});
        v = fb::reshape(fb::expand(v.unsqueeze(2), {B, KV, rep, T, D}), {B, H, T, D});
    }

    // Scale is 1/sqrt(head_dim); Gemma 3 12B's query_pre_attn_scalar equals
    // head_dim, so the default is already correct.
    auto o = foxburrow::managed_attention(q, k, v, mask);
    o = fb::reshape(o.transpose(1, 2), {B, T, H * D});
    return o_proj->forward(o);
}

// ---------------------------------------------------------------------------
Gemma3MLPImpl::Gemma3MLPImpl(const Gemma3Config& cfg) {
    gate_proj = register_module("gate_proj", nn::Linear(cfg.hidden, cfg.inter, false));
    up_proj   = register_module("up_proj",   nn::Linear(cfg.hidden, cfg.inter, false));
    down_proj = register_module("down_proj", nn::Linear(cfg.inter, cfg.hidden, false));
}

torch::Tensor Gemma3MLPImpl::forward(const torch::Tensor& x) {
    auto g = at::gelu(gate_proj->forward(x), "tanh");
    return down_proj->forward(g * up_proj->forward(x));
}

// ---------------------------------------------------------------------------
Gemma3LayerImpl::Gemma3LayerImpl(const Gemma3Config& cfg, int index) {
    self_attn = register_module("self_attn", Gemma3Attention(cfg));
    mlp       = register_module("mlp",       Gemma3MLP(cfg));
    input_layernorm            = register_module("input_layernorm",            Gemma3Norm(cfg.hidden, cfg.eps));
    post_attention_layernorm   = register_module("post_attention_layernorm",   Gemma3Norm(cfg.hidden, cfg.eps));
    pre_feedforward_layernorm  = register_module("pre_feedforward_layernorm",  Gemma3Norm(cfg.hidden, cfg.eps));
    post_feedforward_layernorm = register_module("post_feedforward_layernorm", Gemma3Norm(cfg.hidden, cfg.eps));
    // sliding_attention = [1024]*5 + [False], indexed by layer % 6.
    sliding_ = (index % cfg.sliding_period) != (cfg.sliding_period - 1);
}

torch::Tensor Gemma3LayerImpl::forward(const torch::Tensor& x, const torch::Tensor& cos,
                                       const torch::Tensor& sin, const torch::Tensor& mask) {
    // Gemma-2 placement: normalise on the way out of each branch as well as in.
    auto h = self_attn->forward(input_layernorm->forward(x), cos, sin, mask);
    auto y = x + post_attention_layernorm->forward(h);
    auto m = mlp->forward(pre_feedforward_layernorm->forward(y));
    return y + post_feedforward_layernorm->forward(m);
}

// ---------------------------------------------------------------------------
Gemma3EncoderImpl::Gemma3EncoderImpl(const Gemma3Config& cfg) : cfg_(cfg) {
    for (int i = 0; i < cfg_.layers; ++i) {
        layers_.push_back(register_module("layer" + std::to_string(i),
                                          Gemma3Layer(cfg_, i)));
    }
    norm = register_module("norm", Gemma3Norm(cfg_.hidden, cfg_.eps));
}

std::vector<torch::Tensor> Gemma3EncoderImpl::build_rope(const plan::Dim& T, torch::Device dev,
                                                         c10::ScalarType dt, bool global) const {
    const double theta = global ? cfg_.rope_theta_global : cfg_.rope_theta_local;
    const double scale = global ? cfg_.rope_scale_global : cfg_.rope_scale_local;
    spdlog::debug("[gemma-rope] device={} global={} phase=frequencies", dev.str(), global);

    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    // Reuse the fresh frequency vector through these elementwise operations.
    // Make the native wrapped base explicit so planning and execution see
    // the same storage and lifetime, including the scalar used by pow.
    auto inv = torch::arange(0, cfg_.head_dim, 2, opt);
    inv.div_(static_cast<double>(cfg_.head_dim));
    {
        const auto base = at::native::wrapped_scalar_tensor(theta, dev);
        at::pow_out(inv, base, inv);
    }
    inv.reciprocal_().div_(scale);

    spdlog::debug("[gemma-rope] device={} global={} phase=positions", dev.str(), global);
    auto pos = fb::arange(T, opt);                          // includes the left pads
    auto freqs = pos.unsqueeze(1) * inv.unsqueeze(0);       // [T, head_dim/2]
    auto emb = torch::cat({freqs, freqs}, -1);              // [T, head_dim]
    spdlog::debug("[gemma-rope] device={} global={} phase=trigonometry", dev.str(), global);
    // [1,1,T,head_dim] so it broadcasts over batch and heads.
    return {emb.cos().to(dt).unsqueeze(0).unsqueeze(0),
            emb.sin().to(dt).unsqueeze(0).unsqueeze(0)};
}

torch::Tensor Gemma3EncoderImpl::encode_all_hidden(const torch::Tensor& embedding,
                                                   const torch::Tensor& mask,
                                                   const plan::Dim& real_tokens,
                                                   torch::Device device,
                                                   c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    const auto host = [](const torch::Tensor& t) { return t.device().is_cpu() || t.is_meta(); };
    // A caller's mistake, said as a plain exception: its text is the mistake alone, where a c10::Error's
    // carries LibTorch's backtrace, whose frames name CUDA whatever failed. The sizes are read inside
    // TORCH_CHECK, as every validity check that decides nothing of a plan is (S1).
    try {
        TORCH_CHECK(host(embedding) && embedding.dim() == 3 &&
                    embedding.scalar_type() == torch::kBFloat16 && embedding.is_contiguous() &&
                    embedding.size(2) == cfg_.hidden && host(mask) && mask.dim() == 2 &&
                    mask.scalar_type() == torch::kInt64 && mask.is_contiguous() &&
                    mask.size(0) == embedding.size(0) && mask.size(1) == embedding.size(1),
                    "Gemma requires a prepared host embedding [batch, tokens, ", cfg_.hidden,
                    "] in bfloat16 and its int64 mask [batch, tokens], both contiguous: embedding ",
                    fb::sizes_text(embedding), ", mask ", fb::sizes_text(mask));
    } catch (const c10::Error& e) {
        throw std::invalid_argument(e.what_without_backtrace());
    }
    const auto B = fb::dim(embedding, 0), T = fb::dim(embedding, 1);
    // (the preparation's invariant, plain as the argument check is; as traced, no guard)
    if (real_tokens.traced_value() < 1 || real_tokens.traced_value() > T.traced_value())
        throw std::logic_error("Gemma has an invalid real-token suffix");
    // The device copies the run makes (a plan's stand-ins are Meta already: copied, as the host tensors are).
    const auto to_device = [&](const torch::Tensor& t) {
        return t.is_meta() ? t.clone() : transfer_prepared_tensor(t, device);
    };
    auto x = to_device(embedding).to(dtype);
    // Gemma scales the embedding by sqrt(hidden). Do it in fp32: sqrt(3840) is
    // ~62 and bf16 has 8 mantissa bits.
    x = (x.to(torch::kFloat32) * std::sqrt(static_cast<double>(cfg_.hidden))).to(dtype);

    // Additive bias: padding + causal, then (for sliding layers) the window.
    const auto neg = std::numeric_limits<float>::lowest() / 4.0;
    auto fopt = torch::TensorOptions().dtype(dtype).device(device);
    auto m = fb::expand(fb::view(to_device(mask).to(dtype), {B, 1, 1, T}), {B, 1, T, T}).clone();
    m = (1.0 - m).masked_fill((1.0 - m).to(torch::kBool), neg);
    auto causal = fb::full({T, T}, neg, fopt).triu_(1);
    auto full_mask = m + causal;

    // tril_(-window) masks everything more than `window` tokens in the past.
    auto slide_mask = full_mask;
    if (T > cfg_.sliding_window) {
        auto sw = fb::full({T, T}, neg, fopt).tril_(-cfg_.sliding_window);
        slide_mask = full_mask + sw;
    }

    auto rope_g = build_rope(T, device, dtype, /*global=*/true);
    auto rope_l = build_rope(T, device, dtype, /*global=*/false);

    // Attention still uses the complete padded sequence. Projection consumes
    // only the real-token suffix, so copy that suffix into its final history
    // storage before the next layer releases the full activation.
    auto states = fb::empty({B, static_cast<int64_t>(cfg_.layers) + 1, real_tokens, cfg_.hidden}, fopt);
    const auto layer = [&](std::size_t index) {
        const auto i = static_cast<std::int64_t>(index);
        spdlog::debug("[gemma-layer] device={} index={}", device.str(), i);
        states.select(1, i).copy_(fb::narrow(x, 1, T - real_tokens, real_tokens));
        auto& L = layers_[index];
        const bool sliding = L->sliding_;
        x = L->forward(x, sliding ? rope_l[0] : rope_g[0],
                          sliding ? rope_l[1] : rope_g[1],
                          sliding ? slide_mask : full_mask);
    };
    // The stack as a repeat of its attention periods (run_blocks): every period is `sliding_period - 1`
    // sliding-window layers -- a repeat of their own, alike -- and one full-attention layer, so periods are
    // alike where single layers never are two in a row (a flat repeat of layers compiles exact). The inner
    // repeat lets a template replay reuse a sliding layer's pass as soon as the allocator repeats from one
    // layer to the next, not only from one whole period to the next. The layers past the last whole period,
    // a repeat of their own.
    const auto layers = static_cast<std::size_t>(cfg_.layers);
    const auto period = static_cast<std::size_t>(cfg_.sliding_period);   // (> 0: the layers' own modulus)
    const auto periods = layers / period;
    run_blocks(nullptr, 0, periods, [&](std::size_t group) {
        const auto first = group * period, global = first + period - 1;
        if (global > first) run_blocks(nullptr, first, global, layer);   // (no empty repeat)
        layer(global);
    });
    if (periods * period < layers) run_blocks(nullptr, periods * period, layers, layer);
    states.select(1, cfg_.layers).copy_(fb::narrow(norm->forward(x), 1, T - real_tokens, real_tokens));
    return states;   // [B, layers+1, real_tokens, hidden]
}

// ---------------------------------------------------------------------------
Gemma3Config Gemma3EncoderImpl::config_from(const WeightSource& f) {
    Gemma3Config c;
    if (auto e = f.get("model.embed_tokens.weight"); e && e->shape.size() == 2) {
        c.vocab  = e->shape[0];
        c.hidden = e->shape[1];
    }
    if (auto e = f.get("model.layers.0.mlp.gate_proj.weight"); e && e->shape.size() == 2)
        c.inter = e->shape[0];
    if (auto e = f.get("model.layers.0.self_attn.q_norm.weight"); e && e->shape.size() == 1)
        c.head_dim = e->shape[0];
    if (auto e = f.get("model.layers.0.self_attn.q_proj.weight"); e && e->shape.size() == 2)
        c.heads = static_cast<int>(e->shape[0] / c.head_dim);
    if (auto e = f.get("model.layers.0.self_attn.k_proj.weight"); e && e->shape.size() == 2)
        c.kv_heads = static_cast<int>(e->shape[0] / c.head_dim);
    int n = 0;
    while (f.get("model.layers." + std::to_string(n) + ".input_layernorm.weight")) ++n;
    if (n > 0) c.layers = n;
    return c;
}

void Gemma3EncoderImpl::load(const WeightSource& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). LTX's Gemma 3 12B text encoder, the
    // second-largest resident object the fleet loads, built per-tensor because
    // the file is mixed fp8/NVFP4/bf16 and the uniform allocate_storage_on walk
    // cannot reproduce it. Its own loop is justified; inheriting the enclosing
    // stage's Transient lifetime was not -- that sent ~12 GiB to a lane band
    // sized in hundreds of MiB, missed, and fell through to the stock allocator
    // on a card whose arena already holds nearly all the VRAM. Same defect as
    // the H3 text encoder; both are why LTX and H3 OOM'd on a 32 GiB card that
    // runs the identical workload on a burrow with no arena.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    int loaded = 0, missing = 0, fp8n = 0, nvfp4n = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[gemma3] missing {}", key); ++missing; return; }
        const auto cpu = f.materialize_ready(key, dtype);
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        bind_inference_tensor(dst, at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(dst.data_ptr(), cpu.data_ptr(), fb::weight_bytes(cpu),
            at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
        ++loaded;
    };

    // Comfy fp8_scaled: E4M3 weight + F32 scalar `.weight_scale`. Every linear
    // in this checkpoint is quantised, but branch per tensor anyway so a
    // partially-quantised revision still loads.
    auto put_lin = [&](nn::Linear& l, const std::string& base) {
        const std::string wk = base + ".weight";
        auto e  = f.get(wk);
        auto se = f.get(base + ".weight_scale");
        if (!e) { spdlog::warn("[gemma3] missing {}", wk); ++missing; return; }
        auto se2 = f.get(base + ".weight_scale_2");
        // NVFP4: packed U8 + fp8_e4m3 per-16 block scale + fp32 global scale.
        // The weights stay PACKED -- a 12B encoder is ~6 GiB resident this way,
        // against ~24 GiB if dequantised to bf16 (fp4 dequantised is BIGGER than
        // the fp8 copy of the same model, not smaller).
        //
        // The block scale is uploaded exactly as stored, still swizzled: that is
        // the layout the tensor cores want. Un-swizzling is only for the software
        // dequant path, which reads scales positionally.
        if (se && se2 && e->dtype == "U8"
            && foxburrow::nvfp4::has_nvfp4_tensorcores(device)) {
            std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
            auto packed = at::empty(sizes, at::TensorOptions().device(device)
                                               .dtype(torch::kUInt8));
            const auto source = f.materialize(wk);
            if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(packed.data_ptr(), source.data_ptr(), fb::weight_bytes(source),
                at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
            l->use_nvfp4(std::move(packed),
                         transfer_prepared_tensor(f.materialize(base + ".weight_scale"), device),
                         transfer_prepared_tensor(f.materialize_ready(base + ".weight_scale_2", torch::kFloat32), device));
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++nvfp4n;
        } else if (se && se2 && e->dtype == "U8") {
            // Same weights, no fp4 tensor cores (Ada and older): dequantise to
            // bf16 and use the ordinary GEMM. Correct, but it costs 4x the VRAM
            // of the packed form, so this card should not be running the NVFP4
            // checkpoint by choice.
            const int64_t out_dim = static_cast<int64_t>(e->shape[0]);
            const int64_t in_dim  = static_cast<int64_t>(e->shape[1]) * 2;
            // (the packed copies and the dequantisation are scratch, never the weight slot's -- a fill's bump
            //  cursor only moves forward, so a freed temporary there would spend the slot: E29 audit F3; the
            //  weight itself is made under Weights and written from the scratch result)
            auto weight = at::empty({out_dim, in_dim}, at::TensorOptions().device(device).dtype(dtype));
            {
                fb::LifetimeScope scratch(fb::Lifetime::Transient);
                auto u8 = transfer_prepared_tensor(f.materialize(wk), device);
                auto sc = transfer_prepared_tensor(f.materialize(base + ".weight_scale"), device);
                const float g = f.materialize_ready(base + ".weight_scale_2", torch::kFloat32).item<float>();
                const auto dequantised = dequant_nvfp4_to_bf16(u8, sc, g, in_dim, /*blocked_scale=*/true);
                if (dequantised.sizes() != weight.sizes())
                    throw std::logic_error("gemma3: an NVFP4 weight dequantised to another shape: " + base);
                weight.copy_(dequantised);
            }
            bind_inference_tensor(l->weight, weight);
            ++loaded;
        } else if (se && e->dtype == "F8_E4M3") {
            std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
            const float sc = f.materialize_ready(base + ".weight_scale", torch::kFloat32).item<float>();
            auto g8 = at::empty(sizes, at::TensorOptions().device(device)
                                           .dtype(c10::kFloat8_e4m3fn));
            const auto source = f.materialize(wk);
            if (!device.is_meta()) PinnedStagingRing::instance().copy_h2d(g8.data_ptr(), source.data_ptr(), fb::weight_bytes(source),
                at::cuda::getCurrentCUDAStream(device.index()).stream(), device.index());
            l->weight_fp8        = std::move(g8);
            l->weight_scale      = torch::full({1}, sc, at::TensorOptions()
                                       .device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc;
            l->use_prequantized_fp8();
            bind_inference_tensor(l->weight, at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++fp8n;
        } else {
            put(l->weight, wk);
        }
    };

    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string b = "model.layers." + std::to_string(i) + ".";
        auto& L = layers_[static_cast<std::size_t>(i)];
        put_lin(L->self_attn->q_proj, b + "self_attn.q_proj");
        put_lin(L->self_attn->k_proj, b + "self_attn.k_proj");
        put_lin(L->self_attn->v_proj, b + "self_attn.v_proj");
        put_lin(L->self_attn->o_proj, b + "self_attn.o_proj");
        put(L->self_attn->q_norm->weight, b + "self_attn.q_norm.weight");
        put(L->self_attn->k_norm->weight, b + "self_attn.k_norm.weight");
        put_lin(L->mlp->gate_proj, b + "mlp.gate_proj");
        put_lin(L->mlp->up_proj,   b + "mlp.up_proj");
        put_lin(L->mlp->down_proj, b + "mlp.down_proj");
        put(L->input_layernorm->weight,            b + "input_layernorm.weight");
        put(L->post_attention_layernorm->weight,   b + "post_attention_layernorm.weight");
        put(L->pre_feedforward_layernorm->weight,  b + "pre_feedforward_layernorm.weight");
        put(L->post_feedforward_layernorm->weight, b + "post_feedforward_layernorm.weight");
    }
    put(norm->weight, "model.norm.weight");

    spdlog::info("[gemma3] loaded {} tensors ({} missing) onto {} as {} — {} native fp8, {} native NVFP4",
                 loaded, missing, device.str(), c10::toString(dtype), fp8n, nvfp4n);
    if (missing) throw std::runtime_error("gemma3: " + std::to_string(missing) +
                                          " missing tensors");
}

}  // namespace foxburrow
