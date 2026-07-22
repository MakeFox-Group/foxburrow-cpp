#include "foxburrow/gemma3_encoder.hpp"

#include "foxburrow/nvfp4.hpp"
#include "foxburrow/nvfp4_native.hpp"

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
    auto r = torch::rsqrt(x32.pow(2).mean(-1, /*keepdim=*/true) + eps_);
    // (1 + w), not w — see the header. The gain is applied in fp32 so a
    // near-cancelling (1 + w) does not lose bits in bf16.
    return (x32 * r * (1.0 + weight.to(torch::kFloat32))).to(dt);
}

// ---------------------------------------------------------------------------
namespace {

// Standard rotate-half RoPE. cos/sin are [T, head_dim] with the second half a
// copy of the first, which makes this equivalent to the reference's explicit
// two-slice formulation.
torch::Tensor apply_rope(const torch::Tensor& x, const torch::Tensor& cos,
                         const torch::Tensor& sin) {
    const int64_t half = x.size(-1) / 2;
    auto x1 = x.narrow(-1, 0, half), x2 = x.narrow(-1, half, half);
    auto rot = torch::cat({-x2, x1}, -1);
    return x * cos + rot * sin;
}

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
    const int64_t B = x.size(0), T = x.size(1);
    const int64_t H = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;

    auto q = q_proj->forward(x).view({B, T, H,  D}).transpose(1, 2);
    auto k = k_proj->forward(x).view({B, T, KV, D}).transpose(1, 2);
    auto v = v_proj->forward(x).view({B, T, KV, D}).transpose(1, 2);

    // Per-head normalisation happens BEFORE the rotary, not after.
    q = q_norm->forward(q);
    k = k_norm->forward(k);
    q = apply_rope(q, cos, sin);
    k = apply_rope(k, cos, sin);

    // GQA: 8 kv heads feeding 16 q heads. At T<=1024 the explicit expansion
    // costs less than the branchiness of a grouped kernel path.
    if (H != KV) {
        const int64_t rep = H / KV;
        k = k.unsqueeze(2).expand({B, KV, rep, T, D}).reshape({B, H, T, D});
        v = v.unsqueeze(2).expand({B, KV, rep, T, D}).reshape({B, H, T, D});
    }

    // Scale is 1/sqrt(head_dim); Gemma 3 12B's query_pre_attn_scalar equals
    // head_dim, so the default is already correct.
    auto o = at::scaled_dot_product_attention(q, k, v, mask);
    o = o.transpose(1, 2).reshape({B, T, H * D});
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

std::vector<torch::Tensor> Gemma3EncoderImpl::build_rope(int64_t T, torch::Device dev,
                                                         c10::ScalarType dt, bool global) const {
    const double theta = global ? cfg_.rope_theta_global : cfg_.rope_theta_local;
    const double scale = global ? cfg_.rope_scale_global : cfg_.rope_scale_local;

    auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto num = torch::arange(0, cfg_.head_dim, 2, opt);
    auto inv = torch::pow(theta, num / static_cast<double>(cfg_.head_dim)).reciprocal() / scale;

    auto pos = torch::arange(T, opt);                       // includes the left pads
    auto freqs = pos.unsqueeze(1) * inv.unsqueeze(0);       // [T, head_dim/2]
    auto emb = torch::cat({freqs, freqs}, -1);              // [T, head_dim]
    // [1,1,T,head_dim] so it broadcasts over batch and heads.
    return {emb.cos().to(dt).unsqueeze(0).unsqueeze(0),
            emb.sin().to(dt).unsqueeze(0).unsqueeze(0)};
}

torch::Tensor Gemma3EncoderImpl::encode_all_hidden(const torch::Tensor& ids,
                                                   const torch::Tensor& mask,
                                                   torch::Device device,
                                                   c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    const int64_t B = ids.size(0), T = ids.size(1);

    // Gather on the host (embed_tokens_cpu is deliberately not resident), then
    // one H2D of the [B,T,hidden] slice.
    auto x = torch::embedding(embed_tokens_cpu, ids.to(torch::kCPU))
                 .to(device, dtype, /*non_blocking=*/true);
    // Gemma scales the embedding by sqrt(hidden). Do it in fp32: sqrt(3840) is
    // ~62 and bf16 has 8 mantissa bits.
    x = (x.to(torch::kFloat32) * std::sqrt(static_cast<double>(cfg_.hidden))).to(dtype);

    // Additive bias: padding + causal, then (for sliding layers) the window.
    const auto neg = std::numeric_limits<float>::lowest() / 4.0;
    auto fopt = torch::TensorOptions().dtype(dtype).device(device);
    auto m = mask.to(device).to(dtype).view({B, 1, 1, T}).expand({B, 1, T, T}).clone();
    m = (1.0 - m).masked_fill((1.0 - m).to(torch::kBool), neg);
    auto causal = torch::full({T, T}, neg, fopt).triu_(1);
    auto full_mask = m + causal;

    // tril_(-window) masks everything more than `window` tokens in the past.
    auto slide_mask = full_mask;
    if (T > cfg_.sliding_window) {
        auto sw = torch::full({T, T}, neg, fopt).tril_(-cfg_.sliding_window);
        slide_mask = full_mask + sw;
    }

    auto rope_g = build_rope(T, device, dtype, /*global=*/true);
    auto rope_l = build_rope(T, device, dtype, /*global=*/false);

    // 49 states: the INPUT to each layer, then the final normed output.
    std::vector<torch::Tensor> states;
    states.reserve(static_cast<std::size_t>(cfg_.layers) + 1);
    for (int i = 0; i < cfg_.layers; ++i) {
        states.push_back(x);
        auto& L = layers_[static_cast<std::size_t>(i)];
        const bool sliding = L->sliding_;
        x = L->forward(x, sliding ? rope_l[0] : rope_g[0],
                          sliding ? rope_l[1] : rope_g[1],
                          sliding ? slide_mask : full_mask);
    }
    states.push_back(norm->forward(x));

    return torch::stack(states, 1);   // [B, 49, T, hidden]
}

// ---------------------------------------------------------------------------
Gemma3Config Gemma3EncoderImpl::config_from(SafetensorsFile& f) {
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

void Gemma3EncoderImpl::load(SafetensorsFile& f, torch::Device device, c10::ScalarType dtype) {
    torch::NoGradGuard ng;
    int loaded = 0, missing = 0, fp8n = 0, nvfp4n = 0;

    auto put = [&](torch::Tensor dst, const std::string& key) {
        auto e = f.get(key);
        if (!e) { spdlog::warn("[gemma3] missing {}", key); ++missing; return; }
        auto cpu = f.materialize(key);
        std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
        dst.set_data(at::empty(sizes, at::TensorOptions().device(device).dtype(dtype)));
        dst.data().copy_(cpu.to(dtype).pin_memory(), /*non_blocking=*/true);   // pinned H2D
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
            packed.copy_(f.materialize(wk).pin_memory(), /*non_blocking=*/true);
            l->use_nvfp4(std::move(packed),
                         f.materialize(base + ".weight_scale").to(device),
                         f.materialize(base + ".weight_scale_2").to(torch::kFloat32).to(device));
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++nvfp4n;
        } else if (se && se2 && e->dtype == "U8") {
            // Same weights, no fp4 tensor cores (Ada and older): dequantise to
            // bf16 and use the ordinary GEMM. Correct, but it costs 4x the VRAM
            // of the packed form, so this card should not be running the NVFP4
            // checkpoint by choice.
            const int64_t out_dim = static_cast<int64_t>(e->shape[0]);
            const int64_t in_dim  = static_cast<int64_t>(e->shape[1]) * 2;
            auto u8 = f.materialize(wk).to(device, /*non_blocking=*/true);
            auto sc = f.materialize(base + ".weight_scale").to(device, /*non_blocking=*/true);
            const float g = f.materialize(base + ".weight_scale_2")
                                .to(torch::kFloat32).item<float>();
            l->weight.set_data(
                dequant_nvfp4_to_bf16(u8, sc, g, in_dim, /*blocked_scale=*/true).to(dtype));
            (void)out_dim;
            ++loaded;
        } else if (se && e->dtype == "F8_E4M3") {
            std::vector<int64_t> sizes(e->shape.begin(), e->shape.end());
            const float sc = f.materialize(base + ".weight_scale")
                                 .to(torch::kFloat32).item<float>();
            auto g8 = at::empty(sizes, at::TensorOptions().device(device)
                                           .dtype(c10::kFloat8_e4m3fn));
            g8.copy_(f.materialize(wk).pin_memory(), /*non_blocking=*/true);
            l->weight_fp8        = std::move(g8);
            l->weight_scale      = torch::full({1}, sc, at::TensorOptions()
                                       .device(device).dtype(torch::kFloat32));
            l->weight_scale_host = sc;
            l->use_prequantized_fp8();
            l->weight.set_data(at::empty({0},
                at::TensorOptions().device(device).dtype(dtype)));
            ++loaded; ++fp8n;
        } else {
            put(l->weight, wk);
        }
    };

    // Host-resident embedding (see the header). bf16 regardless of the compute
    // dtype: it is 2.0 GiB and torch::embedding gathers it on the CPU.
    {
        auto e = f.get("model.embed_tokens.weight");
        if (!e) throw std::runtime_error("gemma3: no model.embed_tokens.weight");
        embed_tokens_cpu = f.materialize("model.embed_tokens.weight").to(torch::kBFloat16);
        ++loaded;
    }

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

// ---------------------------------------------------------------------------
int gemma3_encoder_selftest(const std::string& ckpt, int device_index,
                            const std::string& dump_path) {
    torch::NoGradGuard ng;
    const torch::Device dev(torch::kCUDA, device_index);
    c10::cuda::CUDAGuard guard(device_index);

    auto f = SafetensorsFile::open(ckpt);
    auto cfg = Gemma3EncoderImpl::config_from(*f);
    spdlog::info("[gemma3] config: {} layers, hidden {}, inter {}, {}q/{}kv heads, "
                 "head_dim {}, vocab {}",
                 cfg.layers, cfg.hidden, cfg.inter, cfg.heads, cfg.kv_heads,
                 cfg.head_dim, cfg.vocab);

    auto tok_e = f->get("spiece_model");
    if (!tok_e) { spdlog::error("[gemma3] no spiece_model in {}", ckpt); return 1; }
    auto tok = Gemma3Tokenizer::from_spiece_proto(
        reinterpret_cast<const uint8_t*>(tok_e->data), tok_e->bytes);

    Gemma3Encoder enc(cfg);
    enc->load(*f, dev, torch::kBFloat16);

    const auto free_after_load = [&] {
        std::size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        return std::make_pair(fr, tot);
    }();
    spdlog::info("[gemma3] resident: {:.2f} GiB of {:.2f}",
                 (free_after_load.second - free_after_load.first) / 1073741824.0,
                 free_after_load.second / 1073741824.0);

    auto e = tok.encode("A red fox leaps over a mossy log; sunlight flickers through the trees.",
                        /*add_bos=*/true, /*min_length=*/1024);
    auto ids  = torch::from_blob(e.ids.data(),  {1, (int64_t)e.ids.size()},  torch::kInt64).clone();
    auto mask = torch::from_blob(e.mask.data(), {1, (int64_t)e.mask.size()}, torch::kInt64).clone();

    auto t0 = std::chrono::steady_clock::now();
    auto h = enc->encode_all_hidden(ids, mask, dev, torch::kBFloat16);
    torch::cuda::synchronize();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    spdlog::info("[gemma3] hidden states -> [{},{},{},{}] in {:.0f} ms",
                 h.size(0), h.size(1), h.size(2), h.size(3), ms);

    const bool shape_ok = h.dim() == 4 && h.size(1) == cfg.layers + 1 &&
                          h.size(2) == 1024 && h.size(3) == cfg.hidden;
    const bool finite = torch::isfinite(h.to(torch::kFloat32)).all().item<bool>();

    // The real tokens are the SUFFIX (left padding). Report on those only —
    // the padded prefix is meaningless and would dominate any global stat.
    const int64_t real = (int64_t)e.ids.size() - 1024 + 1024;  // full length
    (void)real;
    auto last = h.select(1, cfg.layers).select(0, 0).to(torch::kFloat32);   // [T, hidden]
    auto tail = last.narrow(0, 1000, 24);
    spdlog::info("[gemma3] final-state tail: mean {:.4f} std {:.4f} absmax {:.3f}",
                 tail.mean().item<float>(), tail.std().item<float>(),
                 tail.abs().max().item<float>());

    // A collapsed encoder (wrong norm convention, missing embed scale) shows up
    // as a near-zero or exploded std here, so gate on a plausible band rather
    // than only on finiteness.
    const float sd = tail.std().item<float>();
    const bool sane = sd > 0.05f && sd < 100.0f;

    if (!shape_ok) spdlog::error("[gemma3] unexpected output shape");
    if (!finite)   spdlog::error("[gemma3] non-finite output");
    if (!sane)     spdlog::error("[gemma3] implausible activation scale ({})", sd);

    // Optional cross-check dump: every one of the 49 states, restricted to the
    // last 32 (real, unpadded) tokens. [49,32,hidden] fp32 is 24 MB, small
    // enough to diff yet wide enough that a divergence at ANY layer shows up —
    // a single final-state comparison cannot tell you which layer went wrong.
    if (!dump_path.empty()) {
        auto slice = h.select(0, 0).narrow(1, h.size(2) - 32, 32).to(torch::kFloat32).cpu().contiguous();
        std::FILE* fp = std::fopen(dump_path.c_str(), "wb");
        if (!fp) {
            spdlog::error("[gemma3] cannot write {}", dump_path);
        } else {
            std::fwrite(slice.data_ptr<float>(), sizeof(float),
                        static_cast<std::size_t>(slice.numel()), fp);
            std::fclose(fp);
            spdlog::info("[gemma3] dumped [{},{},{}] fp32 -> {}",
                         slice.size(0), slice.size(1), slice.size(2), dump_path);
        }
        // The token ids too, so the reference tokenises identically by
        // construction rather than by assumption.
        std::FILE* tf = std::fopen((dump_path + ".ids").c_str(), "wb");
        if (tf) {
            std::fwrite(e.ids.data(), sizeof(int64_t), e.ids.size(), tf);
            std::fclose(tf);
        }
    }

    const bool pass = shape_ok && finite && sane;
    spdlog::info("[gemma3] encoder selftest {}", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace foxburrow
