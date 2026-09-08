// Flux2DiT — Klein-9B[-kv] rectified-flow DiT. Mirrors
// black-forest-labs/flux2 src/flux2/model.py.
//
// This file holds:
//   • reset() impls for every Cloneable module declared in the header
//     (needed before the linker is happy — registers submodules + names).
//   • forward() impls for the leaf helpers (QKNorm, MLPEmbedder, Modulation,
//     LastLayer, EmbedND, apply_rope, timestep_embedding).
//   • The block-level forwards (DoubleStreamBlock, SingleStreamBlock) and
//     the top-level Flux2DiT::forward are stubbed out with TORCH_CHECK
//     until task #62 — the reset()s + module structure are needed first
//     so safetensors loading + VRAM accounting + the pipeline can be
//     built / unit-tested against the (unloaded) graph before we wire the
//     numerics.

#include "foxburrow/flux2_dit.hpp"

#include "foxburrow/dit_common.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <string>

#include <spdlog/spdlog.h>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Free functions: timestep_embedding, EmbedND::forward (rope), apply_rope.
// These have no parameters — they're pure tensor math.
// ---------------------------------------------------------------------------

// (timestep_embedding moved to dit_common.hpp as sinusoidal_timestep_embedding — same
// formula, same fp32-before-scale rule, same odd-dim zero-pad, so Flux2 stays
// bit-identical; it also gains the frequency cache and no longer collides with the
// unet.hpp overload of the same name.)

namespace {
torch::Tensor rope_axis(const torch::Tensor& pos, int dim, int theta) {
    // pos: [..., L]  (already int64 or float; cast to float for the math)
    TORCH_CHECK(dim % 2 == 0, "rope_axis: dim must be even");
    auto pos_f = pos.to(torch::kFloat32);
    auto scale = torch::arange(0, dim, 2,
        torch::TensorOptions().device(pos.device()).dtype(torch::kFloat32))
        / static_cast<double>(dim);
    auto omega = 1.0 / torch::pow(static_cast<double>(theta), scale);
    // outer product: [..., L, dim/2]
    auto out = torch::einsum("...n,d->...nd", {pos_f, omega});
    auto cos_t = torch::cos(out);
    auto sin_t = torch::sin(out);
    // Stack: [cos, -sin, sin, cos] along last dim, then reshape to (..., 2, 2).
    auto stacked = torch::stack({cos_t, -sin_t, sin_t, cos_t}, -1);
    auto sizes = stacked.sizes().vec();
    // Last dim is 4 → split into (2, 2). The check is also what tells the
    // compiler the vector is non-empty: without it GCC 15.3 reads back() as
    // a possible index of -1 under -Warray-bounds (carbohydrate).
    TORCH_CHECK(!sizes.empty(), "flux2 rope: stacked tensor has no dimensions");
    sizes.back() = 2;
    sizes.push_back(2);
    return stacked.reshape(sizes).to(torch::kFloat32);
}
}  // namespace

torch::Tensor EmbedND::forward(const torch::Tensor& ids) const {
    // ids: [..., n_axes]. For each axis, compute rope on ids[..., i] with
    // axes_dim_[i] and concatenate along the rope-dim axis (the 3rd-from-last
    // dimension per the reference convention).
    std::vector<torch::Tensor> embs;
    embs.reserve(axes_dim_.size());
    for (size_t i = 0; i < axes_dim_.size(); ++i) {
        embs.push_back(rope_axis(ids.select(-1, static_cast<int64_t>(i)),
                                 axes_dim_[i], theta_));
    }
    auto emb = torch::cat(embs, /*dim=*/-3);
    return emb.unsqueeze(1);
}

std::pair<torch::Tensor, torch::Tensor> apply_rope(
    const torch::Tensor& xq, const torch::Tensor& xk,
    const torch::Tensor& freqs_cis)
{
    // Reshape last dim → (-1, 1, 2) so it broadcasts against freqs_cis's
    // trailing (2, 2). xq_out = freqs[..,0]*xq[..,0] + freqs[..,1]*xq[..,1].
    auto xq_shape = xq.sizes().vec();
    auto xk_shape = xk.sizes().vec();
    auto reshape_for_rope = [](const torch::Tensor& x) {
        auto s = x.sizes().vec();
        TORCH_CHECK(!s.empty(), "apply_rope: tensor has no dimensions");
        const int64_t last = s.back();
        TORCH_CHECK(last % 2 == 0, "apply_rope: last dim must be even");
        s.back() = last / 2;
        s.push_back(1);
        s.push_back(2);
        return x.to(torch::kFloat32).reshape(s);
    };
    auto xq_ = reshape_for_rope(xq);
    auto xk_ = reshape_for_rope(xk);
    auto xq_out = freqs_cis.select(-1, 0) * xq_.select(-1, 0)
                + freqs_cis.select(-1, 1) * xq_.select(-1, 1);
    auto xk_out = freqs_cis.select(-1, 0) * xk_.select(-1, 0)
                + freqs_cis.select(-1, 1) * xk_.select(-1, 1);
    return {xq_out.reshape(xq_shape).to(xq.scalar_type()),
            xk_out.reshape(xk_shape).to(xk.scalar_type())};
}

// ---------------------------------------------------------------------------
// QKNorm: query/key RMSNorm then cast back to v's dtype.
// ---------------------------------------------------------------------------
std::pair<torch::Tensor, torch::Tensor> Flux2QKNormImpl::forward(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v)
{
    auto qn = query_norm->forward(q).to(v.scalar_type());
    auto kn = key_norm  ->forward(k).to(v.scalar_type());
    return {qn, kn};
}

// ---------------------------------------------------------------------------
// MLPEmbedder: in_layer → SiLU → out_layer.
// ---------------------------------------------------------------------------
torch::Tensor Flux2MLPEmbedderImpl::forward(const torch::Tensor& x) {
    return out_layer->forward(torch::silu(in_layer->forward(x)));
}

// ---------------------------------------------------------------------------
// Modulation: SiLU(vec) → lin → chunk into 3 (single) or 6 (double) parts.
// The reference returns ((shift,scale,gate), maybe-second-triple).
// ---------------------------------------------------------------------------
std::pair<Flux2ModulationImpl::Triple, Flux2ModulationImpl::Triple>
Flux2ModulationImpl::forward(const torch::Tensor& vec)
{
    auto out = lin->forward(torch::silu(vec));
    if (out.dim() == 2) out = out.unsqueeze(1);
    auto chunks = out.chunk(multiplier_, /*dim=*/-1);

    Triple t1;
    t1.shift = chunks[0];
    t1.scale = chunks[1];
    t1.gate  = chunks[2];

    Triple t2;  // all undefined by default
    if (is_double_) {
        t2.shift = chunks[3];
        t2.scale = chunks[4];
        t2.gate  = chunks[5];
    }
    return {t1, t2};
}

// ---------------------------------------------------------------------------
// LastLayer: norm_final → (1+scale)*x + shift → linear.
// ---------------------------------------------------------------------------
torch::Tensor Flux2LastLayerImpl::forward(const torch::Tensor& x,
                                          const torch::Tensor& vec)
{
    auto* lin1 = adaLN_modulation[1]->as<foxburrow::nn::LinearImpl>();
    auto mod = lin1->forward(torch::silu(vec));
    auto chunks = mod.chunk(2, /*dim=*/-1);
    auto shift = chunks[0];
    auto scale = chunks[1];
    if (shift.dim() == 2) {
        shift = shift.unsqueeze(1);
        scale = scale.unsqueeze(1);
    }
    auto h = (1.0 + scale) * norm_final->forward(x) + shift;
    return linear->forward(h);
}

// ---------------------------------------------------------------------------
// DoubleStreamBlock::reset — register all the named children.
// Names match the reference so the safetensors keys land in the right slots.
// ---------------------------------------------------------------------------
void DoubleStreamBlockImpl::reset() {
    constexpr int kMlpMultFactor = 2;
    img_norm1 = register_module("img_norm1",
        foxburrow::nn::LayerNorm(hidden_size_, /*eps=*/1e-6, /*affine=*/false));
    img_attn  = register_module("img_attn",
        Flux2SelfAttention(hidden_size_, num_heads_));
    img_norm2 = register_module("img_norm2",
        foxburrow::nn::LayerNorm(hidden_size_, /*eps=*/1e-6, /*affine=*/false));
    // img_mlp / txt_mlp file keys: `..mlp.0.weight`, `..mlp.2.weight` —
    // dots aren't allowed in register_module names, so wrap each MLP in
    // a ModuleList with the activation slot at index 1 as torch::nn::Identity
    // (no params, doesn't appear in named_parameters).
    img_mlp = register_module("img_mlp", torch::nn::ModuleList());
    img_mlp->push_back(foxburrow::nn::Linear(
        hidden_size_, mlp_hidden_dim_ * kMlpMultFactor, /*bias=*/false));
    img_mlp->push_back(torch::nn::Identity());
    img_mlp->push_back(foxburrow::nn::Linear(
        mlp_hidden_dim_, hidden_size_, /*bias=*/false));

    txt_norm1 = register_module("txt_norm1",
        foxburrow::nn::LayerNorm(hidden_size_, /*eps=*/1e-6, /*affine=*/false));
    txt_attn  = register_module("txt_attn",
        Flux2SelfAttention(hidden_size_, num_heads_));
    txt_norm2 = register_module("txt_norm2",
        foxburrow::nn::LayerNorm(hidden_size_, /*eps=*/1e-6, /*affine=*/false));
    txt_mlp = register_module("txt_mlp", torch::nn::ModuleList());
    txt_mlp->push_back(foxburrow::nn::Linear(
        hidden_size_, mlp_hidden_dim_ * kMlpMultFactor, /*bias=*/false));
    txt_mlp->push_back(torch::nn::Identity());
    txt_mlp->push_back(foxburrow::nn::Linear(
        mlp_hidden_dim_, hidden_size_, /*bias=*/false));
}

// ---------------------------------------------------------------------------
// SiLUActivation: chunk(x, 2) → silu(x1) * x2.  Free function, no params.
// ---------------------------------------------------------------------------
namespace {
torch::Tensor silu_gated(const torch::Tensor& x) {
    auto chunks = x.chunk(2, /*dim=*/-1);
    return torch::silu(chunks[0]) * chunks[1];
}

// rearrange "B L (K H D) -> K B H L D" with K=3, H=num_heads.
// Returns {q, k, v} each shaped [B, H, L, D].
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
qkv_split(const torch::Tensor& qkv, int num_heads)
{
    const int64_t B = qkv.size(0);
    const int64_t L = qkv.size(1);
    const int64_t three_h_d = qkv.size(2);
    TORCH_CHECK(three_h_d % (3 * num_heads) == 0, "qkv_split: bad inner dim");
    const int64_t head_dim = three_h_d / (3 * num_heads);
    // [B, L, 3, H, D] → [3, B, H, L, D]
    auto v = qkv.reshape({B, L, 3, num_heads, head_dim})
                .permute({2, 0, 3, 1, 4})
                .contiguous();
    return {v[0], v[1], v[2]};
}

// Standard SDPA over (Q, K, V) — no mask, no causal. q/k/v shape [B, H, L, D],
// returns [B, L, H*D] (already flattened).
torch::Tensor flux2_sdpa(const torch::Tensor& q, const torch::Tensor& k,
                         const torch::Tensor& v)
{
    auto out = at::scaled_dot_product_attention(
        q, k, v, /*attn_mask=*/std::nullopt,
        /*dropout_p=*/0.0, /*is_causal=*/false);
    const int64_t B = out.size(0);
    const int64_t H = out.size(1);
    const int64_t L = out.size(2);
    const int64_t D = out.size(3);
    return out.transpose(1, 2).contiguous().reshape({B, L, H * D});
}
}  // namespace

// ---------------------------------------------------------------------------
// DoubleStreamBlock::forward — separate img / txt streams with joint
// attention. Mirrors the reference's _prepare_qkv + _apply_residuals.
// txt2img path: num_ref_tokens = 0, so the joined-stream attention is a
// single SDPA over the concatenated (txt, img) sequence.
// ---------------------------------------------------------------------------
std::pair<torch::Tensor, torch::Tensor> DoubleStreamBlockImpl::forward(
    const torch::Tensor& img_in_t,
    const torch::Tensor& txt_in_t,
    const torch::Tensor& pe_x,
    const torch::Tensor& pe_ctx,
    const std::pair<Flux2ModulationImpl::Triple, Flux2ModulationImpl::Triple>& mod_img,
    const std::pair<Flux2ModulationImpl::Triple, Flux2ModulationImpl::Triple>& mod_txt)
{
    const auto& img_mod1 = mod_img.first;
    const auto& img_mod2 = mod_img.second;
    const auto& txt_mod1 = mod_txt.first;
    const auto& txt_mod2 = mod_txt.second;

    // ---- Prepare img Q/K/V ----
    auto img_modulated = img_norm1->forward(img_in_t);
    img_modulated = (1.0 + img_mod1.scale) * img_modulated + img_mod1.shift;
    auto img_qkv = img_attn->qkv->forward(img_modulated);
    auto [img_q, img_k, img_v] = qkv_split(img_qkv, num_heads_);
    {
        auto qn = img_attn->norm->forward(img_q, img_k, img_v);
        img_q = qn.first;
        img_k = qn.second;
    }

    // ---- Prepare txt Q/K/V ----
    auto txt_modulated = txt_norm1->forward(txt_in_t);
    txt_modulated = (1.0 + txt_mod1.scale) * txt_modulated + txt_mod1.shift;
    auto txt_qkv = txt_attn->qkv->forward(txt_modulated);
    auto [txt_q, txt_k, txt_v] = qkv_split(txt_qkv, num_heads_);
    {
        auto qn = txt_attn->norm->forward(txt_q, txt_k, txt_v);
        txt_q = qn.first;
        txt_k = qn.second;
    }

    // ---- Joined attention ----
    // pe layout: pe_ctx then pe_x (along token dim, which is dim=2 of the
    // rope tensor since it was unsqueezed at dim=1 in EmbedND).
    auto q = torch::cat({txt_q, img_q}, /*dim=*/2);
    auto k = torch::cat({txt_k, img_k}, /*dim=*/2);
    auto v = torch::cat({txt_v, img_v}, /*dim=*/2);
    auto pe_full = torch::cat({pe_ctx, pe_x}, /*dim=*/2);
    {
        auto qk = apply_rope(q, k, pe_full);
        q = qk.first;
        k = qk.second;
    }
    auto attn_full = flux2_sdpa(q, k, v);   // [B, L_txt+L_img, H*D]

    const int64_t num_txt = txt_q.size(2);
    auto txt_attn_out = attn_full.slice(/*dim=*/1, 0, num_txt);
    auto img_attn_out = attn_full.slice(/*dim=*/1, num_txt);

    // ---- Residuals ----
    auto img_out = img_in_t + img_mod1.gate * img_attn->proj->forward(img_attn_out);
    {
        auto h = (1.0 + img_mod2.scale) * img_norm2->forward(img_out) + img_mod2.shift;
        auto* mlp_0 = img_mlp[0]->as<foxburrow::nn::LinearImpl>();
        auto* mlp_2 = img_mlp[2]->as<foxburrow::nn::LinearImpl>();
        auto mlp_mid = mlp_0->forward(h);
        auto mlp_out = mlp_2->forward(silu_gated(mlp_mid));
        img_out = img_out + img_mod2.gate * mlp_out;
    }

    auto txt_out = txt_in_t + txt_mod1.gate * txt_attn->proj->forward(txt_attn_out);
    {
        auto h = (1.0 + txt_mod2.scale) * txt_norm2->forward(txt_out) + txt_mod2.shift;
        auto* mlp_0 = txt_mlp[0]->as<foxburrow::nn::LinearImpl>();
        auto* mlp_2 = txt_mlp[2]->as<foxburrow::nn::LinearImpl>();
        auto mlp_mid = mlp_0->forward(h);
        auto mlp_out = mlp_2->forward(silu_gated(mlp_mid));
        txt_out = txt_out + txt_mod2.gate * mlp_out;
    }

    return {img_out, txt_out};
}

// ---------------------------------------------------------------------------
// SingleStreamBlock::forward — fused stream over (txt, img). Mirrors the
// reference's _qkv + _out, with the txt2img collapse of causal_attn_fn
// (num_ref_tokens=0 → one SDPA).
// ---------------------------------------------------------------------------
torch::Tensor SingleStreamBlockImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& pe,
    const Flux2ModulationImpl::Triple& mod)
{
    auto x_mod = (1.0 + mod.scale) * pre_norm->forward(x) + mod.shift;
    auto fused = linear1->forward(x_mod);
    // linear1 output layout: [3*hidden | 2*mlp_hidden]
    const int64_t three_h = 3 * static_cast<int64_t>(hidden_size_);
    auto qkv = fused.slice(/*dim=*/-1, 0, three_h).contiguous();
    auto mlp = fused.slice(/*dim=*/-1, three_h).contiguous();

    auto [q, k, v] = qkv_split(qkv, num_heads_);
    {
        auto qn = norm->forward(q, k, v);
        q = qn.first;
        k = qn.second;
    }
    {
        auto qk = apply_rope(q, k, pe);
        q = qk.first;
        k = qk.second;
    }
    auto attn = flux2_sdpa(q, k, v);   // [B, L, H*D]

    auto cat = torch::cat({attn, silu_gated(mlp)}, /*dim=*/2);
    auto out = linear2->forward(cat);
    return x + mod.gate * out;
}

// ---------------------------------------------------------------------------
// Flux2DiT::reset — top-level module registration.
// ---------------------------------------------------------------------------
void Flux2DiTImpl::reset() {
    // Positional embedder is a stateless helper, but we need its config now.
    const int pe_dim = params_.head_dim();
    TORCH_CHECK(
        std::accumulate(params_.axes_dim.begin(), params_.axes_dim.end(), 0) == pe_dim,
        "Flux2DiT: sum(axes_dim) (",
        std::accumulate(params_.axes_dim.begin(), params_.axes_dim.end(), 0),
        ") must equal head_dim (", pe_dim, ")");
    pe_embedder = EmbedND(pe_dim, params_.theta, params_.axes_dim);

    img_in = register_module("img_in",
        foxburrow::nn::Linear(params_.in_channels, params_.hidden_size,
                              /*bias=*/false));
    txt_in = register_module("txt_in",
        foxburrow::nn::Linear(params_.context_in_dim, params_.hidden_size,
                              /*bias=*/false));
    time_in = register_module("time_in",
        Flux2MLPEmbedder(/*in_dim=*/256, params_.hidden_size,
                         /*disable_bias=*/true));
    if (params_.use_guidance_embed) {
        guidance_in = register_module("guidance_in",
            Flux2MLPEmbedder(/*in_dim=*/256, params_.hidden_size,
                             /*disable_bias=*/true));
    }

    double_blocks = register_module("double_blocks", torch::nn::ModuleList());
    for (int i = 0; i < params_.depth; ++i) {
        double_blocks->push_back(DoubleStreamBlock(
            params_.hidden_size, params_.num_heads, params_.mlp_ratio));
    }
    single_blocks = register_module("single_blocks", torch::nn::ModuleList());
    for (int i = 0; i < params_.depth_single_blocks; ++i) {
        single_blocks->push_back(SingleStreamBlock(
            params_.hidden_size, params_.num_heads, params_.mlp_ratio));
    }

    double_stream_modulation_img = register_module("double_stream_modulation_img",
        Flux2Modulation(params_.hidden_size, /*is_double=*/true,
                        /*disable_bias=*/true));
    double_stream_modulation_txt = register_module("double_stream_modulation_txt",
        Flux2Modulation(params_.hidden_size, /*is_double=*/true,
                        /*disable_bias=*/true));
    single_stream_modulation = register_module("single_stream_modulation",
        Flux2Modulation(params_.hidden_size, /*is_double=*/false,
                        /*disable_bias=*/true));

    final_layer = register_module("final_layer",
        Flux2LastLayer(params_.hidden_size, params_.in_channels));
}

torch::Tensor Flux2DiTImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& x_ids,
    const torch::Tensor& timesteps,
    const torch::Tensor& ctx,
    const torch::Tensor& ctx_ids,
    const torch::Tensor& guidance)
{
    const int64_t num_txt_tokens = ctx.size(1);

    // Timestep + (optional) guidance embedding → adaLN conditioning vec.
    // timestep_embedding now returns fp32 (full-precision sinusoid); downcast
    // to the model dtype (x) before the time_in / guidance_in MLP weights.
    auto time_emb = sinusoidal_timestep_embedding(timesteps, 256, /*max_period=*/10000.0, /*time_factor=*/1000.0).to(x.scalar_type());
    auto vec = time_in->forward(time_emb);
    if (params_.use_guidance_embed) {
        TORCH_CHECK(guidance.defined(), "Flux2DiT: guidance required when use_guidance_embed");
        auto g_emb = sinusoidal_timestep_embedding(guidance, 256, /*max_period=*/10000.0, /*time_factor=*/1000.0).to(x.scalar_type());
        vec = vec + guidance_in->forward(g_emb);
    }

    // Modulation triples (computed once per forward, reused per block).
    auto mod_img = double_stream_modulation_img->forward(vec);
    auto mod_txt = double_stream_modulation_txt->forward(vec);
    auto mod_sgl = single_stream_modulation->forward(vec).first;

    auto img = img_in->forward(x);
    auto txt = txt_in->forward(ctx);

    auto pe_x   = pe_embedder.forward(x_ids);
    auto pe_ctx = pe_embedder.forward(ctx_ids);

    // ---- Double-stream stack ----
    for (size_t i = 0; i < double_blocks->size(); ++i) {
        auto* blk = double_blocks[i]->as<DoubleStreamBlockImpl>();
        TORCH_CHECK(blk, "Flux2DiT: double_blocks[", i, "] not a DoubleStreamBlock");
        auto r = blk->forward(img, txt, pe_x, pe_ctx, mod_img, mod_txt);
        img = r.first;
        txt = r.second;
    }

    // ---- Concat then single-stream stack (layout: [txt, img]) ----
    auto stream = torch::cat({txt, img}, /*dim=*/1);
    auto pe_full = torch::cat({pe_ctx, pe_x}, /*dim=*/2);

    for (size_t i = 0; i < single_blocks->size(); ++i) {
        auto* blk = single_blocks[i]->as<SingleStreamBlockImpl>();
        TORCH_CHECK(blk, "Flux2DiT: single_blocks[", i, "] not a SingleStreamBlock");
        stream = blk->forward(stream, pe_full, mod_sgl);
    }

    // Slice off the txt prefix → keep just the img tokens.
    auto img_out = stream.slice(/*dim=*/1, num_txt_tokens);

    // Final LayerNorm + adaLN-shift/scale + project to in_channels (velocity).
    return final_layer->forward(img_out, vec);
}

// ---------------------------------------------------------------------------
// Block streaming — moved verbatim off Flux2Pipeline::Impl so the CACHED,
// content-shared DiT streams its OWN blocks during forward_streamed(). The
// load/unload order, the set_data + non_blocking copy_, the per-call sync, and
// the CPU 1-elem release are byte-identical to the old Impl methods.
// ---------------------------------------------------------------------------
void Flux2DiTImpl::stream_load_block(torch::nn::Module& block,
                                     const std::string& block_prefix) {
    torch::NoGradGuard ng;
    std::shared_ptr<SafetensorsFile> fallback;   // opened only if no master
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        auto& dst = kv.value();
        if (!dst.defined()) continue;
        const std::string fkey = block_prefix + kv.key();
        // HOST MASTER first. When present it is authoritative -- a miss is a
        // real miss, NOT a reason to fall back to the file: falling back would
        // silently reintroduce the disk read the master exists to remove and
        // hide a mis-built master.
        torch::Tensor cpu;
        if (streamer_.host) {
            const torch::Tensor* ht = streamer_.host->get(fkey);
            if (!ht || !ht->defined()) {
                spdlog::warn("flux2 dit block missing from host master: {}", fkey);
                continue;
            }
            cpu = *ht;
        } else {
            // NO MASTER: open the file for this block, read, drop.
            if (!fallback) {
                TORCH_CHECK(!streamer_.file.empty(),
                            "flux2 dit stream: no host master and no fallback path");
                fallback = SafetensorsFile::open(streamer_.file);
            }
            auto entry = fallback->get(fkey);
            if (!entry) { spdlog::warn("flux2 dit block missing: {}", fkey); continue; }
            cpu = fallback->materialize(fkey);
        }
        dst.set_data(at::empty(cpu.sizes(),
            at::TensorOptions().device(streamer_.device).dtype(streamer_.dtype)));
        if (cpu.scalar_type() != streamer_.dtype) cpu = cpu.to(streamer_.dtype);
        dst.data().copy_(cpu, /*non_blocking=*/true);
    }
    c10::cuda::CUDAGuard g(streamer_.device);
    // Same-thread completion wait: both call sites are inline in the forward
    // loop (no prefetch thread), so the copies above and the block's forward
    // ride THIS thread's stream — the whole-card barrier was only ever
    // waiting on peer lanes. Verified before narrowing (D19 sweep tail).
    at::cuda::getCurrentCUDAStream(streamer_.device.index()).synchronize();
}

void Flux2DiTImpl::stream_unload_block(torch::nn::Module& block) {
    torch::NoGradGuard ng;
    for (auto& kv : block.named_parameters(/*recurse=*/true)) {
        auto& dst = kv.value();
        if (!dst.defined()) continue;
        dst.set_data(at::empty({1},
            at::TensorOptions().device(torch::kCPU).dtype(dst.scalar_type())));
    }
}

// Streamed forward — same numerics as forward(), but each block is streamed in
// immediately before its forward and unloaded immediately after. This is the
// exact loop the pipeline used to run as Impl::dit_forward_streamed; the module
// now drives it off its own streamer_ (file/device/dtype) and params_.
// FINDING E: compute the step-INVARIANT inputs once. txt_in(ctx) and the two
// RoPE embeds depend only on ctx / x_ids / ctx_ids — constant across a denoise
// loop. Pulling them here lets the pipeline hoist them out of the per-step loop;
// the math is byte-identical to computing them inline every step.
Flux2DiTImpl::StreamedPrecompute Flux2DiTImpl::precompute_streamed(
    const torch::Tensor& x_ids,
    const torch::Tensor& ctx,
    const torch::Tensor& ctx_ids)
{
    StreamedPrecompute pre;
    pre.num_txt = ctx.size(1);
    pre.txt     = txt_in->forward(ctx);
    pre.pe_x    = pe_embedder.forward(x_ids);
    pre.pe_ctx  = pe_embedder.forward(ctx_ids);
    return pre;
}

torch::Tensor Flux2DiTImpl::forward_streamed(
    const torch::Tensor& x,
    const torch::Tensor& x_ids,
    const torch::Tensor& timesteps,
    const torch::Tensor& ctx,
    const torch::Tensor& ctx_ids,
    const torch::Tensor& guidance)
{
    // Byte-identical legacy entry: precompute the step-invariant tensors in the
    // SAME order they were computed inline before, then run the per-step body.
    auto pre = precompute_streamed(x_ids, ctx, ctx_ids);
    return forward_streamed(x, timesteps, guidance, pre);
}

torch::Tensor Flux2DiTImpl::forward_streamed(
    const torch::Tensor& x,
    const torch::Tensor& timesteps,
    const torch::Tensor& guidance,
    const StreamedPrecompute& pre)
{
    TORCH_CHECK(streamer_.enabled(),
                "Flux2DiT::forward_streamed called without a streaming source");
    const int64_t num_txt = pre.num_txt;
    // timestep_embedding returns fp32; downcast to the model dtype (x) before
    // the time_in / guidance_in MLP weights.
    auto time_emb = sinusoidal_timestep_embedding(timesteps, 256, /*max_period=*/10000.0, /*time_factor=*/1000.0).to(x.scalar_type());
    auto vec = time_in->forward(time_emb);
    if (params_.use_guidance_embed) {
        auto g_emb = sinusoidal_timestep_embedding(guidance, 256, /*max_period=*/10000.0, /*time_factor=*/1000.0).to(x.scalar_type());
        vec = vec + guidance_in->forward(g_emb);
    }
    auto mod_img = double_stream_modulation_img->forward(vec);
    auto mod_txt = double_stream_modulation_txt->forward(vec);
    auto mod_sgl = single_stream_modulation->forward(vec).first;

    auto img = img_in->forward(x);
    const auto& txt    = pre.txt;
    const auto& pe_x   = pre.pe_x;
    const auto& pe_ctx = pre.pe_ctx;

    // txt is mutated by the double-stream blocks below (r.second). Work on a
    // shallow copy of the precomputed handle so the per-step loop never
    // clobbers the hoisted constant (the original inline code computed a fresh
    // txt each step; this preserves that semantics while sharing the compute).
    auto txt_run = txt;
    for (size_t i = 0; i < double_blocks->size(); ++i) {
        auto* blk = double_blocks[i]->as<DoubleStreamBlockImpl>();
        const std::string prefix = "double_blocks." + std::to_string(i) + ".";
        stream_load_block(*blk, prefix);
        auto r = blk->forward(img, txt_run, pe_x, pe_ctx, mod_img, mod_txt);
        img = r.first; txt_run = r.second;
        stream_unload_block(*blk);
    }
    auto stream = torch::cat({txt_run, img}, /*dim=*/1);
    auto pe_full = torch::cat({pe_ctx, pe_x}, /*dim=*/2);
    for (size_t i = 0; i < single_blocks->size(); ++i) {
        auto* blk = single_blocks[i]->as<SingleStreamBlockImpl>();
        const std::string prefix = "single_blocks." + std::to_string(i) + ".";
        stream_load_block(*blk, prefix);
        stream = blk->forward(stream, pe_full, mod_sgl);
        stream_unload_block(*blk);
    }
    auto img_out = stream.slice(/*dim=*/1, num_txt);
    return final_layer->forward(img_out, vec);
}

}  // namespace foxburrow
