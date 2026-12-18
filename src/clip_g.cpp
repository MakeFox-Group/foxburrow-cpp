#include "foxburrow/attention_plan.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/block_prefetcher.hpp"

#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/plan_access.hpp"

#include <stdexcept>

namespace foxburrow {

// ---------- Attention (fused QKV) ----------

CLIPGAttentionImpl::CLIPGAttentionImpl(int hidden_size, int num_heads)
    : num_heads_(num_heads), head_dim_(hidden_size / num_heads) {
    if (hidden_size % num_heads != 0) {
        throw std::invalid_argument("CLIP-G hidden_size not divisible by num_heads");
    }
    in_proj_weight = register_parameter(
        "in_proj_weight",
        nn::construction_empty({3 * hidden_size, hidden_size}), /*requires_grad=*/false);
    in_proj_bias = register_parameter(
        "in_proj_bias",
        nn::construction_empty({3 * hidden_size}), /*requires_grad=*/false);
    out_proj = register_module("out_proj", foxburrow::nn::Linear(hidden_size, hidden_size));
}

torch::Tensor CLIPGAttentionImpl::forward(const torch::Tensor& x) {
    const auto B = fb::dim(x, 0);
    const auto T = fb::dim(x, 1);
    const auto H = num_heads_ * head_dim_;

    // qkv: [B, T, 3H]
    auto qkv = fb::linear(x, in_proj_weight, in_proj_bias);

    // At-output LoRA for the fused qkv (te2 q/k/v_proj live on row-slices).
    for (const auto& l : qkv_loras) {
        torch::Tensor delta;
        if (l.A.defined() && l.B.defined())
            delta = fb::matmul(fb::matmul(x, l.A.transpose(0, 1)), l.B.transpose(0, 1));
        else if (l.D.defined())
            delta = fb::matmul(x, l.D.transpose(0, 1));
        if (delta.defined()) {
            if (l.scale != 1.0f) delta.mul_(l.scale);
            if (delta.scalar_type() != qkv.scalar_type()) delta = delta.to(qkv.scalar_type());
            if (l.row_size > 0)
                qkv.slice(-1, l.row_offset, l.row_offset + l.row_size).add_(delta);
            else
                qkv.add_(delta);
        }
    }

    // Each part of the fused projection, with its training adapter for this
    // step (none on every inference path).
    const auto part = [&](int index) {
        auto slice = qkv.slice(-1, index * H, (index + 1) * H);
        if (const auto* adapter = train::AdapterScope::find(&adapter_tags[static_cast<std::size_t>(index)]))
            slice = train::apply_linear_adapter(*adapter, x, slice,
                in_proj_weight.narrow(0, index * H, H), in_proj_bias.narrow(0, index * H, H));
        return fb::view(slice.contiguous(), {B, T, num_heads_, head_dim_}).transpose(1, 2);
    };
    auto q = part(0);
    auto k = part(1);
    auto v = part(2);

    auto out = foxburrow::managed_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/true);

    out = fb::view(out.transpose(1, 2).contiguous(), {B, T, H});
    return out_proj->forward(out);
}

// ---------- MLP (OpenCLIP naming: c_fc / c_proj, GELU activation) ----------

CLIPGMLPImpl::CLIPGMLPImpl(int hidden_size, int ffn_size) {
    c_fc   = register_module("c_fc",   foxburrow::nn::Linear(hidden_size, ffn_size));
    c_proj = register_module("c_proj", foxburrow::nn::Linear(ffn_size, hidden_size));
}

torch::Tensor CLIPGMLPImpl::forward(const torch::Tensor& x) {
    auto h = c_fc->forward(x);
    h = torch::gelu(h);  // OpenCLIP uses standard GELU, not QuickGELU.
    return c_proj->forward(h);
}

// ---------- ResBlock ----------

CLIPGResBlockImpl::CLIPGResBlockImpl(int hidden_size, int num_heads, int ffn_size) {
    attn = register_module("attn", CLIPGAttention(hidden_size, num_heads));
    ln_1 = register_module("ln_1",
        foxburrow::nn::LayerNorm(static_cast<int64_t>(hidden_size), 1e-5));
    mlp  = register_module("mlp",  CLIPGMLP(hidden_size, ffn_size));
    ln_2 = register_module("ln_2",
        foxburrow::nn::LayerNorm(static_cast<int64_t>(hidden_size), 1e-5));
}

torch::Tensor CLIPGResBlockImpl::forward(const torch::Tensor& x) {
    auto h = x + attn->forward(ln_1->forward(x));
    h     = h + mlp ->forward(ln_2->forward(h));
    return h;
}

// ---------- Transformer (stack of resblocks) ----------

CLIPGTransformerImpl::CLIPGTransformerImpl(int hidden_size, int num_heads, int ffn_size, int num_layers) {
    resblocks = register_module("resblocks", torch::nn::ModuleList());
    for (int i = 0; i < num_layers; ++i) {
        resblocks->push_back(CLIPGResBlock(hidden_size, num_heads, ffn_size));
    }
}

// ---------- Top-level encoder ----------

CLIPGEncoderImpl::CLIPGEncoderImpl(int hidden_size, int num_heads, int ffn_size,
                                   int num_layers, int vocab_size, int max_pos)
    : num_layers_(num_layers), hidden_size_(hidden_size), max_pos_(max_pos)
{
    token_embedding = register_module("token_embedding",
        foxburrow::nn::Embedding(vocab_size, hidden_size));
    positional_embedding = register_parameter(
        "positional_embedding",
        nn::construction_empty({max_pos, hidden_size}), /*requires_grad=*/false);
    transformer = register_module("transformer",
        CLIPGTransformer(hidden_size, num_heads, ffn_size, num_layers));
    ln_final = register_module("ln_final",
        foxburrow::nn::LayerNorm(static_cast<int64_t>(hidden_size), 1e-5));
    text_projection = register_parameter(
        "text_projection",
        nn::construction_empty({hidden_size, hidden_size}), /*requires_grad=*/false);
}

std::pair<torch::Tensor, torch::Tensor>
CLIPGEncoderImpl::forward(const torch::Tensor& input_ids, int return_layer,
                          const torch::Tensor& keep, const torch::Tensor& replace) {
    const auto T = fb::dim(input_ids, -1);
    auto x = token_embedding->forward(input_ids);
    if (replace.defined()) x = x * keep + replace;
    // positional_embedding is shape [max_pos, hidden]; broadcast over batch.
    x = x + fb::slice(positional_embedding, 0, 0, T).unsqueeze(0);

    const int n = num_layers_;
    const int target = (return_layer < 0) ? (n + return_layer + 1) : return_layer;
    if (target < 1 || target > n) {
        throw std::out_of_range("CLIP-G return_layer out of range");
    }

    torch::Tensor h = x;
    torch::Tensor seq_out;  // captured at `target`-th layer
    const auto layer = [&](std::size_t i) {
        h = transformer->resblocks[i]->as<CLIPGResBlockImpl>()->forward(h);
        if (i + 1 == static_cast<std::size_t>(target)) {
            seq_out = h;  // hidden state after `target`-th layer (no ln_final)
        }
    };
    if (stream_host && !stream_session)
        throw std::logic_error("streamed CLIP-G has no execution session");
    run_blocks(stream_session.get(), 0, static_cast<std::size_t>(n), layer);

    // Pooled output: from FINAL layer + ln_final + select EOS row + @ text_projection.
    auto last = ln_final->forward(h);
    // EOS position: argmax of input_ids along last dim (BOS=49406 < EOS=49407 < pad).
    // For CLIP-G we pad with 0, so EOS is the max id in each row.
    auto eos_idx = input_ids.argmax(/*dim=*/-1);  // [B]
    auto batch_idx = fb::arange(fb::dim(input_ids, 0), input_ids.options().dtype(torch::kLong));
    auto eos_features = last.index({batch_idx, eos_idx});  // [B, hidden]
    auto pooled = fb::matmul(eos_features, text_projection);

    if (!seq_out.defined()) seq_out = h;  // safety, shouldn't happen
    return {seq_out, pooled};
}

std::pair<torch::Tensor, torch::Tensor>
CLIPGEncoderImpl::forward_masked(const torch::Tensor& input_ids, const torch::Tensor& eos_mask,
                                 int return_layer) {
    if (stream_host) throw std::logic_error("CLIP-G training forward requires a resident encoder");
    const auto T = fb::dim(input_ids, -1);
    const int n = num_layers_;
    const int target = (return_layer < 0) ? (n + return_layer + 1) : return_layer;
    if (target < 1 || target > n) throw std::out_of_range("CLIP-G return_layer out of range");
    if (fb::rank(eos_mask) != 3 || fb::dim(eos_mask, 0) != fb::dim(input_ids, 0) || fb::dim(eos_mask, 1) != T
        || fb::dim(eos_mask, 2) != 1)
        throw std::invalid_argument("CLIP-G EOS mask must be [B, T, 1]");
    auto h = token_embedding->forward(input_ids) + fb::slice(positional_embedding, 0, 0, T).unsqueeze(0);
    torch::Tensor seq_out;
    for (int i = 0; i < n; ++i) {
        h = transformer->resblocks[static_cast<std::size_t>(i)]->as<CLIPGResBlockImpl>()->forward(h);
        if (i + 1 == target) seq_out = h;
    }
    const auto eos_features = (ln_final->forward(h) * eos_mask).sum(std::vector<std::int64_t>{1});
    return {seq_out, fb::matmul(eos_features, text_projection)};
}

// ---------- Build helper ----------

CLIPGEncoder build_clip_g_from_safetensors(
    SafetensorsFile& weights, torch::Device device, c10::ScalarType dtype)
{
    auto m = CLIPGEncoder();
    m->to(device, dtype);
    auto stats = load_state_dict_with_prefix(
        *m, weights,
        "conditioner.embedders.1.model.",
        device, dtype);
    (void)stats;
    return m;
}

}  // namespace foxburrow
