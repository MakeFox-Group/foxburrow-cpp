#include "foxburrow/attention_plan.hpp"
#include "foxburrow/tagger.hpp"

#include "foxburrow/image_io.hpp"
#include "foxburrow/state_dict_loader.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace foxburrow {

namespace {

constexpr double kViTNormEps = 1e-6;

foxburrow::nn::LayerNorm make_layernorm(int dim) {
    return foxburrow::nn::LayerNorm(std::vector<int64_t>{dim}, kViTNormEps, /*affine=*/true);
}

}  // namespace

// ---------- SigLIPBlock ----------

SigLIPBlockImpl::SigLIPBlockImpl(int dim, int num_heads, int mlp_hidden)
    : num_heads_(num_heads), head_dim_(dim / num_heads)
{
    if (dim % num_heads != 0) throw std::invalid_argument("SigLIPBlock: dim % heads != 0");
    norm1   = register_module("norm1",   make_layernorm(dim));
    qkv     = register_module("qkv",     foxburrow::nn::Linear(dim, 3 * dim, /*bias=*/true));
    proj    = register_module("proj",    foxburrow::nn::Linear(dim, dim,     /*bias=*/true));
    norm2   = register_module("norm2",   make_layernorm(dim));
    mlp_fc1 = register_module("mlp_fc1", foxburrow::nn::Linear(dim, mlp_hidden, /*bias=*/true));
    mlp_fc2 = register_module("mlp_fc2", foxburrow::nn::Linear(mlp_hidden, dim, /*bias=*/true));
}

torch::Tensor SigLIPBlockImpl::forward(const torch::Tensor& x) {
    // ---- attention sub-block ----
    auto y = norm1->forward(x);                              // [B, N, D]
    auto qkv_out = qkv->forward(y);                          // [B, N, 3D]
    auto B = x.size(0), N = x.size(1);
    auto split = qkv_out.chunk(3, /*dim=*/-1);
    // [B, N, D] -> [B, N, H, d] -> [B, H, N, d]
    auto q = split[0].view({B, N, num_heads_, head_dim_}).transpose(1, 2);
    auto k = split[1].view({B, N, num_heads_, head_dim_}).transpose(1, 2);
    auto v = split[2].view({B, N, num_heads_, head_dim_}).transpose(1, 2);
    auto attn = foxburrow::managed_attention(
        q, k, v, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
    // [B, H, N, d] -> [B, N, H, d] -> [B, N, D]
    attn = attn.transpose(1, 2).contiguous().view({B, N, num_heads_ * head_dim_});
    auto x1 = x + proj->forward(attn);

    // ---- MLP sub-block ----
    auto y2 = norm2->forward(x1);
    auto h  = torch::gelu(mlp_fc1->forward(y2));
    auto x2 = x1 + mlp_fc2->forward(h);
    return x2;
}

// ---------- AttentionPoolLatent ----------

AttentionPoolLatentImpl::AttentionPoolLatentImpl(int dim, int num_heads, int mlp_hidden)
    : num_heads_(num_heads), head_dim_(dim / num_heads)
{
    if (dim % num_heads != 0) throw std::invalid_argument("AttentionPoolLatent: dim % heads != 0");
    latent  = register_parameter("latent", torch::empty({1, 1, dim}));
    q       = register_module("q",       foxburrow::nn::Linear(dim, dim,     /*bias=*/true));
    kv      = register_module("kv",      foxburrow::nn::Linear(dim, 2 * dim, /*bias=*/true));
    proj    = register_module("proj",    foxburrow::nn::Linear(dim, dim,     /*bias=*/true));
    norm    = register_module("norm",    make_layernorm(dim));
    mlp_fc1 = register_module("mlp_fc1", foxburrow::nn::Linear(dim, mlp_hidden, /*bias=*/true));
    mlp_fc2 = register_module("mlp_fc2", foxburrow::nn::Linear(mlp_hidden, dim, /*bias=*/true));
}

torch::Tensor AttentionPoolLatentImpl::forward(const torch::Tensor& x) {
    // x: [B, N, D] (N = 729 patch tokens).
    const auto B = x.size(0);
    const auto N = x.size(1);
    const auto D = x.size(2);

    // Expand the single learned latent into [B, 1, D] and project to q.
    auto q_latent = latent.expand({B, -1, -1}).to(x.dtype());
    // [B, 1, D] → [B, 1, H, d] → [B, H, 1, d]
    auto q_proj = q->forward(q_latent)
                   .view({B, 1, num_heads_, head_dim_})
                   .transpose(1, 2);

    // [B, N, 2D] → [2, B, H, N, d]
    auto kv_proj = kv->forward(x)
                     .view({B, N, 2, num_heads_, head_dim_})
                     .permute({2, 0, 3, 1, 4});
    auto k_proj = kv_proj[0];
    auto v_proj = kv_proj[1];

    auto attn = foxburrow::managed_attention(
        q_proj, k_proj, v_proj, /*attn_mask=*/{}, /*dropout_p=*/0.0, /*is_causal=*/false);
    // [B, H, 1, d] → [B, 1, H, d] → [B, 1, D]
    attn = attn.transpose(1, 2).contiguous().view({B, 1, D});
    auto attn_proj = proj->forward(attn);

    // Residual #1: latent + attention output.
    auto pooled = attn_proj + q_latent;

    // Residual #2: pooled + MLP(norm(pooled)).
    auto h  = norm->forward(pooled);
    h = mlp_fc2->forward(torch::gelu(mlp_fc1->forward(h)));
    pooled = pooled + h;

    return pooled.squeeze(1);   // [B, D]
}

// ---------- GatedHead ----------

GatedHeadImpl::GatedHeadImpl(int in_dim, int num_classes) : num_classes_(num_classes) {
    linear = register_module("linear",
        foxburrow::nn::Linear(in_dim, 2 * num_classes, /*bias=*/true));
}

torch::Tensor GatedHeadImpl::forward(const torch::Tensor& x) {
    auto y = linear->forward(x);                    // [B, 2N]
    auto a = torch::sigmoid(y.slice(-1, 0, num_classes_));
    auto g = torch::sigmoid(y.slice(-1, num_classes_, 2 * num_classes_));
    return a * g;
}

// ---------- SigLIPViTTagger ----------

SigLIPViTTaggerImpl::SigLIPViTTaggerImpl(int num_classes) : num_classes_(num_classes) {
    patch_embed_proj = register_module(
        "patch_embed_proj",
        foxburrow::nn::Conv2d(3, kJTPEmbedDim,
                              /*kernel=*/kJTPPatchSize,
                              /*stride=*/kJTPPatchSize,
                              /*padding=*/0,
                              /*dilation=*/1,
                              /*groups=*/1,
                              /*bias=*/true));
    pos_embed = register_parameter(
        "pos_embed", torch::empty({1, kJTPNumPatches, kJTPEmbedDim}));

    blocks = register_module("blocks", torch::nn::ModuleList());
    for (int i = 0; i < kJTPDepth; ++i) {
        blocks->push_back(SigLIPBlock(kJTPEmbedDim, kJTPNumHeads, kJTPMlpHidden));
    }

    norm      = register_module("norm",      make_layernorm(kJTPEmbedDim));
    attn_pool = register_module("attn_pool", AttentionPoolLatent(kJTPEmbedDim, kJTPNumHeads, kJTPMlpHidden));
    head      = register_module("head",      GatedHead(kJTPEmbedDim, num_classes));
}

torch::Tensor SigLIPViTTaggerImpl::forward(const torch::Tensor& x) {
    // x: [B, 3, 384, 384]
    auto h = patch_embed_proj->forward(x);                   // [B, D, 27, 27]
    h = h.flatten(/*start_dim=*/2).transpose(1, 2);          // [B, 729, D]
    h = h + pos_embed.to(h.dtype());

    for (std::size_t i = 0; i < blocks->size(); ++i) {
        h = blocks[i]->as<SigLIPBlockImpl>()->forward(h);
    }
    h = norm->forward(h);
    h = attn_pool->forward(h);                               // [B, D]
    return head->forward(h);                                 // [B, num_classes]
}

// ---------- Weight loader ----------

// Mapper from our register-name convention to the safetensors keys used by
// timm + JTP. The structural difference is small:
//   our `patch_embed_proj.weight`   ↔ file `patch_embed.proj.weight`
//   our `blocks.N.qkv.weight`       ↔ file `blocks.N.attn.qkv.weight`
//   our `blocks.N.proj.weight`      ↔ file `blocks.N.attn.proj.weight`
//   our `blocks.N.mlp_fc1.weight`   ↔ file `blocks.N.mlp.fc1.weight`
//   our `blocks.N.mlp_fc2.weight`   ↔ file `blocks.N.mlp.fc2.weight`
//   our `attn_pool.mlp_fc1.weight`  ↔ file `attn_pool.mlp.fc1.weight`
//   our `attn_pool.mlp_fc2.weight`  ↔ file `attn_pool.mlp.fc2.weight`
// All other keys (norm1/2, head.linear, attn_pool.{q,kv,proj,latent,norm},
// pos_embed) match the file directly.
static std::optional<std::string> jtp_key_mapper(const std::string& name) {
    // patch_embed_proj.* → patch_embed.proj.*
    if (name.rfind("patch_embed_proj.", 0) == 0) {
        return "patch_embed.proj." + name.substr(std::string("patch_embed_proj.").size());
    }
    // blocks.N.qkv.* / blocks.N.proj.* → blocks.N.attn.qkv.* / blocks.N.attn.proj.*
    if (name.rfind("blocks.", 0) == 0) {
        // find the dot after the N
        auto first_dot = name.find('.');
        auto second_dot = name.find('.', first_dot + 1);
        if (second_dot == std::string::npos) return name;
        const std::string block_prefix = name.substr(0, second_dot + 1);   // "blocks.N."
        const std::string tail = name.substr(second_dot + 1);
        if (tail.rfind("qkv.", 0) == 0)
            return block_prefix + "attn.qkv." + tail.substr(4);
        if (tail.rfind("proj.", 0) == 0)
            return block_prefix + "attn.proj." + tail.substr(5);
        if (tail.rfind("mlp_fc1.", 0) == 0)
            return block_prefix + "mlp.fc1." + tail.substr(8);
        if (tail.rfind("mlp_fc2.", 0) == 0)
            return block_prefix + "mlp.fc2." + tail.substr(8);
        return name;   // norm1/norm2 keep their names
    }
    // attn_pool.mlp_fc1/2.* → attn_pool.mlp.fc1/2.*
    if (name.rfind("attn_pool.mlp_fc1.", 0) == 0)
        return "attn_pool.mlp.fc1." + name.substr(std::string("attn_pool.mlp_fc1.").size());
    if (name.rfind("attn_pool.mlp_fc2.", 0) == 0)
        return "attn_pool.mlp.fc2." + name.substr(std::string("attn_pool.mlp_fc2.").size());
    // Everything else (head.linear.*, attn_pool.{q,kv,proj,latent,norm}.*,
    // norm.*, pos_embed) maps 1:1.
    return name;
}

LoadedTagger build_jtp_tagger(const std::filesystem::path& weights_path,
                              const std::filesystem::path& tags_json_path,
                              torch::Device device,
                              c10::ScalarType dtype)
{
    // ---- Load tags.json: {tag_name: class_index} ----
    std::ifstream tf(tags_json_path);
    if (!tf) {
        throw std::runtime_error("tagger: cannot open tags file " + tags_json_path.string());
    }
    nlohmann::json tags_json = nlohmann::json::parse(tf);
    if (!tags_json.is_object()) {
        throw std::runtime_error("tagger: tags.json is not an object");
    }
    // Two-pass: a valid tag file may be SPARSE (max index >= key count, or gaps), so size to
    // max_index+1 rather than the key count and reject only genuinely-invalid (negative) indices;
    // unfilled slots get a placeholder so num_classes stays consistent with the model head (audit:
    // the old size==key-count + `idx >= size` check hard-failed sparse files and let dup indices
    // silently blank slots).
    int max_index = -1;
    for (auto it = tags_json.begin(); it != tags_json.end(); ++it) {
        const int idx = it.value().get<int>();
        if (idx < 0)
            throw std::runtime_error("tagger: negative index in tags.json");
        if (idx > max_index) max_index = idx;
    }
    std::vector<std::string> tags(static_cast<size_t>(max_index + 1));
    std::vector<bool> filled(tags.size(), false);
    for (auto it = tags_json.begin(); it != tags_json.end(); ++it) {
        const int idx = it.value().get<int>();
        // Display tags use spaces, not underscores (matches inference_gradio.py).
        std::string name = it.key();
        for (auto& c : name) if (c == '_') c = ' ';
        if (filled[idx])
            spdlog::warn("tagger: duplicate class index {} in tags.json ('{}' overwrites prior)", idx, name);
        tags[idx] = std::move(name);
        filled[idx] = true;
    }
    for (size_t i = 0; i < tags.size(); ++i)
        if (!filled[i]) tags[i] = "tag_" + std::to_string(i);   // placeholder for unfilled gap slots
    const int num_classes = static_cast<int>(tags.size());
    spdlog::info("tagger: loaded {} tags from {}", num_classes, tags_json_path.string());

    // ---- Build module and load weights ----
    auto model = SigLIPViTTagger(num_classes);
    model->to(device, dtype);
    auto wf = SafetensorsFile::open(weights_path);
    auto stats = load_state_dict(*model, *wf, jtp_key_mapper, device, dtype);
    if (!stats.missing.empty() || !stats.shape_mismatches.empty()) {
        spdlog::warn("tagger: state-dict load reported missing={} mismatched={}",
                     stats.missing.size(), stats.shape_mismatches.size());
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.missing.size(), 5); ++i) {
            spdlog::warn("  MISSING: {}", stats.missing[i]);
        }
        for (std::size_t i = 0; i < std::min<std::size_t>(stats.shape_mismatches.size(), 5); ++i) {
            spdlog::warn("  MISMATCH: {}", stats.shape_mismatches[i]);
        }
    }
    model->eval();
    spdlog::info("tagger: loaded {} params ({:.1f} MiB) to {} @ {}",
                 stats.params_loaded, stats.bytes_copied / (1024.0 * 1024.0),
                 device.str(), c10::toString(dtype));

    return {model, std::move(tags)};
}

// ---------- Preprocessing ----------

namespace {

// Aspect-preserving fit into target_size × target_size. Returns dims [new_h, new_w]
// after resize (both ≤ target_size); the caller pads/center-crops separately.
std::pair<int64_t, int64_t> fit_dims(int64_t h, int64_t w, int target) {
    const double scale = std::min(double(target) / h, double(target) / w);
    int64_t nh = std::min<int64_t>(std::llround(h * scale), target);
    int64_t nw = std::min<int64_t>(std::llround(w * scale), target);
    return {std::max<int64_t>(1, nh), std::max<int64_t>(1, nw)};
}

}  // namespace

torch::Tensor jtp_preprocess(const torch::Tensor& rgba_u8_hwc,
                             torch::Device device,
                             c10::ScalarType dtype)
{
    if (rgba_u8_hwc.dim() != 3) {
        throw std::invalid_argument("jtp_preprocess: input must be [H, W, C]");
    }
    if (rgba_u8_hwc.scalar_type() != torch::kUInt8) {
        throw std::invalid_argument("jtp_preprocess: input must be uint8");
    }
    const auto C_in = rgba_u8_hwc.size(2);
    if (C_in != 3 && C_in != 4) {
        throw std::invalid_argument("jtp_preprocess: expected 3 or 4 channel input");
    }

    // Step 1: Lanczos-3 aspect-fit resize (matches PIL within ±1 LSB).
    // We resize the uint8 image BEFORE converting to float, exactly like PIL
    // does, so the per-output renormalization in stb's resize and PIL's
    // precompute_coeffs see the same input space.
    auto dims = fit_dims(rgba_u8_hwc.size(0), rgba_u8_hwc.size(1), kJTPImageSize);
    torch::Tensor resized;
    if (dims.first != rgba_u8_hwc.size(0) || dims.second != rgba_u8_hwc.size(1)) {
        resized = lanczos_resize_u8(rgba_u8_hwc,
                                    static_cast<int>(dims.first),
                                    static_cast<int>(dims.second));
    } else {
        resized = rgba_u8_hwc.contiguous();
    }

    // Step 2: [H, W, C] uint8 → [1, C, H, W] float32 in [0, 1].
    auto x = resized.to(torch::kFloat32).div_(255.0f)
                    .permute({2, 0, 1}).unsqueeze(0).contiguous();

    // Step 3: Composite alpha (if present) over solid gray 0.5.
    if (C_in == 4) {
        auto rgb   = x.slice(1, 0, 3);
        auto alpha = x.slice(1, 3, 4);
        rgb = rgb * alpha + (1.0f - alpha) * 0.5f;
        x = rgb;
    }

    // Pad or center-crop to exactly 384×384. After fit_dims at least one dim
    // equals 384; the other is ≤ 384, so we right/bottom-pad with gray 0.5.
    const int64_t Ht = x.size(2), Wt = x.size(3);
    if (Ht < kJTPImageSize || Wt < kJTPImageSize) {
        auto canvas = torch::full({1, 3, kJTPImageSize, kJTPImageSize}, 0.5f,
                                  torch::TensorOptions().dtype(torch::kFloat32));
        canvas.slice(2, 0, Ht).slice(3, 0, Wt).copy_(x);
        x = canvas;
    } else if (Ht > kJTPImageSize || Wt > kJTPImageSize) {
        const int64_t y0 = (Ht - kJTPImageSize) / 2;
        const int64_t x0 = (Wt - kJTPImageSize) / 2;
        x = x.slice(2, y0, y0 + kJTPImageSize).slice(3, x0, x0 + kJTPImageSize);
    }

    // Normalize mean=0.5 std=0.5  →  (x - 0.5) / 0.5  =  x*2 - 1.
    x = x.mul(2.0f).sub_(1.0f);

    return x.to(device, dtype, /*non_blocking=*/false, /*copy=*/false);
}

// ---------- Top-K ----------

std::vector<TagResult> jtp_top_tags(const torch::Tensor& probs,
                                    const std::vector<std::string>& tags,
                                    float threshold, int top_k)
{
    auto p = probs.to(torch::kFloat32).cpu().contiguous();
    if (p.dim() != 1) throw std::invalid_argument("jtp_top_tags: probs must be 1-D");
    const auto n = p.size(0);
    if (n != static_cast<int64_t>(tags.size())) {
        throw std::invalid_argument("jtp_top_tags: probs/tags size mismatch");
    }

    auto [values, indices] = p.topk(std::min<int64_t>(top_k, n));
    auto v = values.contiguous();
    auto i = indices.to(torch::kLong).contiguous();

    std::vector<TagResult> out;
    out.reserve(static_cast<size_t>(top_k));
    auto* v_ptr = v.data_ptr<float>();
    auto* i_ptr = i.data_ptr<int64_t>();
    for (int64_t k = 0; k < v.size(0); ++k) {
        const float score = v_ptr[k];
        if (score < threshold) break;
        out.push_back({tags[i_ptr[k]], score});
    }
    return out;
}

}  // namespace foxburrow
