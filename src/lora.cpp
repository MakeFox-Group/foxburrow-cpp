#include "foxburrow/lora.hpp"

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/clip_g.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>

namespace foxburrow {

namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    if (suffix.size() > s.size()) return false;
    return std::equal(suffix.rbegin(), suffix.rend(), s.rbegin());
}

std::string to_lora_stem(const std::string& module_param_name) {
    // Strip the trailing ".weight" and replace '.' with '_'.
    std::string s = module_param_name;
    if (ends_with(s, ".weight")) s.erase(s.size() - 7);
    std::replace(s.begin(), s.end(), '.', '_');
    return s;
}

// ---------------------------------------------------------------------------
// SDXL SGM → diffusers LoRA stem remapping.
//
// SDXL LoRAs in the wild come in two flavors of UNet key naming:
//   • SGM / kohya-ss default: `lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q`
//   • diffusers / many civitai uploads: `lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q`
//
// Our UNet is SGM-named (input_blocks / middle_block / output_blocks), so the
// to_lora_stem above always produces SGM keys. apply_lora's first lookup hits
// SGM-named files directly. When that misses, we try the diffusers-equivalent
// for the same parameter — so the SAME apply_lora call works against both.
//
// The mapping is FIXED for SDXL's UNet topology (3 channel-mult stages,
// attention only in stages 1 and 2 of the encoder / stages 0 and 1 of the
// decoder). It is NOT general to other UNets; if/when SD1.5 LoRAs become a
// concern, this table needs a per-family branch.
// ---------------------------------------------------------------------------

// SDXL UNet layout table. One row per (sgm_block_idx, sgm_sub_idx) pair.
// SdxlMap::diff is the diffusers infix (no trailing '.') that replaces
// `{block}_{N}_{sub}` in the SGM stem.
//
// Encoder (input_blocks): index 0 is conv_in (no LoRA target). 1..8 follow
// SDXL's get_unet config (channel_mult=[1,2,4], attn at stages 1 & 2).
// Decoder (output_blocks): up_blocks 0..2; last output_block of stages 0/1
// also contains an upsampler.
struct SdxlMap {
    int idx;
    int sub;
    const char* diff;
};

constexpr SdxlMap kInputMap[] = {
    {1, 0, "down_blocks_0_resnets_0"},
    {2, 0, "down_blocks_0_resnets_1"},
    {3, 0, "down_blocks_0_downsamplers_0_conv"},   // Downsample.op
    {4, 0, "down_blocks_1_resnets_0"},
    {4, 1, "down_blocks_1_attentions_0"},
    {5, 0, "down_blocks_1_resnets_1"},
    {5, 1, "down_blocks_1_attentions_1"},
    {6, 0, "down_blocks_1_downsamplers_0_conv"},
    {7, 0, "down_blocks_2_resnets_0"},
    {7, 1, "down_blocks_2_attentions_0"},
    {8, 0, "down_blocks_2_resnets_1"},
    {8, 1, "down_blocks_2_attentions_1"},
};

constexpr SdxlMap kOutputMap[] = {
    {0, 0, "up_blocks_0_resnets_0"},
    {0, 1, "up_blocks_0_attentions_0"},
    {1, 0, "up_blocks_0_resnets_1"},
    {1, 1, "up_blocks_0_attentions_1"},
    {2, 0, "up_blocks_0_resnets_2"},
    {2, 1, "up_blocks_0_attentions_2"},
    {2, 2, "up_blocks_0_upsamplers_0_conv"},
    {3, 0, "up_blocks_1_resnets_0"},
    {3, 1, "up_blocks_1_attentions_0"},
    {4, 0, "up_blocks_1_resnets_1"},
    {4, 1, "up_blocks_1_attentions_1"},
    {5, 0, "up_blocks_1_resnets_2"},
    {5, 1, "up_blocks_1_attentions_2"},
    {5, 2, "up_blocks_1_upsamplers_0_conv"},
    {6, 0, "up_blocks_2_resnets_0"},
    {7, 0, "up_blocks_2_resnets_1"},
    {8, 0, "up_blocks_2_resnets_2"},
};

// Convert an SGM-style UNet LoRA stem to its diffusers equivalent.
// Returns nullopt when the input isn't a UNet stem or the SGM index is
// outside the SDXL UNet layout (e.g. input_blocks_0 = conv_in, no LoRA
// target).
//
// `sgm_stem` looks like
//   "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q"
// Returns
//   "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q"
std::optional<std::string> sgm_to_diffusers_unet_stem(const std::string& sgm_stem) {
    constexpr std::string_view kPrefix = "lora_unet_";
    if (sgm_stem.compare(0, kPrefix.size(), kPrefix) != 0) return std::nullopt;
    std::string_view rest{sgm_stem.data() + kPrefix.size(),
                          sgm_stem.size() - kPrefix.size()};

    auto try_table = [&](std::string_view tag, const SdxlMap* table, std::size_t N)
        -> std::optional<std::string>
    {
        if (rest.compare(0, tag.size(), tag) != 0) return std::nullopt;
        std::string_view tail = rest.substr(tag.size());
        // tail should start with "{idx}_{sub}..." — idx is one or two
        // digits, sub is one digit, separated by '_'.
        std::size_t pos = 0;
        int idx = 0;
        while (pos < tail.size() && tail[pos] >= '0' && tail[pos] <= '9') {
            idx = idx * 10 + (tail[pos] - '0');
            ++pos;
        }
        if (pos == 0 || pos >= tail.size() || tail[pos] != '_') return std::nullopt;
        ++pos;   // skip '_'
        if (pos >= tail.size() || tail[pos] < '0' || tail[pos] > '9') return std::nullopt;
        int sub = tail[pos] - '0';
        ++pos;
        std::string_view suffix = tail.substr(pos);   // possibly empty
        for (std::size_t i = 0; i < N; ++i) {
            const auto& row = table[i];
            if (row.idx == idx && row.sub == sub) {
                std::string out;
                out.reserve(kPrefix.size() + std::strlen(row.diff) + suffix.size());
                out.append(kPrefix);
                out.append(row.diff);
                out.append(suffix);
                return out;
            }
        }
        return std::nullopt;
    };

    if (auto r = try_table("input_blocks_",
                           kInputMap, std::size(kInputMap))) return r;
    if (auto r = try_table("output_blocks_",
                           kOutputMap, std::size(kOutputMap))) return r;
    // middle_block_{0|1|2} → mid_block_{resnets_0|attentions_0|resnets_1}.
    if (rest.compare(0, 13, "middle_block_") == 0 && rest.size() >= 14) {
        const char idx = rest[13];
        std::string_view suffix = rest.substr(14);
        const char* infix = nullptr;
        switch (idx) {
            case '0': infix = "mid_block_resnets_0"; break;
            case '1': infix = "mid_block_attentions_0"; break;
            case '2': infix = "mid_block_resnets_1"; break;
            default:  return std::nullopt;
        }
        std::string out;
        out.reserve(kPrefix.size() + std::strlen(infix) + suffix.size());
        out.append(kPrefix);
        out.append(infix);
        out.append(suffix);
        return out;
    }
    return std::nullopt;
}

}  // namespace

int apply_lora(torch::nn::Module& module, SafetensorsFile& lora,
               const std::string& prefix, float scale,
               std::size_t* out_bytes)
{
    torch::NoGradGuard nograd;
    int patched = 0;
    int patched_diffusers = 0;   // diagnostic: how many keys came via remap
    std::size_t lora_bytes = 0;  // GPU bytes the at-output A/B factors add

    // AT-OUTPUT application (EXPECTATIONS §3): instead of baking the delta
    // into the bf16 `weight` (which dirties the checkpoint and forces a
    // reload before the next non-matching job), we push the low-rank
    // factors onto each LinearImpl's `loras` list. forward() folds
    // `scale*(x@A.T)@B.T` into the GEMM output. The weight stays pristine,
    // so the factors are a SEPARATE, independently-evictable GPU residency
    // (registered with a shorter-TTL evict_priority by the caller), and the
    // no-LoRA hot path is byte-identical (the `loras` list stays empty).
    for (auto& kv : module.named_modules(/*name_prefix=*/std::string(),
                                         /*recurse=*/true)) {
        auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get());
        auto* cv  = dynamic_cast<foxburrow::nn::Conv2dImpl*>(kv.value().get());
        if (!lin && !cv) continue;
        const torch::Tensor& target = lin ? lin->weight : cv->weight;
        if (!target.defined()) continue;
        const std::string& mod_name = kv.key();   // e.g. input_blocks.1.0.proj_in

        // Candidate file stems for this module, matching A1111/Forge key forms:
        //   1. kohya SGM:       prefix + underscored(mod_name)
        //   2. kohya diffusers: SGM→diffusers remap of (1)
        //   3. native:          "diffusion_model." + dotted(mod_name)  [UNet only]
        // The native form (used by OneTrainer / ComfyUI exports) mirrors the
        // model's own state-dict path and was previously unmatched entirely.
        const std::string sgm_stem = prefix + to_lora_stem(mod_name + ".weight");
        std::array<std::string, 4> cands;
        int ncand = 0;
        cands[ncand++] = sgm_stem;
        int diffusers_idx = -1;
        if (auto d = sgm_to_diffusers_unet_stem(sgm_stem)) {
            // d = "lora_unet_<diffusers_underscored>". Also try the LyCORIS
            // diffusers export, which uses the SAME path with a "lycoris_"
            // prefix (e.g. lycoris_down_blocks_1_attentions_0_..._attn1_to_k).
            const std::string& du = *d;
            if (prefix == "lora_unet_" && du.compare(0, 10, "lora_unet_") == 0)
                cands[ncand++] = "lycoris_" + du.substr(10);
            diffusers_idx = ncand; cands[ncand++] = std::move(*d);
        }
        if (prefix == "lora_unet_") cands[ncand++] = "diffusion_model." + mod_name;

        auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };

        // Resolve which candidate the file carries + the module type.
        std::string stem;
        bool is_lora = false, is_diff = false, is_loha = false, is_lokr = false,
             is_glora = false, is_ia3 = false;
        int matched_idx = -1;
        for (int ci = 0; ci < ncand; ++ci) {
            const std::string& c = cands[ci];
            if (has(c + ".lora_down.weight") && has(c + ".lora_up.weight")) {
                stem = c; is_lora = true; matched_idx = ci; break;
            }
            if (has(c + ".hada_w1_a")) { stem = c; is_loha = true; matched_idx = ci; break; }
            if (has(c + ".lokr_w1") || has(c + ".lokr_w1_a")) {
                stem = c; is_lokr = true; matched_idx = ci; break;
            }
            if (has(c + ".a1.weight") && has(c + ".b1.weight")) {
                stem = c; is_glora = true; matched_idx = ci; break;
            }
            if (has(c + ".diff") || has(c + ".diff_b")) {
                stem = c; is_diff = true; matched_idx = ci; break;
            }
            // IA³: a bare ".weight" scale vector (+ optional ".on_input"). Checked
            // last so it can't shadow the structured types above.
            if (has(c + ".on_input") || has(c + ".weight")) {
                stem = c; is_ia3 = true; matched_idx = ci; break;
            }
            if (has(c + ".w_norm") || has(c + ".b_norm") || has(c + ".oft_blocks")) {
                // Norm / OFT — recognized but not yet implemented (need norm-layer
                // and rotation handling). Skip loudly rather than mis-apply.
                spdlog::warn("lora: unsupported module type at '{}' (norm/oft) — skipped", c);
                break;
            }
        }
        if (stem.empty()) continue;

        const auto dev = target.device();
        const auto run_dtype = target.scalar_type();
        auto mat = [&](const std::string& k) {
            return lora.materialize(k).to(dev, torch::kFloat32);
        };
        bool applied = false;

        if (is_lora) {
            auto down = mat(stem + ".lora_down.weight");
            auto up   = mat(stem + ".lora_up.weight");
            // alpha / rank scaling (Forge: alpha = file_alpha / down.shape[0]).
            float aor = 1.0f;
            if (lora.get(stem + ".alpha")) {
                float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
                const float rank = static_cast<float>(down.size(0));
                if (rank > 0.0f) aor = a / rank;
            }
            const bool has_mid = has(stem + ".lora_mid.weight");
            const bool dora    = has(stem + ".dora_scale");
            // DoRA: W' = (dora_scale / ||W + αΔ||) ⊙ (W + αΔ); apply (W'-W) as a
            // full delta (Forge weight_decompose, output-axis norm). Linear only.
            if (dora && lin && target.dim() == 2) {
                auto UD = at::mm(up.flatten(1), down.flatten(1));
                if (UD.numel() == target.numel()) {
                    auto Wf  = target.to(torch::kFloat32);
                    auto WAD = Wf + UD.reshape(target.sizes()) * aor;
                    auto wn  = WAD.norm(2, 1, true) + 1e-6;   // per-output-row L2
                    auto ds  = mat(stem + ".dora_scale").to(torch::kFloat32).reshape({-1, 1});
                    auto Dm  = WAD * (ds / wn) - Wf;
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    rec.D = Dm.to(run_dtype);
                    rec.scale = scale;
                    lora_bytes += rec.D.numel()*rec.D.element_size();
                    lin->loras.push_back(std::move(rec));
                    applied = true;
                }
            }
            // Plain 2-D Linear LoRA (no conv cp-decomp) → cheap factored A/B.
            else if (lin && !has_mid && down.dim() == 2 && up.dim() == 2 &&
                up.size(0) == target.size(0) && down.size(1) == target.size(1) &&
                up.size(1) == down.size(0)) {
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.A = down.to(run_dtype);
                rec.B = up.to(run_dtype);
                rec.scale = scale * aor;
                lora_bytes += rec.A.numel()*rec.A.element_size()
                            + rec.B.numel()*rec.B.element_size();
                lin->loras.push_back(std::move(rec));
                applied = true;
            } else {
                // Conv/LoCon (incl. cp-decomposition via lora_mid) or shape-odd
                // Linear → reconstruct the full delta. Forge cp-decomp:
                //   mat2 = mm(down.T.flatten(1), mid.T.flatten(1))
                //              .reshape([in,rank,kh,kw]).transpose(0,1)
                //   D    = mm(up.flatten(1), mat2.flatten(1)).reshape(weight)
                torch::Tensor mat2 = down;
                if (has_mid) {
                    auto mid = mat(stem + ".lora_mid.weight");
                    std::vector<int64_t> fin = {down.size(1), down.size(0),
                                                mid.size(2), mid.size(3)};
                    mat2 = at::mm(down.transpose(0, 1).flatten(1),
                                  mid.transpose(0, 1).flatten(1))
                               .reshape(fin).transpose(0, 1);
                }
                auto Dmat = at::mm(up.flatten(1), mat2.flatten(1));
                if (Dmat.numel() == target.numel()) {
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    rec.D = Dmat.reshape(target.sizes()).to(run_dtype);
                    rec.scale = scale * aor;
                    lora_bytes += rec.D.numel()*rec.D.element_size();
                    if (lin) lin->loras.push_back(std::move(rec));
                    else     cv->loras.push_back(std::move(rec));
                    applied = true;
                }
            }
        } else if (is_diff) {
            // "full" / diff module: weight += strength*diff, bias += strength*diff_b.
            foxburrow::nn::LinearImpl::LoraRec rec;
            rec.scale = scale;   // no alpha for diff (Forge)
            if (has(stem + ".diff")) {
                auto D = lora.materialize(stem + ".diff").to(dev, torch::kFloat32);
                if (D.numel() == target.numel()) {
                    rec.D = D.reshape(target.sizes()).to(run_dtype);
                    lora_bytes += rec.D.numel()*rec.D.element_size();
                    applied = true;
                }
            }
            if (has(stem + ".diff_b")) {
                auto b = lora.materialize(stem + ".diff_b").to(dev, torch::kFloat32).flatten();
                rec.bias_delta = b.to(run_dtype);
                lora_bytes += rec.bias_delta.numel()*rec.bias_delta.element_size();
                applied = true;
            }
            if (applied) {
                if (lin) lin->loras.push_back(std::move(rec));
                else     cv->loras.push_back(std::move(rec));
            }
        } else if (is_loha) {
            // LoHa: D = (w1a@w1b) ⊙ (w2a@w2b); tucker variant via hada_t1/t2.
            auto w1a = mat(stem + ".hada_w1_a"), w1b = mat(stem + ".hada_w1_b");
            auto w2a = mat(stem + ".hada_w2_a"), w2b = mat(stem + ".hada_w2_b");
            float aor = 1.0f;
            if (lora.get(stem + ".alpha")) {
                float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
                const float r = static_cast<float>(w1b.size(0));
                if (r > 0.0f) aor = a / r;
            }
            torch::Tensor m1, m2;
            if (has(stem + ".hada_t1") && has(stem + ".hada_t2")) {
                m1 = at::einsum("ijkl,jr,ip->prkl", {mat(stem + ".hada_t1"), w1b, w1a});
                m2 = at::einsum("ijkl,jr,ip->prkl", {mat(stem + ".hada_t2"), w2b, w2a});
            } else {
                m1 = at::mm(w1a, w1b);
                m2 = at::mm(w2a, w2b);
            }
            auto Dm = m1 * m2;
            if (Dm.numel() == target.numel()) {
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.D = Dm.reshape(target.sizes()).to(run_dtype);
                rec.scale = scale * aor;
                lora_bytes += rec.D.numel()*rec.D.element_size();
                if (lin) lin->loras.push_back(std::move(rec));
                else     cv->loras.push_back(std::move(rec));
                applied = true;
            }
        } else if (is_lokr) {
            // LoKr: D = kron(w1, w2). w1/w2 may be full or low-rank (a@b); w2 may
            // use a tucker einsum (lokr_t2). alpha = file_alpha / dim.
            torch::Tensor w1, w2;
            int64_t dim = 0;
            if (has(stem + ".lokr_w1")) w1 = mat(stem + ".lokr_w1");
            else { auto a = mat(stem + ".lokr_w1_a"), b = mat(stem + ".lokr_w1_b");
                   dim = b.size(0); w1 = at::mm(a, b); }
            if (has(stem + ".lokr_w2")) w2 = mat(stem + ".lokr_w2");
            else {
                auto a = mat(stem + ".lokr_w2_a"), b = mat(stem + ".lokr_w2_b");
                dim = b.size(0);
                if (has(stem + ".lokr_t2"))
                    w2 = at::einsum("ijkl,jr,ip->prkl", {mat(stem + ".lokr_t2"), b, a});
                else
                    w2 = at::mm(a, b);
            }
            if (w2.dim() == 4) w1 = w1.unsqueeze(2).unsqueeze(2);
            float aor = 1.0f;
            if (lora.get(stem + ".alpha") && dim > 0) {
                float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
                aor = a / static_cast<float>(dim);
            }
            auto Dm = at::kron(w1, w2);
            if (Dm.numel() == target.numel()) {
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.D = Dm.reshape(target.sizes()).to(run_dtype);
                rec.scale = scale * aor;
                lora_bytes += rec.D.numel()*rec.D.element_size();
                if (lin) lin->loras.push_back(std::move(rec));
                else     cv->loras.push_back(std::move(rec));
                applied = true;
            }
        } else if (is_glora) {
            // GLora (new variant): D = (W @ a1 @ a2) + (b1 @ b2). Linear only.
            if (lin && target.dim() == 2) {
                auto a1 = mat(stem + ".a1.weight").flatten(1);
                auto a2 = mat(stem + ".a2.weight").flatten(1);
                auto b1 = mat(stem + ".b1.weight").flatten(1);
                auto b2 = mat(stem + ".b2.weight").flatten(1);
                float aor = 1.0f;
                if (lora.get(stem + ".alpha")) {
                    float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
                    const float r = static_cast<float>(a2.size(0));
                    if (r > 0.0f) aor = a / r;
                }
                auto Wf = target.to(torch::kFloat32);
                auto Dm = at::mm(at::mm(Wf, a1), a2) + at::mm(b1, b2);
                if (Dm.numel() == target.numel()) {
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    rec.D = Dm.reshape(target.sizes()).to(run_dtype);
                    rec.scale = scale * aor;
                    lora_bytes += rec.D.numel()*rec.D.element_size();
                    lin->loras.push_back(std::move(rec));
                    applied = true;
                }
            }
        } else if (is_ia3) {
            // IA³: W' = W ⊙ v. As an additive delta D = W ⊙ (v-1), with v on the
            // input axis (on_input) or output axis. Linear only.
            auto v = mat(stem + ".weight").flatten();
            bool on_input = false;
            if (has(stem + ".on_input"))
                on_input = mat(stem + ".on_input").to(torch::kCPU).item<float>() != 0.0f;
            if (lin && target.dim() == 2 &&
                ((on_input  && v.size(0) == target.size(1)) ||
                 (!on_input && v.size(0) == target.size(0)))) {
                auto Wf  = target.to(torch::kFloat32);
                auto vm1 = (v - 1.0).to(torch::kFloat32);
                auto Dm  = on_input ? (Wf * vm1.reshape({1, -1}))
                                    : (Wf * vm1.reshape({-1, 1}));
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.D = Dm.to(run_dtype);
                rec.scale = scale;
                lora_bytes += rec.D.numel()*rec.D.element_size();
                lin->loras.push_back(std::move(rec));
                applied = true;
            }
        }

        if (applied) {
            ++patched;
            if (matched_idx == diffusers_idx && diffusers_idx >= 0) ++patched_diffusers;
        }
    }
    if (out_bytes) *out_bytes += lora_bytes;
    if (patched_diffusers > 0) {
        spdlog::info("lora: {}/{} weights matched via diffusers→SGM key remap "
                     "(prefix={}, scale={:.2f})",
                     patched_diffusers, patched, prefix, scale);
    }
    return patched;
}

namespace {
// Build the kohya te2 (CLIP-G) stem for a foxburrow clip_g submodule. foxburrow
// uses OpenCLIP naming (resblocks.N.attn[fused in_proj + out_proj], mlp.c_fc/
// c_proj) while kohya te2 keys are HF-CLIP (text_model.encoder.layers.N.
// self_attn.{q,k,v,out}_proj, mlp.fc1/fc2). `attn_part` (q/k/v) selects a fused
// in_proj slice; nullptr maps out_proj / mlp by suffix. Returns "" if not a te2
// target.
std::string clip_g_te2_stem(const std::string& mod_name_in, const char* attn_part) {
    // foxburrow clip_g modules live under "transformer.resblocks.N..." (the
    // checkpoint prefix conditioner.embedders.1.model. is stripped at load).
    std::string mod_name = mod_name_in;
    constexpr std::string_view kTr = "transformer.";
    if (mod_name.compare(0, kTr.size(), kTr) == 0) mod_name = mod_name.substr(kTr.size());
    constexpr std::string_view kRB = "resblocks.";
    if (mod_name.compare(0, kRB.size(), kRB) != 0) return {};
    std::size_t p = kRB.size();
    std::string L;
    while (p < mod_name.size() && mod_name[p] >= '0' && mod_name[p] <= '9') L += mod_name[p++];
    if (L.empty() || p >= mod_name.size() || mod_name[p] != '.') return {};
    const std::string rest = mod_name.substr(p + 1);
    std::string mapped;
    if (attn_part)                    mapped = std::string("self_attn_") + attn_part + "_proj";
    else if (rest == "attn.out_proj") mapped = "self_attn_out_proj";
    else if (rest == "mlp.c_fc")      mapped = "mlp_fc1";
    else if (rest == "mlp.c_proj")    mapped = "mlp_fc2";
    else return {};
    return "lora_te2_text_model_encoder_layers_" + L + "_" + mapped;
}
}  // namespace

int apply_lora_clip_g(torch::nn::Module& module, SafetensorsFile& lora,
                      float scale, std::size_t* out_bytes)
{
    torch::NoGradGuard nograd;
    int patched = 0;
    std::size_t lora_bytes = 0;
    auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };
    auto alpha_over_rank = [&](const std::string& stem, const torch::Tensor& down) {
        float aor = 1.0f;
        if (lora.get(stem + ".alpha")) {
            float a = lora.materialize(stem + ".alpha").to(torch::kCPU)
                          .to(torch::kFloat32).item<float>();
            const float r = static_cast<float>(down.size(0));
            if (r > 0.0f) aor = a / r;
        }
        return aor;
    };

    for (auto& kv : module.named_modules(std::string(), true)) {
        const std::string& name = kv.key();

        // Fused qkv attention: q/k/v map to row-slices of in_proj.
        if (auto* attn = dynamic_cast<foxburrow::CLIPGAttentionImpl*>(kv.value().get())) {
            const int H = attn->num_heads_ * attn->head_dim_;
            const auto dev = attn->in_proj_weight.device();
            const auto rd  = attn->in_proj_weight.scalar_type();
            const char* parts[3] = {"q", "k", "v"};
            for (int qi = 0; qi < 3; ++qi) {
                const std::string stem = clip_g_te2_stem(name, parts[qi]);
                if (stem.empty()) break;
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.row_offset = qi * H;
                rec.row_size   = H;
                bool ok = false;
                if (has(stem + ".lora_down.weight") && has(stem + ".lora_up.weight")) {
                    auto down = lora.materialize(stem + ".lora_down.weight").to(dev, torch::kFloat32);
                    auto up   = lora.materialize(stem + ".lora_up.weight").to(dev, torch::kFloat32);
                    if (down.dim() == 2 && up.dim() == 2 && up.size(0) == H &&
                        down.size(1) == H && up.size(1) == down.size(0)) {
                        rec.A = down.to(rd); rec.B = up.to(rd);
                        rec.scale = scale * alpha_over_rank(stem, down);
                        lora_bytes += rec.A.numel()*rec.A.element_size()
                                    + rec.B.numel()*rec.B.element_size();
                        ok = true;
                    }
                } else if (has(stem + ".diff")) {
                    auto D = lora.materialize(stem + ".diff").to(dev, torch::kFloat32);
                    if (D.dim() == 2 && D.size(0) == H && D.size(1) == H) {
                        rec.D = D.to(rd); rec.scale = scale;
                        lora_bytes += rec.D.numel()*rec.D.element_size();
                        ok = true;
                    }
                }
                if (ok) { attn->qkv_loras.push_back(std::move(rec)); ++patched; }
            }
            continue;
        }

        // out_proj / mlp.c_fc / mlp.c_proj (plain Linear, full output).
        if (auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get())) {
            const std::string stem = clip_g_te2_stem(name, nullptr);
            if (stem.empty()) continue;
            const torch::Tensor& target = lin->weight;
            if (!target.defined() || target.dim() != 2) continue;
            const auto dev = target.device();
            const auto rd  = target.scalar_type();
            if (has(stem + ".lora_down.weight") && has(stem + ".lora_up.weight")) {
                auto down = lora.materialize(stem + ".lora_down.weight").to(dev, torch::kFloat32);
                auto up   = lora.materialize(stem + ".lora_up.weight").to(dev, torch::kFloat32);
                if (down.dim() != 2 || up.dim() != 2 || up.size(0) != target.size(0) ||
                    down.size(1) != target.size(1) || up.size(1) != down.size(0)) continue;
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.A = down.to(rd); rec.B = up.to(rd);
                rec.scale = scale * alpha_over_rank(stem, down);
                lora_bytes += rec.A.numel()*rec.A.element_size()
                            + rec.B.numel()*rec.B.element_size();
                lin->loras.push_back(std::move(rec)); ++patched;
            } else if (has(stem + ".diff")) {
                auto D = lora.materialize(stem + ".diff").to(dev, torch::kFloat32);
                if (D.numel() == target.numel()) {
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    rec.D = D.reshape(target.sizes()).to(rd); rec.scale = scale;
                    lora_bytes += rec.D.numel()*rec.D.element_size();
                    lin->loras.push_back(std::move(rec)); ++patched;
                }
            }
        }
    }
    if (out_bytes) *out_bytes += lora_bytes;
    return patched;
}

int clear_loras(torch::nn::Module& module)
{
    // Drop every at-output LoRA factor across the module's LinearImpls,
    // releasing their GPU memory. The pristine `weight` is untouched, so the
    // component is back to clean base — no reload needed. Called before
    // applying a new LoRA set (so sets don't stack) and from the LoRA
    // residency entry's eviction unload hook.
    int cleared = 0;
    for (auto& kv : module.named_modules(/*name_prefix=*/std::string(),
                                         /*recurse=*/true)) {
        if (auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get())) {
            if (!lin->loras.empty()) {
                cleared += static_cast<int>(lin->loras.size());
                lin->loras.clear();
            }
        } else if (auto* cv = dynamic_cast<foxburrow::nn::Conv2dImpl*>(kv.value().get())) {
            if (!cv->loras.empty()) {
                cleared += static_cast<int>(cv->loras.size());
                cv->loras.clear();
            }
        } else if (auto* attn = dynamic_cast<foxburrow::CLIPGAttentionImpl*>(kv.value().get())) {
            if (!attn->qkv_loras.empty()) {
                cleared += static_cast<int>(attn->qkv_loras.size());
                attn->qkv_loras.clear();
            }
        }
    }
    return cleared;
}

}  // namespace foxburrow
