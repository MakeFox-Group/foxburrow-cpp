#include "foxburrow/lora.hpp"

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/clip_g.hpp"

#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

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

// ---------------------------------------------------------------------------
// SDXL SGM-module → diffusers-DOTTED-module map.
//
// Ported 1:1 from ComfyUI / Forge `unet_to_diffusers` (packages_3rdparty/
// comfyui_lora_collection/utils.py) with SDXL's fixed UNet config baked in.
// Forge builds map[diffusers_dotted_key] = sgm_key; we invert it to
// map[sgm_module] = diffusers_dotted_module (both stripped of the trailing
// ".weight"/".bias"). This is what resolves diffusers / PEFT-format LoRA keys
// such as
//   unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.down.weight
// (the dotted module path is `down_blocks.1.attentions.0.transformer_blocks.
// 0.attn1.to_k`, which PEFT/diffusers files prefix with "unet." or nothing).
//
// SDXL config (from comfy supported_models.SDXL): channel_mult=[1,2,4],
// num_res_blocks=[2,2,2], transformer_depth=[0,0,2,2,10,10] (front-popped in
// the encoder), transformer_depth_output=[0,0,0,2,2,2,10,10,10] (back-popped
// in the decoder), transformer_depth_middle=10.
const std::unordered_map<std::string, std::string>& sdxl_sgm_to_diffusers_map() {
    static const std::unordered_map<std::string, std::string> kMap = [] {
        std::unordered_map<std::string, std::string> map;
        auto strip = [](std::string s) {
            if (ends_with(s, ".weight")) s.erase(s.size() - 7);
            else if (ends_with(s, ".bias")) s.erase(s.size() - 5);
            return s;
        };
        auto add = [&](const std::string& diff, const std::string& sgm) {
            map[strip(sgm)] = strip(diff);
        };
        // (sgm in_layers/out_layers/... → diffusers convN/normN), Forge UNET_MAP_RESNET.
        const std::pair<const char*, const char*> RESNET[] = {
            {"in_layers.2.weight", "conv1.weight"},     {"in_layers.2.bias", "conv1.bias"},
            {"emb_layers.1.weight", "time_emb_proj.weight"}, {"emb_layers.1.bias", "time_emb_proj.bias"},
            {"out_layers.3.weight", "conv2.weight"},    {"out_layers.3.bias", "conv2.bias"},
            {"skip_connection.weight", "conv_shortcut.weight"}, {"skip_connection.bias", "conv_shortcut.bias"},
            {"in_layers.0.weight", "norm1.weight"},     {"in_layers.0.bias", "norm1.bias"},
            {"out_layers.0.weight", "norm2.weight"},    {"out_layers.0.bias", "norm2.bias"},
        };
        const char* ATTN[] = {"proj_in.weight", "proj_in.bias", "proj_out.weight",
                              "proj_out.bias", "norm.weight", "norm.bias"};
        const char* TB[] = {
            "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "norm3.weight", "norm3.bias",
            "attn1.to_q.weight", "attn1.to_k.weight", "attn1.to_v.weight",
            "attn1.to_out.0.weight", "attn1.to_out.0.bias",
            "attn2.to_q.weight", "attn2.to_k.weight", "attn2.to_v.weight",
            "attn2.to_out.0.weight", "attn2.to_out.0.bias",
            "ff.net.0.proj.weight", "ff.net.0.proj.bias", "ff.net.2.weight", "ff.net.2.bias"};

        const int num_res_blocks[3] = {2, 2, 2};
        const int num_blocks = 3;

        // Encoder (down): transformer_depth front-popped.
        const int td[6] = {0, 0, 2, 2, 10, 10};
        int td_i = 0;
        for (int x = 0; x < num_blocks; ++x) {
            int n = 1 + (num_res_blocks[x] + 1) * x;
            for (int i = 0; i < num_res_blocks[x]; ++i) {
                for (const auto& pr : RESNET)
                    add(fmt::format("down_blocks.{}.resnets.{}.{}", x, i, pr.second),
                        fmt::format("input_blocks.{}.0.{}", n, pr.first));
                int nt = td[td_i++];
                if (nt > 0) {
                    for (const char* b : ATTN)
                        add(fmt::format("down_blocks.{}.attentions.{}.{}", x, i, b),
                            fmt::format("input_blocks.{}.1.{}", n, b));
                    for (int t = 0; t < nt; ++t)
                        for (const char* b : TB)
                            add(fmt::format("down_blocks.{}.attentions.{}.transformer_blocks.{}.{}", x, i, t, b),
                                fmt::format("input_blocks.{}.1.transformer_blocks.{}.{}", n, t, b));
                }
                ++n;
            }
            for (const char* k : {"weight", "bias"})
                add(fmt::format("down_blocks.{}.downsamplers.0.conv.{}", x, k),
                    fmt::format("input_blocks.{}.0.op.{}", n, k));
        }

        // Middle.
        for (const char* b : ATTN)
            add(fmt::format("mid_block.attentions.0.{}", b),
                fmt::format("middle_block.1.{}", b));
        for (int t = 0; t < 10; ++t)
            for (const char* b : TB)
                add(fmt::format("mid_block.attentions.0.transformer_blocks.{}.{}", t, b),
                    fmt::format("middle_block.1.transformer_blocks.{}.{}", t, b));
        {
            const int mid_n[2] = {0, 2};
            for (int ii = 0; ii < 2; ++ii)
                for (const auto& pr : RESNET)
                    add(fmt::format("mid_block.resnets.{}.{}", ii, pr.second),
                        fmt::format("middle_block.{}.{}", mid_n[ii], pr.first));
        }

        // Decoder (up): transformer_depth_output back-popped.
        const int nrb_rev[3] = {2, 2, 2};   // reversed([2,2,2]) == [2,2,2]
        const int tdo[9] = {0, 0, 0, 2, 2, 2, 10, 10, 10};
        int tdo_end = 9;
        for (int x = 0; x < num_blocks; ++x) {
            int n = (nrb_rev[x] + 1) * x;
            int l = nrb_rev[x] + 1;
            for (int i = 0; i < l; ++i) {
                int c = 0;
                for (const auto& pr : RESNET)
                    add(fmt::format("up_blocks.{}.resnets.{}.{}", x, i, pr.second),
                        fmt::format("output_blocks.{}.0.{}", n, pr.first));
                ++c;
                int nt = tdo[--tdo_end];
                if (nt > 0) {
                    ++c;
                    for (const char* b : ATTN)
                        add(fmt::format("up_blocks.{}.attentions.{}.{}", x, i, b),
                            fmt::format("output_blocks.{}.1.{}", n, b));
                    for (int t = 0; t < nt; ++t)
                        for (const char* b : TB)
                            add(fmt::format("up_blocks.{}.attentions.{}.transformer_blocks.{}.{}", x, i, t, b),
                                fmt::format("output_blocks.{}.1.transformer_blocks.{}.{}", n, t, b));
                }
                if (i == l - 1)
                    for (const char* k : {"weight", "bias"})
                        add(fmt::format("up_blocks.{}.upsamplers.0.conv.{}", x, k),
                            fmt::format("output_blocks.{}.{}.conv.{}", n, c, k));
                ++n;
            }
        }
        return map;
    }();
    return kMap;
}

// Returns the diffusers-dotted module path for a foxburrow SGM UNet module
// (e.g. "input_blocks.4.1.transformer_blocks.0.attn1.to_k" →
// "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k"), or nullopt.
std::optional<std::string> diffusers_dotted_for(const std::string& sgm_module) {
    const auto& m = sdxl_sgm_to_diffusers_map();
    auto it = m.find(sgm_module);
    if (it == m.end()) return std::nullopt;
    return it->second;
}

// ---------------------------------------------------------------------------
// Reconstruct a LoRA contribution for one resolved file `stem` against the
// weight `target` it applies to. `target` may be a full module weight OR a
// fused-qkv row-slice (CLIP-G in_proj) — its shape/dtype/device drive the
// reconstruction. Covers EVERY A1111/Forge module type: lora (+conv lora_mid
// cp-decomp), full/diff+diff_b, LoHa, LoKr, GLora, IA3, DoRA, OFT
// (oft_diag/oft_blocks). Norm (w_norm/b_norm) is handled by callers (separate
// module types). When `allow_factored` and the type is a plain low-rank Linear
// with no DoRA, returns the cheap A/B factors; otherwise a full delta D.
// Returns true and fills `rec` iff the stem carried a recognized contribution.
bool reconstruct_lora(SafetensorsFile& lora, const std::string& stem,
                      const torch::Tensor& target, float scale,
                      bool allow_factored,
                      foxburrow::nn::LinearImpl::LoraRec& rec,
                      std::size_t& lora_bytes)
{
    auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };
    const auto dev = target.device();
    const auto run_dtype = target.scalar_type();
    const bool is2d = target.dim() == 2;
    auto mat = [&](const std::string& k) {
        return lora.materialize(k).to(dev, torch::kFloat32);
    };

    // Forge weight_decompose (DoRA). `add` = α·Δ reshaped to W. Output axis uses
    // the ORIGINAL weight norm; input axis uses (W+αΔ). eps = finfo(f32).eps.
    auto dora_delta = [&](const torch::Tensor& Wf, const torch::Tensor& add,
                          const torch::Tensor& draw) -> torch::Tensor {
        auto WAD = Wf + add;
        auto ds  = draw.to(torch::kFloat32).flatten();
        constexpr double eps = 1.1920929e-07;
        if (ds.size(0) == WAD.size(0)) {
            auto wn = Wf.reshape({Wf.size(0), -1}).norm(2, 1, true) + eps;
            return WAD * (ds.reshape({-1, 1}) / wn) - Wf;
        }
        auto wn = WAD.transpose(0, 1).reshape({WAD.size(1), -1})
                      .norm(2, 1, true).transpose(0, 1) + eps;
        return WAD * (ds.reshape({1, -1}) / wn) - Wf;
    };
    // Finalize a reconstructed full delta `Dm` (pre-alpha, pre-strength). If a
    // `.dora_scale` is present (Forge applies DoRA on top of every type), route
    // through weight_decompose; else additive with scale*aor.
    auto finalize = [&](torch::Tensor Dm, float aor) -> bool {
        if (Dm.numel() != target.numel()) return false;
        if (has(stem + ".dora_scale") && is2d) {
            auto Wf = target.to(torch::kFloat32);
            rec.D = dora_delta(Wf, Dm.reshape(target.sizes()) * aor,
                               mat(stem + ".dora_scale")).to(run_dtype);
            rec.scale = scale;
        } else {
            rec.D = Dm.reshape(target.sizes()).to(run_dtype);
            rec.scale = scale * aor;
        }
        lora_bytes += rec.D.numel()*rec.D.element_size();
        return true;
    };

    // ---- plain lora (kohya / diffusers / PEFT / transformers naming) ----
    {
        struct Scheme { const char* up; const char* down; };
        static const Scheme schemes[] = {
            {".lora_up.weight",              ".lora_down.weight"},
            {".lora.up.weight",             ".lora.down.weight"},
            {".lora_B.weight",              ".lora_A.weight"},
            {"_lora.up.weight",             "_lora.down.weight"},
            {".lora_linear_layer.up.weight",".lora_linear_layer.down.weight"},
        };
        std::string up_k, down_k;
        for (const auto& s : schemes)
            if (has(stem + s.up) && has(stem + s.down)) {
                up_k = stem + s.up; down_k = stem + s.down; break;
            }
        if (!up_k.empty()) {
            const std::string mid_k = has(stem + ".lora_mid.weight")
                                    ? stem + ".lora_mid.weight" : "";
            std::string dora_k;
            for (const char* d : {".dora_scale", ".lora_magnitude_vector",
                                  ".lora_magnitude_vector.weight"})
                if (has(stem + d)) { dora_k = stem + d; break; }
            auto down = mat(down_k);
            auto up   = mat(up_k);
            float aor = 1.0f;
            if (has(stem + ".alpha")) {
                float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
                const float rank = static_cast<float>(down.size(0));
                if (rank > 0.0f) aor = a / rank;
            }
            // DoRA → full delta via weight_decompose.
            if (!dora_k.empty() && is2d) {
                auto UD = at::mm(up.flatten(1), down.flatten(1));
                if (UD.numel() == target.numel()) {
                    auto Wf = target.to(torch::kFloat32);
                    rec.D = dora_delta(Wf, UD.reshape(target.sizes()) * aor,
                                       mat(dora_k)).to(run_dtype);
                    rec.scale = scale;
                    lora_bytes += rec.D.numel()*rec.D.element_size();
                    return true;
                }
            }
            // Cheap factored A/B (no mid, no dora, shapes match, caller permits).
            if (allow_factored && is2d && mid_k.empty() &&
                down.dim() == 2 && up.dim() == 2 &&
                up.size(0) == target.size(0) && down.size(1) == target.size(1) &&
                up.size(1) == down.size(0)) {
                rec.A = down.to(run_dtype);
                rec.B = up.to(run_dtype);
                rec.scale = scale * aor;
                lora_bytes += rec.A.numel()*rec.A.element_size()
                            + rec.B.numel()*rec.B.element_size();
                return true;
            }
            // Full delta (Conv/LoCon cp-decomp via lora_mid, or shape-odd Linear).
            torch::Tensor mat2 = down;
            if (!mid_k.empty()) {
                auto mid = mat(mid_k);
                std::vector<int64_t> fin = {down.size(1), down.size(0),
                                            mid.size(2), mid.size(3)};
                mat2 = at::mm(down.transpose(0, 1).flatten(1),
                              mid.transpose(0, 1).flatten(1))
                           .reshape(fin).transpose(0, 1);
            }
            return finalize(at::mm(up.flatten(1), mat2.flatten(1)), aor);
        }
    }

    // ---- LoHa ----
    if (has(stem + ".hada_w1_a")) {
        auto w1a = mat(stem + ".hada_w1_a"), w1b = mat(stem + ".hada_w1_b");
        auto w2a = mat(stem + ".hada_w2_a"), w2b = mat(stem + ".hada_w2_b");
        float aor = 1.0f;
        if (has(stem + ".alpha")) {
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
        return finalize(m1 * m2, aor);
    }

    // ---- LoKr ----
    if (has(stem + ".lokr_w1") || has(stem + ".lokr_w1_a")) {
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
        if (has(stem + ".alpha") && dim > 0) {
            float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
            aor = a / static_cast<float>(dim);
        }
        return finalize(at::kron(w1, w2), aor);
    }

    // ---- GLora (new variant): D = (W @ a1 @ a2) + (b1 @ b2). 2-D only ----
    if (has(stem + ".a1.weight") && has(stem + ".b1.weight")) {
        if (!is2d) return false;
        auto a1 = mat(stem + ".a1.weight").flatten(1);
        auto a2 = mat(stem + ".a2.weight").flatten(1);
        auto b1 = mat(stem + ".b1.weight").flatten(1);
        auto b2 = mat(stem + ".b2.weight").flatten(1);
        float aor = 1.0f;
        if (has(stem + ".alpha")) {
            float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
            const float r = static_cast<float>(a2.size(0));
            if (r > 0.0f) aor = a / r;
        }
        auto Wf = target.to(torch::kFloat32);
        return finalize(at::mm(at::mm(Wf, a1), a2) + at::mm(b1, b2), aor);
    }

    // ---- OFT (A1111 network_oft.py): oft_diag (is_R) / oft_blocks (Cayley) ----
    if (has(stem + ".oft_blocks") || has(stem + ".oft_diag")) {
        const bool is_R = !has(stem + ".oft_blocks");
        auto oft = mat(is_R ? stem + ".oft_diag" : stem + ".oft_blocks");
        const int64_t out_dim = target.size(0);
        if (oft.dim() == 3 && oft.size(1) == oft.size(2) &&
            oft.size(0) * oft.size(1) == out_dim) {
            const int64_t n = oft.size(0), m = oft.size(1);
            torch::Tensor R;
            if (is_R) {
                R = oft;
            } else {
                auto Q = oft - oft.transpose(-1, -2);
                if (has(stem + ".alpha")) {
                    float a = mat(stem + ".alpha").to(torch::kCPU).item<float>();
                    float constraint = a * static_cast<float>(out_dim);
                    float nrm = Q.norm().item<float>();
                    if (constraint != 0.0f)
                        Q = Q * ((std::min(nrm, constraint) + 1e-8f) / (nrm + 1e-8f));
                }
                auto I = torch::eye(m, Q.options());
                R = at::matmul(I + Q, at::linalg_inv(I - Q));
            }
            auto Wf = target.to(torch::kFloat32);
            auto Wb = Wf.reshape({n, m, -1});
            auto merged = at::einsum("knm,knd->kmd", {R, Wb}).reshape(target.sizes());
            if (has(stem + ".rescale")) {
                auto rs = mat(stem + ".rescale").flatten();
                std::vector<int64_t> shp(target.dim(), 1);
                shp[0] = rs.size(0);
                merged = merged * rs.reshape(shp);
            }
            rec.D = (merged - Wf).to(run_dtype);
            rec.scale = scale;
            lora_bytes += rec.D.numel()*rec.D.element_size();
            return true;
        }
        return false;
    }

    // ---- full / diff (+diff_b) ----
    if (has(stem + ".diff") || has(stem + ".diff_b")) {
        bool applied = false;
        rec.scale = scale;   // no alpha for diff (Forge)
        if (has(stem + ".diff")) {
            auto D = mat(stem + ".diff");
            if (D.numel() == target.numel()) {
                rec.D = D.reshape(target.sizes()).to(run_dtype);
                lora_bytes += rec.D.numel()*rec.D.element_size();
                applied = true;
            }
        }
        if (has(stem + ".diff_b")) {
            rec.bias_delta = mat(stem + ".diff_b").flatten().to(run_dtype);
            lora_bytes += rec.bias_delta.numel()*rec.bias_delta.element_size();
            applied = true;
        }
        return applied;
    }

    // ---- IA³: W' = W ⊙ v → D = W ⊙ (v-1). 2-D only ----
    if (has(stem + ".on_input") || has(stem + ".weight")) {
        if (!is2d) return false;
        auto v = mat(stem + ".weight").flatten();
        bool on_input = false;
        if (has(stem + ".on_input"))
            on_input = mat(stem + ".on_input").to(torch::kCPU).item<float>() != 0.0f;
        if ((on_input  && v.size(0) == target.size(1)) ||
            (!on_input && v.size(0) == target.size(0))) {
            auto Wf  = target.to(torch::kFloat32);
            auto vm1 = (v - 1.0).to(torch::kFloat32);
            rec.D = (on_input ? (Wf * vm1.reshape({1, -1}))
                              : (Wf * vm1.reshape({-1, 1}))).to(run_dtype);
            rec.scale = scale;
            lora_bytes += rec.D.numel()*rec.D.element_size();
            return true;
        }
    }

    return false;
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
        auto* ln  = dynamic_cast<foxburrow::nn::LayerNormImpl*>(kv.value().get());
        auto* gn  = dynamic_cast<foxburrow::nn::GroupNormImpl*>(kv.value().get());
        if (!lin && !cv && !ln && !gn) continue;
        const torch::Tensor& target = lin ? lin->weight : cv ? cv->weight
                                    : ln ? ln->weight : gn->weight;
        if (!target.defined()) continue;
        const std::string& mod_name = kv.key();   // e.g. input_blocks.1.0.proj_in

        // Candidate file stems for this module, matching A1111/Forge key forms:
        //   1. kohya SGM:       prefix + underscored(mod_name)
        //   2. kohya diffusers: SGM→diffusers remap of (1)
        //   3. native:          "diffusion_model." + dotted(mod_name)  [UNet only]
        // The native form (used by OneTrainer / ComfyUI exports) mirrors the
        // model's own state-dict path and was previously unmatched entirely.
        const std::string sgm_stem = prefix + to_lora_stem(mod_name + ".weight");
        std::array<std::string, 7> cands;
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
        if (prefix == "lora_unet_") {
            cands[ncand++] = "diffusion_model." + mod_name;
            // diffusers / PEFT dotted module path, matched as `unet.<dotted>`
            // or bare `<dotted>` (Forge model_lora_keys_unet uses prefixes
            // ["", "unet."]). e.g. unet.down_blocks.1.attentions.0.
            // transformer_blocks.0.attn1.to_k.{lora.down.weight,…}.
            if (auto dd = diffusers_dotted_for(mod_name)) {
                cands[ncand++] = "unet." + *dd;
                cands[ncand++] = std::move(*dd);
            }
        } else if (prefix.rfind("lora_te1", 0) == 0) {
            // diffusers / PEFT CLIP-L keys (Forge model_lora_keys_clip):
            // text_encoder.text_model.encoder.layers.N.<part>.{lora.down.weight,…}.
            // mod_name is already "encoder.layers.N.<part>".
            cands[ncand++] = "text_encoder.text_model." + mod_name;
        }

        auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };

        // Norm layers (LayerNorm / GroupNorm): Forge applies w_norm → "diff" on
        // the affine weight, b_norm → "diff" on the bias (no alpha). Handled
        // separately from Linear/Conv — there's no matmul weight to fold into.
        if (ln || gn) {
            for (int ci = 0; ci < ncand; ++ci) {
                const std::string& c = cands[ci];
                const bool hw = has(c + ".w_norm"), hb = has(c + ".b_norm");
                if (!hw && !hb) continue;
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.scale = scale;   // no alpha for diff/norm (Forge)
                if (hw) {
                    auto D = lora.materialize(c + ".w_norm")
                                 .to(target.device(), torch::kFloat32);
                    if (D.numel() == target.numel()) {
                        rec.D = D.reshape(target.sizes()).to(target.scalar_type());
                        lora_bytes += rec.D.numel()*rec.D.element_size();
                    }
                }
                if (hb) {
                    auto b = lora.materialize(c + ".b_norm")
                                 .to(target.device(), torch::kFloat32).flatten();
                    rec.bias_delta = b.to(target.scalar_type());
                    lora_bytes += rec.bias_delta.numel()*rec.bias_delta.element_size();
                }
                if (rec.D.defined() || rec.bias_delta.defined()) {
                    if (ln) ln->loras.push_back(std::move(rec));
                    else    gn->loras.push_back(std::move(rec));
                    ++patched;
                    if (ci == diffusers_idx && diffusers_idx >= 0) ++patched_diffusers;
                }
                break;
            }
            continue;
        }

        // Try each candidate stem; reconstruct_lora resolves the module type
        // (lora/diff/loha/lokr/glora/ia3/dora/oft) and builds the contribution.
        // allow_factored only for Linear — Conv needs a full kernel delta.
        foxburrow::nn::LinearImpl::LoraRec rec;
        for (int ci = 0; ci < ncand; ++ci) {
            if (reconstruct_lora(lora, cands[ci], target, scale,
                                 /*allow_factored=*/lin != nullptr, rec, lora_bytes)) {
                if (lin) lin->loras.push_back(std::move(rec));
                else     cv->loras.push_back(std::move(rec));
                ++patched;
                if (ci == diffusers_idx && diffusers_idx >= 0) ++patched_diffusers;
                break;
            }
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
// Map a foxburrow clip_g (OpenCLIP) submodule to its HF-CLIP infix path used by
// te2 LoRA keys. foxburrow clip_g is OpenCLIP-named (resblocks.N.attn[fused
// in_proj + out_proj], mlp.c_fc/c_proj, ln_1/ln_2) while te2 keys are HF-CLIP
// (text_model.encoder.layers.N.{self_attn.{q,k,v,out}_proj, mlp.fc1/fc2,
// layer_norm1/2}). `attn_part` (q/k/v) selects a fused in_proj projection;
// nullptr maps out_proj / mlp / layernorms by suffix. Returns "" if not a te2
// target. Infix e.g. "text_model.encoder.layers.0.self_attn.q_proj".
std::string clip_g_te2_infix(const std::string& mod_name_in, const char* attn_part) {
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
    std::string part;
    if (attn_part)                    part = std::string("self_attn.") + attn_part + "_proj";
    else if (rest == "attn.out_proj") part = "self_attn.out_proj";
    else if (rest == "mlp.c_fc")      part = "mlp.fc1";
    else if (rest == "mlp.c_proj")    part = "mlp.fc2";
    else if (rest == "ln_1")          part = "layer_norm1";
    else if (rest == "ln_2")          part = "layer_norm2";
    else return {};
    return "text_model.encoder.layers." + L + "." + part;
}
// Candidate te2 file stems for an infix: kohya (lora_te2_<underscored>) and
// diffusers/PEFT (text_encoder_2.<infix>), mirroring Forge model_lora_keys_clip.
std::array<std::string, 2> clip_g_te2_cands(const std::string& infix) {
    std::string under = infix;
    std::replace(under.begin(), under.end(), '.', '_');
    return {"lora_te2_" + under, "text_encoder_2." + infix};
}
}  // namespace

int apply_lora_clip_g(torch::nn::Module& module, SafetensorsFile& lora,
                      float scale, std::size_t* out_bytes)
{
    torch::NoGradGuard nograd;
    int patched = 0;
    std::size_t lora_bytes = 0;
    auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };

    for (auto& kv : module.named_modules(std::string(), true)) {
        const std::string& name = kv.key();

        // Fused qkv attention: q/k/v are row-slices of in_proj. Reconstruct each
        // contribution against the slice's weight (so DoRA/GLora/OFT see the real
        // q/k/v sub-weight) and fold it onto the matching output rows.
        if (auto* attn = dynamic_cast<foxburrow::CLIPGAttentionImpl*>(kv.value().get())) {
            const int H = attn->num_heads_ * attn->head_dim_;
            const char* parts[3] = {"q", "k", "v"};
            for (int qi = 0; qi < 3; ++qi) {
                const std::string infix = clip_g_te2_infix(name, parts[qi]);
                if (infix.empty()) break;
                auto slice = attn->in_proj_weight.slice(0, qi * H, qi * H + H).contiguous();
                for (const auto& c : clip_g_te2_cands(infix)) {
                    foxburrow::nn::LinearImpl::LoraRec rec;
                    if (reconstruct_lora(lora, c, slice, scale, /*allow_factored=*/true,
                                         rec, lora_bytes)) {
                        rec.row_offset = qi * H;
                        rec.row_size   = H;
                        attn->qkv_loras.push_back(std::move(rec));
                        ++patched;
                        break;
                    }
                }
            }
            continue;
        }

        // out_proj / mlp.c_fc / mlp.c_proj (plain Linear, full output).
        if (auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get())) {
            const std::string infix = clip_g_te2_infix(name, nullptr);
            if (infix.empty()) continue;
            const torch::Tensor& target = lin->weight;
            if (!target.defined() || target.dim() != 2) continue;
            for (const auto& c : clip_g_te2_cands(infix)) {
                foxburrow::nn::LinearImpl::LoraRec rec;
                if (reconstruct_lora(lora, c, target, scale, /*allow_factored=*/true,
                                     rec, lora_bytes)) {
                    lin->loras.push_back(std::move(rec));
                    ++patched;
                    break;
                }
            }
            continue;
        }

        // ln_1 / ln_2 (LayerNorm): w_norm/b_norm affine deltas (Forge "diff").
        if (auto* ln = dynamic_cast<foxburrow::nn::LayerNormImpl*>(kv.value().get())) {
            const std::string infix = clip_g_te2_infix(name, nullptr);
            if (infix.empty()) continue;
            const torch::Tensor& target = ln->weight;
            if (!target.defined()) continue;
            for (const auto& c : clip_g_te2_cands(infix)) {
                const bool hw = has(c + ".w_norm"), hb = has(c + ".b_norm");
                if (!hw && !hb) continue;
                foxburrow::nn::LinearImpl::LoraRec rec;
                rec.scale = scale;
                if (hw) {
                    auto D = lora.materialize(c + ".w_norm")
                                 .to(target.device(), torch::kFloat32);
                    if (D.numel() == target.numel()) {
                        rec.D = D.reshape(target.sizes()).to(target.scalar_type());
                        lora_bytes += rec.D.numel()*rec.D.element_size();
                    }
                }
                if (hb) {
                    auto b = lora.materialize(c + ".b_norm")
                                 .to(target.device(), torch::kFloat32).flatten();
                    rec.bias_delta = b.to(target.scalar_type());
                    lora_bytes += rec.bias_delta.numel()*rec.bias_delta.element_size();
                }
                if (rec.D.defined() || rec.bias_delta.defined()) {
                    ln->loras.push_back(std::move(rec));
                    ++patched;
                }
                break;
            }
            continue;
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
        } else if (auto* ln = dynamic_cast<foxburrow::nn::LayerNormImpl*>(kv.value().get())) {
            if (!ln->loras.empty()) {
                cleared += static_cast<int>(ln->loras.size());
                ln->loras.clear();
            }
        } else if (auto* gn = dynamic_cast<foxburrow::nn::GroupNormImpl*>(kv.value().get())) {
            if (!gn->loras.empty()) {
                cleared += static_cast<int>(gn->loras.size());
                gn->loras.clear();
            }
        }
    }
    return cleared;
}

}  // namespace foxburrow
