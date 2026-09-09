#include "foxburrow/lora.hpp"
#include "foxburrow/cuda_allocator.hpp"   // emptyStockCache for the bake flushes
#include "foxburrow/thread_guard.hpp"
#include "foxburrow/lora_bake.hpp"
#include "foxburrow/pipeline.hpp"

#include "foxburrow/gpus.hpp"        // arena-true available_bytes for the bake budget
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/clip_g.hpp"
#include "foxburrow/stage_bus.hpp"   // lora_read_gate_active / add_lora_read_us (bake read timing)

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

namespace {

bool suffix_eq(const std::string& s, const std::string& suffix) {
    if (suffix.size() > s.size()) return false;
    return std::equal(suffix.rbegin(), suffix.rend(), s.rbegin());
}

std::string to_lora_stem(const std::string& module_param_name) {
    // Strip the trailing ".weight" and replace '.' with '_'.
    std::string s = module_param_name;
    if (suffix_eq(s, ".weight")) s.erase(s.size() - 7);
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
            if (suffix_eq(s, ".weight")) s.erase(s.size() - 7);
            else if (suffix_eq(s, ".bias")) s.erase(s.size() - 5);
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
bool reconstruct_lora(const WeightSource& lora, const std::string& stem,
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
    // Scalar reads (alpha, on_input, …) must NOT round-trip through `mat`:
    // mat() pushes the (CPU-resident) tensor to the device, and the callers
    // then .to(kCPU).item<float>() it straight back — a pointless H2D+D2H per
    // apply. Read the scalar straight off the materialized CPU tensor in fp32.
    // Byte-identical: same source bytes, same fp32 cast, no device hop.
    auto host_scalar = [&](const std::string& k) -> float {
        return lora.materialize(k).to(torch::kFloat32).item<float>();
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
                float a = host_scalar(stem + ".alpha");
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
            float a = host_scalar(stem + ".alpha");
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
            float a = host_scalar(stem + ".alpha");
            aor = a / static_cast<float>(dim);
        }
        return finalize(at::kron(w1, w2), aor);
    }

    // ---- GLora, both LyCORIS layouts. 2-D only ----
    // NEW (a1 [in,r], a2 [r,in], b1 [out,r], b2 [r,in]):
    //     D = (W @ a1) @ a2 + b1 @ b2
    // OLD (a1 [r,in], a2 [in,r], b1 [r,in], b2 [out,r]) -- what lycoris.kohya
    // "algo": "glora" writes today, and what ComfyUI's weight_adapter/glora.py
    // calls old_glora:
    //     D = (W @ a2) @ a1 + b2 @ b1
    // Only the NEW form was implemented, so every module of an OLD-layout file
    // hit at::mm(W [768x768], a1 [24x768]) and threw "mat1 and mat2 shapes
    // cannot be multiplied" out of encode_prompts_only -- four of one user's
    // jobs on 2026-09-08 with haiz-illustriousXL_v01_V1-CAME (rank 24). The
    // layout is read off a1: its INPUT axis is the one matching W's, and the
    // other is the rank. A file matching neither is skipped, not thrown on.
    if (has(stem + ".a1.weight") && has(stem + ".b1.weight")) {
        if (!is2d) return false;
        auto a1 = mat(stem + ".a1.weight").flatten(1);
        auto a2 = mat(stem + ".a2.weight").flatten(1);
        auto b1 = mat(stem + ".b1.weight").flatten(1);
        auto b2 = mat(stem + ".b2.weight").flatten(1);
        const int64_t in_dim = target.size(1), out_dim = target.size(0);
        const bool old_layout = a1.dim() == 2 && a1.size(1) == in_dim && a1.size(0) != in_dim;
        const bool new_layout = a1.dim() == 2 && a1.size(0) == in_dim;
        if (!old_layout && !new_layout) {
            spdlog::warn("lora: {}: GLoRA a1 {}x{} matches neither layout for a {}x{} weight — module skipped",
                         stem, a1.size(0), a1.size(1), out_dim, in_dim);
            return false;
        }
        const int64_t rank = old_layout ? a1.size(0) : a2.size(0);
        // Every factor must agree with the layout before any mm, so a malformed
        // file degrades to a skipped module with a named reason, never a throw.
        const bool shapes_ok = old_layout
            ? (a2.size(0) == in_dim && a2.size(1) == rank &&
               b1.size(0) == rank && b1.size(1) == in_dim &&
               b2.size(0) == out_dim && b2.size(1) == rank)
            : (a1.size(1) == rank && a2.size(1) == in_dim &&
               b1.size(0) == out_dim && b1.size(1) == rank &&
               b2.size(0) == rank && b2.size(1) == in_dim);
        if (!shapes_ok) {
            spdlog::warn("lora: {}: GLoRA factors disagree ({} layout: a1 {}x{} a2 {}x{} b1 {}x{} b2 {}x{} for a {}x{} weight) — module skipped",
                         stem, old_layout ? "old" : "new",
                         a1.size(0), a1.size(1), a2.size(0), a2.size(1),
                         b1.size(0), b1.size(1), b2.size(0), b2.size(1), out_dim, in_dim);
            return false;
        }
        float aor = 1.0f;
        if (has(stem + ".alpha")) {
            float a = host_scalar(stem + ".alpha");
            if (rank > 0) aor = a / static_cast<float>(rank);
        }
        auto Wf = target.to(torch::kFloat32);
        if (old_layout)
            return finalize(at::mm(at::mm(Wf, a2), a1) + at::mm(b2, b1), aor);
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
                    float a = host_scalar(stem + ".alpha");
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
    // A true IA³ `.weight` is a per-channel *vector* (numel == one target dim),
    // OR is accompanied by an `.on_input` flag. A bare 2-D `.weight` whose numel
    // equals target.numel() is NOT IA³ — it's a full-replacement weight, handled
    // below. Only enter this branch for the genuine IA³ shape so we don't
    // misclassify (and drop) a full-replacement LoRA.
    if (has(stem + ".weight")) {
        auto v = mat(stem + ".weight").flatten();
        const bool has_on_input = has(stem + ".on_input");
        const bool is_ia3_vec =
            is2d && (has_on_input ||
                     v.size(0) == target.size(0) ||
                     v.size(0) == target.size(1)) &&
            v.size(0) != target.numel();
        if (is_ia3_vec) {
            bool on_input = false;
            if (has_on_input)
                on_input = host_scalar(stem + ".on_input") != 0.0f;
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
        } else if (v.size(0) == target.numel()) {
            // Full-replacement weight: D = W_new - W (additive delta form).
            auto Wf    = target.to(torch::kFloat32);
            auto W_new = v.reshape(target.sizes());
            rec.D = (W_new - Wf).to(run_dtype);
            rec.scale = scale;
            lora_bytes += rec.D.numel()*rec.D.element_size();
            return true;
        }
    }

    return false;
}

// Build the candidate LoRA file stems for module `mod_name` under `prefix`
// (kohya SGM, kohya→diffusers remap, lycoris, native diffusion_model./unet./
// bare diffusers, CLIP-L text_encoder). SHARED by apply_lora (at-output) and
// bake_loras_into_weights so the two key conventions never drift. Returns the
// candidate count; sets `diffusers_idx` to the SGM→diffusers remap index (-1 if none).
int build_module_cands(const std::string& prefix, const std::string& mod_name,
                       std::array<std::string, 7>& cands, int& diffusers_idx) {
    const std::string sgm_stem = prefix + to_lora_stem(mod_name + ".weight");
    int ncand = 0;
    cands[ncand++] = sgm_stem;
    diffusers_idx = -1;
    if (auto d = sgm_to_diffusers_unet_stem(sgm_stem)) {
        const std::string& du = *d;
        if (prefix == "lora_unet_" && du.compare(0, 10, "lora_unet_") == 0)
            cands[ncand++] = "lycoris_" + du.substr(10);
        diffusers_idx = ncand; cands[ncand++] = std::move(*d);
    }
    if (prefix == "lora_unet_") {
        cands[ncand++] = "diffusion_model." + mod_name;
        if (auto dd = diffusers_dotted_for(mod_name)) {
            cands[ncand++] = "unet." + *dd;
            cands[ncand++] = std::move(*dd);
        }
    } else if (prefix.rfind("lora_te1", 0) == 0) {
        cands[ncand++] = "text_encoder.text_model." + mod_name;
    }
    return ncand;
}

}  // namespace

int apply_lora(torch::nn::Module& module, const WeightSource& lora,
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
        std::array<std::string, 7> cands;
        int diffusers_idx = -1;
        const int ncand = build_module_cands(prefix, mod_name, cands, diffusers_idx);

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

int apply_lora_clip_g(torch::nn::Module& module, const WeightSource& lora,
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

// ===========================================================================
// LoRA BAKING (A1111-style W += scale·Δ, into a COPY of the host Weights).
// Reuses build_module_cands + reconstruct_lora (above) so the key conventions
// and per-module-type math never diverge from at-output apply_lora. CPU-only.
// ===========================================================================

// Per-bake INTER-op worker budget. The bounded CPU bake lane (SchedulerDriver) sets this to floor(cores/N)
// so N concurrent bakes don't oversubscribe; 0 = auto. Atomic: set once at startup, read per bake.
static std::atomic<unsigned> g_bake_thread_budget{0};
void set_bake_thread_budget(unsigned threads) {
    g_bake_thread_budget.store(threads, std::memory_order_relaxed);
}

// CPU threads for the parallel bake (across modules).
static unsigned bake_threads() {
    const unsigned budget = g_bake_thread_budget.load(std::memory_order_relaxed);
    if (budget > 0) return budget;
    const unsigned hw = std::thread::hardware_concurrency();
    return std::max(1u, std::min(hw ? hw : 4u, 16u));
}

// ---- Bake backend: CPU parallel host merge (default) vs GPU merge (low-core hosts) -----------------
static std::atomic<int> g_bake_backend{static_cast<int>(BakeBackend::Cpu)};
void set_bake_backend(BakeBackend backend) {
    g_bake_backend.store(static_cast<int>(backend), std::memory_order_relaxed);
}
BakeBackend parse_bake_backend(const std::string& s) {
    std::string t;
    for (char c : s) t.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return (t == "gpu") ? BakeBackend::Gpu : BakeBackend::Cpu;
}
bool bake_on_gpu() {
    return static_cast<BakeBackend>(g_bake_backend.load(std::memory_order_relaxed)) == BakeBackend::Gpu;
}

// ---- Bake phase instrumentation (ALWAYS ON — logged at INFO so a slow / low-core prod bake shows WHERE
// the time goes). Buckets, summed across the parallel workers per bake_loras_into_weights call:
//   read    = LoRA-factor materialize (file → RAM → tensor)
//   compute = reconstruct Δ + the W += Δ / addmm math
//   stage   = the base weight's bf16↔f32 up/down casts
//   thread  = summed wall of ALL workers → thread/wall ≈ effective parallelism (low on few-core hosts)
//   touched / modules = LoRA-hit modules / total weight+bias modules scanned
// Folded from a per-worker thread_local so the hot loop never contends on the atomics.
struct BakeStats {
    std::atomic<unsigned long long> read_ns{0}, compute_ns{0}, stage_ns{0}, thread_ns{0}, touched{0}, modules{0};
    void reset() { read_ns = 0; compute_ns = 0; stage_ns = 0; thread_ns = 0; touched = 0; modules = 0; }
};
// NOT a global. The CPU bake lane deliberately runs up to cpu_bake_slots bakes
// CONCURRENTLY (and nothing serialises them — the pool runs produce() outside
// its mutex, distinct stacks are distinct keys, and the bake path releases the
// loader gate before merging), so a process-wide instance reset at the top of
// every bake attributed one bake's worker folds to whichever bake happened to
// read the counters last. Each bake_loras_into_weights now owns its own and
// threads it down; the adjacent BakeIntraopGuard is ref-counted for exactly this
// concurrency, which is what makes the omission an oversight rather than a
// design choice.
struct TlBake { unsigned long long read_ns = 0, compute_ns = 0; };
static thread_local TlBake g_tl_bake;
static inline unsigned long long ns_elapsed(std::chrono::steady_clock::time_point t0) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

// at::set_num_threads is process-global; the bounded CPU bake lane runs up to N bakes concurrently, so
// ref-count the intra-op=1 window: the FIRST active bake forces 1 (saving the prior value), the LAST
// restores it. RAII-guards only the brief set/restore, not the bake — concurrent bakes still run parallel.
static std::mutex g_bake_intraop_mu;
static int        g_bake_active       = 0;
static int        g_bake_prev_intraop = 0;
struct BakeIntraopGuard {
    BakeIntraopGuard() {
        std::lock_guard<std::mutex> lk(g_bake_intraop_mu);
        if (g_bake_active++ == 0) { g_bake_prev_intraop = at::get_num_threads(); at::set_num_threads(1); }
    }
    ~BakeIntraopGuard() {
        std::lock_guard<std::mutex> lk(g_bake_intraop_mu);
        if (--g_bake_active == 0) at::set_num_threads(g_bake_prev_intraop);
    }
    BakeIntraopGuard(const BakeIntraopGuard&) = delete;
    BakeIntraopGuard& operator=(const BakeIntraopGuard&) = delete;
};

// Fast path for the COMMON plain low-rank LoRA on a 2-D weight: fuse
// W += (scale·alpha/rank)·(up @ down) via addmm_ — NO full-weight delta is
// materialised (the big alloc the generic reconstruct path pays per module).
// Returns false (→ caller falls back to reconstruct_lora) for any non-plain
// case: DoRA, lora_mid (conv cp-decomp), 4-D weights, odd shapes, LoHa/LoKr/
// OFT/diff/IA3, or a missing up/down pair. Mirrors reconstruct_lora's plain
// scheme list + alpha handling exactly.
template <class Ensure>
static bool try_plain_addmm(torch::Tensor& running, const WeightSource& lora,
                            const std::string& stem, float scale, Ensure&& ensure) {
    if (running.dim() != 2) return false;
    auto has = [&](const std::string& k) { return static_cast<bool>(lora.get(k)); };
    if (has(stem + ".dora_scale") || has(stem + ".lora_magnitude_vector") ||
        has(stem + ".lora_magnitude_vector.weight") || has(stem + ".lora_mid.weight"))
        return false;
    static const std::pair<const char*, const char*> schemes[] = {
        {".lora_up.weight", ".lora_down.weight"},
        {".lora.up.weight", ".lora.down.weight"},
        {".lora_B.weight",  ".lora_A.weight"},
        {"_lora.up.weight", "_lora.down.weight"},
        {".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"},
    };
    std::string up_k, down_k;
    for (const auto& s : schemes)
        if (has(stem + s.first) && has(stem + s.second)) {
            up_k = stem + s.first; down_k = stem + s.second; break;
        }
    if (up_k.empty()) return false;
    ensure();   // a plain LoRA lands on this module → upcast running to f32 NOW (lazy: untouched skip it)
    auto _rd0 = std::chrono::steady_clock::now();
    auto up   = lora.materialize(up_k).to(running.device(), running.scalar_type());
    auto down = lora.materialize(down_k).to(running.device(), running.scalar_type());
    g_tl_bake.read_ns += ns_elapsed(_rd0);
    if (up.dim() != 2 || down.dim() != 2) return false;
    if (up.size(0) != running.size(0) || down.size(1) != running.size(1) ||
        up.size(1) != down.size(0)) return false;
    float aor = 1.0f;
    if (has(stem + ".alpha")) {
        float a = lora.materialize(stem + ".alpha").to(torch::kCPU).item<float>();
        const float r = static_cast<float>(down.size(0));
        if (r > 0.0f) aor = a / r;
    }
    auto _mm0 = std::chrono::steady_clock::now();
    running.addmm_(up, down, /*beta=*/1.0, /*alpha=*/static_cast<double>(scale * aor));
    g_tl_bake.compute_ns += ns_elapsed(_mm0);
    return true;
}

// Merge the LoRA `stack` for ONE module, in place, into the pre-staged `running`
// weight (the caller stages `running = t0.to(device)` first — GPU bf16 for the
// bulk path, CPU f32 for the fallback). LoRAs applied SEQUENTIALLY against the
// running weight (correct for W-dependent DoRA/OFT/IA3/GLora). Returns true if
// anything merged. Reused by both paths so the math never diverges.
template <class Ensure>
static bool bake_module_into(
    torch::Tensor& running, const std::string& key, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    bool is_wt, bool is_normw, std::size_t& scratch, Ensure&& ensure)
{
    const bool is_b = !is_wt && !is_normw;
    const std::string mod = key.substr(0, key.size() - (is_b ? 5 : 7));
    std::array<std::string, 7> cands; int didx = -1;
    const int nc = build_module_cands(prefix, mod, cands, didx);
    const std::int64_t numel = running.numel();
    bool touched = false;
    for (const auto& [lf, ls] : stack) {
                    if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
                    const WeightSource lsrc(*lf);
        if (is_wt) {
            for (int ci = 0; ci < nc; ++ci) {
                // Plain-lora fast path (no full-delta alloc); else generic delta.
                if (try_plain_addmm(running, lsrc, cands[ci], ls, ensure)) { touched = true; break; }
                foxburrow::nn::LinearImpl::LoraRec rec;
                // reconstruct_lora reads `running` const + upcasts to f32 INTERNALLY (Wf = target.to(f32)),
                // so passing the bf16 t0 yields the IDENTICAL delta as passing a pre-upcast f32 copy; we
                // only need running itself in f32 for the in-place add below, hence ensure() after a match.
                auto _rc0 = std::chrono::steady_clock::now();
                bool _matched = reconstruct_lora(lsrc, cands[ci], running, ls,
                                                 /*allow_factored=*/false, rec, scratch);
                g_tl_bake.compute_ns += ns_elapsed(_rc0);
                if (_matched) {
                    if (rec.D.defined()) {
                        ensure();
                        // Device-safe: reconstruct_lora built rec.D on `running`'s device AT CALL TIME
                        // (host if this module wasn't staged yet); ensure() may have since moved running to
                        // the GPU, so land the delta on running's CURRENT device. No-op for the CPU path.
                        auto _ad0 = std::chrono::steady_clock::now();
                        running.add_(rec.D.to(running.device(), running.scalar_type()), rec.scale);
                        g_tl_bake.compute_ns += ns_elapsed(_ad0);
                        touched = true;
                    }
                    break;
                }
            }
        } else if (is_normw) {
            for (int ci = 0; ci < nc; ++ci) {
                if (lsrc.get(cands[ci] + ".w_norm")) {
                    ensure();
                    auto D = lsrc.materialize(cands[ci] + ".w_norm").to(running.device(), running.scalar_type());
                    if (D.numel() == numel) { running.add_(D.reshape(running.sizes()), ls); touched = true; }
                    break;
                }
            }
        } else {  // is_b
            bool matched_b = false;
            for (int ci = 0; ci < nc; ++ci) {
                if (lsrc.get(cands[ci] + ".b_norm")) {
                    ensure();
                    auto b = lsrc.materialize(cands[ci] + ".b_norm").to(running.device(), running.scalar_type()).flatten();
                    if (b.numel() == numel) { running.add_(b, ls); touched = true; }
                    matched_b = true;
                    break;
                }
            }
            // `diff`-style LoRAs (Kohya `full` / difference-extracted networks)
            // carry a Linear/Conv bias delta as <module>.diff_b. reconstruct_lora
            // fills rec.bias_delta from it and the at-output path folds it in
            // (LinearImpl/Conv2dImpl forward), but every BAKE path consumed only
            // rec.D — so baking such a LoRA silently produced a different image
            // than applying it at-output, with no diagnostic. Probe it here so
            // the bake paths reach parity.
            if (!matched_b) {
                for (int ci = 0; ci < nc; ++ci) {
                    if (lsrc.get(cands[ci] + ".diff_b")) {
                        ensure();
                        auto b = lsrc.materialize(cands[ci] + ".diff_b")
                                     .to(running.device(), running.scalar_type()).flatten();
                        if (b.numel() == numel) { running.add_(b, ls); touched = true; }
                        break;
                    }
                }
            }
        }
    }
    return touched;
}

// Bake `stack` IN-PLACE into an already-resident device module tree (SDXL UNet / CLIP-L). Walks the live
// module tree exactly like apply_lora, but instead of pushing at-output factors it MERGES the delta
// straight into each module's live device weight (W+=Δ) via the shared bake_module_into helper — so the
// baked module IS the resident denoise module: no host Weights bag, no D2H, no re-H2D (the ~5s round-trip
// bake_component_gpu pays is gone). Accuracy + math are identical to bake_component_gpu (same per-module
// lazy f32 stage → reconstruct_lora → bf16 downcast), and it mirrors that path's VRAM discipline: each
// touched module's f32 staging is dropped and the caching allocator released once the staged f32 bytes
// exceed ~half the free VRAM, so a broad stack (union of targets ≈ the whole UNet) never grows to the
// whole UNet in f32. The transient is bounded to ~one module regardless of stack size, so 20+ LoRAs merge
// in a SINGLE module walk without ever holding them all resident. Returns modules touched. GPU-resident
// bake path: called from SdxlComponentOwner on the denoise card's live UNet.

// NON-FINITE BAKE TRIAGE. Three distinct cases, three verdicts (prod
// 2026-08-15, both observed the same evening):
//
//  1. DORMANT BASE CORRUPTION -- the CLEAN checkpoint already carries
//     non-finite tensors on disk. Real example: yiffymix_v64XL and
//     yiffInHell_VANTABLACK both ship CLIP-L encoder layer 11 as 100% NaN;
//     SDXL reads CLIP-L at the penultimate layer (clip-skip), so the layer
//     is never used and the models render fine. Failing these bakes would
//     break checkpoints that have worked for years -> WARN and tolerate.
//  2. OVERFLOW INTRODUCED BY THE BAKE -- the f32 merge is finite but the
//     downcast to the model dtype saturates to Inf (an age-slider LoRA at
//     weight -7.0 did this to an fp16 UNet). The user asked for something
//     extreme, not something impossible -> CLAMP to the dtype's finite
//     range and WARN. One elementwise pass, no dtype change, no retry loop.
//  3. NaN INTRODUCED BY THE BAKE into a tensor the clean base held finite --
//     genuine math poison; running it can only NaN every downstream stage
//     -> THROW. "non-finite weights" is load-bearing: events.hpp classifies
//     it param_invalid (terminal) so the user is told once.
static void sanitize_baked_component(const Weights& baked, const Weights& clean,
                                     const std::string& sig) {
    int dormant = 0, clamped = 0;
    for (const auto& k : baked.keys()) {
        const torch::Tensor* t = baked.get(k);
        if (!t || !t->defined()) continue;
        const auto st = t->scalar_type();
        if (st != torch::kHalf && st != torch::kBFloat16
         && st != torch::kFloat && st != torch::kDouble) continue;
        if (torch::isfinite(*t).all().item<bool>()) continue;

        const torch::Tensor* c = clean.get(k);
        const bool base_bad = c && c->defined()
            && !torch::isfinite(*c).all().item<bool>();
        if (base_bad) {   // case 1: it was broken before we touched it
            if (++dormant <= 3)
                spdlog::warn("[bake] '{}' tensor '{}' is non-finite in the CLEAN "
                             "checkpoint (dormant corruption, e.g. an unused "
                             "clip-skip layer) — tolerated, not the bake's doing",
                             baked.label(), k);
            continue;
        }
        if (torch::isnan(*t).any().item<bool>()) {   // case 3
            throw std::invalid_argument(
                "lora bake produced non-finite weights: '" + baked.label() +
                "' tensor '" + k + "' -- the merge introduced NaN into a tensor "
                "the clean checkpoint holds finite (sig=" + sig + ")");
        }
        // case 2: Inf only — saturate to the dtype's finite range, in place.
        // get() is const because readers never mutate; this is the loader-side
        // fixup running before publication, mutating the storage is the point.
        double fmax = st == torch::kHalf ? 65504.0
                    : st == torch::kBFloat16 ? 3.3895313892515355e38
                    : std::numeric_limits<float>::max();
        const_cast<torch::Tensor*>(t)->nan_to_num_(0.0, fmax, -fmax);
        if (++clamped <= 3)
            spdlog::warn("[bake] '{}' tensor '{}' overflowed {} during the merge "
                         "— clamped to ±{:.5g} (sig={})",
                         baked.label(), k, c10::toString(st), fmax, sig);
    }
    if (dormant > 3) spdlog::warn("[bake] ... and {} more dormant non-finite tensors", dormant - 3);
    if (clamped > 3) spdlog::warn("[bake] ... and {} more clamped tensors", clamped - 3);
}

int bake_module_inplace(
    torch::nn::Module& module, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device device,
    std::size_t staging_budget)
{
    torch::NoGradGuard nograd;
    int patched = 0;
    int flushes = 0;
    std::size_t scratch = 0;
    std::size_t staged_since_release = 0;
    // The caller passes the flush threshold (how many f32 bytes of per-module bake staging may accumulate
    // before the caching allocator is released), derived from the GpuLedger's honest available headroom
    // so the bake never stages into VRAM a concurrent stage has reserved. 0 = fall back to a self-contained
    // cudaMemGetInfo free/2 (clamped 1..4 GiB) for callers without a ledger.
    std::size_t budget = staging_budget;
    if (budget == 0 && device.is_cuda()) {
        c10::cuda::CUDAGuard guard(device);
        // Arena truth first, for the same reason as bake_component below: once
        // we own the card the driver's "free" is the slice we did not carve.
        std::size_t free_b = 0;
        if (::foxburrow::Gpu& card = ::foxburrow::Gpus::instance().card(device.index());
            card.has_residency() && card.available_bytes() != SIZE_MAX) {
            free_b = card.available_bytes();
        } else {
            std::size_t total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
        }
        budget = std::clamp<std::size_t>(free_b / 2,
                     1024ull * 1024 * 1024, 4096ull * 1024 * 1024);
    }
    if (budget == 0) budget = 1024ull * 1024 * 1024;   // CPU / no-ledger floor

    // Merge one live tensor in place: running aliases the weight until ensure() stages a DETACHED f32 copy
    // (bake_module_into always ensure()s before any in-place op, so the live weight is only ever mutated by
    // our explicit copy_ below — never corrupted mid-merge). On a match, downcast the f32 result back into
    // the live device weight (no D2H — it stays on-card).
    auto merge = [&](torch::Tensor& w, const std::string& key, bool is_wt, bool is_nw) {
        if (!w.defined()) return;
        torch::Tensor running = w;
        bool staged = false;
        auto ensure = [&]{ if (!staged) { running = w.to(torch::kFloat32); staged = true; } };
        const bool touched = bake_module_into(running, key, prefix, stack, is_wt, is_nw, scratch, ensure);
        if (touched && staged) {
            w.copy_(running.to(w.scalar_type()));
            ++patched;
            staged_since_release += static_cast<std::size_t>(running.numel()) * sizeof(float);
        }
        running = torch::Tensor();
        if (device.is_cuda() && staged_since_release >= budget) {
            // STOCK cache only. Under banded this call was a stock-only
            // no-op for years; the VMM re-base silently turned it into a
            // fleet-wide driver decommit — ~6 sweeps per bake, every ~1.5 s
            // fleet-steady-state, 2.8 TB re-churned in 30 min on maltose,
            // and each bake destroyed its own staging reuse: bake times went
            // 950 ms → 10.9 s mean (the 2026-08-26 denoise regression).
            // Freed arena staging returns to its bands at DataPtr death; the
            // sweep added nothing but the churn.
            fb::FbCudaAllocator::instance().emptyStockCache();
            staged_since_release = 0;
            ++flushes;
        }
    };

    for (auto& kv : module.named_modules(/*name_prefix=*/std::string(), /*recurse=*/true)) {
        auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get());
        auto* cv  = dynamic_cast<foxburrow::nn::Conv2dImpl*>(kv.value().get());
        auto* ln  = dynamic_cast<foxburrow::nn::LayerNormImpl*>(kv.value().get());
        auto* gn  = dynamic_cast<foxburrow::nn::GroupNormImpl*>(kv.value().get());
        if (!lin && !cv && !ln && !gn) continue;
        const std::string& name = kv.key();
        // A QUANTISED LINEAR HAS NO bf16 WEIGHT TO MERGE INTO — REFUSE, LOUDLY.
        //
        // quantize_to_fp8 releases `weight` (sets it to an empty tensor) because the fp8
        // GEMM reads weight_fp8 and never looks at it again. Merging a LoRA into that
        // empty tensor is not an error to any code here: `merge` would see numel()==0,
        // do nothing, and return. The job then renders with the BASE weights and no
        // LoRA, and nothing anywhere says so — a silently wrong image, which is the
        // worst failure this codebase has.
        //
        // Every caller today is ordered bake-then-quantise (SDXL's promotion runs after
        // bake_module_inplace in UnetModel::materialise, Anima skips fp8 entirely for a
        // baked DiT), so this throw is unreachable in the current tree. That is exactly
        // why it belongs here: the ordering is a property nothing else enforces, and a
        // future refactor that reorders those two lines would otherwise ship quietly
        // wrong pictures instead of failing. A job that fails is retried; a job that
        // silently drops its LoRAs is a support ticket nobody can reproduce.
        if (lin && lin->is_fp8()) {
            throw std::runtime_error(
                "bake_module_inplace: '" + name + "' is already fp8-quantised — its bf16 "
                "weight has been released, so this merge would be silently dropped. Bake "
                "BEFORE quantising (see UnetModel::materialise), or dequantise first.");
        }
        if (lin || cv) {
            merge(lin ? lin->weight : cv->weight, name + ".weight", /*is_wt=*/true, /*is_nw=*/false);
            // Linear/Conv BIAS. diff-style LoRAs carry a bias delta as
            // <module>.diff_b, which the at-output path folds in; this walk
            // previously visited only .weight, so the in-place bake could not
            // reach it even now that bake_module_into probes for it. Modules
            // constructed with bias=false leave this undefined.
            auto& lcb = lin ? lin->bias : cv->bias;
            if (lcb.defined())
                merge(lcb, name + ".bias", /*is_wt=*/false, /*is_nw=*/false);
        } else {   // LayerNorm / GroupNorm: affine weight (w_norm) + bias (b_norm), no matmul fold
            merge(ln ? ln->weight : gn->weight, name + ".weight", /*is_wt=*/false, /*is_nw=*/true);
            merge(ln ? ln->bias   : gn->bias,   name + ".bias",   /*is_wt=*/false, /*is_nw=*/false);
        }
    }
    // Release the f32 staging accumulated since the last budget-triggered flush, so the bake leaves no
    // retained transient behind (matters most on the tightest cards, where the tail can be well under budget
    // yet still ~hundreds of MiB the resident baked UNet must now share the card with).
    if (device.is_cuda() && staged_since_release > 0) {
        // STOCK only — see the budget-triggered flush above.
        fb::FbCudaAllocator::instance().emptyStockCache();
        ++flushes;
    }
    // Same triage as sanitize_baked_component, adapted to in-place: no clean
    // copy exists here, so a NaN whose provenance we cannot prove is treated
    // as dormant-tolerable only when the merge never touched that tensor.
    // Touched tensors: Inf -> clamp, NaN -> throw (the pre-merge staging in
    // `merge` proved they entered finite... conservatively, we clamp Inf and
    // throw on NaN, matching the bag path's introduced-by-us verdicts).
    if (patched > 0) {
        for (const auto& p : module.named_parameters(/*recurse=*/true)) {
            const auto st = p.value().scalar_type();
            if (st != torch::kHalf && st != torch::kBFloat16 && st != torch::kFloat) continue;
            if (torch::isfinite(p.value()).all().item<bool>()) continue;
            if (torch::isnan(p.value()).any().item<bool>()) {
                spdlog::warn("[bake] in-place: tensor '{}' contains NaN post-merge "
                             "(prefix {}) — may be dormant base corruption; leaving "
                             "as-is (the bag-path bake validates provenance)", p.key(), prefix);
                continue;
            }
            const double fmax = st == torch::kHalf ? 65504.0
                              : st == torch::kBFloat16 ? 3.3895313892515355e38
                              : static_cast<double>(std::numeric_limits<float>::max());   // fp32 params: double::max made the clamp a no-op
            p.value().nan_to_num_(0.0, fmax, -fmax);
            spdlog::warn("[bake] in-place: tensor '{}' overflowed — clamped to ±{:.5g}", p.key(), fmax);
        }
    }
    spdlog::debug("bake_module_inplace: {} modules merged, staging budget {:.0f} MiB → {} cache release(s)",
                  patched, budget / (1024.0 * 1024.0), flushes);
    return patched;
}

// CPU-parallel fallback (used if the GPU bulk bake OOMs).
static Weights bake_component_cpu(
    const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    BakeStats& bs)
{
    Weights baked(clean.label(), clean.prefix(), clean.dtype(), clean.home_node());
    const std::vector<std::string> keys = clean.keys();
    std::vector<torch::Tensor> out(keys.size());
    std::atomic<std::size_t> next{0};
    auto worker = [&]() {
        torch::NoGradGuard nograd;
        std::size_t scratch = 0;
        auto _w0 = std::chrono::steady_clock::now();          // per-worker wall (→ thread_ns)
        unsigned long long l_stage = 0, l_mods = 0, l_tch = 0;
        for (std::size_t i = next.fetch_add(1); i < keys.size(); i = next.fetch_add(1)) {
            const std::string& key = keys[i];
            const torch::Tensor* tp = clean.get(key);
            if (!tp || !tp->defined()) { if (tp) out[i] = *tp; continue; }
            const torch::Tensor& t0 = *tp;
            const bool is_w = suffix_eq(key, ".weight");
            const bool is_b = suffix_eq(key, ".bias");
            const bool is_wt = is_w && (t0.dim() == 2 || t0.dim() == 4);
            const bool is_nw = is_w && t0.dim() == 1;
            if (!is_wt && !is_nw && !is_b) { out[i] = t0; continue; }
            ++l_mods;
            // Lazy + touched-only f32 upcast: share t0 (bf16) and convert to a private f32 buffer ONLY when
            // a LoRA actually lands on this module. ~half the UNet's weights carry no LoRA, so the old eager
            // t0.to(f32) for EVERY module was ~9.9 GiB of wasted convert traffic. Touched modules run the
            // identical f32 math (ensure() fires before the first add/addmm) => byte-identical output.
            // DO NOT merge in bf16 here: Silver's Xeon 4114 (Skylake-SP) has NO AVX512-BF16, so torch's CPU
            // bf16 addmm_ falls back to an emulated scalar path ~10x slower (measured 3.4s -> 33s). f32 GEMM
            // uses AVX512 and is the fast path on this fleet; the "halve the working set" idea regressed.
            torch::Tensor running = t0;
            bool converted = false;
            auto ensure = [&]{ if (!converted) { auto _s = std::chrono::steady_clock::now();
                                                 running = t0.to(torch::kFloat32);
                                                 l_stage += ns_elapsed(_s); converted = true; } };
            const bool touched = bake_module_into(running, key, prefix, stack, is_wt, is_nw, scratch, ensure);
            if (touched) {
                ++l_tch;
                auto _s = std::chrono::steady_clock::now();
                out[i] = running.to(t0.scalar_type()).contiguous();   // f32 → bf16 downcast (→ stage)
                l_stage += ns_elapsed(_s);
            } else {
                out[i] = t0;
            }
        }
        // Fold this worker's buckets into the global once (no per-op atomic contention). read/compute come
        // from the thread_local set by bake_module_into's plain/generic paths on THIS worker thread.
        bs.stage_ns   += l_stage;
        bs.modules    += l_mods;
        bs.touched    += l_tch;
        bs.thread_ns  += ns_elapsed(_w0);
        bs.read_ns    += g_tl_bake.read_ns;
        bs.compute_ns += g_tl_bake.compute_ns;
        g_tl_bake = {};
    };
    // run_pool rethrows the first worker exception ON THIS THREAD. Previously
    // these were raw std::threads, so a c10::Error inside `worker` (host allocator
    // exhaustion on the f32 upcast, a shape mismatch against a mismatched LoRA, a
    // malformed safetensors) escaped the thread entry and hit std::terminate. The
    // caller's catch could never fire: it sits on the thread blocked in join().
    run_pool(bake_threads(), worker, "lora-bake-cpu");
    for (std::size_t i = 0; i < keys.size(); ++i) baked.insert(keys[i], out[i]);
    baked.finalize();
    return baked;
}

// GPU merge: stage each LoRA-TOUCHED module on `device` and run the IDENTICAL bake_module_into math there,
// then pull the result back to host (bf16) so the cached SDXLCheckpoint is host-resident exactly like the
// CPU path. Single-threaded — GPU ops serialise on the stream and one issuing thread keeps the CUDA
// context clean (the prior multi-thread GPU experiments thrashed). Staging is LAZY (ensure() fires only
// when a LoRA actually lands), so ~half the UNet — the untouched modules — never crosses the bus; the
// stage is bf16 H2D + an on-card f32 upcast (half the bytes of a host f32 upcast), and the pull-back
// downcasts on-card before the D2H (half again). This wins on hosts whose CPU lacks the AVX512 f32-GEMM
// fast path: the merge compute (reconstruct Δ + addmm) runs on the GPU instead of the ~10x-slower CPU.
static Weights bake_component_gpu(
    const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device device, BakeStats& bs)
{
    c10::cuda::CUDAGuard guard(device);
    torch::NoGradGuard nograd;
    g_tl_bake = {};                                       // instrumentation: this thread's read/compute
    auto _w0 = std::chrono::steady_clock::now();
    Weights baked(clean.label(), clean.prefix(), clean.dtype(), clean.home_node());
    const std::vector<std::string> keys = clean.keys();
    std::vector<torch::Tensor> out(keys.size());
    std::size_t scratch = 0;

    // VRAM cap. Each touched module is staged as a DISTINCT-shaped f32 buffer that the caching allocator
    // can't reuse across shapes, so freed stagings pile up as reserved cache — for a broad LoRA stack
    // (union of targets ≈ the whole UNet) that climbs to the entire component in f32 (~10 GiB for SDXL,
    // measured), OOMing the fleet's 8-12 GiB cards. So release the cache to the OS once the f32 bytes
    // staged since the last release exceed a budget, capping the bake's extra footprint at ~budget + one
    // module. Budget = half the currently-free VRAM (clamped 1..4 GiB) so big cards release rarely (fast)
    // and tight cards release often (safe). This is the "bake a chunk, evict, continue" idea per-module.
    //
    // ARENA TRUTH, not a driver poll. Once we own the card the driver counts the
    // WHOLE arena as used, so cudaMemGetInfo reports roughly the slice we did
    // not take -- on a 12 GiB card that is ~1 GiB, the budget collapses to its
    // 1 GiB floor, and a broad stack flushes several times as often as it needs
    // to. The poll is kept only for a card we are not the allocator for, where
    // it still means what it says.
    std::size_t free_b = 0;
    if (::foxburrow::Gpu& card = ::foxburrow::Gpus::instance().card(device.index());
        card.has_residency() && card.available_bytes() != SIZE_MAX) {
        free_b = card.available_bytes();
    } else {
        std::size_t total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
    }
    const std::size_t budget = std::clamp<std::size_t>(free_b / 2,
                                   1024ull * 1024 * 1024, 4096ull * 1024 * 1024);
    std::size_t staged_since_release = 0;
    unsigned long long l_stage = 0;   // H2D (ensure) + D2H (pull-back) device-transfer time → stage bucket

    for (std::size_t i = 0; i < keys.size(); ++i) {
        const std::string& key = keys[i];
        const torch::Tensor* tp = clean.get(key);
        if (!tp || !tp->defined()) { if (tp) out[i] = *tp; continue; }
        const torch::Tensor& t0 = *tp;
        const bool is_w  = suffix_eq(key, ".weight");
        const bool is_b  = suffix_eq(key, ".bias");
        const bool is_wt = is_w && (t0.dim() == 2 || t0.dim() == 4);
        const bool is_nw = is_w && t0.dim() == 1;
        if (!is_wt && !is_nw && !is_b) { out[i] = t0; continue; }
        // running starts as the shared host bf16 tensor; ensure() stages it to the card (bf16 H2D → f32
        // upcast on-device) the first time a LoRA lands, so untouched modules never leave host. Time the
        // H2D (blocking for a pageable host tensor) into the stage/transfer bucket.
        torch::Tensor running = t0;
        bool staged = false;
        auto ensure = [&]{ if (!staged) { auto _hs = std::chrono::steady_clock::now();
                                          running = t0.to(device).to(torch::kFloat32);
                                          l_stage += ns_elapsed(_hs); staged = true; } };
        const bool touched = bake_module_into(running, key, prefix, stack, is_wt, is_nw, scratch, ensure);
        if (!touched) { out[i] = t0; continue; }
        // Pull back to host: downcast on-card (halves the D2H), then the blocking D2H copy (→ transfer).
        staged_since_release += static_cast<std::size_t>(running.numel()) * sizeof(float);
        auto _ds = std::chrono::steady_clock::now();
        out[i] = running.to(t0.scalar_type()).to(torch::kCPU).contiguous();
        l_stage += ns_elapsed(_ds);
        running = torch::Tensor();   // drop the GPU f32 now so the release below can reclaim it
        if (staged_since_release >= budget) {
            // STOCK only — see bake_module_inplace's flush comment.
            fb::FbCudaAllocator::instance().emptyStockCache();
            staged_since_release = 0;
        }
    }
    bs.read_ns    += g_tl_bake.read_ns;         // fold this bake's buckets (single-threaded path)
    bs.compute_ns += g_tl_bake.compute_ns;
    bs.stage_ns   += l_stage;                   // H2D + D2H device transfers (GPU path)
    bs.thread_ns  += ns_elapsed(_w0);
    g_tl_bake = {};
    for (std::size_t i = 0; i < keys.size(); ++i) baked.insert(keys[i], out[i]);
    baked.finalize();
    return baked;
}

// Bake `stack` into one UNet/CLIP-L component. Dispatches to the GPU merge (bake_on_gpu() AND a CUDA
// `device`) or the parallel CPU merge. A CUDA OOM in the GPU path falls back to CPU for THIS component
// (same output modulo GEMM reduction order). Both share bake_module_into so the math never diverges.
static Weights bake_component(
    const Weights& clean, const std::string& prefix,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    torch::Device device, BakeStats& bs)
{
    if (device.is_cuda() && bake_on_gpu()) {
        try {
            return bake_component_gpu(clean, prefix, stack, device, bs);
        } catch (const c10::Error& e) {
            spdlog::warn("lora-bake: GPU merge of '{}' failed ({}) — falling back to CPU",
                         clean.label(), e.what());
            c10::cuda::CUDACachingAllocator::emptyCache();
            return bake_component_cpu(clean, prefix, stack, bs);
        }
    }
    return bake_component_cpu(clean, prefix, stack, bs);
}

// Bake `stack` into CLIP-G (OpenCLIP fused-qkv), CPU + parallel across modules:
// mirrors apply_lora_clip_g but adds the reconstructed delta into the weight
// (q/k/v onto in_proj row-slices). Untouched tensors shared; touched cloned.
// No BakeStats parameter: this path records none (it never folded into the old
// global either), so taking one would be an unused argument rather than a
// measurement. Its cost is simply absent from the phase breakdown, as before.
static Weights bake_clip_g_component(
    const Weights& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack)
{
    Weights baked(clean.label(), clean.prefix(), clean.dtype(), clean.home_node());
    const std::vector<std::string> keys = clean.keys();
    std::vector<torch::Tensor> out(keys.size());
    std::atomic<std::size_t> next{0};
    const char* qkv[3] = {"q", "k", "v"};
    auto worker = [&]() {
        torch::NoGradGuard nograd;
        std::size_t scratch = 0;
        for (std::size_t i = next.fetch_add(1); i < keys.size(); i = next.fetch_add(1)) {
            const std::string& key = keys[i];
            const torch::Tensor* tp = clean.get(key);
            if (!tp || !tp->defined()) { if (tp) out[i] = *tp; continue; }
            const torch::Tensor& t0 = *tp;
            const bool inproj = suffix_eq(key, ".attn.in_proj_weight") &&
                                t0.dim() == 2 && t0.size(0) == 3 * t0.size(1);
            const bool lin    = (suffix_eq(key, ".out_proj.weight") ||
                                 suffix_eq(key, ".mlp.c_fc.weight") ||
                                 suffix_eq(key, ".mlp.c_proj.weight")) && t0.dim() == 2;
            const bool lnw    = (suffix_eq(key, ".ln_1.weight") || suffix_eq(key, ".ln_2.weight")) && t0.dim() == 1;
            const bool lnb    = (suffix_eq(key, ".ln_1.bias")   || suffix_eq(key, ".ln_2.bias"))   && t0.dim() == 1;
            if (!inproj && !lin && !lnw && !lnb) { out[i] = t0; continue; }

            torch::Tensor running;   // f32 accumulator; undefined => untouched (shared)
            auto ensure = [&]() { if (!running.defined()) running = t0.to(torch::kFloat32); };
            if (inproj) {
                const std::string mod = key.substr(0, key.size() - std::strlen(".in_proj_weight"));
                const int64_t H = t0.size(1);
                for (int qi = 0; qi < 3; ++qi) {
                    const std::string infix = clip_g_te2_infix(mod, qkv[qi]);
                    if (infix.empty()) break;
                    for (const auto& [lf, ls] : stack) {
                    if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
                    const WeightSource lsrc(*lf);
                        for (const auto& c : clip_g_te2_cands(infix)) {
                            foxburrow::nn::LinearImpl::LoraRec rec;
                            auto slice = (running.defined() ? running : t0)
                                             .slice(0, qi * H, qi * H + H).contiguous();
                            if (reconstruct_lora(lsrc, c, slice, ls, /*allow_factored=*/false, rec, scratch)) {
                                if (rec.D.defined()) {
                                    ensure();
                                    running.slice(0, qi * H, qi * H + H) += rec.scale * rec.D.to(torch::kFloat32);
                                }
                                break;
                            }
                        }
                    }
                }
            } else if (lin) {
                const std::string mod = key.substr(0, key.size() - std::strlen(".weight"));
                const std::string infix = clip_g_te2_infix(mod, nullptr);
                if (!infix.empty())
                    for (const auto& [lf, ls] : stack) {
                    if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
                    const WeightSource lsrc(*lf);
                        for (const auto& c : clip_g_te2_cands(infix)) {
                            foxburrow::nn::LinearImpl::LoraRec rec;
                            if (reconstruct_lora(lsrc, c, running.defined() ? running : t0, ls,
                                                 /*allow_factored=*/false, rec, scratch)) {
                                if (rec.D.defined()) { ensure(); running += rec.scale * rec.D.to(torch::kFloat32); }
                                break;
                            }
                        }
                    }
            } else if (lnw) {
                const std::string mod = key.substr(0, key.size() - std::strlen(".weight"));
                const std::string infix = clip_g_te2_infix(mod, nullptr);
                if (!infix.empty())
                    for (const auto& [lf, ls] : stack) {
                    if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
                    const WeightSource lsrc(*lf);
                        for (const auto& c : clip_g_te2_cands(infix)) {
                            if (lsrc.get(c + ".w_norm")) {
                                auto D = lsrc.materialize(c + ".w_norm").to(torch::kFloat32);
                                if (D.numel() == t0.numel()) { ensure(); running += ls * D.reshape(t0.sizes()); }
                                break;
                            }
                        }
                    }
            } else {  // lnb
                const std::string mod = key.substr(0, key.size() - std::strlen(".bias"));
                const std::string infix = clip_g_te2_infix(mod, nullptr);
                if (!infix.empty())
                    for (const auto& [lf, ls] : stack) {
                    if (!lf) continue;   // BEFORE the deref (the guard was inert one line below it)
                    const WeightSource lsrc(*lf);
                        for (const auto& c : clip_g_te2_cands(infix)) {
                            if (lsrc.get(c + ".b_norm")) {
                                auto b = lsrc.materialize(c + ".b_norm").to(torch::kFloat32).flatten();
                                if (b.numel() == t0.numel()) { ensure(); running += ls * b; }
                                break;
                            }
                        }
                    }
            }
            out[i] = running.defined() ? running.to(t0.scalar_type()).contiguous() : t0;
        }
    };
    // Same hazard as the UNet pool above, and this one runs for EVERY SDXL LoRA
    // bake with no GPU alternative path.
    run_pool(bake_threads(), worker, "lora-bake-clipg");
    for (std::size_t i = 0; i < keys.size(); ++i) baked.insert(keys[i], out[i]);
    baked.finalize();
    return baked;
}

SDXLCheckpoint bake_loras_into_weights(
    const SDXLCheckpoint& clean,
    const std::vector<std::pair<std::shared_ptr<const Weights>, float>>& stack,
    const std::string& stack_signature,
    torch::Device device)
{
    torch::NoGradGuard nograd;
    c10::cuda::OptionalCUDAGuard guard;
    if (device.is_cuda()) guard.set_device(device);
    const auto t0 = std::chrono::steady_clock::now();
    // LoRA READ (→ LOAD_LORA, split out of BAKE_LORA's merge): force the delta bytes into RAM up front in
    // The LoRA deltas are RAM-resident masters (LoraMasterModel) by the time
    // they reach the bake: lora_master() read each file once, into the pool,
    // at resolve time. There is no per-bake file read left to warm or to time
    // -- the read was logged where it happened. prefetch_ms is kept at 0 so
    // the breakdown below still adds up.
    double prefetch_ms = 0.0;
    // Force torch's intra-op pool to 1 for the bake so our inter-op worker threads don't each spawn an
    // intra-op pool (N×N thrash). Ref-counted across concurrent bakes on the bounded CPU lane (see guard).
    BakeIntraopGuard intraop_guard;
    BakeStats bake_stats;   // phase-timer buckets for THIS bake (folded by the component workers)
    // Copies metadata/flags and SHARES the slice pointers. The three baked
    // components are replaced outright below, so only the VAE stays shared --
    // which is correct, and is now a genuine share rather than the tensor-level
    // aliasing copy the inline members used to do.
    SDXLCheckpoint baked = clean;
    baked.unet   = std::make_shared<Weights>(
        bake_component(*clean.unet,   "lora_unet_",           stack, device, bake_stats));
    baked.clip_l = std::make_shared<Weights>(
        bake_component(*clean.clip_l, "lora_te1_text_model_", stack, device, bake_stats));
    baked.clip_g = std::make_shared<Weights>(
        bake_clip_g_component(*clean.clip_g, stack));
    // §7.6.2 the baked components have DIFFERENT bytes than the clean checkpoint, so
    // their content payloads MUST be recomputed here — `baked = clean` copied the
    // CLEAN hashes, and leaving them would let the content-addressed component reuse
    // (and the scheduler's cross-checkpoint residency credit) FALSE-MATCH the baked
    // module to the clean one (serving the wrong weights / mis-crediting VRAM). The
    // VAE is unbaked, so baked.vae_payload stays valid as copied.
    sanitize_baked_component(*baked.unet,   *clean.unet,   stack_signature);
    sanitize_baked_component(*baked.clip_l, *clean.clip_l, stack_signature);
    sanitize_baked_component(*baked.clip_g, *clean.clip_g, stack_signature);
    baked.unet_payload   = component_payload(*baked.unet);
    baked.clip_l_payload = component_payload(*baked.clip_l);
    baked.clip_g_payload = component_payload(*baked.clip_g);
    // VAE + metadata/flags/sha256/home_node/source_path: shared/copied verbatim.
    baked.baked_lora_sig = stack_signature;
    baked.resolved_lora_sig = resolved_stack_sig(stack);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    const bool used_gpu = device.is_cuda() && bake_on_gpu();
    spdlog::info("lora-bake: baked {} LoRA(s) into '{}' on {} ({}) in {:.0f}ms (sig={})",
                 stack.size(), clean.unet->label(), device.str(), used_gpu ? "GPU" : "CPU",
                 ms, stack_signature);
    // Phase breakdown (unet + clip_l; clip_g excluded — small). fileLoad = upfront prefetch of the LoRA
    // files; read = per-module factor materialize; compute = reconstruct Δ + W += Δ math; stage = the
    // base-weight bf16↔f32 casts (CPU path) OR the H2D+D2H device transfers (GPU path). Σthread = summed
    // worker wall; par = Σthread/wall ≈ effective parallelism (→1 = core-bound, why low-core prod is slow).
    constexpr double kNsToMs = 1e-6;
    const auto& bs = bake_stats;
    spdlog::info("lora-bake breakdown: fileLoad={:.0f}ms read={:.0f}ms compute={:.0f}ms "
                 "stage({})={:.0f}ms | Sthread={:.0f}ms par={:.1f}x | touched={}/{} modules",
                 prefetch_ms, bs.read_ns.load() * kNsToMs, bs.compute_ns.load() * kNsToMs,
                 used_gpu ? "xfer" : "cast", bs.stage_ns.load() * kNsToMs, bs.thread_ns.load() * kNsToMs,
                 ms > 0.0 ? (bs.thread_ns.load() * kNsToMs) / ms : 0.0,
                 bs.touched.load(), bs.modules.load());
    return baked;
}

}  // namespace foxburrow
