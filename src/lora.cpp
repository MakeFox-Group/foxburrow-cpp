#include "foxburrow/lora.hpp"

#include "foxburrow/no_init_layers.hpp"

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
        if (!lin) continue;
        if (!lin->weight.defined() || lin->weight.dim() != 2) continue;
        const auto& target = lin->weight;
        const std::string& mod_name = kv.key();   // e.g. input_blocks.1.0.proj_in

        const std::string sgm_stem = prefix + to_lora_stem(mod_name + ".weight");

        // Two-step lookup:
        //   1. Try the SGM stem verbatim (kohya-default-named LoRAs hit this)
        //   2. Try the diffusers-equivalent (civitai uploads exported from
        //      the diffusers training stack hit this)
        // We pick whichever variant has BOTH lora_down and lora_up present
        // in the file. If neither, the param isn't covered by this LoRA.
        auto file_has = [&](const std::string& stem) {
            return lora.get(stem + ".lora_down.weight") &&
                   lora.get(stem + ".lora_up.weight");
        };
        std::string stem;
        bool came_from_diffusers = false;
        if (file_has(sgm_stem)) {
            stem = sgm_stem;
        } else if (auto diff = sgm_to_diffusers_unet_stem(sgm_stem);
                   diff && file_has(*diff))
        {
            stem = std::move(*diff);
            came_from_diffusers = true;
        } else {
            continue;
        }

        const std::string k_down = stem + ".lora_down.weight";
        const std::string k_up   = stem + ".lora_up.weight";

        // Materialize on the target's device + an fp32 working type for
        // numerical stability of the matmul.
        auto down = lora.materialize(k_down).to(target.device(), torch::kFloat32);
        auto up   = lora.materialize(k_up  ).to(target.device(), torch::kFloat32);

        // up is [out, rank]; down is [rank, in]. Sanity check shapes match
        // the target [out, in].
        if (up.dim() != 2 || down.dim() != 2 ||
            up.size(0) != target.size(0) ||
            down.size(1) != target.size(1) ||
            up.size(1) != down.size(0))
        {
            continue;
        }

        // alpha / rank scaling (defaults to 1 when there's no alpha).
        float alpha_over_rank = 1.0f;
        if (auto alpha_entry = lora.get(stem + ".alpha"); alpha_entry) {
            auto alpha_t = lora.materialize(stem + ".alpha").to(torch::kCPU).to(torch::kFloat32);
            float alpha = alpha_t.item<float>();
            const float rank = static_cast<float>(down.size(0));
            if (rank > 0.0f) alpha_over_rank = alpha / rank;
        }

        // Push the low-rank factors at-output (no weight mutation). Store in
        // the weight's run dtype (bf16) — halves the resident footprint vs
        // fp32 and keeps the fold-in matmul on tensor cores. forward()
        // computes scale*(x@A.T)@B.T with A=down [rank,in], B=up [out,rank].
        const auto run_dtype = target.scalar_type();
        foxburrow::nn::LinearImpl::LoraRec rec;
        rec.A = down.to(run_dtype);              // (rank, in)
        rec.B = up.to(run_dtype);                // (out, rank)
        rec.scale = scale * alpha_over_rank;
        rec.row_offset = 0;
        rec.row_size   = 0;                      // full-output
        lora_bytes += rec.A.numel() * rec.A.element_size()
                    + rec.B.numel() * rec.B.element_size();
        lin->loras.push_back(std::move(rec));
        ++patched;
        if (came_from_diffusers) ++patched_diffusers;
    }
    if (out_bytes) *out_bytes += lora_bytes;
    if (patched_diffusers > 0) {
        spdlog::info("lora: {}/{} weights matched via diffusers→SGM key remap "
                     "(prefix={}, scale={:.2f})",
                     patched_diffusers, patched, prefix, scale);
    }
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
        auto* lin = dynamic_cast<foxburrow::nn::LinearImpl*>(kv.value().get());
        if (!lin || lin->loras.empty()) continue;
        cleared += static_cast<int>(lin->loras.size());
        lin->loras.clear();
    }
    return cleared;
}

}  // namespace foxburrow
