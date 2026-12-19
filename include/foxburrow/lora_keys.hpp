#pragma once

#include "foxburrow/ascii_case.hpp"
#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace foxburrow {

// THE list of the tensor suffixes an adapter file hangs on a module's name:
// every one reconstruct_lora (and the norm / bias probes) reads. A key that
// ends in one names a module; what is left of the key is the module's stem.
// (A bare ".weight" / ".bias" is not in it: that is what a checkpoint carries.)
inline constexpr std::string_view kLoraAdapterSuffixes[] = {
    ".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight",
    ".lora_A.default.weight", ".lora_B.default.weight",
    ".lora_magnitude_vector.weight", ".lora_magnitude_vector",
    ".lora_up.weight", ".lora_down.weight", ".lora_mid.weight",
    ".lora.up.weight", ".lora.down.weight", "_lora.up.weight", "_lora.down.weight",
    ".lora_B.weight", ".lora_A.weight",
    ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b", ".hada_t1", ".hada_t2",
    ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b", ".lokr_w1", ".lokr_w2", ".lokr_t1", ".lokr_t2",
    ".a1.weight", ".a2.weight", ".b1.weight", ".b2.weight",
    ".oft_blocks", ".oft_diag", ".rescale", ".dora_scale", ".scalar",
    ".diff_b", ".diff", ".on_input", ".w_norm", ".b_norm", ".alpha",
};

// The suffix of the list a key ends in; empty when it ends in none.
inline std::string_view lora_adapter_suffix(std::string_view key) {
    for (const auto suffix : kLoraAdapterSuffixes)
        if (key.size() > suffix.size() && key.substr(key.size() - suffix.size()) == suffix) return suffix;
    return {};
}

// A key's stem: the key without its adapter suffix (the whole key when it has
// none).
inline std::string_view lora_stem(std::string_view key) {
    return key.substr(0, key.size() - lora_adapter_suffix(key).size());
}

// A key's MODULE stem: its stem, and for a file that stores a whole tensor
// under a module's name (no adapter suffix), the name without its ".weight".
// THE reading every list of an adapter file's modules is made with.
inline std::string_view lora_module_stem(std::string_view key) {
    const std::string_view stem = lora_stem(key);
    constexpr std::string_view weight = ".weight";
    if (stem.size() == key.size() && key.size() > weight.size() &&
        key.substr(key.size() - weight.size()) == weight)
        return key.substr(0, key.size() - weight.size());
    return stem;
}

// The suffixes of the DOWN factor of a low-rank pair, and of the UP one, in the
// three spellings there are (kohya, PEFT, PEFT with its adapter's name).
inline constexpr std::string_view kLoraDownSuffixes[] = {".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight"};
inline constexpr std::string_view kLoraUpSuffixes[]   = {".lora_B.weight", ".lora_up.weight", ".lora_B.default.weight"};

// The stem of a DOWN-factor key; empty for any other key.
inline std::string lora_down_stem(std::string_view key) {
    for (const auto suffix : kLoraDownSuffixes)
        if (key.size() > suffix.size() && key.substr(key.size() - suffix.size()) == suffix)
            return std::string(key.substr(0, key.size() - suffix.size()));
    return {};
}

// The UP-factor key that goes with a stem, in whichever spelling `has` knows.
template <typename Has>
std::optional<std::string> lora_up_key(const Has& has, const std::string& stem) {
    for (const auto suffix : kLoraUpSuffixes)
        if (has(stem + std::string(suffix))) return stem + std::string(suffix);
    return std::nullopt;
}

// A module's name in ONE spelling, whatever convention wrote it:
//   diffusion_model.transformer_blocks.0.attn1.to_q   (PEFT / diffusers)
//   lora_unet_transformer_blocks_0_attn1_to_q         (kohya)
// both give "transformerblocks0attn1toq": the root every writer puts in front
// is dropped, and only letters and digits are kept, in lower case. (Splitting
// on '_' cannot work: "transformer_blocks" and "to_q" use the separator the
// path does.) The registry's classifier and the loaders that find a module by
// name (LTX, H3, Z-Image) all read a key through this ONE function, so what
// the registry reports is what the loaders can find.
inline std::string lora_canon_module(std::string_view name) {
    // (twice: PEFT's "base_model.model." may stand in front of a root of the
    // model's own, "base_model.model.diffusion_model.blocks...")
    for (int pass = 0; pass < 2; ++pass) {
        for (const std::string_view root : {"model.diffusion_model.", "base_model.model.", "diffusion_model.",
                                            "lora_transformer_", "lora_unet_", "lora_te_", "lycoris_",
                                            "transformer.", "unet."}) {
            if (name.substr(0, root.size()) == root) { name.remove_prefix(root.size()); break; }
        }
    }
    std::string out;
    out.reserve(name.size());
    for (const char c : name)
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) out += c;
        else if (c >= 'A' && c <= 'Z') out += ascii_lower(c);
    return out;
}

// ComfyUI-native SD-family LoRA keys -> kohya keys.
//
// ComfyUI's own LoRA writers (the "Save LoRA" / extract nodes) do not use the
// kohya `lora_unet_` / `lora_te1_` / `lora_te2_` stems. They save the SAME
// modules under the model's own dotted state-dict paths:
//
//   diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.lora_down.weight
//     -> lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight
//   text_encoders.clip_l.transformer.text_model.encoder.layers.9.self_attn.q_proj.diff_b
//     -> lora_te1_text_model_encoder_layers_9_self_attn_q_proj.diff_b
//   text_encoders.clip_g.transformer.text_model.encoder.layers.0.mlp.fc1.lora_up.weight
//     -> lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_up.weight
//
// The registry classifier recognised a LoRA only by the kohya stems, so these
// files hashed, classified Unknown and were never advertised (six on maltose,
// 2026-09-20, e.g. il_style_augmenter_v2). Both the classifier and the LoRA
// master load run every key through this ONE function, so what the registry
// accepts is exactly what the bakers can find.
//
// Deliberately narrow, because a false positive turns a checkpoint into a
// "LoRA":
//   * UNet keys only under the SGM roots (input_blocks / middle_block /
//     output_blocks / time_embed / label_emb / out). Every other family that
//     spells a LoRA under `diffusion_model.` (Anima, Wan, H3, LTX, Flux,
//     Qwen, HiDream) uses different roots and is left untouched.
//   * Only LoRA-factor suffixes. A bare `.weight` / `.bias` is what a
//     ComfyUI-saved UNet or CLIP checkpoint carries, never mapped.
// Returns nullopt when the key is not a ComfyUI-native SD-family LoRA key.
inline std::optional<std::string> comfy_lora_key_to_kohya(std::string_view key) {
    struct Root { std::string_view from, to; };
    static constexpr Root kRoots[] = {
        {"diffusion_model.input_blocks.",  "lora_unet_input_blocks."},
        {"diffusion_model.middle_block.",  "lora_unet_middle_block."},
        {"diffusion_model.output_blocks.", "lora_unet_output_blocks."},
        {"diffusion_model.time_embed.",    "lora_unet_time_embed."},
        {"diffusion_model.label_emb.",     "lora_unet_label_emb."},
        {"diffusion_model.out.",           "lora_unet_out."},
        {"text_encoders.clip_l.transformer.", "lora_te1_"},
        {"text_encoders.clip_l.",             "lora_te1_"},
        {"text_encoders.clip_g.transformer.", "lora_te2_"},
        {"text_encoders.clip_g.",             "lora_te2_"},
        // diffusers / PEFT (train_dreambooth_lora_sdxl, OneTrainer, SimpleTuner):
        // the UNet2DConditionModel's own module paths under "unet." or bare, and
        // the two text encoders as "text_encoder." / "text_encoder_2.". Only the
        // UNet's own roots, for the reason given above.
        {"unet.down_blocks.",    "lora_unet_down_blocks."},
        {"unet.mid_block.",      "lora_unet_mid_block."},
        {"unet.up_blocks.",      "lora_unet_up_blocks."},
        {"unet.conv_in.",        "lora_unet_conv_in."},
        {"unet.conv_out.",       "lora_unet_conv_out."},
        {"unet.conv_norm_out.",  "lora_unet_conv_norm_out."},
        {"unet.time_embedding.", "lora_unet_time_embedding."},
        {"unet.add_embedding.",  "lora_unet_add_embedding."},
        {"down_blocks.",         "lora_unet_down_blocks."},
        {"mid_block.",           "lora_unet_mid_block."},
        {"up_blocks.",           "lora_unet_up_blocks."},
        {"text_encoder.text_model.",   "lora_te1_text_model."},
        {"text_encoder_2.text_model.", "lora_te2_text_model."},
        // SimpleTuner's LyCORIS wrapper and kohya's OFT network: kohya's stems
        // under another prefix.
        {"lycoris_down_blocks_",   "lora_unet_down_blocks_"},
        {"lycoris_mid_block_",     "lora_unet_mid_block_"},
        {"lycoris_up_blocks_",     "lora_unet_up_blocks_"},
        {"lycoris_input_blocks_",  "lora_unet_input_blocks_"},
        {"lycoris_middle_block_",  "lora_unet_middle_block_"},
        {"lycoris_output_blocks_", "lora_unet_output_blocks_"},
        {"oft_unet_",              "lora_unet_"},
    };
    for (const auto& root : kRoots) {
        if (key.substr(0, root.from.size()) != root.from) continue;
        const std::string_view rest = key.substr(root.from.size());
        // diffusers' older attention-processor files: the projection is named
        // "...attn1.processor.to_q" (the output one "...processor.to_out", with
        // no ".0") and its two tensors end "_lora.down.weight" / "_lora.up.weight".
        for (const auto& [suffix, kohya] : {std::pair<std::string_view, std::string_view>
                 {"_lora.down.weight", ".lora_down.weight"}, {"_lora.up.weight", ".lora_up.weight"}}) {
            if (rest.size() <= suffix.size() ||
                rest.substr(rest.size() - suffix.size()) != suffix) continue;
            std::string module(rest.substr(0, rest.size() - suffix.size()));
            if (const auto at = module.find(".processor."); at != std::string::npos)
                module.erase(at, std::string_view(".processor").size());
            if (module.size() > 7 && module.compare(module.size() - 7, 7, ".to_out") == 0)
                module.append(".0");
            std::string stem(root.to);
            stem.append(module);
            std::replace(stem.begin(), stem.end(), '.', '_');
            stem.append(kohya);
            return stem;
        }
        for (const auto suffix : kLoraAdapterSuffixes) {
            if (rest.size() <= suffix.size() ||
                rest.substr(rest.size() - suffix.size()) != suffix) continue;
            // kohya stem = the module path with '.' -> '_'. The UNet root keeps
            // its own separator in `to` so the stem is built from one string.
            std::string stem(root.to);
            stem.append(rest.substr(0, rest.size() - suffix.size()));
            std::replace(stem.begin(), stem.end(), '.', '_');
            stem.append(suffix);
            return stem;
        }
        return std::nullopt;   // right root, unrecognised tensor: not a LoRA factor
    }
    return std::nullopt;
}

}  // namespace foxburrow
