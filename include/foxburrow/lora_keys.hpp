#pragma once

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

namespace foxburrow {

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
    };
    // Every tensor suffix reconstruct_lora (and the norm / bias probes) reads,
    // multi-segment ones first so `.lora_down.weight` never splits at `.weight`.
    static constexpr std::string_view kSuffixes[] = {
        ".lora_down.weight", ".lora_up.weight", ".lora_mid.weight",
        ".lora.down.weight", ".lora.up.weight",
        ".lora_A.weight", ".lora_B.weight", ".lora_magnitude_vector.weight",
        ".a1.weight", ".a2.weight", ".b1.weight", ".b2.weight",
        ".alpha", ".dora_scale", ".lora_magnitude_vector",
        ".diff_b", ".diff", ".w_norm", ".b_norm",
        ".hada_w1_a", ".hada_w1_b", ".hada_w2_a", ".hada_w2_b", ".hada_t1", ".hada_t2",
        ".lokr_w1_a", ".lokr_w1_b", ".lokr_w1", ".lokr_w2_a", ".lokr_w2_b", ".lokr_w2", ".lokr_t2",
        ".oft_blocks", ".oft_diag", ".rescale",
    };
    for (const auto& root : kRoots) {
        if (key.substr(0, root.from.size()) != root.from) continue;
        const std::string_view rest = key.substr(root.from.size());
        for (const auto suffix : kSuffixes) {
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
