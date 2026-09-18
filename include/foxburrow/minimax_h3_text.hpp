#pragma once

// MinimaxH3TextEncoder — Qwen3-VL-32B truncated to 50 layers, the conditioning
// signal the H3 DiT is built around.
//
// Reference: comfy/text_encoders/minimax.py + qwen3vl.py + qwen35.py (ComfyUI
// 563b98e). Verified against qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors:
//
//   LLM     50 layers, hidden 5120, 64 Q heads / 8 KV heads x 128, ffn 25600
//           NVFP4 weight triples + AWQ pre_quant_scale on o_proj and down_proj
//           embed_tokens I8 [151936, 5120] with a per-ROW F32 scale
//   vision  27 blocks, hidden 1152, 16 heads, patch 16, temporal patch 2,
//           spatial merge 2, learned pos_embed [2304, 1152]
//           merger -> 5120, plus DeepStack mergers after layers 8 / 16 / 24
//
// THE PRESENTATION IS NOT A CHAT TEMPLATE. Everything else in this tree wraps
// the prompt in <|im_start|>user ... — H3 does not. Token ids are raw text with
// no special tokens, and vision blocks are spliced in by hand:
//
//   t2va   <prompt>
//   fl2va  "<Picture 1>: " <vision> ["<Picture 2>: " <vision>] <prompt>
//
// Applying the chat template anyway yields a perfectly valid encode of a
// different prompt, which is why it is called out here.
//
// THREE THINGS THAT ARE EASY TO MISS:
//
// 1. THE OUTPUT IS UNNORMALIZED. The checkpoint is truncated at layer 50, so
//    the conditioning is that layer's raw output — no final RMSNorm, no lm_head.
//    Applying a final norm rescales every conditioning vector.
//
// 2. ROPE IS 3D AND INTERLEAVED. An image occupies a RECTANGLE of positions,
//    not a run, so positions are (t, h, w) triples. Qwen3-VL then interleaves
//    the three axes ACROSS the head dim (every 3rd channel) rather than
//    concatenating them in blocks — a block-wise MRoPE is a different model.
//
// 3. DEEPSTACK. The vision tower's features after layers 8/16/24 are ADDED into
//    the LLM's hidden state at image positions, after decoder layers 0/1/2.
//    Skipping it leaves an image the model can see only through the merger's
//    single summary, which weakens rather than breaks conditioning — so it will
//    not announce itself.
//
// Token tags come back alongside the states: 1 for prose, 0 for the whole
// vision block INCLUDING its flanking start/end tokens. The DiT needs them to
// modulate those rows as video rather than text.

#include "foxburrow/weight_source.hpp"
#include "foxburrow/minimax_h3_dit.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace foxburrow {

class Weights;

struct MinimaxH3TextConfig {
    // Exact request-derived module shape; text-only conditioning never invokes vision.
    bool include_vision = true;
    // ---- LLM ----
    int64_t vocab       = 151936;
    int64_t hidden      = 5120;
    int     num_layers  = 50;
    int     num_heads   = 64;
    int     num_kv_heads = 8;
    int64_t head_dim    = 128;
    int64_t intermediate = 25600;
    double  rope_theta  = 5000000.0;
    double  rms_eps     = 1e-6;
    // Interleaved MRoPE split across the head dim's 64 frequency slots.
    std::vector<int64_t> rope_dims {24, 20, 20};

    // ---- vision ----
    int64_t vis_hidden       = 1152;
    int64_t vis_intermediate = 4304;
    int     vis_depth        = 27;
    int     vis_heads        = 16;
    int64_t patch_size       = 16;
    int64_t temporal_patch   = 2;
    int64_t merge_size       = 2;
    int64_t num_pos_embed    = 2304;   // 48 x 48 learned grid
    std::vector<int>  deepstack_layers {8, 16, 24};
    double vis_eps = 1e-6;

    int64_t merge_dim() const { return vis_hidden * merge_size * merge_size; }
    int64_t grid_per_side() const {
        int64_t n = 0;
        while ((n + 1) * (n + 1) <= num_pos_embed) ++n;
        return n;
    }
};

// Special ids. Raw values rather than tokenizer lookups: they are part of the
// PRESENTATION the model was trained on, not of the text.
inline constexpr std::int64_t kH3VisionStart = 151652;
inline constexpr std::int64_t kH3VisionEnd   = 151653;
inline constexpr std::int64_t kH3Pad         = 151643;

// One vision block: LayerNorm-pre attention + GELU MLP, no rope-free path.
struct H3VisionBlockImpl : torch::nn::Cloneable<H3VisionBlockImpl> {
    H3VisionBlockImpl(int64_t hidden, int heads, int64_t intermediate, double eps);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x, const std::vector<torch::Tensor>& rope);
    nn::Linear qkv{nullptr}, proj{nullptr}, fc1{nullptr}, fc2{nullptr};
    torch::Tensor norm1_w, norm1_b, norm2_w, norm2_b;
    int64_t hidden_, intermediate_;
    int     heads_;
    double  eps_;
};
TORCH_MODULE(H3VisionBlock);

// Patch merger. The main merger norms BEFORE the 2x2 spatial merge; the
// DeepStack mergers norm AFTER it (`postshuffle`), over the merged width. Same
// three tensors, different normalisation axis — reading the checkpoint's
// [1152] vs [4608] norm width is what distinguishes them.
struct H3VisionMergerImpl : torch::nn::Cloneable<H3VisionMergerImpl> {
    H3VisionMergerImpl(int64_t hidden, int64_t merge_dim, int64_t out_hidden,
                       bool post_shuffle, double eps);
    void reset() override;
    torch::Tensor forward(const torch::Tensor& x);
    nn::Linear fc1{nullptr}, fc2{nullptr};
    torch::Tensor norm_w, norm_b;
    int64_t hidden_, merge_dim_, out_hidden_;
    bool    post_shuffle_;
    double  eps_;
};
TORCH_MODULE(H3VisionMerger);

struct H3VisionOutput {
    torch::Tensor merged;                  // [N_merged, llm_hidden]
    std::vector<torch::Tensor> deepstack;  // one [N_merged, llm_hidden] per index
    int64_t grid_h = 0, grid_w = 0;        // pre-merge patch grid
};

class MinimaxH3VisionImpl : public torch::nn::Cloneable<MinimaxH3VisionImpl> {
public:
    explicit MinimaxH3VisionImpl(const MinimaxH3TextConfig& cfg);
    void reset() override;
    void load(const WeightSource& f, torch::Device device, c10::ScalarType dtype);

    // `patches` is [grid_h*grid_w, 3*temporal_patch*patch*patch] as produced by
    // preprocess(); `grid_h`/`grid_w` are the patch grid.
    H3VisionOutput forward(const torch::Tensor& patches, int64_t grid_h, int64_t grid_w);

    // [H, W, 3] float image in [0,1] -> flattened patches + grid. Qwen3-VL
    // normalises to [-1, 1] (mean/std 0.5), NOT with CLIP statistics.
    static std::pair<torch::Tensor, std::pair<int64_t, int64_t>>
    preprocess(const torch::Tensor& image_hwc, const MinimaxH3TextConfig& cfg);

    // The reference's patch_embed is a Conv3d whose kernel EQUALS its stride,
    // so it is a matmul over flattened patches — and the checkpoint's
    // [1152, 3, 2, 16, 16] weight is already in exactly the layout preprocess()
    // flattens to. Running it as a real convolution would be the same numbers
    // for more work.
    nn::Linear      patch_proj{nullptr};
    torch::Tensor   pos_embed_w;           // [2304, 1152] learned 48x48 grid
    std::vector<H3VisionBlock> blocks_;
    H3VisionMerger  merger{nullptr};
    std::vector<H3VisionMerger> deepstack_mergers_;

private:
    MinimaxH3TextConfig cfg_;
};
TORCH_MODULE(MinimaxH3Vision);

struct PreparedH3Text {
    struct Image { torch::Tensor patches; int64_t grid_h = 0, grid_w = 0; };
    struct Piece { torch::Tensor ids; int image = -1; };
    std::vector<Image> images;
    std::vector<Piece> pieces;
    torch::Tensor positions, tags, visual_mask;
    int64_t tokens = 0;
};
std::shared_ptr<const PreparedH3Text> prepare_h3_text(
    const std::string& prompt, const std::vector<torch::Tensor>& images,
    const MinimaxH3TextConfig& config, const Qwen3Tokenizer& tokenizer);

class MinimaxH3TextEncoderImpl : public torch::nn::Cloneable<MinimaxH3TextEncoderImpl> {
public:
    explicit MinimaxH3TextEncoderImpl(const MinimaxH3TextConfig& cfg = {});
    void reset() override;

    static MinimaxH3TextConfig config_from_file(const WeightSource& f);
    static MinimaxH3TextConfig config_from_file(const SafetensorsFile& f) {
        return config_from_file(WeightSource(const_cast<SafetensorsFile&>(f)));
    }

    // The 50 decoder layers hold ~14 GiB PACKED (not the ~50 GiB they would want
    // dequantised, which is why nothing here ever dequantises them).
    //
    // `stream` decides whether that 14 GiB has to fit at once. Resident is the
    // right call on a card with room — the weights land once and every later job
    // reuses them. Streaming pulls each layer in on a copy stream while the
    // previous layer computes, so the resident cost falls to a few layers'
    // worth; it is what lets a card smaller than the encoder run it at all.
    //
    // Either way the weights stay PACKED and go through the W4A16 kernel:
    // streaming does not mean dequantising. `f` must outlive a streamed encoder,
    // which reads from it on every forward.
    // `f` is the file on the cold load and the host master on every
    // re-materialise (the master covers the WHOLE file, so the resident
    // embedding + vision tower restore from RAM too). `path` is the streamed
    // layers' fallback only.
    void load(const WeightSource& f, const std::filesystem::path& path,
              torch::Device device, c10::ScalarType dtype,
              bool stream = false, int prefetch_depth = 0,
              std::shared_ptr<const Weights> stream_host = nullptr);

    struct Encoded {
        torch::Tensor states;   // [1, L, 5120] unnormalized layer-50 output
        torch::Tensor tags;     // [L] int64, 1 prose / 0 vision block
    };

    // fl2va: `images` are the keyframes, in presentation order, each [H, W, 3]
    // float in [0,1]. Empty for t2va.
    Encoded encode(const PreparedH3Text& prepared);

    const MinimaxH3TextConfig& config() const { return cfg_; }

    // INT8 embedding with a per-ROW F32 scale. Not a plain Embedding: the
    // dequantisation is per token id, so it has to happen after the lookup.
    torch::Tensor embed_weight_i8, embed_scale;
    Qwen3Model      llm{nullptr};
    MinimaxH3Vision visual{nullptr};

private:
    torch::Tensor embed_ids(const torch::Tensor& ids) const;
    // Loads the 50 decoder layers RESIDENT with packed NVFP4 weights.
    void load_llm_resident(const WeightSource& f, torch::Device device,
                           c10::ScalarType dtype);
    // Arms per-forward streaming of the 50 decoder layers instead. Leaves the
    // layer parameters CPU-empty and hands Qwen3Model a streaming source; the
    // BlockPrefetcher in encode_embeds_mrope does the rest.
    void load_llm_streaming(const WeightSource& f, const std::filesystem::path& path,
                            torch::Device device, c10::ScalarType dtype, int prefetch_depth,
                            std::shared_ptr<const Weights> stream_host);

    MinimaxH3TextConfig cfg_;
    torch::Device  device_{torch::kCPU};
    c10::ScalarType dtype_ = torch::kBFloat16;
};
TORCH_MODULE(MinimaxH3TextEncoder);

struct ModuleLayout;
// Final packed storage, including AWQ scales held outside registered buffers.
ModuleLayout h3_text_resident_layout(const torch::nn::Module& model);

// Interleaved MRoPE tables from [3, T] positions -> {cos, sin}, each [T, 128].
//
// "Interleaved" is load-bearing: the T axis owns every 3rd frequency slot, H
// and W take the ones at offsets 1 and 2 up to their own extent. Concatenating
// the three axes in blocks instead — the pre-Qwen3-VL convention — rotates the
// same head channels by the wrong axis and quietly degrades image grounding.
std::vector<torch::Tensor> minimax_h3_mrope(const torch::Tensor& position_ids,
                                            int64_t head_dim, double theta,
                                            const std::vector<int64_t>& rope_dims,
                                            torch::Device dev, c10::ScalarType dt);

}  // namespace foxburrow
