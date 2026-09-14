#pragma once

// Qwen2.5-VL captioner — the end-to-end VLM: preprocess an image into patch
// pixels, run the vision tower (qwen25_vl_vision), splice the merged vision
// embeddings into the Qwen2.5 decoder (qwen25_vl) at the <|image_pad|> tokens,
// build 3-D M-RoPE positions (get_rope_index), prefill + autoregressive decode,
// and detokenize. CPU preparation supplies immutable shards and tokenizer.

#include "foxburrow/joycaption.hpp"          // JoyCaptionOptions (shared gen knobs)
#include "foxburrow/qwen25_vl.hpp"
#include "foxburrow/qwen25_vl_vision.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

namespace foxburrow {

struct DirectoryContentIdentity;

class Qwen25VLCaptioner {
public:
    // CPU preparation owns immutable shards and tokenizer across GPU copies.
    struct ShardSet {
        std::vector<std::shared_ptr<SafetensorsFile>> shards;
        Qwen3Tokenizer                                tok;
    };
    static std::unique_ptr<Qwen25VLCaptioner> build_from_shards(
        const ShardSet& shards, torch::Device device);

    static std::array<std::int64_t, 2> image_grid(std::int64_t height, std::int64_t width);
    static CaptionSequencePlan sequence_plan(const Qwen3Tokenizer& tokenizer,
        std::int64_t image_tokens, const std::string& system_prompt,
        const std::string& user_prompt, int max_new_tokens);
    [[nodiscard]] std::size_t resident_bytes() const;
    static torch::Tensor prepare_image(const torch::Tensor& image_hwc_u8);

    // Caption one image (raw PNG/JPEG/WebP bytes). const + thread-safe: all
    // mutable per-call state (KV cache, RNG) is local, so one cached instance
    // serves concurrent captions on different threads without locking.
    std::string caption_prepared(const torch::Tensor& pixel_values,
        const CaptionSequencePlan& sequence, const JoyCaptionOptions& opts) const;

    torch::Device device() const { return device_; }

private:
    Qwen25VLCaptioner(Qwen25Model llm, Qwen25VLVision vision,
                      Qwen3Tokenizer tok, torch::Device dev);

    // bytes → (pixel_values [num_patches,1176] on device, grid_h, grid_w in
    // patch units). Replicates Qwen2VLImageProcessor: smart_resize → normalize →
    // temporal tile → merge-block patchify.

    mutable Qwen25Model     llm_{nullptr};
    mutable Qwen25VLVision  vision_{nullptr};
    Qwen3Tokenizer          tok_;
    Qwen25Config            cfg_;
    Qwen25VLVisionConfig    vcfg_;
    torch::Device           device_;
    c10::ScalarType         dt_ = at::kBFloat16;

    // Qwen2VLImageProcessor knobs.
    static constexpr int patch_size_ = 14;
    static constexpr int temporal_patch_ = 2;
    static constexpr int merge_size_ = 2;
    static constexpr int min_pixels_ = 3136;        // 4 * 28 * 28
    static constexpr int max_pixels_ = 1003520;     // 1280 * 28 * 28 — bounded for captioning
    // CLIP normalization (Qwen2.5-VL image_mean/std).
    static constexpr std::array<double, 3> image_mean_ = {0.48145466, 0.4578275, 0.40821073};
    static constexpr std::array<double, 3> image_std_  = {0.26862954, 0.26130258, 0.27577711};
    double repetition_penalty_ = 1.05;    // from generation_config.json
};

}  // namespace foxburrow
