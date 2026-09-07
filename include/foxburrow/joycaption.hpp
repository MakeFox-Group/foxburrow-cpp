#pragma once

// JoyCaption Beta One (NF4) — end-to-end VLM caption pipeline.
//
// Composes:
//   - SigLIP2 so400m vision encoder (bf16)
//   - LLaVA multimodal projector (NF4 → bf16)
//   - Llama 3.1 8B Instruct decoder (NF4) with KV cache
//   - Llama 3.1 tokenizer
//   - Image preprocessing (Lanczos resize to 384, normalize to [-1, 1])
//
// Public entry: `JoyCaption::caption(image, system_prompt, user_prompt, opts)`
// returns the generated caption as UTF-8 text.

#include "foxburrow/llama3.hpp"
#include "foxburrow/llama3_tokenizer.hpp"
#include "foxburrow/llava_projector.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/siglip2.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

namespace foxburrow {

struct DirectoryContentIdentity;

struct JoyCaptionOptions {
    int    max_new_tokens = 256;
    double temperature    = 0.6;
    double top_p          = 0.9;
    // Stop early when one of these ids is sampled.
    std::vector<std::int64_t> eos_ids;  // defaults to {128001, 128008, 128009}
    // Optional random seed; -1 = nondeterministic.
    std::int64_t seed = -1;
};

class JoyCaption {
public:
    // Load all components onto `device`. Discovers the model shards under
    // `model_dir/model-*.safetensors`. Requires:
    //   - model_dir/tokenizer.json
    //   - model_dir/config.json (just for sanity / version checks)
    //   - model_dir/model-*-of-*.safetensors
    static std::unique_ptr<JoyCaption> load(
        const std::filesystem::path& model_dir,
        torch::Device device);

    // Split-phase load for the disk-loader gate (VlmModel::materialise).
    // `open_shards` performs the SERIAL disk-read phase: tokenizer + the
    // mmap/parse of every model-*.safetensors shard. The cache loader releases
    // the gate after this and calls `build_from_shards` (the parallel-safe
    // GPU phase: ->to(device,bf16)/load_from/stream-sync).
    struct ShardSet {
        std::vector<std::shared_ptr<SafetensorsFile>> shards;
        Llama3Tokenizer                               tok;
    };
    static ShardSet open_shards(const std::filesystem::path& model_dir,
                               const DirectoryContentIdentity* source = nullptr);
    static std::unique_ptr<JoyCaption> build_from_shards(
        ShardSet&& shards, torch::Device device);

    // Caption one image. The image arrives as raw bytes (PNG/JPEG/WebP).
    // The pipeline:
    //   1. Decode → HWC uint8
    //   2. Lanczos-resize to 384×384
    //   3. Normalize → bf16 [1, 3, 384, 384] on device
    //   4. Vision encode → [1, 729, 1152]
    //   5. Projector → [1, 729, 4096]
    //   6. Tokenize prompt template, embed text tokens
    //   7. Splice image features at the image-token position
    //   8. Llama prefill → first-token logits
    //   9. Sample loop (temp/top_p) until EOS or max_new_tokens
    //  10. Detokenize and return
    //
    // const + thread-safe: all mutable per-call state (KV cache, RNG) is local
    // to the call, so a single cached instance serves concurrent captions on
    // different threads without locking. The sampler's RNG is a per-call
    // generator seeded from opts.seed — no global default-generator mutation.
    std::string caption(
        const std::vector<std::uint8_t>& image_bytes,
        const std::string& system_prompt,
        const std::string& user_prompt,
        const JoyCaptionOptions& opts = {}) const;

    // Lower-level: caption from an already-decoded HWC uint8 image.
    std::string caption_from_tensor(
        const torch::Tensor& image_hwc_u8,
        const std::string& system_prompt,
        const std::string& user_prompt,
        const JoyCaptionOptions& opts = {}) const;

    torch::Device device() const { return device_; }

private:
    JoyCaption(SigLIP2Vision vision, LlavaProjector proj, Llama3Model llm,
               Llama3Tokenizer tok, torch::Device dev);

    // Build the bf16 [1, 3, 384, 384] tensor on device from a HWC uint8 image.
    torch::Tensor preprocess_image_(const torch::Tensor& hwc_u8) const;

    // Run the vision tower + projector on an already-preprocessed image
    // batch. Returns [B, 729, 4096] bf16 on device.
    torch::Tensor encode_image_(const torch::Tensor& pixel_values) const;

    // The module holders are `mutable`: their `forward*`/`embed`/`alloc_kv_cache`
    // entry points are non-const in libtorch (nn::Module convention), but the
    // weights are read-only after load() — no JoyCaption member is mutated by a
    // caption call. Making the holders mutable lets caption() be genuinely const
    // (and therefore safe to share read-only across concurrent caption threads).
    mutable SigLIP2Vision   vision_{nullptr};
    mutable LlavaProjector  proj_{nullptr};
    mutable Llama3Model     llm_{nullptr};
    Llama3Tokenizer         tok_;
    torch::Device           device_;
};

}  // namespace foxburrow
