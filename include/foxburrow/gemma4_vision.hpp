#pragma once

// The Gemma 4 vision tower (LLM_DESIGN §2A "Vision tower", §6.1): image
// preprocessing exactly as transformers' Gemma4ImageProcessor, the 27-layer
// encoder, the 3x3 pooler and the standardisation. The output is the tower's
// native width, bf16 [soft tokens, 1152]; the LLM card applies the projector.

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <utility>
#include <vector>

namespace foxburrow::gemma4 {

inline constexpr std::int64_t kVisionWidth = 1152;
inline constexpr std::int64_t kVisionPatch = 16;
inline constexpr std::int64_t kVisionPool = 3;
inline constexpr int kMaxSoftTokens = 1120;   // owner: 280 and 560 misread fine detail

// One image, preprocessed: its patches in row-major patch order.
struct VisionInput {
    torch::Tensor patches;      // float32 [P, 768] in [0, 1]; each patch (row, column, channel)
    torch::Tensor positions;    // int64 [P, 2]: each patch's (x, y)
    std::int64_t patches_high = 0, patches_wide = 0;
    std::int64_t tokens() const { return patches_high * patches_wide / (kVisionPool * kVisionPool); }
};

// The size (height, width) Gemma4ImageProcessor resizes an image to: the
// largest multiples of 48 within max_soft_tokens * 9 patches, aspect kept.
// Throws std::invalid_argument for an image it cannot fit.
std::pair<std::int64_t, std::int64_t> vision_resize(std::int64_t height, std::int64_t width, int max_soft_tokens);
// The soft tokens an image of this size becomes.
std::int64_t vision_tokens(std::int64_t height, std::int64_t width, int max_soft_tokens);

// `rgb`: uint8 [H, W, 3] on the host. The resize is libtorch's bicubic with
// antialiasing on uint8, the kernel torchvision itself calls.
VisionInput preprocess_image(const torch::Tensor& rgb, int max_soft_tokens = kMaxSoftTokens);
// Any decoded image (uint8 [H, W, C], C of 1-4) as RGB, as PIL's convert("RGB").
torch::Tensor to_rgb(const torch::Tensor& hwc);
// An encoded image decoded to RGB uint8 [H, W, 3] as PIL decodes it, so the
// encoder sees the pixels the model was used with: JPEG through libjpeg with
// PIL's settings (the burrow's own decoder differs by up to 3 levels, which
// triples the encoding error on a q60 JPEG), anything else through the
// burrow's decoder, which matches PIL for PNG. Throws std::invalid_argument
// for an image it cannot decode.
torch::Tensor decode_image_for_vision(const std::uint8_t* data, std::size_t len);

struct VisionLayer {
    torch::Tensor q, k, v, o;                     // bf16 [1152, 1152]
    torch::Tensor q_norm, k_norm;                 // bf16 [72]
    torch::Tensor input_norm, post_attention_norm, pre_ffw_norm, post_ffw_norm;   // bf16 [1152]
    torch::Tensor gate, up;                       // bf16 [4304, 1152]
    torch::Tensor down;                           // bf16 [1152, 4304]
};

struct VisionWeights {
    torch::Tensor patch_proj;       // bf16 [1152, 768]
    torch::Tensor position_table;   // bf16 [2, 10240, 1152]: x and y
    std::vector<VisionLayer> layers;
    torch::Tensor std_bias, std_scale;   // bf16 [1152]
    std::int64_t heads = 16, head_dim = 72;
    double rope_theta = 100.0;
    double rms_eps = 1e-6;
    std::size_t device_bytes() const;
};

// The tower's tensors (`model.vision_tower.*`) from these safetensors files:
// a Gemma 4 checkpoint's shards, or one file holding the tower alone.
VisionWeights load_gemma4_vision(const std::vector<std::filesystem::path>& files, torch::Device device);

// Encodes one image on the weights' card: bf16 [tokens, 1152]. With `trace`,
// each layer's output (bf16 [P, 1152]) is appended to it.
torch::Tensor encode_image(const VisionWeights& w, const VisionInput& input,
                           std::vector<torch::Tensor>* trace = nullptr);

}  // namespace foxburrow::gemma4
