#pragma once

// The Gemma 4 vision tower (LLM_DESIGN §2A "Vision tower", §6.1): image
// preprocessing exactly as transformers' Gemma4ImageProcessor, the 27-layer
// encoder, the 3x3 pooler and the standardisation. The output is the tower's
// native width, bf16 [soft tokens, 1152]; the LLM card applies the projector.

#include "foxburrow/plan_dim.hpp"
#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow {
struct StageResourcePlan;
}

namespace foxburrow::plan { struct PlanDraft; }

namespace foxburrow::gemma4 {

inline constexpr std::int64_t kVisionWidth = 1152;
inline constexpr std::int64_t kVisionIntermediate = 4304;
inline constexpr std::int64_t kVisionHeads = 16;
inline constexpr std::int64_t kVisionHeadDim = 72;
inline constexpr std::int64_t kVisionPositions = 10240;
inline constexpr int kVisionLayers = 27;
inline constexpr double kVisionRopeTheta = 100.0;
inline constexpr std::int64_t kVisionPatch = 16;
inline constexpr std::int64_t kVisionPool = 3;
inline constexpr int kMaxSoftTokens = 1120;   // owner: 280 and 560 misread fine detail
// The preprocessing an encoding depends on, part of the encoder identity.
inline constexpr const char* kVisionPreprocessing =
    "gemma4-image-processor;libjpeg-islow-fancy;exif-upright;alpha-on-white;bicubic-aa-uint8";

// One image, preprocessed: its patches in row-major patch order.
struct VisionInput {
    torch::Tensor patches;      // float32 [P, 768] in [0, 1]; each patch (row, column, channel)
    torch::Tensor positions;    // int64 [P, 2]: each patch's (x, y)
    // 2D axial RoPE per patch, float32 [P, 1, 72]: dimensions 0-35 turn with
    // x, 36-71 with y, by the same 18 frequencies (made on the host, so the
    // encode needs no host round trip).
    torch::Tensor rope_cos, rope_sin;
    // (Dims: a plan's trace hands its symbols; preprocessing the picture's own)
    plan::Dim patches_high{0}, patches_wide{0};
    std::int64_t tokens() const;
};

// The size (height, width) Gemma4ImageProcessor resizes an image to: the
// largest multiples of 48 within max_soft_tokens * 9 patches, aspect kept.
// Throws std::invalid_argument for an image it cannot fit.
std::pair<std::int64_t, std::int64_t> vision_resize(std::int64_t height, std::int64_t width, int max_soft_tokens);
// The patch grid (rows, columns) of an image resized to (height, width) by vision_resize.
inline std::pair<std::int64_t, std::int64_t> vision_patch_grid(std::int64_t resized_height, std::int64_t resized_width) {
    return {resized_height / kVisionPatch, resized_width / kVisionPatch};
}
// Throws std::invalid_argument unless the grid is whole 3x3 pooling blocks (the encode's and its plan's one test).
void check_vision_grid(std::int64_t patches_high, std::int64_t patches_wide);
// The soft tokens a patch grid becomes (one per 3x3 block).
inline std::int64_t vision_grid_tokens(std::int64_t patches_high, std::int64_t patches_wide) {
    return patches_high * patches_wide / (kVisionPool * kVisionPool);
}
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
// The (height, width) decode_image_for_vision will give, from the header
// alone. Throws std::invalid_argument for an unreadable or oversized image.
std::pair<std::int64_t, std::int64_t> image_size_for_vision(const std::uint8_t* data, std::size_t len);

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
    std::int64_t heads = kVisionHeads, head_dim = kVisionHeadDim;
    double rms_eps = 1e-6;
    std::size_t device_bytes() const;
};

// Every tensor of the tower, by its name under `model.vision_tower.` in a
// Gemma 4 checkpoint (and in a file holding the tower alone), with its shape.
const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& vision_tensor_shapes();
// The weights view over tensors looked up by those names.
VisionWeights vision_weights(const std::function<torch::Tensor(const std::string&)>& get);

// The tower as a module whose parameters carry the checkpoint's names: what
// the burrow's host master and device restore bind. Built under
// ShapeModuleConstructionScope its tensors are shape placeholders.
class Gemma4VisionTowerImpl : public torch::nn::Module {
public:
    Gemma4VisionTowerImpl();
    VisionWeights weights() const;
};
TORCH_MODULE(Gemma4VisionTower);

// The tower's tensors (`model.vision_tower.*`) from these safetensors files
// straight onto a device (tools; the daemon restores from its host master).
VisionWeights load_gemma4_vision(const std::vector<std::filesystem::path>& files, torch::Device device);

// The encoder identity (LLM_DESIGN §6.2): sha256, hex, over every tower
// tensor (name, shape, bf16 bytes, in name order) and the preprocessing
// method. An encoding is valid only for the identity that made it; the LLM
// card accepts only the identity its projector was trained with. The token
// budget is not part of it: each encoding states its own (result meta).
std::string vision_encoder_identity(const std::function<torch::Tensor(const std::string&)>& get);
// The identity of the tower inside a Gemma 4 checkpoint directory: what the
// LLM card's projector accepts (reads the tower's tensors on the host).
std::string vision_encoder_identity_of_checkpoint(const std::filesystem::path& dir);

// Encodes one image on the weights' card: bf16 [tokens, 1152]. `planned`:
// attention runs as the stage's committed resource plan says (the burrow);
// false only for tools, which have no burrow arena to plan against. With
// `trace`, each layer's output (bf16 [P, 1152]) is appended to it.
torch::Tensor encode_image(const VisionWeights& w, const VisionInput& input,
                           std::vector<torch::Tensor>* trace = nullptr, bool planned = true);

// The draft of encoding a grid of patches on `cuda_index` (its activation, workspace, output and attention
// plans, traced into `plan`, which must outlive the draft's plan_stage: draft_of), by replaying the encode over
// shape-only weights (`meta`, from a tower built under ShapeModuleConstructionScope) on the meta device. The
// grid's sides may be a template's symbols. Weight bytes are the caller's: they come from the host master. `job`:
// the job's prepared input tensors (their dtypes and layouts; the trace's inputs are fb::meta_input's).
plan::PlanDraft plan_vision_encode(StageResourcePlan& plan, const VisionWeights& meta, int cuda_index,
                        const plan::Dim& patches_high, const plan::Dim& patches_wide, std::size_t workspace_limit,
                        const VisionInput& job);

}  // namespace foxburrow::gemma4
