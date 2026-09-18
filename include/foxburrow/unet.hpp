#pragma once

#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <atomic>
#include <vector>

namespace foxburrow {
class Weights;
class StreamedBlockSequence;
class HostBlockSource;
class HostBlockManifest;

// SDXL UNet (SGM "model.diffusion_model.*"). Single-resolution forward pass:
//   x:       [B, 4, h, w]   (noisy latents)
//   timesteps: [B]          (fractional float; continuous sigma_to_t step value)
//   context: [B, T, 2048]   (CLIP-L 768 || CLIP-G 1280 penultimate, concat on -1)
//   y:       [B, 2816]      (pooled CLIP-G 1280 || size_sincos 1536)
// Returns:
//   [B, 4, h, w] noise prediction (epsilon).
//
// Standard SDXL config:
//   in_channels=4, model_channels=320, channel_mult=[1,2,4],
//   num_res_blocks=2, transformer_depth=[0, 2, 10] (level 0 has no attn),
//   context_dim=2048, num_head_channels=64, adm_in_channels=2816.

// Stage-local exact projections of immutable text conditioning. The caller
// guarantees that this tensor and model weights do not change inside the scope.
// Independent execution threads never share entries; metadata uses this same scope.
class UNetTextProjectionScope {
public:
    explicit UNetTextProjectionScope(const torch::Tensor& immutable_context);
    ~UNetTextProjectionScope();
    UNetTextProjectionScope(const UNetTextProjectionScope&) = delete;
    UNetTextProjectionScope& operator=(const UNetTextProjectionScope&) = delete;
private:
    struct State;
    std::unique_ptr<State> state_;
    State* previous_;
    static thread_local State* current_;
public:
    static bool lookup(const void* layer, const torch::Tensor& context,
                       torch::Tensor& key, torch::Tensor& value);
    static void retain(const void* layer, const torch::Tensor& context,
                       const torch::Tensor& key, const torch::Tensor& value);
};

// ---------- DeepCache state ----------
//
// Pass an instance into `SDXLUNetImpl::forward()` to enable block-level feature
// caching (DeepCache, Ma et al. 2023). On steps where `step_idx % interval == 0`
// (or no cache is stored yet) the UNet runs in full and stashes `cached_feature`
// at a depth set by `branch_id`. On every other step it runs ONLY the outer
// input_blocks (to compute fresh skip residuals) and the outer output_blocks
// (re-using the cached deep feature), skipping the deeper input_blocks, the
// entire middle_block, and the inner output_blocks.
//
// `branch_id` is in diffusers-style units (one diffusers up_block ≈ 3 SGM
// output_blocks for SDXL):
//   0 → most aggressive (run 3 of 9 output_blocks, skip 6) — ~2× faster,
//       biggest quality risk; only the topmost-resolution refinement runs.
//   1 → balanced (run 6 of 9 output_blocks, skip 3) — typical recommended
//       SDXL setting; skips the heavy 1280-ch / depth-10 attention stack.
//   2 → conservative (run all 9 output_blocks, only middle_block skipped) —
//       small (~15%) speedup, near-zero quality loss.
//
// step_idx is bumped by `forward()` itself; callers create the struct once
// and reuse it across the sampler loop. CFG branches are batched (uncond +
// cond in one forward), so a single cache slot serves both.
struct UNetCache {
    int interval  = 1;            // ≤ 1 → caching disabled
    int branch_id = 1;            // 0..2 (diffusers convention)
    int step_idx  = 0;            // managed by forward()
    torch::Tensor cached_feature; // saved on the most recent full step
};

struct SDXLUNetImpl : torch::nn::Module {
    SDXLUNetImpl();

    using StreamBlock = std::pair<std::string, std::shared_ptr<torch::nn::Module>>;
    std::vector<StreamBlock> stream_blocks();
    std::shared_ptr<const Weights> stream_host;
    std::shared_ptr<const HostBlockManifest> stream_blocks_manifest;
    bool streaming() const noexcept { return stream_host || stream_blocks_manifest; }
    std::string stream_tenant;
    std::shared_ptr<StreamedBlockSequence> stream_session;
    void begin_stream_session(torch::Device device, c10::ScalarType dtype,
                              std::shared_ptr<HostBlockSource> source);
    // Populated only by metadata planning; counts the exact executed ranges,
    // including sampler repetitions and skipped DeepCache blocks.
    std::vector<std::size_t> planned_block_uploads;
    std::size_t planned_upload_bytes = 0;

    // Plain forward — runs the full network, no caching.
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& timesteps,
                          const torch::Tensor& context,
                          const torch::Tensor& y);

    // Cached forward — pass non-null `cache` to enable DeepCache. Falls back
    // to the full forward when `cache->interval <= 1`, `cache->branch_id`
    // is out of range, or no cached feature is stored yet.
    torch::Tensor forward(const torch::Tensor& x,
                          const torch::Tensor& timesteps,
                          const torch::Tensor& context,
                          const torch::Tensor& y,
                          UNetCache* cache);

    // CONCURRENT FORWARDS ON THIS INSTANCE. DIAGNOSTIC.
    //
    // The residual SDXL NaN reproduces only with fp8 AND more than one lane per
    // card (0/72 at one lane, 13% at three). This module is a SHARED per-card
    // copy, so the obvious mechanism is two lanes inside the same instance at
    // once — but "two lanes were busy" and "two lanes were in THIS UNet" are
    // different claims, and only the second indicts shared module state. The
    // counter is incremented around the forward and read when a forward comes
    // out NaN, so the report can say which one it was.
    std::atomic<int> in_forward{0};

    // Public submodules (mirroring SGM names so state_dict load is prefix-only):
    torch::nn::Sequential time_embed{nullptr};
    torch::nn::Sequential label_emb{nullptr};
    torch::nn::ModuleList input_blocks{nullptr};
    torch::nn::ModuleList middle_block{nullptr};   // 3 children: ResBlock, ST, ResBlock
    torch::nn::ModuleList output_blocks{nullptr};
    torch::nn::Sequential out{nullptr};

    // Channel record for each input block's output (used to size output_blocks).
    std::vector<int> input_block_channels_;
};
TORCH_MODULE(SDXLUNet);

// Build SDXL UNet from a safetensors file. Default dtype fp16.
SDXLUNet build_unet_from_safetensors(
    SafetensorsFile& weights,
    torch::Device device,
    c10::ScalarType dtype = c10::kHalf);

// Sinusoidal timestep embedding (DDPM/SDXL convention).
//   t: [B] (any float dtype works; cast to float inside)
//   dim: embedding size (must be even for the cos/sin split)
// Returns [B, dim] on the same device as t.
// timestep_embedding moved to dit_common.hpp (sinusoidal_timestep_embedding).

// Build the SDXL "add_time_ids" / size conditioning vector (6 values per row,
// each turned into 256-dim sincos, concatenated to 1536), then prepended with
// the CLIP-G pooled embedding (1280) → final shape [B, 2816].
//
// add_time_ids order matches forge/SGM: [orig_h, orig_w, crop_top, crop_left, target_h, target_w].
torch::Tensor make_added_cond(
    const torch::Tensor& pooled,            // [B, 1280]
    int64_t orig_h, int64_t orig_w,
    int64_t crop_top, int64_t crop_left,
    int64_t target_h, int64_t target_w);

}  // namespace foxburrow
