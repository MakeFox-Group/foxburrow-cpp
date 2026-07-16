#pragma once

// Operator catalog — the leaf functions the stage scheduler routes.
//
// Each operator is a free function with explicit (model, input, output)
// signature. NO reliance on a specific ComponentManager or
// SDXLPipeline — operators take model handles + tensors directly so
// the scheduler can run them on any card whose VRAMRegistry resolved
// the needed handle.
//
// The DAG builder in phase 6 composes these into job graphs; the
// placement engine in phase 5 picks the card per op based on residency
// + fit + cost.
//
// The operator tag (config.hpp `known_op_tags()`) is what users name
// in foxburrow.ini's allow_ops/deny_ops — keep these two lists in
// lockstep when adding ops.

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/sampler.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/tokenization.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/vae.hpp"
#include "foxburrow/vram_registry.hpp"

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <functional>
#include <optional>
#include <string>

namespace foxburrow {

// ===========================================================================
// Text encode ops
// ===========================================================================

// op_clip_l_encode — CLIP-L text → sequence embedding.
// Returns concatenated chunk encodings: [1, 77*num_chunks, 768] in fp16/bf16
// (matches clip_l module dtype). The companion clip_g_encode returns
// (sequence [1, 77*N, 1280], pooled [1, 1280]).
struct EncodedSideL {
    torch::Tensor sequence;    // [1, S, 768]
    int           num_chunks = 0;
};

EncodedSideL op_clip_l_encode(
    CLIPLEncoder& clip_l,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype);

struct EncodedSideG {
    torch::Tensor sequence;    // [1, S, 1280]
    torch::Tensor pooled;      // [1, 1280]
    int           num_chunks = 0;
};

EncodedSideG op_clip_g_encode(
    CLIPGEncoder& clip_g,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype);

// Concatenate CLIP-L + CLIP-G chunk-aligned sequences into the SDXL
// 2048-d combined embedding. Caller is responsible for chunk-count
// alignment (pad shorter side with empty-chunk encodes via the per-
// side encode operators above). Returns [1, S, 2048].
// (op_concat_sdxl_conds REMOVED — dead: no callers.)

// ===========================================================================
// UNet sample op
// ===========================================================================

// (op_unet_sample + its RegionalLatentParams / MaskBlendCtx parameter structs were
// REMOVED: dead since the stage-DAG rewrite. Nothing outside this header ever called
// it — the live denoise loop lives in pipeline.cpp — and its private soft-inpaint
// latent_blend was a third copy of a formula whose KEEP-vs-REPAINT exponent bug is
// documented in pipeline.cpp. Shared inpaint math belongs in inpaint_common.hpp.)

// ===========================================================================
// Pixel-space ops
// ===========================================================================

// op_esrgan — RealESRGAN tile-batched upscale. The slot holds the upscaler
// model. The RRDBNet forward is read-only on its weights (pure conv/leaky_relu/
// cat composition, no mutable internal scratch), so concurrent jobs may share
// one loaded net safely — no per-slot mutex.
torch::Tensor op_esrgan(
    UpscalerSlot& slot,
    const torch::Tensor& img01,
    int tile_batch,
    std::size_t budget_bytes);

// (op_bicubic REMOVED — dead: no callers.)

// Single-shot job ops (tag / bgremove / vlm_caption) dispatch through
// their own paths today — TaggerCache + tagger-dispatch loop owns the
// tag flow, and BG/VLM paths run as their own single-stage jobs.
// There was a forward-declared op_tag stub here that nothing called;
// removed to avoid dead code. If/when the tag flow gets folded into
// the SDXL stage-DAG it can be added back as a real implementation.

}  // namespace foxburrow
