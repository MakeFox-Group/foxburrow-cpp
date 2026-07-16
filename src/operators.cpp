#include "foxburrow/operators.hpp"

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/oom_recovery.hpp"
#include "foxburrow/regional.hpp"
#include "foxburrow/tiled_vae.hpp"
#include "foxburrow/upscaler_cache.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <spdlog/spdlog.h>

#include <chrono>

namespace foxburrow {

// Local helpers — encode a single CLIP chunk. These mirror the
// previously-private helpers in pipeline.cpp's anonymous namespace,
// hoisted here so the operator catalog is self-contained.
namespace {

torch::Tensor encode_clip_l_chunk_op(CLIPLEncoder& clip, const PromptChunk& chunk,
                                      torch::Device device, torch::Dtype out_dtype) {
    auto ids = torch::tensor(chunk.tokens,
        torch::TensorOptions().dtype(torch::kLong).device(device)).unsqueeze(0);
    auto z = clip->forward(ids);   // [1, 77, 768]
    return z.to(out_dtype);
}

std::pair<torch::Tensor, torch::Tensor>
encode_clip_g_chunk_op(CLIPGEncoder& clip, const PromptChunk& chunk,
                       torch::Device device, torch::Dtype out_dtype) {
    auto ids = torch::tensor(chunk.tokens,
        torch::TensorOptions().dtype(torch::kLong).device(device)).unsqueeze(0);
    auto [seq, pooled] = clip->forward(ids);   // [1,77,1280], [1,1280]
    return {seq.to(out_dtype), pooled.to(out_dtype)};
}

}  // namespace

// ---------------------------------------------------------------------------
// op_clip_l_encode
// ---------------------------------------------------------------------------
EncodedSideL op_clip_l_encode(
    CLIPLEncoder& clip_l,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype)
{
    auto frags = parse_attention(prompt);
    auto chunks = build_chunks(frags, bpe, PadTokenPolicy::EOS);
    std::vector<torch::Tensor> pieces;
    pieces.reserve(chunks.size());
    for (auto& c : chunks) {
        pieces.push_back(encode_clip_l_chunk_op(clip_l, c, device, out_dtype));
    }
    EncodedSideL out;
    out.sequence  = torch::cat(pieces, /*dim=*/1);   // [1, 77*N, 768]
    out.num_chunks = static_cast<int>(chunks.size());
    return out;
}

// ---------------------------------------------------------------------------
// op_clip_g_encode
// ---------------------------------------------------------------------------
EncodedSideG op_clip_g_encode(
    CLIPGEncoder& clip_g,
    const ClipBPE& bpe,
    const std::string& prompt,
    torch::Device device,
    torch::Dtype out_dtype)
{
    auto frags = parse_attention(prompt);
    auto chunks = build_chunks(frags, bpe, PadTokenPolicy::Zero);
    std::vector<torch::Tensor> seq_pieces;
    seq_pieces.reserve(chunks.size());
    // A1111/Forge SDXL convention: the pooled embed comes from the FIRST chunk
    // only (see the live encode path in pipeline.cpp `first_pooled`). The old
    // comment here claimed LAST-chunk pooling, which directly contradicted the
    // live contract — corrected so this (currently un-wired) operator can't
    // reintroduce that divergence if it is ever hooked into a stage.
    torch::Tensor first_pooled;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        auto [seq, pooled] = encode_clip_g_chunk_op(clip_g, chunks[i], device, out_dtype);
        seq_pieces.push_back(std::move(seq));
        if (i == 0) first_pooled = std::move(pooled);
    }
    EncodedSideG out;
    out.sequence   = torch::cat(seq_pieces, /*dim=*/1);   // [1, 77*N, 1280]
    out.pooled     = first_pooled;                         // [1, 1280]
    out.num_chunks = static_cast<int>(chunks.size());
    return out;
}

// ---------------------------------------------------------------------------
// op_esrgan
// (op_concat_sdxl_conds and op_bicubic were removed here — both were declared,
//  defined, and never called by anything, orphaned by the stage-DAG rewrite.)
// ---------------------------------------------------------------------------
torch::Tensor op_esrgan(
    UpscalerSlot& slot,
    const torch::Tensor& img01,
    int tile_batch,
    std::size_t budget_bytes)
{
    const int img_h = static_cast<int>(img01.size(2));
    const int img_w = static_cast<int>(img01.size(3));
    auto& net = slot.net;
    const int up_tile_batch = std::max(1, tile_batch);
    const int auto_tile = pick_rrdbnet_tile_size(
        net->scale_, img_h, img_w, up_tile_batch,
        budget_bytes, /*tile_pad=*/10, net->num_feat_);
    RrdbnetTiledOptions opts;
    opts.tile_size     = auto_tile;
    opts.tile_pad      = 10;
    opts.tile_batch    = up_tile_batch;
    opts.channels_last = true;
    return rrdbnet_tiled_forward(net, img01, opts).clamp(0.0f, 1.0f);
}

// (op_bicubic REMOVED — declared and defined, never called by anything.)

}  // namespace foxburrow
