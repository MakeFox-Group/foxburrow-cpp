#pragma once

// Z-Image stage builder — fine-grained per-operator DAG.
//
// Each leaf operator gets its own Stage. The stage scheduler places each
// one independently based on per-card gates (allow_ops/allow_models),
// fit-check, and the cost-based placement scorer (residency locality
// for the needed component, queue wait, eviction cost). Inter-stage
// data flows through the StageBus as torch::Tensor publications;
// scalars (seed, steps, dimensions) live in the shared per-job ctx
// captured by each stage's run closure.
//
// DAG shape (txt2img):
//   text_encode → dit_sample → vae_decode → finalize
//
// Stage outputs (slot index → published tensor):
//   text_encode:
//     0  text_hidden       [1, T, 2560]   inference_dtype  (penultimate)
//   dit_sample:
//     0  x_final           [1, 16, H/8, W/8]   fp32
//   vae_decode:
//     0  image_uint8       [H, W, 3]   uint8 on CPU
//   finalize:
//     0  image_uint8       [H, W, 3]   uint8 on CPU  (pass-through)
//
// img2img and hires are NOT YET WIRED — falls back to monolithic
// ZImagePipeline::generate() via dispatcher's submit_generate_via_stages
// returning false. That keeps existing behavior intact until img2img/
// hires get explicit stage decompositions.

#include "foxburrow/pipeline.hpp"
#include "foxburrow/stage.hpp"

#include <memory>
#include <string>

namespace foxburrow {

class Dispatcher;

// Per-job context shared across every stage of a single Z-Image request.
// Captured by-shared_ptr in each stage's `run` closure so all stages see
// a consistent snapshot of resolved parameters (seed, steps, bundle, ...).
//
// Unlike SDXLOpJobCtx this struct has no regional-prompting state —
// Z-Image's text encoder runs over the FULL prompt as a single chat-
// templated input; ADDCOL / ADDROW / ADDBASE keywords are an SDXL-side
// feature and don't affect Z-Image generation.
struct ZImageOpJobCtx {
    GenerateRequest req;
    std::string     job_id;
    Dispatcher*     dispatcher = nullptr;
    // Pre-resolved seed (the request's seed if >= 0, else a fresh one).
    int64_t         seed = 0;
};

// Build the per-op DAG for a Z-Image Generate request. Heap-allocated
// ctx is shared across every stage's run closure.
StageGraph build_zimage_op_stage_graph(std::shared_ptr<ZImageOpJobCtx> ctx);

// Per-component byte predictions for the stage scheduler's fit check.
// Numbers are in BYTES at the pipeline's inference_dtype, sized to the
// streaming working set (NOT the full file size — Z-Image streams its
// big components per-layer, so resident-time peak is dominated by the
// activations + one block of weights, not the entire model).
std::size_t predict_zimage_text_encode_bytes(Dispatcher* disp,
                                             c10::ScalarType inference_dtype);
std::size_t predict_zimage_dit_sample_bytes(Dispatcher* disp,
                                            int height, int width,
                                            c10::ScalarType inference_dtype);
std::size_t predict_zimage_vae_decode_bytes(Dispatcher* disp,
                                            int height, int width,
                                            int tile_size);

}  // namespace foxburrow
