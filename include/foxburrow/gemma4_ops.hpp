#pragma once

// The Gemma 4 per-token operations shared by the reference forward
// (gemma4_model.hpp) and the engine's batched step (gemma4_engine.hpp), so both
// compute every non-attention value the same way. Dtypes follow the reference
// implementation (LLM_DESIGN §2A): bf16 activations, fp32 norms and softmax.

#include "foxburrow/gemma4_model.hpp"

#include <torch/torch.h>

#include <optional>
#include <span>
#include <vector>

namespace foxburrow::gemma4 {
struct ExpertScratch;   // gemma4_gemv.hpp
}

namespace foxburrow::gemma4::ops {

// RMSNorm in fp32, the weight multiplied directly (not 1 + w); no weight for
// the weightless norms (v_norm, the router's norm, the vision projector's).
torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps);

// y = x W^T, an int4 W dequantised exactly first. With `fast`, a few-token x
// (decode) reads the int4 weights in registers instead (gemma4_gemv.hpp).
torch::Tensor linear(const torch::Tensor& x, const Linear& l, bool fast = false);

// x [T, heads, D] rotated by `positions` [T] (int64) with `inv_freq` [D/2],
// rotate_half pairing; fp32 arithmetic, result in x's dtype.
torch::Tensor rope(const torch::Tensor& x, const torch::Tensor& positions, const torch::Tensor& inv_freq);

// RoPE inverse frequencies: sliding layers rotate all 128 pairs; global
// layers ("proportional") only the first quarter, the rest have frequency 0.
torch::Tensor sliding_inv_freq(const TextConfig& c, torch::Device device);
torch::Tensor global_inv_freq(const TextConfig& c, torch::Device device);

// A stacked int4 projection set (Layer::qkv, gate_up) on few tokens: its
// parts, each [T, sizes[i]], from one GEMV launch per kGemvWideTokens rows.
// Nullopt where that path does not serve (no stack, off the card, T outside
// 1..kGemvChunkTokens): the caller then runs each projection.
std::optional<std::vector<torch::Tensor>> linear_parts(const torch::Tensor& x, const Linear& stacked,
                                                       const std::vector<std::int64_t>& sizes);

// Embedding rows x sqrt(hidden), the scale rounded to bf16 first.
torch::Tensor embed(const Weights& w, const torch::Tensor& ids);

// The dense MLP and the expert block of one layer, on the residual stream
// entering the feed-forward part; returns that part's output before the
// residual add and the layer scalar.
torch::Tensor feed_forward(const Weights& w, const Layer& layer, const torch::Tensor& residual, bool fast = false);

// Its two halves, for a caller that computes the norms around them itself:
// the dense MLP on m = rms_norm(residual, pre_ffw_norm), and the routed
// experts (router on the residual) on u = rms_norm(residual, pre_ffw_norm_2).
torch::Tensor dense_mlp(const Layer& layer, const torch::Tensor& m, bool fast = false);
// `routed`: the router's input already made from the residual
// (attention_tail's r), for the fast few-token router. `live` (int32 [1] on
// the card): a captured step's real tokens, the rest padding the few-token
// experts skip (int4_experts).
// (`scratch`: an engine lane's, ExpertScratch in gemma4_gemv.hpp; null: made per call)
torch::Tensor routed_experts(const Weights& w, const Layer& layer, const torch::Tensor& residual, const torch::Tensor& u,
                             bool fast = false, const torch::Tensor& routed = {}, const torch::Tensor& live = {},
                             const ExpertScratch* scratch = nullptr);

// Soft-capped fp32 logits for hidden states [T, hidden] after the final norm.
torch::Tensor logits(const Weights& w, const torch::Tensor& hidden);

}  // namespace foxburrow::gemma4::ops
