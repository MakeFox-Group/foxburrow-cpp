#pragma once

// Layer-boundary fusions for the engine's step (LLM_DESIGN §7 item 9): each
// replaces a run of norms and residual adds with one launch, bit for bit the
// op chain it replaces (every bf16 rounding of the chain kept; each norm's
// sum in the fused norm kernels' order). One block a row.

#include <torch/torch.h>

namespace foxburrow::gemma4 {

// Whether the fused tails take rows like x: bf16 [T, hidden] on the card,
// hidden 257..4096 (the fused norm kernels' wide form, whose sums they copy).
bool fused_tails_fit(const torch::Tensor& x);

// After attention: x + rms_norm(o, post_attention_norm), and that residual's
// two feed-forward input norms (pre_feedforward_layernorm and _2). Given the
// layer's router_scale, also the router's input r (rms_norm(x) *
// router_scale / sqrt(hidden), each step rounded to bf16 as router_few's
// kernel does), from the same norm: router_routed takes it.
struct AttentionTail {
    torch::Tensor x, m, u, r;
};
AttentionTail attention_tail(const torch::Tensor& x, const torch::Tensor& o, const torch::Tensor& post_attention_norm,
                             const torch::Tensor& pre_ffw_norm, const torch::Tensor& pre_ffw_norm_2, double eps,
                             const torch::Tensor& router_scale = {});

// After the feed-forward part: (x + rms_norm(rms_norm(dense, n1) +
// rms_norm(experts, n2), n3)) * layer_scalar, and, given the next layer's
// input norm, that norm of the result (h; undefined without one).
struct FeedForwardTail {
    torch::Tensor x, h;
};
FeedForwardTail feed_forward_tail(const torch::Tensor& x, const torch::Tensor& dense, const torch::Tensor& experts,
                                  const torch::Tensor& post_ffw_norm_1, const torch::Tensor& post_ffw_norm_2,
                                  const torch::Tensor& post_ffw_norm, float layer_scalar,
                                  const torch::Tensor& next_input_norm, double eps);

}  // namespace foxburrow::gemma4
