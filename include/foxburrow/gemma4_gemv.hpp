#pragma once

// W4A16 kernels for few-token steps (decode): weights read as packed int4 and
// dequantised in registers, never materialised, fp32 accumulation.
//
// These are the first, straightforward versions (one warp per output row,
// coalesced int32 weight loads, activations through the cache), each checked
// against the dequantise-then-matmul path. The tensor-core and persistent
// kernels of LLM_DESIGN §7 items 4 and 6 replace them.

#include <torch/torch.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace foxburrow::gemma4 {

// The most tokens one launch of the expert kernels serves.
inline constexpr std::int64_t kGemvMaxTokens = 16;
// The most tokens one launch of int4_gemv and int4_gemv_split serves (the
// tensor-core kernel's 8-token column groups, up to four): a decode step of
// up to 32 sequences reads each dense weight once.
inline constexpr std::int64_t kGemvWideTokens = 32;
// The most tokens served by these kernels at all, in slices of
// kGemvWideTokens (the experts' of kGemvMaxTokens); beyond it the
// dequantise-then-matmul path wins, the weights' re-reading per slice
// outgrowing one dequantised copy.
inline constexpr std::int64_t kGemvChunkTokens = 64;

// y [M, N] = x [M, K] W^T for an int4 W: packed int32 [N, K/8], scales bf16
// [N, K/32]. x bf16, M <= kGemvWideTokens; y bf16, or fp32 (the LM head's logits).
torch::Tensor int4_gemv(const torch::Tensor& x, const torch::Tensor& packed, const torch::Tensor& scales,
                        bool fp32_out = false);

// y [M, N] = x [M, K] W^T for a bf16 W [N, K] (the heretic o_proj matrices;
// linear() takes it for any bf16 Linear on the fast path) and up to
// kBf16GemvTokens tokens, one launch: fp32 sums rounded to bf16, a token's
// result the same at 1 to 4 tokens (exact products summed in a fixed
// order). linear() takes cuBLAS's GEMM past 4 tokens, or wherever
// bf16_gemv_fits refuses (any tensor not bf16 or not on x's card, W not
// contiguous, W or a contiguous x not 16-byte aligned, K not a multiple of
// 8, N or K past INT_MAX / 2), whose order differs: the last bits may.
// (Past 4 tokens cuBLAS is as fast: 2,816 x 4,096, one token 29.5 µs
// against 35.8, four 36.7 against 40.0, eight 43.4 against 40.0.)
inline constexpr std::int64_t kBf16GemvTokens = 4;
bool bf16_gemv_fits(const torch::Tensor& x, const torch::Tensor& w);
torch::Tensor bf16_gemv(const torch::Tensor& x, const torch::Tensor& w);

// The same over stacked weights in one launch, each part of the output rows
// written to its own contiguous bf16 [M, sizes[i]] (q, k and v of one input,
// say): row by row the arithmetic of int4_gemv. At most kGemvMaxParts parts,
// summing to N.
inline constexpr std::size_t kGemvMaxParts = 3;
std::vector<torch::Tensor> int4_gemv_split(const torch::Tensor& x, const torch::Tensor& packed,
                                           const torch::Tensor& scales, const std::vector<std::int64_t>& sizes);

// bf16 GELU-tanh(gate) * up in one launch, written as ATen's GELU kernel
// and the bf16 product of torch::gelu(gate, "tanh") * up. Identical bits
// depend also on how each was compiled (FMA contraction), so they are
// checked, by gemma4_engine_check, not assumed.
torch::Tensor gelu_tanh_mul(const torch::Tensor& gate, const torch::Tensor& up);

// The expert stacks' layout, which every expert kernel reads (the loader
// puts the stacks in it: to_expert_layout). Each block of kExpertTileRows
// rows of a stack (rows counted over the stack: expert e's row n is e * N +
// n, N a multiple of 16) holds its columns in units of 256 (kExpertUnitWords
// packed words, kExpertUnitScales scales; the last unit narrower when K is
// not a multiple of 256), a unit's 16 rows one after another. A tensor-core
// stage of 16 rows by one unit is then one contiguous 2 KB read; rows whole,
// a stage was 16 pieces of 128 bytes 1,408 apart, and DRAM delivered 11%
// more than was asked for (gemma4_gemv_bench, the gate/up of 32 tokens: 274
// → 247 MB, 306 → 275 µs). Only places within a block move: a row's words
// keep their order, and a word's scale is still the one at a quarter of its
// place, so dequantize_int4 of a stack gives its weights in the same layout.
inline constexpr std::int64_t kExpertTileRows = 16;
inline constexpr std::int64_t kExpertUnitWords = 32;
inline constexpr std::int64_t kExpertUnitScales = 8;
// Row-major [..., N, W] int32 packed words or bf16 scales to the layout, and
// back (torch ops, any device): N a multiple of kExpertTileRows.
torch::Tensor to_expert_layout(const torch::Tensor& rows);
torch::Tensor from_expert_layout(const torch::Tensor& stack);

// The routed experts of one layer for few tokens, without leaving the card:
// for every (token, slot) pair, gate/up from the expert's stacked int4
// weights, GELU-tanh(gate) * up, down, scaled by the routing weight; the
// slots of a token summed in fp32.
//   x       bf16 [M, hidden]       (after pre_feedforward_layernorm_2)
//   experts int64 [M, top_k]       weights fp32 [M, top_k]
//   gate_up packed int32 [E, 2I, hidden/8], scales bf16 [E, 2I, hidden/32]
//   down    packed int32 [E, hidden, I/8],  scales bf16 [E, hidden, I/32]
// the stacks in the expert layout, hidden and I multiples of 64. Returns bf16
// [M, hidden]. Two launches (gate/up rows with their GeGLU; down rows with
// the slots' weighted sum); top_k <= 8. `live` (int32 [1] on the card, read
// there, or undefined): the tokens from `first` + live on are a captured
// step's padding, their work skipped and their rows zero. A pair whose id
// lies outside [0, E) (a top-k never makes one) is no expert's: its slot
// adds zero, here, in int4_experts_tc, in int4_experts_per_pair and in
// routed_experts's reference path alike (int4_experts_grouped takes ids in
// range only).
torch::Tensor int4_experts(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                           const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                           const torch::Tensor& down_packed, const torch::Tensor& down_scales,
                           const torch::Tensor& live = {}, std::int64_t first = 0);
// The same by expert on the tensor cores: the pairs listed by expert on the
// card, then a block a (routed expert, rows) and a warp a tile of 16 rows
// (gate/up: 16 intermediate indices' gate and up rows, GeGLU in its
// epilogue; down: 64 rows) against its pairs' inputs 8 at a time (mma.sync
// m16n8k16 on the int4 weights unpacked to bf16, fp32 sums, tc_gemv's
// arithmetic), so each routed expert's weights are read once a step, not
// once a pair; the slots' sum in down's last blocks. Three launches; at most
// kExpertsTcTokens tokens of 8 slots, 256 experts. A pair's result depends
// on its row, its input and K only, never on the batch or its place in it
// (gemma4_engine_check); not int4_experts's bits (another order of sums: the
// check bounds the difference). A pair whose id lies outside [0, E) is left
// out of the lists, its slot adding zero, as in int4_experts.
// Alone (gemma4_gemv_bench, "experts routed", a layer's experts routed at
// random, µs): 1 token 42.5, 2 74.8, 4 130, 8 226, 16 347, 32 474 (788 GB/s
// of the distinct experts' bytes), 64 564; the pair kernels in the expert
// layout 46.2, 78.8, 153, 303, 603, 1,229, 2,471, and in rows 43.4, 73.1,
// 131, 244, 485, 1,001, 1,995. It replaced CUDA-core kernels by expert (bit
// for bit the pair kernels', as busy computing as reading: 16 tokens 455, 32
// 709, 64 1,150 µs). In the engine's step, beside the dense MLP on the other
// stream, the pair kernels still win at one token (gemma4_engine_bench, 2K
// context, tok/s in total, pair kernels / tensor cores: 1 stream 223.3 /
// 215, 2 326 / 329, 4 443 / 502, 8 537 / 758): decode steps take it from
// kExpertsTcFrom tokens to kExpertsTcTokens.
inline constexpr std::int64_t kExpertsTcFrom = 2;
inline constexpr std::int64_t kExpertsTcTokens = 64;
torch::Tensor int4_experts_tc(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                              const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                              const torch::Tensor& down_packed, const torch::Tensor& down_scales,
                              const torch::Tensor& live = {}, std::int64_t first = 0);
// The same in four launches, a kernel a step: the reference that
// gemma4_engine_check compares int4_experts with, bit for bit.
torch::Tensor int4_experts_per_pair(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                                    const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                                    const torch::Tensor& down_packed, const torch::Tensor& down_scales);

// The same for a prompt chunk (§7 item 6, prompt read): the pairs sorted by
// expert on the card, one grouped tensor-core GEMM for gate/up with GeGLU in
// its epilogue, one for down scaled by the routing weight; a few launches a
// layer and nothing back to the host. Any M; same contract and arithmetic
// (fp32 accumulation, gate/up rounded to bf16 before GeGLU) as int4_experts.
//
// `scratch` (an engine lane's, expert_scratch): its pairs' tensors are views
// of it, so no step asks the card for buffers of its own size (sizes every
// step changed fragmented the allocator's cache: 190-245 MiB refused with the
// bytes free on the LLM VM). Null for a caller with no lane (the reference
// forward, the benches): made per call.
struct ExpertScratch {
    torch::Tensor xs;      // bf16 [pairs, hidden]: the inputs in expert order
    torch::Tensor h;       // bf16 [pairs, intermediate]: gate/up after GeGLU
    torch::Tensor parts;   // fp32 [pairs, hidden]: down, scaled by the routing weight
};
ExpertScratch expert_scratch(std::int64_t max_pairs, std::int64_t hidden, std::int64_t intermediate,
                             const torch::Device& device);
torch::Tensor int4_experts_grouped(const torch::Tensor& x, const torch::Tensor& experts, const torch::Tensor& weights,
                                   const torch::Tensor& gate_up_packed, const torch::Tensor& gate_up_scales,
                                   const torch::Tensor& down_packed, const torch::Tensor& down_scales,
                                   const ExpertScratch* scratch = nullptr);
// Whether experts of these widths fit int4_experts_grouped's tiles.
bool int4_experts_grouped_fits(std::int64_t hidden, std::int64_t intermediate);

// The router for few tokens in two launches: rms_norm(x) * router_scale *
// 1/sqrt(hidden) (bf16 at each step, as the op chain), the bf16 projection
// to [T, experts] logits (fp32 sums rounded to bf16), then per token the
// top_k by fp32 softmax (descending, ties to the lower expert), renormalised
// and times each chosen expert's scale. Returns {experts int64 [T, top_k],
// weights fp32 [T, top_k]}.
std::pair<torch::Tensor, torch::Tensor> router_few(const torch::Tensor& x, const torch::Tensor& router_scale,
                                                   const torch::Tensor& proj, const torch::Tensor& expert_scale,
                                                   int top_k, double eps);
// The same from the router's input already made (attention_tail's r): the
// projection and the top-k alone, bit for bit router_few's.
std::pair<torch::Tensor, torch::Tensor> router_routed(const torch::Tensor& routed, const torch::Tensor& proj,
                                                      const torch::Tensor& expert_scale, int top_k);
// Whether router_few serves this shape.
bool router_few_fits(std::int64_t experts, std::int64_t top_k, std::int64_t hidden);

// The bf16 weights of packed int32 [..., in/8] with scales bf16 [..., in/32],
// in one launch: bit for bit what dequantize_int4's op chain gives.
torch::Tensor dequantize_int4_cuda(const torch::Tensor& packed, const torch::Tensor& scales);

}  // namespace foxburrow::gemma4
