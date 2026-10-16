#pragma once

// Paged attention for the Gemma 4 engine (LLM_DESIGN §5.2, §7 items 1-2):
// the KV pool layout, the cache write, and attention over a step's tokens.
//
// Pool. One tensor [pages, 5 slots, kRegion] (bf16 for now; fp8 is a later,
// quality-gated option), a page holding one group's five layers (gemma4_kv.hpp):
//   sliding slot: K [8 heads][16 tokens][256], then V with the same shape;
//   global slot:  n [2 heads][64 tokens][512], where n = t / rms(t) and the
//                 key is formed on load as RoPE(n * k_norm) -- K and V of a
//                 global layer come from the same projection (§2A).
// Both are 65,536 elements, so all pages are the same size.
//
// A step. Its T query tokens may belong to several sequences (decodes and
// prompt chunks together). Per token: its position, its batch row, and the
// last key position it may see in a sliding layer (itself, or the end of the
// image it belongs to: sliding layers attend both ways inside an image, §2A).
// Per row and group: the page table from the KV manager.
//
// These kernels are the simple, correct first versions: one block per
// (token, query head), fp32 online softmax. The tensor-core versions replace
// them (§7) and are checked against them.

#include <torch/torch.h>

#include <cstdint>

namespace foxburrow::gemma4 {

inline constexpr std::int64_t kRegion = 65536;   // elements per layer slot of a page

struct AttentionStep {
    torch::Tensor positions;     // int32 [T]
    torch::Tensor rows;          // int32 [T]: batch row of each token
    torch::Tensor visible_end;   // int32 [T]: last key position a sliding layer lets it see
    torch::Tensor page_tables;   // int32 [6 groups, rows, max pages], -1 where absent
};

// Write a sliding layer's keys (after norm and RoPE) and values for the step.
void kv_write_sliding(torch::Tensor& pool, int group, int slot, const torch::Tensor& k, const torch::Tensor& v,
                      const AttentionStep& step);
// Write a global layer's n = t / rms(t) for the step.
void kv_write_global(torch::Tensor& pool, int slot, const torch::Tensor& n, const AttentionStep& step);

// q [T, 16, 256] after its norm and RoPE. Keys from (position - window, visible_end].
torch::Tensor attention_sliding(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot,
                                const AttentionStep& step, int window);
// q [T, 16, 512] after its norm and RoPE. Keys [0, position], each formed from
// n as RoPE(n * k_norm) with `inv_freq` [256] (zero where a pair does not rotate).
torch::Tensor attention_global(const torch::Tensor& q, const torch::Tensor& pool, int slot,
                               const torch::Tensor& k_norm, const torch::Tensor& inv_freq,
                               const AttentionStep& step);

}  // namespace foxburrow::gemma4
