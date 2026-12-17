#pragma once

// Paged attention for the Gemma 4 engine (LLM_DESIGN §5.2, §7 items 1-2):
// the KV pool layout, the cache write, and attention over a step's tokens.
//
// Pool. One tensor [pages, 5 slots, kRegion] of bf16, fp8 e4m3fn or fp8 e5m2
// ([llm] kv_dtype: an fp8 value is the step's bf16 rounded once as it is
// written, saturating past the largest finite value, a NaN kept a NaN; read
// back exactly), a page holding one group's five layers
// (gemma4_kv.hpp):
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
// The kernels are tensor-core flash attention (bf16 mma.sync, fp32 online
// softmax): a block reads each KV tile once for every query row of its KV
// head, and a decode token's key range is split over several blocks whose
// parts are merged after. The simple first kernels, one block per (token,
// query head) in fp32, remain as the reference they are checked against.

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace foxburrow::gemma4 {

inline constexpr std::int64_t kRegion = 65536;   // elements per layer slot of a page

// Query tokens per tile in a prompt step: 4 × 8 query heads of a global KV
// head, or 32 × 2 of a sliding one, make the tile's 32 or 64 rows.
inline constexpr int kGlobalTileTokens = 4;
inline constexpr int kSlidingTileTokens = 32;

struct AttentionStep {
    torch::Tensor positions;     // int32 [T]
    torch::Tensor rows;          // int32 [T]: batch row of each token
    torch::Tensor visible_end;   // int32 [T]: last key position a sliding layer lets it see
    torch::Tensor page_tables;   // int32 [6 groups, rows, max pages], -1 where absent
    // Query tiles, int32 [n, 2] (first token, count), each of one sequence's
    // consecutive tokens (attention_tiles). Undefined: every token is its own
    // tile, as in a decode step.
    torch::Tensor global_tiles, sliding_tiles;
    // Rows reading prompt tokens whose global keys 0 .. count - 1 a global
    // layer forms once into a scratch at `first` (count past the row's last
    // token in the step), each row once, at most `prompt_keys_max` keys in
    // all (the context's: one prompt at its end; rows past that form their
    // own, as every other row's tiles do). Empty: every tile forms its own.
    // Set only by attach_prompt_keys, with `key_rows` (int32 [2, rows]: each
    // row's first key, -1 for none, and its count) uploaded on the stream
    // current then (the one the step runs on) and `key_rows_of`, the list's
    // fingerprint the step checks.
    struct PromptKeys {
        int row;
        std::int64_t first, count;
    };
    std::vector<PromptKeys> prompt_keys;
    std::int64_t prompt_keys_max = 0;
    // Where they are formed: the lane's scratch (prompt_key_scratch), made
    // once at its largest, so no step asks the card for a buffer of its own
    // size (a size every prompt changed fragmented the allocator's cache:
    // 128 MiB refused with the bytes free, 346 times on the LLM VM).
    torch::Tensor prompt_key_scratch;
    torch::Tensor key_rows;
    std::uint64_t key_rows_of = 0;
};

// A global key formed ahead: 2 KV heads of 512, bf16 (the scratch is a
// step's working set: context x this).
inline constexpr std::int64_t kPromptKeyBytes = 2 * 512 * 2;

// Sets step.prompt_keys (sorted by the work forming ahead saves) within the
// keys `scratch` holds (prompt_key_scratch), and step.key_rows for them on
// `device`. `candidates`: (row,
// keys, query tokens), a row once.
void attach_prompt_keys(AttentionStep& step, std::vector<std::array<std::int64_t, 3>> candidates,
                        const torch::Tensor& scratch, std::int64_t rows, const torch::Device& device);

// A lane's scratch for the keys its prompt steps form ahead: `max_keys` keys
// (attach_prompt_keys forms no more), bf16 on `device`, made on the stream
// current then (the lane's).
torch::Tensor prompt_key_scratch(std::int64_t max_keys, const torch::Device& device);

// Each run (first token, count) of one sequence's consecutive tokens cut into
// tiles of at most `per_tile` tokens, flattened as (first, count) pairs.
std::vector<std::int32_t> attention_tiles(const std::vector<std::pair<std::int32_t, std::int32_t>>& runs, int per_tile);

// The tensor-core kernels need sm_80 and 99 KB of shared memory per block;
// elsewhere the reference kernels run.
bool attention_tensor_cores_supported(const torch::Device& device);

// Write a sliding layer's keys (after norm and RoPE) and values for the step.
void kv_write_sliding(torch::Tensor& pool, int group, int slot, const torch::Tensor& k, const torch::Tensor& v,
                      const AttentionStep& step);
// Write a global layer's n = t / rms(t) for the step.
void kv_write_global(torch::Tensor& pool, int slot, const torch::Tensor& n, const AttentionStep& step);

// A layer's attention prologue in one launch, from the q/k(/v) projections
// (contiguous bf16 [T, heads * D]): returns q (normed with q_norm, rotated)
// and writes the step's keys and values into the pool, bit for bit what
// norm_rope, rms_norm and kv_write_sliding / kv_write_global do.
//   sliding: k normed with k_norm and rotated, v normed (no weight);
//   global:  n = t / rms(t) per head.
torch::Tensor sliding_prologue(const torch::Tensor& qp, const torch::Tensor& kp, const torch::Tensor& vp,
                               const torch::Tensor& q_norm, const torch::Tensor& k_norm, const torch::Tensor& positions64,
                               const torch::Tensor& inv_freq, double eps, torch::Tensor& pool, int group, int slot,
                               const AttentionStep& step);
torch::Tensor global_prologue(const torch::Tensor& qp, const torch::Tensor& kp, const torch::Tensor& q_norm,
                              const torch::Tensor& positions64, const torch::Tensor& inv_freq, double eps,
                              torch::Tensor& pool, int slot, const AttentionStep& step);

// q [T, 16, 256] after its norm and RoPE. Keys from (position - window, visible_end].
torch::Tensor attention_sliding(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot,
                                const AttentionStep& step, int window);
// q [T, 16, 512] after its norm and RoPE. Keys [0, position], each formed from
// n as RoPE(n * k_norm) with `inv_freq` [256] (zero where a pair does not rotate).
torch::Tensor attention_global(const torch::Tensor& q, const torch::Tensor& pool, int slot,
                               const torch::Tensor& k_norm, const torch::Tensor& inv_freq,
                               const AttentionStep& step);

// RoPE(rms_norm(x, weight)) per head in one launch: x bf16 [T, heads, D]
// (D 256 or 512), weight bf16 [D] or undefined, positions int64 [T],
// inv_freq fp32 [D/2]. Bit for bit ops::rope(ops::rms_norm(...)).
torch::Tensor norm_rope(const torch::Tensor& x, const torch::Tensor& weight, const torch::Tensor& positions,
                        const torch::Tensor& inv_freq, double eps);

// The reference kernels, for checks: the same contracts (tiles ignored).
torch::Tensor attention_sliding_reference(const torch::Tensor& q, const torch::Tensor& pool, int group, int slot,
                                          const AttentionStep& step, int window);
torch::Tensor attention_global_reference(const torch::Tensor& q, const torch::Tensor& pool, int slot,
                                         const torch::Tensor& k_norm, const torch::Tensor& inv_freq,
                                         const AttentionStep& step);

// Pool elements (any shape, contiguous, on the card) as bf16, widened as the
// kernels read them: the checks' test of the fp8 decode.
torch::Tensor kv_widen(const torch::Tensor& elements);

}  // namespace foxburrow::gemma4
