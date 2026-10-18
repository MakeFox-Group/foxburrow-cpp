#pragma once

// The top-k draw of the batched sampler (LLM_DESIGN §5.5, §7 item 8): each
// row's top-k of its scaled logits and the top-p pick among them in two
// launches, where torch::topk and the pick's chain of small kernels took
// about seventeen between one decode step and the next.
//
// First launch: every 8,192-token slice of a row keeps its k largest
// (a radix select, ties to the lower token), sorted. Second: a row's slices'
// candidates merged to its k largest the same way, sorted, and the pick made
// as emit() makes a draft row's on the host, in double.

#include <torch/torch.h>

#include <cstdint>

namespace foxburrow::gemma4 {

// The largest k the kernels take (a row's candidates sorted in one block of
// 256 threads); a draw past it takes the general path.
inline constexpr std::int64_t kTopkMaxK = 256;

struct TopkDraw {
    torch::Tensor values;    // fp32 [S, kmax]: the scaled logits, largest first (equal ones, -0 and +0 alike: the lower token first; a zero as +0); past the row's k, -inf
    torch::Tensor indices;   // int64 [S, kmax]: their tokens (past the row's k, 0)
    torch::Tensor tokens;    // int64 [S]: the pick's token
    torch::Tensor picks;     // int64 [S]: the pick's place among the row's candidates
};

// Whether the kernels take rows of `vocab` logits with k up to `kmax`.
bool topk_sample_fits(std::int64_t vocab, std::int64_t kmax);

// For each row of `logits` (fp32 [S, V], contiguous, on the card): its
// values times inverse_temperature[row] (fp32 [S]), as an fp32 product; the
// k[row] largest (int64 [S], 1 to kmax, kmax <= kTopkMaxK); then the pick,
// in double: the candidates' softmax (a -inf one has none), the shortest
// prefix whose sum reaches top_p[row] (double [S]), u[row] (double [S], in
// [0, 1)) times that sum, and the first candidate with any probability where
// the running sum passes it, else the last such in the prefix. Nothing is
// waited on.
TopkDraw topk_sample(const torch::Tensor& logits, const torch::Tensor& inverse_temperature, const torch::Tensor& k,
                     const torch::Tensor& top_p, const torch::Tensor& u, std::int64_t kmax);

}  // namespace foxburrow::gemma4
