#pragma once

// NF4 4-bit double-quantized weight loader and runtime dequant, matching
// the bitsandbytes on-disk format (bnb_4bit_quant_type="nf4",
// bnb_4bit_use_double_quant=true, bnb_4bit_quant_storage=bfloat16).
//
// Per-weight on-disk layout (under a single weight key prefix `K`):
//
//   K              — packed nf4 nibbles, dtype bf16, shape [in*out/4]
//                    (two nf4 codes per byte; high nibble first per byte).
//   K.absmax       — uint8 quantized scales, shape [n_codes / blocksize_outer]
//   K.nested_absmax — fp32 super-block scales, shape
//                    [n_codes / blocksize_outer / blocksize_nested]
//   K.quant_map    — fp32 NF4 codebook, shape [16]
//   K.nested_quant_map — fp32 codebook for the absmax dequant, shape [256]
//   K.quant_state.bitsandbytes__nf4 — uint8 tensor of JSON bytes:
//                    metadata blob {blocksize, nested_blocksize, offset,
//                    shape, dtype, ...} — sufficient to reconstruct the
//                    weight shape and the absmax-centering offset.
//
// Dequant formula (per-element, all CUDA-side via libtorch ops):
//
//   code      = packed_nibble                      (uint8 in [0..15])
//   absmax_q  = absmax_u8 [code_idx / blocksize_outer]
//   nested_i  = code_idx / (blocksize_outer * blocksize_nested)
//   absmax_f  = nested_quant_map[absmax_q] * nested_absmax[nested_i] + offset
//   weight_bf16 = nf4_codebook[code] * absmax_f
//
// Defaults (matching bitsandbytes): blocksize_outer=64, blocksize_nested=256.

#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <string>
#include <vector>

namespace foxburrow {

// Metadata for a single NF4-quantized tensor — derived from on-disk shape
// info + the bnb JSON state blob. Default values match bnb's defaults so a
// missing metadata blob still produces a sane state if the caller's other
// hints (target_shape, etc.) are sufficient.
struct NF4QuantState {
    std::vector<int64_t> shape;        // dequantized [out, in] target
    int   blocksize_outer  = 64;       // nf4 codes per absmax block
    int   blocksize_nested = 256;      // absmax values per nested block
    double offset          = 0.0;      // additive offset applied to dequant'd absmax
};

// Parse the `K.quant_state.bitsandbytes__nf4` blob (UInt8 tensor of JSON
// bytes). Pulls out the offset, blocksizes, and target weight shape.
// Throws std::runtime_error on malformed JSON.
NF4QuantState parse_nf4_quant_state(const torch::Tensor& blob_u8);

// Single-tensor dequant: NF4 packed bytes + double-quant scales → bf16
// weight of `state.shape`. All work runs on the device of the inputs
// (which must agree). Allocates a transient bf16 output tensor — the
// caller drops it after the immediately-following matmul to free VRAM.
torch::Tensor dequant_nf4(
    const torch::Tensor& packed,             // bf16 view of NF4 bytes (or uint8)
    const torch::Tensor& absmax_u8,          // uint8 [n_blocks]
    const torch::Tensor& nested_absmax,      // fp32 [n_super_blocks]
    const torch::Tensor& quant_map,          // fp32 [16] — NF4 codebook
    const torch::Tensor& nested_quant_map,   // fp32 [256] — absmax codebook
    const NF4QuantState& state);

// One output allocation, no intermediate device storage.
torch::Tensor dequant_nf4_cuda(
    const torch::Tensor& packed, const torch::Tensor& absmax_u8,
    const torch::Tensor& nested_absmax, const torch::Tensor& quant_map,
    const torch::Tensor& nested_quant_map, const NF4QuantState& state);

// Fused NF4 dequant + GEMV (CUDA-only). Computes y = x @ dequant(W).T + bias
// without materializing the bf16 weight. Hot path for autoregressive decode
// (M=1). Caller must check `nf4_gemv_eligible(x, K)` first.
//
// x:    [..., K] bf16 cuda, M = prod(prefix dims), M ≤ 4
// N, K: out_features, in_features of the dequantized weight
// bias: optional bf16 [N]
// Returns y with shape (...prefix, N).
torch::Tensor nf4_gemv_cuda(
    const torch::Tensor& x,
    const torch::Tensor& packed,
    const torch::Tensor& absmax_u8,
    const torch::Tensor& nested_absmax,
    const torch::Tensor& quant_map,
    const torch::Tensor& nested_quant_map,
    float offset,
    const torch::Tensor& bias,
    int64_t N,
    int64_t K);

// Returns true when nf4_gemv_cuda can serve this (x, K). False → caller
// should fall back to dequant_nf4 + at::linear.
bool nf4_gemv_eligible(const torch::Tensor& x, int64_t K);

// torch::nn module representing a single NF4-quantized linear layer.
//
// Two modes:
//
//   cache_dequant = FALSE (DEFAULT, memory-aware):
//     packed + scale buffers are kept resident; forward() dequantizes on
//     the fly into a transient bf16 weight and matmuls. Lower VRAM use,
//     higher per-call cost (decode dominated by ~15 kernel launches per
//     weight). Acceptable for first-token / few-shot use; slow for long
//     autoregressive sequences.
//
//   cache_dequant = TRUE (memory-rich):
//     load_from() dequantizes once into a bf16 weight tensor and drops the
//     packed+scale buffers. forward() is a plain bf16 matmul. Costs 4× VRAM
//     vs packed but matches stock nn::Linear speed.
//
// JoyCaption-NF4 fully dequantized is ~13 GB (LLM MLPs alone dominate),
// which exceeds 12 GB on the 4070 SUPER. The perf-optimal next step is a
// fused dequant+matmul CUDA kernel (avoids the transient bf16 weight and
// collapses kernel launches) — tracked as a follow-up optimization.
class LinearNF4Impl : public torch::nn::Module {
public:
    // The state holds the target [out, in] shape; bias_dim is the size of
    // an optional bias. Pass bias_dim=0 for no bias.
    LinearNF4Impl(NF4QuantState state, int64_t bias_dim, bool cache_dequant = false);

    // Load all NF4 buffers + bias for one key prefix (e.g.
    // "language_model.model.layers.0.self_attn.q_proj.weight") from a
    // safetensors file onto `device`. Looks up the key + its sibling
    // .absmax/.nested_absmax/.quant_map/.nested_quant_map keys, and the
    // bias key formed by stripping ".weight" and appending ".bias".
    //
    // When cache_dequant is true, this dequantizes once and drops the
    // packed/scale tensors so steady-state memory is the bf16 weight only.
    void load_from(SafetensorsFile& f, const std::string& weight_key,
                   torch::Device device);

    // x: [..., in_features] bf16. Returns [..., out_features] bf16.
    torch::Tensor forward(const torch::Tensor& x);

    int64_t in_features() const  { return state_.shape.size() == 2 ? state_.shape[1] : 0; }
    int64_t out_features() const { return state_.shape.size() == 2 ? state_.shape[0] : 0; }

private:
    bool cache_dequant_;

    // Cached bf16 weight (cache_dequant=true). Undefined otherwise.
    torch::Tensor weight_;

    // On-the-fly buffers (cache_dequant=false). Undefined when cached.
    torch::Tensor packed_;
    torch::Tensor absmax_;
    torch::Tensor nested_absmax_;
    torch::Tensor quant_map_;
    torch::Tensor nested_quant_map_;

    torch::Tensor bias_;            // may be undefined
    NF4QuantState state_;
};
TORCH_MODULE(LinearNF4);

}  // namespace foxburrow
