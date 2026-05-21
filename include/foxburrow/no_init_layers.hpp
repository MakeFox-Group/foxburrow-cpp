#pragma once

// foxburrow::nn::{Linear, Conv2d, LayerNorm, GroupNorm, Embedding}
//
// Drop-in replacements for libtorch's stock layers, with one critical
// difference: parameter random init is SKIPPED. Construction is essentially
// free (just registers torch::empty(...) tensors).
//
// Why not subclass torch::nn::LinearImpl etc.?
//   The stock impls' ctors call their OWN reset() with explicit class
//   qualification (e.g. `LinearImpl::reset()`), which defeats virtual dispatch
//   during construction — a subclass override never fires.
//
// Solution: inherit from Cloneable<Derived> directly. Cloneable's reset() is
// pure virtual but never called by the base ctor, so we have full control.
// Our ctor explicitly calls Derived::reset() which registers parameters as
// torch::empty(...) tensors WITHOUT calling kaiming_uniform_ / ones_ / etc.
//
// Memory: torch::empty on CPU uses lazy mmap for large allocations. Since we
// never touch the memory (no init fill), the OS never backs the pages with
// physical RAM. A "constructed-but-not-loaded" SDXL UNet costs ~0 RAM, not
// ~5 GB. After construction, ComponentManager swaps each param's storage to
// GPU via set_data(), then the safetensors loader writes real weights there.

#include "foxburrow/fp8_native.hpp"
#include "foxburrow/fp8_weight_gemm.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace foxburrow::nn {

// ---------- Linear ----------
//
// Forward picks one of two paths at run time based on `weight`'s dtype:
//
//   • BF16 / FP32 weight                → at::linear (cuBLAS bf16/fp32 GEMM)
//   • Float8_E4M3 weight + weight_scale → at::_scaled_mm via foxburrow::fp8
//
// `weight_scale` is registered as a buffer (not a parameter) so it
// participates in named_buffers() iteration during streamed weight
// load but does NOT touch named_parameters() — the eager safetensors
// loader writes weights via named_parameters(), and we don't want it
// trying to materialise a scale tensor as if it were a weight.
//
// The buffer is created with an UNDEFINED tensor (`{}`) so it stays
// invisible / no-op for the bf16 path. The streaming loader fills it
// when it sees a `<name>.weight_scale` entry in the safetensors file.
struct LinearImpl : torch::nn::Cloneable<LinearImpl> {
    LinearImpl(int64_t in_features, int64_t out_features, bool with_bias = true)
        : in_features_(in_features), out_features_(out_features), with_bias_(with_bias)
    {
        LinearImpl::reset();
    }

    void reset() override {
        weight = register_parameter(
            "weight", torch::empty({out_features_, in_features_}));
        if (with_bias_) {
            bias = register_parameter("bias", torch::empty({out_features_}));
        } else {
            bias = register_parameter("bias", {}, /*requires_grad=*/false);
        }
        // weight_fp8 and weight_scale are deliberately NOT registered
        // with the Module machinery. libtorch's Variable infrastructure
        // rejects set_data() that changes dtype to fp8 ("incompatible
        // tensor type"), so the streamed-fp8 weight cannot live inside
        // a registered Parameter/Buffer. The loader sets these via
        // dynamic_cast<LinearImpl*>(submodule) and reads them back
        // from forward(). named_parameters()/named_buffers() iteration
        // sees only the original bf16 weight slot, which keeps the
        // generic safetensors loader path unchanged.
    }

    // A single LoRA contribution (delta = scale * B @ A applied to the
    // weight, or equivalently at-output: scale * (x @ A.T) @ B.T).
    // Stored on the LinearImpl rather than baked into `weight` when the
    // module is in an fp8/MXFP8 mode, because the fp8 path bypasses
    // the bf16 `weight` Parameter — modifying it does nothing. The
    // at-output form is mathematically equivalent and adds only a tiny
    // low-rank matmul on top of the main fp8 GEMM.
    struct LoraRec {
        torch::Tensor A;            // (r, in)   fp16/bf16/fp32
        torch::Tensor B;            // (out_full or row_size, r)
        float scale = 1.0f;
        int row_offset = 0;         // 0 = full out; else slice along dim 0
        int row_size   = 0;         // 0 = full out; else this many rows
    };

    torch::Tensor forward(const torch::Tensor& input) {
        // Dispatch priority (highest perf-per-precision first):
        //   1. MXFP8 (E8M0 per-32-elem block scales) — Blackwell sm_120+
        //   2. FP8 native (per-tensor or scalar=1.0 scale) — sm_89+
        //   3. at::linear with bf16 — universal fallback
        torch::Tensor out;
        if (weight_fp8.defined() && weight_fp8.numel() > 0) {
            if (weight_scale_block.defined() && weight_scale_block.numel() > 0) {
                // MXFP8 path (Blackwell block-scaled tensor cores).
                out = foxburrow::fp8::mxfp8_scaled_linear(
                    input, weight_fp8, weight_scale_block, bias);
            } else if (weight_scale.defined() && weight_scale.numel() > 0) {
                // Plain fp8 (no per-block scale) → custom weight-only kernel.
                // Halves HBM weight bandwidth vs bf16 linear; cast happens in
                // smem just before tensor-core MMA. Kernel handles bf16 OR
                // fp16 activations natively (one template instantiation per
                // dtype, dispatched at the .cu wrapper).
                // weight_scale_host is the cached fp32 scale (host) — no
                // tensor.item() needed on the hot path.
                const float scale_val = weight_scale_host;
                auto input_c = input.contiguous();
                const auto run_dtype = input_c.scalar_type();
                // Bias is whatever dtype it was loaded as (typically matches
                // weight dtype before promotion). Match input dtype for the
                // kernel call — cheap O(N) cast.
                auto bias_run = (bias.defined() && bias.scalar_type() != run_dtype)
                    ? bias.to(run_dtype) : bias;
                auto in_flat = input_c.reshape({-1, in_features_});
                auto out_flat = at::empty(
                    {in_flat.size(0), out_features_},
                    in_flat.options());
                foxburrow::fp8_weight_gemm(in_flat, weight_fp8, bias_run,
                                           out_flat, scale_val);
                auto out_shape = input.sizes().vec();
                out_shape.back() = out_features_;
                out = out_flat.reshape(out_shape);
            } else {
                out = at::linear(input, weight, bias);
            }
        } else {
            out = at::linear(input, weight, bias);
        }

        // At-output LoRA: each record adds `scale * (x @ A.T) @ B.T` to
        // the relevant rows of `out`. Mathematically identical to the
        // weight-baking form but works through the fp8 path because
        // the main GEMM's output is the bf16 tensor we already have.
        // Only fires when the loader chose at-output mode (the bf16
        // path bakes LoRAs into `weight` and leaves this empty).
        if (!loras.empty()) {
            for (const auto& l : loras) {
                if (!l.A.defined() || !l.B.defined()) continue;
                // x: (..., in), A: (r, in), B: (row_size, r) (or full out, r)
                // delta = (x @ A.T) @ B.T ⇒ shape (..., row_size)
                auto delta = at::matmul(
                    at::matmul(input, l.A.transpose(0, 1)),
                    l.B.transpose(0, 1));
                if (l.scale != 1.0f) delta.mul_(l.scale);
                // Match dtype of `out` for the add (the LoRA file is
                // usually fp32 internally; out is bf16).
                if (delta.scalar_type() != out.scalar_type()) {
                    delta = delta.to(out.scalar_type());
                }
                if (l.row_size > 0) {
                    out.slice(-1, l.row_offset, l.row_offset + l.row_size)
                       .add_(delta);
                } else {
                    out.add_(delta);
                }
            }
        }
        return out;
    }

    torch::Tensor weight;
    torch::Tensor bias;
    // Unregistered fp8 storage. Loader sets these via direct module
    // pointer access; module iteration (named_parameters / named_buffers)
    // ignores them. Clear them out on unload to release GPU memory.
    torch::Tensor weight_fp8;
    torch::Tensor weight_scale;        // per-tensor fp32 scale (fp8-native path)
    torch::Tensor weight_scale_block;  // (N, K/32) E8M0 per-block scales (MXFP8)
    // Host-side cache of the per-tensor scale. Set alongside weight_scale
    // by the loader/promoter so forward() does NOT have to call
    // tensor.item<float>() per call (which forces a D→H cudaMemcpy and
    // a stream sync — at ~30k forwards per SDXL gen that's > 3 seconds
    // of wasted sync time).
    float weight_scale_host = 1.0f;
    // At-output LoRA records. Populated by the loader when fp8 path is
    // active (the bf16 weight-baking form doesn't reach the fp8 GEMM,
    // so we accumulate the delta on the output instead). Empty when
    // running pure bf16, in which case LoRAs are still baked into
    // `weight` as before.
    std::vector<LoraRec> loras;
    int64_t in_features_, out_features_;
    bool with_bias_;
};
TORCH_MODULE(Linear);

// ---------- Conv2d ----------
struct Conv2dImpl : torch::nn::Cloneable<Conv2dImpl> {
    Conv2dImpl(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
               int64_t stride = 1, int64_t padding = 0,
               int64_t dilation = 1, int64_t groups = 1,
               bool with_bias = true)
        : in_channels_(in_channels), out_channels_(out_channels),
          kernel_size_(kernel_size), stride_(stride), padding_(padding),
          dilation_(dilation), groups_(groups), with_bias_(with_bias)
    {
        Conv2dImpl::reset();
    }

    void reset() override {
        weight = register_parameter(
            "weight", torch::empty({out_channels_,
                                    in_channels_ / groups_,
                                    kernel_size_, kernel_size_}));
        if (with_bias_) {
            bias = register_parameter("bias", torch::empty({out_channels_}));
        } else {
            bias = register_parameter("bias", {}, /*requires_grad=*/false);
        }
    }

    torch::Tensor forward(const torch::Tensor& input) {
        return at::conv2d(input, weight, bias,
                          /*stride=*/{stride_, stride_},
                          /*padding=*/{padding_, padding_},
                          /*dilation=*/{dilation_, dilation_},
                          /*groups=*/groups_);
    }

    torch::Tensor weight;
    torch::Tensor bias;
    int64_t in_channels_, out_channels_, kernel_size_;
    int64_t stride_, padding_, dilation_, groups_;
    bool with_bias_;
};
TORCH_MODULE(Conv2d);

// ---------- LayerNorm ----------
struct LayerNormImpl : torch::nn::Cloneable<LayerNormImpl> {
    LayerNormImpl(std::vector<int64_t> normalized_shape,
                  double eps = 1e-5, bool affine = true)
        : normalized_shape_(std::move(normalized_shape)), eps_(eps), affine_(affine)
    {
        LayerNormImpl::reset();
    }

    LayerNormImpl(int64_t normalized_dim, double eps = 1e-5, bool affine = true)
        : LayerNormImpl(std::vector<int64_t>{normalized_dim}, eps, affine) {}

    void reset() override {
        if (affine_) {
            weight = register_parameter("weight", torch::empty(normalized_shape_));
            bias   = register_parameter("bias",   torch::empty(normalized_shape_));
        } else {
            weight = register_parameter("weight", {}, /*requires_grad=*/false);
            bias   = register_parameter("bias",   {}, /*requires_grad=*/false);
        }
    }

    torch::Tensor forward(const torch::Tensor& input) {
        return at::layer_norm(input, normalized_shape_, weight, bias, eps_,
                              /*cudnn_enable=*/true);
    }

    torch::Tensor weight;
    torch::Tensor bias;
    std::vector<int64_t> normalized_shape_;
    double eps_;
    bool affine_;
};
TORCH_MODULE(LayerNorm);

// ---------- GroupNorm ----------
struct GroupNormImpl : torch::nn::Cloneable<GroupNormImpl> {
    GroupNormImpl(int64_t num_groups, int64_t num_channels,
                  double eps = 1e-5, bool affine = true)
        : num_groups_(num_groups), num_channels_(num_channels),
          eps_(eps), affine_(affine)
    {
        GroupNormImpl::reset();
    }

    void reset() override {
        if (affine_) {
            weight = register_parameter("weight", torch::empty({num_channels_}));
            bias   = register_parameter("bias",   torch::empty({num_channels_}));
        } else {
            weight = register_parameter("weight", {}, /*requires_grad=*/false);
            bias   = register_parameter("bias",   {}, /*requires_grad=*/false);
        }
    }

    torch::Tensor forward(const torch::Tensor& input) {
        return at::group_norm(input, num_groups_, weight, bias, eps_,
                              /*cudnn_enabled=*/true);
    }

    torch::Tensor weight;
    torch::Tensor bias;
    int64_t num_groups_, num_channels_;
    double eps_;
    bool affine_;
};
TORCH_MODULE(GroupNorm);

// ---------- Embedding ----------
struct EmbeddingImpl : torch::nn::Cloneable<EmbeddingImpl> {
    EmbeddingImpl(int64_t num_embeddings, int64_t embedding_dim)
        : num_embeddings_(num_embeddings), embedding_dim_(embedding_dim)
    {
        EmbeddingImpl::reset();
    }

    void reset() override {
        weight = register_parameter(
            "weight", torch::empty({num_embeddings_, embedding_dim_}));
    }

    torch::Tensor forward(const torch::Tensor& input) {
        return at::embedding(weight, input,
                             /*padding_idx=*/-1,
                             /*scale_grad_by_freq=*/false,
                             /*sparse=*/false);
    }

    torch::Tensor weight;
    int64_t num_embeddings_, embedding_dim_;
};
TORCH_MODULE(Embedding);

}  // namespace foxburrow::nn
