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
#include "foxburrow/nvfp4_native.hpp"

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
    // module is in fp8 mode, because the fp8 path bypasses the bf16
    // `weight` Parameter — modifying it does nothing. The at-output
    // form is mathematically equivalent and adds only a tiny low-rank
    // matmul on top of the main GEMM.
    struct LoraRec {
        // Low-rank form (plain "lora"): delta = scale * (x @ A.T) @ B.T.
        torch::Tensor A;            // (r, in)   fp16/bf16/fp32
        torch::Tensor B;            // (out_full or row_size, r)
        // Full weight-delta form (loha / lokr / full|diff / glora): delta =
        // scale * (x @ D.T), D shape (out_full or row_size, in). Mutually
        // exclusive with A/B on a given record.
        torch::Tensor D;            // (out|row_size, in)
        // Additive bias delta (diff_b): out += scale * bias_delta. May be set
        // on a record with or without A/B/D.
        torch::Tensor bias_delta;   // (out_full or row_size)
        float scale = 1.0f;
        int row_offset = 0;         // 0 = full out; else slice along dim 0
        int row_size   = 0;         // 0 = full out; else this many rows
    };

    torch::Tensor forward(const torch::Tensor& input) {
        torch::Tensor out;
        if (nvfp4_gemm_ && weight_fp4.defined() && weight_fp4.numel() > 0) {
            // Native NVFP4 GEMM. Weights stay PACKED at 4 bits, so a 12B encoder
            // is ~6 GiB resident rather than the ~24 GiB it would be dequantised
            // to bf16 -- dequantising fp4 makes a model bigger than its fp8 copy,
            // not smaller, which is the whole reason this path exists.
            out = foxburrow::nvfp4::nvfp4_linear(input, weight_fp4, weight_scale_blocked,
                                                 weight_scale_2, bias);
        } else if (fp8_gemm_ && weight_fp8.defined() && weight_fp8.numel() > 0) {
            // Native fp8 E4M3 GEMM (Anima DiT large-M compute-bound path). See fp8_forward:
            // calibration gen records the per-layer activation scale, steady state uses a
            // frozen RAM scale + a single-pass bf16→fp8 cast (the win). Toggled by the loader.
            out = fp8_forward(input);
        } else {
            // Streamed models keep weight_fp8 as STORAGE only — the BlockPrefetcher dequants
            // fp8→bf16 into `weight`, which at::linear reads (fp8_gemm_ stays false, no native
            // GEMM). Per-tensor native fp8 at B=1 loses on our cards; MXFP8 removed 2026-05-22.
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
                torch::Tensor delta;
                if (l.A.defined() && l.B.defined()) {
                    // Low-rank: delta = (x @ A.T) @ B.T ⇒ (..., row_size)
                    delta = at::matmul(at::matmul(input, l.A.transpose(0, 1)),
                                       l.B.transpose(0, 1));
                } else if (l.D.defined()) {
                    // Full weight delta: delta = x @ D.T ⇒ (..., row_size)
                    delta = at::matmul(input, l.D.transpose(0, 1));
                }
                if (delta.defined()) {
                    if (l.scale != 1.0f) delta.mul_(l.scale);
                    if (delta.scalar_type() != out.scalar_type())
                        delta = delta.to(out.scalar_type());
                    if (l.row_size > 0)
                        out.slice(-1, l.row_offset, l.row_offset + l.row_size).add_(delta);
                    else
                        out.add_(delta);
                }
                // Additive bias delta (broadcast over the leading dims).
                if (l.bias_delta.defined()) {
                    auto bd = l.bias_delta;
                    if (l.scale != 1.0f) bd = bd * l.scale;
                    if (bd.scalar_type() != out.scalar_type())
                        bd = bd.to(out.scalar_type());
                    if (l.row_size > 0)
                        out.slice(-1, l.row_offset, l.row_offset + l.row_size).add_(bd);
                    else
                        out.add_(bd);
                }
            }
        }
        return out;
    }

    // Native fp8 (E4M3) GEMM. PER-TENSOR everywhere (Ada sm_89 has no rowwise _scaled_mm).
    //  • CALIBRATION gen (fp8_calibrating_): dynamic per-tensor scale (amax) drives a correct
    //    GEMM AND records the running MAX activation scale into act_scale_host_ (system RAM).
    //  • STEADY state: quantize with the FROZEN RAM scale in a single bf16→fp8 pass (no amax,
    //    no fp32 intermediate) — this is what makes fp8 a win instead of a loss. The scale's
    //    source of truth is act_scale_host_ (RAM, survives GPU eviction of this layer);
    //    act_scale_dev_ is a per-device scalar CACHE rebuilt from it on demand.
    torch::Tensor fp8_forward(const torch::Tensor& input) {
        const int64_t K = input.size(-1);
        auto sizes = input.sizes().vec();
        auto x = (input.scalar_type() == torch::kBFloat16 ? input : input.to(torch::kBFloat16))
                     .reshape({-1, K});
        at::Tensor x_scale, x_fp8;
        if (fp8_dynamic_) {
            // True per-call dynamic activation scaling, computed ENTIRELY on
            // device. Used by loaders that install an already-quantised weight
            // from a checkpoint (Gemma 3, LTX DiT) rather than quantising a
            // bf16 one at runtime: those never run the calibration pass, so
            // act_scale_host_ would stay 0 and _scaled_mm would multiply the
            // whole GEMM by zero — a silent all-zeros forward, not an error.
            //
            // No .item() anywhere, so this costs one amax reduction and no
            // host sync; it is also strictly more accurate than a frozen scale
            // because nothing ever clamps at 448.
            auto amax = x.abs().amax().to(torch::kFloat32).reshape({1});
            x_scale = amax.clamp_min(1e-12f) / static_cast<float>(foxburrow::fp8::kE4M3Max);
            x_fp8 = (x / x_scale)
                        .clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max)
                        .to(torch::kFloat8_e4m3fn);
        } else if (fp8_calibrating_) {
            auto amax = x.abs().amax().to(torch::kFloat32);          // scalar reduction (calib only)
            float s = amax.item<float>() / static_cast<float>(foxburrow::fp8::kE4M3Max);
            if (!(s > 0.0f)) s = 1.0f;
            if (s > act_scale_host_) act_scale_host_ = s;            // record RAM max
            x_scale = torch::full({1}, s, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
            x_fp8 = (x.to(torch::kFloat32) / x_scale)
                        .clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max)
                        .to(torch::kFloat8_e4m3fn);
        } else {
            if (!act_scale_dev_.defined() || act_scale_dev_.device() != x.device())
                act_scale_dev_ = torch::full({1}, act_scale_host_,
                    torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
            x_scale = act_scale_dev_;
            const float inv = act_scale_host_ > 0.0f ? 1.0f / act_scale_host_ : 1.0f;
            x_fp8 = x.mul(inv).clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max)
                        .to(torch::kFloat8_e4m3fn);                  // single bf16 pass → fp8
        }
        std::optional<at::Tensor> bias_opt;
        if (bias.defined() && bias.numel() > 0)
            bias_opt = bias.scalar_type() == torch::kBFloat16 ? bias : bias.to(torch::kBFloat16);
        auto out2 = at::_scaled_mm(x_fp8, weight_fp8.t(), x_scale,
                                   weight_scale.reshape({1}).to(torch::kFloat32),
                                   bias_opt, std::nullopt, torch::kBFloat16, /*use_fast_accum=*/false);
        sizes.back() = weight_fp8.size(0);
        return out2.reshape(sizes);
    }

    // Quantize the bf16 `weight` → E4M3 + per-tensor scale, enable the fp8 GEMM, and (unless a
    // calibrated activation scale was already supplied via set_fp8_act_scale) enter CALIBRATION.
    // Releases the bf16 weight storage (fp8 GEMM never reads it). Idempotent.
    void quantize_to_fp8() {
        if (fp8_gemm_ || !weight.defined() || weight.numel() == 0) return;
        torch::NoGradGuard ng;
        const auto dev = weight.device();
        auto w32 = weight.to(torch::kFloat32);
        const double absmax = w32.abs().max().item<double>();
        const double scale  = (absmax > 0.0) ? absmax / foxburrow::fp8::kE4M3Max : 1.0;
        weight_fp8   = (w32 / scale).clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max)
                           .to(torch::kFloat8_e4m3fn).contiguous();
        weight_scale = torch::full({1}, scale, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        weight_scale_host = static_cast<float>(scale);
        fp8_gemm_ = true;
        fp8_calibrating_ = (act_scale_host_ <= 0.0f);   // skip calibration if a scale was preloaded
        weight.set_data(torch::empty({0}, torch::TensorOptions().dtype(weight.scalar_type()).device(dev)));
    }
    // Apply a persisted (RAM) activation scale — skips calibration on an evicted+reloaded DiT.
    void set_fp8_act_scale(float s) { act_scale_host_ = s; fp8_calibrating_ = false; act_scale_dev_ = torch::Tensor(); }
    // Freeze the recorded calibration scale (end of the first gen). Returns the RAM scale.
    float finalize_fp8_calibration() { fp8_calibrating_ = false; act_scale_dev_ = torch::Tensor(); return act_scale_host_; }
    bool  is_fp8()        const { return fp8_gemm_; }
    bool  fp8_calibrating() const { return fp8_calibrating_; }
    float fp8_act_scale() const { return act_scale_host_; }

    // Enable the native fp8 GEMM for a weight that arrived ALREADY quantised
    // (E4M3 + per-tensor scale straight out of the checkpoint). Selects the
    // device-side dynamic activation scale, because the calibration pass that
    // normally establishes that scale never runs on this path.
    void use_prequantized_fp8() { fp8_gemm_ = true; fp8_dynamic_ = true; }

    /// Adopt pre-quantised NVFP4 weights and use the native Blackwell GEMM.
    /// `block_scale` must be passed in the layout it was STORED in (swizzled);
    /// do NOT un-swizzle it here -- that is only for the dequant path.
    void use_nvfp4(torch::Tensor packed, torch::Tensor block_scale, torch::Tensor global_scale) {
        weight_fp4           = std::move(packed);
        weight_scale_blocked = std::move(block_scale);
        weight_scale_2       = std::move(global_scale);
        nvfp4_gemm_          = true;
    }

    bool is_nvfp4() const { return nvfp4_gemm_; }

    bool  nvfp4_gemm_      = false;   // native NVFP4 GEMM path (set by use_nvfp4)
    bool  fp8_gemm_        = false;   // native fp8 GEMM path (set by quantize_to_fp8)
    bool  fp8_calibrating_ = false;   // first-gen dynamic-scale calibration in progress
    bool  fp8_dynamic_     = false;   // per-call device-side activation scale
    float act_scale_host_  = 0.0f;    // RAM source of truth for the activation scale (eviction-safe)
    torch::Tensor act_scale_dev_;     // per-device scalar CACHE of act_scale_host_ (rebuilt on demand)
    torch::Tensor weight;
    torch::Tensor bias;
    // Unregistered fp8 storage. Loader sets these via direct module
    // pointer access; module iteration (named_parameters / named_buffers)
    // ignores them. Clear them out on unload to release GPU memory.
    torch::Tensor weight_fp8;

    // NVFP4 (Blackwell native). weight_fp4 is the packed U8 blob, two values per
    // byte; weight_scale_blocked is the fp8_e4m3 per-16 block scale in the
    // SWIZZLED (32,4,4) layout it was stored in -- handed to the hardware as-is;
    // weight_scale_2 is the fp32 per-tensor global scale.
    torch::Tensor weight_fp4;
    torch::Tensor weight_scale_blocked;
    torch::Tensor weight_scale_2;
    torch::Tensor weight_scale;        // per-tensor fp32 scale (fp8 path)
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
        torch::Tensor out = at::conv2d(input, weight, bias,
                          /*stride=*/{stride_, stride_},
                          /*padding=*/{padding_, padding_},
                          /*dilation=*/{dilation_, dilation_},
                          /*groups=*/groups_);
        // At-output LoRA for conv (LoCon / conv full-diff). Each record's D is a
        // conv-kernel delta with the SAME geometry as `weight`; the delta output
        // is conv2d(input, D, …) with identical stride/pad/dilation/groups, so
        // out += scale·conv(x, D) ≡ conv(x, weight + scale·D). bias_delta is a
        // per-out-channel additive term (NCHW → broadcast over H,W).
        if (!loras.empty()) {
            for (const auto& l : loras) {
                if (l.D.defined()) {
                    auto delta = at::conv2d(input, l.D, /*bias=*/{},
                                            {stride_, stride_}, {padding_, padding_},
                                            {dilation_, dilation_}, groups_);
                    if (l.scale != 1.0f) delta.mul_(l.scale);
                    if (delta.scalar_type() != out.scalar_type())
                        delta = delta.to(out.scalar_type());
                    out.add_(delta);
                }
                if (l.bias_delta.defined()) {
                    auto bd = l.bias_delta;
                    if (l.scale != 1.0f) bd = bd * l.scale;
                    if (bd.scalar_type() != out.scalar_type())
                        bd = bd.to(out.scalar_type());
                    out.add_(bd.view({1, -1, 1, 1}));
                }
            }
        }
        return out;
    }

    torch::Tensor weight;
    torch::Tensor bias;
    std::vector<LinearImpl::LoraRec> loras;   // at-output conv LoRA deltas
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
        if (loras.empty())
            return at::layer_norm(input, normalized_shape_, weight, bias, eps_,
                                  /*cudnn_enable=*/true);
        // At-output Norm LoRA (kohya/LyCORIS w_norm/b_norm → Forge "diff" on the
        // affine params): w' = weight + Σ scaleᵢ·Dᵢ, b' = bias + Σ scaleᵢ·bias_deltaᵢ.
        auto w = weight, b = bias;
        for (const auto& l : loras) {
            if (l.D.defined()) {
                auto d = l.scale != 1.0f ? l.D * l.scale : l.D;
                w = w.defined() ? w + d.to(w.scalar_type()) : d;
            }
            if (l.bias_delta.defined()) {
                auto bd = l.scale != 1.0f ? l.bias_delta * l.scale : l.bias_delta;
                b = b.defined() ? b + bd.to(b.scalar_type()) : bd;
            }
        }
        return at::layer_norm(input, normalized_shape_, w, b, eps_,
                              /*cudnn_enable=*/true);
    }

    torch::Tensor weight;
    torch::Tensor bias;
    std::vector<LinearImpl::LoraRec> loras;   // at-output affine (w_norm/b_norm) deltas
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
        if (loras.empty())
            return at::group_norm(input, num_groups_, weight, bias, eps_,
                                  /*cudnn_enabled=*/true);
        // At-output Norm LoRA (w_norm/b_norm → Forge "diff" on the affine params).
        auto w = weight, b = bias;
        for (const auto& l : loras) {
            if (l.D.defined()) {
                auto d = l.scale != 1.0f ? l.D * l.scale : l.D;
                w = w.defined() ? w + d.to(w.scalar_type()) : d;
            }
            if (l.bias_delta.defined()) {
                auto bd = l.scale != 1.0f ? l.bias_delta * l.scale : l.bias_delta;
                b = b.defined() ? b + bd.to(b.scalar_type()) : bd;
            }
        }
        return at::group_norm(input, num_groups_, w, b, eps_,
                              /*cudnn_enabled=*/true);
    }

    torch::Tensor weight;
    torch::Tensor bias;
    std::vector<LinearImpl::LoraRec> loras;   // at-output affine (w_norm/b_norm) deltas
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
