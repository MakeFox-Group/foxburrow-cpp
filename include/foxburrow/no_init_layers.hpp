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

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace foxburrow::nn {

// ---------- Linear ----------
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
    }

    torch::Tensor forward(const torch::Tensor& input) {
        return at::linear(input, weight, bias);
    }

    torch::Tensor weight;
    torch::Tensor bias;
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
