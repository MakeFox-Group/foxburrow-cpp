#pragma once
#include "foxburrow/vae.hpp"
namespace foxburrow {
struct GenerateParams;
// Physical execution and allocation replay use the same tensor expressions.
torch::Tensor sdxl_vae_decode_tensor(AutoencoderKL& vae, const torch::Tensor& latent,
    int tile, int overlap, int batch);
torch::Tensor sdxl_vae_encode_tensor(AutoencoderKL& vae, const torch::Tensor& image,
    c10::ScalarType output_dtype, int tile, int overlap, int batch);
torch::Tensor sdxl_vae_decode_pixels(const torch::Tensor& image, const GenerateParams& request);
torch::Tensor sdxl_hires_encode_pixels(const torch::Tensor& host, torch::Device device,
    c10::ScalarType dtype);
}
