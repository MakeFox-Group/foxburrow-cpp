#include "foxburrow/card_lock.hpp"
#include "foxburrow/fused_norm.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <iostream>

namespace {
void check(const torch::Tensor& input) {
    const auto width = input.size(-1) / 2;
    const auto before = input.clone();
    const auto expected = input.narrow(-1, 0, width) * torch::gelu(input.narrow(-1, width, width));
    const auto actual = foxburrow::fused::geglu_fused(input, width);
    TORCH_CHECK(actual.sizes() == expected.sizes(), "GEGLU output shape changed");
    TORCH_CHECK(actual.scalar_type() == input.scalar_type(), "GEGLU output precision changed");
    TORCH_CHECK((actual.eq(expected) | (actual.isnan() & expected.isnan())).all().item<bool>(),
                "GEGLU differs from native GELU followed by multiply");
    TORCH_CHECK((input.eq(before) | (input.isnan() & before.isnan())).all().item<bool>(),
                "GEGLU modified its input");
}
}

int main() {
    try {
        torch::NoGradGuard no_grad;
        const auto devices = at::cuda::getNumGPUs();
        TORCH_CHECK(devices > 0, "GEGLU check requires a CUDA device");
        for (int device = 0; device < devices; ++device) foxburrow::hold_card_for_tool(device);   // (before any context)
        for (int device = 0; device < devices; ++device) {
            const c10::cuda::CUDAGuard guard(device);
            const auto stream = c10::cuda::getStreamFromPool(false, device);
            const c10::cuda::CUDAStreamGuard stream_guard(stream);
            for (auto dtype : {torch::kHalf, torch::kBFloat16, torch::kFloat32}) {
                const auto options = torch::TensorOptions().dtype(dtype);
                if (dtype != torch::kFloat32) {
                    // Every half/bfloat16 gate bit pattern, including subnormal,
                    // infinity and NaN values; the other half varies independently.
                    auto host = torch::empty({1, 131072}, options);
                    auto* bytes = static_cast<unsigned char*>(host.mutable_data_ptr());
                    for (uint32_t bits = 0; bits < 65536; ++bits) {
                        const uint16_t gate = static_cast<uint16_t>(bits);
                        const uint16_t value = static_cast<uint16_t>(bits * 40503u + 137u);
                        std::memcpy(bytes + bits * 2, &value, 2);
                        std::memcpy(bytes + (65536 + bits) * 2, &gate, 2);
                    }
                    check(host.to(torch::Device(torch::kCUDA, device)));
                }
                for (const int width : {1, 7, 2560, 5120}) {
                    auto host = torch::linspace(-11.0, 11.0, 34 * width, options).view({17, 2 * width});
                    auto input = host.to(torch::Device(torch::kCUDA, device));
                    check(input);
                    check(input.transpose(0, 1).contiguous().transpose(0, 1));
                    check(input.narrow(0, 0, 0));
                    const auto metadata = foxburrow::fused::geglu_fused(
                        torch::empty({17, 2 * width}, options.device(torch::kMeta)), width);
                    TORCH_CHECK(metadata.is_meta() && metadata.size(0) == 17 && metadata.size(1) == width,
                                "GEGLU metadata differs from execution");
                }
            }
            stream.synchronize();
            std::cout << "cuda:" << device << " GEGLU exact native parity: PASS\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
