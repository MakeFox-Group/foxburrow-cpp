// fp8_host_quant_check — the fused per-tensor host quantise in
// quantize_sdxl_host_tensor must produce the SAME BYTES as the torch expression
// it replaced (fp32 cast, |x| max, divide by the fp32 scale, clamp, e4m3 cast).
//
// A GUARD (non-zero exit on failure), host-only: torch, no CUDA device. The
// fused pass exists for speed (the old one cost 11-13 s per baked LoRA stack on
// maltose); a promoted model must not change because of it.
//
// Cases: half, bfloat16 and float sources; small (one thread) and large (split)
// tensors; values past the e4m3 range; a NaN, an Inf, an all-zero tensor.
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/runtime_tuning.hpp"
#include "foxburrow/sdxl_components.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace {

std::array<torch::Tensor, 2> reference(const torch::Tensor& source) {
    const auto fp32 = source.to(torch::kFloat32);
    const auto maximum = fp32.abs().max().item<double>();
    double scale = maximum > 0 ? maximum / foxburrow::fp8::kE4M3Max : 1;
    if (!(scale > 0)) scale = 1;
    auto scalar = torch::full({1}, scale, source.options().dtype(torch::kFloat32));
    auto matrix = (fp32 / scalar)
        .clamp(-foxburrow::fp8::kE4M3Max, foxburrow::fp8::kE4M3Max).to(torch::kFloat8_e4m3fn).contiguous();
    return {matrix, scalar};
}

bool same_bytes(const torch::Tensor& a, const torch::Tensor& b) {
    return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type()
        && std::memcmp(a.data_ptr(), b.data_ptr(), a.nbytes()) == 0;
}

int failures = 0;

void check(const std::string& name, const torch::Tensor& source) {
    foxburrow::SdxlTuning tuning;
    tuning.fp8_enabled = true;
    tuning.fp8_per_channel = false;
    const auto fused = foxburrow::quantize_sdxl_host_tensor(source, tuning);
    const auto expected = reference(source);
    const bool ok = same_bytes(fused[0], expected[0]) && same_bytes(fused[1], expected[1]) && !fused[2].defined();
    std::printf("%-34s %s  scale=%g\n", name.c_str(), ok ? "ok  " : "FAIL", fused[1].item<float>());
    if (!ok) ++failures;
}

}  // namespace

int main() {
    torch::manual_seed(7);
    for (const auto dtype : {torch::kHalf, torch::kBFloat16, torch::kFloat}) {
        const std::string type = c10::toString(dtype);
        // SDXL shapes: a level-2 GEGLU projection (split across threads) and a small one.
        check(type + " 10240x1280", (torch::randn({10240, 1280}) * 0.05).to(dtype));
        check(type + " 640x640", (torch::randn({640, 640}) * 0.02).to(dtype));
        check(type + " 77x5", (torch::randn({77, 5}) * 3).to(dtype));
        // One outlier row far above the rest, and values that saturate e4m3.
        auto outlier = torch::randn({2048, 1280}) * 0.01;
        outlier[17] *= 400;
        check(type + " outlier row", outlier.to(dtype));
        auto zero = torch::zeros({1280, 1280}).to(dtype);
        check(type + " all zero", zero);
        auto nan = (torch::randn({1280, 1280}) * 0.05);
        nan[3][9] = std::numeric_limits<float>::quiet_NaN();
        check(type + " one NaN", nan.to(dtype));
        auto inf = (torch::randn({1280, 1280}) * 0.05);
        inf[5][2] = std::numeric_limits<float>::infinity();
        check(type + " one Inf", inf.to(dtype));
    }
    std::printf("%s\n", failures ? "FAILED" : "all identical");
    return failures ? 1 : 0;
}
