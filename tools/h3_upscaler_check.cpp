// h3_upscaler_check — the H3 clean-latent 2x upscaler against its reference.
//
// Input: the upscaler checkpoint and one safetensors file written by
// tools/testset/h3_upscaler_cases.py, which runs the reference PyTorch model
// (Mamad8's upscaler.py) and stores, per case N,
//   input::N    a video latent [1, 24, T, H, W] (fp32)
//   expect::N   the reference model's output [1, 24, T, 2H, 2W] (fp32)
// For each case this runs H3LatentUpscaler::forward on the CPU and compares.
// Prints one line per case and exits non-zero on a mismatch.
#include "foxburrow/h3_latent_upscaler.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: h3_upscaler_check <upscaler.safetensors> <cases.safetensors>\n");
        return 2;
    }
    torch::NoGradGuard no_grad;
    const auto model = foxburrow::H3LatentUpscaler::load(argv[1], torch::kCPU);
    auto file = foxburrow::SafetensorsFile::open(argv[2]);
    const std::string expect = "expect::";
    std::vector<std::string> cases;
    for (const auto& key : file->keys())
        if (key.rfind(expect, 0) == 0) cases.push_back(key.substr(expect.size()));
    std::sort(cases.begin(), cases.end());
    // fp32 against fp32 through a different convolution and attention
    // implementation: relative to the output's own magnitude.
    constexpr double kTolerance = 1e-3;
    int failed = 0;
    for (const auto& name : cases) {
        const auto input = file->materialize("input::" + name).to(torch::kFloat32);
        const auto expected = file->materialize(expect + name).to(torch::kFloat32);
        const auto got = model->forward(input);
        const bool shape_ok = got.sizes() == expected.sizes();
        const double reference = expected.abs().max().item<double>();
        const double error = shape_ok ? (got - expected).abs().max().item<double>() : -1.0;
        const bool ok = shape_ok && error <= kTolerance * reference;
        std::printf("%s %-12s out=%s max|ref|=%.4f max|err|=%.3e\n", ok ? "ok  " : "FAIL", name.c_str(),
                    c10::str(got.sizes()).c_str(), reference, error);
        if (!ok) ++failed;
    }
    if (cases.empty()) { std::fprintf(stderr, "no cases in %s\n", argv[2]); return 2; }
    return failed ? 1 : 0;
}
