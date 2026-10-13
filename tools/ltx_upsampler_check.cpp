// ltx_upsampler_check — the LTX 2x spatial latent upsampler against its reference.
//
// Input: the upsampler checkpoint and one safetensors file written by
// tools/testset/ltx_upsampler_cases.py, which runs the reference PyTorch model
// (ComfyUI's latent_upsampler.py) in fp32 and stores, per case N,
//   input::N    a latent [1, 128, T, H, W] (fp32)
//   expect::N   the reference model's output [1, 128, T, 2H, 2W] (fp32)
// For each case this runs LtxLatentUpsampler::forward on the CPU in fp32 and
// compares. Prints one line per case and exits non-zero on a mismatch.
#include "foxburrow/ltx_latent_upsampler.hpp"
#include "foxburrow/safetensors.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: ltx_upsampler_check <upsampler.safetensors> <cases.safetensors>\n");
        return 2;
    }
    torch::NoGradGuard no_grad;
    const auto model = foxburrow::LtxLatentUpsampler::load(argv[1], torch::kCPU, torch::kFloat32);
    auto file = foxburrow::SafetensorsFile::open(argv[2]);
    const std::string expect = "expect::";
    std::vector<std::string> cases;
    for (const auto& key : file->keys())
        if (key.rfind(expect, 0) == 0) cases.push_back(key.substr(expect.size()));
    std::sort(cases.begin(), cases.end());
    // fp32 against fp32 through a different convolution implementation:
    // relative to the output's own magnitude.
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
