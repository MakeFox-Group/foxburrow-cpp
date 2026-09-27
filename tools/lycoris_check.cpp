// lycoris_check — every LoRA adapter type against an independent reference.
//
// Input: one safetensors file (tools/testset/lycoris_cases.py writes it) that
// holds, per case stem S, the adapter tensors under their real key names
// (S.lora_up.weight, S.hada_w1_a, S.oft_blocks, ...) plus
//   base::S      the module's weight W (fp32)
//   strength::S  the LoRA strength s (scalar)
//   expect::S    the reference merged delta W' - W at that strength (fp32),
//                computed in float64 numpy from the trainer's formulas.
// For each case this runs reconstruct_lora_delta -- the reconstruction the
// SDXL/Anima bake and the LTX/H3 at-output path share -- and compares
// delta*scale (+ bias) to the reference. Prints one line per case and exits
// non-zero if any case exceeds the tolerance.
#include "foxburrow/lora.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/weight_source.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: lycoris_check <cases.safetensors>\n");
        return 2;
    }
    torch::NoGradGuard no_grad;
    auto file = foxburrow::SafetensorsFile::open(argv[1]);
    if (!file) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    const foxburrow::WeightSource source(*file);
    const std::string expect = "expect::";
    std::vector<std::string> stems;
    for (const auto& key : file->keys())
        if (key.rfind(expect, 0) == 0) stems.push_back(key.substr(expect.size()));
    std::sort(stems.begin(), stems.end());
    // float32 reconstruction against a float64 reference: relative to the
    // delta's own magnitude, well under one part in 10^4 for every type
    // (Cayley inverses included) when the math agrees.
    constexpr double kTolerance = 2e-4;
    int failed = 0;
    for (const auto& stem : stems) {
        const auto base = file->materialize("base::" + stem).to(torch::kFloat32);
        const auto expected = file->materialize(expect + stem).to(torch::kFloat64);
        const float strength = file->materialize("strength::" + stem).to(torch::kFloat32).item<float>();
        const std::vector<int64_t> shape(base.sizes().begin(), base.sizes().end());
        torch::Tensor delta, bias_delta;
        float scale = 1.0f;
        const bool ok = foxburrow::reconstruct_lora_delta(source, stem, shape, torch::kFloat32,
            torch::kCPU, strength, foxburrow::lora_stem_needs_base(source, stem) ? base : torch::Tensor{},
            delta, bias_delta, scale);
        if (!ok || !delta.defined()) {
            std::printf("FAIL %-40s not reconstructed\n", stem.c_str());
            ++failed;
            continue;
        }
        const auto got = delta.to(torch::kFloat64) * static_cast<double>(scale);
        const double reference = expected.abs().max().item<double>();
        const double error = (got - expected).abs().max().item<double>();
        const double relative = reference > 0 ? error / reference : error;
        const bool pass = relative <= kTolerance;
        failed += !pass;
        std::printf("%s %-40s s=%.2f  max|ref|=%.4e  max|err|=%.3e  rel=%.2e\n",
                    pass ? "ok  " : "FAIL", stem.c_str(), strength, reference, error, relative);
    }
    std::printf("%zu cases, %d failed\n", stems.size(), failed);
    return failed ? 1 : 0;
}
