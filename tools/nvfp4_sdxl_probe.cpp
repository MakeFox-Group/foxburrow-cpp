// nvfp4_sdxl_probe — what would NVFP4 actually do for SDXL, on this card?
//
// Exploratory, NOT a guard: it prints numbers and always exits 0. tools/
// fp8_scale_check is the thing that gates.
//
// The question this answers is narrow and worth stating precisely. NVFP4 is already in
// production here for the DiT families (LTX, H3, Gemma3, Qwen3), where the GEMMs are
// large and the model is compute-bound. SDXL is a different shape: transformer blocks at
// the /2 and /4 levels, so LARGE token counts against SMALL channel dims, and -- measured
// this week -- the fp8 path there is LAUNCH-bound rather than compute-bound (47% GPU
// utilisation before the launch reductions, 55% after; bf16 reaches 100%). A format whose
// per-call quantisation costs MORE than fp8's therefore has to overcome a deficit before
// it can show a gain.
//
// Two NVFP4 modes exist and they are not interchangeable:
//
//   W4A16 (nvfp4_w4a16_linear) — 4-bit weights, bf16 activations, weights unpacked
//     in-register. This is the QUALITY-preserving one: no activation quantisation, so it
//     sidesteps the large perceptual regressions reported for 4-bit activations. Its own
//     header says it is for SKINNY M (tokens << N,K) and that above a few hundred rows
//     dequant + cuBLAS wins. SDXL's M is 1976-7904. That is the hypothesis under test.
//
//   W4A4 (nvfp4_linear) — both operands in fp4, the hardware GEMM. Fastest in principle,
//     and the one the published LPIPS numbers indict on diffusion models. Not probed
//     here: it needs the weight's block scale in the hardware's swizzled layout, which
//     this file has no public entry point for.
//
// Needs a Blackwell card (sm_100/sm_120). Prints SKIP otherwise.

#include "foxburrow/card_lock.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/nvfp4_native.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {

double bench(const std::function<void()>& fn) {
    for (int i = 0; i < 10; ++i) fn();
    torch::cuda::synchronize();
    std::vector<double> t;
    t.reserve(50);
    for (int i = 0; i < 50; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        torch::cuda::synchronize();
        t.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

double rel_err(const torch::Tensor& a, const torch::Tensor& b) {
    auto af = a.to(torch::kFloat32), bf = b.to(torch::kFloat32);
    auto num = (af - bf).pow(2).sum(0).sqrt();
    auto den = bf.pow(2).sum(0).sqrt().clamp_min(1e-20);
    return (num / den).median().item<double>();
}

}  // namespace

int main() {
    if (!torch::cuda::is_available()) { std::printf("SKIP: no CUDA\n"); return 0; }
    torch::Device dev(torch::kCUDA, 0);
    foxburrow::hold_card_for_tool(dev.index());   // (one process per card, before its first context)
    if (!foxburrow::nvfp4::has_nvfp4_tensorcores(dev)) {
        std::printf("SKIP: no NVFP4 tensor cores (needs sm_100/sm_120)\n");
        return 0;
    }
    torch::NoGradGuard ng;

    // The real SDXL UNet transformer linears at 832x1216 (latent 104x152), batch 2 for
    // CFG. Same set fp8 was measured against, so the columns are comparable.
    struct Shape { const char* name; int64_t M, K, N; };
    const Shape shapes[] = {
        {"attn /2   (7904, 640->640)",    7904,  640,   640},
        {"ff.geglu /2 (7904, 640->5120)", 7904,  640,  5120},
        {"ff.out  /2 (7904, 2560->640)",  7904, 2560,   640},
        {"attn /4   (1976, 1280->1280)",  1976, 1280,  1280},
        {"ff.geglu /4 (1976,1280->10240)",1976, 1280, 10240},
        {"ff.out  /4 (1976, 5120->1280)", 1976, 5120,  1280},
    };

    std::printf("NVFP4 (W4A16) vs fp8 vs bf16 on real SDXL UNet shapes\n");
    std::printf("median of 50 after 10 warmup; err = median column relative error vs bf16\n\n");
    std::printf("%-32s %9s %9s %11s   %8s %10s\n",
                "layer", "bf16 ms", "fp8 ms", "nvfp4 ms", "fp8 err", "nvfp4 err");

    double tb = 0, tf = 0, tn = 0;
    for (const auto& s : shapes) {
        auto w = (torch::randn({s.N, s.K}, torch::TensorOptions()
                                               .dtype(torch::kFloat32).device(dev)) * 0.02)
                     .to(torch::kBFloat16);
        auto x = (torch::randn({s.M, s.K}, torch::TensorOptions()
                                               .dtype(torch::kFloat32).device(dev)) * 0.5)
                     .to(torch::kBFloat16);
        auto ref = at::linear(x, w, torch::Tensor{});

        // fp8, exactly as production runs it.
        foxburrow::nn::Linear lf(s.K, s.N, false);
        lf->to(dev);
        lf->weight.set_data(w.clone());
        lf->quantize_to_fp8(false);
        (void)lf->forward(x);
        lf->finalize_fp8_calibration();

        // NVFP4 weight-only: quantise the WEIGHT with the activation quantiser (it is a
        // 2-D tensor either way) and keep the block scale unswizzled, which is the layout
        // nvfp4_w4a16_linear wants.
        auto [w_packed, w_bs_plain, w_gs] = foxburrow::nvfp4::quant_activation_cuda(w);
        const float gs = w_gs.to(torch::kFloat32).item<float>();
        auto nv = [&] {
            return foxburrow::nvfp4::nvfp4_w4a16_linear(x, w_packed, w_bs_plain, gs,
                                                        torch::Tensor{});
        };

        const double ms_b = bench([&] { (void)at::linear(x, w, torch::Tensor{}); });
        const double ms_f = bench([&] { (void)lf->forward(x); });
        const double ms_n = bench([&] { (void)nv(); });
        tb += ms_b; tf += ms_f; tn += ms_n;

        std::printf("%-32s %9.4f %9.4f %11.4f   %8.4f %10.4f\n", s.name, ms_b, ms_f, ms_n,
                    rel_err(lf->forward(x), ref), rel_err(nv(), ref));
    }
    std::printf("%-32s %9.4f %9.4f %11.4f\n", "TOTAL", tb, tf, tn);
    std::printf("\nrelative to bf16:  fp8 %.2fx   nvfp4(W4A16) %.2fx   (lower is faster)\n",
                tb > 0 ? tf / tb : 0.0, tb > 0 ? tn / tb : 0.0);

    // Footprint is the other half of the question, and it is not in dispute — it is
    // arithmetic on the stored bytes.
    std::printf("\nweight bytes per parameter:  bf16 2.00   fp8 1.00   nvfp4 ~0.56 "
                "(4 bits + one e4m3 scale per 16)\n");
    return 0;
}
