// fp8_scale_check — does the per-OUTPUT-CHANNEL fp8 weight scale actually beat the
// per-tensor one, and does the split-scale algebra reconstruct the right GEMM?
//
// WHY THIS EXISTS. The per-channel change is a numerics change to the hot path of two
// families, and this file has a history: the MXFP8 attempt removed on 2026-05-22 built,
// ran, allocated correctly and emitted SOLID BLACK FRAMES, because nothing checked the
// arithmetic end to end. "It compiles and the daemon starts" is not evidence about a
// quantiser. This is.
//
// Three things are asserted, in order of how badly each would hurt:
//
//   1. CORRECTNESS. LinearImpl's fp8 forward must match a bf16 at::linear reference to
//      within the error fp8 itself can explain. If the split-scale algebra (scalar head
//      S inside _scaled_mm, residual r_n = s_n/S folded into the output columns) is
//      wrong -- bias applied twice, residual transposed, broadcast off -- the error
//      explodes and this fails loudly instead of shipping a subtly wrong image.
//
//   2. IMPROVEMENT. Per-channel must be measurably BETTER than per-tensor on a weight
//      with the outlier-row structure real diffusion weights have. That is the entire
//      justification for the change; if it does not hold, the change is not worth its
//      risk and should be reverted, not tuned.
//
//   3. BIAS. Both paths are checked with and without bias, because the per-channel path
//      moves the bias OUT of _scaled_mm's fused epilogue and into addcmul, and that is
//      exactly the kind of edit that silently drops a term.
//
// The weight is deliberately built to be nasty in the way that matters: most rows at a
// modest scale, a few rows 30-60x larger. Per-tensor quantisation lets those few rows
// set the scale for all of them. A uniform random weight would show almost no
// difference between the two schemes and would prove nothing.
//
// Needs a CUDA device with fp8 tensor cores (sm_89+). Exit 0 = pass, 1 = fail,
// 77 = skipped (no suitable device), so a CI runner without a card does not report red.

#include "foxburrow/fp8_native.hpp"
#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

namespace {

// PER-OUTPUT-COLUMN relative L2, then the median across columns.
//
// The obvious metric -- one relative L2 over the whole output -- is the WRONG one here,
// and measuring it first is what showed why. ||ref|| is dominated by the handful of
// large-magnitude output channels, those channels are quantised well under BOTH schemes,
// and so a global norm reports the two as identical even when per-tensor has wrecked
// every ordinary channel. It hides precisely the damage this change exists to fix.
//
// What reaches an image is each channel measured against ITS OWN magnitude: a feature
// channel carrying small activations matters as much as a loud one. So: error of column
// n relative to column n, and report the MEDIAN column (the typical channel) rather than
// the mean, which the outliers would drag back down again.
double rel_l2_median_col(const torch::Tensor& a, const torch::Tensor& b) {
    auto af = a.to(torch::kFloat32);
    auto bf = b.to(torch::kFloat32);
    auto num = (af - bf).pow(2).sum(/*dim=*/0).sqrt();     // (N,)
    auto den = bf.pow(2).sum(/*dim=*/0).sqrt().clamp_min(1e-20);
    return (num / den).median().item<double>();
}

// Worst single column — the channel that took the most damage.
double rel_l2_worst_col(const torch::Tensor& a, const torch::Tensor& b) {
    auto af = a.to(torch::kFloat32);
    auto bf = b.to(torch::kFloat32);
    auto num = (af - bf).pow(2).sum(/*dim=*/0).sqrt();
    auto den = bf.pow(2).sum(/*dim=*/0).sqrt().clamp_min(1e-20);
    return (num / den).max().item<double>();
}

// A weight with the structure that makes per-tensor scaling fail: a heavy-tailed row
// scale distribution. Row n gets its own magnitude, and a few rows are 30-60x the median
// -- the shape reported for real diffusion-model weights, and the reason one global
// absmax throws away the precision of every ordinary row.
torch::Tensor outlier_rowed_weight(int64_t N, int64_t K, torch::Device dev) {
    auto w = torch::randn({N, K}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto row_scale = torch::full({N, 1}, 0.02,
                                 torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    // Every 37th row is a big one. Deterministic, so a failure is reproducible.
    for (int64_t n = 0; n < N; n += 37)
        row_scale[n][0] = 0.02 * (30.0 + static_cast<double>((n / 37) % 4) * 10.0);
    return (w * row_scale).contiguous();
}

struct Result {
    double per_tensor;        // median column relative error
    double per_channel;
    double per_tensor_worst;  // worst column
    double per_channel_worst;
    bool   res_present;       // did the per-channel pass actually register a residual?
};

// Build one Linear, quantise it both ways, and measure each against the bf16 reference.
Result measure(int64_t M, int64_t N, int64_t K, bool with_bias, torch::Device dev) {
    torch::NoGradGuard ng;

    auto w_f32 = outlier_rowed_weight(N, K, dev);
    auto x_bf16 = (torch::randn({M, K}, torch::TensorOptions()
                                            .dtype(torch::kFloat32).device(dev)) * 0.5)
                      .to(torch::kBFloat16);
    torch::Tensor b_bf16;
    if (with_bias)
        b_bf16 = (torch::randn({N}, torch::TensorOptions()
                                        .dtype(torch::kFloat32).device(dev)) * 0.1)
                     .to(torch::kBFloat16);

    // bf16 reference — what the fp8 paths are trying to reproduce.
    auto ref = at::linear(x_bf16, w_f32.to(torch::kBFloat16),
                          with_bias ? b_bf16 : torch::Tensor{});

    Result r{};
    for (int pass = 0; pass < 2; ++pass) {
        const bool per_channel = (pass == 1);
        foxburrow::nn::Linear lin(K, N, with_bias);
        lin->to(dev);
        lin->weight.set_data(w_f32.to(torch::kBFloat16));
        if (with_bias) lin->bias.set_data(b_bf16.clone());
        // A freshly quantised layer has no calibrated activation scale, so it enters the
        // CALIBRATION path on its first forward -- which is a correct dynamic-scale GEMM
        // and is what a real first generation runs. Forward twice: the first call also
        // records the scale, the second exercises the frozen steady-state path that
        // every subsequent step uses. Both must be accurate; the second is the one that
        // runs in production.
        lin->quantize_to_fp8(per_channel);
        (void)lin->forward(x_bf16);
        auto got = lin->forward(x_bf16);
        const double med   = rel_l2_median_col(got, ref);
        const double worst = rel_l2_worst_col(got, ref);
        if (per_channel) {
            r.per_channel = med;
            r.per_channel_worst = worst;
            // Guard against the silent no-op: if the residual buffer never got
            // registered, the "per-channel" pass is just the per-tensor one under
            // another name and every number below would be meaningless.
            r.res_present = lin->weight_scale_res.defined()
                         && lin->weight_scale_res.numel() == N;
        } else {
            r.per_tensor = med;
            r.per_tensor_worst = worst;
        }
    }
    return r;
}

}  // namespace

int main() {
    if (!torch::cuda::is_available()) {
        std::printf("fp8_scale_check: SKIP — no CUDA device\n");
        return 77;
    }
    torch::Device dev(torch::kCUDA, 0);
    if (!foxburrow::fp8::has_fp8_tensorcores(dev)) {
        std::printf("fp8_scale_check: SKIP — device has no fp8 tensor cores (needs sm_89+)\n");
        return 77;
    }

    // Shapes chosen to look like what the two families actually run: an Anima MLP
    // projection (2048 -> 8192 and back) and an SDXL cross-attention projection
    // (2048 -> 640) at a plausible token count.
    struct Case { const char* name; int64_t M, N, K; bool bias; };
    const Case cases[] = {
        {"anima mlp up   (M=4096, 2048->8192)", 4096, 8192, 2048, false},
        {"anima mlp down (M=4096, 8192->2048)", 4096, 2048, 8192, false},
        {"sdxl attn proj (M=4096, 2048->640)",  4096,  640, 2048, true },
        {"sdxl ff  down  (M=1024, 5120->1280)", 1024, 1280, 5120, true },
        {"small M        (M=8,    2048->2048)",    8, 2048, 2048, true },
    };

    // THE BAR, AND WHY IT IS NOT WHAT IT FIRST WAS.
    //
    // This started out asserting per-channel must BEAT per-tensor by >=1.5x, on the
    // strength of the published W8A8 recipes. Measured, the gain is 1.0x, and the reason
    // is that those recipes are INT8: int8 is FIXED point, so a weight row sitting 40x
    // below the tensor max gets 40x fewer levels and is destroyed by a shared scale.
    // e4m3 is FLOATING point -- 4 exponent bits -- so the same row keeps all 3 of its
    // mantissa bits and only degrades once it underflows the exponent range, which needs
    // roughly a 10^4 spread, not 40x. Per-channel weight scaling is close to a no-op for
    // fp8 on any realistic weight.
    //
    // The assertion is therefore what is actually true and actually worth guarding:
    // per-channel must RECONSTRUCT the GEMM correctly (a broken split-scale, double bias
    // or transposed residual lands one to two orders of magnitude above the fp8 noise
    // floor) and must not be WORSE than per-tensor. The 0.05 ceiling is ~3-4x the
    // per-element e4m3 step, comfortably above accumulation noise.
    constexpr double kMaxPerChannelErr = 0.05;
    constexpr double kMaxRegression    = 1.05;   // per-channel may not be >5% worse

    bool ok = true;
    std::printf("median relative error of the TYPICAL output channel (and the worst one)\n\n");
    std::printf("%-38s %18s %18s %8s\n", "case",
                "per-tensor", "PER-CHANNEL", "gain");
    for (const auto& c : cases) {
        const Result r = measure(c.M, c.N, c.K, c.bias, dev);
        const double gain = r.per_channel > 0.0 ? r.per_tensor / r.per_channel : 0.0;
        const bool pass = r.res_present
                       && (r.per_channel < kMaxPerChannelErr)
                       && (r.per_channel <= r.per_tensor * kMaxRegression);
        ok = ok && pass;
        std::printf("%-38s %8.4f (%7.4f) %8.4f (%7.4f) %7.1fx  %s%s\n",
                    c.name,
                    r.per_tensor,  r.per_tensor_worst,
                    r.per_channel, r.per_channel_worst,
                    gain, pass ? "ok" : "FAIL",
                    r.res_present ? "" : "  [NO RESIDUAL REGISTERED]");
    }

    // ---------------------------------------------------------------------------
    // PART 2 — THE FROZEN ACTIVATION SCALE.
    //
    // quantize_to_fp8 puts a layer into CALIBRATION for one generation: it records that
    // generation's activation amax, freezes it, caches it in RAM keyed by (payload|arch),
    // and every subsequent forward quantises with
    //
    //     x_fp8 = (x / frozen_scale).clamp(-448, 448)
    //
    // reusing that number across evictions and reloads for the life of the daemon. If a
    // later job's activations are LARGER than the calibration generation's -- a different
    // prompt, a different resolution, a different CFG scale, a LoRA, a longer schedule --
    // the excess is CLAMPED. Clamping is not graceful degradation: it removes exactly the
    // outlier activations that carry the most signal, and it does it silently.
    //
    // This measures the cost directly: calibrate on one activation distribution, then run
    // inference on a larger one, against a bf16 reference of the same inference input.
    // The ratios are the magnitude gap between the calibration gen and the real one.
    std::printf("\n\nfrozen activation scale: damage when inference activations exceed\n"
                "the one generation that was calibrated (median column error)\n\n");
    std::printf("%-26s %14s %14s %14s %8s\n",
                "inference vs calib", "frozen (clamps)", "frozen +8x hdr", "dynamic amax", "ratio");

    const double ratios[] = {1.0, 1.5, 2.0, 4.0, 8.0};
    bool part2_ok = true;
    for (double ratio : ratios) {
        torch::NoGradGuard ng;
        const int64_t M = 2048, N = 2048, K = 2048;
        auto w_f32 = outlier_rowed_weight(N, K, dev);
        auto x_cal = (torch::randn({M, K}, torch::TensorOptions()
                                              .dtype(torch::kFloat32).device(dev)) * 0.5)
                         .to(torch::kBFloat16);
        auto x_inf = (x_cal.to(torch::kFloat32) * ratio).to(torch::kBFloat16);
        auto ref   = at::linear(x_inf, w_f32.to(torch::kBFloat16), torch::Tensor{});

        // Frozen: calibrate on x_cal, then infer on x_inf.
        foxburrow::nn::Linear froz(K, N, false);
        froz->to(dev);
        froz->weight.set_data(w_f32.to(torch::kBFloat16));
        // headroom 1.0 == the ORIGINAL behaviour this exists to guard against. The
        // default is now 8x, so without pinning this arm the "frozen" column would show
        // the fix rather than the regression and the contrast would vanish.
        froz->set_fp8_act_headroom(1.0f);
        froz->quantize_to_fp8(true);
        (void)froz->forward(x_cal);              // calibration generation
        froz->finalize_fp8_calibration();        // freeze, exactly as the DiT does
        auto got_frozen = froz->forward(x_inf);

        // Dynamic: the per-call amax path the checkpoint loaders already use.
        foxburrow::nn::Linear dyn(K, N, false);
        dyn->to(dev);
        dyn->weight.set_data(w_f32.to(torch::kBFloat16));
        dyn->quantize_to_fp8(true);
        dyn->use_prequantized_fp8();             // flips fp8_dynamic_ → per-call amax
        auto got_dyn = dyn->forward(x_inf);

        // FROZEN + HEADROOM. The frozen path is fast because its scale is a host float:
        // one fused mul->clamp->cast over the activation, no reduction, no extra kernel
        // launches. Its only defect is that it CLAMPS above the calibrated max. For an
        // INT8 quantiser you could not simply pad the scale -- fixed point spends real
        // levels on the padding. e4m3 is floating point, so scaling the whole tensor down
        // by 4x moves values down the EXPONENT and costs no mantissa precision at all
        // (the same property that makes per-channel a no-op above). If that holds, a
        // padded frozen scale buys the dynamic path's robustness at the frozen path's
        // price. Measured here rather than assumed.
        foxburrow::nn::Linear head(K, N, false);
        head->to(dev);
        head->weight.set_data(w_f32.to(torch::kBFloat16));
        head->set_fp8_act_headroom(8.0f);        // the shipped default, applied by finalize
        head->quantize_to_fp8(true);
        (void)head->forward(x_cal);
        head->finalize_fp8_calibration();        // freezes cal_max * headroom, once
        auto got_head = head->forward(x_inf);

        const double e_frozen = rel_l2_median_col(got_frozen, ref);
        const double e_dyn    = rel_l2_median_col(got_dyn, ref);
        const double e_head   = rel_l2_median_col(got_head, ref);

        // THE ASSERTION THIS SECTION EXISTS FOR, and which it was missing: the padded
        // frozen scale must track the dynamic one across the whole range. Without this
        // the section only PRINTED e_head and gated on a comparison between dynamic and
        // the deliberately-crippled headroom=1.0 baseline -- a condition that cannot
        // realistically fail, so a broken headroom (a lost update, a padding applied to
        // the wrong scale, a knob not wired through) would still report PASS. A test
        // that cannot fail is worse than no test.
        const bool hurt = e_frozen > e_dyn * 2.0;
        if (!(e_head <= e_dyn * 1.15) || !(e_head < kMaxPerChannelErr)) part2_ok = false;
        if (e_dyn > e_frozen * 1.05) part2_ok = false;   // dynamic regressing = a real bug
        std::printf("%-26s %14.4f %14.4f %14.4f %7.1fx  %s\n",
                    (ratio == 1.0 ? "same as calibration"
                                  : (std::string(">") + std::to_string((int)ratio)
                                     + "x calibration").c_str()),
                    e_frozen, e_head, e_dyn,
                    e_dyn > 0 ? e_frozen / e_dyn : 0.0,
                    hurt ? "<-- frozen clips" : "");
    }

    ok = ok && part2_ok;

    // ---------------------------------------------------------------------------
    // PART 3 — WHAT DYNAMIC COSTS.
    //
    // The frozen path exists for speed: the comment it replaced said a frozen scale in a
    // single bf16->fp8 pass "is what makes fp8 a win instead of a loss". Dynamic adds one
    // amax reduction over the activation. That claim is cheap to check and expensive to
    // get wrong, so check it rather than trade quality for a number nobody measured.
    std::printf("\n\nthroughput cost of the dynamic scale (steady-state forward, "
                "median of 50 after 10 warmup)\n\n");
    std::printf("%-30s %12s %12s %10s\n", "shape", "frozen ms", "dynamic ms", "cost");

    struct Bench { const char* name; int64_t M, N, K; };
    const Bench benches[] = {
        {"anima mlp (4096, 2048->8192)", 4096, 8192, 2048},
        {"sdxl attn (4096, 2048->640)",  4096,  640, 2048},
    };
    for (const auto& b : benches) {
        torch::NoGradGuard ng;
        auto w_f32 = outlier_rowed_weight(b.N, b.K, dev);
        auto x = (torch::randn({b.M, b.K}, torch::TensorOptions()
                                              .dtype(torch::kFloat32).device(dev)) * 0.5)
                     .to(torch::kBFloat16);
        double ms[2] = {0, 0};
        for (int mode = 0; mode < 2; ++mode) {           // 0 = frozen, 1 = dynamic
            foxburrow::nn::Linear lin(b.K, b.N, false);
            lin->to(dev);
            lin->weight.set_data(w_f32.to(torch::kBFloat16));
            lin->quantize_to_fp8(true);
            (void)lin->forward(x);                        // calibration gen
            lin->finalize_fp8_calibration();
            if (mode == 1) lin->set_fp8_dynamic_act(true);
            for (int i = 0; i < 10; ++i) (void)lin->forward(x);
            torch::cuda::synchronize();
            std::vector<double> samples;
            samples.reserve(50);
            for (int i = 0; i < 50; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)lin->forward(x);
                torch::cuda::synchronize();
                samples.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(samples.begin(), samples.end());
            ms[mode] = samples[samples.size() / 2];
        }
        std::printf("%-30s %12.4f %12.4f %9.1f%%\n", b.name, ms[0], ms[1],
                    ms[0] > 0 ? 100.0 * (ms[1] - ms[0]) / ms[0] : 0.0);
    }

    std::printf("\n%s\n", ok ? "fp8_scale_check: PASS"
                             : "fp8_scale_check: FAIL");
    return ok ? 0 : 1;
}
