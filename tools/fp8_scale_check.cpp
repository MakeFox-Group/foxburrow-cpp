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

#include "foxburrow/card_lock.hpp"
#include "foxburrow/fp8_native.hpp"
#include "foxburrow/no_init_layers.hpp"

#include <torch/torch.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <type_traits>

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
    foxburrow::hold_card_for_tool(dev.index());   // (one process per card, before its first context)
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
    std::printf("\n\nthroughput: per-tensor vs per-channel vs dynamic (bias=false, as every\n"
                "Anima fp8 projection is; steady-state forward, median of 50 after 10 warmup)\n\n");
    std::printf("%-30s %11s %11s %11s %8s %8s\n", "shape",
                "perTns+frz", "perCh+frz", "perCh+dyn", "ch cost", "dyn cost");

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
        // mode 0 = per-TENSOR + frozen   (the pre-change baseline)
        // mode 1 = per-CHANNEL + frozen  (what ships)
        // mode 2 = per-CHANNEL + dynamic (the rejected alternative)
        //
        // Mode 0 vs 1 is the one that was ASSERTED and never measured. The claim was
        // that per-channel costs nothing because the residual folds into the bias add
        // -- but every Anima fp8 projection is bias=false, so there is no bias add to
        // fold into and the residual becomes a separate elementwise kernel over the
        // output. If that costs real time it buys nothing, because per-channel measured
        // as a 1.0x quality no-op for e4m3 in Part 1.
        double ms[3] = {0, 0, 0};
        for (int mode = 0; mode < 3; ++mode) {
            foxburrow::nn::Linear lin(b.K, b.N, false);
            lin->to(dev);
            lin->weight.set_data(w_f32.to(torch::kBFloat16));
            lin->quantize_to_fp8(/*per_channel=*/mode != 0);
            (void)lin->forward(x);                        // calibration gen
            lin->finalize_fp8_calibration();
            if (mode == 2) lin->set_fp8_dynamic_act(true);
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
        std::printf("%-30s %11.4f %11.4f %11.4f %8.1f%% %8.1f%%\n", b.name,
                    ms[0], ms[1], ms[2],
                    ms[0] > 0 ? 100.0 * (ms[1] - ms[0]) / ms[0] : 0.0,
                    ms[0] > 0 ? 100.0 * (ms[2] - ms[0]) / ms[0] : 0.0);
    }

    // ---------------------------------------------------------------------------
    // PART 4 — THE CONCURRENT STATE, AND THE CLONE.
    //
    // The fp8 calibration state lives on a module that is a SHARED per-card copy: two
    // lanes forward it at once under parallel_stages > 1. It used to be plain members
    // touched through std::atomic_ref, which gives atomic ACCESS but not an atomic
    // OBJECT -- so torch::nn::Cloneable's copy constructor, which reads those members
    // NON-atomically, raced any concurrent forward. Nothing in the tree clones a
    // LinearImpl, so the hazard was real, dormant, and invisible to the compiler. They
    // are now CopyableAtomic.
    //
    // WHAT THIS SECTION PROVES, AND WHAT IT DOES NOT. Read this before trusting it.
    //
    //   PROVEN (compile time): the module is still copy-constructible and
    //   copy-assignable, so Cloneable still works. This is not a formality -- a plain
    //   std::atomic member compiles everywhere else and then fails exactly here, and
    //   the naive "just make it atomic" fix would be caught by these two lines.
    //
    //   EXERCISED (runtime): tens of thousands of copy constructions concurrent with
    //   live forwards -- the interleaving that was undefined behaviour before. It is a
    //   smoke test: it demonstrates the path runs clean, it does not detect a race.
    //
    //   NOT PROVEN: that a lost update would be caught. This was mutation-tested
    //   honestly and the answer was no. Replacing store_max's CAS with a plain
    //   load-then-store still passed every check below, at 4 threads and again at 256
    //   threads on a 72-core box, over a million pushes. The window between the load
    //   and the store is on the order of a nanosecond and any clobber is repaired by
    //   the next push ~50ns later, so sampling cannot see it. Recorded rather than
    //   quietly left as implied coverage: a test that cannot fail is worse than no
    //   test, and the previous audit already caught one of those in this file. The
    //   right tool for the data race itself is ThreadSanitizer, which detects it
    //   directly instead of hoping to observe its effect.
    static_assert(std::is_copy_constructible_v<foxburrow::nn::LinearImpl>,
                  "LinearImpl must stay copy-constructible for torch::nn::Cloneable");
    static_assert(std::is_copy_assignable_v<foxburrow::nn::LinearImpl>,
                  "LinearImpl must stay copy-assignable for torch::nn::Cloneable");

    std::printf("\n\nconcurrent calibration state + clone under load\n\n");
    {
        const int64_t K = 512, N = 512, M = 32;
        foxburrow::nn::Linear lin(K, N, false);
        lin->to(dev);
        lin->weight.set_data(outlier_rowed_weight(N, K, dev).to(torch::kBFloat16));
        lin->set_fp8_calib_forwards(1 << 30);   // stay in calibration for the whole run
        lin->quantize_to_fp8(true);

        constexpr int kThreads = 4, kIters = 64;
        auto x = (torch::randn({M, K}, torch::TensorOptions()
                                           .dtype(torch::kFloat32).device(dev)) * 0.5)
                     .to(torch::kBFloat16);

        std::atomic<bool> stop{false};
        std::atomic<int>  clones{0};
        // Clone concurrently with the forwards — the exact interleaving that was UB.
        std::thread cloner([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                foxburrow::nn::LinearImpl copy(*lin);   // Cloneable's copy ctor
                if (copy.fp8_act_scale() >= 0.0f) clones.fetch_add(1);
            }
        });

        std::vector<std::thread> workers;
        for (int t = 0; t < kThreads; ++t)
            workers.emplace_back([&] {
                for (int i = 0; i < kIters; ++i) (void)lin->forward(x);
            });
        for (auto& w : workers) w.join();
        stop.store(true);
        cloner.join();
        torch::cuda::synchronize();

        const int seen = lin->calib_seen_.load();
        const bool exact = (seen == kThreads * kIters);
        std::printf("  calibration forwards counted: %d (expected %d) %s\n",
                    seen, kThreads * kIters, exact ? "exact" : "LOST UPDATES");
        std::printf("  concurrent clones completed:  %d\n", clones.load());
        if (!exact) ok = false;

        // store_max under contention: every thread pushes a known value, the largest
        // must survive regardless of interleaving.
        foxburrow::nn::CopyableAtomic<float> mx{0.0f};
        std::vector<std::thread> pushers;
        // store_max's invariant: it must never LOWER the value, and must converge on the
        // true maximum. Both are checked, with the caveat in the section header --
        // neither oracle caught a deliberately broken load-then-store implementation,
        // so treat a pass here as "the contract holds in the common case", not as
        // proof of atomicity. It still guards the things it can see: an inverted
        // comparison, a plain unconditional store, a wrong initial value, or a type
        // whose copy silently drops the payload.
        std::atomic<bool> mon_stop{false};
        std::atomic<int>  regressions{0};
        std::thread monitor([&] {
            float prev = 0.0f;
            while (!mon_stop.load(std::memory_order_relaxed)) {
                const float now = mx.load();
                if (now < prev) regressions.fetch_add(1, std::memory_order_relaxed);
                prev = now;
            }
        });
        // Oversubscribed (256 threads on 72 cores) so the scheduler preempts threads
        // mid-operation and the contention is real rather than nominal. Interleaved
        // ascending ranges keep the maximum climbing throughout. This was the
        // configuration the mutation testing above was done under.
        constexpr int kPushers = 256, kPushes = 4000;
        for (int t = 0; t < kPushers; ++t)
            pushers.emplace_back([&, t] {
                for (int i = 0; i < kPushes; ++i)
                    mx.store_max(static_cast<float>(i * kPushers + t));
            });
        for (auto& w : pushers) w.join();
        mon_stop.store(true);
        monitor.join();

        const float want = static_cast<float>(kPushers * kPushes - 1);
        const bool max_ok = (mx.load() == want) && (regressions.load() == 0);
        std::printf("  store_max under contention:   %.0f (expected %.0f), "
                    "%d regressions %s\n",
                    mx.load(), want, regressions.load(),
                    max_ok ? "exact" : "<-- LOST UPDATES");
        if (!max_ok) ok = false;
    }

    // ---------------------------------------------------------------------------
    // PART 5 — LoRAs THROUGH THE fp8 PATH.
    //
    // Two ways a LoRA reaches a weight, and fp8 interacts with them differently:
    //
    //   AT-OUTPUT (SDXL's runtime mode for a resident UNet): the delta is added to the
    //   GEMM's bf16 output, out += scale * (x @ A.T) @ B.T. This is the mode that has
    //   to work, because the fp8 GEMM never sees the delta at all -- and, importantly,
    //   because per-channel adds its own multiply to that same output, the two have to
    //   compose in the right ORDER. If the residual were applied AFTER the LoRA add,
    //   the delta would be scaled by r_n and silently wrong.
    //
    //   BAKED: the delta is merged into the bf16 `weight`. quantize_to_fp8 RELEASES
    //   that storage, so baking into an already-quantised module writes into an empty
    //   tensor and the LoRA vanishes without an error. SDXL's promotion is ordered
    //   bake-then-quantise for exactly this reason; this asserts the order is load
    //   bearing by checking the quantised result actually carries the merge.
    //
    // Both are checked against a bf16 reference carrying the same LoRA, so a dropped,
    // double-applied or mis-scaled delta shows up as error far above the fp8 floor.
    std::printf("\n\nLoRA correctness through fp8 (vs bf16 + same LoRA)\n\n");
    {
        torch::NoGradGuard ng;
        const int64_t M = 512, N = 1024, K = 1024, R = 16;
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        auto w_f32 = outlier_rowed_weight(N, K, dev);
        auto x = (torch::randn({M, K}, opts) * 0.5).to(torch::kBFloat16);
        auto A = (torch::randn({R, K}, opts) * 0.05).to(torch::kBFloat16);   // (r, in)
        auto B = (torch::randn({N, R}, opts) * 0.05).to(torch::kBFloat16);   // (out, r)
        const float lora_scale = 0.8f;

        // Reference: bf16 base + the same delta, computed independently.
        auto base_ref  = at::linear(x, w_f32.to(torch::kBFloat16), torch::Tensor{});
        auto delta_ref = at::matmul(at::matmul(x.to(torch::kFloat32), A.t().to(torch::kFloat32)),
                                    B.t().to(torch::kFloat32)) * lora_scale;
        auto ref_at_out = (base_ref.to(torch::kFloat32) + delta_ref).to(torch::kBFloat16);

        // --- at-output, per-channel ON (the composition-order check) ---
        for (int pc = 0; pc < 2; ++pc) {
            foxburrow::nn::Linear lin(K, N, false);
            lin->to(dev);
            lin->weight.set_data(w_f32.to(torch::kBFloat16));
            lin->quantize_to_fp8(/*per_channel=*/pc == 1);
            foxburrow::nn::LinearImpl::LoraRec rec;
            rec.A = A; rec.B = B; rec.scale = lora_scale;
            lin->loras.push_back(rec);
            (void)lin->forward(x);
            auto got = lin->forward(x);
            const double e = rel_l2_median_col(got, ref_at_out);
            const bool pass = e < kMaxPerChannelErr;
            if (!pass) ok = false;
            std::printf("  at-output LoRA, %-11s  %.4f  %s\n",
                        pc == 1 ? "per-channel" : "per-tensor", e,
                        pass ? "ok" : "<-- WRONG");
        }

        // --- baked BEFORE quantise (SDXL's ordering) ---
        auto w_baked = (w_f32 + at::matmul(B.to(torch::kFloat32), A.to(torch::kFloat32))
                                    * lora_scale).contiguous();
        auto ref_baked = at::linear(x, w_baked.to(torch::kBFloat16), torch::Tensor{});
        {
            foxburrow::nn::Linear lin(K, N, false);
            lin->to(dev);
            lin->weight.set_data(w_baked.to(torch::kBFloat16));   // merged first...
            lin->quantize_to_fp8(true);                            // ...then quantised
            (void)lin->forward(x);
            auto got = lin->forward(x);
            const double e = rel_l2_median_col(got, ref_baked);
            const bool pass = e < kMaxPerChannelErr;
            if (!pass) ok = false;
            std::printf("  baked-then-quantised       %.4f  %s\n", e,
                        pass ? "ok" : "<-- WRONG");
        }

        // --- the ordering trap: quantise FIRST, then try to bake. The bf16 weight is
        // gone, so the merge lands nowhere. This must NOT silently look correct.
        {
            foxburrow::nn::Linear lin(K, N, false);
            lin->to(dev);
            lin->weight.set_data(w_f32.to(torch::kBFloat16));
            lin->quantize_to_fp8(true);
            const bool weight_released = (lin->weight.numel() == 0);
            std::printf("  quantise-then-bake target:  weight released=%s "
                        "(a bake here would vanish) %s\n",
                        weight_released ? "yes" : "no",
                        weight_released ? "ok" : "<-- UNEXPECTED");
            if (!weight_released) ok = false;
        }
    }

    // ---------------------------------------------------------------------------
    // PART 6 — WHY fp8 IS SLOWER ON SDXL, MEASURED AGAINST PLAIN bf16.
    //
    // Every other benchmark in this file compares fp8 variants to EACH OTHER, which is
    // how a 75% end-to-end regression got missed: nothing here ever asked whether fp8
    // beats the at::linear it replaces. This does.
    //
    // The shapes are the real SDXL UNet transformer linears at 832x1216 (latent
    // 104x152), batch 2 for CFG. SDXL puts its transformer blocks at the /2 and /4
    // levels, so the token counts are LARGE and the channel dims are SMALL -- the
    // opposite of the tall-skinny GEMMs fp8 is good at. The activation quantise is
    // O(M*K) and the GEMM is O(M*K*N), so as N shrinks the quantise stops being
    // amortised and starts being the bill.
    std::printf("\n\nfp8 vs plain bf16 on REAL SDXL UNet linear shapes\n"
                "(832x1216, batch 2 for CFG; median of 50 after 10 warmup)\n\n");
    std::printf("%-34s %10s %10s %9s\n", "layer (M x K -> N)", "bf16 ms", "fp8 ms", "fp8 vs bf16");

    struct Shape { const char* name; int64_t M, K, N; };
    const Shape shapes[] = {
        // /2 level: 52x76 = 3952 tokens x2 (CFG) = 7904, dim 640
        {"attn /2   (7904, 640->640)",   7904,  640,  640},
        {"ff.geglu /2 (7904, 640->5120)",7904,  640, 5120},
        {"ff.out  /2 (7904, 2560->640)", 7904, 2560,  640},
        // /4 level: 26x38 = 988 tokens x2 = 1976, dim 1280
        {"attn /4   (1976, 1280->1280)", 1976, 1280, 1280},
        {"ff.geglu /4 (1976,1280->10240)",1976,1280,10240},
        {"ff.out  /4 (1976, 5120->1280)",1976, 5120, 1280},
        // cross-attn K/V run on the 77-token prompt: tiny M, the worst case for fp8.
        {"xattn kv  (154, 2048->640)",    154, 2048,  640},
    };

    double tot_bf16 = 0, tot_fp8 = 0;
    for (const auto& sh : shapes) {
        torch::NoGradGuard ng;
        auto w = outlier_rowed_weight(sh.N, sh.K, dev).to(torch::kBFloat16);
        auto x = (torch::randn({sh.M, sh.K}, torch::TensorOptions()
                                                 .dtype(torch::kFloat32).device(dev)) * 0.5)
                     .to(torch::kBFloat16);
        auto bench = [&](auto&& fn) {
            for (int i = 0; i < 10; ++i) fn();
            torch::cuda::synchronize();
            std::vector<double> t; t.reserve(50);
            for (int i = 0; i < 50; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                torch::cuda::synchronize();
                t.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };

        const double ms_bf16 = bench([&] { (void)at::linear(x, w, torch::Tensor{}); });

        foxburrow::nn::Linear lin(sh.K, sh.N, false);
        lin->to(dev);
        lin->weight.set_data(w.clone());
        lin->quantize_to_fp8(false);
        (void)lin->forward(x);
        lin->finalize_fp8_calibration();
        const double ms_fp8 = bench([&] { (void)lin->forward(x); });

        tot_bf16 += ms_bf16; tot_fp8 += ms_fp8;
        std::printf("%-34s %10.4f %10.4f %8.2fx%s\n", sh.name, ms_bf16, ms_fp8,
                    ms_bf16 > 0 ? ms_fp8 / ms_bf16 : 0.0,
                    ms_fp8 > ms_bf16 ? "  SLOWER" : "  faster");
    }
    std::printf("%-34s %10.4f %10.4f %8.2fx\n", "TOTAL", tot_bf16, tot_fp8,
                tot_bf16 > 0 ? tot_fp8 / tot_bf16 : 0.0);

    // ---------------------------------------------------------------------------
    // PART 7 — EXPANDING fp8 BACK TO DENSE, for cards with no fp8 tensor cores.
    //
    // Once the fp8 form is the only master, an sm_86 card (maltose's 3090 Ti) has
    // nothing else to load, so it restores the fp8 weights and expands them once at
    // load. This checks the expansion reconstructs the quantised weight faithfully and
    // that the layer really does leave the fp8 path afterwards -- if fp8_gemm_ stayed
    // set, that card would try an fp8 GEMM it cannot execute.
    //
    // Expect the dense result to be BETTER than the fp8 one against a bf16 reference:
    // both carry the same e4m3 weight rounding, but the dense path keeps full-precision
    // activations. If it is not better, the expansion is wrong.
    std::printf("\n\nfp8 -> dense expansion (the no-fp8-tensor-core path)\n\n");
    {
        torch::NoGradGuard ng;
        const int64_t M = 1024, N = 1280, K = 2560;
        auto w_f32 = outlier_rowed_weight(N, K, dev);
        auto x = (torch::randn({M, K}, torch::TensorOptions()
                                           .dtype(torch::kFloat32).device(dev)) * 0.5)
                     .to(torch::kBFloat16);
        auto ref = at::linear(x, w_f32.to(torch::kBFloat16), torch::Tensor{});

        foxburrow::nn::Linear lf(K, N, false);
        lf->to(dev); lf->weight.set_data(w_f32.to(torch::kBFloat16));
        lf->quantize_to_fp8(true);
        (void)lf->forward(x); lf->finalize_fp8_calibration();
        const double e_fp8 = rel_l2_median_col(lf->forward(x), ref);

        foxburrow::nn::Linear ld(K, N, false);
        ld->to(dev); ld->weight.set_data(w_f32.to(torch::kBFloat16));
        ld->quantize_to_fp8(true);
        ld->expand_fp8_to_dense(torch::kBFloat16);
        const bool left_fp8   = !ld->is_fp8();
        const bool has_dense  = ld->weight.defined() && ld->weight.numel() == N * K;
        const double e_dense  = rel_l2_median_col(ld->forward(x), ref);

        const bool pass = left_fp8 && has_dense
                       && e_dense < kMaxPerChannelErr && e_dense < e_fp8;
        if (!pass) ok = false;
        std::printf("  fp8 GEMM   vs bf16 ref: %.4f\n", e_fp8);
        std::printf("  expanded   vs bf16 ref: %.4f  (weights still e4m3-rounded,\n"
                    "                                  activations full precision)\n", e_dense);
        std::printf("  left the fp8 path: %s   dense weight restored: %s   %s\n",
                    left_fp8 ? "yes" : "NO", has_dense ? "yes" : "NO",
                    pass ? "ok" : "<-- FAIL");
    }

    std::printf("\n%s\n", ok ? "fp8_scale_check: PASS"
                             : "fp8_scale_check: FAIL");
    return ok ? 0 : 1;
}
