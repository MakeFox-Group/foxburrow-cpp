// vdn_bench — micro-benchmark for the VDN hybrid attention branch (h3_vdn.hpp).
//
// Builds ONE block's branch with random weights, feeds it a synthetic packed
// sequence of the requested geometry and times each section with CUDA events,
// unsynchronised except at the mark boundaries, over N repetitions. Also runs
// the dense reference (one SDPA / sage call over the whole pack) for the
// per-block baseline the branch has to beat.
//
//   ./build/vdn_bench [--frames F] [--gh H] [--gw W] [--text T] [--audio A]
//                     [--reps N] [--no-sage]
//
// Defaults are the 704x416 / 5 s bench clip: F=37, grid 13x22 (L=286),
// text 40, audio 414 -> S = 40 + 414 + 37*286 = 11036 (the daemon's 13044
// includes 2 keyframe frames of conditioning rows; pass --cond 2 for that).
#include "foxburrow/h3_vdn.hpp"
#include "foxburrow/sage_attention.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cstdio>
#include <cstring>
#include <string>

using namespace foxburrow;

namespace {
double ms_between(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}
}  // namespace

int main(int argc, char** argv) {
    int64_t F = 37, gh = 13, gw = 22, text = 40, audio = 414, cond = 2;
    int reps = 10;
    bool sage = true;
    for (int i = 1; i < argc; ++i) {
        auto next = [&](int64_t& v) { if (i + 1 < argc) v = std::atoll(argv[++i]); };
        if (!std::strcmp(argv[i], "--frames")) next(F);
        else if (!std::strcmp(argv[i], "--gh")) next(gh);
        else if (!std::strcmp(argv[i], "--gw")) next(gw);
        else if (!std::strcmp(argv[i], "--text")) next(text);
        else if (!std::strcmp(argv[i], "--audio")) next(audio);
        else if (!std::strcmp(argv[i], "--cond")) next(cond);
        else if (!std::strcmp(argv[i], "--reps")) { int64_t r; next(r); reps = static_cast<int>(r); }
        else if (!std::strcmp(argv[i], "--no-sage")) sage = false;
    }
    runtime_tuning().h3_sage = sage;
    const int64_t hidden = 5376, H = 56, d = 128, C = H * d, L = gh * gw;
    const int64_t vs = text + cond * L + audio, S = vs + F * L;
    auto dev = torch::Device(torch::kCUDA, 0);
    auto bf = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    torch::manual_seed(1);

    H3VdnBranch br(hidden, static_cast<int>(H), d);
    br->softmax_gate_w = torch::randn({H, hidden}, bf) * 0.02;
    br->softmax_gate_b = torch::full({H}, 4.6, bf);   // sigmoid ~0.99
    br->to_out_linear_w = torch::randn({hidden, C}, bf) * 0.01;
    br->alpha_down_w = torch::randn({d, hidden}, bf) * 0.02;
    br->alpha_up_w = torch::randn({C, d}, bf) * 0.05;
    br->alpha_A_log = torch::log(torch::empty({H}, f32).uniform_(1, 16));
    br->alpha_dt_bias = torch::randn({C}, f32) * 0.5;
    br->beta_w = torch::randn({H, hidden}, bf) * 0.02;
    br->gate_down_w = torch::randn({d, hidden}, bf) * 0.02;
    br->gate_up_w = torch::randn({C, d}, bf) * 0.05;
    br->gate_up_b = torch::zeros({C}, bf);
    br->norm_w = torch::ones({d}, bf);
    br->k_sp_w = torch::randn({C, 1, 5, 5}, bf) * 0.2;
    br->k_tm_w = torch::randn({C, 1, 5}, bf) * 0.45;
    br->v_sp_w = torch::randn({C, 1, 5, 5}, bf) * 0.2;
    br->v_tm_w = torch::randn({C, 1, 5}, bf) * 0.45;

    H3VdnCtx ctx;
    ctx.enabled = true;
    ctx.text_len = text; ctx.video_start = vs; ctx.num_frames = F;
    ctx.tokens_per_frame = L; ctx.grid_h = gh; ctx.grid_w = gw;
    ctx.profile = true;

    auto x = torch::randn({S, hidden}, bf);
    auto q = torch::randn({S, H, d}, bf), k = torch::randn({S, H, d}, bf), v = torch::randn({S, H, d}, bf);
    auto qr = torch::randn({S, H, d}, bf), kr = torch::randn({S, H, d}, bf), vr = torch::randn({S, H, d}, bf);

    std::printf("geometry: S=%lld (text %lld, cond %lld, audio %lld, video %lldx%lld) sage=%d reps=%d\n",
                (long long)S, (long long)text, (long long)(cond * L), (long long)audio,
                (long long)F, (long long)L, sage ? 1 : 0, reps);

    // warm-up (kernel selection, cuBLAS handles)
    (void)br->forward(x, q, k, v, qr, kr, vr, ctx);
    torch::cuda::synchronize();
    for (auto& t : ctx.section_ms) t = 0.0;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    // Dense reference: what the block's attention costs today.
    {
        auto qT = q.transpose(0, 1).unsqueeze(0).contiguous();
        auto kT = k.transpose(0, 1).unsqueeze(0).contiguous();
        auto vT = v.transpose(0, 1).unsqueeze(0).contiguous();
        (void)(sage ? sage_attn_fp8(qT, kT, vT) : at::scaled_dot_product_attention(qT, kT, vT));
        torch::cuda::synchronize();
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r)
            (void)(sage ? sage_attn_fp8(qT, kT, vT) : at::scaled_dot_product_attention(qT, kT, vT));
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        std::printf("dense attention (%s), whole pack: %.2f ms/call\n",
                    sage ? "sage2++" : "sdpa", ms_between(e0, e1) / reps);
    }
    // Hybrid, unsynchronised wall (profile off) then synchronised attribution.
    ctx.profile = false;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) (void)br->forward(x, q, k, v, qr, kr, vr, ctx);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    std::printf("hybrid forward, unsynchronised: %.2f ms/call\n", ms_between(e0, e1) / reps);

    ctx.profile = true;
    for (int r = 0; r < reps; ++r) (void)br->forward(x, q, k, v, qr, kr, vr, ctx);
    double total = 0.0;
    for (int s = 0; s < H3VdnCtx::kWinDense; ++s) total += ctx.section_ms[s];   // sub-sections excluded
    std::printf("hybrid forward, section attribution (synchronised, %.2f ms/call total):\n", total / reps);
    for (int s = 0; s < H3VdnCtx::kSections; ++s)
        std::printf("  %-20s %8.2f ms  (%4.1f%%)\n", H3VdnCtx::section_name(s),
                    ctx.section_ms[s] / reps, 100.0 * ctx.section_ms[s] / total);
    return 0;
}
