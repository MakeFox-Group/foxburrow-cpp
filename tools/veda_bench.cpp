// veda_bench — correctness check and micro-benchmark for Veda sparse attention
// (h3_veda.hpp) on a synthetic packed H3 sequence of a chosen geometry.
//
//   ./build/veda_bench --predictor FILE [--frames T] [--gh H] [--gw W]
//                      [--text N] [--cond K] [--audio A] [--reps N]
//                      [--sparsity PCT | --tiles N] [--check] [--profile]
//                      [--device N]
//
// The token grid is (T, H, W) = latent frames x pixels/32 x pixels/32. The
// defaults are the production 704x416 / 5 s clip: T=37, 13x22, 40 text rows,
// 2 keyframes of conditioning rows, 414 audio rows.
//
//   --check    compares the sparse kernel against exact fp32 block-sparse
//              attention over the same selection, and the whole engine at
//              "keep everything" against dense attention. Small grids only:
//              the fp32 reference is quadratic in memory.
//   default    times one dense attention (the SageAttention2++ kernel the
//              daemon runs, and FP4 where the card has it) against one Veda
//              attention per DiT block, over all 50 blocks of the plan.
//
// Synthetic q / k say nothing about quality: random keys have no attention
// concentration, which is the property sparse attention relies on. This tool
// answers "is the kernel right" and "how long does it take", nothing else.
// Run it with the daemon stopped: the daemon holds the card's memory.
#include "foxburrow/card_lock.hpp"
#include "foxburrow/h3_veda.hpp"
#include "foxburrow/sage3.hpp"
#include "foxburrow/stage_resource_plan.hpp"

#include "fused/fused.h"
#include "qattn/attn_cuda_sm89.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

using namespace foxburrow;

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
double time_ms(int reps, F&& f) {
    f();   // warm: kernel load, allocator pools
    torch::cuda::synchronize();
    const double start = now_ms();
    for (int i = 0; i < reps; ++i) f();
    torch::cuda::synchronize();
    return (now_ms() - start) / reps;
}

// The dense SageAttention2++ path of sage_attn_fp8, without the daemon's stage
// plan (this tool has none): q, k, v [1, H, S, D].
torch::Tensor dense_sage(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v) {
    constexpr int kLayout = 1, kGran = 2, BLKQ = 128, WARPQ = 32, BLKK = 64;
    const int64_t b = q.size(0), h = q.size(1), s = q.size(2), d = q.size(3);
    const auto f32 = q.options().dtype(torch::kFloat32);
    auto km = k.mean(2, false);
    auto q8 = torch::empty(q.sizes(), q.options().dtype(torch::kInt8));
    auto k8 = torch::empty(k.sizes(), k.options().dtype(torch::kInt8));
    auto qs = torch::empty({b, h, ((s + BLKQ - 1) / BLKQ) * (BLKQ / WARPQ)}, f32);
    auto ks = torch::empty({b, h, (s + BLKK - 1) / BLKK}, f32);
    quant_per_warp_int8_cuda(q, q8, qs, BLKQ, WARPQ, kLayout);
    quant_per_block_int8_fuse_sub_mean_cuda(k, km, k8, ks, BLKK, kLayout);
    const int64_t padded = ((s + 63) / 64) * 64;
    auto vt = torch::empty({b, h, d, padded}, v.options());
    transpose_pad_permute_cuda(v, vt, kLayout);
    auto v8 = torch::empty(vt.sizes(), v.options().dtype(torch::kFloat8_e4m3fn));
    auto vs = torch::empty({b, h, d}, f32);
    scale_fuse_quant_cuda(vt, v8, vs, static_cast<int>(s), 2.25f, kLayout);
    auto o = torch::empty(q.sizes(), q.options());
    qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(q8, k8, v8, o, qs, ks, vs, kLayout, 0, kGran,
                                                      static_cast<float>(1.0 / std::sqrt(static_cast<double>(d))), 0);
    return o;
}

double relative_error(const torch::Tensor& got, const torch::Tensor& want) {
    const auto g = got.to(torch::kFloat32), w = want.to(torch::kFloat32);
    return at::linalg_vector_norm(g - w).item<double>() / std::max(at::linalg_vector_norm(w).item<double>(), 1e-20);
}

}  // namespace

int main(int argc, char** argv) {
    std::string predictor;
    int64_t frames = 37, gh = 13, gw = 22, text = 40, cond = 2, audio = 414;
    int reps = 3, device_index = 0;
    double sparsity = -1.0, tiles = -1.0;
    bool check = false, profile = false;
    for (int i = 1; i < argc; ++i) {
        const auto is = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        const auto value = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", argv[i]); std::exit(2); }
            return argv[++i];
        };
        if (is("--predictor")) predictor = value();
        else if (is("--frames")) frames = std::atoll(value());
        else if (is("--gh")) gh = std::atoll(value());
        else if (is("--gw")) gw = std::atoll(value());
        else if (is("--text")) text = std::atoll(value());
        else if (is("--cond")) cond = std::atoll(value());
        else if (is("--audio")) audio = std::atoll(value());
        else if (is("--reps")) reps = std::atoi(value());
        else if (is("--device")) device_index = std::atoi(value());
        else if (is("--sparsity")) sparsity = std::atof(value());
        else if (is("--tiles")) tiles = std::atof(value());
        else if (is("--check")) check = true;
        else if (is("--profile")) profile = true;
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (predictor.empty()) { std::fprintf(stderr, "--predictor FILE is required\n"); return 2; }
    if (!torch::cuda::is_available()) { std::fprintf(stderr, "no CUDA device\n"); return 1; }
    const torch::Device device(torch::kCUDA, static_cast<torch::DeviceIndex>(device_index));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
    const c10::cuda::CUDAGuard guard(device);
    torch::NoGradGuard no_grad;
    {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, device_index) == cudaSuccess)
            std::printf("device %d: %s (sm_%d%d)\n", device_index, properties.name, properties.major, properties.minor);
    }

    const auto bundle = VedaBundle::load(predictor, device);
    std::printf("predictor: %d layers x %d heads x %lld, trained %s (reference %s), %zu plans, %.0f MiB on the card\n",
                bundle->num_layers, bundle->num_heads, static_cast<long long>(bundle->head_dim),
                bundle->generated.str().c_str(), bundle->reference.str().c_str(), bundle->plans.size(),
                static_cast<double>(bundle->device_bytes()) / 1048576.0);

    // text | keyframe conditioning | audio | video, as the pipeline packs it.
    const int64_t frame_rows = gh * gw;
    const int64_t cond_rows = cond * frame_rows, video_rows = frames * frame_rows;
    const int64_t seq_len = text + cond_rows + audio + video_rows;
    const int heads = bundle->num_heads;
    const int64_t dim = bundle->head_dim;

    H3VedaCtx ctx;
    ctx.enabled = true;
    ctx.bundle = bundle;
    ctx.spec.seq_len = seq_len;
    ctx.spec.target = {text + cond_rows + audio, {frames, gh, gw}};
    if (cond > 0) ctx.spec.references.push_back({text, {cond, gh, gw}});
    ctx.choice = bundle->select(ctx.spec.target.grid);
    ctx.generated = bundle->generated;
    ctx.reference = bundle->reference;
    if (sparsity >= 0.0) { ctx.generated = {false, 1.0 - sparsity / 100.0}; ctx.reference = ctx.generated; }
    if (tiles > 0.0) { ctx.generated = {true, tiles}; ctx.reference = ctx.generated; }
    ctx.profile = profile;
    std::printf("sequence: S=%lld (text %lld, cond %lld, audio %lld, video %lld = %lldx%lldx%lld), plan %s: %s\n",
                static_cast<long long>(seq_len), static_cast<long long>(text), static_cast<long long>(cond_rows),
                static_cast<long long>(audio), static_cast<long long>(video_rows), static_cast<long long>(frames),
                static_cast<long long>(gh), static_cast<long long>(gw), ctx.choice.plan.name.c_str(), ctx.choice.how.c_str());
    std::printf("budget: generated %s, reference %s\n", ctx.generated.str().c_str(), ctx.reference.str().c_str());

    // q / k as the attention sees them after QK-RMSNorm (unit RMS per head row).
    const auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    torch::manual_seed(1234);
    const auto unit = [&](torch::Tensor x) {
        return (x / x.to(torch::kFloat32).pow(2).mean(-1, true).sqrt()).to(torch::kBFloat16);
    };
    const auto q = unit(torch::randn({seq_len, heads, dim}, options.dtype(torch::kFloat32)));
    const auto k = unit(torch::randn({seq_len, heads, dim}, options.dtype(torch::kFloat32)));
    const auto v = torch::randn({seq_len, heads, dim}, options);
    H3VedaScope scope(&ctx);
    // The attention paths take planned reductions; this tool has no stage, so
    // it commits a plan that grants them whatever staging they ask.
    auto granted = std::make_shared<StageResourcePlan>();
    granted->complete = true;
    granted->library_workspace_bytes = std::size_t{8} << 30;
    const StageResourcePlanScope plan_scope(granted);

    if (check) {
        // 1. The kernel against exact fp32 attention over the SAME selection.
        double worst = 0.0;
        for (const int layer : {0, bundle->num_layers / 2, bundle->num_layers - 1}) {
            ctx.layer = layer;
            for (const auto& group : ctx.groups_for(layer, device)) {
                const auto& layout = ctx.layout_for(group.shape, device);
                const auto one = group.heads.narrow(0, 0, 1);   // one head keeps the fp32 reference small
                const auto q_t = veda_gather_tiles(q, layout, one), k_t = veda_gather_tiles(k, layout, one);
                const auto v_t = veda_gather_tiles(v, layout, one);
                const auto scores = veda_tile_logits(veda_pool_video_tiles(q_t, layout), veda_pool_video_tiles(k_t, layout),
                                                     bundle->proj_q[static_cast<std::size_t>(layer)].index_select(0, one),
                                                     bundle->proj_k[static_cast<std::size_t>(layer)].index_select(0, one));
                const auto selection = veda_select(scores, layout, ctx.generated, ctx.reference);
                const auto got = veda_sparse_attention(q_t, k_t, v_t, selection, layout);
                const auto want = veda_reference_attention(q_t, k_t, v_t, selection, layout);
                // Padding slots carry nothing: compare the real rows.
                const auto real = (layout.scatter_index < layout.seq_len).to(torch::kFloat32).view({-1, 1, 1});
                const double error = relative_error(got.to(torch::kFloat32) * real, want);
                const double kept = selection.kept / static_cast<double>(layout.n_video_tiles * layout.n_video_tiles);
                std::printf("check layer %2d shape %-6s: %lld video + %lld global tiles, kept %.1f%% of video pairs, "
                            "kernel vs exact fp32 = %.3f%%\n", layer, group.shape.str().c_str(),
                            static_cast<long long>(layout.n_video_tiles), static_cast<long long>(layout.n_global_tiles),
                            100.0 * kept, 100.0 * error);
                worst = std::max(worst, error);
            }
        }
        // 2. The whole engine keeping everything against dense attention.
        H3VedaCtx all = ctx;
        all.generated = {false, 1.0}; all.reference = {false, 1.0};
        all.layouts.clear(); all.kept_pairs = 0.0;
        all.layer = 0;
        const auto engine = h3_veda_attention(q, k, v, all);
        const auto qT = q.transpose(0, 1).unsqueeze(0).contiguous(), kT = k.transpose(0, 1).unsqueeze(0).contiguous();
        const auto vT = v.transpose(0, 1).unsqueeze(0).contiguous();
        const auto exact = at::scaled_dot_product_attention(qT.to(torch::kFloat32), kT.to(torch::kFloat32), vT.to(torch::kFloat32))
                               .squeeze(0).transpose(0, 1);
        const auto sage = dense_sage(qT, kT, vT).squeeze(0).transpose(0, 1);
        const double engine_error = relative_error(engine, exact), sage_error = relative_error(sage, exact);
        std::printf("check keep-everything: engine vs dense fp32 = %.3f%%, dense sage vs dense fp32 = %.3f%%\n",
                    100.0 * engine_error, 100.0 * sage_error);
        // The sparse kernel shares the dense kernel's arithmetic, so its error
        // against exact attention has to be of the dense kernel's size.
        const bool ok = worst < 0.05 && engine_error < 0.05 && engine_error < 2.0 * sage_error + 0.005;
        std::printf("%s\n", ok ? "CHECK PASSED" : "CHECK FAILED");
        return ok ? 0 : 1;
    }

    // --- timings -----------------------------------------------------------
    const auto qT = q.transpose(0, 1).unsqueeze(0).contiguous(), kT = k.transpose(0, 1).unsqueeze(0).contiguous();
    const auto vT = v.transpose(0, 1).unsqueeze(0).contiguous();
    const double dense = time_ms(reps, [&] { (void)dense_sage(qT, kT, vT); });
    std::printf("dense sage2++ (INT8/FP8):  %8.2f ms per block\n", dense);
    if (sage3::available(device)) {
        try {
            const double fp4 = time_ms(reps, [&] { (void)sage3::attention(qT, kT, vT); });
            std::printf("dense sage3 (FP4):         %8.2f ms per block\n", fp4);
        } catch (const std::exception& e) {
            std::printf("dense sage3 (FP4):         not runnable here (%s)\n", e.what());
        }
    }
    const auto all_blocks = [&] {
        for (int layer = 0; layer < bundle->num_layers; ++layer) {
            ctx.layer = layer;
            (void)h3_veda_attention(q, k, v, ctx);
        }
    };
    ctx.profile = false;
    const double veda = time_ms(reps, all_blocks) / bundle->num_layers;
    std::printf("veda sparse:               %8.2f ms per block (mean over %d blocks), %.1f%% of full attention computed\n",
                veda, bundle->num_layers, 100.0 * ctx.compute_fraction());
    if (profile) {
        ctx.profile = true;
        for (auto& ms : ctx.section_ms) ms = 0.0;
        all_blocks();
        std::printf("veda sections, synchronised, ms per block:");
        for (int s = 0; s < H3VedaCtx::kSections; ++s)
            std::printf(" %s=%.2f", H3VedaCtx::section_name(s), ctx.section_ms[s] / bundle->num_layers);
        std::printf("\n");
    }
    return 0;
}
