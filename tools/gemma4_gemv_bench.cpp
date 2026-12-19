// gemma4_gemv_bench — the decode GEMVs' time and bandwidth on random int4
// weights at the model's shapes, replayed from a CUDA graph as a decode step
// runs them. Each shape cycles through enough weight copies that no launch
// finds its weights in L2. A device copy's rate (bytes read and written) is
// printed first, as the card's practical ceiling.
//
//   gemma4_gemv_bench [cuda index] [shape name, or "name M=4": only that, for a profiler; "" for all;
//                     "overlap": a decode-like step under a prompt read's GEMMs]
//                     [L2 fetch granularity in bytes]

#include "foxburrow/card_lock.hpp"
#include "foxburrow/gemma4_gemv.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace foxburrow::gemma4;

namespace {

constexpr std::int64_t kCycleBytes = 512ll << 20;   // weights a shape cycles through: well past L2
constexpr int kLaunches = 24;                       // launches a graph, at least
constexpr int kReplays = 40;
std::string only;                                   // a shape name given: that shape alone

struct Weights {
    torch::Tensor packed, scales;
};

Weights random_weights(std::int64_t rows, std::int64_t K, const torch::Device& dev) {
    auto opts = torch::TensorOptions().device(dev);
    Weights w;
    w.packed = torch::randint(std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max(),
                              {rows, K / 8}, opts.dtype(torch::kInt32));
    w.scales = (torch::rand({rows, K / 32}, opts.dtype(torch::kFloat32)) * 0.02 + 0.001).to(torch::kBFloat16);
    return w;
}

// Mean microseconds a launch of `launch(i)`, i < launches, a graph of them
// replayed: every copy a shape cycles through is read once a replay.
template <typename F>
double time_graph(F&& launch, int launches = kLaunches) {
    C10_CUDA_CHECK(cudaDeviceSynchronize());   // the inputs, made on the default stream
    auto stream = at::cuda::getStreamFromPool();
    at::cuda::CUDAStreamGuard guard(stream);
    for (int i = 0; i < launches; ++i) launch(i);   // warm: allocations, attributes
    stream.synchronize();
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    for (int i = 0; i < launches; ++i) launch(i);
    graph.capture_end();
    graph.replay();
    stream.synchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, stream.stream());
    for (int r = 0; r < kReplays; ++r) graph.replay();
    cudaEventRecord(b, stream.stream());
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0 * ms / (kReplays * launches);
}

// The shape filter: a name alone takes it at every token count, "name M=4"
// that count only.
bool wanted(const char* name, std::int64_t M) {
    return only.empty() || only == name || only == std::string(name) + " M=" + std::to_string(M);
}

void dense(const char* name, std::int64_t M, std::int64_t N, std::int64_t K, const torch::Device& dev) {
    if (!wanted(name, M)) return;
    const std::int64_t bytes = N * K / 2 + N * (K / 32) * 2;
    const int copies = static_cast<int>(std::max<std::int64_t>(2, kCycleBytes / bytes));
    std::vector<Weights> w;
    for (int c = 0; c < copies; ++c) w.push_back(random_weights(N, K, dev));
    const auto x = torch::randn({M, K}, torch::TensorOptions().device(dev).dtype(torch::kBFloat16));
    const double us = time_graph([&](int i) { (void)int4_gemv(x, w[i % copies].packed, w[i % copies].scales); },
                                 std::max(kLaunches, copies));
    std::printf("%-22s M=%-2lld N=%-6lld K=%-5lld %8.2f us  %6.0f GB/s\n", name, static_cast<long long>(M),
                static_cast<long long>(N), static_cast<long long>(K), us, static_cast<double>(bytes) / us / 1e3);
}

// A bf16 matrix (the heretic o_proj): bf16_gemv against cuBLAS's GEMM, each
// timed, and how far apart their outputs are (bf16 sums in another order:
// a few of bf16's last places at most).
void dense_bf16(const char* name, std::int64_t M, std::int64_t N, std::int64_t K, const torch::Device& dev) {
    if (!wanted(name, M)) return;
    const std::int64_t bytes = N * K * 2;
    const int copies = static_cast<int>(std::max<std::int64_t>(2, kCycleBytes / bytes));
    const auto bf16 = torch::TensorOptions().device(dev).dtype(torch::kBFloat16);
    std::vector<torch::Tensor> w;
    for (int c = 0; c < copies; ++c) w.push_back(torch::randn({N, K}, bf16) * 0.02);
    const auto x = torch::randn({M, K}, bf16);
    const int launches = std::max(kLaunches, copies);
    const double ours = time_graph([&](int i) { (void)bf16_gemv(x, w[static_cast<std::size_t>(i % copies)]); }, launches);
    const double cublas = time_graph([&](int i) { (void)torch::matmul(x, w[static_cast<std::size_t>(i % copies)].t()); }, launches);
    const auto a = bf16_gemv(x, w[0]).to(torch::kFloat32), b = torch::matmul(x, w[0].t()).to(torch::kFloat32);
    const double gap = (a - b).abs().max().item<double>(), scale = b.abs().max().item<double>();
    // (each token's row its own at any width and place: every row alone
    // against it in every window x[s, s + m) of the M tokens holding it)
    std::vector<torch::Tensor> alone;
    for (std::int64_t r = 0; r < M; ++r) alone.push_back(bf16_gemv(x.narrow(0, r, 1), w[0]));
    bool own = true;
    std::string first_difference;
    for (std::int64_t m = 1; m <= M; ++m)
        for (std::int64_t s = 0; s + m <= M; ++s) {
            const auto batch = bf16_gemv(x.narrow(0, s, m), w[0]);
            for (std::int64_t r = 0; r < m; ++r)
                if (!torch::equal(alone[static_cast<std::size_t>(s + r)], batch.narrow(0, r, 1)) && own) {
                    own = false;
                    first_difference = " (token " + std::to_string(s + r) + " in the " + std::to_string(m)
                                     + " from " + std::to_string(s) + ")";
                }
        }
    std::printf("%-22s M=%-2lld N=%-6lld K=%-5lld %8.2f us  %6.0f GB/s (cuBLAS %.2f us); largest difference %.3g of %.3g; "
                "a token's row alone %s\n",
                name, static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K), ours,
                static_cast<double>(bytes) / ours / 1e3, cublas, gap, scale,
                own ? "the same" : ("DIFFERS" + first_difference).c_str());
}

void experts(const char* name, std::int64_t M, std::int64_t E, std::int64_t top_k, std::int64_t H, std::int64_t I,
             const torch::Device& dev) {
    if (!wanted(name, M)) return;
    const Weights gu = random_weights(E * 2 * I, H, dev), dn = random_weights(E * H, I, dev);
    const auto gu_p = gu.packed.view({E, 2 * I, H / 8}), gu_s = gu.scales.view({E, 2 * I, H / 32});
    const auto dn_p = dn.packed.view({E, H, I / 8}), dn_s = dn.scales.view({E, H, I / 32});
    const auto x = torch::randn({M, H}, torch::TensorOptions().device(dev).dtype(torch::kBFloat16));
    std::vector<torch::Tensor> picks;
    for (int i = 0; i < kLaunches; ++i)
        picks.push_back(torch::randperm(E, torch::TensorOptions().device(dev).dtype(torch::kInt64))
                            .slice(0, 0, M * top_k)
                            .view({M, top_k})
                            .contiguous());
    const auto weights = torch::full({M, top_k}, 1.0f / static_cast<float>(top_k),
                                     torch::TensorOptions().device(dev).dtype(torch::kFloat32));
    const double us = time_graph([&](int i) { (void)int4_experts(x, picks[i], weights, gu_p, gu_s, dn_p, dn_s); });
    const std::int64_t bytes = M * top_k * (3 * H * I / 2 + 3 * H * I / 32 * 2);
    std::printf("%-22s M=%-2lld %lld of %lld experts  %8.2f us  %6.0f GB/s\n", name, static_cast<long long>(M),
                static_cast<long long>(top_k), static_cast<long long>(E), us, static_cast<double>(bytes) / us / 1e3);
}

// The experts as a decode step routes them: each token's top_k distinct, the
// tokens free to share experts (randomly, as unrelated conversations do).
// The few-token kernels read an expert's weights once a (token, slot) pair;
// the grouped GEMM (the prompt read's) once an expert. Both timed on the same
// routings, and the distinct experts' bytes counted for each.
void experts_routed(const char* name, std::int64_t M, std::int64_t E, std::int64_t top_k, std::int64_t H, std::int64_t I,
                    const torch::Device& dev) {
    if (!wanted(name, M)) return;
    const Weights gu = random_weights(E * 2 * I, H, dev), dn = random_weights(E * H, I, dev);
    const auto gu_p = gu.packed.view({E, 2 * I, H / 8}), gu_s = gu.scales.view({E, 2 * I, H / 32});
    const auto dn_p = dn.packed.view({E, H, I / 8}), dn_s = dn.scales.view({E, H, I / 32});
    const auto x = torch::randn({M, H}, torch::TensorOptions().device(dev).dtype(torch::kBFloat16));
    std::vector<torch::Tensor> picks;
    double distinct = 0;
    for (int i = 0; i < kLaunches; ++i) {
        std::vector<torch::Tensor> rows;
        for (std::int64_t t = 0; t < M; ++t) rows.push_back(torch::randperm(E, torch::kInt64).slice(0, 0, top_k));
        const auto p = torch::stack(rows).contiguous();
        distinct += static_cast<double>(std::get<0>(at::_unique(p.reshape({-1}))).numel());
        picks.push_back(p.to(dev));
    }
    distinct /= kLaunches;
    const auto weights = torch::full({M, top_k}, 1.0f / static_cast<float>(top_k),
                                     torch::TensorOptions().device(dev).dtype(torch::kFloat32));
    // (in slices of kGemvMaxTokens, as routed_experts runs them below
    // kExpertsTcFrom tokens; the random stacks are as good in any layout)
    const auto by_pair = [&](const torch::Tensor& p) {
        std::vector<torch::Tensor> parts;
        for (std::int64_t r = 0; r < M; r += kGemvMaxTokens) {
            const auto n = std::min(kGemvMaxTokens, M - r);
            parts.push_back(int4_experts(x.narrow(0, r, n), p.narrow(0, r, n).contiguous(),
                                         weights.narrow(0, r, n).contiguous(), gu_p, gu_s, dn_p, dn_s));
        }
        return parts.size() == 1 ? parts[0] : torch::cat(parts, 0);
    };
    // (timed without joining the slices: the kernels' time, as before)
    const double few = time_graph([&](int i) {
        const auto& p = picks[static_cast<std::size_t>(i)];
        for (std::int64_t r = 0; r < M; r += kGemvMaxTokens) {
            const auto n = std::min(kGemvMaxTokens, M - r);
            (void)int4_experts(x.narrow(0, r, n), p.narrow(0, r, n).contiguous(), weights.narrow(0, r, n).contiguous(),
                               gu_p, gu_s, dn_p, dn_s);
        }
    });
    const double grouped = time_graph(
        [&](int i) { (void)int4_experts_grouped(x, picks[static_cast<std::size_t>(i)], weights, gu_p, gu_s, dn_p, dn_s); });
    const double tc = time_graph(
        [&](int i) { (void)int4_experts_tc(x, picks[static_cast<std::size_t>(i)], weights, gu_p, gu_s, dn_p, dn_s); });
    // (the tensor cores' sums in another order: how far from the pair kernels)
    double tc_gap = 0, tc_scale = 0;
    for (int i = 0; i < kLaunches; ++i) {
        const auto want = by_pair(picks[static_cast<std::size_t>(i)]).to(torch::kFloat32);
        const auto got = int4_experts_tc(x, picks[static_cast<std::size_t>(i)], weights, gu_p, gu_s, dn_p, dn_s).to(torch::kFloat32);
        tc_gap = std::max(tc_gap, (got - want).abs().max().item<double>());
        tc_scale = std::max(tc_scale, want.abs().max().item<double>());
    }
    const double bytes = distinct * static_cast<double>(3 * H * I / 2 + 3 * H * I / 32 * 2);
    std::printf("%-22s M=%-2lld %.1f distinct experts  few-token %8.2f us  grouped %8.2f us  tensor cores %8.2f us  "
                "(%4.0f / %4.0f / %4.0f GB/s of distinct bytes); tensor cores within %.3g of %.3g\n",
                name, static_cast<long long>(M), distinct, few, grouped, tc, bytes / few / 1e3, bytes / grouped / 1e3,
                bytes / tc / 1e3, tc_gap, tc_scale);
}

// "overlap" (asked for by name only): a decode-like step (30 layers of the
// 4-token dense GEMVs and experts) on a high-priority stream, timed alone and
// then while a low-priority stream keeps the card busy with large bf16 GEMMs
// (a prompt read's arithmetic): whether its small kernels slip in between
// the big ones' blocks, or wait behind them.
void overlap(const torch::Device& dev) {
    if (only != "overlap") return;
    auto opts = torch::TensorOptions().device(dev);
    const Weights qkv = random_weights(8192, 2816, dev), o = random_weights(2816, 4096, dev),
                  gate_up = random_weights(4224, 2816, dev), down = random_weights(2816, 2112, dev);
    const Weights gu = random_weights(128 * 2 * 704, 2816, dev), dn = random_weights(128 * 2816, 704, dev);
    const auto gu_p = gu.packed.view({128, 2 * 704, 2816 / 8}), gu_s = gu.scales.view({128, 2 * 704, 2816 / 32});
    const auto dn_p = dn.packed.view({128, 2816, 704 / 8}), dn_s = dn.scales.view({128, 2816, 704 / 32});
    const auto x = torch::randn({4, 2816}, opts.dtype(torch::kBFloat16)), xo = torch::randn({4, 4096}, opts.dtype(torch::kBFloat16)),
               xd = torch::randn({4, 2112}, opts.dtype(torch::kBFloat16));
    const auto picks = torch::randperm(128, opts.dtype(torch::kInt64)).slice(0, 0, 32).view({4, 8}).contiguous();
    const auto wts = torch::full({4, 8}, 0.125f, opts.dtype(torch::kFloat32));
    const auto a = torch::randn({4096, 4096}, opts.dtype(torch::kBFloat16)), b = torch::randn({4096, 4096}, opts.dtype(torch::kBFloat16));
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    auto high = at::cuda::getStreamFromPool(true), low = at::cuda::getStreamFromPool(false);
    at::cuda::CUDAGraph graph;
    {
        at::cuda::CUDAStreamGuard guard(high);
        auto layer = [&] {
            (void)int4_gemv(x, qkv.packed, qkv.scales);
            (void)int4_gemv(xo, o.packed, o.scales);
            (void)int4_gemv(x, gate_up.packed, gate_up.scales);
            (void)int4_gemv(xd, down.packed, down.scales);
            (void)int4_experts(x, picks, wts, gu_p, gu_s, dn_p, dn_s);
        };
        for (int l = 0; l < 30; ++l) layer();   // warm
        high.synchronize();
        graph.capture_begin();
        for (int l = 0; l < 30; ++l) layer();
        graph.capture_end();
        graph.replay();
        high.synchronize();
    }
    // Mean milliseconds of `fn`'s `reps` launches on `stream`.
    auto timed = [&](const c10::cuda::CUDAStream& stream, int reps, auto&& fn) {
        at::cuda::CUDAStreamGuard guard(stream);
        cudaEvent_t e0, e1;
        C10_CUDA_CHECK(cudaEventCreate(&e0));
        C10_CUDA_CHECK(cudaEventCreate(&e1));
        C10_CUDA_CHECK(cudaEventRecord(e0, stream.stream()));
        for (int r = 0; r < reps; ++r) fn();
        C10_CUDA_CHECK(cudaEventRecord(e1, stream.stream()));
        C10_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        C10_CUDA_CHECK(cudaEventDestroy(e0));
        C10_CUDA_CHECK(cudaEventDestroy(e1));
        return static_cast<double>(ms) / reps;
    };
    const double alone = timed(high, 20, [&] { graph.replay(); });
    // The load: 16 GEMMs captured as a graph on the low stream (launched
    // one by one, a GEMM's host side outlasted its arithmetic, and the card
    // idled between them).
    at::cuda::CUDAGraph load;
    {
        at::cuda::CUDAStreamGuard guard(low);
        torch::Tensor c = torch::matmul(a, b);
        low.synchronize();
        load.capture_begin();
        for (int i = 0; i < 16; ++i) c = torch::matmul(a, b);
        load.capture_end();
        load.replay();
        low.synchronize();
    }
    const double load_ms = std::max(0.1, timed(low, 5, [&] { load.replay(); }));
    {
        // About a second of it queued, then the step timed beneath it.
        at::cuda::CUDAStreamGuard guard(low);
        for (int i = 0; i < static_cast<int>(1000.0 / load_ms); ++i) load.replay();
    }
    const double loaded = timed(high, 20, [&] { graph.replay(); });
    // (the load outlasted the timing: the low stream still busy after it)
    at::cuda::CUDAEvent marker;
    marker.record(low);
    const bool covered = !marker.query();
    low.synchronize();
    std::printf("a decode-like step: alone %.2f ms; on a high-priority stream under 4096^3 bf16 GEMMs (%.2f ms each, "
                "%.0f TFLOPS, low priority) %.2f ms%s\n", alone, load_ms / 16, 2.0 * 4096.0 * 4096 * 4096 / (load_ms / 16) / 1e9,
                loaded, covered ? "" : " (the load ended inside the timing)");
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::stoi(argv[1]) : 0;
    foxburrow::hold_card_for_tool(index);   // (one process per card, before its first context)
    if (argc > 2) only = argv[2];   // "" leaves every shape
    const torch::Device dev(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    c10::cuda::CUDAGuard device_guard(dev);
    if (argc > 3) {
        // The L2's fetch granularity on a miss (32, 64 or 128 bytes): a hint.
        C10_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, static_cast<std::size_t>(std::stoi(argv[3]))));
        std::size_t granularity = 0;
        C10_CUDA_CHECK(cudaDeviceGetLimit(&granularity, cudaLimitMaxL2FetchGranularity));
        std::printf("L2 fetch granularity %zu bytes\n", granularity);
    }
    torch::manual_seed(1);
    torch::NoGradGuard no_grad;

    if (only.empty()) {
        // A device copy's bytes read and written: the card's practical rate.
        const auto src = torch::empty({kCycleBytes}, torch::TensorOptions().device(dev).dtype(torch::kUInt8));
        const auto dst = torch::empty_like(src);
        const std::int64_t len = kCycleBytes / kLaunches;
        const double us = time_graph([&](int i) {
            C10_CUDA_CHECK(cudaMemcpyAsync(dst.data_ptr<std::uint8_t>() + i * len, src.data_ptr<std::uint8_t>() + i * len,
                                           static_cast<std::size_t>(len), cudaMemcpyDeviceToDevice,
                                           at::cuda::getCurrentCUDAStream()));
        });
        std::printf("%-22s %lld MB a launch   %8.2f us  %6.0f GB/s\n", "copy (ceiling)",
                    static_cast<long long>(len / 1000000), us, 2.0 * static_cast<double>(len) / us / 1e3);
    }
    // Gemma 4 26B-A4B: hidden 2816; sliding q/k/v 16/8/8 heads of 256, global
    // 16/2 heads of 512 (k = v); dense MLP 2112; 128 experts of 704, top 8.
    dense("qkv sliding", 1, 8192, 2816, dev);
    dense("qkv global", 1, 9216, 2816, dev);
    dense("o sliding", 1, 2816, 4096, dev);
    dense("o global", 1, 2816, 8192, dev);
    dense("gate_up dense", 1, 4224, 2816, dev);
    dense("down dense", 1, 2816, 2112, dev);
    dense("lm head", 1, 262144, 2816, dev);
    dense_bf16("o sliding bf16", 1, 2816, 4096, dev);
    dense_bf16("o global bf16", 1, 2816, 8192, dev);
    // (a shape's rows share its name across token counts, as above: "name
    // M=4" picks one)
    dense_bf16("o sliding bf16", 4, 2816, 4096, dev);
    dense_bf16("o global bf16", 4, 2816, 8192, dev);
    experts("experts", 1, 128, 8, 2816, 704, dev);
    dense("qkv sliding", 2, 8192, 2816, dev);
    dense("lm head", 2, 262144, 2816, dev);
    experts("experts", 2, 128, 8, 2816, 704, dev);
    // Four conversations at once (the owner's 3-4 in parallel), distinct
    // experts for every slot: the worst case of the routing.
    dense("qkv sliding", 3, 8192, 2816, dev);
    dense("qkv sliding", 4, 8192, 2816, dev);
    dense("qkv sliding", 9, 8192, 2816, dev);
    dense("qkv sliding", 16, 8192, 2816, dev);
    dense("o sliding", 4, 2816, 4096, dev);
    dense("o global", 4, 2816, 8192, dev);
    dense("gate_up dense", 4, 4224, 2816, dev);
    dense("down dense", 4, 2816, 2112, dev);
    dense("lm head", 4, 262144, 2816, dev);
    dense("lm head", 16, 262144, 2816, dev);
    experts("experts", 4, 128, 8, 2816, 704, dev);
    for (const std::int64_t m : {1, 2, 4, 8, 16, 24, 32, 64})
        experts_routed("experts routed", m, 128, 8, 2816, 704, dev);
    overlap(dev);
    return 0;
}
