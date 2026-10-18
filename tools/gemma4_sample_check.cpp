// gemma4_sample_check — the batched sampler's top-k kernels
// (gemma4_sample.hpp) against the host: rows of the model's vocabulary,
// random, with runs of equal values, all equal, and grammar-masked (fewer
// allowed tokens than k, and more), k from 1 to kTopkMaxK, mixed
// temperatures, top_p and uniforms. The same candidates in the same order
// (equal values: the lower token first), the same values, and the same
// pick as emit() makes from them. Then the kernels' time on the card
// against torch::topk's alone, at 1, 4 and 32 rows.
//   gemma4_sample_check [cuda index]

#include "foxburrow/gemma4_sample.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace foxburrow::gemma4;

namespace {

constexpr std::int64_t kVocab = 262144;

struct Expected {
    std::vector<float> values;
    std::vector<std::int64_t> indices;
    std::int64_t token = -1, pick = -1;
};

// The host's draw of one row: the scaled row, its k largest (equal ones by
// the lower token), and emit()'s pick among them.
Expected reference(const float* row, float inverse_temperature, std::int64_t k, double top_p, double u) {
    std::vector<float> scaled(static_cast<std::size_t>(kVocab));
    for (std::int64_t i = 0; i < kVocab; ++i) scaled[static_cast<std::size_t>(i)] = row[i] * inverse_temperature;
    std::vector<std::int64_t> order(static_cast<std::size_t>(kVocab));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](std::int64_t a, std::int64_t b) {
        const auto va = scaled[static_cast<std::size_t>(a)], vb = scaled[static_cast<std::size_t>(b)];
        return va > vb || (va == vb && a < b);
    });
    Expected e;
    for (std::int64_t i = 0; i < k; ++i) {
        e.indices.push_back(order[static_cast<std::size_t>(i)]);
        e.values.push_back(scaled[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])]);
    }
    // (emit()'s, line for line)
    std::vector<double> pr(static_cast<std::size_t>(k), 0.0);
    double z = 0;
    for (std::int64_t i = 0; i < k; ++i) {
        if (e.values[static_cast<std::size_t>(i)] == -std::numeric_limits<float>::infinity()) continue;
        pr[static_cast<std::size_t>(i)] = std::exp(static_cast<double>(e.values[static_cast<std::size_t>(i)])
                                                   - static_cast<double>(e.values[0]));
        z += pr[static_cast<std::size_t>(i)];
    }
    for (auto& x : pr) x /= z;
    double kept = 0;
    std::int64_t n = 0;
    while (n < k && (n == 0 || kept < top_p)) kept += pr[static_cast<std::size_t>(n++)];
    const double target = u * kept;
    double acc = 0;
    std::int64_t pick = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (pr[static_cast<std::size_t>(i)] <= 0) continue;
        pick = i;
        acc += pr[static_cast<std::size_t>(i)];
        if (target < acc) break;
    }
    e.pick = pick;
    e.token = e.indices[static_cast<std::size_t>(pick)];
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::stoi(argv[1]) : 0;
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    const c10::cuda::CUDAGuard guard(device);
    torch::NoGradGuard no_grad;
    torch::manual_seed(1);

    const std::vector<std::int64_t> ks = {1, 2, 7, 16, 40, 64, 100, 128, 200, 255, 256, 64, 64, 3, 50, 256, 20, 64};
    const auto S = static_cast<std::int64_t>(ks.size());
    auto logits = torch::randn({S, kVocab}) * 3.f;
    // Runs of equal values (a quarter-step grid), every value equal, and
    // grammar-masked rows: 10 tokens allowed (k 64), 300 (k 256).
    logits[1] = (logits[1] * 4.f).round() / 4.f;
    logits[11] = (logits[11] * 2.f).round() / 2.f;
    logits[2].fill_(0.5f);
    const auto inf = -std::numeric_limits<float>::infinity();
    auto masked = [&](std::int64_t r, std::int64_t allowed) {
        auto keep = torch::randperm(kVocab).narrow(0, 0, allowed);
        auto row = torch::full({kVocab}, inf);
        row.index_put_({keep}, logits[r].index_select(0, keep));
        logits[r] = row;
    };
    masked(12, 10);
    masked(15, 300);
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double temperatures[] = {0.7, 1.0, 1.3, 0.2, 2.0, 0.9};
    const double top_ps[] = {0.9, 1.0, 0.5, 0.95, 0.0, 0.8};
    std::vector<float> inverse;
    std::vector<double> top_p, u;
    for (std::int64_t r = 0; r < S; ++r) {
        inverse.push_back(1.f / static_cast<float>(temperatures[r % 6]));
        top_p.push_back(top_ps[(r / 2) % 6]);
        u.push_back(uniform(rng));
    }
    const auto kmax = *std::max_element(ks.begin(), ks.end());
    const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
    const auto draw = topk_sample(logits.to(device), torch::tensor(inverse).to(device), torch::tensor(ks).to(device),
                                  torch::tensor(top_p, f64).to(device), torch::tensor(u, f64).to(device), kmax);
    const auto values = draw.values.cpu(), indices = draw.indices.cpu(), tokens = draw.tokens.cpu(), picks = draw.picks.cpu();
    bool ok = true;
    for (std::int64_t r = 0; r < S; ++r) {
        const auto k = ks[static_cast<std::size_t>(r)];
        const auto e = reference(logits[r].data_ptr<float>(), inverse[static_cast<std::size_t>(r)], k,
                                 top_p[static_cast<std::size_t>(r)], u[static_cast<std::size_t>(r)]);
        bool same = true;
        for (std::int64_t i = 0; i < kmax; ++i) {
            const auto v = values[r][i].item<float>();
            const auto ix = indices[r][i].item<std::int64_t>();
            same = same && (i < k ? v == e.values[static_cast<std::size_t>(i)] && ix == e.indices[static_cast<std::size_t>(i)]
                                  : v == inf && ix == 0);
        }
        const auto token = tokens[r].item<std::int64_t>(), pick = picks[r].item<std::int64_t>();
        const bool row_ok = same && token == e.token && pick == e.pick;
        ok = ok && row_ok;
        std::cout << "row " << r << ", k " << k << ": candidates " << (same ? "the same" : "DIFFER") << ", pick " << pick
                  << " (token " << token << ") against " << e.pick << " (" << e.token << ")"
                  << (row_ok ? "" : "  FAILED") << "\n";
    }

    // Time: the kernels against torch::topk alone (the old path also ran
    // about fifteen small kernels after it), k 64.
    for (const std::int64_t rows : {1, 4, 32}) {
        const auto x = torch::randn({rows, kVocab}, torch::TensorOptions().device(device));
        const auto it = torch::ones({rows}, torch::TensorOptions().device(device));
        const auto kk = torch::full({rows}, 64, torch::TensorOptions().dtype(torch::kInt64).device(device));
        const auto tp = torch::full({rows}, 0.95, torch::TensorOptions().dtype(torch::kFloat64).device(device));
        const auto uu = torch::full({rows}, 0.5, torch::TensorOptions().dtype(torch::kFloat64).device(device));
        // (the card's time: the runs queued behind a long matmul, so the
        // host's launches are not between them)
        const auto busy = torch::randn({6144, 6144}, torch::TensorOptions().device(device));
        auto time = [&](auto&& fn) {
            for (int i = 0; i < 20; ++i) fn();
            at::cuda::CUDAEvent a(cudaEventDefault), b(cudaEventDefault);
            const auto stream = at::cuda::getCurrentCUDAStream();
            (void)torch::matmul(busy, busy);
            a.record(stream);
            constexpr int kRuns = 20;
            for (int i = 0; i < kRuns; ++i) fn();
            b.record(stream);
            b.synchronize();
            return a.elapsed_time(b) * 1000.0 / kRuns;   // µs
        };
        const double ours = time([&] { (void)topk_sample(x, it, kk, tp, uu, 64); });
        const double torch_topk = time([&] { (void)torch::topk(x * it.unsqueeze(1), 64); });
        std::cout << rows << " rows: " << ours << " us the kernels, " << torch_topk << " us torch::topk alone\n";
    }
    std::cout << (ok ? "ok" : "FAILED") << "\n";
    return ok ? 0 : 1;
}
