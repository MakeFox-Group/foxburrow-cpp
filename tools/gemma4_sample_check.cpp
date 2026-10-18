// gemma4_sample_check — the batched sampler's top-k kernels
// (gemma4_sample.hpp) against the host: rows of the model's vocabulary,
// random, with runs of equal values, all equal, signed zeros, and
// grammar-masked (fewer allowed tokens than k, and more), k from 1 to
// kTopkMaxK, mixed temperatures, top_p and uniforms; then a vocabulary with
// a short last slice (fewer tokens there than k) and a small kmax (the
// merge's candidates fewer than its block's keys). The same candidates in
// the same order (equal values: the lower token first), the same values,
// and the same pick as emit() makes from them (a pick may differ only where
// the uniform falls within rounding of a candidate's edge: the card's
// exponentials are not the host's to the last bit). Then the kernels' time
// on the card against torch::topk's (with the scaling before it, as the old
// path ran it), at 1, 4 and 32 rows.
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
const float kInf = std::numeric_limits<float>::infinity();

struct Expected {
    std::vector<float> values;
    std::vector<std::int64_t> indices;
    std::vector<double> pr;
    std::int64_t token = -1, pick = -1;
    double edge = 1;                   // how near the uniform's target fell to a candidate's edge
    std::int64_t prefix = 0;           // the candidates top_p kept
    // The picks a prefix one shorter or longer makes, where top_p's decision
    // was that near: the pick, its prefix's length, and how near its target
    // fell to an edge.
    struct Alternative {
        std::int64_t pick, prefix;
        double edge;
    };
    std::vector<Alternative> cutoff;
};

// emit()'s pick among the first n candidates: the uniform times their sum,
// the first with any probability where the running sum passes it, else the
// last such (`edge`: how near the running sums came to the target).
std::int64_t pick_in(const std::vector<double>& pr, std::int64_t n, double u, double* edge) {
    double kept = 0;
    for (std::int64_t i = 0; i < n; ++i) kept += pr[static_cast<std::size_t>(i)];
    const double target = u * kept;
    double acc = 0;
    std::int64_t pick = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        if (pr[static_cast<std::size_t>(i)] <= 0) continue;
        pick = i;
        acc += pr[static_cast<std::size_t>(i)];
        if (edge) *edge = std::min(*edge, std::abs(acc - target));
        if (target < acc) break;
    }
    return pick;
}

// The host's draw of one row: the scaled row, its k largest (equal ones by
// the lower token), and emit()'s pick among them.
Expected reference(const float* row, std::int64_t vocab, float inverse_temperature, std::int64_t k, double top_p,
                   double u) {
    std::vector<float> scaled(static_cast<std::size_t>(vocab));
    for (std::int64_t i = 0; i < vocab; ++i) scaled[static_cast<std::size_t>(i)] = row[i] * inverse_temperature;
    std::vector<std::int64_t> order(static_cast<std::size_t>(vocab));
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
        if (e.values[static_cast<std::size_t>(i)] == -kInf) continue;
        pr[static_cast<std::size_t>(i)] = std::exp(static_cast<double>(e.values[static_cast<std::size_t>(i)])
                                                   - static_cast<double>(e.values[0]));
        z += pr[static_cast<std::size_t>(i)];
    }
    for (auto& x : pr) x /= z;
    double kept = 0, before_last = 0;
    std::int64_t n = 0;
    while (n < k && (n == 0 || kept < top_p)) {
        before_last = kept;
        kept += pr[static_cast<std::size_t>(n++)];
    }
    e.pr = pr;
    e.prefix = n;
    e.pick = pick_in(pr, n, u, &e.edge);
    e.token = e.indices[static_cast<std::size_t>(e.pick)];
    // The prefix's two decisions that rounding could turn: the last
    // candidate taken (its sum before it just short of top_p), and the stop
    // (the sum just past it).
    const auto alternative = [&](std::int64_t m) {
        double edge = 1;
        const auto pick = pick_in(pr, m, u, &edge);
        e.cutoff.push_back({pick, m, edge});
    };
    if (n >= 2 && std::abs(before_last - top_p) < 1e-12) alternative(n - 1);
    if (n < k && std::abs(kept - top_p) < 1e-12) alternative(n + 1);
    return e;
}

// One draw of `logits` (host, fp32 [S, V]) on the card against the host's.
bool check(const std::string& name, const torch::Tensor& logits, const std::vector<std::int64_t>& ks,
           const std::vector<float>& inverse, const std::vector<double>& top_p, const std::vector<double>& u,
           std::int64_t kmax, const torch::Device& device) {
    const auto S = logits.size(0), V = logits.size(1);
    const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
    const auto draw = topk_sample(logits.to(device), torch::tensor(inverse).to(device), torch::tensor(ks).to(device),
                                  torch::tensor(top_p, f64).to(device), torch::tensor(u, f64).to(device), kmax);
    const auto values = draw.values.cpu(), indices = draw.indices.cpu(), tokens = draw.tokens.cpu(), picks = draw.picks.cpu();
    bool ok = true;
    for (std::int64_t r = 0; r < S; ++r) {
        const auto k = ks[static_cast<std::size_t>(r)];
        const auto e = reference(logits[r].data_ptr<float>(), V, inverse[static_cast<std::size_t>(r)], k,
                                 top_p[static_cast<std::size_t>(r)], u[static_cast<std::size_t>(r)]);
        bool same = true;
        for (std::int64_t i = 0; i < kmax; ++i) {
            const auto v = values[r][i].item<float>();
            const auto ix = indices[r][i].item<std::int64_t>();
            same = same && (i < k ? v == e.values[static_cast<std::size_t>(i)] && ix == e.indices[static_cast<std::size_t>(i)]
                                  : v == -kInf && ix == 0);
        }
        const auto token = tokens[r].item<std::int64_t>(), pick = picks[r].item<std::int64_t>();
        // A pick that differs is rounding only where the host's sums came
        // within it of a decision: at a candidate's edge, the live candidate
        // just before or after the host's; at the top_p cutoff, the pick of
        // the prefix one shorter or longer. Its token is still its candidate's.
        // (each alternative prefix's pick, or its live neighbour where its
        // own target fell within rounding of an edge too)
        const auto live = [&](std::int64_t i) { return i >= 0 && i < k && e.pr[static_cast<std::size_t>(i)] > 0; };
        // (the live candidate before or after `of` within a prefix of `m`)
        const auto next_to = [&](std::int64_t of, std::int64_t p, std::int64_t m) {
            std::int64_t before = of - 1, after = of + 1;
            while (before >= 0 && !live(before)) --before;
            while (after < m && !live(after)) ++after;
            return p == before || (p == after && after < m);
        };
        const bool own_token = pick >= 0 && pick < k && token == indices[r][pick].item<std::int64_t>() && live(pick);
        bool explained = e.edge < 1e-12 && next_to(e.pick, pick, e.prefix);
        for (const auto& alt : e.cutoff)
            explained = explained || pick == alt.pick || (alt.edge < 1e-12 && next_to(alt.pick, pick, alt.prefix));
        const bool at_edge = pick != e.pick && own_token && explained;
        const bool row_ok = same && ((token == e.token && pick == e.pick) || at_edge);
        ok = ok && row_ok;
        std::cout << name << ", row " << r << ", k " << k << ": candidates " << (same ? "the same" : "DIFFER") << ", pick "
                  << pick << " (token " << token << ") against " << e.pick << " (" << e.token << ")"
                  << (at_edge ? " (at a candidate's edge: rounding)" : "") << (row_ok ? "" : "  FAILED") << "\n";
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::stoi(argv[1]) : 0;
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    const c10::cuda::CUDAGuard guard(device);
    torch::NoGradGuard no_grad;
    torch::manual_seed(1);
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double temperatures[] = {0.7, 1.0, 1.3, 0.2, 2.0, 0.9};
    const double top_ps[] = {0.9, 1.0, 0.5, 0.95, 0.0, 0.8};
    // Each row's temperature, top_p and uniform.
    auto knobs = [&](std::int64_t S, std::vector<float>& inverse, std::vector<double>& top_p, std::vector<double>& u) {
        for (std::int64_t r = 0; r < S; ++r) {
            inverse.push_back(1.f / static_cast<float>(temperatures[r % 6]));
            top_p.push_back(top_ps[(r / 2) % 6]);
            u.push_back(uniform(rng));
        }
    };
    // Row r masked: -inf except `allowed` random tokens.
    auto mask = [](torch::Tensor& logits, std::int64_t r, std::int64_t allowed) {
        const auto V = logits.size(1);
        auto keep = torch::randperm(V).narrow(0, 0, allowed);
        auto row = torch::full({V}, -kInf);
        row.index_put_({keep}, logits[r].index_select(0, keep));
        logits[r] = row;
    };
    bool ok = true;

    {
        // The vocabulary: random rows; runs of equal values (quarter and half
        // steps); every value equal; signed zeros competing for the last
        // places; masked rows of 10 tokens (k 64) and 300 (k 256).
        const std::vector<std::int64_t> ks = {1, 2, 7, 16, 40, 64, 100, 128, 200, 255, 256, 64, 64, 3, 50, 256, 20, 64, 7};
        const auto S = static_cast<std::int64_t>(ks.size());
        auto logits = torch::randn({S, kVocab}) * 3.f;
        logits[1] = (logits[1] * 4.f).round() / 4.f;
        logits[11] = (logits[11] * 2.f).round() / 2.f;
        logits[2].fill_(0.5f);
        // (row 18: zeros, the first half -0.0 but tokens 1 and 3, below three
        // positive ones: the lowest tokens are the zeros taken, whatever
        // their sign, within a slice and between slices)
        const auto i64 = torch::TensorOptions().dtype(torch::kInt64);
        logits[18].fill_(0.f);
        logits[18].narrow(0, 0, kVocab / 2).copy_(torch::full({kVocab / 2}, -0.f));
        logits[18].index_put_({torch::tensor({1, 3}, i64)}, 0.f);
        logits[18].index_put_({torch::tensor({9, 20, 31}, i64)}, torch::tensor({1.f, 2.f, 3.f}));
        mask(logits, 12, 10);
        mask(logits, 15, 300);
        std::vector<float> inverse;
        std::vector<double> top_p, u;
        knobs(S, inverse, top_p, u);
        ok = check("vocabulary", logits, ks, inverse, top_p, u, *std::max_element(ks.begin(), ks.end()), device) && ok;
    }
    {
        // A short last slice: 37 tokens past the last whole 8,192, fewer than
        // k (there every token is taken), the best among them in some rows.
        // (33 slices: k to 200, the merge's candidates within its block)
        constexpr std::int64_t V = kVocab + 37;
        const std::vector<std::int64_t> ks = {200, 64, 1, 200, 40};
        const auto S = static_cast<std::int64_t>(ks.size());
        auto logits = torch::randn({S, V});
        logits[1].narrow(0, kVocab, 37).add_(10.f);
        logits[2][V - 1] = 50.f;
        // (row 3: masked to 30 tokens, then its last slice's 37 all allowed:
        // 67 or so finite tokens against k 200)
        mask(logits, 3, 30);
        logits[3].narrow(0, kVocab, 37).copy_(torch::randn({37}));
        std::vector<float> inverse;
        std::vector<double> top_p, u;
        knobs(S, inverse, top_p, u);
        ok = check("short last slice", logits, ks, inverse, top_p, u, 200, device) && ok;
    }
    {
        // kmax 64: the merge reads fewer candidates than its block holds.
        const std::vector<std::int64_t> ks = {1, 16, 64, 64, 33};
        const auto S = static_cast<std::int64_t>(ks.size());
        auto logits = torch::randn({S, kVocab}) * 2.f;
        logits[3] = (logits[3] * 4.f).round() / 4.f;
        mask(logits, 4, 20);
        std::vector<float> inverse;
        std::vector<double> top_p, u;
        knobs(S, inverse, top_p, u);
        ok = check("kmax 64", logits, ks, inverse, top_p, u, 64, device) && ok;
    }

    // Time: the kernels against torch::topk with its scaling before it (the
    // old path also ran about fifteen small kernels after it), k 64.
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
        std::cout << rows << " rows: " << ours << " us the kernels, " << torch_topk << " us torch::topk and its scaling\n";
    }
    std::cout << (ok ? "ok" : "FAILED") << "\n";
    return ok ? 0 : 1;
}
