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

#include "foxburrow/card_lock.hpp"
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
// How near, relative to the sums it is judged against, a decision must come
// for rounding to turn it: the card's sums are double, as the host's, and
// differ only by its exponentials' last bits, a few ulps a term over up to
// k terms; 1e-12 (about 4,500 ulps) leaves a wide margin, and is still far
// below any real gap between candidates' sums.
constexpr double kRounding = 1e-12;

bool near(double a, double b) { return std::abs(a - b) <= kRounding * std::max({std::abs(a), std::abs(b), 1e-300}); }

// emit()'s pick among the first n candidates: the uniform times their sum,
// the first with any probability where the running sum passes it, else the
// last such; with the target and the pick's two edges, the sum before it
// (below it, the live candidate before it is picked) and the sum through
// it (past it, the next live one), for `explains` to judge.
struct Pick {
    std::int64_t pick = 0, prefix = 0;
    double target = 0, lower = 0, upper = 0;   // the target, and the pick's edges: the sums before and through it
};

Pick pick_in(const std::vector<double>& pr, std::int64_t n, double u) {
    double kept = 0;
    for (std::int64_t i = 0; i < n; ++i) kept += pr[static_cast<std::size_t>(i)];
    const double target = u * kept;
    double acc = 0, below = 0;
    Pick p;
    p.prefix = n;
    for (std::int64_t i = 0; i < n; ++i) {
        if (pr[static_cast<std::size_t>(i)] <= 0) continue;
        p.pick = i;
        below = acc;
        acc += pr[static_cast<std::size_t>(i)];
        if (target < acc) break;
    }
    p.target = target;
    p.lower = below;
    p.upper = acc;
    return p;
}

struct Expected {
    std::vector<float> values;
    std::vector<std::int64_t> indices;
    std::vector<double> pr;
    std::int64_t token = -1;
    Pick pick;
    // The picks a prefix one shorter or longer makes, where top_p's decision
    // was that near.
    std::vector<Pick> cutoff;
};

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
    e.pick = pick_in(pr, n, u);
    e.token = e.indices[static_cast<std::size_t>(e.pick.pick)];
    // The prefix's two decisions that rounding could turn: the last
    // candidate taken (its sum before it just short of top_p), and the stop
    // (the sum just past it).
    if (n >= 2 && near(before_last, top_p)) e.cutoff.push_back(pick_in(pr, n - 1, u));
    if (n < k && near(kept, top_p)) e.cutoff.push_back(pick_in(pr, n + 1, u));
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
        // (a pick, or the live candidate across whichever of its edges the
        // target fell within rounding of, inside its prefix)
        const auto explains = [&](const Pick& h, std::int64_t p) {
            if (p == h.pick) return true;
            std::int64_t before = h.pick - 1, after = h.pick + 1;
            while (before >= 0 && !live(before)) --before;
            while (after < h.prefix && !live(after)) ++after;
            return (near(h.target, h.lower) && p == before) || (near(h.target, h.upper) && after < h.prefix && p == after);
        };
        const bool own_token = pick >= 0 && pick < k && token == indices[r][pick].item<std::int64_t>() && live(pick);
        bool explained = explains(e.pick, pick);
        for (const auto& alt : e.cutoff) explained = explained || explains(alt, pick);
        const bool at_edge = pick != e.pick.pick && own_token && explained;
        const bool row_ok = same && ((token == e.token && pick == e.pick.pick) || at_edge);
        ok = ok && row_ok;
        std::cout << name << ", row " << r << ", k " << k << ": candidates " << (same ? "the same" : "DIFFER") << ", pick "
                  << pick << " (token " << token << ") against " << e.pick.pick << " (" << e.token << ")"
                  << (at_edge ? " (at a candidate's edge: rounding)" : "") << (row_ok ? "" : "  FAILED") << "\n";
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::stoi(argv[1]) : 0;
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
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
