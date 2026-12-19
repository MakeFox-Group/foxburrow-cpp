// gemma4_engine_check — the batched, paged engine against the reference
// forward pass on the same prompts: greedy continuations must agree, with
// every prompt in flight at once (prompt chunks and decodes in the same steps).
//
//   gemma4_engine_check <model dir> <cuda index> <greedy tokens> < cases.jsonl
//
// Input: {"ids": [...]} per line (gemma4_forward_check's format). Prints, per
// case, how many greedy tokens agree before the first difference, and the
// engine's throughput.

#include "foxburrow/card_lock.hpp"
#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_chat.hpp"
#include "foxburrow/gemma4_engine.hpp"
#include "foxburrow/gemma4_fused.hpp"
#include "foxburrow/gemma4_gemv.hpp"
#include "foxburrow/gemma4_model.hpp"
#include "foxburrow/gemma4_ops.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string>

using namespace foxburrow::gemma4;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: gemma4_engine_check <model dir> <cuda index> <greedy tokens> < cases.jsonl\n";
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::stoi(argv[2])));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
    const int greedy = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device);

    std::vector<std::vector<std::int32_t>> cases;
    std::string line;
    while (std::getline(std::cin, line))
        if (!line.empty()) cases.push_back(nlohmann::json::parse(line).at("ids").get<std::vector<std::int32_t>>());

    const auto tokenizer = foxburrow::Gemma4Tokenizer::load(dir / "tokenizer.json");
    const auto weights = load_gemma4_weights_direct(dir, device);

    // The dequantise kernel against the op chain it replaced: bit for bit, on
    // a stack of experts and on a slice of the embedding table.
    {
        const auto& L = weights.layers[0];
        const auto& gp = L.experts_gate_up_packed;
        const auto& gs = L.experts_gate_up_scales;
        const auto stack_ok = torch::equal(dequantize_int4(gp.narrow(0, 0, 4), gs.narrow(0, 0, 4)),
                                           dequantize_int4_reference(gp.narrow(0, 0, 4), gs.narrow(0, 0, 4)));
        const auto ep = weights.embed.packed.narrow(0, 1000, 4096), es = weights.embed.scales.narrow(0, 1000, 4096);
        const auto embed_ok = torch::equal(dequantize_int4(ep, es), dequantize_int4_reference(ep, es));
        std::cout << "dequantise kernel vs op chain: experts " << (stack_ok ? "identical" : "DIFFER")
                  << ", embedding " << (embed_ok ? "identical" : "DIFFER") << "\n";
        if (!stack_ok || !embed_ok) return 1;

        // The GEMVs' own dequantisation, value for value: a one-hot input row
        // makes each output one weight times one, so token m one-hot at
        // column k_m must give column k_m of the weights exactly: bf16 output
        // against the dequantise kernel, fp32 output (the LM head's) against
        // scale * (q - 8) in fp32 from the nibbles. Every nibble position of
        // a word (1024 real rows, then 16 rows of one value each: real
        // weights do not hold all sixteen values in every column, these
        // rows make every column hold them), both ends of the row, 1 to 16
        // tokens (each accumulator width), the hidden width and an expert's
        // down width (a part-filled load-ahead pass), and the stacked GEMV's
        // parts against the plain one. (A single product cannot show the
        // summation order; the identical log-probabilities below do.)
        {
            const auto bf16 = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
            bool gemv_ok = true;
            auto check = [&](const torch::Tensor& packed, const torch::Tensor& scales) {
                const std::int64_t words = packed.size(1), K = words * 8;
                std::vector<std::int32_t> every(static_cast<std::size_t>(16 * words));
                for (std::int64_t v = 0; v < 16; ++v)
                    for (std::int64_t i = 0; i < words; ++i)
                        every[static_cast<std::size_t>(v * words + i)] =
                            static_cast<std::int32_t>(static_cast<std::uint32_t>(v) * 0x11111111u);
                const auto synthetic = torch::tensor(every, torch::kInt32).view({16, words}).to(device);
                const auto rp = torch::cat({packed.narrow(0, 0, 1024), synthetic}).contiguous();
                const auto rs = torch::cat({scales.narrow(0, 0, 1024), scales.narrow(0, 0, 16)}).contiguous();
                const auto W = dequantize_int4(rp, rs);
                const auto shifts = torch::arange(0, 32, 4, torch::TensorOptions().device(device).dtype(torch::kInt32));
                const auto q = rp.unsqueeze(-1).bitwise_right_shift(shifts).bitwise_and(0xF).view({rp.size(0), K});
                const auto W32 = (q - 8).to(torch::kFloat32) * rs.to(torch::kFloat32).repeat_interleave(32, 1);
                for (const std::int64_t M : {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{5},
                                             std::int64_t{9}, std::int64_t{16}}) {
                    for (const std::int64_t first : {std::int64_t{0}, std::int64_t{8}, K - 16}) {
                        auto x = torch::zeros({M, K}, bf16);
                        for (std::int64_t m = 0; m < M; ++m) x[m][first + m] = 1.0;
                        const auto y = int4_gemv(x, rp, rs);
                        const auto y32 = int4_gemv(x, rp, rs, true);
                        const auto parts = int4_gemv_split(x, rp, rs, {300, 500, 240});
                        gemv_ok = gemv_ok && torch::equal(torch::cat(parts, 1), y);
                        for (std::int64_t m = 0; m < M; ++m)
                            gemv_ok = gemv_ok && torch::equal(y[m], W.select(1, first + m))
                                   && torch::equal(y32[m], W32.select(1, first + m));
                    }
                }
            };
            check(gp[0], gs[0]);
            check(L.experts_down_packed[0], L.experts_down_scales[0]);
            std::cout << "int4 GEMV vs dequantise kernel, one-hot inputs: " << (gemv_ok ? "identical" : "DIFFER") << "\n";
            if (!gemv_ok) return 1;
        }

        // The tensor-core GEMV (2 to 16 tokens) against fp64: its sums run in
        // another order than the scalar kernel's (one token), so each output's
        // error, relative to the sum of its terms' magnitudes, must stay within
        // 4x the scalar kernel's on the same rows (measured 3x). And a token's
        // output must not depend on how many tokens came with it (each of 2 to
        // 16).
        {
            torch::manual_seed(23);
            const auto f32 = torch::TensorOptions().device(device).dtype(torch::kFloat32);
            const Linear* shapes[] = {&L.qkv, &L.o, &L.gate_up, &L.down};
            double worst_tc = 0, worst_one = 0;
            bool invariant = true, nan_free = true;
            auto fold = [&](double& worst, const torch::Tensor& err) {
                const double e = err.max().item<double>();   // (a NaN element makes the max NaN)
                nan_free = nan_free && std::isfinite(e);
                worst = std::max(worst, e);
            };
            auto measure = [&](const torch::Tensor& packed, const torch::Tensor& scales) {
                const std::int64_t K = packed.size(1) * 8;
                const auto shifts = torch::arange(0, 32, 4, torch::TensorOptions().device(device).dtype(torch::kInt32));
                const auto q = packed.unsqueeze(-1).bitwise_right_shift(shifts).bitwise_and(0xF).view({packed.size(0), K});
                const auto W = ((q - 8).to(torch::kFloat64) * scales.to(torch::kFloat64).repeat_interleave(32, 1));
                auto x = torch::randn({16, K}, f32);
                x.index_put_({torch::randint(16, {8}, torch::TensorOptions().device(device).dtype(torch::kInt64)),
                              torch::randint(K, {8}, torch::TensorOptions().device(device).dtype(torch::kInt64))},
                             torch::full({8}, 30.0, f32));
                const auto xb = x.to(torch::kBFloat16);
                const auto ref = torch::matmul(xb.to(torch::kFloat64), W.t());
                const auto envelope = torch::matmul(xb.to(torch::kFloat64).abs(), W.abs().t()) + 1e-30;
                const auto y16 = int4_gemv(xb, packed, scales, true);
                for (std::int64_t M = 2; M <= 16; ++M) {
                    const auto y = int4_gemv(xb.narrow(0, 0, M).contiguous(), packed, scales, true);
                    invariant = invariant && torch::equal(y, y16.narrow(0, 0, M));
                    fold(worst_tc, (y.to(torch::kFloat64) - ref.narrow(0, 0, M)).abs() / envelope.narrow(0, 0, M));
                }
                for (std::int64_t m = 0; m < 16; ++m) {
                    const auto y = int4_gemv(xb.narrow(0, m, 1).contiguous(), packed, scales, true);
                    fold(worst_one, (y.to(torch::kFloat64) - ref.narrow(0, m, 1)).abs() / envelope.narrow(0, m, 1));
                }
            };
            for (const auto* lin : shapes) measure(lin->packed, lin->scales);
            measure(weights.embed.packed.narrow(0, 0, 16384), weights.embed.scales.narrow(0, 0, 16384));
            // The whole LM head launches wide (four row tiles a block), its
            // 16,384-row slices one tile a block; neither changes a sum, so
            // each row must match. Rows ending inside a tile (4,100 one tile
            // a block with each stage's scales, 16,389 with a tile's at once,
            // 65,541 four tiles a block) must match the same rows of the whole.
            bool tiles_same = true;
            const auto& E = weights.embed;
            const std::int64_t rows = E.packed.size(0);
            for (const std::int64_t M : {std::int64_t{4}, std::int64_t{16}}) {
                const auto xb = torch::randn({M, E.packed.size(1) * 8}, f32).to(torch::kBFloat16);
                const auto whole = int4_gemv(xb, E.packed, E.scales, true);
                auto same = [&](std::int64_t r, std::int64_t n) {
                    const auto y = int4_gemv(xb, E.packed.narrow(0, r, n), E.scales.narrow(0, r, n), true);
                    tiles_same = tiles_same && torch::equal(y, whole.narrow(1, r, n));
                };
                for (std::int64_t r = 0; r < rows; r += 16384) same(r, std::min<std::int64_t>(16384, rows - r));
                for (const std::int64_t n : {std::int64_t{4100}, std::int64_t{16389}, std::int64_t{65541}}) same(0, n);
            }
            // (std::max passes over a NaN: one anywhere, or an infinity, fails
            // the check here.)
            const bool tc_ok = nan_free && invariant && tiles_same && worst_tc <= 4 * worst_one;
            std::cout << "tensor-core GEMV vs fp64: worst error " << worst_tc << " of the terms' magnitude (one token, "
                      << "scalar: " << worst_one << "), a token's output "
                      << (invariant ? "the same for 2 to 16 tokens" : "DEPENDS on the tokens with it") << ", wide and "
                      << "part-tile launches " << (tiles_same ? "the same as one tile a block" : "DIFFERENT")
                      << (nan_free ? "" : ", an error NaN or infinite") << ": " << (tc_ok ? "agree" : "DIFFER") << "\n";
            if (!tc_ok) return 1;
        }

        // The grouped prompt-read experts against the per-pair kernels, on a
        // 300-token chunk routed at random (some experts get no token).
        torch::manual_seed(11);
        const auto opts = torch::TensorOptions().device(device);
        const auto u = torch::randn({300, weights.config.hidden}, opts).to(torch::kBFloat16);
        const auto [top_w, top_i] = torch::topk(torch::randn({300, weights.config.experts}, opts).softmax(-1), weights.config.top_k, -1);
        const auto w = (top_w / top_w.sum(-1, true)).contiguous();
        const auto i = top_i.contiguous();
        const auto want = int4_experts(u, i, w, gp, gs, L.experts_down_packed, L.experts_down_scales).to(torch::kFloat32);
        const auto got = int4_experts_grouped(u, i, w, gp, gs, L.experts_down_packed, L.experts_down_scales).to(torch::kFloat32);
        const double max_d = (got - want).abs().max().item<double>(), max_ref = want.abs().max().item<double>();
        const double mean_d = (got - want).abs().mean().item<double>(), mean_ref = want.abs().mean().item<double>();
        const bool grouped_ok = torch::isfinite(got).all().item<bool>() && max_d <= 0.01 * max_ref && mean_d <= 0.004 * mean_ref;
        std::cout << "grouped experts vs per-pair: max|d| " << max_d << " (max|ref| " << max_ref << "), mean|d| " << mean_d
                  << " (mean|ref| " << mean_ref << ") " << (grouped_ok ? "agree" : "DIFFER") << "\n";
        if (!grouped_ok) return 1;

        // The expert layout read as the loader wrote it: one token through the
        // pair kernels against its experts' rows out of the layout,
        // dequantised, by matmul (the reference path), within the grouped
        // bound; and the layout and back the stacks unchanged.
        {
            const auto& dp = L.experts_down_packed;
            const auto& ds = L.experts_down_scales;
            const auto u1 = u.narrow(0, 0, 1).contiguous(), i1 = i.narrow(0, 0, 1).contiguous(), w1 = w.narrow(0, 0, 1).contiguous();
            const std::int64_t I = weights.config.expert_intermediate;
            auto ref = torch::zeros({1, weights.config.hidden}, opts.dtype(torch::kFloat32));
            const auto picked = i1.to(torch::kCPU);
            for (std::int64_t j = 0; j < i1.size(1); ++j) {
                const auto e = picked[0][j].item<std::int64_t>();
                const auto gu = torch::matmul(u1, dequantize_int4(from_expert_layout(gp[e]), from_expert_layout(gs[e])).t());
                const auto hh = torch::gelu(gu.narrow(1, 0, I), "tanh") * gu.narrow(1, I, I);
                const auto y = torch::matmul(hh, dequantize_int4(from_expert_layout(dp[e]), from_expert_layout(ds[e])).t());
                ref += y.to(torch::kFloat32) * w1[0][j];
            }
            const auto got1 = int4_experts(u1, i1, w1, gp, gs, dp, ds).to(torch::kFloat32);
            const auto tc1 = int4_experts_tc(u1, i1, w1, gp, gs, dp, ds).to(torch::kFloat32);
            const double d = (got1 - ref).abs().max().item<double>(), r = ref.abs().max().item<double>();
            const double d_tc = (tc1 - ref).abs().max().item<double>();
            bool round_trip = true;
            for (const auto* stack : {&gp, &gs, &dp, &ds})
                round_trip = round_trip
                          && torch::equal(to_expert_layout(from_expert_layout(stack->narrow(0, 0, 2))), stack->narrow(0, 0, 2));
            const bool layout_ok = torch::isfinite(got1).all().item<bool>() && torch::isfinite(tc1).all().item<bool>()
                                && d <= 0.01 * r && d_tc <= 0.01 * r && round_trip;
            std::cout << "expert layout: pair kernels vs rows by matmul max|d| " << d << ", tensor cores " << d_tc
                      << " (max|ref| " << r << "), the four stacks' round trip " << (round_trip ? "exact" : "CHANGES") << ": "
                      << (layout_ok ? "agree" : "DIFFER") << "\n";
            if (!layout_ok) return 1;

            // A pair whose id is no expert's (-1, E, E + 1000) adds zero in
            // every few-token path: as the same pair given a real expert and
            // a zero weight.
            auto bad = i.narrow(0, 0, 3).clone();
            const auto E = gp.size(0);
            bad.index_put_({0, 3}, -1);
            bad.index_put_({1, 5}, E);
            bad.index_put_({2, 0}, E + 1000);
            auto stand_in = bad.clone(), zeroed = w.narrow(0, 0, 3).clone();
            for (const auto& [t, j] : {std::pair{0, 3}, std::pair{1, 5}, std::pair{2, 0}}) {
                stand_in.index_put_({t, j}, 0);
                zeroed.index_put_({t, j}, 0.f);
            }
            const auto u3 = u.narrow(0, 0, 3).contiguous(), w3 = w.narrow(0, 0, 3).contiguous();
            const auto pair_bad = int4_experts(u3, bad, w3, gp, gs, dp, ds).to(torch::kFloat32);
            const auto want_bad = int4_experts(u3, stand_in, zeroed, gp, gs, dp, ds).to(torch::kFloat32);
            const auto tc_bad = int4_experts_tc(u3, bad, w3, gp, gs, dp, ds).to(torch::kFloat32);
            const bool four_same = torch::equal(int4_experts(u3, bad, w3, gp, gs, dp, ds),
                                                int4_experts_per_pair(u3, bad, w3, gp, gs, dp, ds));
            const double d_pair = (pair_bad - want_bad).abs().max().item<double>();
            const double d_tc_bad = (tc_bad - want_bad).abs().max().item<double>(), r_bad = want_bad.abs().max().item<double>();
            const bool bad_ok = four_same && d_pair == 0 && torch::isfinite(tc_bad).all().item<bool>() && d_tc_bad <= 0.01 * r_bad;
            std::cout << "ids no expert's: pair kernels as a zero weight (max|d| " << d_pair << "), four-launch "
                      << (four_same ? "the same" : "DIFFERENT") << ", tensor cores within " << d_tc_bad << " of " << r_bad
                      << ": " << (bad_ok ? "zero" : "WRONG") << "\n";
            if (!bad_ok) return 1;
        }

        // The two-launch few-token experts against the four-launch reference,
        // bit for bit: one token, seven, sixteen, routed at random.
        bool two_launch_ok = true;
        for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{7}, std::int64_t{16}}) {
            const auto ur = u.narrow(0, 0, rows).contiguous();
            const auto ir = i.narrow(0, 0, rows).contiguous(), wr = w.narrow(0, 0, rows).contiguous();
            two_launch_ok = two_launch_ok
                && torch::equal(int4_experts(ur, ir, wr, gp, gs, L.experts_down_packed, L.experts_down_scales),
                                int4_experts_per_pair(ur, ir, wr, gp, gs, L.experts_down_packed, L.experts_down_scales));
        }
        std::cout << "two-launch experts vs four-launch: " << (two_launch_ok ? "identical" : "DIFFER") << "\n";
        if (!two_launch_ok) return 1;

        // The tensor-core experts by expert against the pair kernels (a
        // slice of 16 tokens at a time, as routed_experts runs them), within
        // the grouped kernels' bound (another order of sums): 1, 8, 16, 24,
        // 32 and 64 tokens routed at random. A token's row must not depend on
        // the tokens with it: the first rows of 64 tokens are those of 1, 8
        // and 23 alone, bit for bit. And 32 of which a captured step's
        // padding begins at live 0 (every row), 16, 23, or past them all (37:
        // none): the rows before it those without padding, the rest zero.
        const auto by_pair = [&](const torch::Tensor& ur, const torch::Tensor& ir, const torch::Tensor& wr) {
            std::vector<torch::Tensor> parts;
            for (std::int64_t r = 0; r < ur.size(0); r += kGemvMaxTokens) {
                const auto n = std::min(kGemvMaxTokens, ur.size(0) - r);
                parts.push_back(int4_experts(ur.narrow(0, r, n), ir.narrow(0, r, n).contiguous(), wr.narrow(0, r, n).contiguous(),
                                             gp, gs, L.experts_down_packed, L.experts_down_scales));
            }
            return torch::cat(parts, 0);
        };
        const auto tc = [&](std::int64_t rows, const torch::Tensor& live) {
            return int4_experts_tc(u.narrow(0, 0, rows).contiguous(), i.narrow(0, 0, rows).contiguous(),
                                   w.narrow(0, 0, rows).contiguous(), gp, gs, L.experts_down_packed, L.experts_down_scales,
                                   live, 0);
        };
        bool tc_experts_ok = true;
        double tc_max_d = 0, tc_max_ref = 0;
        for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{8}, std::int64_t{16}, std::int64_t{24},
                                        std::int64_t{32}, std::int64_t{64}}) {
            const auto want_r = by_pair(u.narrow(0, 0, rows).contiguous(), i.narrow(0, 0, rows).contiguous(),
                                        w.narrow(0, 0, rows).contiguous()).to(torch::kFloat32);
            const auto got_r = tc(rows, torch::Tensor()).to(torch::kFloat32);
            const double d = (got_r - want_r).abs().max().item<double>(), ref = want_r.abs().max().item<double>();
            const double mean_d_r = (got_r - want_r).abs().mean().item<double>(), mean_ref_r = want_r.abs().mean().item<double>();
            tc_experts_ok = tc_experts_ok && torch::isfinite(got_r).all().item<bool>() && d <= 0.01 * ref
                         && mean_d_r <= 0.004 * mean_ref_r;
            tc_max_d = std::max(tc_max_d, d);
            tc_max_ref = std::max(tc_max_ref, ref);
        }
        const auto tc64 = tc(64, torch::Tensor());
        bool tc_invariant = true;
        for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{8}, std::int64_t{23}})
            tc_invariant = tc_invariant && torch::equal(tc(rows, torch::Tensor()), tc64.narrow(0, 0, rows));
        bool tc_padding_ok = true;
        for (const int live_from : {0, 16, 23, 37}) {
            const auto live = torch::full({1}, live_from, torch::TensorOptions().dtype(torch::kInt32).device(device));
            const auto got_p = tc(32, live);
            const auto kept = std::min(32, live_from), padding = 32 - kept;
            tc_padding_ok = tc_padding_ok && torch::equal(got_p.narrow(0, 0, kept), tc64.narrow(0, 0, kept))
                         && (padding == 0 || got_p.narrow(0, kept, padding).abs().max().item<float>() == 0.f);
        }
        std::cout << "tensor-core experts vs per pair: max|d| " << tc_max_d << " (max|ref| " << tc_max_ref << ") "
                  << (tc_experts_ok ? "agree" : "DIFFER") << ", a token's row "
                  << (tc_invariant ? "the same with any tokens" : "DEPENDS on the tokens with it") << ", padding "
                  << (tc_padding_ok ? "zero and the rest unchanged" : "WRONG") << "\n";
        if (!tc_experts_ok || !tc_invariant || !tc_padding_ok) return 1;

        // The per-head norm + RoPE kernel against the op chain: bit for bit,
        // at both head widths, with and without a norm weight, far positions.
        bool rope_ok = true;
        const auto positions = torch::tensor(std::vector<std::int64_t>{0, 1, 63, 1024, 8191, 40000, 65535}, torch::kInt64).to(device);
        for (const bool global : {false, true}) {
            const std::int64_t D = global ? weights.config.global_head_dim : weights.config.sliding_head_dim;
            const auto inv = global ? ops::global_inv_freq(weights.config, device) : ops::sliding_inv_freq(weights.config, device);
            const auto x = (torch::randn({7, 16, D}, opts) * 3.0).to(torch::kBFloat16);
            for (const auto& w : {torch::Tensor(), L.q_norm.defined() && L.q_norm.numel() == D ? L.q_norm
                                                   : (1.0 + 0.1 * torch::randn({D}, opts)).to(torch::kBFloat16)}) {
                const auto want = ops::rope(ops::rms_norm(x, w, weights.config.rms_eps), positions, inv);
                const auto got = norm_rope(x, w, positions, inv, weights.config.rms_eps);
                rope_ok = rope_ok && torch::equal(got, want);
            }
        }
        std::cout << "norm + RoPE kernel vs op chain: " << (rope_ok ? "identical" : "DIFFER") << "\n";
        if (!rope_ok) return 1;

        // The fused layer tails against the op chain they replace, bit for
        // bit, on every layer's norm weights: one token (decode), a chunk,
        // with and without the next layer's input norm.
        bool tails_ok = true;
        for (std::size_t l = 0; l < weights.layers.size(); ++l) {
            const auto& Ll = weights.layers[l];
            const auto& c = weights.config;
            for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{37}}) {
                const auto x = (torch::randn({rows, c.hidden}, opts) * 2.0).to(torch::kBFloat16);
                const auto o = (torch::randn({rows, c.hidden}, opts) * 0.5).to(torch::kBFloat16);
                const auto dense = (torch::randn({rows, c.hidden}, opts) * 0.7).to(torch::kBFloat16);
                const auto experts = (torch::randn({rows, c.hidden}, opts) * 1.3).to(torch::kBFloat16);
                const auto x1 = x + ops::rms_norm(o, Ll.post_attention_norm, c.rms_eps);
                const auto a = attention_tail(x, o, Ll.post_attention_norm, Ll.pre_ffw_norm, Ll.pre_ffw_norm_2, c.rms_eps);
                tails_ok = tails_ok && torch::equal(a.x, x1)
                        && torch::equal(a.m, ops::rms_norm(x1, Ll.pre_ffw_norm, c.rms_eps))
                        && torch::equal(a.u, ops::rms_norm(x1, Ll.pre_ffw_norm_2, c.rms_eps));
                const auto mixed = ops::rms_norm(dense, Ll.post_ffw_norm_1, c.rms_eps)
                                 + ops::rms_norm(experts, Ll.post_ffw_norm_2, c.rms_eps);
                const auto x2 = (x1 + ops::rms_norm(mixed, Ll.post_ffw_norm, c.rms_eps)) * static_cast<double>(Ll.layer_scalar);
                const bool last = l + 1 == weights.layers.size();
                const auto next = last ? torch::Tensor() : weights.layers[l + 1].input_norm;
                const auto f = feed_forward_tail(x1, dense, experts, Ll.post_ffw_norm_1, Ll.post_ffw_norm_2, Ll.post_ffw_norm,
                                                 Ll.layer_scalar, next, c.rms_eps);
                tails_ok = tails_ok && torch::equal(f.x, x2)
                        && (last ? !f.h.defined() : torch::equal(f.h, ops::rms_norm(x2, next, c.rms_eps)));
            }
        }
        // And at widths whose threads end part-way through a row (the
        // narrowest and widest taken, and one between), on random weights.
        for (const std::int64_t H : {std::int64_t{257}, std::int64_t{1000}, std::int64_t{4096}}) {
            const auto eps = weights.config.rms_eps;
            const auto row = [&](double s) { return (torch::randn({5, H}, opts) * s).to(torch::kBFloat16); };
            const auto norm = [&]() { return (1.0 + 0.2 * torch::randn({H}, opts)).to(torch::kBFloat16); };
            const auto x = row(2.0), o = row(0.5), dense = row(0.7), experts = row(1.3);
            const auto n0 = norm(), n1 = norm(), n2 = norm(), n3 = norm(), n4 = norm(), n5 = norm(), n6 = norm();
            const float scalar = 0.8125f;
            const auto x1 = x + ops::rms_norm(o, n0, eps);
            const auto a = attention_tail(x, o, n0, n1, n2, eps);
            const auto mixed = ops::rms_norm(dense, n3, eps) + ops::rms_norm(experts, n4, eps);
            const auto x2 = (x1 + ops::rms_norm(mixed, n5, eps)) * static_cast<double>(scalar);
            const auto f = feed_forward_tail(x1, dense, experts, n3, n4, n5, scalar, n6, eps);
            tails_ok = tails_ok && torch::equal(a.x, x1) && torch::equal(a.m, ops::rms_norm(x1, n1, eps))
                    && torch::equal(a.u, ops::rms_norm(x1, n2, eps)) && torch::equal(f.x, x2)
                    && torch::equal(f.h, ops::rms_norm(x2, n6, eps));
        }
        std::cout << "fused layer tails vs op chain: " << (tails_ok ? "identical" : "DIFFER") << "\n";
        if (!tails_ok) return 1;

        // The stacked GEMVs (q, k, v and gate, up in one launch each) against
        // the per-projection GEMV, and GELU times up against torch's ops: bit
        // for bit, on a sliding and a global layer, at one token (the scalar
        // kernel), seven and twelve (the tensor-core kernel's one and two
        // 8-token halves).
        bool stacked_ok = true;
        for (const auto& Ll : weights.layers) {
            if (!Ll.qkv.int4() || !Ll.gate_up.int4()) {
                stacked_ok = false;
                break;
            }
        }
        for (const std::size_t l : {std::size_t{0}, std::size_t{5}}) {
            const auto& Ll = weights.layers[l];
            for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{7}, std::int64_t{12}}) {
                const auto h = (torch::randn({rows, weights.config.hidden}, opts)).to(torch::kBFloat16);
                std::vector<const Linear*> qkv{&Ll.q, &Ll.k};
                if (!Ll.global) qkv.push_back(&Ll.v);
                std::vector<std::int64_t> sizes;
                for (const auto* p : qkv) sizes.push_back(p->out);
                const auto parts = int4_gemv_split(h, Ll.qkv.packed, Ll.qkv.scales, sizes);
                for (std::size_t p = 0; p < qkv.size(); ++p)
                    stacked_ok = stacked_ok && torch::equal(parts[p], int4_gemv(h, qkv[p]->packed, qkv[p]->scales));
                const auto gu = int4_gemv_split(h, Ll.gate_up.packed, Ll.gate_up.scales, {Ll.gate.out, Ll.up.out});
                const auto gate = int4_gemv(h, Ll.gate.packed, Ll.gate.scales), up = int4_gemv(h, Ll.up.packed, Ll.up.scales);
                stacked_ok = stacked_ok && torch::equal(gu[0], gate) && torch::equal(gu[1], up)
                          && torch::equal(gelu_tanh_mul(gate, up), torch::gelu(gate, "tanh") * up);
            }
        }
        const auto wide = (torch::randn({4096, 33}, opts) * 4.0).to(torch::kBFloat16);
        const auto other = torch::randn({4096, 33}, opts).to(torch::kBFloat16);
        stacked_ok = stacked_ok && torch::equal(gelu_tanh_mul(wide, other), torch::gelu(wide, "tanh") * other);
        std::cout << "stacked GEMVs and GELU-times-up vs per-projection and ops: " << (stacked_ok ? "identical" : "DIFFER")
                  << "\n";
        if (!stacked_ok) return 1;

        // The few-token router against the op chain, on every layer's router
        // and 16 residual rows. Its fp32 sums round to bf16 in another order
        // than cuBLAS's, so a logit may land one bf16 step away (about 0.03 at
        // a logit of 5): near-ties may swap. A sanity bound, not parity:
        // nearly every token picks the same set of experts, with weights
        // close; greedy parity below is the gate.
        // A token whose k-th probability is more than 10% above the next has
        // no near-tie to swap (one bf16 step on each of the two logits moves
        // their ratio by about 6%): every such token must pick the same
        // experts. And a NaN row must still choose k experts in range (NaN
        // weights), leaving the other rows' choices as they were.
        std::int64_t tokens = 0, same = 0, clear = 0, clear_same = 0;
        bool nan_ok = true;
        double weight_gap = 0;
        for (const auto& layer : weights.layers) {
            const auto& c = weights.config;
            const auto residual = (torch::randn({16, c.hidden}, opts) * 4.0).to(torch::kBFloat16);
            const auto routed = ops::rms_norm(residual, torch::Tensor(), c.rms_eps) * layer.router_scale
                              * (1.0 / std::sqrt(static_cast<double>(c.hidden)));
            const auto probs = torch::softmax(torch::matmul(routed, layer.router_proj.t()).to(torch::kFloat32), -1);
            auto [want_w, want_i] = torch::topk(probs, c.top_k, -1);
            want_w = want_w / want_w.sum(-1, true);
            want_w = want_w * layer.per_expert_scale.index_select(0, want_i.reshape(-1)).reshape(want_i.sizes()).to(torch::kFloat32);
            const auto [got_i, got_w] = router_few(residual, layer.router_scale, layer.router_proj, layer.per_expert_scale,
                                                   static_cast<int>(c.top_k), c.rms_eps);
            // Each token's experts in index order, weights alongside.
            const auto [gi, go] = torch::sort(got_i, -1);
            const auto [wi, wo] = torch::sort(want_i, -1);
            const auto gw = got_w.gather(-1, go), ww = want_w.gather(-1, wo);
            const auto rows = gi.eq(wi).all(-1);
            tokens += rows.numel();
            same += rows.sum().item<std::int64_t>();
            if (rows.any().item<bool>())
                weight_gap = std::max(weight_gap, ((gw - ww).abs() / ww.abs()).index({rows}).max().item<double>());
            const auto next = std::get<0>(torch::topk(probs, c.top_k + 1, -1));
            const auto apart = next.select(-1, c.top_k - 1) > next.select(-1, c.top_k) * 1.1;
            clear += apart.sum().item<std::int64_t>();
            clear_same += rows.logical_and(apart).sum().item<std::int64_t>();

            auto poisoned = residual.clone();
            poisoned[0][0] = std::numeric_limits<float>::quiet_NaN();
            const auto [nan_i, nan_w] = router_few(poisoned, layer.router_scale, layer.router_proj, layer.per_expert_scale,
                                                   static_cast<int>(c.top_k), c.rms_eps);
            nan_ok = nan_ok && nan_i.ge(0).all().item<bool>() && nan_i.lt(c.experts).all().item<bool>()
                  && nan_w[0].isnan().all().item<bool>()
                  && torch::equal(nan_i.slice(0, 1), got_i.slice(0, 1)) && torch::equal(nan_w.slice(0, 1), got_w.slice(0, 1));
        }
        const bool router_ok = same * 100 >= tokens * 95 && weight_gap < 0.05 && clear_same == clear && nan_ok;
        std::cout << "few-token router vs op chain: " << same << " of " << tokens << " tokens the same experts ("
                  << clear_same << " of " << clear << " without a near-tie), weights within " << weight_gap * 100
                  << "%, NaN row " << (nan_ok ? "contained" : "NOT CONTAINED") << ": " << (router_ok ? "agree" : "DIFFER") << "\n";
        if (!router_ok) return 1;

        // The router on the attention tail's ready input (r) against router_few
        // on the tail's residual: bit for bit, every layer, one row and nine.
        bool routed_ok = true;
        for (const auto& layer : weights.layers) {
            const auto& c = weights.config;
            for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{9}}) {
                const auto tx = (torch::randn({rows, c.hidden}, opts) * 2.0).to(torch::kBFloat16);
                const auto to = (torch::randn({rows, c.hidden}, opts) * 0.5).to(torch::kBFloat16);
                const auto tail = attention_tail(tx, to, layer.post_attention_norm, layer.pre_ffw_norm, layer.pre_ffw_norm_2,
                                                 c.rms_eps, layer.router_scale);
                const auto [ri, rw] = router_routed(tail.r, layer.router_proj, layer.per_expert_scale, static_cast<int>(c.top_k));
                const auto [fi, fw] = router_few(tail.x, layer.router_scale, layer.router_proj, layer.per_expert_scale,
                                                 static_cast<int>(c.top_k), c.rms_eps);
                routed_ok = routed_ok && torch::equal(ri, fi) && torch::equal(rw, fw);
            }
        }
        std::cout << "router on the tail's input vs router_few: " << (routed_ok ? "identical" : "DIFFER") << "\n";
        if (!routed_ok) return 1;
    }

    // Reference continuations first, with each step's two best log-probabilities,
    // so a divergence can be judged: a near-tie is noise, a clear winner is a defect.
    using Top2 = std::array<std::pair<std::int32_t, float>, 2>;
    auto top2 = [](const torch::Tensor& logits_row) {
        const auto [v, i] = torch::topk(torch::log_softmax(logits_row.to(torch::kFloat32), -1), 2);
        const auto vc = v.to(torch::kCPU), ic = i.to(torch::kCPU);
        return Top2{std::pair{static_cast<std::int32_t>(ic[0].item<std::int64_t>()), vc[0].item<float>()},
                    std::pair{static_cast<std::int32_t>(ic[1].item<std::int64_t>()), vc[1].item<float>()}};
    };
    std::vector<std::vector<std::int32_t>> expected;
    std::vector<std::vector<Top2>> expected_top;
    {
        const ReferenceModel reference(weights);
        for (const auto& ids : cases) {
            auto cache = reference.new_cache(static_cast<std::int64_t>(ids.size()) + greedy + 1);
            // Only the last position's logits: a long prompt's full logits do not fit.
            const auto hidden = reference.forward(ids, cache, false);
            std::vector<std::int32_t> out;
            std::vector<Top2> tops;
            auto t = top2(reference.logits(hidden.narrow(0, hidden.size(0) - 1, 1))[0]);
            for (int g = 0; g < greedy; ++g) {
                const auto next = t[0].first;
                if (next == kEos || next == kTurnEnd || next == kToolResponse) break;
                out.push_back(next);
                tops.push_back(t);
                const std::int32_t step[1] = {next};
                t = top2(reference.forward(step, cache)[0]);
            }
            expected.push_back(std::move(out));
            expected_top.push_back(std::move(tops));
        }
    }
    c10::cuda::CUDACachingAllocator::emptyCache();

    // The pool: what the card has left less the steps' working set, measured
    // by a probe engine as the daemon measures it (llm_service.cpp). (A fixed
    // 3 GiB margin left the jump-forward check's engines decoding without
    // graphs: the working set is 1.96 GiB, the graphs 1.1.)
    const auto card_free = [] {
        std::size_t free = 0, total = 0;
        cudaMemGetInfo(&free, &total);
        return free;
    };
    c10::cuda::CUDACachingAllocator::emptyCache();
    EngineConfig config;
    const std::int64_t page_bytes = kv_page_bytes(config.kv_dtype);
    config.slots = 32;
    config.context = 65536;
    config.step_tokens = 2048;
    std::size_t working = 0;
    {
        auto probe = config;
        probe.pages = KvManager::chunk_reserve(config.step_tokens) + 1;
        probe.measure = true;
        const auto before = card_free();
        const Engine probe_engine(weights, tokenizer, probe);
        if (!probe_engine.measure_failure().empty()) {
            std::cout << "the engine's largest steps did not run: " << probe_engine.measure_failure() << "\n";
            return 1;
        }
        const auto pool = static_cast<std::size_t>((probe.pages + 1) * page_bytes);
        const auto after = card_free();
        working = before > after + pool ? before - after - pool : 0;
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    config.pages = static_cast<std::int64_t>((card_free() - working) / static_cast<std::size_t>(page_bytes)) - 1;
    spdlog::info("engine check: {} pages ({:.2f} GiB) for KV", config.pages,
                 static_cast<double>(config.pages * page_bytes) / (1u << 30));
    // (an optional: ended before the parking check's own engines are made)
    std::optional<Engine> engine;
    engine.emplace(weights, tokenizer, config);

    // Only the engine's run is profiled (nsys --capture-range=cudaProfilerApi).
    cudaProfilerStart();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<GenerationStream>> streams;
    for (const auto& ids : cases) {
        GenerationRequest r;
        r.prompt = ids;
        r.sampling.temperature = 0.0;
        r.sampling.max_tokens = greedy;
        r.sampling.logprobs = true;
        r.sampling.top_logprobs = 2;
        auto submitted = engine->submit(std::move(r));
        if (submitted.refusal != Refusal::None) {
            std::cout << "refused: " << to_string(submitted.refusal) << "\n";
            return 1;
        }
        streams.push_back(submitted.stream);
    }
    bool all_ok = true;
    std::int64_t generated = 0;
    for (std::size_t n = 0; n < streams.size(); ++n) {
        std::vector<std::int32_t> got;
        std::vector<TokenLogprob> lps;
        for (;;) {
            auto event = streams[n]->next(std::chrono::steady_clock::now() + std::chrono::minutes(10));
            if (!event) { std::cout << "case " << n << ": timed out\n"; return 1; }
            if (event->kind == GenerationEvent::Kind::Failed) { std::cout << "case " << n << ": failed: " << event->error << "\n"; return 1; }
            got.insert(got.end(), event->ids.begin(), event->ids.end());
            lps.insert(lps.end(), event->logprobs.begin(), event->logprobs.end());
            if (event->kind == GenerationEvent::Kind::Finished) break;
        }
        generated += static_cast<std::int64_t>(got.size());
        std::size_t agree = 0;
        while (agree < std::min(got.size(), expected[n].size()) && got[agree] == expected[n][agree]) ++agree;
        const bool ok = agree == expected[n].size() && got.size() == expected[n].size();
        // Over the tokens both chose, how far the engine's log-probability of
        // the chosen token is from the reference's: the engine's own error.
        double gap_sum = 0, gap_max = 0;
        for (std::size_t t = 0; t < agree && t < lps.size() && t < expected_top[n].size(); ++t) {
            const double gap = std::abs(static_cast<double>(lps[t].logprob) - expected_top[n][t][0].second);
            gap_sum += gap;
            gap_max = std::max(gap_max, gap);
        }
        if (agree) std::cout << "  chosen-token log-probability vs reference: mean " << gap_sum / static_cast<double>(agree)
                             << ", max " << gap_max << "\n";
        // A divergence where either side's top two were within half a nat is
        // a near-tie that rounding decides; a clear winner on both is a defect.
        bool near_tie = true;
        if (!ok && agree < expected_top[n].size() && agree < lps.size() && lps[agree].top.size() == 2) {
            const auto& r = expected_top[n][agree];
            const auto& e = lps[agree].top;
            std::cout << "  first difference at token " << agree << ": reference " << r[0].first << " " << r[0].second
                      << " / " << r[1].first << " " << r[1].second << "; engine " << e[0].first << " " << e[0].second
                      << " / " << e[1].first << " " << e[1].second << "\n";
            near_tie = r[0].second - r[1].second < 0.5f || e[0].second - e[1].second < 0.5f;
        }
        all_ok = all_ok && (ok || near_tie);
        std::cout << "case " << n << ": " << agree << "/" << expected[n].size() << " greedy tokens agree"
                  << (ok ? "" : near_tie ? " (then a near-tie)" : " (DIFFERS at a clear winner)") << "\n  "
                  << tokenizer.decode(got, true).substr(0, 200) << "\n";
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cudaProfilerStop();
    std::cout << generated << " tokens in " << seconds << " s with " << cases.size() << " in flight\n";

    // The draw of rows with log-probabilities against rows without (their
    // log-probabilities gathered beside the draw must not change it): the
    // same tokens, greedy and seeded sampling. One case at a time, so both
    // runs see the same batch and the same logits.
    auto run_one = [&](const std::vector<std::int32_t>& ids, bool logprobs, double temperature) {
        GenerationRequest r;
        r.prompt = ids;
        r.sampling.temperature = temperature;
        r.sampling.top_k = 64;
        r.sampling.top_p = 0.95;
        r.sampling.seed = 7;
        r.sampling.max_tokens = greedy;
        r.sampling.logprobs = logprobs;
        auto submitted = engine->submit(std::move(r));
        std::vector<std::int32_t> got;
        if (submitted.refusal != Refusal::None) return got;
        for (;;) {
            auto event = submitted.stream->next(std::chrono::steady_clock::now() + std::chrono::minutes(10));
            if (!event || event->kind == GenerationEvent::Kind::Failed) return std::vector<std::int32_t>{-1};
            got.insert(got.end(), event->ids.begin(), event->ids.end());
            if (event->kind == GenerationEvent::Kind::Finished) return got;
        }
    };
    auto ran = [](const std::vector<std::int32_t>& t) { return !t.empty() && t.front() != -1; };
    bool draws_ok = true;
    for (const auto& ids : cases)
        for (const double temperature : {0.0, 0.8}) {
            const auto with = run_one(ids, true, temperature), without = run_one(ids, false, temperature);
            draws_ok = draws_ok && ran(with) && with == without;
        }
    // Then every case at once (submit_all: they enter the same step, and the
    // cache, warm from the runs above, gives both runs the same schedule),
    // mixed temperatures and top-k (0: top-p over the whole vocabulary), with
    // log-probabilities and without.
    auto run_batch = [&](bool logprobs) {
        const double temperatures[] = {0.0, 0.8, 1.0, 0.6};
        const int top_ks[] = {64, 16, 0, 64};
        std::vector<GenerationRequest> requests;
        for (std::size_t n = 0; n < cases.size(); ++n) {
            GenerationRequest r;
            r.prompt = cases[n];
            r.sampling.temperature = temperatures[n % 4];
            r.sampling.top_k = top_ks[n % 4];
            r.sampling.top_p = 0.95;
            r.sampling.seed = 11 + n;
            r.sampling.max_tokens = 32;
            r.sampling.logprobs = logprobs;
            requests.push_back(std::move(r));
        }
        // (each request's tokens, then its cached prompt tokens: the schedule)
        std::vector<std::vector<std::int32_t>> got(cases.size());
        std::vector<std::int64_t> cached(cases.size(), -1);
        const auto submitted = engine->submit_all(std::move(requests));
        for (std::size_t n = 0; n < submitted.size(); ++n) {
            if (submitted[n].refusal != Refusal::None) {
                got[n] = {-1};
                continue;
            }
            for (;;) {
                auto event = submitted[n].stream->next(std::chrono::steady_clock::now() + std::chrono::minutes(10));
                if (!event || event->kind == GenerationEvent::Kind::Failed) {
                    got[n] = {-1};
                    break;
                }
                got[n].insert(got[n].end(), event->ids.begin(), event->ids.end());
                if (event->kind == GenerationEvent::Kind::Finished) {
                    cached[n] = event->cached_tokens;
                    break;
                }
            }
        }
        return std::make_pair(got, cached);
    };
    const auto [batch_with, cached_with] = run_batch(true);
    const auto [batch_without, cached_without] = run_batch(false);
    // Both runs must have read the same prompts from the cache, or their
    // steps (and logits) differ for a reason that is not the draw.
    const bool same_schedule = cached_with == cached_without;
    for (std::size_t n = 0; n < cases.size(); ++n)
        draws_ok = draws_ok && same_schedule && ran(batch_with[n]) && batch_with[n] == batch_without[n];
    std::cout << "draws with log-probabilities vs without, greedy and seeded, alone and " << cases.size()
              << " at once: " << (draws_ok ? "the same tokens" : same_schedule ? "DIFFER" : "NOT COMPARED: the two batch "
                                                                                 "runs found different cached prefixes")
              << "\n";

    // A reply parked and resumed against the same reply never parked: two
    // greedy requests for the last case's prompt, first in a pool with room,
    // then in one where both start but cannot both grow (reservations grown
    // 64 tokens at a time): the newer parks, resumes from the prefix cache
    // once the older ends, and must say what it said with room, or part from
    // it only at a near-tie (the runs differ in batch: alone, a token takes
    // the single-row kernels).
    engine.reset();
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto& park_prompt = cases.back();
    constexpr std::int64_t kParkReply = 400;
    struct Reply {
        std::vector<std::int32_t> ids;
        std::vector<TokenLogprob> lps;
    };
    auto run_pair = [&](std::int64_t pages, std::uint64_t& parks) {
        EngineConfig c = config;
        c.pages = pages;
        c.reply_reserve = 64;
        c10::cuda::CUDACachingAllocator::emptyCache();   // (the engine before's graphs' pools back to the card)
        Engine pair_engine(weights, tokenizer, c);
        std::vector<std::shared_ptr<GenerationStream>> pair;
        for (int k = 0; k < 2; ++k) {
            GenerationRequest r;
            r.prompt = park_prompt;
            r.sampling.temperature = 0.0;
            r.sampling.max_tokens = kParkReply;
            r.sampling.logprobs = true;
            r.sampling.top_logprobs = 2;
            pair.push_back(pair_engine.submit_or_wait(std::move(r)).stream);
        }
        std::vector<Reply> out(2);
        for (int k = 0; k < 2; ++k) {
            for (;;) {
                auto event = pair[k] ? pair[k]->next(std::chrono::steady_clock::now() + std::chrono::minutes(10))
                                     : std::nullopt;
                if (!event || event->kind == GenerationEvent::Kind::Failed) {
                    out[k].ids = {-1};
                    break;
                }
                out[k].ids.insert(out[k].ids.end(), event->ids.begin(), event->ids.end());
                out[k].lps.insert(out[k].lps.end(), event->logprobs.begin(), event->logprobs.end());
                if (event->kind == GenerationEvent::Kind::Finished) break;
            }
        }
        parks = pair_engine.parks();
        return out;
    };
    // Pages a sequence of t tokens may hold, and the shared chunk reserve
    // (KvManager's accounting).
    const auto pages_for = [](std::int64_t t) {
        return (t + kGlobalPageTokens - 1) / kGlobalPageTokens
             + (kGroups - 1) * ((std::min<std::int64_t>(t, 1024) + kSlidingPageTokens - 1) / kSlidingPageTokens + 1);
    };
    const std::int64_t chunk_reserve = (kGroups - 1) * ((config.step_tokens + kSlidingPageTokens - 1) / kSlidingPageTokens + 4);
    const auto prompt_tokens = static_cast<std::int64_t>(park_prompt.size());
    std::uint64_t roomy_parks = 0, tight_parks = 0;
    const auto roomy = run_pair(config.pages, roomy_parks);
    // (room for both to start and nothing more: the newer parks at its first
    // growth, 64 tokens in, so most of what both runs agree on comes after
    // its resume)
    const auto tight = run_pair(chunk_reserve + 2 * pages_for(prompt_tokens + 64), tight_parks);
    bool parked_ok = tight_parks > 0 && roomy_parks == 0;
    for (int k = 0; k < 2; ++k) {
        const auto& a = roomy[static_cast<std::size_t>(k)];
        const auto& b = tight[static_cast<std::size_t>(k)];
        if (a.ids.empty() || a.ids.front() == -1 || b.ids.empty() || b.ids.front() == -1) {
            std::cout << "parking, reply " << k << ": FAILED to run\n";
            parked_ok = false;
            continue;
        }
        std::size_t agree = 0;
        while (agree < std::min(a.ids.size(), b.ids.size()) && a.ids[agree] == b.ids[agree]) ++agree;
        double gap_max = 0;
        for (std::size_t t = 0; t < agree && t < a.lps.size() && t < b.lps.size(); ++t)
            gap_max = std::max(gap_max, std::abs(static_cast<double>(a.lps[t].logprob) - b.lps[t].logprob));
        const bool same = agree == a.ids.size() && agree == b.ids.size();
        bool near_tie = false;
        if (!same && agree < a.lps.size() && agree < b.lps.size() && a.lps[agree].top.size() == 2
            && b.lps[agree].top.size() == 2) {
            near_tie = a.lps[agree].top[0].second - a.lps[agree].top[1].second < 0.5f
                    || b.lps[agree].top[0].second - b.lps[agree].top[1].second < 0.5f;
        }
        parked_ok = parked_ok && (same || near_tie);
        std::cout << "parking, reply " << k << ": " << agree << "/" << a.ids.size() << " tokens as with room"
                  << (same ? "" : near_tie ? " (then a near-tie)" : " (DIFFERS at a clear winner)")
                  << ", chosen log-probabilities within " << gap_max << "\n";
    }
    std::cout << "parking: " << tight_parks << " park(s) in the tight pool, " << roomy_parks << " with room: "
              << (parked_ok ? "the same replies" : "FAILED") << "\n";

    // Speculation (§5.7) against none: a reply asked to copy a passage of the
    // last case (what it writes occurred before it, so drafts come), greedy,
    // with drafts and without: the same reply, or parting only at a near-tie
    // (a draft's rows change the step's batch); and the draft tokens kept.
    const auto passage_ids = std::span<const std::int32_t>(cases.back()).first(std::min<std::size_t>(cases.back().size(), 600));
    std::vector<std::int32_t> copy_prompt{kBos};
    const auto copy_text = "<|turn>user\nCopy the text below exactly, word for word, and write nothing else.\n\n"
                         + tokenizer.decode(passage_ids, true) + "<turn|>\n<|turn>model\n";
    for (const auto id : tokenizer.encode(copy_text)) copy_prompt.push_back(id);
    auto run_copy = [&](bool speculate, std::uint64_t& drafted, std::uint64_t& kept, double& seconds) {
        EngineConfig c = config;
        c.speculate = speculate;
        c10::cuda::CUDACachingAllocator::emptyCache();
        Engine copy_engine(weights, tokenizer, c);
        GenerationRequest r;
        r.prompt = copy_prompt;
        r.sampling.temperature = 0.0;
        r.sampling.max_tokens = 256;
        r.sampling.logprobs = true;
        r.sampling.top_logprobs = 2;
        Reply out;
        const auto t = std::chrono::steady_clock::now();
        auto stream = copy_engine.submit(std::move(r)).stream;
        for (;;) {
            auto event = stream ? stream->next(std::chrono::steady_clock::now() + std::chrono::minutes(10)) : std::nullopt;
            if (!event || event->kind == GenerationEvent::Kind::Failed) {
                out.ids = {-1};
                break;
            }
            out.ids.insert(out.ids.end(), event->ids.begin(), event->ids.end());
            out.lps.insert(out.lps.end(), event->logprobs.begin(), event->logprobs.end());
            if (event->kind == GenerationEvent::Kind::Finished) break;
        }
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        drafted = copy_engine.drafted();
        kept = copy_engine.kept();
        return out;
    };
    std::uint64_t plain_drafted = 0, plain_kept = 0, spec_drafted = 0, spec_kept = 0;
    double plain_s = 0, spec_s = 0;
    const auto plain = run_copy(false, plain_drafted, plain_kept, plain_s);
    const auto spec = run_copy(true, spec_drafted, spec_kept, spec_s);
    bool spec_ok = plain.ids.front() != -1 && spec.ids.front() != -1 && plain_drafted == 0 && spec_drafted > 0;
    std::size_t agree = 0;
    while (agree < std::min(plain.ids.size(), spec.ids.size()) && plain.ids[agree] == spec.ids[agree]) ++agree;
    const bool same = agree == plain.ids.size() && agree == spec.ids.size();
    bool near_tie = false;
    if (!same && agree < plain.lps.size() && agree < spec.lps.size() && plain.lps[agree].top.size() == 2
        && spec.lps[agree].top.size() == 2) {
        near_tie = plain.lps[agree].top[0].second - plain.lps[agree].top[1].second < 0.5f
                || spec.lps[agree].top[0].second - spec.lps[agree].top[1].second < 0.5f;
    }
    spec_ok = spec_ok && (same || near_tie);
    std::cout << "speculation: " << agree << "/" << plain.ids.size() << " tokens as without"
              << (same ? "" : near_tie ? " (then a near-tie)" : " (DIFFERS at a clear winner)") << "; " << spec_kept
              << " of " << spec_drafted << " draft tokens kept; " << plain.ids.size() << " tokens in " << plain_s
              << " s without, " << spec.ids.size() << " in " << spec_s << " s with: "
              << (spec_ok ? "ok" : "FAILED") << "\n";

    // Jump-forward (§5.6): an answer held to a schema of fixed keys, whose
    // keys and punctuation the grammar forces, with jump-forward and without:
    // some tokens taken without a draw, and the answer as good (the schema's
    // whenever the one without it is).
    GrammarCompiler grammars(tokenizer);
    const std::string schema = R"({"type": "object", "properties": {"name": {"type": "string"},
        "species": {"type": "string"}, "age": {"type": "integer"}, "home": {"type": "string"}},
        "required": ["name", "species", "age", "home"], "additionalProperties": false})";
    // (rendered as the endpoint renders a request: a hand-made turn without
    // the template's own lead-in sent both answers astray alike)
    const auto json_prompt = tokenizer.encode(foxburrow::render_chat_prompt(
        foxburrow::normalize_chat_messages(nlohmann::ordered_json::array(
            {{{"role", "user"}, {"content", "Describe a fictional fox as a JSON object."}}})),
        nlohmann::ordered_json(), foxburrow::Gemma4ChatOptions{}));
    struct Answer {
        std::string text, finish;
        std::size_t tokens = 0;
        std::uint64_t forced = 0;
        bool valid = false;
    };
    auto run_json = [&](bool jump) {
        EngineConfig c = config;
        c.jump_forward = jump;
        c10::cuda::CUDACachingAllocator::emptyCache();
        Engine json_engine(weights, tokenizer, c);
        GenerationRequest r;
        r.prompt = json_prompt;
        r.sampling.temperature = 0.0;
        r.sampling.max_tokens = 400;
        r.constraint = grammars.json_schema(schema, false);
        auto stream = json_engine.submit(std::move(r)).stream;
        std::vector<std::int32_t> ids;
        Answer a;
        for (;;) {
            auto event = stream ? stream->next(std::chrono::steady_clock::now() + std::chrono::minutes(10)) : std::nullopt;
            if (!event || event->kind == GenerationEvent::Kind::Failed) break;
            ids.insert(ids.end(), event->ids.begin(), event->ids.end());
            if (event->kind == GenerationEvent::Kind::Finished) {
                a.finish = event->finish_reason;
                break;
            }
        }
        a.text = tokenizer.decode(ids, true);
        a.tokens = ids.size();
        a.forced = json_engine.forced();
        try {
            const auto j = nlohmann::json::parse(a.text);
            a.valid = a.finish == "stop" && j.is_object() && j.size() == 4 && j.at("name").is_string()
                   && j.at("species").is_string() && j.at("age").is_number_integer() && j.at("home").is_string();
        } catch (const std::exception&) {
        }
        return a;
    };
    const auto without = run_json(false), with = run_json(true);
    const bool jump_ok = with.forced > 0 && without.forced == 0 && with.valid && without.valid;
    std::cout << "jump-forward: " << with.forced << " of " << with.tokens << " tokens forced, the answer "
              << (with.valid ? "the schema's" : "NOT the schema's") << " (" << with.finish << "); without it "
              << without.tokens << " tokens, " << (without.valid ? "the schema's" : "NOT the schema's") << " ("
              << without.finish << "): " << (jump_ok ? "ok" : "FAILED") << "\n  with:    " << with.text
              << "\n  without: " << without.text << "\n";

    // The overlap (§5.1) against none: four replies at once (the cases, then
    // the first again), greedy, seeded top-k and top-p over the whole
    // vocabulary, of different lengths, each engine's cache warm first so
    // both read the same prompts in one chunk and decode the same batches:
    // chained steps only with the overlap, and the same tokens exactly (a
    // chained step is the step it replaces, its tokens taken on the card) up
    // to the first step whose batch differs between the two. That is a step
    // after a reply stopped (a chained step was launched before its stop was
    // seen: its row rides along, dropped), when that row puts the step in a
    // larger graph than the replies left take (the graph's other kernels may
    // round otherwise); after it the replies may part. (No drafts: whether a
    // reply drafts is judged a token earlier in a chain, which changes a
    // step's batch.)
    constexpr std::size_t kOverlapReplies = 4;
    struct Overlap {
        std::vector<std::vector<std::int32_t>> ids;
        std::vector<bool> stopped;   // ended by a stop, not max_tokens
        std::uint64_t chained = 0;
        double seconds = 0;
        double rate = 0, sampled_rate = 0;   // tok/s, one reply alone: greedy, top-k
    };
    auto run_overlap = [&](bool overlap) {
        EngineConfig c = config;
        c.overlap = overlap;
        c.speculate = false;
        c10::cuda::CUDACachingAllocator::emptyCache();
        Engine overlap_engine(weights, tokenizer, c);
        auto run = [&](std::int64_t max_tokens, Overlap& out) {
            const double temperatures[] = {0.0, 0.8, 1.0, 0.7};
            const int top_ks[] = {0, 64, 0, 16};
            std::vector<GenerationRequest> requests;
            for (std::size_t n = 0; n < kOverlapReplies; ++n) {
                GenerationRequest r;
                r.prompt = cases[n % cases.size()];
                r.sampling.temperature = temperatures[n % 4];
                r.sampling.top_k = top_ks[n % 4];
                r.sampling.top_p = 0.9;
                r.sampling.seed = 23 + n;
                r.sampling.max_tokens = max_tokens - static_cast<std::int64_t>(n % 3) * (max_tokens / 4);
                requests.push_back(std::move(r));
            }
            out.ids.assign(kOverlapReplies, {});
            out.stopped.assign(kOverlapReplies, false);
            const auto t = std::chrono::steady_clock::now();
            const auto submitted = overlap_engine.submit_all(std::move(requests));
            for (std::size_t n = 0; n < submitted.size(); ++n) {
                if (submitted[n].refusal != Refusal::None) {
                    out.ids[n] = {-1};
                    continue;
                }
                for (;;) {
                    auto event = submitted[n].stream->next(std::chrono::steady_clock::now() + std::chrono::minutes(10));
                    if (!event || event->kind == GenerationEvent::Kind::Failed) {
                        out.ids[n] = {-1};
                        break;
                    }
                    out.ids[n].insert(out.ids[n].end(), event->ids.begin(), event->ids.end());
                    if (event->kind == GenerationEvent::Kind::Finished) {
                        out.stopped[n] = event->finish_reason != "length";
                        break;
                    }
                }
            }
            out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        };
        Overlap warm, out;
        run(1, warm);
        const auto before = overlap_engine.chained();
        run(192, out);
        out.chained = overlap_engine.chained() - before;
        // (and one reply alone, its prompt cached: the decode rate, greedy and top-k)
        auto alone = [&](double temperature) {
            GenerationRequest r;
            r.prompt = cases.back();
            r.sampling.temperature = temperature;
            r.sampling.top_k = 64;
            r.sampling.seed = 5;
            r.sampling.max_tokens = 300;
            auto stream = overlap_engine.submit(std::move(r)).stream;
            std::size_t tokens = 0;
            std::optional<std::chrono::steady_clock::time_point> first;
            for (;;) {
                auto event = stream ? stream->next(std::chrono::steady_clock::now() + std::chrono::minutes(10)) : std::nullopt;
                if (!event || event->kind == GenerationEvent::Kind::Failed) return 0.0;
                if (!first && !event->ids.empty()) first = std::chrono::steady_clock::now();
                tokens += event->ids.size();
                if (event->kind == GenerationEvent::Kind::Finished)
                    return first && tokens > 1
                               ? static_cast<double>(tokens - 1)
                                     / std::chrono::duration<double>(std::chrono::steady_clock::now() - *first).count()
                               : 0.0;
            }
        };
        out.rate = alone(0.0);
        out.sampled_rate = alone(0.8);
        return out;
    };
    const auto serial = run_overlap(false), overlapped = run_overlap(true);
    bool overlap_ok = serial.chained == 0 && overlapped.chained > 0;
    for (std::size_t n = 0; n < kOverlapReplies; ++n) overlap_ok = overlap_ok && ran(serial.ids[n]);
    // Token t of every reply comes from decode step t (token 0 from the
    // prompt's chunk). A reply of L tokens that stopped drew its stop token
    // (not among its tokens) at step L, and rides in step L + 1; one that
    // reached max_tokens drew its last at step L - 1, and rides in none (no
    // step is chained after a reply's last). The first step whose batch
    // differs, by the replies without the overlap (both alike up to it).
    const auto graph_for = [](std::size_t rows) {
        for (const std::size_t b : std::initializer_list<std::size_t>{1, 2, 4, 8, 16, 24, 32})
            if (b >= rows) return b;
        return rows;
    };
    std::size_t longest = 0;
    for (const auto& ids : serial.ids) longest = std::max(longest, ids.size());
    std::size_t exact_until = longest + 1;
    for (std::size_t t = 1; t <= longest + 1; ++t) {
        std::size_t alive = 0, riding = 0;
        for (std::size_t n = 0; n < kOverlapReplies; ++n) {
            const auto length = serial.ids[n].size();
            const bool stopped = serial.stopped[n];
            if (stopped ? length >= t : length > t) ++alive;
            else if (stopped && t == length + 1) ++riding;
        }
        if (alive > 0 && graph_for(alive) != graph_for(alive + riding)) {
            exact_until = t;
            break;
        }
    }
    std::size_t serial_tokens = 0, overlap_tokens = 0;
    for (std::size_t n = 0; n < kOverlapReplies; ++n) {
        const auto& a = serial.ids[n];
        const auto& b = overlapped.ids[n];
        std::size_t agree = 0;
        while (agree < std::min(a.size(), b.size()) && a[agree] == b[agree]) ++agree;
        // (the whole reply where its last draw, its stop token's or its last
        // token's, came before the batches parted)
        const auto last_draw = serial.stopped[n] || a.empty() ? a.size() : a.size() - 1;
        const bool exact = last_draw < exact_until ? a == b : agree >= exact_until;
        std::cout << "  overlap, reply " << n << ": " << agree << " tokens agree (" << a.size() << " without, "
                  << b.size() << " with)" << (exact ? "" : ", DIFFERS where the batches are the same") << "\n";
        overlap_ok = overlap_ok && exact;
        serial_tokens += a.size();
        overlap_tokens += b.size();
    }
    std::cout << "overlap: " << overlapped.chained << " chained steps; " << overlap_tokens << " tokens in "
              << overlapped.seconds << " s with, " << serial_tokens << " in " << serial.seconds << " s without; "
              << "one reply alone " << overlapped.rate << " tok/s with, " << serial.rate << " without (top-k: "
              << overlapped.sampled_rate << " with, " << serial.sampled_rate << " without): "
              << (overlap_ok ? "the same tokens" : "FAILED") << " up to step " << exact_until << " (the batches alike)\n";
    return all_ok && draws_ok && parked_ok && spec_ok && jump_ok && overlap_ok ? 0 : 1;
}
