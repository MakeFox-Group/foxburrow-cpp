// gemma4_attention_check — the tensor-core attention kernels against the
// reference kernels on random paged data: decode steps (split key ranges),
// a mixed prompt step with an image span, then the time of each on an 8K
// context. All of it for each pool element ([llm] kv_dtype): bf16, fp8
// e4m3fn and fp8 e5m2, an fp8 pool holding the bf16 pool's values rounded;
// the kernels are judged against the arithmetic on the values the pool
// holds, and an fp8 pool's outputs are shown against the bf16 pool's (what
// the rounding costs; not judged here, the quality gate judges it).
//
//   gemma4_attention_check [cuda index]

#include "foxburrow/card_lock.hpp"
#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_ops.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <limits>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace foxburrow::gemma4;

namespace {

constexpr int kRows = 20;          // batch rows (sequences)
constexpr int kMaxPages = 4096;    // table width: 4096 × 16 = 65536 sliding positions
constexpr int kPoolPages = 900;
constexpr int kWindow = 1024;
constexpr int kSlidingGroup = 3, kSlidingSlot = 2, kGlobalSlot = 4;

int failures = 0;

struct Step {
    std::vector<std::int32_t> positions, rows, visible;
    std::vector<std::pair<std::int32_t, std::int32_t>> runs;
    bool prompt = false;
    void add_run(int row, int from, int count, int image_from = -1, int image_to = -1) {
        runs.emplace_back(static_cast<std::int32_t>(positions.size()), count);
        prompt = prompt || count > 1;
        for (int p = from; p < from + count; ++p) {
            positions.push_back(p);
            rows.push_back(row);
            visible.push_back(p >= image_from && p < image_to ? image_to - 1 : p);
        }
    }
};

// The step on the card; a prompt step's prompt runs get their global keys
// formed ahead, as the engine's do, up to `max_keys` (the fixture's
// context), unless `form_keys` is false (each tile forms its own).
AttentionStep upload(const Step& s, const torch::Tensor& tables, bool form_keys = true,
                     std::int64_t max_keys = kMaxPages * 16) {
    const auto dev = tables.device();
    auto put = [&](const std::vector<std::int32_t>& v) {
        return torch::tensor(std::vector<std::int32_t>(v), torch::kInt32).to(dev);
    };
    AttentionStep a;
    a.positions = put(s.positions);
    a.rows = put(s.rows);
    a.visible_end = put(s.visible);
    a.page_tables = tables;
    if (s.prompt) {
        a.global_tiles = put(attention_tiles(s.runs, kGlobalTileTokens)).view({-1, 2});
        a.sliding_tiles = put(attention_tiles(s.runs, kSlidingTileTokens)).view({-1, 2});
        if (form_keys) {   // (as the engine: each run's row, its keys to the run's end, its tokens)
            std::vector<std::array<std::int64_t, 3>> candidates;
            for (const auto& [at, count] : s.runs)
                if (count > 1)
                    candidates.push_back({s.rows[static_cast<std::size_t>(at)],
                                          static_cast<std::int64_t>(s.positions[static_cast<std::size_t>(at + count - 1)]) + 1,
                                          count});
            attach_prompt_keys(a, std::move(candidates), prompt_key_scratch(max_keys, dev), tables.size(1), dev);
        }
    }
    return a;
}

struct Fixture {
    // pool: the kernels'; wide: its values as bf16 (every fp8 value is one),
    // the emulation's; bf16: the bf16 pool an fp8 one was rounded from
    // (itself, for the bf16 pool)
    torch::Tensor pool, wide, bf16, tables, k_norm, inv_freq;
    std::vector<std::int32_t> host_tables;
};

// The verified reference forward pass's arithmetic (gemma4_model.cpp,
// ReferenceModel::attention): keys and values as the cache holds them -- a
// global key is RoPE(n * k_norm) rounded to bf16 -- then fp32 scores,
// softmax and value sums. Computed run by run from the pool's pages.
torch::Tensor emulate(const Fixture& f, const Step& s, const torch::Tensor& q, bool global) {
    const int D = global ? 512 : 256, KV = global ? 2 : 8, PAGE = global ? 64 : 16;
    const int group = global ? 0 : kSlidingGroup, slot = global ? kGlobalSlot : kSlidingSlot;
    const auto dev = q.device();
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    const auto flat = f.wide.view({-1});
    auto out = torch::empty({q.size(0), 16, D}, q.options().dtype(torch::kFloat32));
    for (const auto& [first, count] : s.runs) {
        const int row = s.rows[static_cast<std::size_t>(first)];
        int lo = 1 << 30, hi = -1;
        for (int i = first; i < first + count; ++i) {
            const int pos = s.positions[static_cast<std::size_t>(i)];
            lo = std::min(lo, global ? 0 : std::max(0, pos - (kWindow - 1)));
            hi = std::max(hi, global ? pos : s.visible[static_cast<std::size_t>(i)]);
        }
        const int S = hi - lo + 1;
        std::vector<std::int64_t> base(static_cast<std::size_t>(S));
        for (int k = lo; k <= hi; ++k) {
            const auto page = f.host_tables[static_cast<std::size_t>((group * kRows + row) * kMaxPages + k / PAGE)];
            base[static_cast<std::size_t>(k - lo)] = (static_cast<std::int64_t>(page) * 5 + slot) * kRegion
                                                   + static_cast<std::int64_t>(k % PAGE) * D;
        }
        const auto index = torch::tensor(base, torch::kInt64).to(dev).view({S, 1, 1})
                         + torch::arange(KV, i64).view({1, KV, 1}) * (PAGE * D) + torch::arange(D, i64).view({1, 1, D});
        torch::Tensor keys, values;
        if (global) {
            const auto n = flat.index({index}).to(torch::kFloat32);
            const auto x = n * f.k_norm.to(torch::kFloat32);
            const auto angle = torch::arange(lo, hi + 1, i64).to(torch::kFloat32).unsqueeze(1) * f.inv_freq.unsqueeze(0);
            const auto c = angle.cos().unsqueeze(1), sn = angle.sin().unsqueeze(1);
            const auto a = x.narrow(2, 0, 256), b = x.narrow(2, 256, 256);
            keys = torch::cat({a * c - b * sn, b * c + a * sn}, 2).to(torch::kBFloat16).to(torch::kFloat32);
            values = n;
        } else {
            keys = flat.index({index}).to(torch::kFloat32);
            values = flat.index({index + KV * PAGE * D}).to(torch::kFloat32);
        }
        keys = keys.repeat_interleave(16 / KV, 1);
        values = values.repeat_interleave(16 / KV, 1);
        const auto key_pos = torch::arange(lo, hi + 1, i64);
        for (int t0 = first; t0 < first + count; t0 += 256) {
            const int n = std::min(256, first + count - t0);
            std::vector<std::int64_t> qlo(static_cast<std::size_t>(n)), qhi(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                const int pos = s.positions[static_cast<std::size_t>(t0 + i)];
                qlo[static_cast<std::size_t>(i)] = global ? 0 : std::max(0, pos - (kWindow - 1));
                qhi[static_cast<std::size_t>(i)] = global ? pos : s.visible[static_cast<std::size_t>(t0 + i)];
            }
            const auto qa = torch::tensor(qlo, torch::kInt64).to(dev).unsqueeze(1);
            const auto qb = torch::tensor(qhi, torch::kInt64).to(dev).unsqueeze(1);
            const auto allowed = key_pos.unsqueeze(0).ge(qa).logical_and(key_pos.unsqueeze(0).le(qb));
            auto scores = torch::einsum("thd,shd->hts", {q.narrow(0, t0, n).to(torch::kFloat32), keys});
            scores = scores.masked_fill(allowed.logical_not().unsqueeze(0), -std::numeric_limits<float>::infinity());
            out.narrow(0, t0, n).copy_(torch::einsum("hts,shd->thd", {torch::softmax(scores, -1), values}));
        }
    }
    return out;
}

double max_diff(const torch::Tensor& a, const torch::Tensor& b) {
    return (a.to(torch::kFloat32) - b.to(torch::kFloat32)).abs().max().item<double>();
}

// A tensor's bits, for comparing pools of any element exactly.
torch::Tensor bits(const torch::Tensor& t) { return t.view(t.element_size() == 1 ? torch::kUInt8 : torch::kInt16); }

// The kernels' fp8 decode against torch's (both exact), every byte: a finite
// value or an infinity bit for bit, a NaN a NaN (its payload aside).
void decode_check(torch::ScalarType dtype, const torch::Device& device) {
    const auto bytes = torch::arange(256, torch::TensorOptions().dtype(torch::kInt32)).to(torch::kUInt8).to(device);
    const auto fp8 = bytes.view(dtype);
    const auto want = fp8.to(torch::kBFloat16);
    const auto got = kv_widen(fp8);
    const auto nan = torch::isnan(want);
    const bool same = torch::equal(nan, torch::isnan(got))
                   && torch::equal(bits(got).masked_select(nan.logical_not()), bits(want).masked_select(nan.logical_not()));
    if (!same) ++failures;
    std::printf("decode of all 256 bytes (%lld NaN): %s\n", static_cast<long long>(nan.sum().item<std::int64_t>()),
                same ? "identical to torch's" : "DIFFERS from torch's");
}

// The kernels' fp8 encode (a KV write) against torch's rounding of the same
// bf16 values (round to nearest even), one token a row. The first seven of
// the first row's first head are checked alone (torch's conversion does not
// saturate): far past the largest finite value, both signs; a NaN, which
// must stay one; both infinities; and two just past the largest, past the
// midpoint to the next step where rounding, not clamping, goes over (e4m3:
// 448's next step, 480, is NaN's pattern; 464, the midpoint, ties to even
// 448, so 472 and 476; e5m2: 61440, the midpoint, ties to even 65536,
// infinity, and 65024): all but the NaN saturate. No nonzero byte of the
// pool is written outside the spans checked.
void encode_check(const Fixture& f, torch::ScalarType dtype, const torch::Device& device) {
    Step s;
    for (int b = 0; b < 4; ++b) s.add_run(b, 100 + 977 * b, 1);
    const auto step = upload(s, f.tables);
    const auto opts = torch::TensorOptions().device(device);
    auto k = (torch::randn({4, 8, 256}, opts) * 2.0).to(torch::kBFloat16);
    const auto v = (torch::randn({4, 8, 256}, opts) * 2.0).to(torch::kBFloat16);
    const bool e4m3 = dtype == torch::kFloat8_e4m3fn;
    const float largest = e4m3 ? 448.f : 57344.f;
    // (the last two exact in bf16, between the largest and the next step past
    // it; 1e6 is 999,424 in bf16, past the largest either way. Only this
    // row's sliding K gets them: every write, K, V and global, goes through
    // the one KvFp8::enc.)
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> edge = {e4m3 ? 1000.f : 1e6f, e4m3 ? -1000.f : -1e6f, std::nanf(""), inf, -inf,
                                     e4m3 ? 472.f : 61440.f, e4m3 ? 476.f : 65024.f};
    for (std::size_t i = 0; i < edge.size(); ++i) k.index_put_({0, 0, static_cast<std::int64_t>(i)}, edge[i]);
    auto pool = torch::zeros({kPoolPages, 5, kRegion}, opts.dtype(dtype));
    kv_write_sliding(pool, kSlidingGroup, kSlidingSlot, k, v, step);
    const auto flat = pool.view({-1});
    const auto edges = static_cast<long long>(edge.size());
    bool same = true;
    long long written_nonzero = 0;
    for (int b = 0; b < 4; ++b) {
        const int pos = s.positions[static_cast<std::size_t>(b)];
        const auto page = f.host_tables[static_cast<std::size_t>((kSlidingGroup * kRows + b) * kMaxPages + pos / 16)];
        const long long base = (static_cast<long long>(page) * 5 + kSlidingSlot) * kRegion;
        for (int head = 0; head < 8; ++head) {
            const long long kat = base + (static_cast<long long>(head) * 16 + pos % 16) * 256;
            const auto got_k = flat.narrow(0, kat, 256).contiguous(), got_v = flat.narrow(0, kat + 8 * 16 * 256, 256).contiguous();
            for (const auto* t : {&got_k, &got_v}) written_nonzero += bits(*t).ne(0).sum().item<std::int64_t>();
            auto want_k = k[b][head].to(dtype);
            if (b == 0 && head == 0) {
                const auto got = got_k.narrow(0, 0, edges).to(torch::kFloat32).cpu();
                const float expect[] = {largest, -largest, 0.f, largest, -largest, largest, largest};
                for (long long i = 0; i < edges; ++i)
                    same = same && (i == 2 ? std::isnan(got[i].item<float>()) : got[i].item<float>() == expect[i]);
                want_k = torch::cat({got_k.narrow(0, 0, edges), want_k.narrow(0, edges, 256 - edges)});
            }
            same = same && torch::equal(bits(got_k), bits(want_k.contiguous()))
                        && torch::equal(bits(got_v), bits(v[b][head].to(dtype).contiguous()));
        }
    }
    const long long pool_nonzero = bits(pool).ne(0).sum().item<std::int64_t>();
    same = same && pool_nonzero == written_nonzero;
    if (!same) ++failures;
    std::printf("encode of 4 tokens' K and V (past the largest, NaN, infinities among them): %s\n",
                same ? "identical to torch's rounding, the edges saturated or NaN, no stray write" : "DIFFERS");
}

// An fp8 pool's output against the bf16 pool's: the rounding's cost.
void rounding(const std::string& what, const torch::Tensor& fp8, const torch::Tensor& bf16) {
    const auto diff = (fp8.to(torch::kFloat32) - bf16.to(torch::kFloat32)).abs();
    std::printf("%-36s vs the bf16 pool: max|d| %.2e  mean|d| %.2e  (%.2f%% of mean|out|)\n", what.c_str(),
                diff.max().item<double>(), diff.mean().item<double>(),
                100.0 * diff.mean().item<double>() / bf16.to(torch::kFloat32).abs().mean().item<double>());
}

void compare(const std::string& what, const torch::Tensor& got, const torch::Tensor& old_kernel, const torch::Tensor& want) {
    const auto diff = (got.to(torch::kFloat32) - want).abs();
    const double max_abs = diff.max().item<double>();
    const double mean_abs = diff.mean().item<double>();
    const double scale = want.abs().mean().item<double>();
    const bool finite = torch::isfinite(got).all().item<bool>();
    // The output is bf16: one rounding step is 2^-8 of the value. On average
    // the kernel must stay within that of the reference, and never 2e-2 off.
    const bool ok = finite && max_abs < 2e-2 && mean_abs < 0.004 * scale + 2e-4;
    if (!ok) ++failures;
    std::printf("%-36s %s  max|d| %.2e  mean|d| %.2e  (simple kernel: max|d| %.2e)  mean|ref| %.3f%s\n", what.c_str(),
                ok ? "ok  " : "FAIL", max_abs, mean_abs, max_diff(old_kernel, want), scale, finite ? "" : "  NON-FINITE");
}

void run_case(const Fixture& f, const std::string& name, const Step& s, double q_scale, std::mt19937_64& rng) {
    const auto step = upload(s, f.tables);
    const auto T = static_cast<std::int64_t>(s.positions.size());
    const auto opts = f.pool.options();
    torch::manual_seed(rng());
    const auto qs = (torch::randn({T, 16, 256}, opts.dtype(torch::kFloat32)) * q_scale).to(torch::kBFloat16);
    const auto qg = (torch::randn({T, 16, 512}, opts.dtype(torch::kFloat32)) * q_scale).to(torch::kBFloat16);
    const auto sliding = attention_sliding(qs, f.pool, kSlidingGroup, kSlidingSlot, step, kWindow);
    compare(name + " sliding", sliding, attention_sliding_reference(qs, f.pool, kSlidingGroup, kSlidingSlot, step, kWindow),
            emulate(f, s, qs, false));
    const auto global = attention_global(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, step);
    compare(name + " global", global, attention_global_reference(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, step),
            emulate(f, s, qg, true));
    if (f.pool.scalar_type() != torch::kBFloat16) {
        rounding(name + " sliding", sliding, attention_sliding(qs, f.bf16, kSlidingGroup, kSlidingSlot, step, kWindow));
        rounding(name + " global", global, attention_global(qg, f.bf16, kGlobalSlot, f.k_norm, f.inv_freq, step));
    }
    if (s.prompt) {
        // Keys formed ahead (form_keys_kernel) against each tile forming its
        // own: the same keys, so the same output, bit for bit. Again with a
        // cap of 3,000 keys, which leaves some rows forming their own.
        const auto own = attention_global(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, upload(s, f.tables, false));
        const auto capped = upload(s, f.tables, true, 3000);
        const bool same = torch::equal(global, own)
                       && torch::equal(attention_global(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, capped), own);
        if (!same) ++failures;
        std::printf("%-36s %s (capped: %zu rows formed ahead)\n", (name + " global, keys formed ahead").c_str(),
                    same ? "identical to each tile forming its own" : "DIFFER from each tile forming its own",
                    capped.prompt_keys.size());
    }
}

template <typename Fn>
double time_ms(Fn&& fn, int reps) {
    fn();
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, stream);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(b, stream);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

void time_case(const Fixture& f, const std::string& name, const Step& s, int reps) {
    const auto step = upload(s, f.tables);
    const auto T = static_cast<std::int64_t>(s.positions.size());
    const auto opts = f.pool.options();
    const auto qs = (torch::randn({T, 16, 256}, opts.dtype(torch::kFloat32)) * 0.06).to(torch::kBFloat16);
    const auto qg = (torch::randn({T, 16, 512}, opts.dtype(torch::kFloat32)) * 0.04).to(torch::kBFloat16);
    const double s_new = time_ms([&] { (void)attention_sliding(qs, f.pool, kSlidingGroup, kSlidingSlot, step, kWindow); }, reps);
    const double s_ref = time_ms([&] { (void)attention_sliding_reference(qs, f.pool, kSlidingGroup, kSlidingSlot, step, kWindow); }, reps);
    const double g_new = time_ms([&] { (void)attention_global(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, step); }, reps);
    const double g_ref = time_ms([&] { (void)attention_global_reference(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, step); }, reps);
    // Decode steps: the cache bytes the step reads, each sequence's key range
    // once (K and V of 8 heads of 256 in the window; n of 2 heads of 512 at a
    // global layer). A prompt step re-reads keys tile by tile and is bound by
    // its arithmetic, so no rate is printed for it.
    double s_bytes = 0, g_bytes = 0;
    bool decode = true;
    const auto element = static_cast<double>(f.pool.element_size());
    for (const auto& [first, count] : s.runs) {
        decode = decode && count == 1;
        const int pos = s.positions[static_cast<std::size_t>(first)];
        s_bytes += static_cast<double>(pos - std::max(0, pos - (kWindow - 1)) + 1) * 8 * 256 * 2 * element;
        g_bytes += static_cast<double>(pos + 1) * 2 * 512 * element;
    }
    const auto rate = [&](double bytes, double ms) {
        char buf[32];
        if (decode) std::snprintf(buf, sizeof buf, ", %4.0f GB/s", bytes / ms / 1e6);
        else buf[0] = '\0';
        return std::string(buf);
    };
    std::printf("%-30s sliding %8.3f ms (reference %8.3f, %5.1fx%s)   global %8.3f ms (reference %8.3f, %5.1fx%s)\n",
                name.c_str(), s_new, s_ref, s_ref / s_new, rate(s_bytes, s_new).c_str(), g_new, g_ref, g_ref / g_new,
                rate(g_bytes, g_new).c_str());
    if (s.prompt) {
        const auto own = upload(s, f.tables, false);
        const double g_own = time_ms([&] { (void)attention_global(qg, f.pool, kGlobalSlot, f.k_norm, f.inv_freq, own); }, reps);
        std::printf("%-30s global with each tile forming its own keys %8.3f ms\n", "", g_own);
    }
}

// The kernels against the emulation, then the prologues against the
// launches they replace, on f's pool.
void checks(const Fixture& f, std::mt19937_64& rng, const torch::Device& device) {
    // Decodes: one token per sequence at assorted positions (split key ranges).
    for (const double q_scale : {0.04, 0.3}) {
        const std::string tag = q_scale < 0.1 ? " (soft)" : " (sharp)";
        for (const int B : {1, 3, 16}) {
            Step s;
            const int positions[] = {0, 5, 63, 64, 1023, 1024, 1500, 4095, 8191, 9000, 17, 2047, 777, 3333, 6000, 10000};
            for (int b = 0; b < B; ++b) s.add_run(b, positions[(b * 5 + B) % 16], 1);
            run_case(f, "decode B=" + std::to_string(B) + tag, s, q_scale, rng);
        }
        // A prompt step: one sequence's chunk with an image inside, a second
        // chunk deep in its context, and decodes of other sequences.
        {
            Step s;
            s.add_run(0, 0, 700, 100, 380);
            s.add_run(1, 5000, 333, 5100, 5300);
            s.add_run(2, 8000, 1);
            s.add_run(3, 12, 1);
            s.add_run(4, 2040, 9);
            run_case(f, "mixed prompt step" + tag, s, q_scale, rng);
        }
        {
            Step s;
            s.add_run(5, 6144, 2048);
            run_case(f, "prompt 2048 at 6144" + tag, s, q_scale, rng);
        }
    }

    // The one-launch prologues against the four launches they replace (q's
    // norm_rope; k's norm_rope or n's rms_norm; v's rms_norm; the KV write),
    // each on its own copy of the pool: q and every pool element identical.
    {
        const int positions[] = {0, 5, 63, 64, 1023, 1024, 1500, 4095, 8191, 9000, 17, 2047, 777, 3333, 6000, 10000};
        const auto opts = torch::TensorOptions().device(device);
        const auto norm = [&](int D) { return (1.0 + 0.2 * torch::randn({D}, opts)).to(torch::kBFloat16); };
        std::vector<float> sliding_inv(128);
        for (int p = 0; p < 128; ++p) sliding_inv[static_cast<std::size_t>(p)] = static_cast<float>(std::pow(1e4, -2.0 * p / 256.0));
        const auto sliding_freq = torch::tensor(sliding_inv).to(device);
        for (const int B : {1, 3, 16}) {
            Step s;
            for (int b = 0; b < B; ++b) s.add_run(b, positions[(b * 7 + B) % 16], 1);
            const auto step = upload(s, f.tables);
            const auto pos64 = step.positions.to(torch::kInt64);
            for (const bool global : {false, true}) {
                const int D = global ? 512 : 256, KV = global ? 2 : 8;
                const auto qp = (torch::randn({B, 16 * D}, opts) * 3.0).to(torch::kBFloat16);
                const auto kp = (torch::randn({B, KV * D}, opts) * 3.0).to(torch::kBFloat16);
                const auto vp = (torch::randn({B, KV * D}, opts) * 3.0).to(torch::kBFloat16);
                const auto q_norm = norm(D), k_norm = norm(D);
                const auto& freq = global ? f.inv_freq : sliding_freq;
                auto fused_pool = f.pool.clone(), chain_pool = f.pool.clone();
                torch::Tensor fused_q, chain_q;
                if (global) {
                    fused_q = global_prologue(qp, kp, q_norm, pos64, freq, 1e-6, fused_pool, kGlobalSlot, step);
                    chain_q = norm_rope(qp.view({B, 16, D}), q_norm, pos64, freq, 1e-6);
                    kv_write_global(chain_pool, kGlobalSlot,
                                    ops::rms_norm(kp.view({B, KV, D}), torch::Tensor(), 1e-6).contiguous(), step);
                } else {
                    fused_q = sliding_prologue(qp, kp, vp, q_norm, k_norm, pos64, freq, 1e-6, fused_pool, kSlidingGroup,
                                               kSlidingSlot, step);
                    chain_q = norm_rope(qp.view({B, 16, D}), q_norm, pos64, freq, 1e-6);
                    kv_write_sliding(chain_pool, kSlidingGroup, kSlidingSlot,
                                     norm_rope(kp.view({B, KV, D}), k_norm, pos64, freq, 1e-6),
                                     ops::rms_norm(vp.view({B, KV, D}), torch::Tensor(), 1e-6).contiguous(), step);
                }
                const bool same = torch::equal(fused_q, chain_q) && torch::equal(bits(fused_pool), bits(chain_pool));
                std::printf("prologue %s B=%d: %s\n", global ? "global" : "sliding", B, same ? "identical" : "DIFFER");
                if (!same) ++failures;
            }
        }
    }
}

void times(const Fixture& f) {
    std::printf("\ntimes (mean of 10):\n");
    {
        Step s;
        s.add_run(0, 8191, 1);
        time_case(f, "decode B=1 at 8K", s, 10);
    }
    {
        Step s;
        for (int b = 0; b < 16; ++b) s.add_run(b, 8191 - b * 37, 1);
        time_case(f, "decode B=16 at 8K", s, 10);
    }
    // The owner's workload: 3-4 conversations at once at 32-64K.
    for (const int at : {32767, 65535}) {
        for (const int B : {1, 4}) {
            Step s;
            for (int b = 0; b < B; ++b) s.add_run(b, at - b * 61, 1);
            time_case(f, "decode B=" + std::to_string(B) + " at " + std::to_string((at + 1) / 1024) + "K", s, 10);
        }
    }
    {
        Step s;
        s.add_run(0, 0, 2048);
        time_case(f, "prompt 2048 at 0", s, 10);
    }
    {
        Step s;
        s.add_run(5, 6144, 2048);
        time_case(f, "prompt 2048 at 6144", s, 10);
    }
    {
        Step s;   // a 30K prompt's last chunk
        s.add_run(6, 28672, 2048);
        time_case(f, "prompt 2048 at 28672", s, 10);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const int index = argc > 1 ? std::stoi(argv[1]) : 0;
    foxburrow::hold_card_for_tool(index);   // (one process per card, before its first context)
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(index));
    const c10::cuda::CUDAGuard guard(device);
    torch::NoGradGuard no_grad;
    if (!attention_tensor_cores_supported(device)) {
        std::fprintf(stderr, "this card cannot run the tensor-core kernels\n");
        return 2;
    }
    std::mt19937_64 rng(20261016);
    torch::manual_seed(7);
    Fixture f;
    // Unit-scale keys and values, as the cache holds (n has unit RMS).
    f.bf16 = torch::randn({kPoolPages, 5, kRegion}, torch::TensorOptions().device(device).dtype(torch::kBFloat16));
    std::vector<std::int32_t> tables(static_cast<std::size_t>(6 * kRows * kMaxPages));
    std::uniform_int_distribution<std::int32_t> page(0, kPoolPages - 1);
    for (auto& t : tables) t = page(rng);
    f.host_tables = tables;
    f.tables = torch::tensor(tables, torch::kInt32).view({6, kRows, kMaxPages}).to(device);
    f.k_norm = (1.0 + 0.2 * torch::randn({512}, torch::TensorOptions().device(device))).to(torch::kBFloat16);
    // Proportional RoPE: 64 of the 256 pairs rotate.
    std::vector<float> inv(256, 0.f);
    for (int p = 0; p < 64; ++p) inv[static_cast<std::size_t>(p)] = static_cast<float>(std::pow(1e6, -2.0 * p / 512.0));
    f.inv_freq = torch::tensor(inv).to(device);

    for (const auto dtype : {torch::kBFloat16, torch::kFloat8_e4m3fn, torch::kFloat8_e5m2}) {
        std::printf("\n== pool of %s ==\n", c10::toString(dtype));
        f.pool = dtype == torch::kBFloat16 ? f.bf16 : f.bf16.to(dtype);
        f.wide = f.pool.to(torch::kBFloat16);
        if (dtype != torch::kBFloat16) {
            decode_check(dtype, device);
            encode_check(f, dtype, device);
        }
        checks(f, rng, device);
        times(f);
    }
    std::printf("\n%s\n", failures ? "FAILED" : "all agree");
    return failures ? 1 : 0;
}
