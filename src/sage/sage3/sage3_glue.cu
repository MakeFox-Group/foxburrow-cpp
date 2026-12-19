#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/plan_access.hpp"
// SageAttention3 orchestration -- C++ port of sageattn3/api.py's
// sageattn3_blackwell(). See include/foxburrow/sage3.hpp.

#include "foxburrow/sage3.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/nn/functional.h>

#include <cuda_bf16.h>

#include <vector>
#include <optional>

// Vendored entry points (api.cu / fp4_quantization_4d.cu).
std::vector<at::Tensor>
mha_fwd(at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
        const at::Tensor& sfq, const at::Tensor& sfk, const at::Tensor& sfv,
        const at::Tensor& delta_s, int unpadded_k,
        c10::optional<at::Tensor>& out_, const float softmax_scale,
        bool is_causal, bool per_block_mean, bool is_bf16);
void scaled_fp4_quant(torch::Tensor const& input, torch::Tensor const& output,
                      torch::Tensor const& output_sf, int tensor_layout);
void scaled_fp4_quant_permute(torch::Tensor const& input, torch::Tensor const& output,
                              torch::Tensor const& output_sf, int tensor_layout);
void scaled_fp4_quant_trans(torch::Tensor const& input, torch::Tensor const& output,
                            torch::Tensor const& output_sf, int tensor_layout);

namespace foxburrow::sage3 {

namespace {

constexpr int kGroup = 128;   // token group for Q smoothing (their GROUP_SIZE)

// Per-128-token-group mean removal for Q: one block per (b, h, group); each
// thread owns one of the D channels, walks the 128 tokens, writes the mean to
// qm and the centred values back to q_out. Mirrors their triton group_mean.
// q and q_out may be the SAME buffer (attention_owned centres in place): a
// thread reads its channel's 128 tokens, then writes them, and touches no
// other thread's elements -- so neither is declared restrict.
template <typename T>
__global__ void group_mean_kernel(const T* q,
                                  T* q_out,
                                  T* __restrict__ qm,
                                  long long H, long long L, int D,
                                  long long groups)
{
    const long long bh = blockIdx.x;          // b * H + h
    const long long g  = blockIdx.y;          // token group
    const int d = threadIdx.x;
    if (d >= D) return;
    const long long base = (bh * L + g * kGroup) * D + d;
    float sum = 0.f;
    for (int t = 0; t < kGroup; ++t)
        sum += static_cast<float>(q[base + static_cast<long long>(t) * D]);
    const float mean = sum / kGroup;
    qm[(bh * groups + g) * D + d] = static_cast<T>(mean);
    for (int t = 0; t < kGroup; ++t) {
        const long long i = base + static_cast<long long>(t) * D;
        q_out[i] = static_cast<T>(static_cast<float>(q[i]) - mean);
    }
}

// FP4 quantisation, mirroring scale_and_quant_fp4{,_permute,_trans} (mode 0, 1, 2: V's transposed layout).
std::pair<torch::Tensor, torch::Tensor> quant(const torch::Tensor& x, int mode) {
    const auto b = fb::dim(x, 0), h = fb::dim(x, 1), n = fb::dim(x, 2), d = fb::dim(x, 3);
    using foxburrow::plan::floordiv;
    torch::Tensor packed, sf;
    if (mode == 2) {
        packed = fb::empty({b, h, d, floordiv(n, 2)}, x.options().dtype(torch::kUInt8));
        sf     = fb::empty({b, h, d, floordiv(n, 16)}, x.options().dtype(at::kFloat8_e4m3fn));
    } else {
        packed = fb::empty({b, h, n, floordiv(d, 2)}, x.options().dtype(torch::kUInt8));
        sf     = fb::empty({b, h, n, floordiv(d, 16)}, x.options().dtype(at::kFloat8_e4m3fn));
    }
    if (x.is_meta()) return std::make_pair(packed, sf);
    if (mode == 0)      scaled_fp4_quant(x, packed, sf, 1);
    else if (mode == 1) scaled_fp4_quant_permute(x, packed, sf, 1);
    else                scaled_fp4_quant_trans(x, packed, sf, 1);
    return std::make_pair(packed, sf);
}

// Attention is head-independent, so the kernel runs in head chunks: identical math, a few more launches.
// What is chunked is delta_s ([1, heads, groups, keys] fp32, and its bf16 product beside it while it is cast),
// the one allocation here that is quadratic in the sequence: whole, it was a single 3.1 GiB ask at 10 s
// 768x768 (44,330 tokens, 56 heads), the ask that looped that clip out of memory.
//
// kDeltaChunkBytes is a TILE SIZE, as kGroup and the SDXL query tile are: it is not a size anything is
// admitted by (a plan charges the bytes each chunk really asks, traced from these same formulas), and it is
// not the kernel's limit. It trades launches for transient bytes: a chunk is a bmm, a cast and one mha_fwd,
// 50 blocks a forward, so a clip cut into n chunks pays 50 (n - 1) more of each per forward. Small clips
// resolve to one chunk (no cost); 10 s 768x768 to 5 (12 heads each); from about 146k tokens one head alone is
// 666 MiB and the chunk is one head whatever the tile says. Read against the alternatives (plan item 2.6,
// docs/plans/plan-missed-items-2026-12-18.md): one head always costs 55 more chunks a block at every size,
// seconds on a small clip; a chunk bounded by the attention's own output grows with the sequence and asks
// three times this at 146k tokens; a ladder the scheduler chooses from is a second multi-second trace of the
// whole sampler per key.
// Chunking relies on B==1 for contiguous narrows (H3 always calls with B==1); any other batch takes the
// whole tensor.
constexpr std::int64_t kDeltaChunkBytes = std::int64_t{768} << 20;
foxburrow::plan::Dim head_chunk(const foxburrow::plan::Dim& batch, const foxburrow::plan::Dim& heads,
                                const foxburrow::plan::Dim& groups, const foxburrow::plan::Dim& keys) {
    using foxburrow::plan::Dim;
    if (batch != 1) return heads;
    const auto per_head = groups * keys * 4;
    return foxburrow::plan::max(Dim(1), foxburrow::plan::min(foxburrow::plan::floordiv(Dim(kDeltaChunkBytes), per_head), heads));
}

// [B, H, L, D] at whole groups of 128 tokens, its rows past L zeros: one new contiguous tensor whatever L
// is. (A pad that only aligns never decides anything: an L that is a multiple of 128 and one that is not
// allocate alike, so a plan has no "is L a multiple" branch to split on. Plan design E20.)
torch::Tensor pad128(const torch::Tensor& x) {
    const auto L = fb::dim(x, 2);
    const auto padded = foxburrow::plan::align_up(L, kGroup);
    auto out = fb::empty({fb::dim(x, 0), fb::dim(x, 1), padded, fb::dim(x, 3)}, x.options());
    fb::narrow(out, 2, 0, L).copy_(x);
    // (a job: plain numbers. Zeroing allocates nothing, so a planning trace has nothing to record for it.)
    if (!x.is_meta() && padded.value() > L.value()) fb::narrow(out, 2, L, padded - L).zero_();
    return out;
}

// delta_s for the heads [h0, h0 + hn): the group means against the keys, [B, hn, groups, L] in fp32. One
// bmm over the batch and the heads folded together, which is what fb::matmul's batched path comes to,
// written here without matmul's "is a batch size 1" broadcast test: on a chunk of heads that test is a
// decision by the chunk's size (a last chunk of one head), and it split plans (plan design E20).
torch::Tensor delta_s_chunk(const torch::Tensor& qm, const torch::Tensor& k,
                            const foxburrow::plan::Dim& h0, const foxburrow::plan::Dim& hn) {
    const auto batch = fb::dim(qm, 0) * hn;
    const auto means = fb::reshape(fb::narrow(qm, 1, h0, hn), {batch, fb::dim(qm, 2), fb::dim(qm, 3)});
    const auto keys = fb::reshape(fb::narrow(k, 1, h0, hn), {batch, fb::dim(k, 2), fb::dim(k, 3)});
    const auto product = at::bmm(means, keys.transpose(1, 2)).to(torch::kFloat32).contiguous();
    return fb::view(product, {fb::dim(qm, 0), hn, fb::dim(qm, 2), fb::dim(k, 2)});
}

}  // namespace

bool available(torch::Device device) {
    if (device.is_meta()) {
        const auto* scope = MetaOperatorPlanningScope::current();
        TORCH_CHECK(scope, "Sage3 metadata hardware query needs native target");
        device = torch::Device(torch::kCUDA, scope->cuda_index());
    }
    if (!device.is_cuda()) return false;
    const auto* p = at::cuda::getDeviceProperties(device.index());
    return p->major == 12 && (p->minor == 0 || p->minor == 1);
}

torch::Tensor attention(const torch::Tensor& q_in, const torch::Tensor& k_in,
                        const torch::Tensor& v_in)
{
    TORCH_CHECK(q_in.dim() == 4 && q_in.size(-1) <= 128,
                "sage3: expected [B, H, L, D<=128]");
    std::optional<c10::cuda::CUDAGuard> guard;
    if (q_in.is_cuda()) guard.emplace(q_in.device());
    const auto QL = fb::dim(q_in, 2);
    const auto KL = fb::dim(k_in, 2);
    const bool is_bf16 = q_in.scalar_type() == torch::kBFloat16;

    // preprocess_qkv: centre K along tokens, pad everything to 128.
    auto k = [&] {
        const auto keys = k_in.contiguous();
        return keys - foxburrow::reduce_tensor(keys, 2, foxburrow::Fp32Reduction::Mean, true);
    }();
    auto q = pad128(q_in);
    k = pad128(k);
    auto v = pad128(v_in);

    // Q group-mean smoothing (their triton_group_mean).
    const auto B = fb::dim(q, 0), H = fb::dim(q, 1), L = fb::dim(q, 2);
    const int D = static_cast<int>(fb::raw_size(q, 3));
    const auto groups = foxburrow::plan::floordiv(L, kGroup);
    auto q_out = at::empty_like(q);
    auto qm = fb::empty({B, H, groups, D}, q.options());
    if (!q.is_meta()) {
        const auto b = B.value(), h = H.value(), l = L.value(), gs = groups.value();   // (a job: plain numbers)
        dim3 grid(static_cast<unsigned>(b * h), static_cast<unsigned>(gs));
        auto stream = at::cuda::getCurrentCUDAStream(q.device().index());
        if (is_bf16) {
            group_mean_kernel<__nv_bfloat16><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(q_out.mutable_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(qm.mutable_data_ptr()),
                h, l, D, gs);
        } else {
            group_mean_kernel<__half><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(q.const_data_ptr()),
                reinterpret_cast<__half*>(q_out.mutable_data_ptr()),
                reinterpret_cast<__half*>(qm.mutable_data_ptr()),
                h, l, D, gs);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // delta_s ([B, H, L/128, L] fp32) is computed per HEAD CHUNK below: it is
    // QUADRATIC in sequence length, and at the 10s/768x768 geometry the full
    // tensor was a single ~3.1 GiB allocation (plus its bf16 matmul
    // intermediate) -- the exact ask that OOM-looped that clip.

    // FP4 quantisation, mirroring scale_and_quant_fp4{,_permute,_trans}.
    auto [q4, qs] = quant(q_out, 0);
    auto [k4, ks] = quant(k, 1);
    auto [v4, vs] = quant(v, 2);

    const float softmax_scale =
        std::pow(static_cast<float>(fb::raw_size(q4, -1) * 2), -0.5f);
    const auto hc = head_chunk(B, H, fb::dim(qm, 2), fb::dim(k, 2));
    std::vector<torch::Tensor> ochunks;
    fb::plan_chunks("sage3_heads", H, hc, [&](const foxburrow::plan::Dim& h0, const foxburrow::plan::Dim& hn) {
        auto delta_c = delta_s_chunk(qm, k, h0, hn);
        c10::optional<at::Tensor> out_opt;   // kernel allocates
        auto q4c = fb::narrow(q4, 1, h0, hn);   // mha_fwd takes q by non-const ref
        if (q4c.is_meta()) {
            auto output = fb::empty({B, hn, fb::dim(q4c, 2), D}, q.options());
            auto lse = fb::empty({B, hn, fb::dim(q4c, 2)}, q.options().dtype(at::kFloat));
            auto semaphore = at::empty({1}, q.options().dtype(at::kInt));
            ochunks.push_back(std::move(output));
            return;
        }
        auto outs = mha_fwd(q4c, fb::narrow(k4, 1, h0, hn),
                            fb::narrow(v4, 1, h0, hn), fb::narrow(qs, 1, h0, hn),
                            fb::narrow(ks, 1, h0, hn), fb::narrow(vs, 1, h0, hn),
                            delta_c, static_cast<int>(KL.value()), out_opt,
                            softmax_scale,
                            /*is_causal=*/false, /*per_block_mean=*/true,
                            is_bf16);
        ochunks.push_back(outs.at(0));
    });
    auto o = ochunks.size() == 1 ? ochunks.front()
                                 : at::cat(ochunks, /*dim=*/1);
    if (fb::dim(o, 2) != QL) o = fb::narrow(o, 2, 0, QL);
    return o;
}

torch::Tensor attention_owned(torch::Tensor& q, torch::Tensor& k,
                              torch::Tensor& v, const foxburrow::plan::Dim& tokens)
{
    // (validity checks on the plain values: they decide nothing a plan depends on)
    TORCH_CHECK(q.dim() == 4 && q.size(-1) <= 128 && q.sizes() == k.sizes() && q.sizes() == v.sizes() &&
                q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                q.size(2) % kGroup == 0 && tokens.scalar().as_scalar_argument() > 0 &&
                tokens.scalar().as_scalar_argument() <= q.size(2),
                "sage3: owned inputs are contiguous [B, H, L, D<=128] with L a multiple of 128");
    std::optional<c10::cuda::CUDAGuard> guard;
    if (q.is_cuda()) guard.emplace(q.device());
    const bool is_bf16 = q.scalar_type() == torch::kBFloat16;
    const auto options = q.options();

    // preprocess_qkv, with nothing copied: K is centred over its real tokens
    // where it lies (its padding rows stay zero, as centre-then-pad leaves them).
    // The reduction reads a contiguous tensor, so the mean is taken over all L
    // rows (the padding adds nothing to the sum) and rescaled to the real ones.
    // Any one vector subtracted from every key leaves the softmax as it was;
    // centring only tightens what the quantiser has to cover.
    {
        auto mean = foxburrow::reduce_tensor(k, 2, foxburrow::Fp32Reduction::Mean, true);
        // (rescaled whatever the two are: by exactly 1 when every row is a real token, which changes
        // nothing in fp32 or on the way back. No "is there padding" decision: plan design E20.)
        const auto keys = fb::dim(k, 2);
        mean = (mean.to(torch::kFloat32) * (keys.scalar().as_double() / tokens.scalar().as_double()))
                   .to(k.scalar_type());
        fb::narrow(k, 2, 0, tokens).sub_(mean);
    }

    // Q group-mean smoothing, written back onto Q.
    const auto B = fb::dim(q, 0), H = fb::dim(q, 1), L = fb::dim(q, 2);
    const int D = static_cast<int>(fb::raw_size(q, 3));
    const auto groups = foxburrow::plan::floordiv(L, kGroup);
    auto qm = fb::empty({B, H, groups, D}, options);
    if (!q.is_meta()) {
        const auto b = B.value(), h = H.value(), l = L.value(), gs = groups.value();   // (a job: plain numbers)
        dim3 grid(static_cast<unsigned>(b * h), static_cast<unsigned>(gs));
        auto stream = at::cuda::getCurrentCUDAStream(q.device().index());
        if (is_bf16) {
            group_mean_kernel<__nv_bfloat16><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(q.mutable_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(qm.mutable_data_ptr()),
                h, l, D, gs);
        } else {
            group_mean_kernel<__half><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(q.const_data_ptr()),
                reinterpret_cast<__half*>(q.mutable_data_ptr()),
                reinterpret_cast<__half*>(qm.mutable_data_ptr()),
                h, l, D, gs);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // FP4 quantisation (as attention() above). Q and V are let go as soon as
    // their packed forms exist; K stays for the delta_s correction.
    auto [q4, qs] = quant(q, 0);
    q = torch::Tensor{};
    auto [k4, ks] = quant(k, 1);
    auto [v4, vs] = quant(v, 2);
    v = torch::Tensor{};

    const float softmax_scale = std::pow(static_cast<float>(fb::raw_size(q4, -1) * 2), -0.5f);
    const auto hc = head_chunk(B, H, fb::dim(qm, 2), fb::dim(k, 2));
    // ONE output for every head chunk, made before the first chunk's delta_s.
    // A chunk's own output is small (one head: 37 MiB at 146k tokens) and
    // outlives the loop, and the stage's pool hands a request the smallest
    // free block that fits without splitting it: allocated chunk by chunk,
    // each took the block the last chunk's delta_s intermediate had just let
    // go (hundreds of MiB), and the next chunk grew the pool another.
    auto out = fb::empty({B, H, L, D}, options);
    fb::plan_chunks("sage3_heads_owned", H, hc, [&](const foxburrow::plan::Dim& h0, const foxburrow::plan::Dim& hn) {
        auto delta_c = delta_s_chunk(qm, k, h0, hn);
        auto q4c = fb::narrow(q4, 1, h0, hn);   // mha_fwd takes q by non-const ref
        if (q4c.is_meta()) {
            auto lse = fb::empty({B, hn, fb::dim(q4c, 2)}, options.dtype(at::kFloat));
            auto semaphore = at::empty({1}, options.dtype(at::kInt));
            return;
        }
        c10::optional<at::Tensor> out_opt = fb::narrow(out, 1, h0, hn);
        (void)mha_fwd(q4c, fb::narrow(k4, 1, h0, hn),
                      fb::narrow(v4, 1, h0, hn), fb::narrow(qs, 1, h0, hn),
                      fb::narrow(ks, 1, h0, hn), fb::narrow(vs, 1, h0, hn),
                      delta_c, static_cast<int>(tokens.value()), out_opt,
                      softmax_scale,
                      /*is_causal=*/false, /*per_block_mean=*/true,
                      is_bf16);
    });
    k = torch::Tensor{};
    return out;
}

}  // namespace foxburrow::sage3
