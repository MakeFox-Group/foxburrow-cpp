#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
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

torch::Tensor pad128(const torch::Tensor& x) {
    const auto L = x.size(2);
    const auto pad = (kGroup - L % kGroup) % kGroup;
    if (pad == 0) return x.contiguous();
    namespace F = torch::nn::functional;
    return F::pad(x, F::PadFuncOptions({0, 0, 0, pad}).value(0)).contiguous();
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
    const auto QL = q_in.size(2);
    const auto KL = k_in.size(2);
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
    const auto B = q.size(0), H = q.size(1), L = q.size(2);
    const int D = static_cast<int>(q.size(3));
    const auto groups = L / kGroup;
    auto q_out = at::empty_like(q);
    auto qm = at::empty({B, H, groups, D}, q.options());
    if (!q.is_meta()) {
        dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>(groups));
        auto stream = at::cuda::getCurrentCUDAStream(q.device().index());
        if (is_bf16) {
            group_mean_kernel<__nv_bfloat16><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(q_out.mutable_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(qm.mutable_data_ptr()),
                H, L, D, groups);
        } else {
            group_mean_kernel<__half><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(q.const_data_ptr()),
                reinterpret_cast<__half*>(q_out.mutable_data_ptr()),
                reinterpret_cast<__half*>(qm.mutable_data_ptr()),
                H, L, D, groups);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    // delta_s ([B, H, L/128, L] fp32) is computed per HEAD CHUNK below: it is
    // QUADRATIC in sequence length, and at the 10s/768x768 geometry the full
    // tensor was a single ~3.1 GiB allocation (plus its bf16 matmul
    // intermediate) -- the exact ask that OOM-looped that clip.

    // FP4 quantisation, mirroring scale_and_quant_fp4{,_permute,_trans}.
    auto quant = [](const torch::Tensor& x, int mode) {
        const auto b = x.size(0), h = x.size(1), n = x.size(2), d = x.size(3);
        torch::Tensor packed, sf;
        if (mode == 2) {   // transpose layout for V
            packed = at::empty({b, h, d, n / 2},
                               x.options().dtype(torch::kUInt8));
            sf     = at::empty({b, h, d, n / 16},
                               x.options().dtype(at::kFloat8_e4m3fn));
        } else {
            packed = at::empty({b, h, n, d / 2},
                               x.options().dtype(torch::kUInt8));
            sf     = at::empty({b, h, n, d / 16},
                               x.options().dtype(at::kFloat8_e4m3fn));
        }
        if (x.is_meta()) return std::make_pair(packed, sf);
        if (mode == 0)      scaled_fp4_quant(x, packed, sf, 1);
        else if (mode == 1) scaled_fp4_quant_permute(x, packed, sf, 1);
        else                scaled_fp4_quant_trans(x, packed, sf, 1);
        return std::make_pair(packed, sf);
    };
    auto [q4, qs] = quant(q_out, 0);
    auto [k4, ks] = quant(k, 1);
    auto [v4, vs] = quant(v, 2);

    const float softmax_scale =
        std::pow(static_cast<float>(q4.size(-1) * 2), -0.5f);
    // Attention is head-independent, so the kernel runs in head chunks sized
    // to keep each chunk's delta_s under ~768 MiB. Identical math, same
    // kernels, a few extra launches; small gens resolve to a single chunk.
    // Chunking relies on B==1 for contiguous narrows (the H3 pipeline always
    // calls with B==1); any other batch shape takes the whole-tensor path.
    const std::size_t ds_per_head = static_cast<std::size_t>(qm.size(2))
                                  * static_cast<std::size_t>(k.size(2)) * 4;
    int64_t hc = H;
    if (B == 1 && ds_per_head > 0) {
        hc = static_cast<int64_t>((std::size_t(768) << 20) / ds_per_head);
        hc = std::max<int64_t>(1, std::min<int64_t>(hc, H));
    }
    std::vector<torch::Tensor> ochunks;
    ochunks.reserve(static_cast<std::size_t>((H + hc - 1) / hc));
    for (int64_t h0 = 0; h0 < H; h0 += hc) {
        const int64_t hn = std::min<int64_t>(hc, H - h0);
        auto delta_c = at::matmul(qm.narrow(1, h0, hn),
                                  k.narrow(1, h0, hn).transpose(-2, -1))
                           .to(torch::kFloat32)
                           .contiguous();
        c10::optional<at::Tensor> out_opt;   // kernel allocates
        auto q4c = q4.narrow(1, h0, hn);     // mha_fwd takes q by non-const ref
        if (q4c.is_meta()) {
            auto output = at::empty({B, hn, q4c.size(2), D}, q.options());
            auto lse = at::empty({B, hn, q4c.size(2)}, q.options().dtype(at::kFloat));
            auto semaphore = at::empty({1}, q.options().dtype(at::kInt));
            ochunks.push_back(std::move(output));
            continue;
        }
        auto outs = mha_fwd(q4c, k4.narrow(1, h0, hn),
                            v4.narrow(1, h0, hn), qs.narrow(1, h0, hn),
                            ks.narrow(1, h0, hn), vs.narrow(1, h0, hn),
                            delta_c, static_cast<int>(KL), out_opt,
                            softmax_scale,
                            /*is_causal=*/false, /*per_block_mean=*/true,
                            is_bf16);
        ochunks.push_back(outs.at(0));
    }
    auto o = ochunks.size() == 1 ? ochunks.front()
                                 : at::cat(ochunks, /*dim=*/1);
    if (o.size(2) != QL) o = o.narrow(2, 0, QL);
    return o;
}

torch::Tensor attention_owned(torch::Tensor& q, torch::Tensor& k,
                              torch::Tensor& v, int64_t tokens)
{
    TORCH_CHECK(q.dim() == 4 && q.size(-1) <= 128 && q.sizes() == k.sizes() && q.sizes() == v.sizes() &&
                q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                q.size(2) % kGroup == 0 && tokens > 0 && tokens <= q.size(2),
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
        if (tokens != k.size(2)) {
            mean = (mean.to(torch::kFloat32) * (static_cast<double>(k.size(2)) / static_cast<double>(tokens)))
                       .to(k.scalar_type());
        }
        k.narrow(2, 0, tokens).sub_(mean);
    }

    // Q group-mean smoothing, written back onto Q.
    const auto B = q.size(0), H = q.size(1), L = q.size(2);
    const int D = static_cast<int>(q.size(3));
    const auto groups = L / kGroup;
    auto qm = at::empty({B, H, groups, D}, options);
    if (!q.is_meta()) {
        dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>(groups));
        auto stream = at::cuda::getCurrentCUDAStream(q.device().index());
        if (is_bf16) {
            group_mean_kernel<__nv_bfloat16><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __nv_bfloat16*>(q.const_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(q.mutable_data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(qm.mutable_data_ptr()),
                H, L, D, groups);
        } else {
            group_mean_kernel<__half><<<grid, 128, 0, stream.stream()>>>(
                reinterpret_cast<const __half*>(q.const_data_ptr()),
                reinterpret_cast<__half*>(q.mutable_data_ptr()),
                reinterpret_cast<__half*>(qm.mutable_data_ptr()),
                H, L, D, groups);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // FP4 quantisation (as attention() above). Q and V are let go as soon as
    // their packed forms exist; K stays for the delta_s correction.
    auto quant = [](const torch::Tensor& x, int mode) {
        const auto b = x.size(0), h = x.size(1), n = x.size(2), d = x.size(3);
        torch::Tensor packed, sf;
        if (mode == 2) {
            packed = at::empty({b, h, d, n / 2}, x.options().dtype(torch::kUInt8));
            sf     = at::empty({b, h, d, n / 16}, x.options().dtype(at::kFloat8_e4m3fn));
        } else {
            packed = at::empty({b, h, n, d / 2}, x.options().dtype(torch::kUInt8));
            sf     = at::empty({b, h, n, d / 16}, x.options().dtype(at::kFloat8_e4m3fn));
        }
        if (x.is_meta()) return std::make_pair(packed, sf);
        if (mode == 0)      scaled_fp4_quant(x, packed, sf, 1);
        else if (mode == 1) scaled_fp4_quant_permute(x, packed, sf, 1);
        else                scaled_fp4_quant_trans(x, packed, sf, 1);
        return std::make_pair(packed, sf);
    };
    auto [q4, qs] = quant(q, 0);
    q = torch::Tensor{};
    auto [k4, ks] = quant(k, 1);
    auto [v4, vs] = quant(v, 2);
    v = torch::Tensor{};

    const float softmax_scale = std::pow(static_cast<float>(q4.size(-1) * 2), -0.5f);
    const std::size_t ds_per_head = static_cast<std::size_t>(qm.size(2))
                                  * static_cast<std::size_t>(k.size(2)) * 4;
    int64_t hc = H;
    if (B == 1 && ds_per_head > 0) {
        hc = static_cast<int64_t>((std::size_t(768) << 20) / ds_per_head);
        hc = std::max<int64_t>(1, std::min<int64_t>(hc, H));
    }
    // ONE output for every head chunk, made before the first chunk's delta_s.
    // A chunk's own output is small (one head: 37 MiB at 146k tokens) and
    // outlives the loop, and the stage's pool hands a request the smallest
    // free block that fits without splitting it: allocated chunk by chunk,
    // each took the block the last chunk's delta_s intermediate had just let
    // go (hundreds of MiB), and the next chunk grew the pool another.
    auto out = at::empty({B, H, L, D}, options);
    for (int64_t h0 = 0; h0 < H; h0 += hc) {
        const int64_t hn = std::min<int64_t>(hc, H - h0);
        auto delta_c = at::matmul(qm.narrow(1, h0, hn),
                                  k.narrow(1, h0, hn).transpose(-2, -1))
                           .to(torch::kFloat32)
                           .contiguous();
        auto q4c = q4.narrow(1, h0, hn);     // mha_fwd takes q by non-const ref
        if (q4c.is_meta()) {
            auto lse = at::empty({B, hn, q4c.size(2)}, options.dtype(at::kFloat));
            auto semaphore = at::empty({1}, options.dtype(at::kInt));
            continue;
        }
        c10::optional<at::Tensor> out_opt = out.narrow(1, h0, hn);
        (void)mha_fwd(q4c, k4.narrow(1, h0, hn),
                      v4.narrow(1, h0, hn), qs.narrow(1, h0, hn),
                      ks.narrow(1, h0, hn), vs.narrow(1, h0, hn),
                      delta_c, static_cast<int>(tokens), out_opt,
                      softmax_scale,
                      /*is_causal=*/false, /*per_block_mean=*/true,
                      is_bf16);
    }
    k = torch::Tensor{};
    return out;
}

}  // namespace foxburrow::sage3
