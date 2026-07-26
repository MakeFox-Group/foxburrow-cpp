#include "foxburrow/dit_common.hpp"

#include <c10/cuda/CUDAStream.h>   // per-lane stream key for the freqs cache (GPU-split)

#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace foxburrow {

torch::Tensor sinusoidal_timestep_embedding(const torch::Tensor& t,
                                            int dim,
                                            double max_period,
                                            double time_factor,
                                            bool cache)
{
    const int half = dim / 2;

    // fp32 BEFORE the scale (see header — a bf16 t scaled by 1000 would collapse
    // adjacent steps onto one embedding). time_factor==1.0 skips the multiply, which
    // is exactly equivalent (IEEE-754 x*1.0f == x) and keeps SDXL/Cosmos kernel-for-
    // kernel identical to what they did before this was unified.
    auto t_scaled = t.to(torch::kFloat32);
    if (time_factor != 1.0) t_scaled = t_scaled * static_cast<float>(time_factor);

    const auto fdev = t.device();
    auto build_freqs = [&]() {
        return torch::exp(
            -std::log(max_period) *
            torch::arange(half, torch::TensorOptions().dtype(torch::kFloat32).device(fdev)) /
            static_cast<float>(half));
    };

    torch::Tensor freqs;
    if (cache) {
        static std::mutex freqs_mu;
        static std::map<std::tuple<int, double, int8_t, int8_t, std::int64_t>, torch::Tensor> freqs_cache;
        // Key includes the CURRENT CUDA STREAM. GPU-split runs several logical lanes on
        // ONE physical device index, each on its own stream: keyed by device alone, lane
        // A would publish a tensor whose arange/exp is still only ENQUEUED on stream A,
        // and lane B would consume it on stream B before those kernels ran — reading
        // uninitialised device memory (garbage timestep embeddings). Per-stream entries
        // keep every consumer on the stream that produced its table; memoisation still
        // works per lane, and unsplit behaviour is unchanged (one stream per device).
        const std::int64_t stream_key = fdev.is_cuda()
            ? static_cast<std::int64_t>(
                  c10::cuda::getCurrentCUDAStream(
                      static_cast<c10::DeviceIndex>(fdev.index())).id())
            : 0;
        const std::tuple<int, double, int8_t, int8_t, std::int64_t> key{
            half, max_period,
            static_cast<int8_t>(fdev.type()),
            static_cast<int8_t>(fdev.has_index() ? fdev.index() : -1),
            stream_key};
        std::lock_guard<std::mutex> lk(freqs_mu);
        auto it = freqs_cache.find(key);
        freqs = (it != freqs_cache.end())
                    ? it->second
                    : freqs_cache.emplace(key, build_freqs()).first->second;
    } else {
        freqs = build_freqs();
    }

    auto args = t_scaled.unsqueeze(-1) * freqs.unsqueeze(0);
    auto emb  = torch::cat({torch::cos(args), torch::sin(args)}, /*dim=*/-1);
    if (dim % 2) {
        emb = torch::cat({emb, torch::zeros({emb.size(0), 1}, emb.options())}, -1);
    }
    return emb;
}

torch::Tensor layer_norm_no_affine(const torch::Tensor& x, double eps) {
    auto xf  = x.to(torch::kFloat32);
    auto mu  = xf.mean(-1, /*keepdim=*/true);
    auto var = xf.var(-1, /*unbiased=*/false, /*keepdim=*/true);
    return ((xf - mu) * torch::rsqrt(var + eps)).to(x.scalar_type());
}

}  // namespace foxburrow
