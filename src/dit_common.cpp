#include "foxburrow/plan_access.hpp"
#include "foxburrow/dit_common.hpp"


#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace foxburrow {

torch::Tensor sinusoidal_timestep_embedding(const torch::Tensor& t,
                                            int dim,
                                            double max_period,
                                            double time_factor)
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

    const auto freqs = build_freqs();

    auto args = t_scaled.unsqueeze(-1) * freqs.unsqueeze(0);
    auto emb  = torch::cat({torch::cos(args), torch::sin(args)}, /*dim=*/-1);
    if (dim % 2) {
        emb = torch::cat({emb, fb::zeros({fb::dim(emb, 0), 1}, emb.options())}, -1);
    }
    return emb;
}

torch::Tensor layer_norm_no_affine(const torch::Tensor& x, double eps) {
    auto xf  = x.to(torch::kFloat32);
    // (the normalised width is the model's channel count: a constant of the key, pinned)
    return at::layer_norm(xf, {fb::raw_size(xf, -1)}, {}, {}, eps, true).to(x.scalar_type());
}

}  // namespace foxburrow
