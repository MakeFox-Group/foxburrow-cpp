#include "foxburrow/lora.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>

namespace foxburrow {

namespace {

bool ends_with(const std::string& s, const std::string& suffix) {
    if (suffix.size() > s.size()) return false;
    return std::equal(suffix.rbegin(), suffix.rend(), s.rbegin());
}

std::string to_lora_stem(const std::string& module_param_name) {
    // Strip the trailing ".weight" and replace '.' with '_'.
    std::string s = module_param_name;
    if (ends_with(s, ".weight")) s.erase(s.size() - 7);
    std::replace(s.begin(), s.end(), '.', '_');
    return s;
}

}  // namespace

int apply_lora(torch::nn::Module& module, SafetensorsFile& lora,
               const std::string& prefix, float scale)
{
    torch::NoGradGuard nograd;
    int patched = 0;

    for (auto& kv : module.named_parameters(/*recurse=*/true)) {
        const std::string& name = kv.key();
        if (!ends_with(name, ".weight")) continue;

        auto& target = kv.value();
        if (target.dim() != 2) continue;  // Linear only for now

        const std::string stem = prefix + to_lora_stem(name);
        const std::string k_down = stem + ".lora_down.weight";
        const std::string k_up   = stem + ".lora_up.weight";

        auto down_entry = lora.get(k_down);
        auto up_entry   = lora.get(k_up);
        if (!down_entry || !up_entry) continue;

        // Materialize on the target's device + an fp32 working type for
        // numerical stability of the matmul.
        auto down = lora.materialize(k_down).to(target.device(), torch::kFloat32);
        auto up   = lora.materialize(k_up  ).to(target.device(), torch::kFloat32);

        // up is [out, rank]; down is [rank, in]. Sanity check shapes match
        // the target [out, in].
        if (up.dim() != 2 || down.dim() != 2 ||
            up.size(0) != target.size(0) ||
            down.size(1) != target.size(1) ||
            up.size(1) != down.size(0))
        {
            continue;
        }

        // alpha / rank scaling (defaults to 1 when there's no alpha).
        float alpha_over_rank = 1.0f;
        if (auto alpha_entry = lora.get(stem + ".alpha"); alpha_entry) {
            auto alpha_t = lora.materialize(stem + ".alpha").to(torch::kCPU).to(torch::kFloat32);
            float alpha = alpha_t.item<float>();
            const float rank = static_cast<float>(down.size(0));
            if (rank > 0.0f) alpha_over_rank = alpha / rank;
        }

        auto delta = torch::matmul(up, down) * (scale * alpha_over_rank);
        target.data().add_(delta.to(target.dtype()));
        ++patched;
    }
    return patched;
}

}  // namespace foxburrow
