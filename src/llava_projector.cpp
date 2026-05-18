#include "foxburrow/llava_projector.hpp"

#include <spdlog/spdlog.h>

#include <stdexcept>

namespace foxburrow {

namespace {

SafetensorsFile* find_shard_for(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    const std::string& key)
{
    for (auto& s : shards) {
        if (s->get(key)) return s.get();
    }
    return nullptr;
}

}  // namespace

LlavaProjectorImpl::LlavaProjectorImpl(int vision_hidden, int text_hidden) {
    // bias_dim = text_hidden — both projector linears have bias per
    // multimodal_projector_bias=true in config.
    linear_1 = register_module("linear_1",
        LinearNF4(NF4QuantState{ {text_hidden, vision_hidden}, 64, 256, 0.0 },
                  /*bias_dim=*/text_hidden));
    linear_2 = register_module("linear_2",
        LinearNF4(NF4QuantState{ {text_hidden, text_hidden}, 64, 256, 0.0 },
                  /*bias_dim=*/text_hidden));
}

void LlavaProjectorImpl::load_from(
    const std::vector<std::shared_ptr<SafetensorsFile>>& shards,
    torch::Device device)
{
    const std::string p = "multi_modal_projector.";

    auto* s1 = find_shard_for(shards, p + "linear_1.weight");
    auto* s2 = find_shard_for(shards, p + "linear_2.weight");
    if (!s1 || !s2) {
        throw std::runtime_error(
            "LlavaProjector::load_from: missing multi_modal_projector.linear_{1,2}");
    }
    linear_1->load_from(*s1, p + "linear_1.weight", device);
    linear_2->load_from(*s2, p + "linear_2.weight", device);

    spdlog::info("LlavaProjector loaded onto {}", device.str());
}

torch::Tensor LlavaProjectorImpl::forward(const torch::Tensor& x) {
    // hidden_act = "gelu" (regular GELU, NOT tanh approximation).
    auto h = linear_1->forward(x);
    h = at::gelu(h, "none");
    return linear_2->forward(h);
}

}  // namespace foxburrow
