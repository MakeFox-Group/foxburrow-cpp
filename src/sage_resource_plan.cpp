#include "foxburrow/sage_resource_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/sage_attention.hpp"
#include <map>
#include <mutex>
#include <tuple>
namespace foxburrow {
bool SageAttentionPlan::matches(int device, const AttentionGeometry& shape, bool lse) const noexcept {
    return cuda_index == device && return_lse == lse && geometry.batch == shape.batch &&
        geometry.heads == shape.heads && geometry.kv_heads == shape.kv_heads &&
        geometry.query_tokens == shape.query_tokens && geometry.key_tokens == shape.key_tokens &&
        geometry.query_width == shape.query_width && geometry.value_width == shape.value_width &&
        geometry.dtype == shape.dtype && geometry.causal == shape.causal && !shape.has_mask;
}
std::shared_ptr<const SageAttentionPlan> prepare_sage_attention(
    int device, const AttentionGeometry& shape, bool lse) {
    if (shape.batch <= 0 || shape.heads <= 0 || shape.kv_heads <= 0 ||
        shape.heads % shape.kv_heads || shape.query_tokens <= 0 || shape.key_tokens <= 0 ||
        (shape.query_width != 64 && shape.query_width != 128) ||
        shape.value_width != shape.query_width || shape.has_mask ||
        (shape.dtype != c10::kHalf && shape.dtype != c10::kBFloat16) ||
        !sage_fp8_supported(torch::Device(torch::kCUDA, device)))
        throw std::invalid_argument("Sage attention has no supported native plan for this geometry");
    using Key = std::tuple<int, std::int64_t, std::int64_t, std::int64_t, std::int64_t,
                           std::int64_t, std::int64_t, int, bool, bool>;
    const Key key{device, shape.batch, shape.heads, shape.kv_heads, shape.query_tokens,
                  shape.key_tokens, shape.query_width, static_cast<int>(shape.dtype), shape.causal, lse};
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<const SageAttentionPlan>> cache;
    {
        std::lock_guard lock(mutex);
        if (const auto found = cache.find(key); found != cache.end())
            if (const auto ready = found->second.lock()) return ready;
    }
    auto plan = std::make_shared<SageAttentionPlan>();
    plan->cuda_index = device; plan->geometry = shape; plan->return_lse = lse;
    plan->reduction_workspace = reduction_workspace(device,
        {shape.batch, shape.kv_heads, shape.key_tokens, shape.query_width}, 2, shape.dtype);
    {
        std::lock_guard lock(mutex);
        auto& slot = cache[key]; if (const auto ready = slot.lock()) return ready;
        slot = plan;
        for (auto it = cache.begin(); it != cache.end();)
            if (it->second.expired()) it = cache.erase(it); else ++it;
    }
    return plan;
}
}
