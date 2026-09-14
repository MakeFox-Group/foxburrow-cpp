#include "foxburrow/sage_resource_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/sage_attention.hpp"
#include <algorithm>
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
std::pair<ResourceLiveness::Value, ResourceLiveness::Value> plan_sage_attention(
    ResourceLiveness& memory, StageResourcePlan& stage,
    const std::shared_ptr<const SageAttentionPlan>& plan) {
    if (!plan) throw std::invalid_argument("empty Sage attention plan");
    if (std::find(stage.sage_plans.begin(), stage.sage_plans.end(), plan) == stage.sage_plans.end())
        stage.sage_plans.push_back(plan);
    stage.library_workspace_bytes = std::max(stage.library_workspace_bytes, plan->reduction_workspace);
    const auto& g = plan->geometry;
    const auto tensor = [&](std::vector<std::int64_t> shape, c10::ScalarType dtype) {
        return memory.tensor(std::move(shape), dtype);
    };
    // Inputs reach this wrapper as head-major views in the supported callers;
    // each contiguous normalization has its own allocation and lifetime.
    const auto q = tensor({g.batch, g.heads, g.query_tokens, g.query_width}, g.dtype);
    const auto k = tensor({g.batch, g.kv_heads, g.key_tokens, g.query_width}, g.dtype);
    const auto v = tensor(k.shape, g.dtype);
    const auto mean = tensor({g.batch, g.kv_heads, g.query_width}, g.dtype);
    trace_reduction_storage(memory, plan->cuda_index, k.shape, 2, g.dtype);
    const auto q8 = tensor(q.shape, c10::kChar), k8 = tensor(k.shape, c10::kChar);
    const auto qs = tensor({g.batch, g.heads, (g.query_tokens + 127) / 128 * 4}, c10::kFloat);
    const auto ks = tensor({g.batch, g.kv_heads, (g.key_tokens + 63) / 64}, c10::kFloat);
    const auto vp = tensor({g.batch, g.kv_heads, g.query_width, (g.key_tokens + 63) / 64 * 64}, g.dtype);
    const auto v8 = tensor(vp.shape, c10::kFloat8_e4m3fn);
    const auto vs = tensor({g.batch, g.kv_heads, g.query_width}, c10::kFloat);
    const auto output = tensor(q.shape, g.dtype);
    ResourceLiveness::Value lse;
    if (plan->return_lse) {
        const auto lse2 = tensor({g.batch, g.heads, g.query_tokens}, c10::kFloat);
        const auto mean_expanded = g.heads == g.kv_heads ? mean
            : tensor({g.batch, g.heads, g.query_width}, g.dtype);
        const auto q32 = memory.cast(q, c10::kFloat);
        const auto mean32 = memory.cast(mean_expanded, c10::kFloat);
        auto shift = tensor(lse2.shape, c10::kFloat);
        shift = memory.like(shift);
        const auto natural = memory.like(lse2);
        lse = memory.like(natural);
    }
    stage.compute_operations += 4.0 * g.batch * g.heads * g.query_tokens * g.key_tokens * g.query_width;
    stage.operator_invocations += plan->return_lse ? 18 : 10;
    return {output, lse};
}
}
