#include "foxburrow/qwen3_resource_plan.hpp"

#include "foxburrow/attention_plan.hpp"
#include "foxburrow/reduction_plan.hpp"
#include "foxburrow/lora.hpp"

#include <algorithm>
#include <unordered_map>

namespace foxburrow {
Qwen3Geometry diffusion_qwen3_geometry(ModelFamily family) {
    Qwen3Geometry geometry;
    if (family == ModelFamily::Flux2) {
        geometry.hidden = 4096;
        geometry.intermediate = 12288;
    } else if (family == ModelFamily::Anima) {
        geometry.hidden = 1024;
        geometry.intermediate = 3072;
        geometry.layers = 28;
        geometry.heads = 16;
    } else if (family != ModelFamily::ZImage) {
        throw std::invalid_argument("unsupported diffusion text family");
    }
    return geometry;
}
namespace {
using Value = ResourceLiveness::Value;
using Shape = std::vector<std::int64_t>;

class TextTrace {
public:
    TextTrace(ResourceLiveness& memory, StageResourcePlan& plan, int device,
              const Qwen3Geometry& model, std::int64_t batch, std::int64_t tokens,
              c10::ScalarType dtype, std::int64_t query_tile, const PreparedLoraFactors* factors)
        : memory(memory), plan(plan), device(device), model(model), batch(batch), tokens(tokens), dtype(dtype) {
        AttentionGeometry geometry;
        geometry.batch = batch;
        geometry.heads = model.heads;
        geometry.kv_heads = model.kv_heads;
        geometry.query_tokens = geometry.key_tokens = tokens;
        geometry.query_width = geometry.value_width = model.head_width;
        geometry.dtype = dtype;
        geometry.causal = true;
        geometry.gqa = model.heads != model.kv_heads;
        attention = prepare_attention(device, geometry, query_tile);
        plan.attention_plans.push_back(attention);
        plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, attention->workspace_bytes());
        if (factors)
            for (const auto& factor : factors->records) adapters[factor.module_name].push_back(&factor);
    }

    Value linear(const Value& input, std::int64_t output_width, const std::string& name) {
        auto shape = input.shape;
        const auto input_width = shape.back();
        shape.back() = output_width;
        const auto output_elements = ResourceLiveness::bytes(shape, c10::kByte);
        plan.compute_operations += 2.0 * output_elements * input_width;
        ++plan.operator_invocations;
        auto output = memory.tensor(shape, input.dtype);
        if (const auto found = adapters.find(name); found != adapters.end()) {
            for (const auto* record : found->second) {
                auto delta_shape = shape;
                if (record->row_size) delta_shape.back() = record->row_size;
                if (record->A.defined() && record->B.defined()) {
                    auto rank_shape = input.shape;
                    rank_shape.back() = record->A.size(0);
                    const auto low_rank = memory.tensor(rank_shape, input.dtype);
                    const auto rows = ResourceLiveness::bytes(input.shape, c10::kByte) / input_width;
                    plan.compute_operations += 2.0 * rows * rank_shape.back() * (input_width + delta_shape.back());
                    plan.operator_invocations += 2;
                    if (record->row_size) { const auto delta = memory.tensor(delta_shape, input.dtype); }
                } else if (record->D.defined()) {
                    const auto delta = memory.tensor(delta_shape, input.dtype);
                    plan.compute_operations += 2.0 * ResourceLiveness::bytes(delta_shape, c10::kByte) * input_width;
                    ++plan.operator_invocations;
                }
                if (record->bias_delta.defined() && record->scale != 1.0f) {
                    const auto bias = memory.tensor(record->bias_delta.sizes().vec(), record->bias_delta.scalar_type());
                    ++plan.operator_invocations;
                }
            }
        }
        return output;
    }

    Value pointwise(const Value& input) {
        plan.compute_operations += ResourceLiveness::bytes(input.shape, c10::kByte);
        ++plan.operator_invocations;
        return memory.like(input);
    }

    Value rms(const Value& input) {
        auto fp32 = memory.cast(input, c10::kFloat);
        auto reduced_shape = input.shape;
        reduced_shape.back() = 1;
        Value inverse;
        {
            auto square = pointwise(fp32);
            auto mean = memory.tensor(reduced_shape, c10::kFloat);
            const auto workspace = fp32_reduction_workspace(device, input.shape,
                static_cast<int>(input.shape.size()) - 1);
            plan.library_workspace_bytes = std::max(plan.library_workspace_bytes, workspace);
            trace_reduction_storage(memory, device, input.shape,
                static_cast<int>(input.shape.size() - 1), c10::kFloat);
            auto shifted = pointwise(mean);
            inverse = pointwise(shifted);
        }
        auto scaled = pointwise(fp32);
        auto cast = memory.cast(scaled, input.dtype);
        return pointwise(cast);
    }

    std::pair<Value, Value> rope_tables() {
        auto frequency = memory.tensor({model.head_width / 2}, c10::kFloat);
        {
            auto negated = pointwise(frequency);
            frequency = pointwise(negated);
        }
        auto positions = memory.tensor({tokens}, c10::kFloat);
        auto frequencies = memory.tensor({tokens, model.head_width / 2}, c10::kFloat);
        auto doubled = memory.tensor({tokens, model.head_width}, c10::kFloat);
        Value cosine, sine;
        {
            auto fp32 = pointwise(doubled);
            cosine = memory.cast(fp32, dtype);
        }
        {
            auto fp32 = pointwise(doubled);
            sine = memory.cast(fp32, dtype);
        }
        return {std::move(cosine), std::move(sine)};
    }

    Value rotate(const Value& input) {
        Value rotated;
        {
            auto half_shape = input.shape;
            half_shape.back() /= 2;
            auto negative_half = memory.tensor(std::move(half_shape), input.dtype);
            rotated = pointwise(input);
        }
        auto first = pointwise(input);
        auto second = pointwise(rotated);
        return pointwise(first);
    }

    Value attend(const Value& input) {
        auto q = linear(input, model.heads * model.head_width, prefix + "self_attn.q_proj");
        auto k = linear(input, model.kv_heads * model.head_width, prefix + "self_attn.k_proj");
        auto v = linear(input, model.kv_heads * model.head_width, prefix + "self_attn.v_proj");
        q = memory.reshape(q, {batch, tokens, model.heads, model.head_width});
        k = memory.reshape(k, {batch, tokens, model.kv_heads, model.head_width});
        v = memory.reshape(v, {batch, tokens, model.kv_heads, model.head_width});
        q = rms(q);
        k = rms(k);
        q = rotate(q);
        k = rotate(k);
        auto attended = memory.tensor({batch, model.heads, tokens, model.head_width}, dtype);
        {
            std::vector<Value> scratch;
            for (const auto bytes : attention->storage_allocations())
                scratch.push_back(memory.tensor({static_cast<std::int64_t>(bytes)}, c10::kByte));
        }
        plan.compute_operations += 4.0 * batch * model.heads * tokens * tokens * model.head_width;
        plan.operator_invocations += attention->backend() == AttentionBackend::Math
            ? 6 * static_cast<std::uint64_t>((tokens + attention->query_tile() - 1) / attention->query_tile())
            : 1;
        attended = pointwise(attended);  // transpose(1, 2).contiguous()
        attended = memory.reshape(attended, {batch, tokens, model.heads * model.head_width});
        return linear(attended, model.hidden, prefix + "self_attn.o_proj");
    }

    Value mlp(const Value& input) {
        Value gate;
        {
            auto projection = linear(input, model.intermediate, prefix + "mlp.gate_proj");
            gate = pointwise(projection);
        }
        auto up = linear(input, model.intermediate, prefix + "mlp.up_proj");
        auto product = pointwise(gate);
        return linear(product, model.hidden, prefix + "mlp.down_proj");
    }

    Value layer(const Value& input) {
        Value hidden;
        {
            auto normalized = rms(input);
            auto attention_output = attend(normalized);
            hidden = pointwise(input);
        }
        auto normalized = rms(hidden);
        auto projected = mlp(normalized);
        return pointwise(hidden);
    }

    ResourceLiveness& memory;
    StageResourcePlan& plan;
    int device;
    const Qwen3Geometry& model;
    std::int64_t batch, tokens;
    c10::ScalarType dtype;
    std::shared_ptr<const AttentionPlan> attention;
    std::string prefix;
    std::unordered_map<std::string, std::vector<const PreparedLoraFactor*>> adapters;
};
}

ResourceLiveness::Value plan_qwen3_text_forward(
    ResourceLiveness& memory, StageResourcePlan& plan, int cuda_index,
    const Qwen3Geometry& model, std::int64_t batch, std::int64_t tokens,
    c10::ScalarType dtype, const std::vector<int>& capture_layers,
    bool final_norm, std::int64_t attention_query_tile, const PreparedLoraFactors* factors) {
    if (batch <= 0 || tokens <= 0 || model.layers <= 0 || model.hidden <= 0 ||
        model.intermediate <= 0 || model.head_width <= 0 || model.head_width % 2 ||
        model.kv_heads <= 0 || model.heads % model.kv_heads)
        throw std::invalid_argument("invalid diffusion text resource geometry");
    for (const auto index : capture_layers)
        if (index < 0 || index >= model.layers)
            throw std::invalid_argument("diffusion text capture is outside the encoder");
    TextTrace trace(memory, plan, cuda_index, model, batch, tokens, dtype, attention_query_tile, factors);
    auto hidden = memory.tensor({batch, tokens, model.hidden}, dtype);
    auto [cosine, sine] = trace.rope_tables();
    std::vector<Value> captures(capture_layers.size());
    for (int layer = 0; layer < model.layers; ++layer) {
        trace.prefix = "layers." + std::to_string(layer) + ".";
        hidden = trace.layer(hidden);
        for (std::size_t index = 0; index < capture_layers.size(); ++index)
            if (capture_layers[index] == layer) captures[index] = trace.pointwise(hidden);
    }
    if (!captures.empty())
        return memory.tensor({batch, tokens,
            model.hidden * static_cast<std::int64_t>(captures.size())}, dtype);
    return final_norm ? trace.rms(hidden) : hidden;
}

}  // namespace foxburrow
