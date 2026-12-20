#include "foxburrow/attention_plan.hpp"
#include "foxburrow/failure.hpp"
#include "foxburrow/size_class.hpp"

#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/meta_allocation_trace.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_operator.hpp"
#include "foxburrow/plan_trace.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/train_autograd.hpp"

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/native/transformers/cuda/sdp_utils.h>
#include <c10/core/Storage.h>
#include <c10/core/TensorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <limits>
#include <stdexcept>

namespace foxburrow {
namespace {
std::size_t bytes(std::initializer_list<std::int64_t> dimensions, std::size_t item) {
    for (auto dimension : dimensions) {
        if (dimension < 0) throw std::invalid_argument("negative attention dimension");
        item = checked_resource_mul(item, static_cast<std::size_t>(dimension));
    }
    return item;
}
std::int64_t rounded(std::int64_t value, std::int64_t alignment) {
    if (value > std::numeric_limits<std::int64_t>::max() - alignment + 1)
        throw std::overflow_error("attention alignment overflow");
    return ((value + alignment - 1) / alignment) * alignment;
}
bool same_geometry(const AttentionGeometry& a, const AttentionGeometry& b) {
    return a.batch == b.batch && a.heads == b.heads && a.kv_heads == b.kv_heads &&
        a.query_tokens == b.query_tokens && a.key_tokens == b.key_tokens &&
        a.query_width == b.query_width && a.value_width == b.value_width &&
        a.dtype == b.dtype && a.causal == b.causal && a.has_mask == b.has_mask &&
        a.boolean_mask == b.boolean_mask && a.gqa == b.gqa && a.mask_shape == b.mask_shape
        && a.requires_lse == b.requires_lse && a.deterministic == b.deterministic;
}
std::vector<std::int64_t> mask_shape(const AttentionGeometry& g) {
    if (g.mask_shape.empty() || g.mask_shape.size() > 4)
        throw std::invalid_argument("attention mask must have one through four dimensions");
    const std::vector<std::int64_t> target{g.batch, g.heads, g.query_tokens, g.key_tokens};
    std::vector<std::int64_t> result(4 - g.mask_shape.size(), 1);
    result.insert(result.end(), g.mask_shape.begin(), g.mask_shape.end());
    for (std::size_t i = 0; i < result.size(); ++i)
        if (result[i] != 1 && result[i] != target[i])
            throw std::invalid_argument("attention mask cannot broadcast to the requested geometry");
    return result;
}

// Whether execute copies an input before its kernel (one definition: execute decides with it, and the
// operator use's choice records it, so a template never serves a geometry that copies otherwise).
// `lse_entry`: managed_flash_attention_lse's rule (a copy only when the last stride is not 1).
bool needs_copy(AttentionBackend backend, bool lse_entry, at::IntArrayRef sizes, at::IntArrayRef strides,
                std::int64_t offset, std::size_t item) {
    if (sizes.size() != 4 || strides.size() != 4) throw std::invalid_argument("attention input rank");
    if (lse_entry) return strides[3] != 1;
    bool contiguous = true, empty = false;
    for (const auto s : sizes) empty = empty || s == 0;
    if (!empty) {
        std::int64_t expected = 1;
        for (int d = 3; d >= 0; --d) {
            if (sizes[static_cast<std::size_t>(d)] == 1) continue;
            if (strides[static_cast<std::size_t>(d)] != expected) { contiguous = false; break; }
            expected *= sizes[static_cast<std::size_t>(d)];
        }
    }
    const auto elem = static_cast<std::int64_t>(item);
    const bool math_copy = backend == AttentionBackend::Math && !contiguous;
    // Flash accepts strided heads and sequence slices. Preserve KV-cache views: making the complete prefix
    // contiguous on every token adds work proportional to all previous tokens to every decoder layer.
    const bool fused_copy = strides[3] != 1 ||
        (backend == AttentionBackend::Efficient && ((strides[1] * elem) % 16 != 0 || (offset * elem) % 16 != 0));
    return math_copy || fused_copy;
}
bool needs_copy(AttentionBackend backend, bool lse_entry, const at::Tensor& t) {
    return needs_copy(backend, lse_entry, t.sizes(), t.strides(), t.storage_offset(), t.element_size());
}

// The sizes of q, k, v as Dims (formulas inside a PlanTrace).
struct DimGeometry {
    plan::Dim batch, heads, query_tokens, query_width, key_tokens, value_width;
};
DimGeometry dim_geometry(const at::Tensor& q, const at::Tensor& v) {
    return {fb::dim(q, 0), fb::dim(q, 1), fb::dim(q, 2), fb::dim(q, 3), fb::dim(v, 2), fb::dim(v, 3)};
}

// Only the native capability predicates see these metadata-only tensors.
// Their storage is empty and they are never passed to an execution operator.
at::Tensor metadata(int device, const std::vector<std::int64_t>& shape, c10::ScalarType dtype) {
    c10::Storage storage(c10::Storage::use_byte_size_t{}, 0,
        c10::DataPtr(nullptr, c10::Device(c10::kCUDA, device)), nullptr, false);
    auto impl = c10::make_intrusive<c10::TensorImpl>(std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::CUDA), c10::scalarTypeToTypeMeta(dtype));
    impl->set_sizes_contiguous(shape);
    return at::Tensor(std::move(impl));
}

std::vector<std::size_t> flash_allocations(const AttentionGeometry& g, int device) {
    std::int64_t heads = g.heads, queries = g.query_tokens;
    if (queries == 1 && heads > g.kv_heads) {
        queries = heads / g.kv_heads;
        heads = g.kv_heads;
    }
    const auto& props = *at::cuda::getDeviceProperties(device);
    const auto parallelism = static_cast<std::int64_t>(props.multiProcessorCount) * 2;
    const auto q_blocks = rounded(queries, 64) / 64;
    const auto k_block = g.query_width <= 64 ? 256 : g.query_width <= 128 ? 128 : 64;
    const auto k_blocks = rounded(g.key_tokens, k_block) / k_block;
    const auto work = bytes({g.batch, heads, q_blocks}, 1);
    std::int64_t splits = 1;
    if (static_cast<float>(work) < 0.8f * parallelism) {
        const auto limit = std::min({std::int64_t{128}, parallelism, k_blocks});
        std::vector<float> occupancy(static_cast<std::size_t>(limit), 0.0f);
        float best = 0.0f;
        for (std::int64_t count = 1; count <= limit; ++count) {
            if (count > 1 && rounded(k_blocks, count) / count ==
                             rounded(k_blocks, count - 1) / (count - 1)) continue;
            const auto waves = static_cast<float>(checked_resource_mul(work, count)) /
                               static_cast<float>(parallelism);
            const float utilization = waves / std::ceil(waves);
            occupancy[static_cast<std::size_t>(count - 1)] = utilization;
            best = std::max(best, utilization);
        }
        for (std::int64_t count = 1; count <= limit; ++count)
            if (occupancy[static_cast<std::size_t>(count - 1)] >= 0.85 * best) {
                splits = count;
                break;
            }
    }
    // The split-KV accumulators exist only with two or more splits; with one they are listed as 0 bytes, so
    // the list is the same length at every geometry and a template's workspace sites follow the split count
    // (E30: a key that crossed the split threshold made a variant per side).
    const auto width = rounded(g.query_width, g.query_width <= 128 ? 32 : 64);
    std::vector<std::size_t> buffers{bytes({g.batch, heads, queries}, sizeof(float)),
                                     splits > 1 ? bytes({splits, g.batch, heads, queries}, sizeof(float)) : 0,
                                     splits > 1 ? bytes({splits, g.batch, heads, queries, width}, sizeof(float)) : 0};
    buffers.push_back(2 * sizeof(std::uint64_t));
    buffers.push_back(sizeof(std::uint64_t));
    return buffers;
}

std::pair<at::Tensor, at::Tensor> flash_metadata(
    const at::Tensor& query, const AttentionGeometry& geometry, int device) {
    auto* scope = MetaOperatorPlanningScope::current();
    if (!scope) throw std::logic_error("metadata Flash attention requires native planning");
    auto native_query = query.transpose(1, 2);
    const auto batch = fb::dim(query, 0), width = fb::dim(query, 3);
    auto heads = fb::dim(query, 1);
    auto tokens = fb::dim(query, 2);
    // (a kernel choice: the operator use's choice records it)
    const bool swapped = geometry.query_tokens == 1 && geometry.heads > geometry.kv_heads;
    if (swapped) {
        tokens = plan::Dim(geometry.heads / geometry.kv_heads);
        heads = plan::Dim(geometry.kv_heads);
        native_query = fb::reshape(native_query, {batch, heads, tokens, width}).transpose(1, 2);
    }
    // Native Flash uses empty_like on its B,T,H,D input, preserving dense
    // strides. Returning a fabricated contiguous B,H,T,D tensor changes the
    // caller's subsequent view/copy decisions and the pool reuse timeline.
    auto output = at::empty_like(native_query);
    auto lse = fb::empty({batch, heads, tokens}, query.options().dtype(at::kFloat));
    auto allocations = flash_allocations(geometry, device);
    allocations.erase(allocations.begin()); // LSE is retained independently.
    auto temporary = scope->workspaces(allocations);
    if (swapped) {
        output = fb::reshape(output.transpose(1, 2), {batch, 1, plan::Dim(geometry.heads), width});
        lse = fb::reshape(lse, {batch, plan::Dim(geometry.heads), 1});
    }
    return {output.transpose(1, 2), std::move(lse)};
}

// Flash attention with a recorded backward. The forward keeps what the native
// backward kernel reads (output, log-sum-exp, the forward's bookkeeping
// tensors); the backward is the installed flash backward operator. On Meta both
// directions reproduce the native allocations: forward as flash_metadata does,
// backward as mha_bwd does (three gradients, the softmax derivative buffer and
// the fp32 query-gradient accumulator).
at::Tensor flash_training(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const AttentionGeometry& g, int device, std::optional<double> scale) {
    struct Saved {
        at::Tensor q, k, v, out, lse, cum_q, cum_k, rng, unused;
        std::int64_t max_q = 0, max_k = 0;
    };
    const auto saved = std::make_shared<Saved>();
    saved->q = q.detach(); saved->k = k.detach(); saved->v = v.detach();
    auto outputs = train::differentiable("flash_attention", {q, k, v},
        [&]() -> std::vector<at::Tensor> {
            if (q.is_meta()) {
                auto [output, lse] = flash_metadata(saved->q, g, device);
                saved->out = output; saved->lse = lse;
                // The native forward also returns its random-number state and
                // a debug placeholder, each a small device tensor the
                // backward is handed back; they live as long as this node.
                saved->rng = at::empty({2}, saved->q.options().dtype(at::kLong));
                saved->unused = at::empty({1}, saved->q.options());
                return {output};
            }
            auto result = at::_scaled_dot_product_flash_attention(
                saved->q, saved->k, saved->v, 0.0, g.causal, false, scale);
            saved->out = std::get<0>(result); saved->lse = std::get<1>(result);
            saved->cum_q = std::get<2>(result); saved->cum_k = std::get<3>(result);
            saved->max_q = std::get<4>(result).expect_int();
            saved->max_k = std::get<5>(result).expect_int();
            saved->rng = std::get<6>(result); saved->unused = std::get<7>(result);
            return {saved->out};
        },
        [saved, g, scale](const std::vector<at::Tensor>&) -> train::Backward {
            return [saved, g, scale](const std::vector<at::Tensor>& grads) -> std::vector<at::Tensor> {
                const auto& grad = grads.at(0);
                if (saved->q.is_meta()) {
                    auto* scope = MetaOperatorPlanningScope::current();
                    if (!scope) throw std::logic_error("metadata Flash backward requires native planning");
                    auto dq = at::empty_like(saved->q);
                    auto dk = at::empty_like(saved->k);
                    auto dv = at::empty_like(saved->v);
                    const auto rounded_queries = rounded(g.query_tokens, 128);
                    const auto rounded_width = rounded(g.query_width, g.query_width <= 128 ? 32 : 64);
                    auto temporary = scope->workspaces({
                        bytes({g.batch, g.heads, rounded_queries}, sizeof(float)),
                        bytes({g.batch, rounded_queries, g.heads, rounded_width}, sizeof(float))});
                    fb::count_work(fb::Dim(8 * g.batch * g.heads * g.query_tokens * g.key_tokens * g.query_width), 1);
                    return {dq, dk, dv};
                }
                auto result = at::_scaled_dot_product_flash_attention_backward(
                    grad, saved->q, saved->k, saved->v, saved->out, saved->lse,
                    saved->cum_q, saved->cum_k, saved->max_q, saved->max_k, 0.0, g.causal,
                    saved->rng, saved->unused, scale);
                return {std::get<0>(result), std::get<1>(result), std::get<2>(result)};
            };
        });
    return outputs.at(0);
}

AttentionGeometry geometry_of(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const std::optional<at::Tensor>& mask, bool causal, bool gqa) {
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 ||
        q.device() != k.device() || q.device() != v.device() ||
        q.scalar_type() != k.scalar_type() || q.scalar_type() != v.scalar_type() ||
        q.size(0) != k.size(0) || q.size(0) != v.size(0) ||
        k.size(1) != v.size(1) || k.size(2) != v.size(2) || q.size(3) != k.size(3))
        throw std::invalid_argument("attention inputs must have compatible B,H,L,D geometry");
    AttentionGeometry result;
    result.batch = q.size(0); result.heads = q.size(1); result.kv_heads = k.size(1);
    result.query_tokens = q.size(2); result.key_tokens = k.size(2);
    result.query_width = q.size(3); result.value_width = v.size(3);
    result.dtype = q.scalar_type(); result.causal = causal; result.gqa = gqa;
    result.deterministic = train::DeterministicScope::enabled();
    result.has_mask = mask && mask->defined();
    if (result.has_mask) {
        if (mask->device() != q.device()) throw std::invalid_argument("attention mask device mismatch");
        result.boolean_mask = mask->scalar_type() == c10::ScalarType::Bool;
        result.mask_shape = mask->sizes().vec();
    }
    return result;
}
}

bool AttentionPlan::matches(int device, const AttentionGeometry& geometry) const noexcept {
    return device_ == device && same_geometry(geometry_, geometry);
}

std::shared_ptr<const AttentionPlan> prepare_attention(int device,
    const AttentionGeometry& g, std::int64_t query_tile) {
    if (g.batch <= 0 || g.heads <= 0 || g.kv_heads <= 0 || g.query_tokens < 0 ||
        g.key_tokens < 0 || g.query_width <= 0 || g.value_width <= 0 ||
        g.heads % g.kv_heads || (g.heads != g.kv_heads && !g.gqa) || query_tile < 0)
        throw std::invalid_argument("unsupported attention geometry");
    if (g.dtype != c10::ScalarType::Half && g.dtype != c10::ScalarType::BFloat16 &&
        g.dtype != c10::ScalarType::Float && g.dtype != c10::ScalarType::Double)
        throw std::invalid_argument("attention requires floating point inputs");
    auto* arena = fb::FbCudaAllocator::instance().arena(device);
    if (!arena) throw std::logic_error("attention preparation requires an initialized GPU arena");
    auto device_hold = arena->device_claim();
    if (!device_hold) throw JobFailure(ErrorReason::CardUnavailable, "attention device is unavailable");
    c10::cuda::CUDAGuard guard(device);
    C10_CUDA_CHECK(cudaSetDevice(device));
    at::NoGradGuard no_grad;
    auto plan = std::make_shared<AttentionPlan>();
    plan->device_ = device; plan->geometry_ = g;
    plan->query_tile_ = query_tile ? std::min(query_tile, g.query_tokens) : g.query_tokens;
    plan->requested_tile_ = query_tile;
    const auto item = c10::elementSize(g.dtype);
    plan->output_ = aligned_device_tensor_bytes(bytes({g.batch, g.heads, g.query_tokens, g.value_width}, item));
    if (g.query_tokens == 0 || g.key_tokens == 0) {
        plan->backend_ = AttentionBackend::Empty;
        return plan;
    }
    // (a zero-byte buffer keeps its place in the storage list: the operator use's workspaces are positional, E30)
    const auto reserve_buffer = [&](std::size_t count) {
        count = aligned_device_tensor_bytes(count);
        plan->allocations_.push_back(count);
        plan->workspace_ = checked_resource_add(plan->workspace_, count);
    };
    const auto q_bytes = bytes({g.batch, g.heads, g.query_tokens, g.query_width}, item);
    const auto k_bytes = bytes({g.batch, g.kv_heads, g.key_tokens, g.query_width}, item);
    const auto v_bytes = bytes({g.batch, g.kv_heads, g.key_tokens, g.value_width}, item);
    if (g.normalize_inputs)
        for (const auto count : {q_bytes, k_bytes, v_bytes})
            reserve_buffer(count);
    const auto q = metadata(device, {g.batch, g.heads, g.query_tokens, g.query_width}, g.dtype);
    const auto k = metadata(device, {g.batch, g.kv_heads, g.key_tokens, g.query_width}, g.dtype);
    const auto v = metadata(device, {g.batch, g.kv_heads, g.key_tokens, g.value_width}, g.dtype);
    sdp::sdp_params parameters{q, k, v, {}, 0.0, g.causal, g.gqa};
    // (A deterministic request takes neither kernel backend: both accumulate
    // their backward with atomics, measured as a step whose forward repeats
    // bit for bit and whose gradient does not.)
    if (!g.deterministic && !g.has_mask && !query_tile && g.query_width == g.value_width &&
        g.query_width % 8 == 0 && sdp::can_use_flash_attention(parameters, false)) {
        plan->backend_ = AttentionBackend::Flash;
        for (const auto count : flash_allocations(g, device)) reserve_buffer(count);
        return plan;
    }
    // The installed efficient kernel requires equal Q/K/V head counts.
    // Explicit grouped expansion is part of this alternative's peak storage.
    parameters.key = metadata(device, {g.batch, g.heads, g.key_tokens, g.query_width}, g.dtype);
    parameters.value = metadata(device, {g.batch, g.heads, g.key_tokens, g.value_width}, g.dtype);
    parameters.enable_gqa = false;
    const auto native = efficient_attention_storage(device, g.dtype, g.query_width,
        g.value_width, g.query_tokens, g.key_tokens, g.has_mask);
    if (!query_tile && !g.deterministic && native.supported
        && sdp::can_use_mem_efficient_attention(parameters, false)) {
        plan->backend_ = AttentionBackend::Efficient;
        // (0 bytes where the kernel writes the output directly: listed in its place, E30)
        reserve_buffer(native.accumulator
                           ? bytes({g.batch, g.heads, g.query_tokens, g.value_width}, sizeof(float)) : 0);
        reserve_buffer(sizeof(std::int64_t));
        reserve_buffer(sizeof(std::int64_t));
    } else {
        plan->backend_ = AttentionBackend::Math;
        const auto acc = g.dtype == c10::ScalarType::Double ? sizeof(double) : sizeof(float);
        if (item != acc)
            for (const auto count : {q_bytes, k_bytes, v_bytes})
                reserve_buffer(checked_resource_mul(count / item, acc));
        reserve_buffer(bytes({g.batch, g.heads, plan->query_tile_, g.key_tokens}, acc));
        reserve_buffer(bytes({g.batch, g.heads, plan->query_tile_, g.key_tokens}, acc));
        reserve_buffer(bytes({g.batch, g.heads, plan->query_tile_, g.value_width}, acc));
        if (g.causal) {
            reserve_buffer(bytes({plan->query_tile_, g.key_tokens}, sizeof(bool)));
            reserve_buffer(bytes({g.key_tokens}, sizeof(std::int64_t)));
            reserve_buffer(bytes({plan->query_tile_}, sizeof(std::int64_t)));
        }
    }
    {
        // The grouped expansions of K and V, 0 bytes with equal head counts: listed in their place either way, since
        // the head counts are geometry, not a choice or a flag (E30).
        const bool grouped = g.heads != g.kv_heads;
        const auto width = plan->backend_ == AttentionBackend::Math
            ? (g.dtype == c10::ScalarType::Double ? sizeof(double) : sizeof(float)) : item;
        reserve_buffer(grouped ? bytes({g.batch, g.heads, g.key_tokens, g.query_width}, width) : 0);
        reserve_buffer(grouped ? bytes({g.batch, g.heads, g.key_tokens, g.value_width}, width) : 0);
    }
    if (g.has_mask) {
        const auto shape = mask_shape(g);
        const auto width = plan->backend_ == AttentionBackend::Math
            ? (g.dtype == c10::ScalarType::Double ? sizeof(double) : sizeof(float)) : item;
        reserve_buffer(bytes({shape[0], shape[1], shape[2], rounded(g.key_tokens, 8)}, width));
        if (g.boolean_mask)
            reserve_buffer(bytes({shape[0], shape[1], shape[2], shape[3]}, sizeof(bool)));
    }
    return plan;
}

at::Tensor AttentionPlan::execute(const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const std::optional<at::Tensor>& mask,
    std::optional<double> scale) const {
    const auto& g = geometry_;
    if (spdlog::should_log(spdlog::level::debug))
        spdlog::debug("[attention-plan] device={} target={} backend={} q={} k={} v={}",
            query.device().str(), device_, static_cast<int>(backend_),
            c10::str(query.sizes(), " strides=", query.strides()),
            c10::str(key.sizes(), " strides=", key.strides()),
            c10::str(value.sizes(), " strides=", value.strides()));
    auto incoming = geometry_of(query, key, value, mask, g.causal, g.gqa);
    incoming.requires_lse = g.requires_lse;
    if (!(query.is_meta() ? same_geometry(g, incoming) : matches(query.get_device(), incoming)))
        throw std::logic_error("attention execution differs from its committed geometry");
    if (backend_ == AttentionBackend::Empty) {
        // (on Dims: the backend is the prepared operator's choice for the evaluated geometry, B15)
        const auto d = dim_geometry(query, value);
        return fb::zeros({d.batch, d.heads, d.query_tokens, d.value_width}, query.options());
    }
    const auto normalize = [&](const at::Tensor& input) {
        if (!needs_copy(backend_, false, input)) return input;
        if (!g.normalize_inputs) throw std::logic_error("attention input normalization is not funded");
        return input.contiguous();
    };
    auto q = normalize(query);
    auto k = normalize(key);
    auto v = normalize(value);
    if (backend_ == AttentionBackend::Flash && train::needs_grad({q, k, v}))
        return flash_training(q, k, v, g, device_, scale);
    if (backend_ == AttentionBackend::Flash && query.is_meta())
        return flash_metadata(q, g, device_).first;
    if (backend_ == AttentionBackend::Flash)
        return std::get<0>(at::_scaled_dot_product_flash_attention(q, k, v, 0.0, g.causal, false, scale));
    const auto accumulation_dtype = g.dtype == c10::ScalarType::Double ? g.dtype : c10::ScalarType::Float;
    if (backend_ == AttentionBackend::Math) {
        q = q.to(accumulation_dtype); k = k.to(accumulation_dtype); v = v.to(accumulation_dtype);
    }
    if (g.heads != g.kv_heads) {
        k = k.repeat_interleave(g.heads / g.kv_heads, 1);
        v = v.repeat_interleave(g.heads / g.kv_heads, 1);
    }
    std::optional<at::Tensor> bias;
    if (g.has_mask) {
        (void)mask_shape(g);   // (checks the mask broadcasts)
        const auto d = dim_geometry(query, value);
        plan::Shape shape(4 - mask->dim(), plan::Dim(1));
        for (const auto& extent : fb::shape(*mask)) shape.push_back(extent);
        const auto original = fb::reshape(*mask, shape);
        shape[3] = plan::align_up(d.key_tokens, 8);
        auto storage = fb::empty(shape, q.options());
        auto selected = fb::narrow(storage, 3, 0, d.key_tokens);
        if (g.boolean_mask) {
            selected.zero_();
            selected.masked_fill_(original.logical_not(), -std::numeric_limits<double>::infinity());
        } else {
            selected.copy_(original);
        }
        bias = fb::expand(selected, {d.batch, d.heads, d.query_tokens, d.key_tokens});
    }
    if (backend_ == AttentionBackend::Efficient && train::needs_grad({q, k, v})) {
        // The native backward reads the forward's log-sum-exp, so the
        // training forward computes it; the bias is frozen input.
        struct Saved { at::Tensor q, k, v, bias, out, lse, seed, offset; };
        const auto saved = std::make_shared<Saved>();
        saved->q = q.detach(); saved->k = k.detach(); saved->v = v.detach();
        if (bias) saved->bias = bias->detach();
        const auto geometry = g;
        const auto device = device_;
        auto outputs = train::differentiable("efficient_attention", {q, k, v},
            [&]() -> std::vector<at::Tensor> {
                if (saved->q.is_meta()) {
                    auto* scope = MetaOperatorPlanningScope::current();
                    if (!scope) throw std::logic_error("metadata efficient attention requires native planning");
                    const auto d = dim_geometry(saved->q, saved->v);
                    auto output = fb::empty({d.batch, d.query_tokens, d.heads, d.value_width}, saved->q.options());
                    saved->lse = fb::empty({d.batch, d.heads, plan::align_up(d.query_tokens, 32)},
                                           saved->q.options().dtype(at::kFloat));
                    const auto storage = efficient_attention_storage(device, geometry.dtype,
                        geometry.query_width, geometry.value_width, geometry.query_tokens,
                        geometry.key_tokens, geometry.has_mask);
                    auto accumulator = scope->workspace(storage.accumulator
                        ? bytes({geometry.batch, geometry.query_tokens, geometry.heads,
                                 geometry.value_width}, sizeof(float)) : 0);
                    saved->out = output.transpose(1, 2);
                    return {saved->out};
                }
                std::optional<at::Tensor> attention_bias;
                if (saved->bias.defined()) attention_bias = saved->bias;
                auto result = at::_scaled_dot_product_efficient_attention(saved->q, saved->k,
                    saved->v, attention_bias, /*compute_log_sumexp=*/true, 0.0, geometry.causal, scale);
                saved->out = std::get<0>(result); saved->lse = std::get<1>(result);
                saved->seed = std::get<2>(result); saved->offset = std::get<3>(result);
                return {saved->out};
            },
            [saved, geometry, scale, device](const std::vector<at::Tensor>&) -> train::Backward {
                return [saved, geometry, scale, device](const std::vector<at::Tensor>& grads)
                           -> std::vector<at::Tensor> {
                    if (saved->q.is_meta()) {
                        auto* scope = MetaOperatorPlanningScope::current();
                        if (!scope) throw std::logic_error("metadata efficient backward requires native planning");
                        fb::count_work(fb::Dim(8 * geometry.batch * geometry.heads * geometry.query_tokens
                                               * geometry.key_tokens * geometry.query_width), 1);
                        // What the native operator allocates, in its order
                        // and for as long (K-12): the output gradient made
                        // dense in its [batch, tokens, heads, width] view,
                        // the three gradients, the dot product of the output
                        // and its gradient (the kernel's own, or stock
                        // operators before the launch), and the selected
                        // kernel's accumulation workspace.
                        const auto storage = efficient_attention_backward_storage(device, geometry.dtype,
                            geometry.batch, geometry.heads, geometry.query_tokens, geometry.key_tokens,
                            geometry.query_width, geometry.value_width);
                        if (!storage.supported)
                            throw std::logic_error("no native efficient-attention backward kernel for this geometry");
                        const auto upstream = grads.at(0).transpose(1, 2).contiguous();
                        const auto options = saved->q.options();
                        auto grad_q = at::empty({geometry.batch, geometry.query_tokens, geometry.heads,
                                                 geometry.query_width}, options);
                        auto grad_k = at::empty({geometry.batch, geometry.key_tokens, geometry.heads,
                                                 geometry.query_width}, options);
                        auto grad_v = at::empty({geometry.batch, geometry.key_tokens, geometry.heads,
                                                 geometry.value_width}, options);
                        const auto delta = storage.kernel_computes_delta
                            ? at::empty({geometry.batch, geometry.heads, geometry.query_tokens},
                                        options.dtype(at::kFloat))
                            : (upstream.to(at::kFloat) * saved->out.transpose(1, 2).to(at::kFloat))
                                  .sum(-1).transpose(-2, -1).contiguous();
                        at::Tensor workspace;
                        if (storage.workspace_bytes) {
                            // (the prepared kernel's: marked as a library workspace in the whole trace, but
                            //  not through scope->workspace(), whose library_workspace_bytes training's graph
                            //  storage adds to a pool that already holds this allocation)
                            const PlanStructureScope::Workspace record(
                                static_cast<std::size_t>(storage.workspace_bytes));
                            workspace = at::empty({storage.workspace_bytes}, options.dtype(at::kByte));
                        }
                        return {grad_q.transpose(1, 2), grad_k.transpose(1, 2), grad_v.transpose(1, 2)};
                    }
                    auto result = at::_scaled_dot_product_efficient_attention_backward(grads.at(0),
                        saved->q, saved->k, saved->v, saved->bias, saved->out, saved->lse,
                        saved->seed, saved->offset, 0.0, {true, true, true, false}, geometry.causal, scale);
                    return {std::get<0>(result), std::get<1>(result), std::get<2>(result)};
                };
            });
        return outputs.at(0);
    }
    if (backend_ == AttentionBackend::Efficient && query.is_meta()) {
        const auto d = dim_geometry(query, value);
        auto output = fb::empty({d.batch, d.query_tokens, d.heads, d.value_width}, query.options());
        auto* scope = MetaOperatorPlanningScope::current();
        if (!scope) throw std::logic_error("metadata efficient attention requires native planning");
        const auto storage = efficient_attention_storage(device_, g.dtype,
            g.query_width, g.value_width, g.query_tokens, g.key_tokens, g.has_mask);
        auto accumulator = scope->workspace(storage.accumulator
            ? bytes({g.batch, g.query_tokens, g.heads, g.value_width}, sizeof(float)) : 0);
        return output.transpose(1, 2);
    }
    if (backend_ == AttentionBackend::Efficient)
        return std::get<0>(at::_scaled_dot_product_efficient_attention(q, k, v, bias, false, 0.0, g.causal, scale));
    // The Math backend (B14): the query-tile loop on Dims, as a repeat whose passes write only into the output
    // made before it (its tile a formula: the prepared tile is min(query tile, query tokens)).
    const auto d = dim_geometry(query, value);
    auto output = fb::empty({d.batch, d.heads, d.query_tokens, d.value_width}, query.options());
    const auto factor = scale.value_or(1.0 / std::sqrt(static_cast<double>(g.query_width)));
    at::Tensor columns;
    if (g.causal) columns = fb::arange(d.key_tokens, q.options().dtype(c10::ScalarType::Long));
    const auto tile = requested_tile_ ? plan::min(plan::Dim(requested_tile_), d.query_tokens) : d.query_tokens;
    fb::plan_chunks("attention_math", d.query_tokens, tile, [&](const plan::Dim& offset, const plan::Dim& count) {
        auto scores = fb::matmul(fb::narrow(q, 2, offset, count), k.transpose(2, 3));
        scores.mul_(factor);
        if (bias) scores.add_(fb::narrow(*bias, 2, offset, count));
        if (g.causal) {
            const auto rows = fb::arange(offset, offset + count, columns.options());
            scores.masked_fill_(columns.unsqueeze(0) > rows.unsqueeze(1),
                -std::numeric_limits<double>::infinity());
        }
        auto probabilities = scores.softmax(-1);
        // Softmax's backward reads its own output, so a recorded graph gets
        // the out-of-place form.
        if (probabilities.requires_grad()) probabilities = probabilities.nan_to_num(0.0);
        else probabilities.nan_to_num_(0.0);
        fb::narrow(output, 2, offset, count).copy_(fb::matmul(probabilities, v));
    // (a recorded graph keeps each pass's softmax for its backward: those passes leave tensors behind)
    }, train::needs_grad({q, k, v}) ? fb::RepeatPasses::Kept : fb::RepeatPasses::InPlace);
    return output;
}

namespace {
// The "attention" operator use (§5.3): geometry [batch, heads, kv heads, query tokens, key tokens, query
// width, value width, then strides (4) and offset of q, k and v, then the mask's rank and sizes]; flags
// [entry (0 managed, 1 flash with log-sum-exp, 2 a hand-written plan's: simulated_attention), dtype, causal,
// mask, boolean mask, gqa, requires_lse, deterministic, query tile].
//
// The geometry's one layout: the sizes, each operand's strides and offset, the mask's rank and sizes (empty:
// none).
plan::Shape attention_use_geometry_of(const plan::Layout& q, const plan::Layout& k, const plan::Layout& v,
                                      const plan::Shape& mask) {
    plan::Shape g{q.sizes.at(0), q.sizes.at(1), k.sizes.at(1), q.sizes.at(2), k.sizes.at(2), q.sizes.at(3),
                  v.sizes.at(3)};
    for (const auto* layout : {&q, &k, &v}) {
        g.insert(g.end(), layout->strides.begin(), layout->strides.end());
        g.push_back(layout->offset);
    }
    g.emplace_back(static_cast<std::int64_t>(mask.size()));
    g.insert(g.end(), mask.begin(), mask.end());
    return g;
}
plan::Shape attention_use_geometry(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                   const std::optional<at::Tensor>& mask) {
    auto* trace = plan::PlanTrace::active();
    const auto layout = [&](const at::Tensor& t) {
        if (trace) return trace->layout_of(t);
        return plan::Layout{fb::shape(t), plan::constant_shape(t.strides().vec()), plan::Dim(t.storage_offset())};
    };
    return attention_use_geometry_of(layout(q), layout(k), layout(v),
                                     mask && mask->defined() ? fb::shape(*mask) : plan::Shape{});
}

std::vector<std::int64_t> attention_use_flags(const AttentionGeometry& g, std::int64_t entry, std::int64_t query_tile) {
    return {entry, static_cast<std::int64_t>(g.dtype), g.causal, g.has_mask, g.boolean_mask, g.gqa,
            g.requires_lse, g.deterministic, query_tile};
}


plan::PreparedUse prepare_attention_use(int cuda_index, std::span<const std::int64_t> geo,
                                        std::span<const std::int64_t> f) {
    if (geo.size() < 7 + 15 + 1 || f.size() != 9) throw std::invalid_argument("attention use: malformed geometry");
    if (f[0] < 0 || f[0] > 2) throw std::invalid_argument("attention use: unknown entry");
    const auto mask_rank = static_cast<std::size_t>(geo[22]);
    if (geo.size() != 23 + mask_rank) throw std::invalid_argument("attention use: malformed mask geometry");
    AttentionGeometry g;
    g.batch = geo[0]; g.heads = geo[1]; g.kv_heads = geo[2];
    g.query_tokens = geo[3]; g.key_tokens = geo[4]; g.query_width = geo[5]; g.value_width = geo[6];
    const bool lse_entry = f[0] == 1;
    g.dtype = static_cast<c10::ScalarType>(f[1]);
    g.causal = f[2] != 0; g.has_mask = f[3] != 0; g.boolean_mask = f[4] != 0; g.gqa = f[5] != 0;
    g.requires_lse = f[6] != 0; g.deterministic = f[7] != 0;
    g.mask_shape.assign(geo.begin() + 23, geo.end());
    const auto native = prepare_attention(cuda_index, g, f[8]);
    const auto item = c10::elementSize(g.dtype);
    plan::PreparedUse use;
    use.invocations = 1;
    use.compute_operations = 4.0 * static_cast<double>(g.batch) * static_cast<double>(g.heads) *
                             static_cast<double>(g.query_tokens) * static_cast<double>(g.key_tokens) *
                             static_cast<double>(g.query_width);
    // What the Meta execution makes through MetaOperatorPlanningScope, in its order. Entry 2 (a hand-written
    // plan's, simulated_attention): the native operator's whole storage, in its order (the input copies, the
    // log-sum-exp, the backend's buffers: every one a workspace, so each follows the evaluated geometry), and the
    // Math backend's query-tile loop counted (it is never executed in the simulation).
    if (f[0] == 2) {
        use.workspaces = native->storage_allocations();
        if (native->backend() == AttentionBackend::Math) {
            // (execute's Math path: before the loop, the casts to the accumulator type, the GQA expansions and
            // the mask's bias; per tile, matmul, scale, softmax, nan_to_num, matmul and copy, the bias add with a
            // mask, the causal rows' arange, comparison and fill; the causal columns' arange once)
            const auto tiles = static_cast<std::uint64_t>((g.query_tokens + native->query_tile() - 1) /
                                                          native->query_tile());
            const auto acc = g.dtype == c10::ScalarType::Double ? sizeof(double) : sizeof(float);
            const std::uint64_t before = (item != acc ? 3 : 0) + (g.heads != g.kv_heads ? 2 : 0) +
                                         (g.has_mask ? (g.boolean_mask ? 3 : 1) : 0) + (g.causal ? 1 : 0);
            use.invocations = before + tiles * (6 + (g.has_mask ? 1 : 0) + (g.causal ? 3 : 0));
        }
    } else if (native->backend() == AttentionBackend::Flash) {
        auto buffers = flash_allocations(g, cuda_index);
        buffers.erase(buffers.begin());   // (the log-sum-exp is a tensor of its own)
        use.workspaces = std::move(buffers);
    } else if (native->backend() == AttentionBackend::Efficient) {
        const auto storage = efficient_attention_storage(cuda_index, g.dtype, g.query_width, g.value_width,
                                                         g.query_tokens, g.key_tokens, g.has_mask);
        // (the Meta execution always makes the accumulator, 0 bytes where the kernel writes the output directly)
        use.workspaces = {storage.accumulator ? bytes({g.batch, g.query_tokens, g.heads, g.value_width}, sizeof(float))
                                              : 0};
    }
    // The choice: the backend, the swapped single-token Flash layout, and which inputs execute copies.
    const std::array<std::int64_t, 3> rows{g.heads, g.kv_heads, g.kv_heads};
    const std::array<std::int64_t, 3> tokens{g.query_tokens, g.key_tokens, g.key_tokens};
    const std::array<std::int64_t, 3> widths{g.query_width, g.query_width, g.value_width};
    std::int64_t choice = static_cast<std::int64_t>(native->backend());
    if (native->backend() == AttentionBackend::Flash && g.query_tokens == 1 && g.heads > g.kv_heads) choice |= 1 << 3;
    for (std::size_t t = 0; t < 3; ++t) {
        const std::array<std::int64_t, 4> sizes{g.batch, rows[t], tokens[t], widths[t]};
        const auto strides = geo.subspan(7 + 5 * t, 4);
        const bool copies = lse_entry ? strides[3] != 1
                                      : needs_copy(native->backend(), false, sizes, at::IntArrayRef(strides.data(), 4),
                                                   geo[7 + 5 * t + 4], item);
        if (copies) choice |= std::int64_t{1} << (4 + t);
    }
    use.choice = choice;
    // (the log-sum-exp entry funds the native operator's whole storage, its normalising copies included,
    // as managed_flash_attention_lse does)
    if (lse_entry) use.funding = native->workspace_bytes();
    use.attach = [native, cuda_index](StageResourcePlan& plan) {
        for (const auto& existing : plan.attention_plans)
            if (existing == native || (existing->backend() == native->backend() &&
                                       existing->matches(cuda_index, native->geometry())))
                return;
        plan.attention_plans.push_back(native);
    };
    use.handle = native;
    return use;
}
}  // namespace

namespace {
std::string geometry_text(const AttentionGeometry& g) {
    std::string mask;
    for (const auto d : g.mask_shape) mask += (mask.empty() ? "" : "x") + std::to_string(d);
    return "b" + std::to_string(g.batch) + " h" + std::to_string(g.heads) + "/" + std::to_string(g.kv_heads) +
           " q" + std::to_string(g.query_tokens) + " k" + std::to_string(g.key_tokens) + " w" +
           std::to_string(g.query_width) + "/" + std::to_string(g.value_width) + " " + c10::toString(g.dtype) +
           (g.causal ? " causal" : "") + (g.has_mask ? " mask[" + mask + (g.boolean_mask ? " bool]" : "]") : "") +
           (g.gqa ? " gqa" : "") + (g.requires_lse ? " lse" : "") +
           (g.deterministic ? " deterministic" : "");
}
}  // namespace

void register_attention_use() { plan::register_operator_kind("attention", prepare_attention_use); }

at::Tensor managed_attention(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const std::optional<at::Tensor>& mask,
    double dropout, bool causal, std::optional<double> scale, bool gqa) {
    if (dropout != 0.0) throw std::invalid_argument("inference attention cannot use dropout");
    const auto geometry = geometry_of(q, k, v, mask, causal, gqa);
    if (q.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        if (!scope) throw std::logic_error("metadata attention requires native operator planning");
        plan::OperatorUseScope use("attention", attention_use_geometry(q, k, v, mask),
                                   attention_use_flags(geometry, 0, scope->plan().attention_query_tile));
        const auto native = std::static_pointer_cast<const AttentionPlan>(use.prepared().handle);
        return native->execute(q, k, v, mask, scale);
    }
    const auto stage = StageResourcePlanScope::current();
    if (!stage) throw std::logic_error("attention has no committed stage resource plan");
    for (const auto& plan : stage->attention_plans)
        if (plan && plan->matches(q.get_device(), geometry)) return plan->execute(q, k, v, mask, scale);
    // (named: which geometry ran, and the plan's declared ones with their cards, the first eight)
    std::string declared;
    std::size_t listed = 0, total = 0;
    for (const auto& plan : stage->attention_plans) {
        if (!plan) continue;
        if (listed++ < 8)
            declared += (declared.empty() ? "" : "; ") + geometry_text(plan->geometry()) + " on cuda:" +
                        std::to_string(plan->device());
        ++total;
    }
    if (total > 8) declared += "; ... " + std::to_string(total - 8) + " more";
    throw std::logic_error("attention geometry was not declared before stage admission: ran " + geometry_text(geometry) +
                           " on cuda:" + std::to_string(q.get_device()) + ", declared [" + declared + "]");
}

std::pair<at::Tensor, at::Tensor> managed_flash_attention_lse(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, bool causal, std::optional<double> scale) {
    auto geometry = geometry_of(q, k, v, {}, causal, q.size(1) != k.size(1));
    geometry.requires_lse = true;
    if (q.is_meta()) {
        auto* scope = MetaOperatorPlanningScope::current();
        if (!scope) throw std::logic_error("partial attention metadata requires native planning");
        plan::OperatorUseScope use("attention", attention_use_geometry(q, k, v, {}), attention_use_flags(geometry, 1, 0));
        const auto native = std::static_pointer_cast<const AttentionPlan>(use.prepared().handle);
        if (native->backend() != AttentionBackend::Flash)
            throw std::logic_error("partial attention requires a supported Flash kernel");
        const auto normalized_q = q.stride(-1) == 1 ? q : q.contiguous();
        const auto normalized_k = k.stride(-1) == 1 ? k : k.contiguous();   // (alive as in the real run)
        const auto normalized_v = v.stride(-1) == 1 ? v : v.contiguous();
        auto result = flash_metadata(normalized_q, geometry, scope->cuda_index());
        // (the native operator's whole storage is funded, as before: its normalising copies included)
        scope->plan().library_workspace_bytes = std::max(scope->plan().library_workspace_bytes, native->workspace_bytes());
        return result;
    }
    const auto stage = StageResourcePlanScope::current();
    if (!stage) throw std::logic_error("partial attention has no committed stage resource plan");
    for (const auto& plan : stage->attention_plans) {
        if (!plan || plan->backend() != AttentionBackend::Flash ||
            !plan->matches(q.get_device(), geometry)) continue;
        // Flash always produces its log-sum-exp tensor, and the selected
        // plan already funds that tensor alongside split accumulators.
        const auto normalize = [&](const at::Tensor& tensor) {
            if (tensor.stride(-1) == 1) return tensor;
            if (!plan->geometry().normalize_inputs)
                throw std::logic_error("partial attention input normalization is not funded");
            return tensor.contiguous();
        };
        auto result = at::_scaled_dot_product_flash_attention(normalize(q), normalize(k), normalize(v),
            0.0, causal, false, scale);
        return {std::move(std::get<0>(result)), std::move(std::get<1>(result))};
    }
    throw std::logic_error("partial attention flash geometry was not declared before stage admission");
}
ResourceLiveness::Value simulated_attention(ResourceLiveness& live, const AttentionGeometry& g,
                                            const plan::Shape& q, const plan::Shape& k, const plan::Shape& v,
                                            const plan::Shape& mask, std::int64_t query_tile) {
    if (q.size() != 4 || k.size() != 4 || v.size() != 4)
        throw std::invalid_argument("simulated attention requires rank-four operands");
    if (g.has_mask != !mask.empty()) throw std::invalid_argument("simulated attention mask disagrees with its geometry");
    const auto dense = [](const plan::Shape& shape) {
        return plan::Layout{shape, plan::contiguous_strides(shape), plan::Dim(0)};
    };
    const auto geometry = attention_use_geometry_of(dense(q), dense(k), dense(v), mask);
    plan::OperatorUseScope use("attention", geometry, attention_use_flags(g, 2, query_tile));
    // (the native execution's whole storage, held through the call: the use's workspaces, entry 2. Its order
    // within the call is not modelled: everything is live at its end. The input copies stay funded though these
    // operands are dense: the run may match this plan with strided inputs, which execute copies)
    const auto storage = live.workspaces(use.prepared().workspaces);
    auto output = live.tensor({q[0], q[1], q[2], v[3]}, g.dtype);
    return output;
}

}  // namespace foxburrow
