#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/failure.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/shape_module_construction.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

#include <stdexcept>
#include <unordered_set>

namespace foxburrow {

namespace {

bool shapes_equal(const std::vector<int64_t>& a, c10::IntArrayRef b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

void copy_one(
    torch::Tensor& dst,
    SafetensorsFile& weights,
    const std::string& key,
    torch::Device target_device,
    std::optional<c10::ScalarType> target_dtype,
    LoadStats& stats)
{
    auto entry = weights.get(key);
    if (!entry) {
        stats.missing.push_back(key);
        return;
    }

    if (!shapes_equal(entry->shape, dst.sizes())) {
        std::string msg = key + " expected shape [";
        for (std::size_t i = 0; i < entry->shape.size(); ++i) {
            if (i) msg += ", ";
            msg += std::to_string(entry->shape[i]);
        }
        msg += "] vs module shape [";
        for (std::size_t i = 0; i < dst.sizes().size(); ++i) {
            if (i) msg += ", ";
            msg += std::to_string(dst.sizes()[i]);
        }
        msg += "]";
        stats.shape_mismatches.push_back(std::move(msg));
        return;
    }

    (void)target_dtype;

    if (!target_device.is_cuda()) {
        // CPU target (rare): plain libtorch copy with on-the-fly conversion.
        auto src = weights.materialize(key);
        dst.data().copy_(src, /*non_blocking=*/false);
        stats.bytes_copied += entry->bytes;
        return;
    }

    auto stream = at::cuda::getCurrentCUDAStream(target_device.index());
    // Prepared source storage matches the destination representation exactly.
    const torch::Tensor& ready = weights.materialize_ready(key, dst.scalar_type());
    if (!ready.is_contiguous() || !dst.is_contiguous() || ready.strides() != dst.strides())
        throw std::logic_error("state-dict upload requires a prepared matching contiguous layout: " + key);
    PinnedStagingRing::instance().copy_h2d(dst.data_ptr(), ready.data_ptr(),
                                           ready.nbytes(), stream.stream(),
                                           target_device.index());
    stats.bytes_copied += ready.nbytes();
}

}  // namespace

LoadStats bind_prepared_state_dict(torch::nn::Module& module, SafetensorsFile& weights,
    const std::function<std::optional<std::string>(const std::string&)>& mapper,
    c10::ScalarType float_dtype) {
    torch::NoGradGuard no_grad;
    std::vector<std::pair<torch::Tensor, torch::Tensor>> bindings;
    std::unordered_set<std::string> consumed;
    LoadStats stats;
    const auto prepare = [&](const auto& named, std::size_t& count) {
        for (const auto& kv : named) {
            const auto key = mapper ? mapper(kv.key()) : std::optional<std::string>(kv.key());
            if (!key) throw JobFailure(ErrorReason::ModelUnusable,
                "required host parameter has no source mapping: " + kv.key());
            const auto entry = weights.get(*key);
            if (!entry || entry->shape != kv.value().sizes().vec())
                throw JobFailure(ErrorReason::ModelUnusable, "required host parameter missing or wrong shape: " + *key);
            const auto dtype = kv.value().is_floating_point() ? float_dtype : kv.value().scalar_type();
            bindings.emplace_back(kv.value(), weights.materialize_ready(*key, dtype));
            consumed.insert(*key);
            ++count;
        }
    };
    prepare(module.named_parameters(), stats.params_loaded);
    prepare(module.named_buffers(), stats.buffers_loaded);
    for (const auto& key : weights.keys())
        if (!consumed.contains(key)) stats.unused.push_back(key);
    for (auto& [target, source] : bindings) bind_inference_tensor(target, source);
    return stats;
}

LoadStats load_state_dict(
    torch::nn::Module& module,
    SafetensorsFile& weights,
    const std::function<std::optional<std::string>(const std::string&)>& mapper,
    torch::Device target_device,
    std::optional<c10::ScalarType> target_dtype)
{
    LoadStats stats;
    std::unordered_set<std::string> consumed_keys;

    for (const auto& kv : module.named_parameters(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        auto mapped = mapper ? mapper(name) : std::optional<std::string>(name);
        if (!mapped) { stats.missing.push_back(name); continue; }
        copy_one(t, weights, *mapped, target_device, target_dtype, stats);
        consumed_keys.insert(*mapped);
        ++stats.params_loaded;
    }

    for (const auto& kv : module.named_buffers(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        auto mapped = mapper ? mapper(name) : std::optional<std::string>(name);
        if (!mapped) { stats.missing.push_back(name); continue; }
        copy_one(t, weights, *mapped, target_device, target_dtype, stats);
        consumed_keys.insert(*mapped);
        ++stats.buffers_loaded;
    }

    // Sync the stream so callers can use the loaded params immediately.
    // Without this, the cudaMemcpyAsync calls above are still in flight when
    // we return, and any subsequent compute on the params would be serialized
    // on the same stream anyway — but we sync explicitly so timing logs are
    // accurate.
    if (target_device.is_cuda()) {
        auto stream = at::cuda::getCurrentCUDAStream(target_device.index());
        C10_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    }

    // Compute unused safetensors keys (informational only).
    for (const auto& k : weights.keys()) {
        if (consumed_keys.find(k) == consumed_keys.end()) {
            stats.unused.push_back(k);
        }
    }
    return stats;
}

LoadStats load_state_dict_with_prefix(
    torch::nn::Module& module,
    SafetensorsFile& weights,
    const std::string& prefix,
    torch::Device target_device,
    std::optional<c10::ScalarType> target_dtype)
{
    auto mapper = [prefix](const std::string& name) -> std::optional<std::string> {
        return prefix + name;
    };
    return load_state_dict(module, weights, mapper, target_device, target_dtype);
}

}  // namespace foxburrow
