#include "foxburrow/state_dict_loader.hpp"

#include "foxburrow/dtype.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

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
    const bool same_dtype =
        safetensors_dtype_to_torch(entry->dtype) == dst.scalar_type();

    if (target_device.is_cuda() && same_dtype) {
        // Fast path: source is pinned host memory (cudaHostAlloc'd by
        // SafetensorsFile), dest is GPU with matching dtype. Do a direct
        // async cudaMemcpy on the worker's current stream — libtorch's
        // copy_() can't take this path because torch::from_blob() doesn't
        // mark the resulting CPU tensor as pinned, so libtorch would fall
        // back to the synchronous pageable transfer (~300 MB/s).
        auto stream = at::cuda::getCurrentCUDAStream(target_device.index());
        const std::size_t bytes = entry->bytes;
        if (auto err = cudaMemcpyAsync(
                dst.data_ptr(), entry->data, bytes,
                cudaMemcpyHostToDevice, stream.stream());
            err != cudaSuccess)
        {
            throw std::runtime_error(
                std::string("cudaMemcpyAsync(") + key + "): " + cudaGetErrorString(err));
        }
        stats.bytes_copied += bytes;
        return;
    }

    // Slow / fallback path: dtype conversion or non-CUDA target. Use libtorch.
    auto src = weights.materialize(key);
    const bool non_blocking = target_device.is_cuda();
    dst.data().copy_(src, /*non_blocking=*/non_blocking);
    stats.bytes_copied += entry->bytes;
}

}  // namespace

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
        cudaStreamSynchronize(stream.stream());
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
