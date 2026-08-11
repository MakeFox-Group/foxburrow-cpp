#include "foxburrow/weights.hpp"

#include "foxburrow/pinned_staging.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <cuda_runtime.h>

#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace foxburrow {

namespace {

bool shapes_equal(c10::IntArrayRef a, c10::IntArrayRef b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

std::string shape_string(c10::IntArrayRef sz) {
    std::string out = "[";
    for (std::size_t i = 0; i < sz.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(sz[i]);
    }
    out += "]";
    return out;
}

// Copy one CPU source tensor into a target nn::Module tensor on a device.
// Mirrors state_dict_loader::copy_one's default-path behaviour — staging
// ring + cudaMemcpyAsync — but the source is one of our cached params_
// tensors instead of a SafetensorsFile's ready_ entry.
void copy_one(torch::Tensor& dst,
              const torch::Tensor& src_cpu,
              std::optional<c10::ScalarType> target_dtype,
              const std::string& key,
              LoadStats& stats)
{
    if (!shapes_equal(src_cpu.sizes(), dst.sizes())) {
        stats.shape_mismatches.push_back(
            key + " expected shape " + shape_string(src_cpu.sizes()) +
            " vs module shape " + shape_string(dst.sizes()));
        return;
    }

    if (!dst.device().is_cuda()) {
        // CPU target (rare): plain libtorch copy with on-the-fly conversion.
        dst.data().copy_(src_cpu, /*non_blocking=*/false);
        stats.bytes_copied += static_cast<std::size_t>(src_cpu.nbytes());
        return;
    }

    auto stream = at::cuda::getCurrentCUDAStream(dst.device().index());

    // The dtype the GPU param wants. If target_dtype is supplied it MUST
    // agree with the module's tensor dtype (caller's responsibility); the
    // effective destination dtype is the module tensor's.
    const c10::ScalarType want = dst.scalar_type();

    const torch::Tensor* upload_src = &src_cpu;
    torch::Tensor convert_buf;
    if (src_cpu.scalar_type() != want) {
        // Slow path: this hits only when the Weights bag was built at a
        // dtype that differs from the module's. The steady state is
        // matched dtype (Weights built at config.inference_dtype, module
        // also built at config.inference_dtype) and this branch is never
        // taken. When it IS taken, the per-tensor clone+cast is correct
        // but pays the convert cost on every load_into call rather than
        // once at cache-fill time.
        convert_buf = src_cpu.to(want).contiguous();
        upload_src = &convert_buf;
    }
    (void)target_dtype;   // contract signal only; effective dtype = dst.scalar_type()

    PinnedStagingRing::instance().copy_h2d(
        dst.data_ptr(),
        upload_src->data_ptr(),
        upload_src->nbytes(),
        stream.stream(),
        dst.device().index());
    stats.bytes_copied += static_cast<std::size_t>(upload_src->nbytes());
}

}  // namespace

Weights::Weights(std::string label,
                 std::string prefix,
                 c10::ScalarType dtype,
                 int home_node)
    : label_(std::move(label)),
      prefix_(std::move(prefix)),
      dtype_(dtype),
      home_node_(home_node)
{}

void Weights::insert(std::string stripped_key, torch::Tensor cpu_tensor) {
    if (!cpu_tensor.defined()) {
        throw std::invalid_argument(
            "Weights::insert(" + stripped_key + "): undefined tensor");
    }
    if (cpu_tensor.device().is_cuda()) {
        throw std::invalid_argument(
            "Weights::insert(" + stripped_key + "): tensor must be on CPU");
    }
    params_.emplace(std::move(stripped_key), std::move(cpu_tensor));
}

void Weights::finalize() {
    std::size_t total = 0;
    for (const auto& [_, t] : params_) total += static_cast<std::size_t>(t.nbytes());
    bytes_ = total;
}

const torch::Tensor* Weights::get(std::string_view stripped_key) const {
    auto it = params_.find(std::string(stripped_key));
    if (it == params_.end()) return nullptr;
    return &it->second;
}

std::vector<std::string> Weights::keys() const {
    std::vector<std::string> out;
    out.reserve(params_.size());
    for (const auto& [k, _] : params_) out.push_back(k);
    return out;
}

LoadStats Weights::load_into(torch::nn::Module& module,
                             torch::Device device,
                             std::optional<c10::ScalarType> target_dtype) const
{
    LoadStats stats;
    std::unordered_set<std::string> consumed;

    // §5.4 / D24: the copies run on a POOL COPY STREAM, not the lane's
    // compute stream — a resident load now overlaps its own lane's compute
    // (the block prefetcher proved this exact pattern). The host-side
    // synchronize at the end preserves today's visibility contract: by the
    // time load_into returns, every copy has retired, so any stream the
    // caller uses next observes the weights.
    std::optional<c10::cuda::CUDAStreamGuard> copy_guard;
    std::optional<at::cuda::CUDAStream> copy_stream;
    if (device.is_cuda()) {
        copy_stream = at::cuda::getStreamFromPool(/*isHighPriority=*/false,
                                                  device.index());
        copy_guard.emplace(*copy_stream);
    }

    for (const auto& kv : module.named_parameters(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        const torch::Tensor* src = get(name);
        if (!src) {
            stats.missing.push_back(name);
            continue;
        }
        copy_one(t, *src, target_dtype, name, stats);
        consumed.insert(name);
        ++stats.params_loaded;
    }

    for (const auto& kv : module.named_buffers(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        const torch::Tensor* src = get(name);
        if (!src) {
            stats.missing.push_back(name);
            continue;
        }
        copy_one(t, *src, target_dtype, name, stats);
        consumed.insert(name);
        ++stats.buffers_loaded;
    }

    if (copy_stream.has_value()) {
        cudaStreamSynchronize(copy_stream->stream());
    }

    // Informational: tensors we hold that the module didn't ask for.
    for (const auto& [k, _] : params_) {
        if (consumed.find(k) == consumed.end()) stats.unused.push_back(k);
    }
    return stats;
}

}  // namespace foxburrow
