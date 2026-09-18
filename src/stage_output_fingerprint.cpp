#include "foxburrow/stage_output_fingerprint.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/lane.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/cuda_allocator.hpp"
#include "foxburrow/shared_module_guard.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <openssl/evp.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
namespace foxburrow {
namespace {
constexpr std::size_t chunk_bytes = 64 * 1024;
struct LaneBuffer {
    std::shared_ptr<HostWeightSlab> slab;
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash{EVP_MD_CTX_new(), EVP_MD_CTX_free};
};
std::vector<std::unique_ptr<LaneBuffer>> buffers;
thread_local const StageOutputFingerprintScope* active = nullptr;
void check_digest(int result) {
    if (result != 1) throw std::runtime_error("stage output SHA256 failed");
}
std::string dimensions(at::IntArrayRef values) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
    out << ']';
    return out.str();
}
}
void initialize_stage_output_fingerprints(bool enabled, std::size_t lanes) {
    if (!enabled) return;
    if (!buffers.empty()) throw std::logic_error("stage fingerprints initialized twice");
    if (!lanes || lanes > std::numeric_limits<std::size_t>::max() / chunk_bytes)
        throw std::invalid_argument("invalid fingerprint lane count");
    auto pools = ModelCache::system().pools();
    if (pools.empty()) throw std::logic_error("fingerprints require a configured host domain");
    auto& pool = *pools.front();
    ModelPool::Transaction transaction(pool, lanes * chunk_bytes);
    std::vector<std::unique_ptr<LaneBuffer>> ready;
    for (std::size_t i = 0; i < lanes; ++i) {
        auto buffer = std::make_unique<LaneBuffer>();
        if (!buffer->hash) throw std::bad_alloc();
        check_digest(EVP_DigestInit_ex(buffer->hash.get(), EVP_sha256(), nullptr));
        auto claim = std::make_shared<ModelPool::HostReservation>(pool.reserve_host(chunk_bytes));
        buffer->slab = HostWeightSlab::make(chunk_bytes, std::move(claim));
        if (!buffer->slab) throw std::bad_alloc();
        ready.push_back(std::move(buffer));
    }
    buffers = std::move(ready);
    spdlog::warn("[stage-fingerprint] enabled: exact logical-byte SHA256; synchronized D2H changes stage timings; staging={} bytes", lanes * chunk_bytes);
}
StageOutputFingerprintScope::StageOutputFingerprintScope(const Stage& stage, const Lane& lane)
    : previous_(active), stage_(stage), lane_(lane), members_(stage.composite_members()) {
    if (!buffers.empty()) active = this;
}
StageOutputFingerprintScope::~StageOutputFingerprintScope() { active = previous_; }
void fingerprint_stage_output(const std::string& stage, int slot, const at::Tensor& tensor) {
    if (!active || !tensor.defined()) return;
    const auto& scope = *active;
    const Stage* published = &scope.stage_;
    if (stage != scope.stage_.id()) {
        const auto found = std::find_if(scope.members_.begin(), scope.members_.end(),
            [&](const auto& member) { return member && member->id() == stage; });
        if (found == scope.members_.end())
            throw std::logic_error("fingerprint publication stage mismatch");
        published = found->get();
    }
    if (tensor.layout() != at::kStrided || tensor.is_quantized() || tensor.is_conj() || tensor.is_neg() ||
        (!tensor.is_cpu() && !tensor.is_cuda())) {
        if (scope.members_.empty()) {
            spdlog::warn("[stage-fingerprint] job={} attempt={} stage={} slot={} status=unsupported-layout-or-view",
                         published->job_id(), published->attempt_id(), stage, slot);
        } else {
            spdlog::warn("[stage-fingerprint] job={} attempt={} stage={} physical_stage={} cohort_width={} slot={} status=unsupported-layout-or-view",
                         published->job_id(), published->attempt_id(), stage, scope.stage_.id(),
                         scope.members_.size(), slot);
        }
        return;
    }
    auto& buffer = *buffers.at(static_cast<std::size_t>(scope.lane_.index()));
    auto* context = buffer.hash.get();
    check_digest(EVP_DigestInit_ex(context, EVP_sha256(), nullptr));
    const auto element = static_cast<std::size_t>(tensor.element_size());
    const auto count = static_cast<std::size_t>(tensor.numel());
    if (!element || element > chunk_bytes || count > std::numeric_limits<std::size_t>::max() / element)
        throw std::overflow_error("fingerprint tensor size overflow");
    const auto sizes = tensor.sizes();
    const auto strides = tensor.strides();
    // Reject negative strides explicitly; ordinary dense/expanded/permuted
    // outputs use nonnegative strides. No guessed hashes for unsupported views.
    for (const auto stride : strides) if (stride < 0) {
        if (scope.members_.empty()) {
            spdlog::warn("[stage-fingerprint] job={} attempt={} stage={} slot={} status=negative-stride",
                         published->job_id(), published->attempt_id(), stage, slot);
        } else {
            spdlog::warn("[stage-fingerprint] job={} attempt={} stage={} physical_stage={} cohort_width={} slot={} status=negative-stride",
                         published->job_id(), published->attempt_id(), stage, scope.stage_.id(),
                         scope.members_.size(), slot);
        }
        return;
    }
    auto offset = [&](std::size_t logical) {
        std::size_t result = 0;
        for (std::size_t d = sizes.size(); d-- > 0;) {
            const auto size = static_cast<std::size_t>(sizes[d]);
            const auto coordinate = logical % size;
            logical /= size;
            const auto stride = static_cast<std::size_t>(strides[d]);
            if (coordinate && stride > (std::numeric_limits<std::size_t>::max() - result) / coordinate)
                throw std::overflow_error("fingerprint stride overflow");
            result += coordinate * stride;
        }
        if (result > (std::numeric_limits<std::size_t>::max() - element) / element)
            throw std::overflow_error("fingerprint byte offset overflow");
        return result * element;
    };
    const auto stream = tensor.is_cuda()
        ? c10::cuda::getCurrentCUDAStream(tensor.get_device())
        : c10::cuda::getCurrentCUDAStream();
    c10::cuda::CUDAGuard guard(stream.device_index());
    const auto storage_bytes = tensor.storage().nbytes();
    const auto storage_offset = tensor.storage_offset();
    if (storage_offset < 0 || static_cast<std::size_t>(storage_offset) > storage_bytes / element)
        throw std::logic_error("fingerprint storage offset out of bounds");
    const auto available_bytes = storage_bytes - static_cast<std::size_t>(storage_offset) * element;
    auto poison = [&] {
        poison_device(stream.device_index());
        if (auto* arena = fb::FbCudaAllocator::instance().arena(stream.device_index()))
            arena->mark_completion_failed();
    };
    auto synchronize = [&] {
        try { stream.synchronize(); }
        catch (...) {
            // Quarantine the producing device before the publication argument
            // unwinds, just as the ordinary stage-transfer path does.
            poison();
            throw;
        }
    };
    // Match the exact producing stream selected by StageBus, including a
    // temporary stream guard used for an asynchronous CPU output transfer.
    if (tensor.is_cpu()) synchronize();
    const auto* source = static_cast<const std::uint8_t*>(tensor.const_data_ptr());
    auto copy_span = [&](std::size_t begin, std::size_t bytes) {
        if (begin > available_bytes || bytes > available_bytes - begin)
            throw std::logic_error("fingerprint span exceeds tensor backing storage");
        if (tensor.is_cuda()) {
            try {
                C10_CUDA_CHECK(cudaMemcpyAsync(buffer.slab->data(), source + begin, bytes,
                                              cudaMemcpyDeviceToHost, stream.stream()));
            } catch (...) { poison(); throw; }
            synchronize();
        } else std::memcpy(buffer.slab->data(), source + begin, bytes);
    };
    if (tensor.is_contiguous()) {
        for (std::size_t begin = 0; begin < count * element;) {
            const auto bytes = std::min(chunk_bytes, count * element - begin);
            copy_span(begin, bytes);
            check_digest(EVP_DigestUpdate(context, buffer.slab->data(), bytes));
            begin += bytes;
        }
    } else {
        // Gather logical row-major bytes on the CPU. A physical span is copied
        // once per bounded group; gaps are never hashed. No GPU scratch or
        // offset vector is allocated even for expanded/strided views.
        for (std::size_t begin = 0; begin < count;) {
            auto low = offset(begin), high = low;
            auto end = begin + 1;
            while (end < count && end - begin < chunk_bytes / element) {
                const auto next = offset(end);
                const auto next_low = std::min(low, next), next_high = std::max(high, next);
                if (next_high - next_low > chunk_bytes - element) break;
                low = next_low; high = next_high; ++end;
            }
            copy_span(low, high - low + element);
            for (auto i = begin; i < end; ++i)
                check_digest(EVP_DigestUpdate(context, buffer.slab->data() + offset(i) - low, element));
            begin = end;
        }
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    check_digest(EVP_DigestFinal_ex(context, digest.data(), &length));
    if (length != 32) throw std::runtime_error("invalid stage SHA256 size");
    std::array<char, 65> hex{};
    constexpr char digits[] = "0123456789abcdef";
    for (std::size_t i = 0; i < length; ++i) {
        hex[i * 2] = digits[digest[i] >> 4]; hex[i * 2 + 1] = digits[digest[i] & 15];
    }
    if (scope.members_.empty()) {
        spdlog::info("[stage-fingerprint] job={} attempt={} stage={} op={} slot={} lane={} device={} dtype={} shape={} strides={} bytes={} sha256={}",
                     published->job_id(), published->attempt_id(), stage, published->op_tag(), slot,
                     scope.lane_.index(), tensor.device().str(), c10::toString(tensor.scalar_type()),
                     dimensions(sizes), dimensions(strides), count * element, hex.data());
    } else {
        spdlog::info("[stage-fingerprint] job={} attempt={} stage={} physical_stage={} cohort_width={} op={} slot={} lane={} device={} dtype={} shape={} strides={} bytes={} sha256={}",
                     published->job_id(), published->attempt_id(), stage, scope.stage_.id(),
                     scope.members_.size(), published->op_tag(), slot, scope.lane_.index(),
                     tensor.device().str(), c10::toString(tensor.scalar_type()), dimensions(sizes),
                     dimensions(strides), count * element, hex.data());
    }
}
}
