#include "foxburrow/weights.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/numa.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/vmm_space.hpp"

#include "foxburrow/pinned_staging.hpp"
#include "foxburrow/size_class.hpp"
#include "foxburrow/resource_liveness.hpp"
#include "foxburrow/plan_access.hpp"
#include "foxburrow/plan_offsets.hpp"
#include "foxburrow/io_meter.hpp"   // pin/D2H phase accounting

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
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
    if (src_cpu.scalar_type() != dst.scalar_type() ||
        !shapes_equal(src_cpu.strides(), dst.strides()) ||
        !src_cpu.is_non_overlapping_and_dense() || !dst.is_non_overlapping_and_dense())
        throw std::logic_error("Weights::load_into requires prepared source layout for '" + key + "'");
    (void)target_dtype;

    // The ring snapshots the CPU source before returning and owns its DMA
    // lifetime. Model-source storage never needs CUDA page locking.
    PinnedStagingRing::instance().copy_h2d(
        dst.data_ptr(),
        src_cpu.data_ptr(),
        src_cpu.nbytes(),
        stream.stream(),
        dst.device().index());
    stats.bytes_copied += static_cast<std::size_t>(src_cpu.nbytes());
}

}  // namespace

namespace {
// `arrival`: the upload is a stage input arriving (transfer_prepared_tensor), not an allocation of the stage's program
// (transfer_planned_input): plan::StageInputScope around its destination.
torch::Tensor transfer(const torch::Tensor& source, torch::Device device, bool arrival) {
    if (!source.defined()) return {};
    if (source.device() == device) return source;
    if (source.device().is_cuda() && device.is_cpu()) {
        const bool dense = source.is_non_overlapping_and_dense();
        auto destination = dense
            ? torch::empty_strided(source.sizes(), source.strides(), source.options().device(device).pinned_memory(false))
            : torch::empty(source.sizes(), source.options().device(device).pinned_memory(false));
        if (!source.numel()) return destination;
        if (!dense)
            throw std::logic_error("device-to-host transfer requires dense source storage");
        const auto stream = at::cuda::getCurrentCUDAStream(source.device().index());
        PinnedStagingRing::instance().copy_d2h(destination.data_ptr(), source.const_data_ptr(),
            source.nbytes(), stream.stream(), source.device().index());
        return destination;
    }
    if (!source.device().is_cpu() || !device.is_cuda()) return source.to(device);
    const bool dense = source.is_non_overlapping_and_dense();
    const auto options = source.options().device(device).pinned_memory(false);
    std::optional<plan::StageInputScope> arriving;
    if (arrival) arriving.emplace();
    auto destination = dense
        ? torch::empty_strided(source.sizes(), source.strides(), options)
        : torch::empty(source.sizes(), options);
    arriving.reset();
    if (source.numel()) {
        const auto stream = at::cuda::getCurrentCUDAStream(device.index());
        auto& ring = PinnedStagingRing::instance();
        if (dense) {
            ring.copy_h2d(destination.data_ptr(), source.const_data_ptr(),
                source.nbytes(), stream.stream(), device.index());
        } else {
            // Native Preserve-format copies compact sliced/expanded sources.
            // Walk their contiguous suffixes directly into the ring instead of
            // creating an undeclared whole-input CPU materialization.
            int suffix = source.dim();
            int64_t run = 1;
            while (suffix > 0 && (source.size(suffix - 1) == 1 || source.stride(suffix - 1) == run)) {
                --suffix;
                run *= source.size(suffix);
            }
            const auto element = source.element_size();
            auto* output = static_cast<std::byte*>(destination.data_ptr());
            const auto* input = static_cast<const std::byte*>(source.const_data_ptr());
            for (int64_t start = 0; start < source.numel(); start += run) {
                auto index = start / run;
                int64_t offset = 0;
                for (int axis = suffix; axis-- > 0;) {
                    offset += (index % source.size(axis)) * source.stride(axis);
                    index /= source.size(axis);
                }
                ring.copy_h2d(output + start * element, input + offset * element,
                    run * element, stream.stream(), device.index());
            }
        }
    }
    return destination;
}
}  // namespace

torch::Tensor transfer_prepared_tensor(const torch::Tensor& source, torch::Device device) {
    return transfer(source, device, true);
}

torch::Tensor transfer_planned_input(const torch::Tensor& source, torch::Device device) {
    return transfer(source, device, false);
}

struct Weights::DigestCache {
    std::once_flag once;
    std::atomic<bool> read_started{false};
    ComponentPayloadHash payload;
};

Weights::Weights(std::string label,
                 std::string prefix,
                 c10::ScalarType dtype,
                 int home_node)
    : digest_cache_(std::make_shared<DigestCache>()),
      label_(std::move(label)),
      prefix_(std::move(prefix)),
      dtype_(dtype),
      home_node_(home_node)
{}

namespace {
constexpr std::size_t kSlabAlign = 256;
}

std::size_t HostWeightSlab::aligned_bytes(std::size_t bytes) {
    if (bytes > SIZE_MAX - (kSlabAlign - 1))
        throw std::overflow_error("host slab alignment overflow");
    return (bytes + kSlabAlign - 1) & ~(kSlabAlign - 1);
}

std::shared_ptr<HostWeightSlab> HostWeightSlab::make(
    std::size_t bytes, std::shared_ptr<HostStorageClaim> lifetime) noexcept try {
    if (bytes == 0) return {};
    bytes = aligned_bytes(bytes);
    auto slab = std::shared_ptr<HostWeightSlab>(new HostWeightSlab());
    slab->lifetime_ = std::move(lifetime);
    if (slab->lifetime_) slab->lifetime_->bind(slab.get());
    constexpr std::size_t numa_policy_threshold = std::size_t{64} << 20;
    if (bytes >= numa_policy_threshold) {
        const long page = ::sysconf(_SC_PAGESIZE);
        void* storage = nullptr;
        if (page <= 0 || ::posix_memalign(&storage, static_cast<std::size_t>(page), bytes) != 0)
            storage = nullptr;
        slab->p_ = static_cast<std::uint8_t*>(storage);
        // NO MADV_HUGEPAGE. The fleet's THP defrag mode is `madvise`, so every
        // fault in an madvised range compacts memory synchronously. On a box
        // running near its pool limit that compaction almost never succeeds:
        // sucrose 2026-09-23, 803k compaction stalls, 99.4% failed, memory
        // PSI full=51%, host memcpy at 120 MB/s and a 91 s LoRA bake. The
        // bake pre-faults its destination instead (HostWeightSlab::populate).
        // Pick the node BEFORE the first touch: the policy decides where the
        // faults land, and a master's pages never move afterwards.
        if (slab->p_) {
            int node = -1;
            if (numa::place_untouched_pages(slab->p_, bytes, &node)) {
                slab->numa_stabilized_.store(true, std::memory_order_release);
                static std::atomic<std::uint64_t> placed{0};
                const auto occurrence = placed.fetch_add(1, std::memory_order_relaxed);
                if (occurrence < 16 || (occurrence & 0xffU) == 0)
                    spdlog::info("host slab {} MiB preferred on NUMA node {} (occurrence {})",
                                 bytes >> 20, node, occurrence + 1);
            }
        }
    } else {
        slab->p_ = static_cast<std::uint8_t*>(std::aligned_alloc(kSlabAlign, bytes));
    }
    if (!slab->p_) return {};
    slab->cap_ = bytes;
    return slab;
} catch (...) {
    return {};
}

HostWeightSlab::~HostWeightSlab() {
    std::free(p_);
}

void HostWeightSlab::populate() noexcept {
    if (p_ && cap_) (void)::madvise(p_, cap_, MADV_POPULATE_WRITE);
}

void HostWeightSlab::stabilize_numa() noexcept {
    // Small transient slabs do not justify another VMA policy split. Model
    // masters are hundreds of MiB to tens of GiB and use dedicated page-aligned
    // jemalloc extents; refuse a non-page-aligned address rather than touching
    // an allocator metadata page that is not owned by this slab.
    constexpr std::size_t threshold = std::size_t{64} << 20;
    if (cap_ < threshold || numa_stabilized_.exchange(true, std::memory_order_acq_rel)) return;
    if (numa::stabilize_immutable_pages(p_, cap_)) {
        static std::atomic<std::uint64_t> successes{0};
        const auto occurrence = successes.fetch_add(1, std::memory_order_relaxed);
        if (occurrence < 16)
            spdlog::info("host slab NUMA stabilization applied to {} MiB (occurrence {})",
                         cap_ >> 20, occurrence + 1);
    } else {
        static std::atomic<std::uint64_t> failures{0};
        const auto occurrence = failures.fetch_add(1, std::memory_order_relaxed);
        if (occurrence < 8 || (occurrence & 0x3fU) == 0)
            spdlog::warn("host slab NUMA stabilization unavailable for {} MiB (occurrence {})",
                         cap_ >> 20, occurrence + 1);
    }
}

bool HostWeightSlab::contains(const void* pointer) const noexcept {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    const auto begin = reinterpret_cast<std::uintptr_t>(p_);
    return p_ && address >= begin && address - begin < cap_;
}

std::uint8_t* HostWeightSlab::take(std::size_t n) noexcept {
    if (!p_ || n == 0) return nullptr;
    // Lock-free bump: the SDXL loader places tensors from several threads.
    std::size_t cur = used_.load(std::memory_order_relaxed);
    for (;;) {
        if (cur > SIZE_MAX - (kSlabAlign - 1)) return nullptr;
        const std::size_t off = (cur + kSlabAlign - 1) & ~(kSlabAlign - 1);
        if (off > cap_ || n > cap_ - off) return nullptr;   // declaration exhausted
        if (used_.compare_exchange_weak(cur, off + n,
                                        std::memory_order_relaxed,
                                        std::memory_order_relaxed))
            return p_ + off;
    }
}

void Weights::retain_preparation(std::shared_ptr<HostStorageClaim> lifetime) {
    if (!slabs_.empty() || !params_.empty())
        throw std::logic_error("install host preparation ownership before allocation");
    preparation_lifetime_ = std::move(lifetime);
}

void Weights::retain_storage(std::shared_ptr<HostWeightSlab> storage) {
    if (!storage) return;
    if (std::find(slabs_.begin(), slabs_.end(), storage) == slabs_.end())
        slabs_.push_back(std::move(storage));
}

void Weights::retain_shared_storage(const Weights& source) {
    for (const auto& storage : source.slabs_) {
        if (!storage) continue;
        for (const auto& [key, value] : params_) {
            (void)key;
            if (value.defined() && storage->contains(value.const_data_ptr())) {
                retain_storage(storage);
                break;
            }
        }
    }
}

bool Weights::reserve_storage(std::size_t bytes) {
    if (bytes == 0) return true;
    slabs_.reserve(slabs_.size() + 1);
    const auto aligned = HostWeightSlab::aligned_bytes(bytes);
    auto lifetime = slabs_.empty() ? preparation_lifetime_ : nullptr;
    if (!lifetime && storage_allocator_) lifetime = storage_allocator_(aligned);
    if (!lifetime)
        throw std::logic_error("host component allocation has no funding: " + label_);
    auto slab = HostWeightSlab::make(aligned, std::move(lifetime));
    if (!slab) return false;
    slabs_.push_back(std::move(slab));
    return true;
}

void Weights::for_each_host_alloc(
    const HostAllocationVisitor& visit) const {
    std::unordered_set<const void*> seen;
    for (const auto& slab : slabs_)
        if (slab && seen.insert(slab.get()).second) visit(slab.get(), slab->capacity(), slab->accounting_owner());
    for (const auto& [key, tensor] : params_) {
        if (!tensor.defined() || !tensor.has_storage()) continue;
        const auto& storage = tensor.storage();
        const auto* pointer = storage.data();
        if (std::any_of(slabs_.begin(), slabs_.end(), [&](const auto& slab) {
                return slab && slab->contains(pointer);
            })) continue;
        const auto* identity = storage.unsafeGetStorageImpl();
        if (seen.insert(identity).second) visit(identity, storage.nbytes(), nullptr);
    }
}

Weights::DeviceMirror Weights::device_mirror(torch::Device device,
                                             std::optional<c10::ScalarType> cast,
                                             const HostAccount& account) const {
    if (!device.is_cuda()) throw std::invalid_argument("Weights::device_mirror needs a CUDA device");
    DeviceMirror mirror;
    torch::NoGradGuard no_grad;
    // Two shapes of bag. Slab-backed (checkpoint components): each slab is
    // uploaded in one copy and every tensor becomes a view at its byte
    // offset. Tensor-per-allocation (LoRA masters): the dense tensors of
    // the bag's dtype are PACKED into one host buffer first, uploaded once,
    // cast once on the card, and viewed -- never per tensor: ~2,000 tensors
    // per LoRA, and a per-tensor host cast spins up the OpenMP team each
    // time (68 s for a 10-LoRA stack on glucose, 2026-09-22 08:21).
    const bool convert = cast && at::isFloatingType(dtype_) && *cast != dtype_;
    const auto element = static_cast<std::int64_t>(c10::elementSize(dtype_));
    const auto make_views = [&](const torch::Tensor& raw, const torch::Tensor& converted,
                                const std::vector<std::pair<std::string, std::int64_t>>& placed) {
        for (const auto& [key, offset] : placed) {
            const auto& tensor = params_.at(key);
            if (converted.defined())
                mirror.tensors.emplace(key, converted.slice(0, offset / element, offset / element + tensor.numel())
                    .as_strided(tensor.sizes(), tensor.strides()));
            else
                mirror.tensors.emplace(key, raw.slice(0, offset, offset + tensor.numel() * element)
                    .view(tensor.scalar_type()).as_strided(tensor.sizes(), tensor.strides()));
        }
    };
    const auto upload = [&](const torch::Tensor& host_bytes) {
        auto raw = host_bytes.to(device);
        torch::Tensor converted;
        if (convert) {
            converted = raw.slice(0, 0, (raw.numel() / element) * element).view(dtype_).to(*cast);
            mirror.storage.push_back(converted);
            raw = torch::Tensor();   // the fp16 copy is not needed once cast
        } else mirror.storage.push_back(raw);
        return std::pair{raw, converted};
    };
    std::unordered_set<std::string> done;
    // Slabs.
    for (const auto& slab : slabs_) {
        if (!slab || !slab->used()) continue;
        std::vector<std::pair<std::string, std::int64_t>> placed;
        for (const auto& [key, tensor] : params_) {
            if (!tensor.defined() || done.count(key)) continue;
            const auto* pointer = static_cast<const std::uint8_t*>(tensor.data_ptr());
            if (!slab->contains(pointer)) continue;
            if (convert && tensor.scalar_type() != dtype_) continue;   // uploaded on its own below
            placed.emplace_back(key, static_cast<std::int64_t>(pointer - slab->data()));
            done.insert(key);
        }
        if (placed.empty()) continue;
        auto host = torch::from_blob(slab->data(), {static_cast<std::int64_t>(slab->used())},
                                     torch::TensorOptions().dtype(torch::kByte));
        const auto [raw, converted] = upload(host);
        make_views(raw, converted, placed);
    }
    // Loose tensors, packed ONE GROUP PER DTYPE: masters mix dtypes (a bf16
    // bag can carry fp32 tensors), and anything not packed falls to the
    // per-tensor path below -- ~1.5 s per LoRA against ~0.17 s packed.
    // Each group: one host buffer (charged via `account` while it lives),
    // one upload, one cast kernel on the card, then views.
    {
        std::map<c10::ScalarType, std::vector<std::pair<std::string, std::int64_t>>> groups;
        std::map<c10::ScalarType, std::int64_t> totals;
        for (const auto& [key, tensor] : params_) {
            if (!tensor.defined() || done.count(key) || !tensor.is_contiguous()) continue;
            auto& total = totals[tensor.scalar_type()];
            groups[tensor.scalar_type()].emplace_back(key, total);
            total += ((tensor.nbytes() + 255) / 256) * 256;
            done.insert(key);
        }
        for (const auto& [group_dtype, placed] : groups) {
            const auto total = totals.at(group_dtype);
            const auto group_element = static_cast<std::int64_t>(c10::elementSize(group_dtype));
            auto host = torch::empty({total}, torch::TensorOptions().dtype(torch::kByte));
            std::shared_ptr<HostStorageClaim> funded;
            if (account) funded = account(static_cast<std::size_t>(total), host.data_ptr());
            auto* base = static_cast<std::uint8_t*>(host.data_ptr());
            for (const auto& [key, offset] : placed) {
                const auto& tensor = params_.at(key);
                std::memcpy(base + offset, tensor.const_data_ptr(), tensor.nbytes());
            }
            auto raw = host.to(device);   // synchronous from pageable: host is free after this
            funded.reset();
            host = torch::Tensor();
            const bool group_cast = cast && at::isFloatingType(group_dtype) && *cast != group_dtype;
            torch::Tensor typed = raw.slice(0, 0, (raw.numel() / group_element) * group_element).view(group_dtype);
            if (group_cast) typed = typed.to(*cast);
            mirror.storage.push_back(typed);
            for (const auto& [key, offset] : placed) {
                const auto& tensor = params_.at(key);
                mirror.tensors.emplace(key, typed.slice(0, offset / group_element, offset / group_element + tensor.numel())
                    .as_strided(tensor.sizes(), tensor.strides()));
            }
        }
    }
    // Everything else, one at a time.
    for (const auto& [key, tensor] : params_) {
        if (!tensor.defined() || done.count(key)) continue;
        auto copy = convert && at::isFloatingType(tensor.scalar_type()) ? tensor.to(device, *cast) : tensor.to(device);
        mirror.storage.push_back(copy);
        mirror.tensors.emplace(key, std::move(copy));
    }
    return mirror;
}

std::optional<c10::ScalarType> Weights::device_mirror_dtype(const std::string& key,
                                                            std::optional<c10::ScalarType> cast) const {
    const auto found = params_.find(key);
    if (found == params_.end() || !found->second.defined()) return std::nullopt;
    const auto& tensor = found->second;
    const auto type = tensor.scalar_type();
    const bool convert = cast && at::isFloatingType(dtype_) && *cast != dtype_;
    const auto* pointer = static_cast<const std::uint8_t*>(tensor.data_ptr());
    for (const auto& slab : slabs_)
        if (slab && slab->used() && slab->contains(pointer)) {
            if (!convert) return type;               // raw slab view
            if (type == dtype_) return *cast;        // slab cast
            break;                                   // uploaded on its own below
        }
    if (tensor.is_contiguous())                      // packed dtype group
        return cast && at::isFloatingType(type) && *cast != type ? *cast : type;
    return convert && at::isFloatingType(type) ? *cast : type;   // one at a time
}

std::size_t Weights::device_mirror_bytes(std::optional<c10::ScalarType> cast) const {
    // Peak: the raw upload and, with a cast, the converted copy both exist
    // until the raw one is dropped; charge both.
    std::size_t total = 0;
    std::unordered_set<const void*> seen;
    const bool convert = cast && at::isFloatingType(dtype_) && *cast != dtype_;
    const auto charge = [&](std::size_t raw_bytes, bool casts) {
        total = checked_resource_add(total, aligned_device_tensor_bytes(raw_bytes));
        if (casts) total = checked_resource_add(total, aligned_device_tensor_bytes(
            (raw_bytes / c10::elementSize(dtype_)) * c10::elementSize(*cast)));
    };
    for (const auto& slab : slabs_)
        if (slab && slab->used() && seen.insert(slab.get()).second) charge(slab->used(), convert);
    // Loose tensors: one packed group per dtype, uploaded (raw) and, for a
    // floating group that differs from `cast`, converted -- both live at the
    // group's peak.
    std::map<c10::ScalarType, std::pair<std::size_t, std::size_t>> groups;   // bytes, elements
    for (const auto& [key, tensor] : params_) {
        if (!tensor.defined()) continue;
        const auto* pointer = tensor.data_ptr();
        if (std::any_of(slabs_.begin(), slabs_.end(), [&](const auto& slab) {
                return slab && slab->contains(pointer);
            })) continue;
        if (!tensor.is_contiguous()) {
            charge(tensor.nbytes(), convert && at::isFloatingType(tensor.scalar_type()));
            continue;
        }
        auto& group = groups[tensor.scalar_type()];
        group.first += ((tensor.nbytes() + 255) / 256) * 256;
        group.second += static_cast<std::size_t>(tensor.numel());
    }
    for (const auto& [group_dtype, group] : groups) {
        total = checked_resource_add(total, aligned_device_tensor_bytes(group.first));
        if (cast && at::isFloatingType(group_dtype) && *cast != group_dtype)
            total = checked_resource_add(total, aligned_device_tensor_bytes(group.first
                / c10::elementSize(group_dtype) * c10::elementSize(*cast)));
    }
    return total;
}

torch::Tensor Weights::stage_host(const torch::Tensor& cpu_tensor,
                                   std::optional<c10::ScalarType> requested_dtype) {
    if (!cpu_tensor.defined())
        throw std::invalid_argument("Weights::stage_host requires a defined tensor");
    const auto dtype = requested_dtype && at::isFloatingType(cpu_tensor.scalar_type())
        ? *requested_dtype : cpu_tensor.scalar_type();
    auto output = allocate_host(cpu_tensor.sizes(), dtype);
    output.copy_(cpu_tensor);
    return output;
}

torch::Tensor Weights::allocate_host(at::IntArrayRef shape, c10::ScalarType dtype) {
    const auto element_size = static_cast<std::size_t>(c10::elementSize(dtype));
    std::size_t numel = 1;
    for (const auto extent : shape) {
        if (extent < 0 || (extent && numel > SIZE_MAX / static_cast<std::size_t>(extent)))
            throw std::overflow_error("host weight shape overflow");
        numel *= static_cast<std::size_t>(extent);
    }
    if (numel > SIZE_MAX / element_size)
        throw std::overflow_error("host weight storage size overflow");
    const auto bytes = numel * element_size;
    std::uint8_t* destination = nullptr;
    std::shared_ptr<HostWeightSlab> keep;
    for (const auto& slab : slabs_) {
        if (slab && (destination = slab->take(bytes)) != nullptr) { keep = slab; break; }
    }
    if (bytes != 0 && !destination)
        throw std::runtime_error("host tensor exceeds its declared component storage: " + label_);
    const auto options = torch::TensorOptions().device(torch::kCPU).dtype(dtype);
    auto output = bytes != 0
        ? at::from_blob(destination, shape, [keep](void*) {}, options)
        : at::empty(shape, options);
    return output;
}

void Weights::insert_host(std::string stripped_key, const torch::Tensor& cpu_tensor) {
    insert(std::move(stripped_key), stage_host(cpu_tensor));
}

void Weights::insert(std::string stripped_key, torch::Tensor cpu_tensor) {
    if (!cpu_tensor.defined()) {
        throw std::invalid_argument(
            "Weights::insert(" + stripped_key + "): undefined tensor");
    }
    if (cpu_tensor.device().is_cuda()) {
        throw std::invalid_argument(
            "Weights::insert(" + stripped_key + "): tensor must be on CPU");
    }
    invalidate_digest();
    params_.emplace(std::move(stripped_key), std::move(cpu_tensor));
}

void Weights::rename_keys(
    const std::function<std::optional<std::string>(const std::string&)>& fn) {
    invalidate_digest();
    std::unordered_map<std::string, torch::Tensor> renamed;
    renamed.reserve(params_.size());
    for (auto& [key, tensor] : params_) {
        auto next = fn(key);
        std::string target = next ? std::move(*next) : key;
        if (!renamed.emplace(target, std::move(tensor)).second)
            throw std::runtime_error("Weights::rename_keys(" + label_ + "): '" + key +
                                     "' collides with another entry on '" + target + "'");
    }
    params_ = std::move(renamed);
}

void Weights::retype_if(const std::function<bool(const std::string&)>& pred,
                        c10::ScalarType to) {
    invalidate_digest();
    std::size_t n = 0, before = 0, after = 0;
    std::size_t refused = 0;
    // SIZE THE CONVERSIONS AND TAKE ONE MORE SLAB FOR THEM. The retyped
    // tensors cannot reuse the space their originals occupy (the slab is a
    // bump allocator and the originals are still live views at this point),
    // so the master takes one additional big pin rather than ~102 small ones.
    // Same predicate and same refusal rule as the loop below, or the sizing
    // would not match what is actually staged.
    {
        std::size_t want = 0;
        for (const auto& [k, t] : params_) {
            if (!t.defined() || t.scalar_type() == to || !pred(k)) continue;
            if (!at::isFloatingType(t.scalar_type())
                || t.scalar_type() == at::kFloat8_e4m3fn
                || t.scalar_type() == at::kFloat8_e5m2
                || t.scalar_type() == at::kFloat8_e4m3fnuz
                || t.scalar_type() == at::kFloat8_e5m2fnuz) continue;
            const auto elements = static_cast<std::size_t>(t.numel());
            const auto element_bytes = static_cast<std::size_t>(c10::elementSize(to));
            if (elements > SIZE_MAX / element_bytes)
                throw std::overflow_error("retyped host tensor size overflow");
            const auto bytes = HostWeightSlab::aligned_bytes(elements * element_bytes);
            if (want > SIZE_MAX - bytes) throw std::overflow_error("retyped host storage size overflow");
            want += bytes;
        }
        if (want > 0 && !reserve_storage(want))
            throw std::runtime_error("retyped host storage allocation failed: " + label_);
    }
    for (auto& [k, t] : params_) {
        if (!t.defined() || t.scalar_type() == to || !pred(k)) continue;
        // NEVER WIDEN A QUANTISED TENSOR. `.to(kFloat32)` on a packed NVFP4
        // weight (U8 nibble pairs), an int8 payload or an E4M3 blob is a
        // NUMERIC conversion, not a reinterpret: each byte becomes its own
        // integer value as a float, and the result has the same shape and the
        // same element count as the real thing.
        //
        // That is the dangerous part. Loaders dispatch on the dtype they
        // observe -- MinimaxH3DiTImpl::put_lin picks its NVFP4 / int8-ConvRot /
        // W4A8 / fp8 branch from `we->dtype` and the presence of sibling scale
        // keys -- so a widened weight reports "F32", every quantised branch
        // declines it, and it falls through to the plain dense path. No missing
        // tensor, no shape mismatch, no warning: just wrong numbers.
        //
        // Callers select keys by NAME (a substring, in H3's case), and names
        // outlive formats. This checkpoint family already mixes NVFP4, int8,
        // fp8 and bf16 per layer, so a future export quantising a layer whose
        // name a predicate happens to match is an ordinary revision, not a
        // contrived one. Refuse loudly instead of corrupting silently.
        if (!at::isFloatingType(t.scalar_type())
            || t.scalar_type() == at::kFloat8_e4m3fn
            || t.scalar_type() == at::kFloat8_e5m2
            || t.scalar_type() == at::kFloat8_e4m3fnuz
            || t.scalar_type() == at::kFloat8_e5m2fnuz) {
            if (refused++ == 0) {
                spdlog::warn("weights[{}]: retype_if REFUSED '{}' ({} -> {}): a "
                             "quantised tensor cannot be widened numerically. The "
                             "predicate is matching a key whose stored format has "
                             "changed — narrow it, or the loader will silently take "
                             "its dense path on packed bytes.",
                             label_, k, c10::toString(t.scalar_type()),
                             c10::toString(to));
            }
            continue;
        }
        before += static_cast<std::size_t>(t.nbytes());
        auto conv = stage_host(t, to);
        // PAGE-LOCK THE RESULT — through the MASTER'S SLAB, never a per-tensor
        // pin_memory(). This used to call pin_memory() on every converted
        // entry (~102 per H3 DiT master), i.e. one driver mapping each through
        // PyTorch's caching host allocator: the exact granularity defect the
        // rest of this file exists to remove, and it would trip the host
        // monitor's own tripwire. The extra slab is reserved once, above.
        // A converted entry that stayed pageable would trade a per-load
        // conversion for a per-load ring staging, so stage_host's pageable
        // fallback is still strictly better than converting on every load.
        after += static_cast<std::size_t>(conv.nbytes());
        t = std::move(conv);
        ++n;
    }
    finalize();
    if (n > 0 || refused > 0) {
        spdlog::info("weights[{}]: retyped {} tensor(s) to {} at capture "
                     "({:.1f} -> {:.1f} MiB){} — later loads skip the conversion",
                     label_, n, c10::toString(to),
                     before / (1024.0 * 1024.0), after / (1024.0 * 1024.0),
                     refused ? fmt::format(", {} REFUSED as quantised", refused)
                             : std::string{});
    }
}

void Weights::finalize() {
    invalidate_digest();
    std::size_t total = 0;
    for (const auto& [_, t] : params_) total += static_cast<std::size_t>(t.nbytes());
    bytes_ = total;
    for (const auto& slab : slabs_) if (slab) slab->stabilize_numa();
}

void Weights::invalidate_digest() {
    // Mutators run only before publication. A copied bag shares immutable
    // tensors and may share its digest until either copy is changed.
    ++revision_;
    if (!digest_cache_ || !digest_cache_.unique() ||
        digest_cache_->read_started.load(std::memory_order_relaxed))
        digest_cache_ = std::make_shared<DigestCache>();
}

ComponentPayloadHash Weights::content_payload() const {
    const auto cache = digest_cache_;
    if (!cache) throw std::logic_error("cannot hash moved-from weights");
    cache->read_started.store(true, std::memory_order_relaxed);
    std::call_once(cache->once, [&] {
        ContentDigest digest;
        digest.field("foxburrow-weights-v1");
        auto names = keys();
        std::sort(names.begin(), names.end());
        digest.integer(names.size());
        for (const auto& name : names) {
            const auto& tensor = params_.at(name);
            if (!tensor.defined() || !tensor.device().is_cpu())
                throw std::runtime_error("cannot hash non-CPU weights: " + name);
            digest.field(name);
            digest.integer(static_cast<std::uint64_t>(tensor.scalar_type()));
            digest.integer(static_cast<std::uint64_t>(tensor.dim()));
            for (const auto dimension : tensor.sizes())
                digest.integer(static_cast<std::uint64_t>(dimension));
            const auto contiguous = tensor.contiguous();
            const auto size = static_cast<std::size_t>(contiguous.nbytes());
            digest.integer(size);
            digest.bytes(contiguous.data_ptr(), size);
        }
        cache->payload = payload_from_hex(digest.finish().substr(32));
    });
    return cache->payload;
}

std::size_t Weights::bytes_as(c10::ScalarType target_dtype) const {
    std::size_t total = 0;
    for (const auto& [name, tensor] : params_) {
        (void)name;
        const auto count = static_cast<std::size_t>(tensor.numel());
        const auto size = tensor.is_floating_point()
            ? c10::elementSize(target_dtype) : tensor.element_size();
        if (count > (SIZE_MAX - total) / size)
            throw std::overflow_error("weight representation byte overflow");
        total += count * size;
    }
    return total;
}

const torch::Tensor* Weights::get(std::string_view stripped_key) const {
    auto it = params_.find(std::string(stripped_key));
    if (it == params_.end()) return nullptr;
    return &it->second;
}

std::size_t Weights::bytes_under(std::string_view key_prefix) const {
    std::size_t total = 0;
    for (const auto& [key, tensor] : params_)
        if (key.starts_with(key_prefix)) total = checked_resource_add(total, fb::weight_bytes(tensor));
    return total;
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

    // Keep uploads on the stage's tracked stream so partial-load unwinding
    // cannot release a destination before its pending writes have completed.
    std::optional<at::cuda::CUDAStream> copy_stream;
    if (device.is_cuda()) copy_stream = at::cuda::getCurrentCUDAStream(device.index());
    const auto load_one = [&](torch::Tensor& target, const torch::Tensor& source,
                              const std::string& name) {
        ++stats.direct_tensors;
        copy_one(target, source, target_dtype, name, stats);
    };

    for (const auto& kv : module.named_parameters(/*recurse=*/true)) {
        const std::string& name = kv.key();
        torch::Tensor t = kv.value();
        // A DELIBERATELY EMPTY parameter is not a missing one.
        //
        // allocate_storage_on already skips numel()==0, so nothing was allocated for it
        // and nothing can be copied into it. The case that matters is an fp8-shelled
        // Linear: quantize_to_fp8 / prepare_fp8_shell empty `weight` because the GEMM
        // reads weight_fp8 instead, and an SDXL UNet has 630 of them. Reporting those as
        // missing buried the one signal this list exists to give -- a weight that really
        // did fail to load -- under 630 lines of expected noise.
        if (t.defined() && t.numel() == 0) continue;
        const torch::Tensor* src = get(name);
        if (!src) {
            stats.missing.push_back(name);
            continue;
        }
        load_one(t, *src, name);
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
        load_one(t, *src, name);
        consumed.insert(name);
        ++stats.buffers_loaded;
    }

    if (copy_stream.has_value()) {
        if (const auto e = cudaStreamSynchronize(copy_stream->stream()); e != cudaSuccess)
            throw_cuda_error(e, "Weights::load_into: copy stream failed");
    }

    // Informational: tensors we hold that the module didn't ask for.
    for (const auto& [k, _] : params_) {
        if (consumed.find(k) == consumed.end()) stats.unused.push_back(k);
    }
    return stats;
}

struct WeightPreparation::State {
    std::string domain;
    std::string source_key;
    ComponentPayloadHash expected;
    std::promise<Result> promise;
    std::shared_future<Result> future = promise.get_future().share();
    struct Entry {
        std::weak_ptr<Weights> ready;
        ComponentPayloadHash payload;
        std::weak_ptr<State> producing;
    };
    struct Index { std::mutex mutex; std::unordered_map<std::string, Entry> entries; };
    static Index& index() { static Index value; return value; }
};

std::optional<WeightPreparation::Result> WeightPreparation::lookup(const std::string& domain,
    const std::string& source_identity, ComponentPayloadHash known_payload) {
    if (domain.empty() || source_identity.empty())
        throw std::invalid_argument("shared weight lookup requires an exact source identity");
    auto& index = State::index();
    std::lock_guard lock(index.mutex);
    const auto find = [&](const std::string& key) -> std::optional<Result> {
        const auto found = index.entries.find(key);
        if (found == index.entries.end()) return std::nullopt;
        auto weights = found->second.ready.lock();
        if (!weights) return std::nullopt;
        if (known_payload.valid() && found->second.payload != known_payload)
            throw std::runtime_error("resolved source and component payload disagree");
        return Result{std::move(weights), found->second.payload};
    };
    if (known_payload.valid())
        if (auto ready = find(domain + "/payload/" + known_payload.digest.hex())) return ready;
    return find(domain + "/source/" + source_identity);
}

WeightPreparation WeightPreparation::claim(std::string domain, std::string source_identity,
                                            ComponentPayloadHash known_payload) {
    if (domain.empty() || source_identity.empty())
        throw std::invalid_argument("shared weight preparation requires an exact source identity");
    const auto source_key = domain + "/source/" + source_identity;
    const auto content_key = known_payload.valid()
        ? domain + "/payload/" + known_payload.digest.hex() : std::string{};
    auto& index = State::index();
    std::lock_guard lock(index.mutex);
    auto find = [&](const std::string& key) -> std::shared_ptr<State> {
        const auto it = index.entries.find(key);
        if (it == index.entries.end()) return {};
        if (auto weights = it->second.ready.lock()) {
            if (known_payload.valid() && it->second.payload != known_payload)
                throw std::runtime_error("resolved source and component payload disagree");
            auto ready = std::make_shared<State>();
            ready->promise.set_value({std::move(weights), it->second.payload});
            return ready;
        }
        if (auto active = it->second.producing.lock()) return active;
        index.entries.erase(it);
        return {};
    };
    if (!content_key.empty())
        if (auto found = find(content_key)) return WeightPreparation(std::move(found), false);
    if (auto found = find(source_key)) return WeightPreparation(std::move(found), false);
    auto state = std::make_shared<State>();
    state->domain = std::move(domain);
    state->source_key = source_key;
    state->expected = known_payload;
    index.entries[source_key].producing = state;
    if (!content_key.empty()) index.entries[content_key].producing = state;
    return WeightPreparation(std::move(state), true);
}

WeightPreparation::~WeightPreparation() {
    if (!producer_ || !state_) return;
    try {
        auto& index = State::index();
        {
            std::lock_guard lock(index.mutex);
            auto erase_owned = [&](const std::string& key) {
                const auto it = index.entries.find(key);
                if (it != index.entries.end() && it->second.producing.lock() == state_)
                    index.entries.erase(it);
            };
            erase_owned(state_->source_key);
            if (state_->expected.valid())
                erase_owned(state_->domain + "/payload/" + state_->expected.digest.hex());
        }
        state_->promise.set_exception(std::make_exception_ptr(
            std::runtime_error("shared weight preparation failed before publication")));
    } catch (...) {
        try { state_->promise.set_exception(std::current_exception()); } catch (...) {}
    }
}

WeightPreparation::Result WeightPreparation::get() const {
    if (producer_) throw std::logic_error("weight producer must publish before waiting");
    return state_->future.get();
}

std::optional<WeightPreparation::Result> WeightPreparation::ready() const {
    if (producer_ || !state_ ||
        state_->future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return std::nullopt;
    return state_->future.get();
}

void WeightPreparation::publish(std::shared_ptr<Weights> weights, ComponentPayloadHash payload) {
    if (!producer_ || !state_ || !weights || !payload.valid())
        throw std::logic_error("invalid shared weight publication");
    if (state_->expected.valid() && state_->expected != payload)
        // (the prepared bytes are not the content the job resolved: its source changed under it. No path here, so
        // the registry is not told; the job's retry resolves the content again)
        throw JobFailure(ErrorReason::ModelFileChanged, "prepared weight payload differs from resolved content");
    auto& index = State::index();
    std::lock_guard lock(index.mutex);
    auto& canonical = index.entries[state_->domain + "/payload/" + payload.digest.hex()];
    // An uncached source can discover identical contents only after hashing.
    // Canonicalize at publication so surviving masters still share one slice.
    if (auto existing = canonical.ready.lock()) weights = std::move(existing);
    auto& source = index.entries[state_->source_key];
    canonical.ready = source.ready = weights;
    canonical.payload = source.payload = payload;
    canonical.producing.reset();
    source.producing.reset();
    state_->promise.set_value({std::move(weights), payload});
    producer_ = false;
}

}  // namespace foxburrow
