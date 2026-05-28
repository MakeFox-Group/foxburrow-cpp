#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// A single tensor entry parsed from a safetensors file header.
// Points into the mmap'd data region of the owning SafetensorsFile.
struct TensorEntry {
    std::string dtype;             // raw safetensors string, e.g. "F16", "BF16"
    std::vector<int64_t> shape;
    const std::byte* data;         // start of tensor bytes (in mmap region)
    std::size_t bytes;             // length in bytes
};

// Read-only view of a safetensors file backed by mmap.
//
// Thread-safety: const methods are safe to call concurrently after construction.
// The mmap region lives as long as the SafetensorsFile, so torch::Tensors
// materialized from it must not outlive the file. To enforce, materialize()
// returns a tensor whose deleter retains a shared_ptr<SafetensorsFile>.
//
// Must be constructed via SafetensorsFile::open() (factory) because shared_ptr
// lifetime management requires non-public construction.
class SafetensorsFile : public std::enable_shared_from_this<SafetensorsFile> {
public:
    static std::shared_ptr<SafetensorsFile> open(const std::filesystem::path& path);
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    // All tensor keys in the file, in unspecified order.
    std::vector<std::string> keys() const;

    // Raw entry lookup (no torch::Tensor construction). nullopt if missing.
    std::optional<TensorEntry> get(std::string_view key) const;

    // Materialize a CPU torch::Tensor referring to the mmap'd bytes
    // (zero-copy when dtype is natively supported by libtorch).
    // The returned tensor retains a shared_ptr to this file so the mmap stays alive.
    torch::Tensor materialize(std::string_view key);

    // Materialize a CPU tensor for `key` already converted to `dtype`,
    // contiguous and ready to upload — the "after the weird math" form. The
    // result is MEMOIZED on this file: the dtype conversion runs at most once
    // per (key, dtype), then every load is a same-dtype byte copy that can be
    // streamed straight to a GPU through the pinned staging ring. When the
    // file's stored dtype already matches, this returns a zero-copy view over
    // the resident buffer (no conversion, no extra RAM). Thread-safe.
    const torch::Tensor& materialize_ready(std::string_view key, c10::ScalarType dtype);

    // True when the data section lives in page-locked (pinned) host memory and
    // can be DMA'd to a GPU directly without staging (legacy pin_model_cache).
    bool is_pinned() const { return pinned_buffer_ != nullptr; }

    // Force all data-section bytes into RAM via one sequential read pass.
    // Default-open's MADV_WILLNEED is async (the kernel may or may not have
    // started prefetching by the time materialize_ready hits a tensor),
    // which makes the first cold materialise pay per-page faults serialised
    // on the loader thread — bad when the disk-loader gate is bounding
    // parallel cold loads. Calling prefetch_data() once under the gate
    // guarantees every byte is resident before the gate releases, so
    // subsequent materialise calls become pure CPU work (memcpy + dtype
    // convert) that can safely run in parallel with other loads. Cheap when
    // the data is already in pinned/resident_buffer mode (no-op).
    void prefetch_data();

    // NUMA node this file's host data (resident buffer + post-math `ready_`
    // tensors) was first-touched on, or -1 if unknown/single-node. Captured at
    // open() from the loading (GpuRunner) thread, which is bound to its GPU's
    // node — so this is the node the model is "homed" on. The scheduler uses it
    // to prefer routing this model's work to same-node GPUs.
    int home_node() const { return home_node_; }

    // Optional __metadata__ JSON object if present (key/value strings).
    const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }

    // Total bytes of the mmap'd file.
    std::size_t file_size() const { return map_size_; }

    // Number of tensor entries (excludes __metadata__).
    std::size_t tensor_count() const { return index_.size(); }

    // The path the file was opened from. Used by callers that need a
    // stable identifier (e.g. cache keys keyed by source file).
    const std::filesystem::path& path() const { return source_path_; }

private:
    SafetensorsFile() = default;

    int fd_ = -1;
    void* map_ = nullptr;
    std::size_t map_size_ = 0;
    bool host_registered_ = false;

    // When non-null, weights live in pinned host memory backed by a
    // PinnedSlotPool slot (preferred — zero hostAlloc cost on hot path)
    // or an ad-hoc cudaHostAlloc fallback. Tensors materialize() as
    // views into this buffer; H→D copies become fast DMA from page-locked
    // memory at full PCIe bandwidth.
    void* pinned_buffer_ = nullptr;
    std::size_t pinned_size_ = 0;
    const std::byte* pinned_data_section_ = nullptr;
    // Slot bookkeeping — release path needs the pool that owns the slot
    // and the slot's id. pinned_pool_ == nullptr ⟹ ad-hoc cudaHostAlloc
    // fallback (we own the buffer and must cudaFreeHost it ourselves).
    class PinnedSlotPool* pinned_pool_ = nullptr;
    int pinned_slot_id_ = -1;
    int pinned_numa_node_ = -1;
    // When non-empty, this file's primary is registered with
    // PinnedHostCache under this label. Destructor calls
    // PinnedHostCache::unregister_primary(label, this) to release
    // any cache-owned mirror copy on the other NUMA node.
    std::string mirror_label_;
    std::string debug_name_;
    std::filesystem::path source_path_;

    // Resident pageable cache of the data section (default, pin_model_cache
    // off). Filled once with a single pread() pass at open() so the bytes are
    // actually in RAM — parsed once, never re-read — without page-locking. NULL
    // when pinning is on (pinned_buffer_ holds the bytes instead) or on the
    // legacy mmap-only path. Freed in the destructor.
    void* resident_buffer_ = nullptr;
    std::size_t resident_size_ = 0;

    // NUMA node the host data was first-touched on (see home_node()).
    int home_node_ = -1;

    // Memoized post-math (dtype-converted, contiguous) CPU tensors, keyed by
    // "<safetensors-key>@<scalar-type-int>". Populated lazily by
    // materialize_ready(); each entry is the ready-to-upload form so repeat
    // loads skip the conversion. Guarded by ready_mu_.
    std::mutex ready_mu_;
    std::unordered_map<std::string, torch::Tensor> ready_;

    const std::byte* data_section_ = nullptr;
    std::unordered_map<std::string, TensorEntry> index_;
    std::unordered_map<std::string, std::string> metadata_;
};

// Toggle whether loaded model data sections are copied into page-locked pinned
// host buffers (legacy: max-bandwidth async DMA, but locks huge RAM and
// serializes every cudaMalloc on cudaHostAlloc's driver lock) or left in their
// mmap and copied H2D from pageable/ARC memory (default: no page-locking).
// Set once at startup from [caches] pin_model_cache. Default OFF.
void set_pin_model_cache(bool on);

}  // namespace foxburrow
