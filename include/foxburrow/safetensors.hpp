#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <filesystem>
#include <memory>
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

    // Optional __metadata__ JSON object if present (key/value strings).
    const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }

    // Total bytes of the mmap'd file.
    std::size_t file_size() const { return map_size_; }

    // Number of tensor entries (excludes __metadata__).
    std::size_t tensor_count() const { return index_.size(); }

    // The path the file was opened from. Used by callers that need a stable
    // identifier (e.g. building per-file TRT plan cache keys).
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

    const std::byte* data_section_ = nullptr;
    std::unordered_map<std::string, TensorEntry> index_;
    std::unordered_map<std::string, std::string> metadata_;
};

}  // namespace foxburrow
