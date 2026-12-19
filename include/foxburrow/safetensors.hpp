#pragma once

#include "foxburrow/versioned_file_cache.hpp"
#include "foxburrow/host_storage_claim.hpp"

#include <torch/torch.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeindex>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class HostWeightSlab;

// A single tensor entry parsed from a safetensors file header.
// Points into the owning SafetensorsFile's RAM-resident data buffer.
struct TensorEntry {
    std::string dtype;             // raw safetensors string, e.g. "F16", "BF16"
    std::vector<int64_t> shape;
    const std::byte* data;         // start of tensor bytes (in resident buffer)
    std::size_t bytes;             // length in bytes
    std::size_t data_offset = 0;   // immutable offset within the file data section
};

// A safetensors file's data section, read IN FULL into host RAM this object
// owns. The file descriptor is opened, read, and closed inside open(); nothing
// is mmap'd and no handle outlives the constructor. Consumers stream from this
// buffer to the GPU; they never touch the file again.
//
// Thread-safety: const methods are safe to call concurrently after construction.
// Materialized tensors retain the source storage directly and may outlive the
// parsed header. Construction uses the open factories for source validation.
class SafetensorsFile {
public:
    static std::shared_ptr<SafetensorsFile> open(
        const std::filesystem::path& path,
        std::optional<FileVersion> expected_version = std::nullopt);
    [[nodiscard]] const std::shared_ptr<HostWeightSlab>& storage() const noexcept {
        return resident_owner_;
    }
    void for_each_host_alloc(const HostAllocationVisitor& visit) const;
    [[nodiscard]] std::size_t host_bytes() const noexcept;
    using StorageAllocator = std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>;
    void set_storage_allocator(StorageAllocator allocator);
    [[nodiscard]] StorageAllocator storage_allocator() const;
    std::shared_ptr<HostWeightSlab> storage_for(const void* pointer) const;
    // One exact converted layout for the selected tensor/dtype pairs. This
    // runs on CPU preparation; later materialize_ready calls return views.
    using TensorPreparations = std::vector<std::pair<std::string, c10::ScalarType>>;
    [[nodiscard]] std::size_t planned_conversion_bytes(const TensorPreparations& tensors) const;
    void prepare_tensors(const TensorPreparations& tensors, StorageAllocator allocator = {});
    [[nodiscard]] std::uint64_t conversion_generation() const noexcept {
        return conversion_generation_.load(std::memory_order_acquire);
    }
    // Parsed immutable helper data follows this versioned source's cache
    // lifetime. Concurrent CPU preparation shares one producer; GPU loaders
    // consume prepared results rather than parsing the same asset per copy.
    template<class T, class Producer>
    std::shared_ptr<const T> prepare_metadata(Producer&& producer) {
        std::lock_guard lock(auxiliary_mu_);
        const std::type_index type(typeid(T));
        if (const auto it = auxiliary_.find(type); it != auxiliary_.end())
            return std::static_pointer_cast<const T>(it->second);
        std::shared_ptr<const T> result = producer();
        if (!result) throw std::logic_error("source metadata producer returned no value");
        auxiliary_.emplace(type, result);
        return result;
    }
    // Parse the complete header, but read only tensors with these prefixes.
    // Unselected entries retain metadata and reject materialization. An empty
    // selection reads no tensor data; an empty prefix selects every tensor.
    // Runs after full header/range validation, before any tensor storage is
    // allocated or read. The byte count is the compact selected source layout.
    using BeforeRead = std::function<std::shared_ptr<HostStorageClaim>(
        const SafetensorsFile&, std::size_t)>;
    static std::shared_ptr<SafetensorsFile> open_selected(
        const std::filesystem::path& path, const std::vector<std::string>& prefixes,
        std::optional<FileVersion> expected_version, const BeforeRead& before_read);
    // HEADER ONLY: parse the index and metadata, read NO tensor data. For the
    // callers that only need sizes, keys, dtypes or __metadata__ -- sizing a
    // resident set, probing an architecture, choosing a checkpoint. open()
    // reads the whole data section into RAM; doing that to ask "how big is
    // this file" would be a multi-GiB read per question. Any materialize() on
    // a header-only object throws.
    static std::shared_ptr<SafetensorsFile> open_header(const std::filesystem::path& path);
    static std::shared_ptr<SafetensorsFile> open_header_selected(
        const std::filesystem::path& path, const std::vector<std::string>& prefixes,
        std::optional<FileVersion> expected_version);
    [[nodiscard]] std::size_t selected_storage_bytes(const std::vector<std::string>& prefixes) const;
    [[nodiscard]] std::size_t planned_storage_bytes() const noexcept {
        return planned_storage_bytes_;
    }
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    // All tensor keys in the file, in unspecified order.
    std::vector<std::string> keys() const;

    // Header-only sum of every tensor whose key starts with `prefix`.
    //
    // For a BLOCK-STREAMED component this is what a FULL materialisation would
    // cost, which is the number DeviceCopy::total_weight_bytes() exists to
    // report -- a streamed DiT's resident bytes are its working set, so nothing
    // else on the card can answer "could this ever be held outright".
    //
    // Reads the parsed header only: no tensor data is touched and nothing is
    // materialised. EXACT AT FILE DTYPE -- a model stored fp8 and run bf16 needs
    // more resident than this reports, so treat it as the file's own figure
    // rather than a per-card prediction.
    [[nodiscard]] std::size_t sum_bytes_with_prefix(std::string_view prefix) const;

    // Raw entry lookup (no torch::Tensor construction). nullopt if missing.
    std::optional<TensorEntry> get(std::string_view key) const;

    // Return a CPU view retaining the actual selected storage allocation.
    torch::Tensor materialize(std::string_view key);

    // Return a CPU tensor prepared in the requested dtype. Matching source
    // dtype returns a storage view; an unprepared conversion is an error.
    // Physical conversion only occurs in CPU prepare_tensors.
    const torch::Tensor& materialize_ready(std::string_view key, c10::ScalarType dtype);


    // NUMA node this file's host data (resident buffer + post-math `ready_`
    // tensors) was first-touched on, or -1 if unknown/single-node. Captured at
    // open() from whatever thread ran the load — which is NOT bound to a GPU's
    // node: cold loads run on a detached, unbound std::thread. So this records
    // where the pages actually landed, not where any policy put them.
    //
    // NO POLICY READS IT. It is propagated into Weights and into the baked bag,
    // and then consumed by nothing. The "the scheduler uses it to prefer routing
    // this model's work to same-node GPUs" claim that used to sit here describes
    // code that does not exist. Kept as an honest label; do not build policy on
    // it without adding a reader, and note it goes STALE the moment an
    // AllocSteer fires, because the steer runs after open() records this.
    int home_node() const { return home_node_; }
    // Was the data section page-locked at read time? When true, everything
    // materialize() hands back is already DMA-ready and a caller building a
    // host master can take the VIEW instead of copying -- which is the
    // difference between a peak host cost of one file and two.

    // Optional __metadata__ JSON object if present (key/value strings).
    const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }

    // Total bytes of the source file (header + data).
    std::size_t file_size() const { return map_size_; }
    std::size_t data_bytes_read() const { return data_bytes_read_; }

    // On-disk JSON index bytes, excluding its eight-byte length prefix.
    std::size_t header_bytes() const { return header_bytes_; }

    // Number of tensor entries (excludes __metadata__).
    std::size_t tensor_count() const { return index_.size(); }

    // The path the file was opened from. Used by callers that need a
    // stable identifier (e.g. cache keys keyed by source file).
    const std::filesystem::path& path() const { return source_path_; }
    const FileVersion& source_version() const { return source_version_; }

private:
    struct PendingConversion {
        std::string source, key;
        c10::ScalarType dtype;
        std::size_t bytes;
    };
    std::vector<PendingConversion> conversion_plan_locked_(
        const TensorPreparations& tensors, std::size_t& bytes) const;
    SafetensorsFile() = default;
    static std::shared_ptr<SafetensorsFile> open_impl(const std::filesystem::path& path,
                                                      bool read_data,
                                                      std::optional<FileVersion> expected_version,
                                                      const std::vector<std::string>* prefixes = nullptr,
                                                      const BeforeRead& before_read = {});
    bool header_only_ = false;

    std::size_t planned_storage_bytes_ = 0;
    std::size_t header_bytes_ = 0;
    std::size_t map_size_ = 0;          // whole-file size (header + data), for file_size()

    std::string debug_name_;
    std::filesystem::path source_path_;
    FileVersion source_version_{};

    // The storage owner survives the file if any materialized view still reads
    // it, retaining its allocation charge and checked-release responsibility.
    std::shared_ptr<HostWeightSlab> resident_owner_;
    std::size_t data_bytes_read_ = 0;

    // NUMA node the host data was first-touched on (see home_node()).
    int home_node_ = -1;

    // Memoized post-math (dtype-converted, contiguous) CPU tensors, keyed by
    // "<safetensors-key>@<scalar-type-int>". CPU preparation publishes converted
    // tensors; materialize_ready may add exact-dtype source views. Guarded by ready_mu_.
    mutable std::mutex ready_mu_;
    std::mutex conversion_mu_;
    std::atomic<std::uint64_t> conversion_generation_{0};
    std::unordered_map<std::string, torch::Tensor> ready_;
    std::vector<std::shared_ptr<HostWeightSlab>> ready_storage_;
    StorageAllocator storage_allocator_;
    std::mutex auxiliary_mu_;
    std::unordered_map<std::type_index, std::shared_ptr<const void>> auxiliary_;

    const std::byte* data_section_ = nullptr;
    std::unordered_map<std::string, TensorEntry> index_;
    std::unordered_map<std::string, std::string> metadata_;
};


// A CPU-preparation reader owns one verified descriptor only for the bounded
// read/conversion pass. Each caller supplies its already-funded reusable window.
class SafetensorsReadSession {
public:
    SafetensorsReadSession(std::filesystem::path path,
        std::shared_ptr<const SafetensorsFile> header);
    ~SafetensorsReadSession();
    SafetensorsReadSession(const SafetensorsReadSession&) = delete;
    SafetensorsReadSession& operator=(const SafetensorsReadSession&) = delete;
    void read_into(std::string_view key, const torch::Tensor& destination,
        const std::shared_ptr<HostWeightSlab>& window) const;
    void verify_complete() const;
    std::size_t bytes_read() const noexcept { return bytes_read_.load(std::memory_order_relaxed); }
private:
    std::filesystem::path path_;
    std::shared_ptr<const SafetensorsFile> header_;
    int fd_ = -1;
    mutable std::atomic<std::size_t> bytes_read_{0};
};


// ---------------------------------------------------------------------------
// THE FILE MASTER READER (plan 9.1, duplication row 6): host Weights made of a file's tensors, each retained in
// the file's own storage (nothing copied beyond a conversion the source prepared), the master always finalized
// (its bytes counted: two hand-written readers did not, and the host pool held their masters as empty).

class Weights;

// What a file tensor is to its master.
struct FileMasterRule {
    // The name it is held under, or nullopt to leave it out. Unset: every key under the prefix, by its own name.
    std::function<std::optional<std::string>(const std::string& key)> name{};
    // The dtype it is held as, from its key and its stored dtype (materialize_ready: the conversion must have been
    // prepared). Unset: the file's own form, packed formats kept (materialize).
    std::function<c10::ScalarType(const std::string& key, c10::ScalarType stored)> dtype{};
};

// A dtype rule: floating tensors as `dtype`, every other (integers, packed bytes) as stored.
std::function<c10::ScalarType(const std::string&, c10::ScalarType)> floating_as(c10::ScalarType dtype);
// FileMasterRule::dtype for every tensor held as `dtype` (exactly what a block streamer asks the file for).
std::function<c10::ScalarType(const std::string&, c10::ScalarType)> every_as(c10::ScalarType dtype);

// Every tensor of `file` under `prefix` (the master's prefix too), by `rule`.
Weights master_from_file(SafetensorsFile& file, std::string label, std::string_view prefix, c10::ScalarType dtype,
                         const FileMasterRule& rule = {});

// One tensor of `file` (`file_key`) into `weights` under `name`, as `dtype`. With `shape`, a missing tensor or one
// of another shape is a std::runtime_error naming it.
void take_file_tensor(Weights& weights, SafetensorsFile& file, const std::string& name, const std::string& file_key,
                      c10::ScalarType dtype, const std::optional<std::vector<int64_t>>& shape = std::nullopt);

// Every tensor `module` names (its parameters that have elements, and its buffers when `buffers`), each checked
// against the module's own shape and held as dtype_of(its name, the module's tensor). `more` adds what the
// module does not name (the text embedder's INT8 pairs) before the master is finalized.
Weights master_from_module(SafetensorsFile& file, const torch::nn::Module& module, std::string label,
                           c10::ScalarType dtype,
                           const std::function<c10::ScalarType(const std::string&, const torch::Tensor&)>& dtype_of,
                           bool buffers, const std::function<void(Weights&)>& more = {});

}  // namespace foxburrow
