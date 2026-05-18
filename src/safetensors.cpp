#include "foxburrow/safetensors.hpp"

#include "foxburrow/dtype.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>

namespace foxburrow {

namespace {

[[noreturn]] void throw_errno(const std::string& msg) {
    throw std::system_error(errno, std::generic_category(), msg);
}

}  // namespace

std::shared_ptr<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path) {
    auto self = std::shared_ptr<SafetensorsFile>(new SafetensorsFile());

    self->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (self->fd_ < 0) throw_errno("open(" + path.string() + ")");

    struct stat st{};
    if (::fstat(self->fd_, &st) < 0) throw_errno("fstat");
    self->map_size_ = static_cast<std::size_t>(st.st_size);

    if (self->map_size_ < 8) {
        throw std::runtime_error("File too small to be a safetensors archive: " + path.string());
    }

    self->map_ = ::mmap(nullptr, self->map_size_, PROT_READ, MAP_SHARED, self->fd_, 0);
    if (self->map_ == MAP_FAILED) {
        self->map_ = nullptr;
        throw_errno("mmap");
    }

    // Advise sequential-then-random: header is read once, tensors accessed at random.
    ::madvise(self->map_, self->map_size_, MADV_RANDOM);

    const auto* bytes = static_cast<const std::byte*>(self->map_);

    // Header length: 8 bytes little-endian u64.
    std::uint64_t header_len = 0;
    std::memcpy(&header_len, bytes, sizeof(header_len));
    if (header_len > self->map_size_ - 8) {
        throw std::runtime_error("safetensors header length exceeds file size");
    }

    // Parse JSON header.
    const char* header_begin = reinterpret_cast<const char*>(bytes + 8);
    nlohmann::json header;
    try {
        header = nlohmann::json::parse(header_begin, header_begin + header_len);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::runtime_error(std::string("safetensors header JSON parse error: ") + e.what());
    }

    const std::byte* mmap_data_section = bytes + 8 + header_len;
    const std::size_t data_section_bytes = self->map_size_ - 8 - header_len;
    // Initially point at mmap; we'll redirect to the pinned buffer after the copy.
    self->data_section_ = mmap_data_section;

    // Allocate a pinned host buffer for the *data section* of the file. mmap+
    // cudaHostRegister can fail on some kernels (we hit cudaErrorInvalidValue),
    // so instead we pay an explicit pin allocation + one big memcpy from mmap
    // up front. The result: every subsequent H→D copy is a true async DMA from
    // page-locked memory (~PCIe bandwidth) instead of a synchronous transfer
    // through libtorch's internal staging (~1-3 GB/s, the cause of the
    // multi-second-per-component load times).
    if (auto err = cudaHostAlloc(&self->pinned_buffer_, data_section_bytes, cudaHostAllocPortable);
        err != cudaSuccess)
    {
        spdlog::warn("cudaHostAlloc({:.2f} GiB) failed: {}. Falling back to pageable transfers (slow).",
                     data_section_bytes / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(err));
        self->pinned_buffer_ = nullptr;
    } else {
        std::memcpy(self->pinned_buffer_, mmap_data_section, data_section_bytes);
        self->pinned_size_ = data_section_bytes;
        self->pinned_data_section_ = static_cast<const std::byte*>(self->pinned_buffer_);
        self->data_section_ = self->pinned_data_section_;
        spdlog::info("safetensors data pinned: {:.2f} GiB (host page-locked)",
                     data_section_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    self->index_.reserve(header.size());
    for (auto it = header.begin(); it != header.end(); ++it) {
        const std::string& key = it.key();

        if (key == "__metadata__") {
            if (it.value().is_object()) {
                for (auto m = it.value().begin(); m != it.value().end(); ++m) {
                    if (m.value().is_string()) {
                        self->metadata_.emplace(m.key(), m.value().get<std::string>());
                    }
                }
            }
            continue;
        }

        const auto& v = it.value();
        if (!v.contains("dtype") || !v.contains("shape") || !v.contains("data_offsets")) {
            throw std::runtime_error("safetensors entry missing required fields: " + key);
        }

        TensorEntry e;
        e.dtype = v.at("dtype").get<std::string>();

        const auto& shape_json = v.at("shape");
        e.shape.reserve(shape_json.size());
        for (const auto& s : shape_json) {
            e.shape.push_back(s.get<int64_t>());
        }

        const auto& offs = v.at("data_offsets");
        if (!offs.is_array() || offs.size() != 2) {
            throw std::runtime_error("safetensors data_offsets malformed for: " + key);
        }
        const auto start = offs[0].get<std::uint64_t>();
        const auto end = offs[1].get<std::uint64_t>();
        if (end < start || end > data_section_bytes) {
            throw std::runtime_error("safetensors data_offsets out of range for: " + key);
        }

        e.data = self->data_section_ + start;
        e.bytes = static_cast<std::size_t>(end - start);

        // Cross-check: expected size from dtype × shape == declared range.
        const std::size_t elem_size = safetensors_dtype_size(e.dtype);
        std::size_t elem_count = 1;
        for (auto d : e.shape) elem_count *= static_cast<std::size_t>(d);
        if (elem_size * elem_count != e.bytes) {
            throw std::runtime_error(
                "safetensors size mismatch for " + key + ": header says " +
                std::to_string(e.bytes) + " bytes, dtype+shape implies " +
                std::to_string(elem_size * elem_count));
        }

        self->index_.emplace(key, std::move(e));
    }

    return self;
}

SafetensorsFile::~SafetensorsFile() {
    if (pinned_buffer_) {
        cudaFreeHost(pinned_buffer_);
    }
    if (map_ && map_ != MAP_FAILED) {
        if (host_registered_) {
            cudaHostUnregister(map_);
        }
        ::munmap(map_, map_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

std::vector<std::string> SafetensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(index_.size());
    for (const auto& [k, _] : index_) out.push_back(k);
    return out;
}

std::optional<TensorEntry> SafetensorsFile::get(std::string_view key) const {
    auto it = index_.find(std::string(key));
    if (it == index_.end()) return std::nullopt;
    return it->second;
}

torch::Tensor SafetensorsFile::materialize(std::string_view key) {
    auto it = index_.find(std::string(key));
    if (it == index_.end()) {
        throw std::out_of_range("safetensors key not found: " + std::string(key));
    }
    const TensorEntry& e = it->second;

    auto options = torch::TensorOptions()
        .dtype(safetensors_dtype_to_torch(e.dtype))
        .device(torch::kCPU);

    // Keep this file alive as long as any materialized tensor references it.
    auto self = shared_from_this();
    return torch::from_blob(
        const_cast<std::byte*>(e.data),
        c10::IntArrayRef(e.shape),
        /*deleter=*/[self](void*) { (void)self; },
        options
    );
}

}  // namespace foxburrow
