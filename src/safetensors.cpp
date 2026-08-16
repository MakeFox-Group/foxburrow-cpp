#include "foxburrow/safetensors.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/numa.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <chrono>
#include <spdlog/spdlog.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>

namespace foxburrow {

// When false (DEFAULT), a loaded model's data section is left in its mmap
// The data section stays in its mmap (OS page-cache / ZFS-ARC backed,
// pageable); every H2D copy runs from pageable memory through the
// PinnedStagingRing. No per-model page-locking at all.

namespace {

[[noreturn]] void throw_errno(const std::string& msg) {
    throw std::system_error(errno, std::generic_category(), msg);
}

}  // namespace

std::shared_ptr<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path) {
    auto self = std::shared_ptr<SafetensorsFile>(new SafetensorsFile());
    self->debug_name_ = path.filename().string();
    self->source_path_ = path;
    const auto t_start = std::chrono::steady_clock::now();

    self->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (self->fd_ < 0) throw_errno("open(" + path.string() + ")");

    struct stat st{};
    if (::fstat(self->fd_, &st) < 0) throw_errno("fstat");
    self->map_size_ = static_cast<std::size_t>(st.st_size);

    if (self->map_size_ < 8) {
        throw std::runtime_error("File too small to be a safetensors archive: " + path.string());
    }

    // Hint the kernel: we will read this file sequentially front-to-back and
    // then never again — readahead aggressively, evict pages after we drain
    // them so we don't blow out the page cache with a 7 GB file.
    ::posix_fadvise(self->fd_, 0, self->map_size_, POSIX_FADV_SEQUENTIAL);
    ::posix_fadvise(self->fd_, 0, self->map_size_, POSIX_FADV_WILLNEED);

    const auto t_after_open = std::chrono::steady_clock::now();

    self->map_ = ::mmap(nullptr, self->map_size_, PROT_READ, MAP_SHARED, self->fd_, 0);
    if (self->map_ == MAP_FAILED) {
        self->map_ = nullptr;
        throw_errno("mmap");
    }

    // Sequential — we're about to stream the whole file front-to-back into
    // a pinned buffer. MADV_SEQUENTIAL turns on aggressive readahead.
    ::madvise(self->map_, self->map_size_, MADV_SEQUENTIAL);
    const auto t_after_mmap = std::chrono::steady_clock::now();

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

    const auto t_after_header = std::chrono::steady_clock::now();
    {   // Phase breakdown for the open. These four timestamps had lost their log
        // line and sat unread (four -Wunused-but-set warnings that only surfaced
        // when this TU was next recompiled). Restored rather than deleted: which
        // phase dominates is the difference between a slow disk and a slow header
        // parse on a multi-GiB file, and that is exactly what gets asked when a
        // cold load is unexpectedly expensive.
        using ms = std::chrono::duration<double, std::milli>;
        spdlog::debug("safetensors[{}]: open={:.1f} ms mmap={:.1f} ms header={:.1f} ms "
                      "(total {:.1f} ms, {:.1f} MiB)",
                      self->debug_name_,
                      ms(t_after_open   - t_start).count(),
                      ms(t_after_mmap   - t_after_open).count(),
                      ms(t_after_header - t_after_mmap).count(),
                      ms(t_after_header - t_start).count(),
                      self->map_size_ / (1024.0 * 1024.0));
    }

    // The mmap is a TRANSIENT read source, not a cache. The model cache is the
    // LOADED, post-math tensors (materialize_ready -> our malloc, evicted only by
    // the FileCache LRU, never by the kernel) — not the on-disk file.
    // materialize_ready FADV_DONTNEEDs each range right after consuming it, so the
    // raw bytes never accumulate in RAM: no raw+converted double-cache, and the
    // discarded parts (e.g. the embedded VAE when a standalone override is
    // configured) are never cached at all. data_section_ already points at the
    // mmap (set above); hint sequential readahead so the first cold materialize
    // streams from disk instead of seeking.
    //
    // The page-locked alternative to this — pin_model_cache: cudaHostAlloc the
    // whole data section plus a bilateral NUMA mirror — has been REMOVED. It was
    // off by default and had been for a long time, so all of it was dead code. It
    // was also the wrong trade: a host memcpy runs at ~15 GB/s against a ~5.7 GB/s
    // PCIe ceiling, so copying from pageable cache into a small pinned staging
    // buffer is fully hidden by double-buffering. Pinning the whole cache bought
    // no throughput while locking tens of GB away from the page cache and ZFS ARC
    // that make the NEXT cold load fast. Pin the transfer WINDOW
    // (PinnedStagingRing), never the cache.
    ::madvise(self->map_, self->map_size_, MADV_WILLNEED);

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
        for (auto d : e.shape) {                       // audit: reject negative dims + guard overflow
            if (d < 0)
                throw std::runtime_error("safetensors: negative dim for " + key);
            const std::size_t ud = static_cast<std::size_t>(d);
            if (ud != 0 && elem_count > SIZE_MAX / ud)
                throw std::runtime_error("safetensors: shape product overflow for " + key);
            elem_count *= ud;
        }
        if (elem_size != 0 && elem_count != 0 && elem_count > SIZE_MAX / elem_size)
            throw std::runtime_error("safetensors: size product overflow for " + key);
        if (elem_size * elem_count != e.bytes) {
            throw std::runtime_error(
                "safetensors size mismatch for " + key + ": header says " +
                std::to_string(e.bytes) + " bytes, dtype+shape implies " +
                std::to_string(elem_size * elem_count));
        }

        self->index_.emplace(key, std::move(e));
    }

    // Label the home node: the resident buffer + post-math tensors were first-
    // touched by this (the loading) thread, which for diffusion checkpoints is
    // a GpuRunner bound to its GPU's NUMA node. The scheduler reads this to keep
    // the model's work on its home node. -1 on single-node / unknown.
    self->home_node_ = numa::current_node();

    return self;
}

SafetensorsFile::~SafetensorsFile() {
    if (resident_buffer_) {
        std::free(resident_buffer_);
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

bool SafetensorsFile::pin_host() {
    if (host_registered_) return true;
    if (!map_ || map_ == MAP_FAILED) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (auto e = cudaHostRegister(map_, map_size_, cudaHostRegisterDefault);
        e != cudaSuccess) {
        cudaGetLastError();   // clear the sticky error; the pageable path still works
        spdlog::warn("[safetensors] cudaHostRegister({} MiB) failed: {} — "
                     "uploads stay pageable", map_size_ / (1024 * 1024),
                     cudaGetErrorString(e));
        return false;
    }
    host_registered_ = true;
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[safetensors] page-locked {} MiB of {} in {:.0f} ms",
                 map_size_ / (1024 * 1024), source_path_.filename().string(), ms);
    return true;
}

std::vector<std::string> SafetensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(index_.size());
    for (const auto& [k, _] : index_) out.push_back(k);
    return out;
}

std::size_t SafetensorsFile::sum_bytes_with_prefix(std::string_view prefix) const {
    std::size_t n = 0;
    for (const auto& [k, e] : index_)
        if (k.size() >= prefix.size() && k.compare(0, prefix.size(), prefix) == 0)
            n += e.bytes;
    return n;
}

void SafetensorsFile::prefetch_data() {
    // When the data already lives in an owned buffer (pinned / resident
    // pageable copy filled by pread at open), the bytes are already in RAM
    // — nothing to do.
    if (resident_buffer_) return;
    if (!data_section_ || map_size_ <= 8) return;

    // Compute data section size. data_section_ points 8+header_len bytes
    // into the mmap, but we don't have header_len cached on `this` — derive
    // from the offset.
    const auto* base = static_cast<const std::byte*>(map_);
    const std::ptrdiff_t data_off = data_section_ - base;
    if (data_off < 0 || static_cast<std::size_t>(data_off) >= map_size_) return;
    const std::size_t data_bytes = map_size_ - static_cast<std::size_t>(data_off);

    // DISK vs PAGE-CACHE, told apart. The throughput this function used to
    // print divided the whole data section by wall time, so a file already
    // hot in RAM read as "6 GB/s" and a cold one from the same array as
    // "0.3 GB/s" -- one number, two unrelated things, and no way to answer
    // "is the storage the bottleneck" from the log. mincore() reports which
    // pages are resident BEFORE we touch them, so the read is split into
    // cold bytes (genuinely fetched from the device) and warm bytes (served
    // from cache), and the GB/s below is the COLD figure -- comparable
    // straight against a drive spec. Measured on maltose (7-wide RAIDZ2 of
    // 12 Gb SAS SSDs): 0.27-0.56 GB/s cold, a 6.5 GiB checkpoint in 12-25 s.
    //
    // A page's residency is a byte-in-a-vector after the syscall; the probe
    // costs ~one bit per 4 KiB page (1.6 MiB of vector for a 6.5 GiB file),
    // and it runs once per cold load. Failure of the probe (ENOMEM on a huge
    // mapping, EINVAL on an unaligned base) just leaves cold_bytes at 0 and
    // the report says so rather than inventing a split.
    std::size_t cold_bytes = 0;
    bool probed = false;
    {
        const long pg = ::sysconf(_SC_PAGESIZE);
        if (pg > 0) {
            const std::uintptr_t page = static_cast<std::uintptr_t>(pg);
            const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(data_section_) & ~(page - 1);
            const std::uintptr_t end   = reinterpret_cast<std::uintptr_t>(data_section_) + data_bytes;
            const std::size_t npages = (end - start + page - 1) / page;
            std::vector<unsigned char> vec(npages);
            if (::mincore(reinterpret_cast<void*>(start), end - start, vec.data()) == 0) {
                probed = true;
                std::size_t resident = 0;
                for (const unsigned char v : vec) resident += (v & 1u);
                const std::size_t resident_bytes = std::min(data_bytes, resident * page);
                cold_bytes = data_bytes - resident_bytes;
            }
        }
    }

    // pread the data section linearly into a small reusable bounce buffer.
    // This forces a sequential disk read at native bandwidth (the kernel
    // serves it from the pool's prefetcher) and populates the page cache,
    // so subsequent mmap reads during materialize_ready hit RAM. We discard
    // the bounce buffer — we don't need to OWN the bytes, just need the
    // kernel page cache hot. ~64 MiB chunks balance syscall overhead vs
    // stack footprint.
    const auto t0 = std::chrono::steady_clock::now();
    constexpr std::size_t kChunk = 64ULL * 1024 * 1024;
    std::vector<std::byte> bounce(kChunk);
    std::size_t done = 0;
    while (done < data_bytes) {
        const std::size_t want = std::min(kChunk, data_bytes - done);
        const ssize_t got = ::pread(fd_, bounce.data(), want,
                                    static_cast<off_t>(data_off + done));
        if (got <= 0) {
            spdlog::warn("safetensors[{}] prefetch_data: pread stalled at {}/{} (errno={})",
                         source_path_.filename().string(),
                         done, data_bytes, errno);
            break;
        }
        done += static_cast<std::size_t>(got);
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    const double secs = ms / 1000.0;
    // Wall throughput (whatever mix of disk and cache this call saw) and the
    // cold-only figure, which is the one that means "how fast is the storage".
    // A read that was >90% warm has no meaningful disk number; say so instead
    // of printing a cache-hit rate as if it were device bandwidth.
    const double wall_gbps = ms > 0 ? (done / 1e9) / secs : 0.0;
    const bool mostly_cold = probed && data_bytes > 0 && cold_bytes * 10 >= data_bytes * 9;
    const double disk_gbps = (probed && ms > 0 && cold_bytes > 0)
        ? (std::min(cold_bytes, done) / 1e9) / secs : 0.0;
    // PROCESS-WIDE running totals of the COLD reads only, so the log answers
    // "how much did this burrow pull off disk since boot, and at what rate"
    // without a script over every per-file line. Warm reads are excluded --
    // they say nothing about the storage.
    static std::atomic<std::uint64_t> g_cold_bytes{0};
    static std::atomic<std::uint64_t> g_cold_ms{0};
    static std::atomic<std::uint64_t> g_cold_files{0};
    if (mostly_cold) {
        g_cold_bytes.fetch_add(std::min(cold_bytes, done), std::memory_order_relaxed);
        g_cold_ms.fetch_add(static_cast<std::uint64_t>(ms), std::memory_order_relaxed);
        g_cold_files.fetch_add(1, std::memory_order_relaxed);
    }
    const auto agg_b  = g_cold_bytes.load(std::memory_order_relaxed);
    const auto agg_ms = g_cold_ms.load(std::memory_order_relaxed);
    const double agg_gbps = agg_ms > 0 ? (agg_b / 1e9) / (agg_ms / 1000.0) : 0.0;
    if (!probed) {
        spdlog::info("safetensors[{}] prefetch_data: {:.2f} GiB in {} ms ({:.2f} GB/s wall; "
                     "cold/warm split unavailable) — bytes now in page cache",
                     source_path_.filename().string(),
                     done / (1024.0 * 1024.0 * 1024.0), ms, wall_gbps);
    } else if (mostly_cold) {
        spdlog::info("safetensors[{}] prefetch_data: {:.2f} GiB COLD in {} ms — DISK {:.2f} GB/s "
                     "(process cold total {:.1f} GiB over {} file(s) @ {:.2f} GB/s) — bytes now in page cache",
                     source_path_.filename().string(),
                     done / (1024.0 * 1024.0 * 1024.0), ms, disk_gbps,
                     agg_b / (1024.0 * 1024.0 * 1024.0),
                     g_cold_files.load(std::memory_order_relaxed), agg_gbps);
    } else {
        spdlog::info("safetensors[{}] prefetch_data: {:.2f} GiB in {} ms ({:.2f} GB/s wall; "
                     "{:.1f}% warm from page cache, {:.2f} GiB cold{}) — bytes now in page cache",
                     source_path_.filename().string(),
                     done / (1024.0 * 1024.0 * 1024.0), ms, wall_gbps,
                     100.0 * (data_bytes - cold_bytes) / static_cast<double>(data_bytes),
                     cold_bytes / (1024.0 * 1024.0 * 1024.0),
                     cold_bytes > 0 ? fmt::format(" @ {:.2f} GB/s disk", disk_gbps) : std::string{});
    }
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

const torch::Tensor& SafetensorsFile::materialize_ready(std::string_view key,
                                                        c10::ScalarType dtype) {
    auto it = index_.find(std::string(key));
    if (it == index_.end()) {
        throw std::out_of_range("safetensors key not found: " + std::string(key));
    }
    const TensorEntry& e = it->second;
    const std::string cache_key =
        std::string(key) + "@" + std::to_string(static_cast<int>(dtype));

    {
        std::lock_guard<std::mutex> lk(ready_mu_);
        auto cit = ready_.find(cache_key);
        if (cit != ready_.end()) return cit->second;
    }

    // Build the ready (post-math) tensor WITHOUT retaining `self`: the result
    // lives inside `ready_` (a member of this file), so it must not hold a
    // shared_ptr back to the file or the file could never be destroyed. The
    // backing bytes (resident/pinned buffer) outlive every ready_ entry, so a
    // no-op-deleter view is safe as the conversion source; .to()/.clone() then
    // produce a self-owned tensor that no longer references those bytes.
    auto src_opts = torch::TensorOptions()
        .dtype(safetensors_dtype_to_torch(e.dtype))
        .device(torch::kCPU);
    torch::Tensor raw = torch::from_blob(
        const_cast<std::byte*>(e.data), c10::IntArrayRef(e.shape),
        /*deleter=*/[](void*) {}, src_opts);
    torch::Tensor ready = (raw.scalar_type() == dtype)
        ? raw.clone()
        : raw.to(dtype).contiguous();

    // Let the kernel keep the raw file bytes in the page cache. We used to
    // POSIX_FADV_DONTNEED them here to avoid double-caching (the parsed
    // tensors live in `ready_`, so the raw bytes "shouldn't" be needed
    // again). In practice the double-cache assumption broke whenever the
    // FileCache LRU evicted this SafetensorsFile — `ready_` died with it,
    // the next request rebuilt a fresh SafetensorsFile, and every one of
    // the model's ~1680 tensors faulted into an UNCACHED page from disk.
    // Concurrent loads on multiple GPUs then serialised on that disk IO and
    // a 2-second H2D blew up into 70-90 seconds (observed in the prod
    // /tmp/slow.log: `loaded UNet (...) in 83203 ms` with 4 other GPUs
    // contending for the same disk). Host RAM (300+ GB on the prod box)
    // dwarfs the ~5 GB-per-model double-cache; the kernel's page-cache LRU
    // already handles ageing under real memory pressure. Leaving the
    // FADV_DONTNEED out is unambiguously the right call.

    std::lock_guard<std::mutex> lk(ready_mu_);
    // emplace is a no-op if another thread populated it first; references into
    // an unordered_map stay valid across rehash, so returning one is safe.
    auto [iter, _] = ready_.emplace(cache_key, std::move(ready));
    return iter->second;
}

}  // namespace foxburrow
