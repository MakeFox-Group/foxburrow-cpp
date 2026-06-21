#include "foxburrow/safetensors.hpp"

#include "foxburrow/dtype.hpp"
#include "foxburrow/numa.hpp"
#include "foxburrow/pinned_host_cache.hpp"
#include "foxburrow/pinned_slot_pool.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_runtime.h>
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
// (OS page-cache / ZFS-ARC backed, pageable) and every H→D copy runs from
// pageable memory — no per-model page-locking at all. When true, the whole
// data section is copied into a page-locked pinned buffer for max-bandwidth
// async DMA (legacy behavior), which locks up to [caches] checkpoint_gib of
// RAM, serializes process-wide on cudaHostAlloc's mm-lock, and (via the host
// cache) installs NUMA mirror copies — the cause of multi-minute burrow
// stalls and ARC starvation under load. Set from [caches] pin_model_cache.
static std::atomic<bool> g_pin_model_cache{false};
void set_pin_model_cache(bool on) {
    g_pin_model_cache.store(on, std::memory_order_relaxed);
}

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

    // Allocate a pinned host buffer for the *data section* of the file. mmap+
    // cudaHostRegister can fail on some kernels (we hit cudaErrorInvalidValue),
    // so instead we pay an explicit pin allocation + one big memcpy from mmap
    // up front. The result: every subsequent H→D copy is a true async DMA from
    // page-locked memory (~PCIe bandwidth) instead of a synchronous transfer
    // through libtorch's internal staging (~1-3 GB/s, the cause of the
    // multi-second-per-component load times).
    // Pinning is OPT-IN (off by default). When off, data_section_ keeps
    // pointing at the mmap (set above) and H2D runs from pageable/ARC memory —
    // no page-locking, no NUMA mirror. See g_pin_model_cache.
    if (g_pin_model_cache.load(std::memory_order_relaxed)) {
    auto t_alloc_start = std::chrono::steady_clock::now();
    bool pool_hit = false;
    if (auto* pool = pick_pinned_pool_for(data_section_bytes)) {
        auto slot = pool->acquire(data_section_bytes);
        if (slot.ptr && slot.id >= 0) {
            // Pool slot — bookkeep so destructor returns it.
            self->pinned_buffer_     = slot.ptr;
            self->pinned_size_       = slot.bytes;
            self->pinned_pool_       = pool;
            self->pinned_slot_id_    = slot.id;
            self->pinned_numa_node_  = slot.numa_node;
            pool_hit = true;
        } else if (slot.ptr) {
            // Ad-hoc fallback from inside the pool (request exceeded slot size,
            // or no slot free in time). We own the buffer.
            self->pinned_buffer_   = slot.ptr;
            self->pinned_size_     = slot.bytes;
            self->pinned_pool_     = nullptr;
            self->pinned_slot_id_  = -1;
        }
    } else {
        // No pool initialized (early startup / tests). Direct hostAlloc.
        if (auto err = cudaHostAlloc(&self->pinned_buffer_, data_section_bytes,
                                     cudaHostAllocPortable);
            err != cudaSuccess)
        {
            spdlog::warn("cudaHostAlloc({:.2f} GiB) failed: {}. Falling back to pageable transfers (slow).",
                         data_section_bytes / (1024.0 * 1024.0 * 1024.0),
                         cudaGetErrorString(err));
            self->pinned_buffer_ = nullptr;
        } else {
            self->pinned_size_ = data_section_bytes;
            self->pinned_pool_ = nullptr;
            self->pinned_slot_id_ = -1;
        }
    }
    if (self->pinned_buffer_) {
        const auto t_alloc_end = std::chrono::steady_clock::now();
        // Fill the pinned buffer by reading the data section straight from the
        // fd with pread(), instead of memcpy()ing from the mmap. The old
        // mmap→memcpy path moved the bytes through memory TWICE (disk → pageable
        // page-cache pages via fault, then a second user-space copy into the
        // pinned buffer) and serialized on per-page faults. pread() does the
        // disk→pinned copy in one in-kernel pass with proper sequential I/O.
        // read() caps a single call at ~2 GiB, so loop in ≤1 GiB chunks.
        auto* dst = static_cast<std::byte*>(self->pinned_buffer_);
        const off_t data_off = static_cast<off_t>(8 + header_len);
        constexpr std::size_t kChunk = std::size_t{1} << 30;  // 1 GiB
        std::size_t done = 0;
        const char* fill_method = "pread";
        while (done < data_section_bytes) {
            const std::size_t want = std::min(kChunk, data_section_bytes - done);
            const ssize_t got = ::pread(self->fd_, dst + done, want,
                                        data_off + static_cast<off_t>(done));
            if (got <= 0) {
                // Short read / error → fall back to faulting the rest in via
                // the mmap (the original path) so we never ship a partial buffer.
                spdlog::warn("safetensors[{}]: pread fill stalled at {}/{} bytes "
                             "(got={}, errno={}); falling back to mmap copy",
                             path.filename().string(), done, data_section_bytes,
                             got, errno);
                std::memcpy(dst + done, mmap_data_section + done,
                            data_section_bytes - done);
                fill_method = "pread+mmap-fallback";
                break;
            }
            done += static_cast<std::size_t>(got);
        }
        const auto t_copy_end = std::chrono::steady_clock::now();
        self->pinned_data_section_ = static_cast<const std::byte*>(self->pinned_buffer_);
        self->data_section_ = self->pinned_data_section_;

        auto ms = [](auto a, auto b) {
            return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
        };
        const auto alloc_ms = ms(t_alloc_start, t_alloc_end);
        const auto copy_ms  = ms(t_alloc_end,   t_copy_end);
        const double gib    = data_section_bytes / (1024.0 * 1024.0 * 1024.0);
        const double gbps   = copy_ms > 0
            ? (data_section_bytes / 1e9) / (copy_ms / 1000.0)
            : 0.0;
        spdlog::info("safetensors[{}] pinned-fill: {:.2f} GiB in {} ms ({:.2f} GB/s) "
                     "[{} open+fadvise={}ms mmap={}ms header={}ms slot-acquire={}ms ({})]",
                     path.filename().string(),
                     gib, copy_ms, gbps,
                     fill_method,
                     ms(t_start,        t_after_open),
                     ms(t_after_open,   t_after_mmap),
                     ms(t_after_mmap,   t_after_header),
                     alloc_ms,
                     pool_hit ? "pool" : "ad-hoc");
        // We're done streaming the file — release page-cache pages to RAM.
        // The pinned buffer is now the source of truth, the mmap is just for
        // tensor-pointer offsets and never read again after this point.
        ::posix_fadvise(self->fd_, 0, self->map_size_, POSIX_FADV_DONTNEED);

        // Bilateral pinning (EXPECTATIONS.md §5(5)): register this
        // primary with the host cache so that — either immediately
        // (high demand at load time) or reactively (demand crosses
        // threshold later via DemandUpdated) — a mirror copy is
        // installed on the other NUMA node. The cache owns the
        // mirror slot lifetime; the destructor below tells the cache
        // to release it.
        if (pool_hit && self->pinned_pool_ && self->pinned_numa_node_ >= 0) {
            self->mirror_label_ = path.stem().string();
            PinnedHostCache::instance().register_primary(
                self->mirror_label_,
                self->pinned_buffer_,
                data_section_bytes,
                self->pinned_numa_node_,
                self->pinned_pool_,
                /*source_id=*/self.get());
        }
    }
    }  // end if (g_pin_model_cache)
    else {
        // DEFAULT (unpinned): do NOT keep the raw safetensors file resident. The
        // model cache is the LOADED, post-math tensors (materialize_ready → our
        // malloc, evicted only by the FileCache LRU — never the kernel), not the
        // on-disk file. The mmap here is only a TRANSIENT read source used to
        // build those tensors; materialize_ready FADV_DONTNEEDs each range right
        // after consuming it, so the raw bytes never accumulate in RAM (no
        // raw+converted double-cache, and the discarded parts — e.g. the embedded
        // VAE when a standalone VAE override is configured — are never cached at
        // all). data_section_ already points at the mmap (set above). Hint the
        // kernel to read the data section ahead sequentially so the first
        // (cold) materialize streams from disk instead of seeking.
        ::madvise(self->map_, self->map_size_, MADV_WILLNEED);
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
    if (!mirror_label_.empty()) {
        PinnedHostCache::instance().unregister_primary(mirror_label_, this);
    }
    if (pinned_buffer_) {
        if (pinned_pool_) {
            spdlog::debug("safetensors[{}]: releasing slot {} ({:.2f} GiB) back to pool",
                          debug_name_, pinned_slot_id_,
                          pinned_size_ / (1024.0 * 1024.0 * 1024.0));
            pinned_pool_->release(PinnedSlotPool::Slot{
                pinned_buffer_, pinned_size_, pinned_slot_id_,
                pinned_numa_node_});
        } else {
            cudaFreeHost(pinned_buffer_);
        }
    }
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

std::vector<std::string> SafetensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(index_.size());
    for (const auto& [k, _] : index_) out.push_back(k);
    return out;
}

void SafetensorsFile::prefetch_data() {
    // When the data already lives in an owned buffer (pinned / resident
    // pageable copy filled by pread at open), the bytes are already in RAM
    // — nothing to do.
    if (pinned_buffer_ || resident_buffer_) return;
    if (!data_section_ || map_size_ <= 8) return;

    // Compute data section size. data_section_ points 8+header_len bytes
    // into the mmap, but we don't have header_len cached on `this` — derive
    // from the offset.
    const auto* base = static_cast<const std::byte*>(map_);
    const std::ptrdiff_t data_off = data_section_ - base;
    if (data_off < 0 || static_cast<std::size_t>(data_off) >= map_size_) return;
    const std::size_t data_bytes = map_size_ - static_cast<std::size_t>(data_off);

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
    const double gbps = ms > 0 ? (done / 1e9) / (ms / 1000.0) : 0.0;
    spdlog::info("safetensors[{}] prefetch_data: {:.2f} GiB in {} ms ({:.2f} GB/s) — bytes now in page cache",
                 source_path_.filename().string(),
                 done / (1024.0 * 1024.0 * 1024.0), ms, gbps);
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
