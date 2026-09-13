#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_metadata.hpp"
#include "foxburrow/io_meter.hpp"   // disk-read phase accounting
#include "foxburrow/runtime_tuning.hpp"   // [defaults] cold-read threads/granularity

#include "foxburrow/dtype.hpp"
#include "foxburrow/model_cache.hpp"   // emergency_release when RAM is gone
#include "foxburrow/numa.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <chrono>
#include <spdlog/spdlog.h>

#include <atomic>
#include <algorithm>
#include <exception>
#include <vector>
#include <thread>
#include <mutex>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>

namespace foxburrow {

// A SafetensorsFile is a RAM-resident copy of a file's data section, not a
// view of the file. open() reads everything into a buffer this object owns and
// closes the descriptor before returning; no fd and no mmap survive it. H2D
// copies run out of that buffer through the PinnedStagingRing (or, after
// pin_host(), straight from it).

namespace {

[[noreturn]] void throw_errno(const std::string& msg) {
    throw std::system_error(errno, std::generic_category(), msg);
}

}  // namespace

std::shared_ptr<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path,
                                                    std::optional<FileVersion> expected_version) {
    return open_impl(path, /*read_data=*/true, expected_version);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_selected(
    const std::filesystem::path& path, const std::vector<std::string>& prefixes,
    std::optional<FileVersion> expected_version, const BeforeRead& before_read) {
    return open_impl(path, true, expected_version, &prefixes, before_read);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_header(const std::filesystem::path& path) {
    return open_impl(path, /*read_data=*/false, std::nullopt);
}

std::shared_ptr<SafetensorsFile> SafetensorsFile::open_impl(const std::filesystem::path& path,
                                                            bool read_data,
                                                            std::optional<FileVersion> expected_version,
                                                            const std::vector<std::string>* prefixes,
                                                            const BeforeRead& before_read) {
    auto self = std::shared_ptr<SafetensorsFile>(new SafetensorsFile());
    self->header_only_ = !read_data;
    self->debug_name_ = path.filename().string();
    self->source_path_ = path;
    const auto t_start = std::chrono::steady_clock::now();

    // OPEN ONLY WHILE READING. The descriptor's entire life is the read below:
    // it is opened here, the bytes are copied into memory WE own, and it is
    // closed before this function returns. No descriptor and no mapping outlive
    // open(), so a retained SafetensorsFile costs zero file handles no matter
    // how many of them the daemon keeps (prod 2026-08-16: 50 retained handles to
    // one VAE, 35 to a single LoRA, 1022/1024 used, every job failing "Too many
    // open files").
    //
    // WE DO NOT RELY ON THE PAGE CACHE. The previous design mmap'd the file and
    // let the kernel serve tensor reads as faults, which made every consumer's
    // correctness and speed depend on cache residency we neither own nor
    // control. The data section is now copied into our own buffer IN FULL before
    // anything reads a tensor out of it. Streaming means streaming TO THE GPU,
    // out of that buffer -- never a stream that faults back into host RAM behind
    // our back.
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw_errno("open(" + path.string() + ")");
    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } fd_closer{fd};

    const auto version = FileVersion::read_descriptor(fd);
    if (!version || (expected_version && version != expected_version))
        throw std::runtime_error("safetensors source differs from resolved content: " + path.string());
    self->source_version_ = *version;
    self->map_size_ = static_cast<std::size_t>(version->size);

    if (self->map_size_ < 8) {
        throw std::runtime_error("File too small to be a safetensors archive: " + path.string());
    }

    // One sequential front-to-back pass. No WILLNEED: we are not asking the
    // kernel to cache anything for us, we are reading the bytes ourselves.
    ::posix_fadvise(fd, 0, static_cast<off_t>(self->map_size_), POSIX_FADV_SEQUENTIAL);

    const auto t_after_open = std::chrono::steady_clock::now();

    // pread until the requested range is fully in `dst`. A short read is normal
    // on large requests and is NOT an error; treating one as complete is how a
    // silently truncated tensor reaches a forward pass.
    // Both knobs are INI-backed: [defaults] safetensors_read_chunk_mib and
    // safetensors_read_threads, carried here through runtime_tuning() because
    // this module cannot reach the config object. threads = 1 restores the
    // old single-reader behaviour, so the change is revertible without a
    // rebuild. Chunk is floored at 1 MiB and threads clamped to [1, 64] so a
    // typo in the INI cannot produce a pathological read pattern.
    // Clamped at BOTH ends so the comment above is actually true: an absurd
    // chunk would collapse nchunks to 1 and silently disable the parallelism
    // the operator was trying to tune.
    const std::size_t kReadChunk =
        static_cast<std::size_t>(std::clamp(runtime_tuning().safetensors_read_chunk_mib, 1, 256))
        << 20;
    const unsigned kReadThreads =
        static_cast<unsigned>(std::clamp(runtime_tuning().safetensors_read_threads, 1, 64));
    // Below this, thread setup costs more than it saves (the 8-byte header
    // length and the JSON header both come through here).
    const std::size_t kParallelMin = kReadChunk * 2;

    // ONE CHUNK PER RECORD, N READERS.
    //
    // A single reader cannot keep the device queue deep: it issues one
    // request, waits, copies, issues the next — so the drive idles through
    // every copy and we idle through every seek. Neither a bigger pread nor a
    // readahead hint fixes that, because both still leave ONE request in
    // flight from this process's point of view. N threads reading disjoint
    // chunks keep N requests outstanding, which is what actually saturates
    // the device.
    //
    // CHUNK SIZE IS THE MINOR VARIABLE — do not tune it expecting much. An
    // earlier version of this comment claimed 16 MiB "is the ZFS recordsize on
    // the model datasets", which is false: every model dataset in the fleet is
    // recordsize=1M (glucose rpool/makefox/models, sucrose the same, maltose's
    // models live on rpool/home, and lactose is ext4). Measured on glucose
    // against a 6.85 GiB checkpoint, 8 threads at 16 MiB and at 1 MiB were
    // 1.47 s and 1.66 s, while ONE thread at 16 MiB was 6.79 s — the depth is
    // what matters, not the request size.
    //
    // This does NOT replace the POSIX_FADV_SEQUENTIAL hint at open, which sets
    // the readahead policy; the parallelism drives the depth.
    //
    // CACHING DIFFERS PER HOST, so the real-world win does too: glucose sets
    // primarycache=metadata (data never enters ARC, so every read is a device
    // read and the 4.6x above is the honest figure), while maltose and sucrose
    // are primarycache=all and lactose is ext4 — there a warm file may come
    // from cache and this path is not on the critical route at all.
    //
    // pread is positional and carries no shared file offset, so concurrent
    // readers on one fd need no locking. Work is claimed from an atomic
    // counter rather than pre-partitioned, so a slow chunk cannot leave one
    // thread finishing alone. Every piece of state here is local to the call,
    // so N files loading at once is safe by construction.
    //
    // WHAT A PERMIT NOW MEANS — read this before "fixing" the arithmetic.
    // Concurrent file opens are bounded by [caches] max_parallel_loads, whose
    // own header warns that past 3-4 concurrent streams "ARC churn and
    // queue-depth interactions degrade per-load latency sharply and starve
    // other workloads on the same pool (mariadb, logs, scheduler IO)". That
    // limit counts LOADERS, and a loader used to be one stream. It is now
    // `safetensors_read_threads` streams, so the real figure is
    // max_parallel_loads x threads: 4 x 8 = 32 on maltose, 2 x 8 = 16 on
    // glucose and sucrose.
    //
    // That multiplication was raised with the owner on 2026-09-06 and
    // ACCEPTED for maltose ("32 streams will be fine on this machine",
    // hardware being redesigned around it). It is deliberate, not an
    // oversight. If a pool ever cannot sustain it the lever is
    // safetensors_read_threads (or max_parallel_loads), and the structural
    // answer would be one process-wide semaphore over total reader threads so
    // the two knobs stop multiplying — deliberately NOT built, because it
    // would trade a fast single cold load for a bound nobody needs yet.
    const auto read_exact = [&](void* dst, std::size_t n, off_t off) {
        // DISK phase (io_meter): this is the only place a safetensors data
        // section is actually read, so it is the honest measure of what the
        // filesystem costs a cold load — the thing that makes a slow-disk box
        // depend on its host pool.
        IoScope _io(IoPhase::Disk, static_cast<std::uint64_t>(n));
        const auto t_read0 = std::chrono::steady_clock::now();
        unsigned used_threads = 1;
        auto* base = static_cast<std::byte*>(dst);

        // One chunk at a time, claimed by whichever thread is free. Returns
        // the first error seen; a short read is normal and simply loops.
        const std::size_t nchunks = (n + kReadChunk - 1) / kReadChunk;
        std::atomic<std::size_t> next{0};
        std::mutex               err_mu;
        std::exception_ptr       first_err;

        const auto worker = [&]() {
            for (;;) {
                const std::size_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= nchunks) return;
                {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (first_err) return;   // someone failed; stop early
                }
                const std::size_t begin = c * kReadChunk;
                const std::size_t want  = std::min(kReadChunk, n - begin);
                std::size_t done = 0;
                try {
                    while (done < want) {
                        const ssize_t got = ::pread(fd, base + begin + done,
                                                    want - done,
                                                    off + static_cast<off_t>(begin + done));
                        if (got < 0) {
                            if (errno == EINTR) continue;
                            throw_errno("pread(" + path.string() + ")");
                        }
                        if (got == 0)
                            throw std::runtime_error("unexpected EOF reading " + path.string());
                        done += static_cast<std::size_t>(got);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    return;
                }
            }
        };

        if (n < kParallelMin || nchunks <= 1 || kReadThreads <= 1) {
            worker();                      // small read: no threads at all
        } else {
            const unsigned nthreads =
                static_cast<unsigned>(std::min<std::size_t>(kReadThreads, nchunks));
            std::vector<std::thread> ts;
            ts.reserve(nthreads - 1);
            // JOIN WHATEVER WE MANAGED TO SPAWN, on every exit.
            //
            // std::thread's constructor throws std::system_error when
            // pthread_create fails (EAGAIN at RLIMIT_NPROC, a cgroup TasksMax,
            // or pid_max). Without this guard, unwinding would destroy `ts`
            // with successfully-created threads still in it, and ~thread() on a
            // JOINABLE thread is std::terminate — a thread-limit hiccup during
            // one model load would kill the daemon and every job on the box.
            // Not hypothetical here: a loader permit is now N OS threads, so
            // maltose runs up to 4 x 8 = 32 readers at once on top of every
            // lane, prefetch and scheduler thread.
            struct JoinAll {
                std::vector<std::thread>& v;
                ~JoinAll() { for (auto& t : v) if (t.joinable()) t.join(); }
            } _join_all{ts};
            try {
                // This thread is one of the readers, so only nthreads-1 spawn.
                for (unsigned t = 1; t < nthreads; ++t) ts.emplace_back(worker);
            } catch (const std::system_error& e) {
                // Could not get every thread we wanted. The ones we did get are
                // already draining the chunk queue and this thread joins them
                // below; fewer readers is slower, never wrong. Deliberately not
                // fatal — the point is that a thread ceiling degrades the read
                // instead of ending the process.
                spdlog::warn("[safetensors] could only start {} of {} reader thread(s) "
                             "({}) — reading with fewer", ts.size() + 1, nthreads, e.what());
            }
            used_threads = static_cast<unsigned>(ts.size()) + 1;   // + this thread
            worker();
            // ~JoinAll joins here, before the rethrow below.
        }
        if (first_err) std::rethrow_exception(first_err);

        // EVERY DISK READ SAYS WHAT IT TOUCHED, HOW LONG IT TOOK, AND HOW FAST.
        //
        // The [io] line is a process-wide cumulative total, which answers "is
        // disk the bottleneck" but not "which file was slow, and when". A
        // per-read line makes a single bad load attributable to a file and a
        // moment instead of an average — and on a box whose disks are the
        // known constraint, that is the number to watch.
        //
        // The two header reads (an 8-byte length and the JSON) are logged too,
        // deliberately: they are real reads, they show the per-open seek cost,
        // and if one is ever slow that is worth seeing rather than hiding
        // under a size threshold.
        {
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_read0).count();
            const double mib = static_cast<double>(n) / (1024.0 * 1024.0);
            spdlog::info("[disk] {} read {:.2f} MiB @off {} in {:.1f} ms "
                         "({:.0f} MiB/s, {} thread(s) x {} MiB)",
                         path.filename().string(), mib,
                         static_cast<long long>(off), ms,
                         ms > 0.0 ? mib / (ms / 1000.0) : 0.0,
                         used_threads, kReadChunk >> 20);
        }
    };

    auto parsed = read_safetensors_metadata(self->map_size_, read_exact);
    const std::size_t header_len = parsed.bytes;
    self->header_bytes_ = header_len;
    auto& header = parsed.header;

    const auto t_after_header = std::chrono::steady_clock::now();

    // THE DATA SECTION, IN FULL, IN RAM WE OWN, BEFORE ANYONE READS A TENSOR.
    // Every TensorEntry::data below points in here, so once this returns the
    // file is finished with -- materialize(), materialize_ready() and the
    // block-streamers all read RAM, never a page fault, never the disk.
    const std::size_t data_section_bytes =
        self->map_size_ - 8 - static_cast<std::size_t>(header_len);
    // Validate the complete index before allocating or reading tensor storage.
    // Unordered-map references survive rehash, so offsets can retain entries.
    std::vector<std::pair<TensorEntry*, std::size_t>> offsets;
    offsets.reserve(header.size());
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

        // Header-only opens have NO data section, and a null-plus-offset
        // pointer that looks valid is exactly the kind of thing that gets
        // dereferenced later without anyone noticing. Keep it null so a
        // misuse faults immediately instead of reading garbage.
        e.data = nullptr;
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

        auto [stored, fresh] = self->index_.emplace(key, std::move(e));
        if (!fresh) throw std::runtime_error("duplicate safetensors tensor: " + key);
        if (prefixes == nullptr || std::any_of(prefixes->begin(), prefixes->end(),
                [&](const std::string& prefix) { return key.starts_with(prefix); }))
            offsets.emplace_back(&stored->second, static_cast<std::size_t>(start));
    }

    struct ReadRange { std::size_t source, target, bytes; };
    std::vector<ReadRange> ranges;
    std::size_t storage_bytes = data_section_bytes;
    if (prefixes != nullptr) {
        // Coalesce adjacent selected tensors into sequential reads. Compact
        // only selected ranges; a VAE-only load cannot allocate a UNet-sized
        // buffer simply because both components occupy the same file.
        storage_bytes = 0;
        std::sort(offsets.begin(), offsets.end(), [](const auto& a, const auto& b) {
            return a.second < b.second;
        });
        for (auto& [entry, source] : offsets) {
            if (entry->bytes == 0) continue;
            if (ranges.empty() || source > ranges.back().source + ranges.back().bytes) {
                if (storage_bytes > SIZE_MAX - 63)
                    throw std::overflow_error("selected tensor storage alignment overflow");
                storage_bytes = (storage_bytes + 63) & ~std::size_t(63);
                ranges.push_back({source, storage_bytes, 0});
            }
            auto& range = ranges.back();
            const auto relative = source - range.source;
            const auto needed = relative + entry->bytes;
            range.bytes = std::max(range.bytes, needed);
            if (range.bytes > SIZE_MAX - range.target)
                throw std::overflow_error("selected tensor storage size overflow");
            storage_bytes = range.target + range.bytes;
            source = range.target + relative;
        }
    } else if (data_section_bytes != 0) {
        ranges.push_back({0, 0, data_section_bytes});
    }

    if (read_data && before_read) before_read(*self, storage_bytes);

    if (storage_bytes > 0 && read_data) {
        // IF THIS ALLOCATION FAILS, THE BURROW IS NOT A BURROW. A model it was
        // just handed cannot be loaded, and there is no fallback that makes that
        // acceptable: reading it through the page cache is the thing this file
        // exists not to do. So the answer to "no RAM" is "make RAM": evict host
        // masters -- across every pool, forever pools included, the requesting
        // family's own warm set included -- coldest first, until this read fits.
        // Only when every pool is empty and it STILL does not fit is it fatal,
        // and by then the message says so precisely.
        //
        // malloc failure is the signal for PHYSICAL exhaustion; the pool budgets
        // are a separate, softer thing that ModelPool handles on its own. Both
        // are honoured, in the order they matter: physical first.
        // MemAvailable is the honest signal, NOT malloc's return. Every burrow
        // runs vm.overcommit_memory=0, under which an 18 GiB malloc succeeds on
        // an exhausted box and the process is OOM-killed part-way through the
        // read that follows. So room is made BEFORE the allocation, against a
        // kernel figure that already nets out reclaimable cache; the malloc
        // check below stays as the backstop for whatever that figure misses.
        // The margin keeps a floor for the daemon's own transients and the
        // pinned staging rings, so "it fit" does not become "and then the next
        // small allocation died".
        {
            constexpr std::size_t kMargin = 4ULL << 30;   // 4 GiB
            const auto avail = [] () -> std::size_t {
                std::ifstream mi("/proc/meminfo");
                std::string line;
                while (std::getline(mi, line))
                    if (line.rfind("MemAvailable:", 0) == 0)
                        return std::stoull(line.substr(13)) * 1024ULL;
                return 0;   // unreadable: skip the pre-check, backstop stays armed
            };
            std::size_t have = avail();
            while (have > 0 && have < storage_bytes + kMargin) {
                const std::size_t need = storage_bytes + kMargin - have;
                const std::size_t freed = ModelCache::initialised()
                    ? ModelCache::system().emergency_release(need) : 0;
                spdlog::warn("[host-oom] {} needs {} MiB, MemAvailable {} MiB — "
                             "emergency-evicted {} MiB of host masters",
                             path.filename().string(), storage_bytes >> 20,
                             have >> 20, freed >> 20);
                if (freed == 0) break;   // nothing left; let the read try anyway
                have = avail();
            }
        }
        // PAGE-LOCKED AT READ TIME. THE FILE IS READ STRAIGHT INTO THE PINNED
        // sysRAM CACHE AND IS NEVER COPIED AGAIN.
        //
        // This was std::malloc, and every consumer that wanted page-locked
        // bytes -- which is all of them, because a pageable H2D runs at about a
        // third of link rate -- then called pin_memory(), allocating a SECOND
        // full-size buffer and copying into it. Both were live at once, so the
        // peak host cost of loading a model was TWICE its file: 96 GiB for the
        // 48 GiB bf16 text encoder. That is not a tuning problem, it is the
        // difference between fitting on a 64 GB video host and not.
        //
        // Read directly into page-locked memory instead. One allocation, one
        // pread, no copy anywhere: peak host cost is exactly the file, and the
        // cold load also loses a full-size memcpy it used to pay.
        //
        // cudaHostAlloc, not malloc-then-cudaHostRegister: register would
        // page-lock pages the kernel had already faulted in as ordinary
        // anonymous memory, which is slower and can fail on a fragmented host
        // for a multi-GiB run.
        //
        // Falls back to malloc if page-locking is refused. Pinned memory is a
        // finite system resource and a burrow holding many masters can exhaust
        // it; a pageable master is slow, a failed load is fatal.
        // STEER THIS ALLOCATION IF THIS THREAD'S NODE IS NEARLY FULL.
        //
        // Held across BOTH the page-lock and the pread below: cudaHostAlloc
        // faults the pages in and the read is what writes them, so both must
        // run under one binding or the buffer straddles two nodes.
        //
        // Exhaustion, not locality — see numa::AllocSteer. On a box whose
        // sockets hold unequal RAM the cache grows on both nodes until the
        // small one has no free pages left, at which point allocations there
        // stall behind compaction that can never succeed (our pages are
        // pinned, so they never migrate). Steering keeps the master usable by
        // every GPU while the starved node stops growing.
        //
        // NOT because "a GpuRunner is bound to its GPU's node for life" — that
        // was the old wording here and it is wrong. Cold loads run on a
        // DETACHED, UNBOUND std::thread from scheduler_driver.cpp, so first
        // touch splits by CPU count, not GPU count: measured 52.5/47.5 on
        // maltose's 24/24 CPUs, where a GPU-count story predicts 5/9 = 56%.
        //
        // AND THE IMBALANCE IS NOT WHY MALTOSE IS SLOW — do not re-enter that
        // rabbit hole. Over a live 60 s window maltose kcompactd1 burned ZERO
        // ticks while symmetric-NUMA glucose burned 804 and 1.95M failed
        // migrations. The gap is memory bandwidth plus VRAM pressure.
        const numa::AllocSteer steer(storage_bytes);
        for (int attempt = 0; ; ++attempt) {
            if (cudaHostAlloc(&self->resident_buffer_, storage_bytes,
                              cudaHostAllocDefault) == cudaSuccess) {
                self->host_pinned_ = true;
                break;
            }
            cudaGetLastError();   // clear the sticky error before the fallback
            self->resident_buffer_ = std::malloc(storage_bytes);
            if (self->resident_buffer_ != nullptr) {
                spdlog::warn("[safetensors] {}: could not page-lock {} MiB — this "
                             "master stays PAGEABLE, so its H2D runs at roughly a "
                             "third of link rate",
                             path.filename().string(), storage_bytes >> 20);
                break;
            }
            const std::size_t freed = ModelCache::initialised()
                ? ModelCache::system().emergency_release(storage_bytes)
                : 0;
            spdlog::error("[host-oom] cannot allocate {} MiB for {} (attempt {}); "
                          "emergency-evicted {} MiB of host masters",
                          storage_bytes >> 20, path.filename().string(),
                          attempt + 1, freed >> 20);
            if (freed == 0)
                throw std::runtime_error(
                    "out of host RAM: " + std::to_string(storage_bytes >> 20) +
                    " MiB for " + path.string() +
                    " and nothing left to evict from any host pool");
        }
        self->resident_size_ = storage_bytes;
        for (const auto& range : ranges) {
            read_exact(static_cast<std::byte*>(self->resident_buffer_) + range.target,
                       range.bytes, static_cast<off_t>(8 + header_len + range.source));
            self->data_bytes_read_ += range.bytes;
        }
    }
    self->data_section_ = static_cast<const std::byte*>(self->resident_buffer_);
    if (self->data_section_ != nullptr)
        for (const auto& [entry, offset] : offsets)
            entry->data = entry->bytes ? self->data_section_ + offset : self->data_section_;
    // Header-only and empty data sections keep null pointers; no null-pointer
    // arithmetic is needed to describe their offsets.

    // DONE WITH THE FILE. Closed here rather than at scope exit so the handle is
    // not held across index construction below.
    if (FileVersion::read_descriptor(fd) != version || FileVersion::read(path) != version)
        throw std::runtime_error("safetensors source changed while reading: " + path.string());
    ::close(fd);
    fd_closer.fd = -1;

    const auto t_after_data = std::chrono::steady_clock::now();
    {   // Phase breakdown for the open. These four timestamps had lost their log
        // line and sat unread (four -Wunused-but-set warnings that only surfaced
        // when this TU was next recompiled). Restored rather than deleted: which
        // phase dominates is the difference between a slow disk and a slow header
        // parse on a multi-GiB file, and that is exactly what gets asked when a
        // cold load is unexpectedly expensive.
        using ms = std::chrono::duration<double, std::milli>;
        const double read_ms = ms(t_after_data - t_after_header).count();
        spdlog::debug("safetensors[{}]: open={:.1f} ms header={:.1f} ms read={:.1f} ms "
                      "(total {:.1f} ms, {:.1f} MiB, {:.2f} GB/s)",
                      self->debug_name_,
                      ms(t_after_open   - t_start).count(),
                      ms(t_after_header - t_after_open).count(),
                      read_ms,
                      ms(t_after_data   - t_start).count(),
                      self->data_bytes_read_ / (1024.0 * 1024.0),
                      read_ms > 0.0 ? (self->data_bytes_read_ / 1e6) / read_ms : 0.0);
    }

    // Label the home node: the resident buffer + post-math tensors were first-
    // touched by this (the loading) thread, which for diffusion checkpoints is
    // a GpuRunner bound to its GPU's NUMA node. The scheduler reads this to keep
    // the model's work on its home node. -1 on single-node / unknown.
    self->home_node_ = numa::current_node();

    return self;
}

SafetensorsFile::~SafetensorsFile() {
    // Nothing to unmap and nothing to close: open() returns with the descriptor
    // already closed and no mapping ever created. The data buffer is the only
    // resource this object owns.
    if (resident_buffer_ != nullptr) {
        // Unregister BEFORE freeing. The old order freed first and unregistered
        // after, which was undefined the moment the registration moved onto this
        // buffer (it used to name the mapping, which outlived the free).
        if (host_registered_) {
            cudaHostUnregister(resident_buffer_);
            host_registered_ = false;
        }
        // Freed the way it was allocated. open() page-locks the data section at
        // read time (cudaHostAlloc), so the common path is cudaFreeHost; the
        // malloc branch is the fallback for when page-locking was refused.
        if (host_pinned_) cudaFreeHost(resident_buffer_);
        else              std::free(resident_buffer_);
        resident_buffer_ = nullptr;
    }
}

bool SafetensorsFile::pin_host() {
    if (host_registered_) return true;
    // Page-locks OUR data buffer. It used to register the mapping; there is no
    // mapping now, and the buffer is the only thing an upload ever reads from.
    if (resident_buffer_ == nullptr || resident_size_ == 0) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (auto e = cudaHostRegister(resident_buffer_, resident_size_, cudaHostRegisterDefault);
        e != cudaSuccess) {
        cudaGetLastError();   // clear the sticky error; the pageable path still works
        spdlog::warn("[safetensors] cudaHostRegister({} MiB) failed: {} — "
                     "uploads stay pageable", resident_size_ / (1024 * 1024),
                     cudaGetErrorString(e));
        return false;
    }
    host_registered_ = true;
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[safetensors] page-locked {} MiB of {} in {:.0f} ms",
                 resident_size_ / (1024 * 1024), source_path_.filename().string(), ms);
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
    // NOTHING TO DO, BY CONSTRUCTION. open() reads the entire data section into
    // resident_buffer_ before it returns, so by the time any caller can reach
    // this method every byte is already in RAM we own. This used to be the
    // pread-through-the-page-cache warmup that made the first materialise fast;
    // the design that needed it -- an mmap faulted on demand -- is gone. The
    // disk-throughput instrumentation it carried moved into open(), where the
    // read actually happens now.
    //
    // Kept as a callable no-op so the disk-loader gate's callers need no change:
    // "prefetch under the gate, materialise outside it" is still the sequence,
    // it is just that the prefetch has already happened.
}

std::optional<TensorEntry> SafetensorsFile::get(std::string_view key) const {
    auto it = index_.find(std::string(key));
    if (it == index_.end()) return std::nullopt;
    return it->second;
}

torch::Tensor SafetensorsFile::materialize(std::string_view key) {
    if (header_only_)
        throw std::logic_error("SafetensorsFile::materialize on a header-only open of " +
                               source_path_.string() + " (key " + std::string(key) + ")");
    auto it = index_.find(std::string(key));
    if (it == index_.end()) {
        throw std::out_of_range("safetensors key not found: " + std::string(key));
    }
    const TensorEntry& e = it->second;
    if (e.bytes != 0 && e.data == nullptr)
        throw std::logic_error("safetensors tensor was not selected for loading: " + std::string(key));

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
    if (header_only_)
        throw std::logic_error("SafetensorsFile::materialize_ready on a header-only open of " +
                               source_path_.string() + " (key " + std::string(key) + ")");
    auto it = index_.find(std::string(key));
    if (it == index_.end()) {
        throw std::out_of_range("safetensors key not found: " + std::string(key));
    }
    const TensorEntry& e = it->second;
    if (e.bytes != 0 && e.data == nullptr)
        throw std::logic_error("safetensors tensor was not selected for loading: " + std::string(key));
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
