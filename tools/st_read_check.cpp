// st_read_check — the parallel cold-read must be byte-identical to a plain read.
//
// [defaults] safetensors_read_threads / safetensors_read_chunk_mib split a
// data section across N pread workers. That is a correctness-critical change
// on the path every weight in the fleet travels: a chunking or offset mistake
// does not crash, it silently delivers wrong bytes to a forward pass, which is
// exactly the class this tree keeps paying for (torn weights, NaN denoise).
//
// So compare against GROUND TRUTH, not against ourselves: read the whole file
// once with a single plain pread into our own buffer, then read it through
// SafetensorsFile at several (threads, chunk) settings and memcmp every tensor
// against the same range of that buffer. Self-consistency between two parallel
// settings would only prove the bug is deterministic.
//
// HOST-ONLY: no CUDA context needed for the comparison itself.
//
//   st_read_check <file.safetensors> [more files...]

#include "foxburrow/safetensors.hpp"
#include "foxburrow/runtime_tuning.hpp"

#include "foxburrow/io_meter.hpp"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <chrono>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::vector<std::byte> read_whole_file_plainly(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { std::perror("open"); std::exit(2); }
    off_t sz = ::lseek(fd, 0, SEEK_END);
    if (sz < 0) { std::perror("lseek"); std::exit(2); }
    std::vector<std::byte> buf(static_cast<std::size_t>(sz));
    std::size_t done = 0;
    while (done < buf.size()) {
        const ssize_t got = ::pread(fd, buf.data() + done, buf.size() - done,
                                    static_cast<off_t>(done));
        if (got < 0) { if (errno == EINTR) continue; std::perror("pread"); std::exit(2); }
        if (got == 0) { std::fprintf(stderr, "unexpected EOF\n"); std::exit(2); }
        done += static_cast<std::size_t>(got);
    }
    ::close(fd);
    return buf;
}

// Absolute file offset of every tensor, straight from the header, so the
// comparison is against the FILE rather than against another read of it.
// Layout: u64 header length, then that many bytes of JSON, then the data
// section; each entry's data_offsets are relative to the data section.
std::unordered_map<std::string, std::pair<std::size_t, std::size_t>>
header_offsets(const std::vector<std::byte>& truth) {
    std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> out;
    if (truth.size() < 8) return out;
    std::uint64_t hlen = 0;
    std::memcpy(&hlen, truth.data(), 8);
    if (hlen == 0 || 8 + hlen > truth.size()) return out;
    const std::size_t data_start = 8 + static_cast<std::size_t>(hlen);
    const auto j = nlohmann::json::parse(
        std::string(reinterpret_cast<const char*>(truth.data() + 8),
                    static_cast<std::size_t>(hlen)), nullptr, false);
    if (j.is_discarded() || !j.is_object()) return out;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__" || !it.value().is_object()) continue;
        const auto& v = it.value();
        if (!v.contains("data_offsets")) continue;
        const auto& d = v["data_offsets"];
        if (!d.is_array() || d.size() != 2) continue;
        const std::size_t a = d[0].get<std::size_t>();
        const std::size_t b = d[1].get<std::size_t>();
        out.emplace(it.key(), std::make_pair(data_start + a, b - a));
    }
    return out;
}

// Compare every tensor the reader hands back against the same bytes in the
// ground-truth buffer, located by the header's own offset/length.
bool check_one(const std::string& path, const std::vector<std::byte>& truth,
               const std::unordered_map<std::string, std::pair<std::size_t, std::size_t>>& offs,
               int threads, int chunk_mib)
{
    auto& rt = foxburrow::runtime_tuning();
    rt.safetensors_read_threads   = threads;
    rt.safetensors_read_chunk_mib = chunk_mib;

    // Time the READ alone (open() does the whole data section), separately
    // from the compare loop, so the number is not contaminated by memcmp.
    const auto t0 = std::chrono::steady_clock::now();
    auto f = foxburrow::SafetensorsFile::open(path);
    const double read_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    if (!f) { std::fprintf(stderr, "  open failed\n"); return false; }

    std::size_t checked = 0, bad = 0;
    std::uint64_t bytes = 0;
    for (const auto& k : f->keys()) {
        const auto e = f->get(k);          // std::optional<TensorEntry>
        if (!e) continue;
        auto t = f->materialize(k);
        if (!t.defined()) { ++bad; continue; }
        const std::size_t n =
            static_cast<std::size_t>(t.numel()) * static_cast<std::size_t>(t.element_size());
        if (n != e->bytes) {
            std::fprintf(stderr, "  %s: size %zu != header %zu\n", k.c_str(), n, e->bytes);
            ++bad; continue;
        }
        const auto oit = offs.find(k);
        if (oit == offs.end()) { std::fprintf(stderr, "  %s: no header offset\n", k.c_str()); ++bad; continue; }
        const std::size_t off = oit->second.first;
        if (oit->second.second != n) {
            std::fprintf(stderr, "  %s: header len %zu != tensor %zu\n", k.c_str(), oit->second.second, n);
            ++bad; continue;
        }
        if (off + n > truth.size()) {
            std::fprintf(stderr, "  %s: range past EOF\n", k.c_str());
            ++bad; continue;
        }
        if (std::memcmp(t.const_data_ptr(), truth.data() + off, n) != 0) {
            std::fprintf(stderr, "  MISMATCH %s (%zu bytes @%zu)\n", k.c_str(), n, off);
            ++bad;
        }
        ++checked; bytes += n;
    }
    std::printf("  threads=%-2d chunk=%-3dMiB  tensors=%zu bytes=%.2fGiB  read=%.2fs (%.2f GiB/s)  %s\n",
                threads, chunk_mib, checked, bytes / (1024.0 * 1024.0 * 1024.0),
                read_s, read_s > 0 ? (truth.size() / (1024.0*1024.0*1024.0)) / read_s : 0.0,
                bad ? "*** MISMATCH ***" : "identical");
    return bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: st_read_check <file.safetensors> [...]\n");
        return 2;
    }
    bool ok = true;
    for (int i = 1; i < argc; ++i) {
        const std::string path = argv[i];
        std::printf("%s\n", path.c_str());
        const auto truth = read_whole_file_plainly(path);
        std::printf("  ground truth: %.2f GiB read with one plain pread\n",
                    truth.size() / (1024.0 * 1024.0 * 1024.0));
        const auto offs = header_offsets(truth);
        // 1 thread is the pre-change behaviour; the rest are the shapes the
        // INI can actually select, including deliberately awkward ones.
        ok &= check_one(path, truth, offs, 1,  16);
        ok &= check_one(path, truth, offs, 8,  16);
        ok &= check_one(path, truth, offs, 8,   1);
        ok &= check_one(path, truth, offs, 3,   7);   // odd count, non-power-of-two chunk
        ok &= check_one(path, truth, offs, 64, 16);
    }
    std::printf("%s\n", ok ? "ALL IDENTICAL" : "FAILURES PRESENT");
    return ok ? 0 : 1;
}
