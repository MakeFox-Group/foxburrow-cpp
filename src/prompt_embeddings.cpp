#include "foxburrow/prompt_embeddings.hpp"

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <limits>
#include <optional>
#include <set>

#include <cerrno>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <unistd.h>

namespace foxburrow {

namespace {

constexpr int kRetrySeconds = 60;           // after a walk that failed
constexpr int kMaxVectors = 75;               // what one 75-token chunk can hold
constexpr std::uint64_t kMaxHeaderBytes = 16 * 1024 * 1024;
// The largest an SDXL embedding can be is 75 x (768 + 1280) fp32 values,
// 600 KiB, and a header: 4 MiB is room to spare, and bounds what a request
// naming 64 of them reads and hashes at submit.
constexpr std::uintmax_t kMaxFileBytes = 4ull * 1024 * 1024;

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_sha256(std::string_view text) {
    return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char c) {
        return std::isxdigit(static_cast<unsigned char>(c)) != 0;
    });
}

std::vector<char> read_file(const std::filesystem::path& path) {
    const auto size = std::filesystem::file_size(path);
    if (size < 8 || size > kMaxFileBytes)
        throw std::runtime_error("size " + std::to_string(size) + " is not that of an embedding");
    std::vector<char> bytes(static_cast<std::size_t>(size));
    std::ifstream in(path, std::ios::binary);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(size)) || in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("read failed (or the file changed while it was read)");
    return bytes;
}

std::string sha256_of(const std::vector<char>& bytes) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) ||
        !EVP_DigestUpdate(ctx.get(), bytes.data(), bytes.size()) ||
        !EVP_DigestFinal_ex(ctx.get(), digest, &length))
        throw std::runtime_error("sha256 failed");
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(length * 2, '0');
    for (unsigned int i = 0; i < length; ++i) {
        hex[2 * i] = kHex[digest[i] >> 4];
        hex[2 * i + 1] = kHex[digest[i] & 15];
    }
    return hex;
}

// Tensor `key` of the safetensors bytes as host fp32 [rows, width]; throws
// when it is absent, not that shape, or not wholly inside the data section.
torch::Tensor read_matrix(const std::vector<char>& bytes, const nlohmann::json& header, std::size_t data_start,
                          const char* key, std::int64_t width) {
    const auto it = header.find(key);
    if (it == header.end()) throw std::runtime_error(std::string("no '") + key + "' tensor");
    const auto dtype_name = it->at("dtype").get<std::string>();
    const auto shape = it->at("shape").get<std::vector<std::int64_t>>();
    const auto offsets = it->at("data_offsets").get<std::vector<std::uint64_t>>();
    c10::ScalarType dtype;
    std::uint64_t element = 0;
    if (dtype_name == "F32") { dtype = torch::kFloat32; element = 4; }
    else if (dtype_name == "F16") { dtype = torch::kFloat16; element = 2; }
    else if (dtype_name == "BF16") { dtype = torch::kBFloat16; element = 2; }
    else throw std::runtime_error(std::string("'") + key + "' is " + dtype_name);
    if (shape.size() != 2 || shape[1] != width || shape[0] < 1 || shape[0] > kMaxVectors)
        throw std::runtime_error(std::string("'") + key + "' is not [1.." + std::to_string(kMaxVectors) +
                                 ", " + std::to_string(width) + "]");
    // (each bound by subtraction from a known size: nothing here can wrap)
    const std::uint64_t data_bytes = bytes.size() - data_start;
    const std::uint64_t wanted = static_cast<std::uint64_t>(shape[0]) * static_cast<std::uint64_t>(shape[1]) * element;
    if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > data_bytes ||
        offsets[1] - offsets[0] != wanted)
        throw std::runtime_error(std::string("'") + key + "' has bad offsets");
    // (copied into a tensor of its own: the bytes sit at whatever alignment the header left them)
    auto raw = torch::empty({shape[0], shape[1]}, torch::TensorOptions().dtype(dtype));
    std::memcpy(raw.data_ptr(), bytes.data() + data_start + offsets[0], static_cast<std::size_t>(wanted));
    return raw.to(torch::kFloat32).contiguous();
}

// The pair of matrices of a file's bytes, checked as a prompt needs them.
std::pair<torch::Tensor, torch::Tensor> read_pair(const std::vector<char>& bytes) {
    std::uint64_t header_bytes = 0;
    for (int i = 7; i >= 0; --i)
        header_bytes = (header_bytes << 8) | static_cast<unsigned char>(bytes[static_cast<std::size_t>(i)]);
    if (header_bytes == 0 || header_bytes > kMaxHeaderBytes || header_bytes > bytes.size() - 8)
        throw std::runtime_error("not a safetensors file");
    const auto header = nlohmann::json::parse(bytes.begin() + 8,
                                              bytes.begin() + 8 + static_cast<std::ptrdiff_t>(header_bytes));
    if (!header.is_object()) throw std::runtime_error("not a safetensors file");
    const std::size_t data_start = 8 + static_cast<std::size_t>(header_bytes);
    auto left = read_matrix(bytes, header, data_start, "clip_l", 768);
    auto right = read_matrix(bytes, header, data_start, "clip_g", 1280);
    if (left.size(0) != right.size(0)) throw std::runtime_error("clip_l and clip_g differ in vector count");
    if (!torch::isfinite(left).all().item<bool>() || !torch::isfinite(right).all().item<bool>())
        throw std::runtime_error("non-finite values");
    return {std::move(left), std::move(right)};
}

}  // namespace

std::string prompt_embedding_word(std::string_view sha256) {
    return "fbemb" + lower(sha256);
}

struct EmbeddingStore::State {
    struct Seen {
        std::uintmax_t size = 0;
        std::filesystem::file_time_type time{};
        std::string sha256;   // empty: did not pass the check
    };
    mutable std::mutex mu;
    std::filesystem::path dir;
    std::filesystem::path index;
    std::map<std::filesystem::path, Seen> seen;   // every file walked, by path
    std::map<std::string, std::filesystem::path> by_hash;
    std::uint64_t generation = 0;
    bool root_missing = false;   // the walker's own
    std::function<void()> on_change;
    bool in_callback = false;   // the walker is inside on_change (set_on_change waits it out)
    bool starting = false;      // a start() is under way (stop() and another start() wait it out)
    std::thread::id walker;     // the walker's id while it runs, under mu (set_on_change reads it)
    std::thread thread;
    int wake_fd = -1;           // eventfd: stop() wakes the walker out of poll() (kept for the process)
    std::condition_variable cv;
    bool stop = false;
    bool running = false;

    // The index file: one line per file walked, "sha256<TAB>size<TAB>time<TAB>path",
    // the hash "-" for a file that did not pass the check (so it is not read
    // again until it changes). A line that does not parse is skipped.
    void load_index() {
        if (index.empty()) return;
        std::ifstream in(index);
        std::string line;
        std::size_t count = 0;
        while (std::getline(in, line)) {
            const auto a = line.find('\t');
            const auto b = a == std::string::npos ? a : line.find('\t', a + 1);
            const auto c = b == std::string::npos ? b : line.find('\t', b + 1);
            if (c == std::string::npos || c + 1 >= line.size()) continue;
            const std::string hash = line.substr(0, a);
            if (hash != "-" && !is_sha256(hash)) continue;
            Seen file;
            const std::string size_text = line.substr(a + 1, b - a - 1);
            if (size_text.empty() || !std::isdigit(static_cast<unsigned char>(size_text.front()))) continue;
            try {
                file.size = std::stoull(size_text);
                file.time = std::filesystem::file_time_type(
                    std::filesystem::file_time_type::duration(std::stoll(line.substr(b + 1, c - b - 1))));
            } catch (const std::exception&) {
                continue;
            }
            // (a file over the cap is no embedding, whatever an older build wrote down for it)
            file.sha256 = hash == "-" || file.size > kMaxFileBytes ? std::string() : hash;
            seen[line.substr(c + 1)] = std::move(file);
            ++count;
        }
        if (count) spdlog::info("[embeddings] index {}: {} file(s) known", index.string(), count);
    }

    void save_index(const std::map<std::filesystem::path, Seen>& files) const {
        if (index.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(index.parent_path(), ec);
        const auto part = index.string() + ".part";
        {
            std::ofstream out(part, std::ios::trunc);
            for (const auto& [path, file] : files)
                out << (file.sha256.empty() ? std::string("-") : file.sha256) << '\t' << file.size << '\t'
                    << static_cast<long long>(file.time.time_since_epoch().count()) << '\t' << path.string() << '\n';
            out.close();
            if (!out) {
                spdlog::warn("[embeddings] index {}: write failed", part);
                return;
            }
        }
        std::filesystem::rename(part, index, ec);
        if (ec) spdlog::warn("[embeddings] index {}: {}", index.string(), ec.message());
    }

    // One walk: re-examine new or changed files, drop vanished ones. True when
    // the advertised set changed. A walk the directory listing broke off, or
    // stop() cut short, is thrown away whole: what it did not reach is not
    // gone. `used` (if given) says whether the walk was kept.
    bool walk(bool* used = nullptr) {
        if (used) *used = false;
        std::map<std::filesystem::path, Seen> previous;
        std::filesystem::path root;
        {
            std::lock_guard lock(mu);
            previous = seen;
            root = dir;
        }
        std::map<std::filesystem::path, Seen> next;
        std::error_code ec;
        // A directory that is not there holds no embeddings: an ordinary,
        // empty walk, said once (and again when it comes back), not a failed
        // one at every sweep.
        if (std::error_code missing; !std::filesystem::exists(root, missing) && !missing) {
            if (!root_missing) spdlog::warn("[embeddings] {} does not exist: no embeddings until it does", root.string());
            root_missing = true;
        } else {
            if (root_missing) spdlog::info("[embeddings] {} is there now", root.string());
            root_missing = false;
        }
        for (auto it = root_missing ? std::filesystem::recursive_directory_iterator()
                                    : std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            {
                // (a stop() does not wait for a long walk: shutdown during a
                // first walk that hashes every file must not hang on it)
                std::lock_guard lock(mu);
                if (stop) return false;
            }
            const auto& entry = *it;
            std::error_code fe;
            if (!entry.is_regular_file(fe) || lower(entry.path().extension().string()) != ".safetensors") continue;
            const auto name = entry.path().filename().string();
            if (!name.empty() && name.front() == '.') continue;   // a download still in progress
            // (a name the index cannot hold on one line is not one this store serves)
            if (entry.path().string().find_first_of("\t\n\r") != std::string::npos) continue;
            Seen now;
            now.size = entry.file_size(fe);
            if (fe) continue;
            now.time = entry.last_write_time(fe);
            if (fe) continue;
            if (const auto old = previous.find(entry.path());
                old != previous.end() && old->second.size == now.size && old->second.time == now.time) {
                next[entry.path()] = old->second;
                continue;
            }
            try {
                const auto bytes = read_file(entry.path());
                read_pair(bytes);
                now.sha256 = sha256_of(bytes);
            } catch (const std::exception& error) {
                spdlog::warn("[embeddings] {}: left out ({})", entry.path().string(), error.what());
            }
            next[entry.path()] = std::move(now);
        }
        if (ec) {
            spdlog::warn("[embeddings] walking {}: {} (this walk is not used)", root.string(), ec.message());
            return false;
        }
        std::map<std::string, std::filesystem::path> hashes;
        for (const auto& [path, file] : next)
            if (!file.sha256.empty()) hashes.emplace(file.sha256, path);
        const bool files_changed = next.size() != previous.size() ||
            !std::equal(next.begin(), next.end(), previous.begin(), [](const auto& a, const auto& b) {
                return a.first == b.first && a.second.size == b.second.size && a.second.time == b.second.time &&
                       a.second.sha256 == b.second.sha256;
            });
        // (not while the directory is gone: when it comes back, what was there need not be read again)
        if (files_changed && !root_missing) save_index(next);
        if (used) *used = true;
        std::lock_guard lock(mu);
        const bool changed = hashes.size() != by_hash.size() ||
            !std::equal(hashes.begin(), hashes.end(), by_hash.begin(),
                        [](const auto& a, const auto& b) { return a.first == b.first; });
        seen = std::move(next);
        by_hash = std::move(hashes);
        if (changed) ++generation;
        return changed;
    }
};

EmbeddingStore& EmbeddingStore::instance() {
    static EmbeddingStore store;
    return store;
}

EmbeddingStore::State& EmbeddingStore::state() const {
    static State state;
    return state;
}

void EmbeddingStore::start(const std::filesystem::path& dir, const std::filesystem::path& index,
                           int sweep_minutes) {
    auto& s = state();
    {
        std::unique_lock lock(s.mu);
        // (one start() at a time: a second one waits for the first to finish,
        // then finds the store running, or not, as the first left it)
        s.cv.wait(lock, [&] { return !s.starting; });
        if (s.running || dir.empty()) return;
        s.dir = dir;
        s.index = index;
        s.stop = false;
        s.running = true;
        s.starting = true;
    }
    // Anything that ends start() before the walker exists (the index
    // throwing, the thread not being made) leaves the store not
    // running, so a later start() can try again. Either way start() is over:
    // stop() and another start(), which wait while it runs, may go on.
    struct EndOfStart {
        State& s;
        bool made = false;
        ~EndOfStart() {
            std::lock_guard lock(s.mu);
            if (!made) s.running = false;
            s.starting = false;
            s.cv.notify_all();
        }
    } guard{s};
    {
        std::lock_guard lock(s.mu);
        s.load_index();
    }
    // (registered after the state exists, so it runs before the state is
    // destroyed: an early return from main must not destroy a running thread)
    static const bool stopped_at_exit = [] {
        std::atexit([] { EmbeddingStore::instance().stop(); });
        return true;
    }();
    (void)stopped_at_exit;
    // Every walk, the first included, runs on the walker thread, like the
    // LoRA hashers: start-up does not wait for it. Until the first walk ends
    // the store holds nothing, and the bot learns of what it finds through
    // on_change (an inventory delta), as with any file added later. With an
    // index, the first walk only stats the files it already knows.
    //
    // Like the LoRA registry, later walks come from two sources: inotify, so
    // a file copied in is seen within seconds, and a sweep every
    // `sweep_minutes` ([dirs] reconcile_minutes; 0 = none) for whatever
    // inotify lost (a queue overflow, a directory made while unwatched).
    // Between them the thread sleeps in poll(): no timer wakes it.
    if (s.wake_fd < 0) s.wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (s.wake_fd < 0) throw std::runtime_error("[embeddings] eventfd failed");
    std::uint64_t drained = 0;
    while (::read(s.wake_fd, &drained, sizeof drained) > 0) {}   // (a stop() before this start())
    std::unique_lock thread_lock(s.mu);
    s.thread = std::thread([&s, dir, sweep_minutes] {
        {
            std::lock_guard lock(s.mu);
            s.walker = std::this_thread::get_id();
        }
        const auto stopping = [&s] {
            std::lock_guard lock(s.mu);
            return s.stop;
        };
        // The inotify instance is made afresh when a watched directory has
        // left the tree (its watch would go on firing for an unrelated tree).
        int inotify_fd = -1;
        bool fresh_watches = true;
        std::filesystem::path watched_root;   // what the root resolved to when watched
        std::set<int> watch_errors_logged;
        // Watches the tree; true when the root itself is watched. (Re-adding a
        // watch a directory already has is harmless: same descriptor.) A root
        // that is unwatchable is walked every kRetrySeconds instead: with the
        // index that is a stat per file.
        const auto watch_tree = [&]() -> bool {
            // (a root symlink repointed fires nothing on the old target: its
            // watches are dropped by rebuilding when the root resolves elsewhere)
            std::error_code ce;
            const auto resolved = std::filesystem::canonical(dir, ce);
            // (only a root that was watched has watches to drop: one that is
            // missing or no directory is retried without a new instance each time)
            if (!watched_root.empty() && (ce || resolved != watched_root)) fresh_watches = true;
            if (fresh_watches || inotify_fd < 0) {
                fresh_watches = false;
                watched_root.clear();
                if (inotify_fd >= 0) ::close(inotify_fd);
                inotify_fd = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
                if (inotify_fd < 0) {
                    const int e = errno;
                    if (watch_errors_logged.insert(-e).second)
                        spdlog::warn("[embeddings] inotify_init1 failed (errno {}): walking every {} s until it works",
                                     e, kRetrySeconds);
                }
            }
            if (inotify_fd < 0) return false;
            constexpr auto kMask = IN_CREATE | IN_DELETE | IN_MOVED_TO | IN_MOVED_FROM | IN_CLOSE_WRITE |
                                   IN_DELETE_SELF | IN_MOVE_SELF | IN_ONLYDIR;
            const auto add = [&](const std::filesystem::path& d, std::uint32_t mask) {
                if (::inotify_add_watch(inotify_fd, d.c_str(), mask) >= 0) return true;
                const int e = errno;
                if (watch_errors_logged.insert(e).second)
                    spdlog::warn("[embeddings] watching {}: errno {} (changes there wait for a later walk)",
                                 d.string(), e);
                return false;
            };
            std::error_code ec;
            if (ce || !std::filesystem::is_directory(resolved, ec)) return false;
            // (the root may be a symlink, which the walk follows: so does its watch)
            if (!add(resolved, kMask)) return false;
            watched_root = resolved;
            for (auto it = std::filesystem::recursive_directory_iterator(
                     dir, std::filesystem::directory_options::skip_permission_denied, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
                if (stopping()) break;
                std::error_code de;
                // (directory symlinks below the root are not walked, so not watched)
                if (it->is_symlink(de)) continue;
                if (it->is_directory(de)) add(it->path(), kMask | IN_DONT_FOLLOW);
            }
            return true;
        };
        using Clock = std::chrono::steady_clock;
        // (at most a year: steady_clock + a larger span overflows)
        const auto sweep_every = std::chrono::minutes(std::clamp(sweep_minutes, 0, 365 * 24 * 60));
        // A copy fires a burst of events: the walk waits for 2 s of quiet,
        // but never more than 30 s after the burst began.
        constexpr auto kSettle = std::chrono::seconds(2);
        constexpr auto kSettleAtMost = std::chrono::seconds(30);
        auto next_sweep = Clock::now() + sweep_every;
        std::optional<Clock::time_point> settle_until;
        std::optional<Clock::time_point> burst_began;
        bool root_watched = true;
        bool notify_pending = false;   // a change on_change has not yet been told of
        for (bool first = true;; first = false) {
            if (!first) {
                // Sleep until an event settles, the sweep or a retry is due, or stop().
                for (;;) {
                    const auto now = Clock::now();
                    if (settle_until && now >= *settle_until) break;
                    if (sweep_every.count() > 0 && now >= next_sweep) break;
                    std::optional<Clock::time_point> until = settle_until;
                    if (sweep_every.count() > 0 && (!until || next_sweep < *until)) until = next_sweep;
                    const int timeout_ms =
                        until ? static_cast<int>(std::clamp<long long>(
                                    std::chrono::ceil<std::chrono::milliseconds>(*until - now).count(), 0,
                                    std::numeric_limits<int>::max()))
                              : -1;
                    pollfd fds[2] = {{s.wake_fd, POLLIN, 0}, {inotify_fd, POLLIN, 0}};
                    const int r = ::poll(fds, inotify_fd >= 0 ? 2 : 1, timeout_ms);
                    const int poll_errno = errno;
                    if (stopping()) {
                        std::lock_guard lock(s.mu);
                        s.walker = {};
                        if (inotify_fd >= 0) ::close(inotify_fd);
                        return;
                    }
                    if (r < 0 && poll_errno != EINTR) {
                        spdlog::error("[embeddings] poll failed (errno {}); walking every {} s", poll_errno,
                                      kRetrySeconds);
                        std::unique_lock lock(s.mu);
                        if (s.cv.wait_for(lock, std::chrono::seconds(kRetrySeconds), [&] { return s.stop; }))
                            continue;
                        break;
                    }
                    if (r > 0 && inotify_fd >= 0 && (fds[1].revents & POLLIN)) {
                        alignas(inotify_event) char buffer[8192];
                        for (ssize_t n; (n = ::read(inotify_fd, buffer, sizeof buffer)) > 0;) {
                            for (ssize_t at = 0; at + static_cast<ssize_t>(sizeof(inotify_event)) <= n;) {
                                inotify_event event;
                                std::memcpy(&event, buffer + at, sizeof event);
                                if ((event.mask & IN_ISDIR) && (event.mask & IN_MOVED_FROM)) fresh_watches = true;
                                if (event.mask & (IN_DELETE_SELF | IN_MOVE_SELF | IN_IGNORED)) fresh_watches = true;
                                at += static_cast<ssize_t>(sizeof(inotify_event) + event.len);
                            }
                        }
                        const auto at = Clock::now();
                        if (!burst_began) burst_began = at;
                        settle_until = std::min(at + kSettle, *burst_began + kSettleAtMost);
                    }
                }
            }
            settle_until.reset();
            burst_began.reset();
            if (sweep_every.count() > 0 && Clock::now() >= next_sweep) next_sweep = Clock::now() + sweep_every;
            try {
                const auto begun = Clock::now();
                bool used = false;
                // (before the walk: what lands during it fires an event)
                root_watched = watch_tree();
                if (stopping()) continue;   // (the wait loop sees it and ends the thread)
                // Unwatched (no root yet, or no inotify): look again in a minute.
                if (!root_watched) settle_until = Clock::now() + std::chrono::seconds(kRetrySeconds);
                const bool changed = s.walk(&used);
                if (changed) notify_pending = true;
                if (first && used) {
                    std::size_t count = 0;
                    {
                        std::lock_guard lock(s.mu);
                        count = s.by_hash.size();
                    }
                    spdlog::info("[embeddings] {}: {} embedding(s) in {} ms", dir.string(), count,
                                 std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - begun)
                                     .count());
                }
                // (a change whose on_change threw is told again at the retry walk)
                if (!notify_pending) continue;
                std::function<void()> callback;
                std::size_t count = 0;
                {
                    std::lock_guard lock(s.mu);
                    callback = s.on_change;
                    count = s.by_hash.size();
                    s.in_callback = static_cast<bool>(callback);
                }
                if (changed) spdlog::info("[embeddings] now {} embedding(s)", count);
                if (callback) {
                    try {
                        callback();
                    } catch (...) {
                        std::lock_guard lock(s.mu);
                        s.in_callback = false;
                        s.cv.notify_all();
                        throw;
                    }
                    std::lock_guard lock(s.mu);
                    s.in_callback = false;
                    s.cv.notify_all();
                }
                notify_pending = false;
            } catch (const std::exception& error) {
                spdlog::error("[embeddings] walk failed (next one in {} s): {}", kRetrySeconds, error.what());
                settle_until = Clock::now() + std::chrono::seconds(kRetrySeconds);
            } catch (...) {
                spdlog::error("[embeddings] walk failed with a non-std exception (next one in {} s)", kRetrySeconds);
                settle_until = Clock::now() + std::chrono::seconds(kRetrySeconds);
            }
        }
    });
    guard.made = true;
}

void EmbeddingStore::stop() {
    auto& s = state();
    {
        std::unique_lock lock(s.mu);
        // (a start() under way is let finish: its walker, if it makes one, is
        // joined below, a first walk still running included)
        s.cv.wait(lock, [&] { return !s.starting; });
        if (!s.running) return;
        s.stop = true;
    }
    s.cv.notify_all();
    const std::uint64_t one = 1;
    if (s.wake_fd >= 0) (void)::write(s.wake_fd, &one, sizeof one);   // (out of poll())
    if (s.thread.joinable()) s.thread.join();
    std::lock_guard lock(s.mu);
    s.running = false;
}

void EmbeddingStore::set_on_change(std::function<void()> callback) {
    auto& s = state();
    std::unique_lock lock(s.mu);
    s.on_change = std::move(callback);
    // (a call already under way finishes before this returns: whoever clears
    // the callback can then let its target go; never called from inside it)
    if (std::this_thread::get_id() != s.walker)
        s.cv.wait(lock, [&] { return !s.in_callback; });
}

bool EmbeddingStore::has(std::string_view sha256) const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    return s.by_hash.count(lower(sha256)) != 0;
}

EmbeddingStore::Snapshot EmbeddingStore::snapshot() const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    Snapshot out;
    out.generation = s.generation;
    out.hashes.reserve(s.by_hash.size());
    for (const auto& [hash, _] : s.by_hash) out.hashes.push_back(hash);
    return out;
}

std::uint64_t EmbeddingStore::generation() const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    return s.generation;
}

SdxlPromptEmbedding EmbeddingStore::load(std::string_view sha256) const {
    if (!is_sha256(sha256)) throw std::invalid_argument("embedding '" + std::string(sha256) + "' is not a sha256");
    const auto key = lower(sha256);
    std::filesystem::path path;
    {
        auto& s = state();
        std::lock_guard lock(s.mu);
        const auto it = s.by_hash.find(key);
        if (it == s.by_hash.end())
            throw std::runtime_error("embedding 'sha256=" + key + "' is not available on this burrow");
        path = it->second;
    }
    SdxlPromptEmbedding embedding;
    embedding.name = prompt_embedding_word(key);
    try {
        const auto bytes = read_file(path);
        if (sha256_of(bytes) != key) throw std::runtime_error("its content changed");
        auto [left, right] = read_pair(bytes);
        embedding.clip_l = std::move(left);
        embedding.clip_g = std::move(right);
    } catch (const std::exception& error) {
        throw std::runtime_error("embedding 'sha256=" + key + "' (" + path.string() + ") does not read: " + error.what());
    }
    return embedding;
}

}  // namespace foxburrow
