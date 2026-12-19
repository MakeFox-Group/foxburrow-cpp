#include "foxburrow/log_sink.hpp"

#include "foxburrow/config.hpp"
#include "foxburrow/crash_context.hpp"
#include "foxburrow/file_publish.hpp"   // reap_oldest_used: the one oldest-first reaper

#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <stdio.h>   // renameat2, RENAME_NOREPLACE
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace foxburrow::log {
namespace {

// Every line carries its full date: segments of many runs sit side by side, and a time alone matches the same
// minute of every earlier day. THE pattern (moved here from main.cpp).
constexpr const char* kPattern = "[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v";
constexpr const char* kLink = "foxburrowd.log";
constexpr std::uint64_t kDefaultCap = 256ull << 20;   // the default budget's 32nd: log_keep_gib = 0's segment size

// A segment's name, foxburrowd-YYYYmmddTHHMMSSZ-NNNN.log (four or more digits): owned by the engine and the reader
// (daemon_log.py's SEGMENT) alike. Nothing else is ever read as one, counted or removed. Parsed by hand: no
// static object (a regex) that a log line during static teardown could reach after its destruction.
bool is_segment_name(std::string_view name) {
    constexpr std::string_view head = "foxburrowd-", tail = ".log";
    if (name.size() < head.size() + 16 + 1 + 4 + tail.size() || !name.starts_with(head) || !name.ends_with(tail))
        return false;
    const auto digits = [](std::string_view s) {
        return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
    };
    const auto run = name.substr(head.size(), 16);
    if (!digits(run.substr(0, 8)) || run[8] != 'T' || !digits(run.substr(9, 6)) || run[15] != 'Z') return false;
    const auto rest = name.substr(head.size() + 16, name.size() - head.size() - 16 - tail.size());
    return rest.size() >= 5 && rest[0] == '-' && digits(rest.substr(1));
}

std::string utc_stamp(std::time_t t) {
    std::tm tm{};
    gmtime_r(&t, &tm);
    char text[32];
    std::strftime(text, sizeof text, "%Y%m%dT%H%M%SZ", &tm);
    return text;
}

std::string utc_offset() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    const long minutes = tm.tm_gmtoff / 60;
    char text[16];
    std::snprintf(text, sizeof text, "%c%02ld:%02ld", minutes < 0 ? '-' : '+', std::labs(minutes) / 60,
                  std::labs(minutes) % 60);
    return text;
}

std::string segment_name(const std::string& run, unsigned seq) {
    char text[16];
    std::snprintf(text, sizeof text, "%04u", seq);
    return "foxburrowd-" + run + "-" + text + ".log";
}

// The whole buffer, looping on short writes and EINTR; 0 or the errno that stopped it. `written` (when given)
// gets the bytes that did reach the file, a failed write's part included.
int write_all(int fd, const char* data, std::size_t size, std::size_t* written = nullptr) {
    std::size_t done = 0;
    int err = 0;
    while (done < size) {
        const auto n = ::write(fd, data + done, size - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = errno;
            break;
        }
        done += static_cast<std::size_t>(n);
    }
    if (written) *written = done;
    return err;
}

// This boot's id (the kernel's random boot_id, one per boot, clock-free), or "?" when it cannot be read.
std::string read_boot_id() {
    std::ifstream in("/proc/sys/kernel/random/boot_id");
    std::string id;
    if (!(in >> id) || id.empty()) return "?";
    return id;
}

class SegmentSink final : public spdlog::sinks::sink {
public:
    SegmentSink(std::filesystem::path dir, int dirfd, std::string run, std::uint64_t keep_bytes)
        : dir_(std::move(dir)), dirfd_(dirfd), run_(std::move(run)), keep_bytes_(keep_bytes),
          segment_cap_(keep_bytes ? keep_bytes / 32 : kDefaultCap),
          boot_id_(read_boot_id()), formatter_(std::make_unique<spdlog::pattern_formatter>(kPattern)) {}

    // The run's first segment: opened, headed, made fds 1 and 2, the symlink pointed at it. Throws.
    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        const auto name = segment_name(run_, 1);
        const int fd = ::openat(dirfd_, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) {
            if (errno == EEXIST)
                throw std::runtime_error("log segment " + name + " already exists: another foxburrowd started in "
                                         "this second on this log directory");
            throw std::runtime_error("cannot open log segment " + (dir_ / name).string() + ": " + std::strerror(errno));
        }
        seq_ = 1;
        segment_ = name;
        if (const int err = write_header_(fd, "none", segment_bytes_); err != 0) {
            ::close(fd);
            ::unlinkat(dirfd_, name.c_str(), 0);
            throw std::runtime_error("cannot write the header of log segment " + (dir_ / name).string() + ": " +
                                     std::strerror(err));
        }
        // The symlink first, fds 1 and 2 last: a failure before the move is said on the inherited output.
        if (!point_link_(name)) {
            const int err = errno;
            ::close(fd);
            throw std::runtime_error("cannot point " + (dir_ / kLink).string() + " at " + name + ": " + std::strerror(err));
        }
        if (::dup2(fd, STDOUT_FILENO) < 0 || ::dup2(fd, STDERR_FILENO) < 0) {
            const int err = errno;
            ::close(fd);
            throw std::runtime_error(std::string("cannot point stdout and stderr at the log segment: ") + std::strerror(err));
        }
        ::close(fd);
        segment_bytes_atomic_.store(segment_bytes_, std::memory_order_relaxed);
        reap_due_.store(true, std::memory_order_relaxed);
    }

    void log(const spdlog::details::log_msg& msg) override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            spdlog::memory_buf_t line;
            formatter_->format(msg, line);
            if (segment_bytes_ > 0 && segment_bytes_ + line.size() > next_rotation_at_()) rotate_locked_();
            write_line_locked_(line.data(), line.size());
        }
        if (reap_due_.exchange(false)) reap_();
    }

    // The boot reap's result, for the one boot line about the kept history.
    void reap_now() { reap_due_.store(false); reap_(); }

    void flush() override {}   // every line is in the kernel when log() returns

    void set_pattern(const std::string& pattern) override {
        std::lock_guard<std::mutex> lk(mu_);
        formatter_ = std::make_unique<spdlog::pattern_formatter>(pattern);
    }

    void set_formatter(std::unique_ptr<spdlog::formatter> formatter) override {
        std::lock_guard<std::mutex> lk(mu_);
        formatter_ = std::move(formatter);
    }

    nlohmann::json status() const {
        nlohmann::json out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            out["segment"] = segment_;
        }
        out["dir"] = dir_.string();
        out["run"] = run_;
        out["segment_bytes"] = segment_bytes_atomic_.load(std::memory_order_relaxed);
        out["kept_bytes"] = kept_bytes_.load(std::memory_order_relaxed);
        out["keep_bytes"] = keep_bytes_;
        out["segments"] = segments_.load(std::memory_order_relaxed);
        out["lost_lines"] = lost_lines_.load(std::memory_order_relaxed);
        out["lost_bytes"] = lost_bytes_.load(std::memory_order_relaxed);
        out["rotation_failures"] = rotation_failures_.load(std::memory_order_relaxed);
        out["symlink_failures"] = symlink_failures_.load(std::memory_order_relaxed);
        out["footer_failures"] = footer_failures_.load(std::memory_order_relaxed);
        out["footers_owed"] = footers_owed_.load(std::memory_order_relaxed);
        return out;
    }

    std::string oldest_kept() const {
        std::lock_guard<std::mutex> lk(scan_mu_);   // (boot only: no reap runs concurrently)
        return oldest_;
    }

private:
    // A line in the one pattern, written straight to `fd` (not through spdlog): the header, the footer, the loss
    // report. Returns its size.
    std::size_t write_raw_line_(int fd, spdlog::level::level_enum level, const std::string& text) {
        spdlog::memory_buf_t line;
        formatter_->format(spdlog::details::log_msg("", level, text), line);
        (void)write_all(fd, line.data(), line.size());
        return line.size();
    }

    // The segment's first line, which a reader proves the segment's run and boot by (daemon_log.py _run_boot): 0,
    // or the errno of a write that did not complete (the segment is then not used). `size`: the line's bytes.
    int write_header_(int fd, const std::string& previous, std::uint64_t& size) {
        char host[256] = {};
        (void)::gethostname(host, sizeof host - 1);
        std::error_code ec;
        const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        struct stat st{};
        const bool stat_ok = !ec && ::stat(exe.c_str(), &st) == 0;
        // boot_id: which boot of this host wrote the run (the kernel's, clock-free): a reader that must not
        // take another boot's lines for this one's (the GPU bus watchdog reboots on them) tells by it.
        spdlog::memory_buf_t line;
        formatter_->format(spdlog::details::log_msg("", spdlog::level::info,
            "[log] segment " + std::to_string(seq_) + " of run " + run_ + " pid=" + std::to_string(::getpid()) +
            " boot_id=" + boot_id_ + " host=" + host + " exe=" + (ec ? std::string("?") : exe.string()) +
            " exe_mtime=" + (stat_ok ? utc_stamp(st.st_mtime) : std::string("?")) + " utc_offset=" + utc_offset() +
            " previous=" + previous + " log_keep_gib=" + std::to_string(keep_bytes_ >> 30) +
            " segment_cap_mib=" + std::to_string(segment_cap_ >> 20)), line);
        size = line.size();
        return write_all(fd, line.data(), line.size());
    }

    // Where the live segment is next closed: at the cap, or (after a failed attempt) another cap's worth later, so
    // a full disk costs one openat a cap's worth of lines, not one a line.
    std::uint64_t next_rotation_at_() const { return segment_cap_ * (1 + failed_attempts_); }

    // A closed segment's footer that could not be written in full (a full disk, an I/O error) is owed: tried again
    // before every later line until it is, so a closed segment is never left looking live to the reader. Counted
    // and said in the live segment when first owed, and in status while owed.
    struct OwedFooter {
        int fd;
        std::string segment;
        std::string text;
        std::size_t written;
        bool said = false;
    };
    void settle_footers_() {
        for (auto it = owed_footers_.begin(); it != owed_footers_.end();) {
            std::size_t more = 0;
            const int err = write_all(it->fd, it->text.data() + it->written, it->text.size() - it->written, &more);
            it->written += more;
            struct stat st{};
            // (written, or the segment was removed meanwhile: its footer is moot, and a kept descriptor would hold
            // the removed file's blocks on the disk the reap meant to free)
            if (err == 0 || (::fstat(it->fd, &st) == 0 && st.st_nlink == 0)) {
                ::close(it->fd);
                it = owed_footers_.erase(it);
                continue;
            }
            if (!it->said) {
                it->said = true;
                footer_failures_.fetch_add(1, std::memory_order_relaxed);
                segment_bytes_ += write_raw_line_(STDOUT_FILENO, spdlog::level::warn,
                    "[log] cannot close segment " + it->segment + " (its footer): " + std::strerror(err) +
                    "; tried again before each line");
            }
            ++it;
        }
        footers_owed_.store(owed_footers_.size(), std::memory_order_relaxed);
    }

    void write_line_locked_(const char* data, std::size_t size) {
        if (!owed_footers_.empty()) settle_footers_();
        if (unreported_lines_ > 0) {
            // After a loss, the first write that works is the report of it, then the line (cumulative counts are
            // in status). A report that cannot be written is tried again before the next line.
            spdlog::memory_buf_t report;
            formatter_->format(spdlog::details::log_msg("", spdlog::level::warn,
                "[log] " + std::to_string(unreported_lines_) + " line(s), " + std::to_string(unreported_bytes_) +
                " bytes lost before this line: " + std::strerror(last_errno_)), report);
            std::size_t written = 0;
            const int err = write_all(STDOUT_FILENO, report.data(), report.size(), &written);
            segment_bytes_ += written;   // (a part that reached the file counts; the whole report is retried)
            segment_bytes_atomic_.store(segment_bytes_, std::memory_order_relaxed);
            if (err != 0) {
                // The line is not written after a report that was not: "lost before this line" stays true.
                lost_lines_.fetch_add(1, std::memory_order_relaxed);
                lost_bytes_.fetch_add(size, std::memory_order_relaxed);
                ++unreported_lines_;
                unreported_bytes_ += size;
                last_errno_ = err;
                return;
            }
            unreported_lines_ = 0;
            unreported_bytes_ = 0;
        }
        std::size_t written = 0;
        if (const int err = write_all(STDOUT_FILENO, data, size, &written); err != 0) {
            segment_bytes_ += written;
            segment_bytes_atomic_.store(segment_bytes_, std::memory_order_relaxed);
            lost_lines_.fetch_add(1, std::memory_order_relaxed);
            lost_bytes_.fetch_add(size, std::memory_order_relaxed);
            ++unreported_lines_;
            unreported_bytes_ += size;
            last_errno_ = err;
            return;
        }
        segment_bytes_ += size;
        segment_bytes_atomic_.store(segment_bytes_, std::memory_order_relaxed);
    }

    void rotate_locked_() {
        const auto name = segment_name(run_, seq_ + 1);
        const int fd = ::openat(dirfd_, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) {
            // No rotation: the live segment takes the lines (it can pass the cap); said in it, and counted.
            rotation_failures_.fetch_add(1, std::memory_order_relaxed);
            ++failed_attempts_;
            segment_bytes_ += write_raw_line_(STDOUT_FILENO, spdlog::level::warn,
                "[log] cannot open next segment " + name + ": " + std::strerror(errno) + "; writing on in " + segment_);
            return;
        }
        const auto previous = segment_;
        // (the old segment, kept open for its footer: written once fds 1 and 2 have moved)
        // (above fds 0-2: never confused with stdin when a service runs with it closed)
        const int old_fd = ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
        const int old_fd_errno = errno;
        ++seq_;
        // (a failure below counts one more attempt from this count, so each costs a cap's worth of lines, never
        // one a line: reset only once the rotation is done)
        const unsigned prior_attempts = failed_attempts_;
        std::uint64_t header = 0;
        if (const int err = write_header_(fd, previous, header); err != 0) {
            // A segment without its whole header cannot be proved by a reader: it goes, the live one stays.
            ::close(fd);
            if (old_fd >= 0) ::close(old_fd);
            rotation_failures_.fetch_add(1, std::memory_order_relaxed);
            failed_attempts_ = prior_attempts + 1;
            // Removed, its number is used again; left behind (a removal refused), the next rotation takes the next
            // number, and a reader says the gap: never a name that blocks every later rotation.
            if (::unlinkat(dirfd_, name.c_str(), 0) == 0) --seq_;
            segment_bytes_ += write_raw_line_(STDOUT_FILENO, spdlog::level::warn,
                "[log] cannot write the header of " + name + ": " + std::strerror(err) + "; writing on in " + previous);
            return;
        }
        // fds 1 and 2 move first (a concurrent raw write to fd 2 lands wholly in one file or the other); only then
        // does the old segment get its last line naming its successor, the reader's proof that it takes no more
        // lines (daemon_log.py _closed). A move that fails therefore leaves no footer behind it.
        const bool moved = old_fd >= 0 && ::dup2(fd, STDOUT_FILENO) >= 0 && ::dup2(fd, STDERR_FILENO) >= 0;
        const int dup_errno = old_fd < 0 ? old_fd_errno : errno;
        ::close(fd);
        if (!moved) {
            // fds 1 and 2 still name the old segment (a half-done move is undone): it stays the live one and says
            // so; the new file goes, so the next attempt can create it again (no gap in SEQ for the reader; a removal
            // refused leaves the gap, which the reader says).
            if (old_fd >= 0) {
                (void)::dup2(old_fd, STDOUT_FILENO);
                (void)::dup2(old_fd, STDERR_FILENO);
                ::close(old_fd);
            }
            rotation_failures_.fetch_add(1, std::memory_order_relaxed);
            failed_attempts_ = prior_attempts + 1;
            if (::unlinkat(dirfd_, name.c_str(), 0) == 0) --seq_;
            segment_bytes_ += write_raw_line_(STDOUT_FILENO, spdlog::level::warn,
                "[log] cannot move stdout and stderr to " + name + ": " + std::strerror(dup_errno) + "; writing on in " +
                previous);
            return;
        }
        failed_attempts_ = 0;
        {
            spdlog::memory_buf_t footer;
            formatter_->format(
                spdlog::details::log_msg("", spdlog::level::info, "[log] segment continues in " + name), footer);
            owed_footers_.push_back({old_fd, previous, std::string(footer.data(), footer.size()), 0, false});
        }
        segment_ = name;
        segment_bytes_ = header;
        settle_footers_();
        if (!point_link_(name)) {
            symlink_failures_.fetch_add(1, std::memory_order_relaxed);
            segment_bytes_ += write_raw_line_(STDOUT_FILENO, spdlog::level::warn,
                std::string("[log] cannot point ") + kLink + " at " + name + ": " + std::strerror(errno));
        }
        reap_due_.store(true, std::memory_order_relaxed);
    }

    // The symlink, relative, replaced atomically (a temp link renamed over it).
    bool point_link_(const std::string& target) {
        // publish_file's temp naming ("<file>.<pid>.<n>.tmp"), so remove_stale_temps clears one a crash left
        const auto temp = std::string(kLink) + "." + std::to_string(::getpid()) + ".0.tmp";
        ::unlinkat(dirfd_, temp.c_str(), 0);
        if (::symlinkat(target.c_str(), dirfd_, temp.c_str()) != 0) return false;
        if (::renameat(dirfd_, temp.c_str(), dirfd_, kLink) != 0) {
            const int err = errno;
            ::unlinkat(dirfd_, temp.c_str(), 0);
            errno = err;
            return false;
        }
        return true;
    }

    // The oldest closed segments past the budget, removed outside the write lock (an unlink of a large file can
    // take milliseconds; no logging thread waits for it, and reap_oldest_used logs each removal).
    //
    // Never waits: a reap already running (another thread's, or this thread's own, when a removal line it logs
    // rotates the segment) leaves the request pending for the next line.
    void reap_() {
        // (this thread's own reap: a try_lock of a mutex the caller holds is undefined, so it is never made)
        static thread_local bool reaping = false;
        if (reaping) {
            reap_due_.store(true, std::memory_order_relaxed);
            return;
        }
        std::unique_lock<std::mutex> scan(scan_mu_, std::try_to_lock);
        if (!scan.owns_lock()) {
            reap_due_.store(true, std::memory_order_relaxed);
            return;
        }
        reaping = true;
        struct Done { bool& flag; ~Done() { flag = false; } } done{reaping};
        std::string live;
        std::uint64_t live_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            live = segment_;
            live_bytes = segment_bytes_;
        }
        std::vector<UsedFile> closed;
        std::uint64_t total = live_bytes;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
            const auto name = it->path().filename().string();
            if (name == live || !is_segment_name(name)) continue;
            std::error_code size_ec, time_ec;
            const auto bytes = std::filesystem::file_size(it->path(), size_ec);
            const auto mtime = std::filesystem::last_write_time(it->path(), time_ec);
            if (size_ec || time_ec) continue;
            closed.push_back({it->path(), bytes, mtime});
            total += bytes;
        }
        if (keep_bytes_ > 0) {
            const auto cap = keep_bytes_ > live_bytes ? keep_bytes_ - live_bytes : 0;
            const auto removed = reap_oldest_used(closed, cap, "log");
            for (const auto& gone : removed) {
                total -= gone.bytes;
                std::erase_if(closed, [&](const UsedFile& f) { return f.path == gone.path; });
            }
        }
        std::sort(closed.begin(), closed.end(), [](const UsedFile& a, const UsedFile& b) { return a.used < b.used; });
        oldest_ = closed.empty() ? live : closed.front().path.filename().string();
        kept_bytes_.store(total, std::memory_order_relaxed);
        segments_.store(closed.size() + 1, std::memory_order_relaxed);
    }

    const std::filesystem::path dir_;
    const int dirfd_;
    const std::string run_;
    const std::uint64_t keep_bytes_;
    const std::uint64_t segment_cap_;
    const std::string boot_id_;

    mutable std::mutex mu_;                 // the write path: formatter, segment, counters below
    std::unique_ptr<spdlog::formatter> formatter_;
    unsigned seq_ = 0;
    std::string segment_;
    std::uint64_t segment_bytes_ = 0;
    unsigned failed_attempts_ = 0;
    std::uint64_t unreported_lines_ = 0, unreported_bytes_ = 0;
    int last_errno_ = 0;
    std::vector<OwedFooter> owed_footers_;

    mutable std::mutex scan_mu_;            // one reap at a time; oldest_
    std::string oldest_;

    std::atomic<bool> reap_due_{false};
    std::atomic<std::uint64_t> segment_bytes_atomic_{0}, kept_bytes_{0}, segments_{0};
    std::atomic<std::uint64_t> lost_lines_{0}, lost_bytes_{0}, rotation_failures_{0}, symlink_failures_{0};
    std::atomic<std::uint64_t> footer_failures_{0}, footers_owed_{0};
};

std::shared_ptr<SegmentSink>& the_sink() {
    static std::shared_ptr<SegmentSink> sink;
    return sink;
}

}  // namespace

void open(const std::filesystem::path& config_path) {
    if (the_sink()) throw std::logic_error("the log is already open");
    const auto settings = load_log_config(config_path);
    const auto run = utc_stamp(std::time(nullptr));

    std::error_code ec;
    std::filesystem::create_directories(settings.log_dir, ec);
    if (ec) throw std::runtime_error("cannot create log directory " + settings.log_dir + ": " + ec.message());
    const auto dir = std::filesystem::absolute(settings.log_dir, ec);
    if (ec) throw std::runtime_error("cannot resolve log directory " + settings.log_dir + ": " + ec.message());
    const int dirfd = ::open(dir.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
    if (dirfd < 0) throw std::runtime_error("cannot open log directory " + dir.string() + ": " + std::strerror(errno));

    // One process per log directory, before anything in it is touched: a second foxburrowd here would point
    // foxburrowd.log at its own segment and reap the first one's history by its own settings. Held for the
    // process's life (the kernel drops it however the process ends).
    static auto& dir_lock = *new std::optional<FileLock>;
    dir_lock.emplace(dir / "foxburrowd.lock", LOCK_EX | LOCK_NB);
    if (!dir_lock->held()) {
        const int err = dir_lock->error(), pid = dir_lock->holder();
        dir_lock.reset();
        ::close(dirfd);
        throw std::runtime_error(err == EWOULDBLOCK
            ? "the log directory " + dir.string() + " is in use by " +
                  (pid > 0 ? "pid " + std::to_string(pid) : std::string("another process")) +
                  ": another foxburrowd runs here"
            : "cannot lock " + (dir / "foxburrowd.lock").string() + ": " + std::strerror(err));
    }

    // A plain foxburrowd.log (an older engine's single file, appended by its unit) is set aside under a name outside
    // the segment pattern: never read as a segment, never removed. Renamed, never deleted, never written beside.
    std::optional<std::string> legacy;
    std::uint64_t legacy_bytes = 0;
    struct stat st{};
    if (::fstatat(dirfd, kLink, &st, AT_SYMLINK_NOFOLLOW) == 0 && !S_ISLNK(st.st_mode)) {
        legacy_bytes = static_cast<std::uint64_t>(st.st_size);
        // Never over another set-aside log (RENAME_NOREPLACE): a second one of the same second takes a suffix.
        for (int n = 1;; ++n) {
            legacy = "foxburrowd-legacy-" + utc_stamp(st.st_mtime) + (n == 1 ? "" : "-" + std::to_string(n)) + ".log";
            if (::renameat2(dirfd, kLink, dirfd, legacy->c_str(), RENAME_NOREPLACE) == 0) break;
            if (errno != EEXIST || n == 1000) {
                const int err = errno;
                ::close(dirfd);   // (from SegmentSink's construction on it is kept for the process's life)
                throw std::runtime_error("cannot set the old log " + (dir / kLink).string() + " aside as " + *legacy +
                                         ": " + std::strerror(err));
            }
        }
    }

    auto sink = std::make_shared<SegmentSink>(dir, dirfd, run, static_cast<std::uint64_t>(settings.log_keep_gib) << 30);
    // The crash log before the segment takes fds 1 and 2: a failure here is still said on the inherited output.
    if (const int err = crash::open_crash_log((dir / "foxburrowd.crash.log").c_str()); err != 0)
        throw std::runtime_error("cannot open the crash log " + (dir / "foxburrowd.crash.log").string() + ": " +
                                 std::strerror(err));
    sink->start();
    auto logger = std::make_shared<spdlog::logger>("", sink);
    logger->set_level(spdlog::level::from_str(settings.log_level));
    spdlog::set_default_logger(std::move(logger));
    the_sink() = sink;
    remove_stale_temps(dir, std::string(kLink) + ".", "log");   // a symlink temp a crash left

    spdlog::info("[log] {} (run {}, segments of {} MiB, keeping {})", dir.string(), run,
                 (settings.log_keep_gib ? (static_cast<std::uint64_t>(settings.log_keep_gib) << 30) / 32 : kDefaultCap) >> 20,
                 settings.log_keep_gib ? std::to_string(settings.log_keep_gib) + " GiB" : std::string("everything"));
    if (legacy)
        spdlog::warn("[log] the old single log ({} MiB) was set aside as {}: never read as a segment, never removed",
                     legacy_bytes >> 20, *legacy);
    sink->reap_now();
    const auto state = sink->status();
    spdlog::info("[log] history kept: {} MiB in {} segment(s), the oldest {}",
                 state["kept_bytes"].get<std::uint64_t>() >> 20, state["segments"].get<std::uint64_t>(),
                 sink->oldest_kept());
}

nlohmann::json status_json() {
    const auto& sink = the_sink();
    return sink ? sink->status() : nlohmann::json();
}

}  // namespace foxburrow::log
