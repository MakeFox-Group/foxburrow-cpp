#include "foxburrow/file_publish.hpp"

#include "foxburrow/failure.hpp"

#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace foxburrow {

void publish_file(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write, bool durable) {
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    static std::atomic<std::uint64_t> sequence{0};
    const auto temp = std::filesystem::path(path.string() + "." + std::to_string(static_cast<long>(::getpid())) + "." +
                                            std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    const auto discard = [&] {
        std::error_code removed;
        std::filesystem::remove(temp, removed);
    };
    try {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) throw JobFailure(ErrorReason::DiskWriteFailed, "cannot open " + temp.string());
        write(out);
        out.flush();
        if (!out) throw JobFailure(ErrorReason::DiskWriteFailed, "short write to " + temp.string());
    } catch (...) {
        discard();
        throw;
    }
    // Forced to disk through a descriptor of its own (the stream has none to offer): the file's bytes before
    // the rename, the directory's entry after.
    const auto sync_path = [](const std::filesystem::path& what, int flags) {
        const int fd = ::open(what.c_str(), flags | O_CLOEXEC);
        if (fd < 0) return false;
        const bool synced = ::fsync(fd) == 0;
        ::close(fd);
        return synced;
    };
    if (durable && !sync_path(temp, O_RDONLY)) {
        discard();
        throw JobFailure(ErrorReason::DiskWriteFailed, "could not force " + temp.string() + " to disk");
    }
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        discard();
        throw JobFailure(ErrorReason::DiskWriteFailed,
                         "renaming " + temp.string() + " to " + path.string() + " failed: " + ec.message());
    }
    if (durable && path.has_parent_path() && !sync_path(path.parent_path(), O_RDONLY | O_DIRECTORY))
        throw JobFailure(ErrorReason::DiskWriteFailed,
                         "could not force the directory of " + path.string() + " to disk");
}

void remove_stale_temps(const std::filesystem::path& directory, std::string_view prefix, std::string_view tag) {
    std::error_code ec;
    if (directory.empty() || !std::filesystem::is_directory(directory, ec)) return;
    // (a directory that stops listing ends the sweep: what is left is removed at the next start)
    for (auto it = std::filesystem::directory_iterator(directory, ec); !ec && it != std::filesystem::directory_iterator();
         it.increment(ec)) {
        const auto& entry = *it;
        const auto name = entry.path().filename().string();
        if (name.rfind(prefix, 0) != 0 || entry.path().extension() != ".tmp") continue;
        // <file>.<pid>.<n>.tmp
        const auto before_tmp = name.size() - 4;
        const auto n_dot = name.rfind('.', before_tmp - 1);
        const auto pid_dot = n_dot == std::string::npos || n_dot == 0 ? std::string::npos : name.rfind('.', n_dot - 1);
        const long pid = pid_dot == std::string::npos ? 0 : std::strtol(name.c_str() + pid_dot + 1, nullptr, 10);
        if (pid > 0 && pid != ::getpid() && (::kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM)) continue;
        std::error_code removed;
        if (std::filesystem::remove(entry.path(), removed)) spdlog::info("[{}] removed unfinished write {}", tag, name);
    }
}

std::vector<UsedFile> reap_oldest_used(std::vector<UsedFile> files, std::uintmax_t cap, std::string_view tag) {
    std::uintmax_t total = 0;
    for (const auto& f : files) total += f.bytes;
    std::vector<UsedFile> reaped;
    if (total <= cap) return reaped;
    std::sort(files.begin(), files.end(), [](const UsedFile& a, const UsedFile& b) { return a.used < b.used; });
    std::uintmax_t freed = 0;
    for (auto& f : files) {
        if (total - freed <= cap) break;
        std::error_code ec;
        if (!std::filesystem::remove(f.path, ec) || ec) continue;
        freed += f.bytes;
        spdlog::info("[{}] reaped {} ({} MiB, least recently used)", tag, f.path.filename().string(), f.bytes >> 20);
        reaped.push_back(std::move(f));
    }
    if (!reaped.empty())
        spdlog::info("[{}] cache {} MiB after reaping {} entr{} (cap {} MiB)", tag, (total - freed) >> 20, reaped.size(),
                     reaped.size() == 1 ? "y" : "ies", cap >> 20);
    return reaped;
}

FileLock::FileLock(const std::filesystem::path& path, int operation) : path_(path) {
    // Open without O_CREAT first (fs.protected_regular, above); create only when absent, and when another
    // process creates it between the two, open what it made.
    for (int attempt = 0; attempt < 8 && fd_ < 0; ++attempt) {
        // (O_NONBLOCK: a FIFO planted at the path would block a read-only open until a writer came; flock's own
        // waiting is LOCK_NB's, unaffected)
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (fd_ >= 0 || errno != ENOENT) break;
        fd_ = ::open(path.c_str(), O_RDONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0644);
        // 0644 whatever the creator's umask: a file a umask-077 process made would refuse every other user. A
        // filesystem that refuses chmod is said; this process's lock works either way.
        if (fd_ >= 0 && ::fchmod(fd_, 0644) != 0) {
            const int err = errno;
            spdlog::warn("[lock] cannot make {} readable by every user ({}): another user's process cannot lock it",
                         path.string(), std::strerror(err));
        }
        if (fd_ < 0 && errno != EEXIST) break;
    }
    if (fd_ < 0) {
        error_ = errno;
        return;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {   // (only a regular file is a lock file)
        error_ = EINVAL;
        ::close(fd_);
        fd_ = -1;
        return;
    }
    int locked = ::flock(fd_, operation);
    if (locked != 0 && errno == EBADF) {
        // (NFS emulates flock with a byte-range lock, which needs the file open for writing to lock exclusively)
        const int writable = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (writable >= 0) {
            ::close(fd_);
            fd_ = writable;
            locked = ::flock(fd_, operation);
        }
    }
    if (locked != 0) {
        error_ = errno;
        ::close(fd_);
        fd_ = -1;
    }
}

FileLock::~FileLock() {
    if (fd_ >= 0) ::close(fd_);
}

FileLock::FileLock(FileLock&& other) noexcept
    : path_(std::move(other.path_)), fd_(std::exchange(other.fd_, -1)), error_(other.error_) {}

bool FileLock::current() const {
    struct stat held{}, named{};
    return fd_ >= 0 && ::fstat(fd_, &held) == 0 && ::stat(path_.c_str(), &named) == 0 && held.st_dev == named.st_dev &&
           held.st_ino == named.st_ino;
}

int FileLock::holder() const {
    struct stat st{};
    if (::stat(path_.c_str(), &st) != 0) return 0;
    // "1: FLOCK  ADVISORY  WRITE 4242 00:1a:9876 0 EOF" (proc(5)); a waiter's line carries "->" after the
    // ordinal and is skipped: it holds nothing.
    std::ifstream locks("/proc/locks");
    std::string line;
    while (std::getline(locks, line)) {
        std::istringstream fields(line);
        std::string ordinal, kind, mode, access, id;
        int pid = 0;
        if (!(fields >> ordinal >> kind) || kind == "->") continue;
        if (!(fields >> mode >> access >> pid >> id)) continue;
        unsigned major = 0, minor = 0;
        unsigned long long inode = 0;
        if (std::sscanf(id.c_str(), "%x:%x:%llu", &major, &minor, &inode) != 3) continue;
        if (inode == st.st_ino && major == ::major(st.st_dev) && minor == ::minor(st.st_dev) && pid != ::getpid())
            return pid;
    }
    return 0;
}

}  // namespace foxburrow
