#pragma once

// Files written whole or not at all, and the housekeeping of the directories that hold them: the one copy
// (safetensors_write, the fp8 calibration files, the fingerprint cache, WeightDiskCache, the plan store).

#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace foxburrow {

// Writes `path` through a temp file of this writer's own, "<path>.<pid>.<n>.tmp", then renames it into
// place: a reader sees the old file or the whole new one, and two writers of one destination each write
// their own inode (a shared "<path>.tmp" let the loser keep writing INTO the winner's published file:
// glucose's two sm_120 cards promoting one checkpoint). `write` fills the stream; a stream left failed, or
// an exception from it, removes the temp. `durable`: the bytes are forced to disk before the rename and the
// directory entry after it (for a file with no checksum of its own). Creates the parent directory.
// Throws std::runtime_error naming the path and the step that failed.
void publish_file(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write, bool durable);

// Removes publish_file's temps in `directory` (names starting with `prefix`) whose writer is gone: a write a
// crash cut short. A temp whose writing process is alive is left (EPERM: alive, another user's; this
// process's own pid is a previous run's). Each removal is logged as "[tag] removed unfinished write <name>".
void remove_stale_temps(const std::filesystem::path& directory, std::string_view prefix, std::string_view tag);

struct UsedFile {
    std::filesystem::path path;
    std::uintmax_t bytes = 0;
    std::filesystem::file_time_type used{};
};
// Deletes the least recently used of `files` until their total is at most `cap` bytes; returns the ones it
// deleted. Each is logged as "[tag] reaped <name> (<n> MiB, least recently used)", then one total line.
// Safe against a concurrent reader: an unlink under an open descriptor keeps the inode.
std::vector<UsedFile> reap_oldest_used(std::vector<UsedFile> files, std::uintmax_t cap, std::string_view tag);

// An flock(2) on `path`, held for the object's life: the one lock file mechanism (the plan store's gc.lock and
// build lock, the card locks). flock belongs to the open description, so two threads of one process exclude
// each other as two processes do, and the kernel drops it when its holder dies however it dies (no stale pid
// file). The file is opened read-only (flock needs no write access; NFS, which does, is retried writable) and
// created only when absent, O_EXCL, mode 0644 whatever the umask: under fs.protected_regular an O_CREAT open of
// another user's file in a sticky directory (/dev/shm) is refused, so a lock file a root process made stays
// usable to every user. O_CLOEXEC: a child exec'd keeps no copy (a lock survives execve). `operation`: LOCK_SH
// or LOCK_EX, with LOCK_NB not to wait.
class FileLock {
public:
    FileLock(const std::filesystem::path& path, int operation);
    ~FileLock();
    FileLock(FileLock&& other) noexcept;
    FileLock& operator=(FileLock&&) = delete;
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    bool held() const noexcept { return fd_ >= 0; }
    int error() const noexcept { return error_; }   // errno of the failed open or flock (EWOULDBLOCK: held)
    // The pid holding a conflicting lock on this file, from /proc/locks (0 when none is listed): who to name
    // when an LOCK_NB take fails.
    int holder() const;
    // Whether `path` still names the locked file: false once another process removed or replaced it (a lock
    // on an unlinked inode excludes no one who opens the path afresh). Lock, then verify.
    bool current() const;

private:
    std::filesystem::path path_;
    int fd_ = -1;
    int error_ = 0;
};

}  // namespace foxburrow
