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

}  // namespace foxburrow
