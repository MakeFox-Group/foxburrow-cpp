#pragma once

// The engine's log (plan 8.4): segments rotated by size with a kept history,
// searchable by run.
//
// <log_dir>/foxburrowd-<RUN>-<SEQ>.log, RUN the process start in UTC
// (YYYYmmddTHHMMSSZ), SEQ from 0001 up within the run; <log_dir>/foxburrowd.log
// is a relative symlink to the live segment; <log_dir>/foxburrowd.crash.log is
// the crash log (never rotated, never reaped: it outlives log retention).
//
// The live segment's only descriptors are fds 1 and 2: every spdlog line is one
// write(2) to fd 1, and every raw writer to fd 2 (libtorch, the CUDA driver,
// the crash handler) follows each rotation through dup2. A segment is closed at
// [server] log_keep_gib / 32 and the oldest closed segments are removed past
// log_keep_gib. A line that cannot be written is counted and reported in the
// log once writing works again, and in status: never lost silently.
//
// The reader of these files is tools/testset/daemon_log.py (one reader).

#include <nlohmann/json.hpp>

#include <filesystem>

namespace foxburrow::log {

// Opens the log from the INI's [server] log_level, log_dir and log_keep_gib
// (load_log_config): renames a plain foxburrowd.log left by an older engine to
// foxburrowd-legacy-<its mtime>.log, opens the run's first segment, points
// fds 1 and 2 and the symlink at it, opens the crash log beside it, and makes
// the segment sink spdlog's default logger with the one pattern and the level.
// Throws std::runtime_error with the reason on any failure, always before
// fds 1 and 2 move: there is no fallback to the inherited output (main exits 2
// with the reason on it: the journal under systemd).
void open(const std::filesystem::path& config_path);

// The log's state for GET /api/v1/status: dir, run, segment, segment_bytes,
// kept_bytes, keep_bytes, segments, lost_lines, lost_bytes, rotation_failures,
// symlink_failures, footer_failures, footers_owed. Null before open().
nlohmann::json status_json();

}  // namespace foxburrow::log
