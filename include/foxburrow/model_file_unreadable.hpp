#pragma once

#include <cerrno>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "foxburrow/failure.hpp"
#include "foxburrow/versioned_file_cache.hpp"

namespace foxburrow {

// A MODEL FILE THE BURROW CANNOT OPEN OR READ (gone since it was found, no permission, an I/O error): it is
// not ready here, whatever the registry last said. Its type is its reason (ModelFileUnreadable, wire
// model_not_found: the bot sends the job to a burrow that has the file ready, or ends it as one no burrow
// has); its message starts with kModelFileUnreadable for the logs. The path joins the unreadable list, which
// the registry's watcher takes and withdraws (until a read of it succeeds again: the sweep reads a file that
// failed with no defect again).
inline constexpr std::string_view kModelFileUnreadable = "model file unreadable: ";

class ModelFileUnreadable : public std::system_error {
public:
    // (`operation`: "op(path)"; the message is kModelFileUnreadable + operation + the errno's words)
    ModelFileUnreadable(int err, std::filesystem::path path, std::string operation)
        : std::system_error(err, std::generic_category(), std::string(kModelFileUnreadable) + operation),
          path_(std::move(path)), operation_(std::move(operation)) {}
    const std::filesystem::path& path() const noexcept { return path_; }
    const std::string& operation() const noexcept { return operation_; }

private:
    std::filesystem::path path_;
    std::string operation_;
};

// An errno of the MACHINE, not of the file (descriptors or memory run out, a call interrupted): a failure of
// a moment that says nothing of the file, so never "not ready here" (prod 2026-08-16: descriptors ran out and
// every job failed "Too many open files"; read as a file's failure, every model would have been withdrawn).
constexpr bool machine_errno(int err) noexcept {
    return err == EMFILE || err == ENFILE || err == ENOMEM || err == ENOBUFS || err == EINTR || err == EAGAIN;
}

// THE ONE THROW of a failed open or read of a model file (`op`: "open", "pread", "stat"): with an errno of the
// file, the path joins the unreadable list and ModelFileUnreadable is thrown; with one of the machine, HostFull
// ("op(path): <errno's words>"): the host's resources, never the file's.
[[noreturn]] void throw_model_file_error(int err, const std::filesystem::path& path, std::string_view op);
// A model file replaced or cut short while it was read (its version moved, a read came back short): the path
// joins the unreadable list (the watcher judges it by its version) and ModelFileChanged is thrown.
[[noreturn]] void throw_model_file_changed(const std::filesystem::path& path, const std::string& message);

// One entry of the unreadable list: the path, and whether a READ of it failed (it opened: the file there may
// open again and still not read, so the taker judges it by its version, not by an open).
struct UnreadableFile {
    std::filesystem::path path;
    bool read_failed = false;
};

// Takes the unreadable list (each path once, however many reads of it failed; a failed read outranks a
// failed open), leaving it empty. The registry's watcher, the one taker.
std::vector<UnreadableFile> take_model_files_unreadable();

// THE ONE VERSION CHECK of a model file being read: its version now at its path, or, when it cannot be had (gone
// from its path, no permission), the typed failure (throw_model_file_error "stat") with the stat's own errno.
std::optional<FileVersion> model_file_version_now(const std::filesystem::path& path);
// The same of a file already open (`fd`, opened from `path`): its version now, or, when its fstat fails or it is
// not a regular file, the typed failure ("stat", the errno; EIO where none is set), never read as "changed".
FileVersion descriptor_version_now(int fd, const std::filesystem::path& path);

// READS OR WRITES ONE OF THE BURROW'S OWN FILES (a training's committed state, its checkpoints and export)
// through the model-file readers and the writer: a failure is that work's, OwnFileFailed. Where it reaches the
// job (the resume's reads, the export's write), a retry here may get past it (retried and charged, the state
// being here). Never "a model this burrow lacks" (which would end the training and release its dataset and
// state), and never the disk's DiskWriteFailed (a capacity bounce, uncharged, to a burrow that has none of the
// run's state). (The committed state's write runs on the saver thread, which logs a failure under this reason
// and goes on: the last state written stays the one a resume picks up.)
template <class Access>
auto own_file(Access&& access) -> decltype(access()) {
    try {
        return std::forward<Access>(access)();
    } catch (const ModelFileUnreadable& unreadable) {
        throw JobFailure(ErrorReason::OwnFileFailed, std::system_error(unreadable.code(),
                                                                       unreadable.operation()).what());
    } catch (const JobFailure& failure) {
        // (a model reason the readers gave it, or the writer's disk refusal)
        const auto reason = failure.reason();
        if (reason != ErrorReason::ModelUnusable && reason != ErrorReason::ModelFileUnreadable
            && reason != ErrorReason::ModelFileChanged && reason != ErrorReason::DiskWriteFailed)
            throw;
        throw JobFailure(ErrorReason::OwnFileFailed, failure.what());
    } catch (const std::filesystem::filesystem_error& error) {
        // (its directory made or its file published: the same work's file)
        throw JobFailure(ErrorReason::OwnFileFailed, error.what());
    }
}

}  // namespace foxburrow
