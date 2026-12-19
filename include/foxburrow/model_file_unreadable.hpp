#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <system_error>

namespace foxburrow {

// A MODEL FILE THE BURROW CANNOT OPEN OR READ (gone since it was found, no permission, an I/O error): it is
// not ready here, whatever the registry last said. Its message starts with kModelFileUnreadable, which
// classify_error maps to ModelNotFound (the bot sends the job to a burrow that has the file ready, or ends it
// as one no burrow has), and the registry is told through the hook, so it withdraws the file until a read of
// it succeeds again (the sweep retries a read that failed with no defect).
inline constexpr std::string_view kModelFileUnreadable = "model file unreadable: ";

class ModelFileUnreadable : public std::system_error {
public:
    ModelFileUnreadable(int err, std::filesystem::path path, const std::string& what)
        : std::system_error(err, std::generic_category(), what), path_(std::move(path)) {}
    const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

// The registry's hook (one at a time; an empty function clears it). Called on the failing thread with no lock
// of the thrower's held; it must only queue the path.
void set_model_file_unreadable_hook(std::function<void(const std::filesystem::path&)> hook);

// Tells the hook, then throws ModelFileUnreadable for `op` ("open", "pread") of `path` with `err`.
[[noreturn]] void throw_model_file_unreadable(int err, const std::filesystem::path& path, std::string_view op);

}  // namespace foxburrow
