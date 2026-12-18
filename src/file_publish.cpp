#include "foxburrow/file_publish.hpp"

#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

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
        if (!out) throw std::runtime_error("cannot open " + temp.string());
        write(out);
        out.flush();
        if (!out) throw std::runtime_error("short write to " + temp.string());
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
        throw std::runtime_error("could not force " + temp.string() + " to disk");
    }
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        discard();
        throw std::runtime_error("renaming " + temp.string() + " to " + path.string() + " failed: " + ec.message());
    }
    if (durable && path.has_parent_path() && !sync_path(path.parent_path(), O_RDONLY | O_DIRECTORY))
        throw std::runtime_error("could not force the directory of " + path.string() + " to disk");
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

}  // namespace foxburrow
