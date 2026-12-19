#include "foxburrow/card_lock.hpp"

#include "foxburrow/file_publish.hpp"   // FileLock: the one lock file mechanism

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>

#include <cerrno>   // (and glibc's program_invocation_short_name)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace foxburrow {

// ---------------------------------------------------------------------------
// CUDA UUID lookup. Format the 16 raw bytes the same way nvidia-smi -L does:
//   GPU-XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX
// ---------------------------------------------------------------------------

std::string cuda_device_uuid(int device_index) {
    // CUDA 13 removed the standalone `cudaDeviceGetUuid` runtime call; the
    // canonical 16-byte UUID still lives in cudaDeviceProp::uuid.
    cudaDeviceProp prop{};
    auto err = cudaGetDeviceProperties(&prop, device_index);
    if (err != cudaSuccess) {
        // (device discovery at boot, never a job's: vmm_check builds this file without libtorch)
        throw std::runtime_error(std::string("cudaGetDeviceProperties: ") + cudaGetErrorString(err));
    }
    const cudaUUID_t& u = prop.uuid;
    auto hex2 = [](unsigned char b) {
        static const char* h = "0123456789abcdef";
        std::string s(2, ' ');
        s[0] = h[(b >> 4) & 0xF];
        s[1] = h[b & 0xF];
        return s;
    };
    std::ostringstream os;
    os << "GPU-";
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(u.bytes);
    static const int section_sizes[] = {4, 2, 2, 2, 6};
    int idx = 0;
    for (int si = 0; si < 5; ++si) {
        if (si > 0) os << '-';
        for (int j = 0; j < section_sizes[si]; ++j) {
            os << hex2(bytes[idx++]);
        }
    }
    return os.str();
}

namespace {

// Why a card's lock file cannot be locked (other than another holder): the file's type, owner and mode, so the
// operator sees what to remove (the file holds no state; removing it while no process runs is always safe).
std::string unlockable(const std::filesystem::path& path, int error) {
    std::string why = std::strerror(error);
    struct stat st{};
    // (removing is the remedy only for a file this process cannot open or lock as it is)
    if ((error == EACCES || error == EPERM || error == ELOOP || error == EINVAL) && ::lstat(path.c_str(), &st) == 0) {
        char mode[8];
        std::snprintf(mode, sizeof mode, "%04o", static_cast<unsigned>(st.st_mode & 07777));
        why += std::string("; it is ") + (S_ISLNK(st.st_mode) ? "a symlink" : S_ISREG(st.st_mode) ? "a file" : "not a file") +
               " owned by uid " + std::to_string(st.st_uid) + ", mode " + mode +
               ": remove it when no foxburrow process runs (it holds no state)";
    }
    return why;
}

}  // namespace

void hold_card(int device_index) {
    struct Held {
        std::string uuid;
        FileLock lock;
    };
    static std::mutex mu;
    static auto& held = *new std::map<int, Held>;   // (never destroyed: held until the process ends)
    std::lock_guard guard(mu);
    if (const auto it = held.find(device_index); it != held.end()) {
        if (it->second.lock.current()) return;
        // (the old lock is kept until the new one is taken: it excludes no one who opens the path afresh, but a
        // process that opened the old file before its removal still waits on it)
        spdlog::error("[card-lock] cuda:{} ({}): its lock file was removed or replaced while this process held it; "
                      "until now another process could take the card. Taking the new file",
                      device_index, it->second.uuid);
    }
    const auto uuid = cuda_device_uuid(device_index);
    const auto card = "cuda:" + std::to_string(device_index) + " (" + uuid + ")";
    const std::filesystem::path path = "/dev/shm/foxburrow-card-" + uuid + ".lock";
    // Lock, then verify: a lock taken on a file removed or replaced between the open and the flock excludes no one.
    for (int attempt = 0;; ++attempt) {
        FileLock lock(path, LOCK_EX | LOCK_NB);
        if (lock.held()) {
            if (lock.current()) {
                held.erase(device_index);
                held.emplace(device_index, Held{uuid, std::move(lock)});
                return;
            }
            if (attempt < 7) continue;
            throw std::runtime_error(card + ": its lock file " + path.string() + " keeps being replaced");
        }
        if (lock.error() != EWOULDBLOCK)
            throw std::runtime_error(card + ": cannot lock " + path.string() + ": " + unlockable(path, lock.error()));
        std::string who = "another process";
        if (const int pid = lock.holder(); pid > 0) {
            std::string cmd;
            std::ifstream cmdline("/proc/" + std::to_string(pid) + "/cmdline");
            std::getline(cmdline, cmd, '\0');
            who = "pid " + std::to_string(pid) + (cmd.empty() ? "" : " (" + cmd + ")");
        }
        throw std::runtime_error(card + " is held by " + who + ": one process per card, so no context and no carve "
                                 "here (" + path.string() + ")");
    }
}

void hold_card_for_tool(int device_index) {
    try {
        hold_card(device_index);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", program_invocation_short_name, e.what());
        std::exit(2);
    }
}

}  // namespace foxburrow
