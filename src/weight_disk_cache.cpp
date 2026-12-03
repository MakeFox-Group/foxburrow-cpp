#include "foxburrow/weight_disk_cache.hpp"

#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/weights.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <optional>
#include <thread>

#include <unistd.h>

namespace foxburrow {

namespace {

// Keep the filename to the parts that identify the CONTENT, and keep it
// filesystem-safe without inventing a second escaping scheme: everything in the
// key is already hex, a short family word, an int, or a fingerprint of the form
// "pc=0,ffn=1". Only the fingerprint has characters worth replacing.
std::string safe(std::string s) {
    for (char& c : s)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_'))
            c = '_';
    return s;
}

// The metadata keys a cache file carries about its own identity. Written on
// save, checked on load.
constexpr const char* kIdentityKeys[] = {"fb_magic", "fb_version", "fb_content", "fb_variant", "fb_policy"};

}  // namespace

WeightDiskCache::WeightDiskCache(std::string tag, std::string magic, std::string version, bool durable)
    : tag_(std::move(tag)), magic_(std::move(magic)), version_(std::move(version)), durable_(durable) {}

void WeightDiskCache::set_dir(std::filesystem::path dir) {
    std::lock_guard lock(mu_);
    dir_ = std::move(dir);
}

std::filesystem::path WeightDiskCache::dir() const {
    std::lock_guard lock(mu_);
    return dir_;
}

bool WeightDiskCache::enabled() const {
    std::lock_guard lock(mu_);
    return enabled_;
}

std::size_t WeightDiskCache::budget() const {
    std::lock_guard lock(mu_);
    return budget_;
}

// Every entry this cache owns. Only files matching its own naming rule -- the
// cache directory is shared with the other caches, the calibration files and
// the band hints, and a reaper that swept the whole directory would delete
// those too.
std::vector<WeightDiskCache::Entry> WeightDiskCache::scan_entries() const {
    std::vector<Entry> v;
    const auto d = dir();
    std::error_code ec;
    if (d.empty() || !std::filesystem::is_directory(d, ec)) return v;
    const auto prefix = tag_ + "-";
    for (const auto& de : std::filesystem::directory_iterator(d, ec)) {
        const auto name = de.path().filename().string();
        if (name.rfind(prefix, 0) != 0) continue;
        if (de.path().extension() != ".safetensors") continue;
        std::error_code e2;
        const auto sz = std::filesystem::file_size(de.path(), e2);
        if (e2) continue;
        const auto tm = std::filesystem::last_write_time(de.path(), e2);
        if (e2) continue;
        v.push_back({de.path(), sz, tm});
    }
    return v;
}

void WeightDiskCache::index(const std::filesystem::path& path, const Metadata& extra) {
    std::lock_guard lock(mu_);
    index_[path.filename().string()] = extra;
}

void WeightDiskCache::unindex(const std::filesystem::path& path) {
    std::lock_guard lock(mu_);
    index_.erase(path.filename().string());
}

// A file's own `extra` metadata, from its header alone (no tensor is read); empty
// when the header cannot be read or is not this cache's magic and version (and,
// with `id`, not that entry's).
std::optional<WeightDiskCache::Metadata> WeightDiskCache::described(const std::filesystem::path& path,
                                                                    const Id* id) const {
    try {
        const auto header = SafetensorsFile::open_header(path);
        const auto& metadata = header->metadata();
        const auto has = [&](const char* key, const std::string& value) {
            const auto item = metadata.find(key);
            return item != metadata.end() && item->second == value;
        };
        if (id ? !identity_matches(metadata, *id) : (!has("fb_magic", magic_) || !has("fb_version", version_)))
            return std::nullopt;
        Metadata extra;
        for (const auto& [key, value] : metadata)
            if (std::none_of(std::begin(kIdentityKeys), std::end(kIdentityKeys),
                             [&](const char* identity) { return key == identity; }))
                extra.emplace(key, value);
        return extra;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

void WeightDiskCache::configure(bool on, std::size_t budget_bytes) {
    {
        std::lock_guard lock(mu_);
        enabled_ = on;
        budget_ = budget_bytes;
        index_.clear();
    }
    if (!on) return;
    // A write a crash cut short leaves "<entry>.<pid>.<n>.tmp" (safetensors_write),
    // which is no entry and so outside the budget: removed here unless the
    // process that was writing it is alive (EPERM: alive, another user's; this
    // process's own pid is a previous run's).
    const auto d = dir();
    std::error_code ec;
    if (!d.empty() && std::filesystem::is_directory(d, ec)) {
        const auto prefix = tag_ + "-";
        for (const auto& de : std::filesystem::directory_iterator(d, ec)) {
            const auto name = de.path().filename().string();
            if (name.rfind(prefix, 0) != 0 || de.path().extension() != ".tmp") continue;
            // <entry>.safetensors.<pid>.<n>.tmp
            const auto marker = name.find(".safetensors.");
            const long pid = marker == std::string::npos
                ? 0 : std::strtol(name.c_str() + marker + 13, nullptr, 10);
            if (pid > 0 && pid != ::getpid() && (::kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM)) continue;
            std::error_code removed;
            if (std::filesystem::remove(de.path(), removed))
                spdlog::info("[{}] removed unfinished write {}", tag_, name);
        }
    }
    // What is already there: an entry of another magic or version is left out of
    // the index, and is removed when it is asked for.
    for (const auto& entry : scan_entries()) {
        if (const auto extra = described(entry.path, nullptr)) index(entry.path, *extra);
        else spdlog::warn("[{}] {} is not an entry of this cache's version: not indexed", tag_,
                          entry.path.filename().string());
    }
}

std::pair<std::size_t, std::size_t> WeightDiskCache::usage() const {
    const auto v = scan_entries();
    std::size_t total = 0;
    for (const auto& e : v) total += e.bytes;
    return {total, v.size()};
}

std::filesystem::path WeightDiskCache::path_of(const Id& id) const {
    const auto d = dir();
    if (d.empty()) return {};
    std::string stem = tag_ + "-" + safe(id.content);
    if (!id.variant.empty()) stem += "-" + safe(id.variant);
    if (!id.policy.empty()) stem += "-" + safe(id.policy);
    return d / (stem + ".safetensors");
}

bool WeightDiskCache::touch(const Id& id) const {
    if (!enabled()) return false;
    const auto p = path_of(id);
    std::error_code ec;
    if (p.empty() || !std::filesystem::exists(p, ec)) return false;
    std::filesystem::last_write_time(p, std::filesystem::file_time_type::clock::now(), ec);
    return true;
}

// Bring the directory under budget, oldest-used first. Called after a save, with
// no lock held: deletion is safe against a concurrent reader because
// SafetensorsFile::open reads the whole file and closes its fd inside open(),
// and on POSIX an unlink under an open fd keeps the inode alive regardless.
void WeightDiskCache::reap() {
    const std::size_t cap = budget();
    if (cap == 0) return;                       // enabled, no limit
    auto v = scan_entries();
    std::size_t total = 0;
    for (const auto& e : v) total += e.bytes;
    if (total <= cap) return;
    std::sort(v.begin(), v.end(),
              [](const Entry& a, const Entry& b) { return a.used < b.used; });
    std::size_t freed = 0, n = 0;
    for (const auto& e : v) {
        if (total - freed <= cap) break;
        std::error_code ec;
        const auto sz = e.bytes;
        if (!std::filesystem::remove(e.path, ec) || ec) continue;
        unindex(e.path);
        freed += sz;
        ++n;
        spdlog::info("[{}] reaped {} ({} MiB, least recently used)", tag_,
                     e.path.filename().string(), sz >> 20);
    }
    if (n) {
        spdlog::info("[{}] cache {} MiB after reaping {} entr{} (cap {} MiB)", tag_,
                     (total - freed) >> 20, n, n == 1 ? "y" : "ies", cap >> 20);
    }
}

bool WeightDiskCache::identity_matches(const std::unordered_map<std::string, std::string>& metadata,
                                       const Id& id) const {
    const auto matches = [&](const char* name, const std::string& value) {
        const auto item = metadata.find(name);
        return item != metadata.end() && item->second == value;
    };
    return matches("fb_magic", magic_) && matches("fb_version", version_) &&
           matches("fb_content", id.content) && matches("fb_variant", id.variant) &&
           matches("fb_policy", id.policy);
}

std::shared_ptr<const Weights> WeightDiskCache::load(const Id& id, const std::string& label,
                                                     const std::string& prefix, c10::ScalarType dtype,
                                                     const Allocate& allocate) {
    if (!enabled()) return nullptr;
    const auto p = path_of(id);
    if (p.empty()) return nullptr;
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    try {
        std::optional<ModelLoaderGate::Token> gate;
        // IDENTITY IS CHECKED FROM THE FILE, NOT THE NAME, and before any tensor
        // storage is allocated or read: a mismatch is a miss, never a load.
        auto f = SafetensorsFile::open_selected(p, {""}, std::nullopt,
            [&](const SafetensorsFile& header, std::size_t bytes) {
                if (!identity_matches(header.metadata(), id))
                    throw std::runtime_error("cache identity mismatch");
                auto storage = allocate(bytes);
                gate.emplace(model_loader_gate().acquire());
                return storage;
            });
        gate.reset();

        const auto keys = f->keys();
        if (keys.empty()) throw std::runtime_error("holds no tensors");

        auto w = std::make_shared<Weights>(label, prefix, dtype, /*home_node=*/-1);
        w->retain_storage(f->storage());
        for (const auto& key : keys) w->insert(key, f->materialize(key));
        w->finalize();

        // TOUCH IT. mtime is what the reaper sorts on, so without this the cache
        // is FIFO by write time and would evict the entry it serves most often
        // simply because it was created first.
        std::error_code te;
        std::filesystem::last_write_time(
            p, std::filesystem::file_time_type::clock::now(), te);

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[{}] HIT {} — {} tensors, {} MiB, {} ms", tag_, p.filename().string(),
                     keys.size(), w->bytes() >> 20, ms);
        return w;
    } catch (const HostCapacityUnavailable&) {
        throw;
    } catch (const std::logic_error&) {
        // Not the file's: a fault of the caller's accounting (the storage it
        // funded does not hold the entry). Never turned into a quiet miss.
        throw;
    } catch (const std::exception& e) {
        // A CORRUPT ENTRY COSTS A SLOW LOAD, NEVER A FAILED ONE. Anything at all
        // wrong with the file -- another version, truncated, wrong dtype,
        // unreadable -- is a miss, and the file is removed: left in place it would
        // be a miss on every load and block its own rewrite (save() does not write
        // over an entry that is there).
        discard(id, std::string("unusable (") + e.what() + ")");
        return nullptr;
    }
}

namespace {
// Claims a destination for the calling thread, releases it on any exit path.
class SaveSlot {
public:
    SaveSlot(std::mutex& mu, std::condition_variable& cv, std::set<std::string>& inflight, int& active,
             std::string key)
        : mu_(mu), cv_(cv), inflight_(inflight), active_(active), key_(std::move(key)) {
        std::lock_guard lock(mu_);
        held_ = inflight_.insert(key_).second;
        if (held_) ++active_;
    }
    ~SaveSlot() {
        if (!held_) return;
        {
            std::lock_guard lock(mu_);
            inflight_.erase(key_);
            --active_;
        }
        cv_.notify_all();
    }
    SaveSlot(const SaveSlot&) = delete;
    SaveSlot& operator=(const SaveSlot&) = delete;
    [[nodiscard]] bool held() const noexcept { return held_; }
private:
    std::mutex& mu_;
    std::condition_variable& cv_;
    std::set<std::string>& inflight_;
    int& active_;
    std::string key_;
    bool held_ = false;
};
}  // namespace

void WeightDiskCache::drain() {
    std::unique_lock lock(save_mu_);
    if (active_ == 0) return;
    spdlog::info("[{}] waiting for {} background cache write claim(s) (thread + slot each)", tag_, active_);
    save_cv_.wait(lock, [&] { return active_ == 0; });
}

bool WeightDiskCache::take_turned_away(const Id& id) {
    const auto p = path_of(id);
    std::lock_guard lock(save_mu_);
    return turned_away_.erase(p.string()) > 0;
}

bool WeightDiskCache::save_async(const Id& id, std::function<Tensors()> tensors, Metadata extra) {
    if (!tensors || !enabled()) return false;
    // The thread, its exception net and the shutdown accounting all live here so
    // no call site has to remember them. catch(...) and not just
    // catch(std::exception): an uncaught throw on a detached thread terminates
    // the daemon.
    // COUNT THE THREAD FROM HERE, not from inside it: drain() waits on active_,
    // and a thread that had been spawned but not yet reached its SaveSlot claim
    // was invisible to it, so shutdown could return with a multi-GB write still
    // in flight.
    {
        std::lock_guard lock(save_mu_);
        const auto key = path_of(id).string();
        // Each pending write holds its weights: bounded, never a queue of them.
        // (active_ counts a writing thread twice, once for itself and once for
        // its slot: the bound is on threads.)
        if (pending_threads_ >= kMaxPending) {
            turned_away_.insert(key);
            spdlog::warn("[{}] {} background write(s) pending: {} not cached now, offered again on its next use",
                         tag_, pending_threads_, std::filesystem::path(key).filename().string());
            return false;
        }
        turned_away_.erase(key);
        ++active_;
        ++pending_threads_;
    }
    const auto uncount = [this] {
        { std::lock_guard lock(save_mu_); --active_; --pending_threads_; }
        save_cv_.notify_all();
    };
    try {
        std::thread([this, id, uncount, tensors = std::move(tensors), extra = std::move(extra)]() mutable {
            struct Uncount {
                std::function<void()> run;
                ~Uncount() { run(); }
            } guard{uncount};
            try {
                save(id, tensors(), extra);
            } catch (const std::exception& e) {
                spdlog::warn("[{}] background save failed: {}", tag_, e.what());
            } catch (...) {
                spdlog::warn("[{}] background save failed: unknown exception", tag_);
            }
            tensors = nullptr;   // (what it held is let go before the count drops)
        }).detach();
    } catch (const std::exception& e) {
        // Thread creation failed: undo the count or drain() waits forever.
        uncount();
        spdlog::warn("[{}] could not start background save thread: {}", tag_, e.what());
        return false;
    }
    return true;
}

bool WeightDiskCache::save(const Id& id, const Tensors& tensors, const Metadata& extra) {
    if (!enabled()) return false;
    const auto p = path_of(id);
    if (p.empty()) return false;
    std::error_code ec;
    if (std::filesystem::exists(p, ec)) {
        // Already cached -- when it is this entry. (Indexed by what the FILE says of
        // itself: it may have been written by another burrow sharing the directory.)
        // A file of that name that is not this entry is removed and written anew.
        if (const auto there = described(p, &id)) {
            index(p, *there);
            return true;
        }
        discard(id, "is not the entry its name says");
    }

    // Claim it. A losing thread returns immediately rather than writing the same
    // gigabytes a second time into a scratch file it would then rename over the
    // winner's.
    SaveSlot slot(save_mu_, save_cv_, inflight_, active_, p.string());
    if (!slot.held()) return true;
    // Re-check under the claim: the winner may have finished between the exists()
    // above and the claim being granted.
    if (std::filesystem::exists(p, ec)) return true;

    if (tensors.empty()) return false;
    std::size_t bytes = 0;
    for (const auto& [key, tensor] : tensors) bytes += tensor.nbytes();

    Metadata md = extra;
    md["fb_magic"] = magic_;
    md["fb_version"] = version_;
    md["fb_content"] = id.content;
    md["fb_variant"] = id.variant;
    md["fb_policy"] = id.policy;

    const auto t0 = std::chrono::steady_clock::now();
    try {
        safetensors_write(p, tensors, md, durable_);
    } catch (const std::exception& e) {
        // Best effort by design: a full disk or a read-only cache directory must
        // not take down a load that was otherwise going to succeed.
        spdlog::warn("[{}] could not cache {}: {}", tag_, p.filename().string(), e.what());
        return false;
    }
    index(p, extra);
    {
        std::lock_guard lock(save_mu_);
        turned_away_.erase(p.string());
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[{}] cached {} — {} tensors, {} MiB, {} ms", tag_, p.filename().string(),
                 tensors.size(), bytes >> 20, ms);
    // Enforce the cap here rather than on a timer: a save is the only thing that
    // grows this directory, so it is the only moment the budget can be exceeded.
    reap();
    return true;
}

void WeightDiskCache::discard(const Id& id, const std::string& why) {
    const auto p = path_of(id);
    if (p.empty()) return;
    std::error_code ec;
    std::filesystem::remove(p, ec);
    unindex(p);
    spdlog::warn("[{}] {} {}: removed", tag_, p.filename().string(), why);
}

std::vector<WeightDiskCache::Metadata> WeightDiskCache::entries() {
    const auto d = dir();
    std::vector<Metadata> out;
    std::lock_guard lock(mu_);
    for (auto it = index_.begin(); it != index_.end();) {
        std::error_code ec;
        if (std::filesystem::exists(d / it->first, ec)) {
            out.push_back(it->second);
            ++it;
        } else {
            it = index_.erase(it);
        }
    }
    return out;
}

}  // namespace foxburrow
