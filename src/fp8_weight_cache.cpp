#include "foxburrow/fp8_weight_cache.hpp"

#include "foxburrow/numa.hpp"   // AllocSteer — place the SURVIVING master
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/weights.hpp"
#include "foxburrow/model_cache.hpp"
#include "foxburrow/model_loader_gate.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace foxburrow::fp8w {

namespace {

std::mutex& mu() { static std::mutex m; return m; }
std::filesystem::path& dir_ref() { static std::filesystem::path d; return d; }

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

// The metadata a cache file carries about its own identity. Written on save,
// checked on load: the filename is a convenience, never the authority. A file
// copied between hosts, a truncated hash, a collision in the shortened name --
// all of them fail this check rather than loading someone else's weights.
constexpr const char* kMagic   = "foxburrow-fp8-weights";
constexpr const char* kVersion = "2";

}  // namespace

namespace {
bool&        enabled_ref() { static bool b = false; return b; }
std::size_t& budget_ref()  { static std::size_t n = 0; return n; }

// Every entry this cache owns, newest-used last. Only files matching our own
// naming rule -- the cache directory is shared with the calibration files and
// the band hints, and a reaper that swept the whole directory would delete
// those too.
struct Entry {
    std::filesystem::path                    path;
    std::uintmax_t                           bytes = 0;
    std::filesystem::file_time_type          used{};
};

std::vector<Entry> scan_entries(const std::filesystem::path& d) {
    std::vector<Entry> v;
    std::error_code ec;
    if (d.empty() || !std::filesystem::is_directory(d, ec)) return v;
    for (const auto& de : std::filesystem::directory_iterator(d, ec)) {
        const auto name = de.path().filename().string();
        if (name.rfind("fp8w-", 0) != 0) continue;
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

// Bring the directory under budget, oldest-used first. Called after a save, with
// no lock held: deletion is safe against a concurrent reader because
// SafetensorsFile::open reads the whole file and closes its fd inside open(),
// and on POSIX an unlink under an open fd keeps the inode alive regardless.
void reap() {
    // Through the locked accessor: reap() runs on the detached save thread, and
    // budget_ref() is a plain static that configure() writes under mu().
    const std::size_t cap = weight_cache_budget();
    if (cap == 0) return;                       // enabled, no limit
    auto v = scan_entries(weight_cache_dir());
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
        freed += sz;
        ++n;
        spdlog::info("[fp8w] reaped {} ({} MiB, least recently used)",
                     e.path.filename().string(), sz >> 20);
    }
    if (n) {
        spdlog::info("[fp8w] cache {} MiB after reaping {} entr{} (cap {} MiB)",
                     (total - freed) >> 20, n, n == 1 ? "y" : "ies", cap >> 20);
    }
}
}  // namespace

void configure(bool on, std::size_t budget_bytes) {
    std::lock_guard<std::mutex> lk(mu());
    enabled_ref() = on;
    budget_ref()  = budget_bytes;
}

bool enabled() {
    std::lock_guard<std::mutex> lk(mu());
    return enabled_ref();
}

std::size_t weight_cache_budget() {
    std::lock_guard<std::mutex> lk(mu());
    return budget_ref();
}

std::pair<std::size_t, std::size_t> weight_cache_usage() {
    const auto v = scan_entries(weight_cache_dir());
    std::size_t total = 0;
    for (const auto& e : v) total += e.bytes;
    return {total, v.size()};
}

void set_weight_cache_dir(std::filesystem::path dir) {
    std::lock_guard<std::mutex> lk(mu());
    dir_ref() = std::move(dir);
}

std::filesystem::path weight_cache_dir() {
    std::lock_guard<std::mutex> lk(mu());
    return dir_ref();
}

std::filesystem::path weight_path(const WeightId& id) {
    const auto d = weight_cache_dir();
    if (d.empty()) return {};
    std::string stem = "fp8w-" + safe(id.content);
    if (!id.variant.empty()) stem += "-" + safe(id.variant);
    if (!id.policy.empty()) stem += "-" + safe(id.policy);
    return d / (stem + ".safetensors");
}

std::shared_ptr<const Weights> load(const WeightId& id, const std::string& label,
                                    const std::string& prefix, c10::ScalarType dtype,
    const std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>& allocate) {
    if (!enabled()) return nullptr;
    const auto p = weight_path(id);
    if (p.empty()) return nullptr;
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    try {
        std::optional<ModelLoaderGate::Token> gate;
        auto f = SafetensorsFile::open_selected(p, {""}, std::nullopt,
            [&](const SafetensorsFile& header, std::size_t bytes) {
                const auto& metadata = header.metadata();
                const auto matches = [&](const char* name, const std::string& value) {
                    const auto item = metadata.find(name);
                    return item != metadata.end() && item->second == value;
                };
                if (!matches("fb_magic", kMagic) || !matches("fb_version", kVersion) ||
                    !matches("fb_content", id.content) || !matches("fb_variant", id.variant) ||
                    !matches("fb_policy", id.policy))
                    throw std::runtime_error("fp8 cache identity mismatch");
                auto storage = allocate(bytes);
                gate.emplace(model_loader_gate().acquire());
                return storage;
            });
        gate.reset();
        const auto md = f->metadata();

        // IDENTITY IS CHECKED FROM THE FILE, NOT THE NAME. Every field of the
        // key is re-compared; a mismatch is a miss, never a load.
        const auto want = [&](const char* k, const std::string& v) {
            const auto it = md.find(k);
            return it != md.end() && it->second == v;
        };
        if (!want("fb_magic", kMagic) || !want("fb_version", kVersion)
            || !want("fb_content", id.content) || !want("fb_variant", id.variant)
            || !want("fb_policy", id.policy)) {
            spdlog::warn("[fp8w] {} exists but its identity does not match — ignoring",
                         p.filename().string());
            return nullptr;
        }

        const auto keys = f->keys();
        if (keys.empty()) return nullptr;

        auto w = std::make_shared<Weights>(label, prefix, dtype, /*home_node=*/-1);
        w->retain_storage(f->storage());
        for (const auto& key : keys) w->insert(key, f->materialize(key));
        const auto pinned = w->pinned_bytes();
        w->finalize();

        // TOUCH IT. mtime is what the reaper sorts on, so without this the cache
        // is FIFO by write time and would evict the entry it serves most often
        // simply because it was created first.
        std::error_code te;
        std::filesystem::last_write_time(
            p, std::filesystem::file_time_type::clock::now(), te);

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[fp8w] HIT {} — {} tensors, {} MiB ({} MiB page-locked), {} ms "
                     "(no bf16 read, no quantise)", p.filename().string(), keys.size(),
                     w->bytes() >> 20, pinned >> 20, ms);
        return w;
    } catch (const HostCapacityUnavailable&) {
        throw;
    } catch (const std::exception& e) {
        // A CORRUPT ENTRY COSTS A SLOW LOAD, NEVER A FAILED ONE. Anything at all
        // wrong with the file -- truncated, wrong dtype, unreadable -- falls
        // back to the bf16 path that was there before this cache existed.
        spdlog::warn("[fp8w] {} unusable ({}), falling back to bf16 + quantise",
                     p.filename().string(), e.what());
        return nullptr;
    }
}

namespace {

// SINGLE-FLIGHT PER DESTINATION, and a drain for shutdown.
//
// Two cards of the SAME ARCHITECTURE promoting one checkpoint compute the same
// key -- glucose's 5070 and 5090 are both sm_120, so this is the normal case,
// not an exotic one. Nothing upstream serialises them: the model pool's
// single-flight latch is per-card by design ("different cards never touch each
// other's latch"), so both reach here with identical ids. exists() alone is a
// TOCTOU check and does not stop them.
std::mutex&                    save_mu()  { static std::mutex m; return m; }
std::condition_variable&       save_cv()  { static std::condition_variable c; return c; }
std::set<std::string>&         inflight() { static std::set<std::string> s; return s; }
int&                           active()   { static int n = 0; return n; }

// Claims a destination for the calling thread, releases it on any exit path.
class SaveSlot {
public:
    explicit SaveSlot(std::string key) : key_(std::move(key)) {
        std::lock_guard<std::mutex> lk(save_mu());
        held_ = inflight().insert(key_).second;
        if (held_) ++active();
    }
    ~SaveSlot() {
        if (!held_) return;
        {
            std::lock_guard<std::mutex> lk(save_mu());
            inflight().erase(key_);
            --active();
        }
        save_cv().notify_all();
    }
    SaveSlot(const SaveSlot&) = delete;
    SaveSlot& operator=(const SaveSlot&) = delete;
    [[nodiscard]] bool held() const noexcept { return held_; }
private:
    std::string key_;
    bool        held_ = false;
};

}  // namespace

void drain() {
    std::unique_lock<std::mutex> lk(save_mu());
    if (active() == 0) return;
    spdlog::info("[fp8w] waiting for {} background weight-cache write claim(s) (thread + slot each)", active());
    save_cv().wait(lk, [] { return active() == 0; });
}

void save_async(const WeightId& id, std::shared_ptr<const Weights> w) {
    if (!w) return;
    // The thread, its exception net and the shutdown accounting all live here so
    // no call site has to remember them. catch(...) and not just
    // catch(std::exception): an uncaught throw on a detached thread terminates
    // the daemon, which this codebase has already been bitten by once (see the
    // prep threads in scheduler_driver.cpp).
    // COUNT THE THREAD FROM HERE, not from inside it: drain() waits on
    // active(), and a thread that had been spawned but not yet reached its
    // SaveSlot claim was invisible to it, so shutdown could return with a
    // multi-GB write still in flight.
    { std::lock_guard<std::mutex> lk(save_mu()); ++active(); }
    try {
    std::thread([id, w = std::move(w)]() {
        struct Uncount {
            ~Uncount() {
                { std::lock_guard<std::mutex> lk(save_mu()); --active(); }
                save_cv().notify_all();
            }
        } uncount;
        try { save(id, *w); }
        catch (const std::exception& e) {
            spdlog::warn("[fp8w] background save failed: {}", e.what());
        } catch (...) {
            spdlog::warn("[fp8w] background save failed: unknown exception");
        }
    }).detach();
    } catch (const std::exception& e) {
        // Thread creation failed: undo the count or drain() waits forever.
        { std::lock_guard<std::mutex> lk(save_mu()); --active(); }
        save_cv().notify_all();
        spdlog::warn("[fp8w] could not start background save thread: {}", e.what());
    }
}

bool save(const WeightId& id, const Weights& w) {
    if (!enabled()) return false;
    const auto p = weight_path(id);
    if (p.empty()) return false;
    std::error_code ec;
    if (std::filesystem::exists(p, ec)) return true;   // already cached

    // Claim it. A losing thread returns immediately rather than writing the same
    // 3.2 GB a second time into a scratch file it would then rename over the
    // winner's.
    SaveSlot slot(p.string());
    if (!slot.held()) return true;
    // Re-check under the claim: the winner may have finished between the exists()
    // above and the claim being granted.
    if (std::filesystem::exists(p, ec)) return true;

    std::map<std::string, torch::Tensor> out;
    for (const auto& k : w.keys()) {
        if (const torch::Tensor* t = w.get(k); t && t->defined()) out[k] = *t;
    }
    if (out.empty()) return false;

    const std::map<std::string, std::string> md = {
        {"fb_magic",   kMagic},
        {"fb_version", kVersion},
        {"fb_content", id.content},
        {"fb_variant", id.variant},
        {"fb_policy",  id.policy},
    };

    const auto t0 = std::chrono::steady_clock::now();
    try {
        safetensors_write(p, out, md);
    } catch (const std::exception& e) {
        // Best effort by design: a full disk or a read-only cache directory must
        // not take down a load that was otherwise going to succeed.
        spdlog::warn("[fp8w] could not cache {}: {}", p.filename().string(), e.what());
        return false;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
    spdlog::info("[fp8w] cached {} — {} tensors, {} MiB, {} ms",
                 p.filename().string(), out.size(), w.bytes() >> 20, ms);
    // Enforce the cap here rather than on a timer: a save is the only thing that
    // grows this directory, so it is the only moment the budget can be exceeded.
    reap();
    return true;
}

}  // namespace foxburrow::fp8w
