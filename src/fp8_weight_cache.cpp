#include "foxburrow/fp8_weight_cache.hpp"

#include "foxburrow/numa.hpp"   // AllocSteer — place the SURVIVING master
#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/weights.hpp"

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
                                    const std::string& prefix, c10::ScalarType dtype) {
    if (!enabled()) return nullptr;
    const auto p = weight_path(id);
    if (p.empty()) return nullptr;
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    try {
        auto f = SafetensorsFile::open(p);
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
        // PINNED, AND OWNING. This was a bare materialize(), which hands back a
        // from_blob VIEW into the file's malloc'd data section whose deleter
        // holds the SafetensorsFile alive. Two faults in one line:
        //
        //  1. PAGEABLE. Every restore of this master then H2D'd out of ordinary
        //     memory. Measured: a warm fp8 UNet restore moved 3204.9 MiB in
        //     1107 ms = 3.0 GB/s, on a link whose measured ceiling is 15.76 and
        //     which reaches ~12 with page-locked pages.
        //  2. THE MASTER WAS A HAT ON THE FILE -- ~2,300 tensor deleters keeping
        //     a 3.2 GiB file resident for as long as the master lived. That is
        //     precisely what capture_file_to_host's own comment calls "the
        //     retained-file design the master exists to replace", and the fp8
        //     cache had quietly reintroduced it.
        //
        // pin_memory() fixes both: it copies each view into page-locked memory
        // the master owns, so the file drops at the end of this scope.
        std::size_t pinned = 0;
        bool pin_warned = false;
        // STEER THE SURVIVOR. Every tensor below is pin_memory()'d into
        // page-locked memory the MASTER owns, and the file is dropped at the end
        // of this scope — so this loop, not the AllocSteer around the file read,
        // is what decides which node carries the master's fresh allocations.
        // Steering only the file buffer places the transient and leaves the
        // survivor wherever the thread happened to be. (Blocks served from
        // PyTorch's CachingHostAllocator free list keep the node of their first
        // allocation; a steer governs misses.)
        //
        // materialize() does no dtype conversion here, so the file's own parsed
        // header sum is the EXACT byte count — no guessed size. ONE ctor for the
        // whole restore, never one per key: the ctor is ~100-220 us of sysfs.
        const std::size_t master_bytes = f->sum_bytes_with_prefix("");
        const numa::AllocSteer steer(master_bytes);
        // ONE PAGE-LOCK FOR THE MASTER, not one per key (2026-09-05). This
        // loop used to pin_memory() every tensor: an fp8 SDXL UNet is 2,310
        // tensors, so each cached master cost 2,310 driver mappings and, via
        // PyTorch's power-of-two rounding, appreciably more RAM than its own
        // bytes — none of it returnable when the master was dropped. Exact
        // size from the parsed header (materialize does no dtype conversion
        // here), plus per-tensor alignment slack.
        w->reserve_pinned(master_bytes + keys.size() * 256);
        for (const auto& k : keys) {
            // stage_pinned degrades to an owning pageable clone by itself when
            // the slab could not be had, so the file is released either way.
            auto host_t = w->stage_pinned(f->materialize(k));
            w->insert(k, std::move(host_t));
        }
        pinned = w->pinned_bytes();
        if (pinned == 0 && !pin_warned) {
            pin_warned = true;
            spdlog::warn("[fp8w] page-lock refused — this master stays PAGEABLE "
                         "(H2D at roughly a third of link rate)");
        }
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
