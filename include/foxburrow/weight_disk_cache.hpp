#pragma once

// A disk cache of DERIVED WEIGHTS: tensors computed from a checkpoint's content
// that are dear to compute again and die with the process otherwise. The third
// level under the card and the system-RAM pool (L1 card, L2 pool, L3 this).
//
// One mechanism, several caches. It began as the fp8 weight cache
// (fp8_weight_cache.hpp, which is now an instance of it) and is shared by
// everything of the same shape: the promoted fp8 UNets, the MOSS DiT masters with
// a LoRA stack merged in (moss_pipeline.cpp). A new cache of derived weights is
// another instance, not another file of its own.
//
// STORED AS SAFETENSORS (safetensors_writer.hpp), read by the loader every other
// model is read with (SafetensorsFile::open_selected: the parallel reader, into
// host storage the caller funds), so a hit costs a file read and nothing else.
//
// EACH INSTANCE owns the files in the shared cache directory ([dirs] cache)
// whose names begin with its tag, and nothing else in it: the directory also
// holds the calibration files and the band hints. Each has its own budget.
//
// KEYED BY CONTENT. An entry's identity (magic, version, content, variant,
// policy) is written into the file's metadata and checked from the FILE on every
// load: the name is a convenience, never the authority. A file copied between
// hosts, a truncated hash, a collision in the shortened name all fail that check
// rather than load someone else's weights.
//
// LEAST RECENTLY USED. A hit sets the entry's modification time, and the budget
// is enforced after each save, oldest-used first: what keeps being served keeps
// its entry, a one-off ages out.

#include "foxburrow/host_storage_claim.hpp"

#include <c10/core/ScalarType.h>
#include <torch/types.h>

#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {
class Weights;

class WeightDiskCache {
public:
    struct Id {
        std::string content;   // the source's content digest (hex)
        std::string variant;   // which component: "unet", "dit", ...
        std::string policy;    // what was done to it: a promotion policy, a stack's identity
    };
    using Allocate = std::function<std::shared_ptr<HostStorageClaim>(std::size_t)>;
    using Tensors = std::map<std::string, torch::Tensor>;
    using Metadata = std::map<std::string, std::string>;

    // `tag`: the log tag and the file-name prefix ("fp8w"). `magic`, `version`:
    // the identity every file of this cache carries; bump the version when the
    // stored form changes. `durable`: files are forced to disk before they are
    // published (safetensors_write), for entries a power loss must not leave
    // whole in length and wrong in content.
    WeightDiskCache(std::string tag, std::string magic, std::string version, bool durable);
    WeightDiskCache(const WeightDiskCache&) = delete;
    WeightDiskCache& operator=(const WeightDiskCache&) = delete;

    // Where the cache lives; set once by main().
    void set_dir(std::filesystem::path dir);
    [[nodiscard]] std::filesystem::path dir() const;

    // ENABLE + SIZE CAP. OFF unless a burrow asks for it: how much disk a cache
    // is worth is a per-host decision. `enabled` false: nothing is written and
    // nothing is read. `budget_bytes` 0 with enabled true: no limit. Enabling
    // indexes the entries already on disk (their headers only).
    void configure(bool enabled, std::size_t budget_bytes);
    [[nodiscard]] bool enabled() const;
    [[nodiscard]] std::size_t budget() const;

    // Current on-disk total and entry count, for logging and for tests.
    [[nodiscard]] std::pair<std::size_t, std::size_t> usage() const;

    // The cache file for an id. Exposed so callers can log it.
    [[nodiscard]] std::filesystem::path path_of(const Id& id) const;

    // Whether the entry is on disk. Marks it used (its modification time) when it
    // is: for an entry served from a higher level without being read.
    bool touch(const Id& id) const;

    // Read an entry, or nullptr on ANY miss: no file, unreadable, metadata that
    // does not match `id` exactly, or no tensors. Never throws for a bad entry --
    // a corrupt cache entry must cost a slow load, never a failed one -- and
    // removes it. (A host capacity refusal from `allocate`, and a logic error --
    // storage that does not hold the entry -- do propagate: they are not the
    // file's.)
    //
    // `label`, `prefix` and `dtype` are the bag's own metadata and are not part
    // of the key. `allocate` funds the host storage the tensors are read into.
    [[nodiscard]] std::shared_ptr<const Weights>
    load(const Id& id, const std::string& label, const std::string& prefix,
         c10::ScalarType dtype, const Allocate& allocate);

    // Persist an entry. Best-effort: returns false and logs on any failure, and
    // never throws. Writing is atomic (safetensors_write). `extra` is written
    // beside the identity in the file's metadata (see entries()).
    //
    // SINGLE-FLIGHT per destination: a losing caller returns true without
    // writing.
    bool save(const Id& id, const Tensors& tensors, const Metadata& extra = {});

    // save() on a background thread, with the exception net and the shutdown
    // accounting that a raw std::thread at a call site would not have. `tensors`
    // runs on that thread and holds whatever keeps the tensors alive; so at most
    // kMaxPending writes are pending at once, and one that finds the cache full
    // is turned away (false) rather than queued behind them holding its weights.
    bool save_async(const Id& id, std::function<Tensors()> tensors, Metadata extra = {});
    // True once for an id save_async turned away: its owner offers it again.
    bool take_turned_away(const Id& id);

    // Remove an entry that loaded but is not what its caller needs (a tensor
    // missing, a shape that no longer matches): left in place it would be a miss
    // on every load and never be rewritten.
    void discard(const Id& id, const std::string& why);

    // The `extra` metadata of every entry on disk (identity fields left out).
    // From the index kept in memory: no file is read; an entry whose file has
    // gone (removed by hand, or by another burrow sharing the directory) is
    // dropped rather than listed.
    [[nodiscard]] std::vector<Metadata> entries();

    // Block until every save_async started so far has finished. Called from the
    // daemon's shutdown path: without it main() can return, run static
    // destruction over spdlog, and race a writer thread still using it.
    void drain();

    static constexpr int kMaxPending = 2;

private:
    struct Entry {
        std::filesystem::path path;
        std::uintmax_t bytes = 0;
        std::filesystem::file_time_type used{};
    };
    std::vector<Entry> scan_entries() const;
    void reap();
    void index(const std::filesystem::path& path, const Metadata& extra);
    void unindex(const std::filesystem::path& path);
    std::optional<Metadata> described(const std::filesystem::path& path, const Id* id) const;
    bool identity_matches(const std::unordered_map<std::string, std::string>& metadata, const Id& id) const;

    const std::string tag_, magic_, version_;
    const bool durable_;

    mutable std::mutex mu_;
    std::filesystem::path dir_;
    bool enabled_ = false;
    std::size_t budget_ = 0;
    std::map<std::string, Metadata> index_;   // file name -> its extra metadata

    // Single-flight per destination, and the count drain() waits on.
    std::mutex save_mu_;
    std::condition_variable save_cv_;
    std::set<std::string> inflight_, turned_away_;
    int active_ = 0;            // background threads + held slots: what drain() waits on
    int pending_threads_ = 0;   // background threads alone: what kMaxPending bounds
};

}  // namespace foxburrow
