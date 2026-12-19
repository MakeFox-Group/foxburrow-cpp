#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/header_cache.hpp"
#include "foxburrow/versioned_file_cache.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/content_key.hpp"
#include "foxburrow/model_cache.hpp"

#include <filesystem>
#include <functional>
#include <utility>
#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class ModelBase;
struct HostAdmissionTicket;
struct ModelRef;

// A weight file's immutable identity and header, with a weak reference to its
// prepared storage. CPU preparation reads selected ranges under pool admission;
// execution read() only returns resident storage and never accesses disk.
// The stage owns prepared sources through asynchronous GPU completion. Cached
// loader closures retain identity without retaining entire source files forever.
//
// Constructed from a Ready file's registered identity (content_identity,
// model_registry.hpp): the path, the version that was hashed and its hash. The
// header is lazy; nothing here hashes a file. This is an immutable execution snapshot: metadata, identity and
// bytes must describe that version. A retained header remains usable after a
// move or replacement; a source with no retained header fails if its file
// changed. New ModelSource values discover replacements through HeaderCache.
class ModelSource {
public:
    ModelSource() = default;
    explicit ModelSource(const FileContentIdentity& identity)
        : path_(identity.path), captured_version_(identity.version) {
        cell_->content_sha256 = identity.sha256;
    }

    // Present iff a path was set. Mirrors the shared_ptr truthiness the
    // Bundle members had, so `if (bundle.vae)` reads as before.
    explicit operator bool() const noexcept { return !path_.empty(); }
    bool empty() const noexcept { return path_.empty(); }

    const std::filesystem::path& path() const noexcept { return path_; }
    bool includes_tensor(std::string_view key) const noexcept {
        return std::any_of(prefixes_.begin(), prefixes_.end(),
            [&](const auto& prefix) { return key.starts_with(prefix); });
    }
    ModelSource selected(std::vector<std::string> prefixes) const {
        std::sort(prefixes.begin(), prefixes.end());
        prefixes.erase(std::unique(prefixes.begin(), prefixes.end()), prefixes.end());
        ModelSource source = *this;
        source.prefixes_ = std::move(prefixes);
        source.selection_tag_.clear();
        for (const auto& prefix : source.prefixes_)
            source.selection_tag_ += std::to_string(prefix.size()) + ":" + prefix;
        source.cell_ = std::make_shared<Cell>();
        {
            std::lock_guard lock(cell_->mu);
            source.cell_->header = cell_->header;
            source.cell_->content_sha256 = cell_->content_sha256;
        }
        return source;
    }

    // Identity: two sources captured the same file version. Pipeline::
    // set_bundle compares to decide "same bundle as last job".
    friend bool operator==(const ModelSource& a, const ModelSource& b) noexcept {
        return a.path_ == b.path_ && a.captured_version_ == b.captured_version_ &&
               a.selection_tag_ == b.selection_tag_;
    }
    friend bool operator!=(const ModelSource& a, const ModelSource& b) noexcept {
        return !(a == b);
    }

    // The content of the version this source was made for: the registry's hash of it. A later
    // replacement must resolve a new source instead of reading new bytes into a device copy whose
    // key described the previous file (header() and the readers check the version).
    std::string content_tag() const {
        std::lock_guard lock(cell_->mu);
        if (!cell_->content_sha256) throw std::logic_error("model source has no file");
        return *cell_->content_sha256;
    }

    // The same, for a probe that may hold an empty source (an eviction looking at a bundle without
    // the part): nullopt then.
    std::optional<std::string> known_content_tag() const {
        std::lock_guard lock(cell_->mu);
        return cell_->content_sha256;
    }

    // ---- HEADER API (cheap; no tensor bytes are ever read) ----------------
    // Same names and shapes as SafetensorsFile's, so a call site that used to
    // say `bundle.vae->get(k)` says `bundle.vae->get(k)` still. TensorEntry::
    // data is NULL from here -- the header knows offsets, not bytes.
    std::optional<TensorEntry> get(std::string_view key) const { return hdr()->get(key); }
    std::vector<std::string>   keys()                     const { return hdr()->keys(); }
    std::size_t sum_bytes_with_prefix(std::string_view p) const { return hdr()->sum_bytes_with_prefix(p); }
    const std::unordered_map<std::string, std::string>& metadata() const { return hdr()->metadata(); }
    std::size_t file_size()    const { return hdr()->file_size(); }
    std::size_t tensor_count() const { return hdr()->tensor_count(); }
    int         home_node()    const { return hdr()->home_node(); }

    // `->` so existing `bundle.x->get(...)` call sites compile unchanged.
    const ModelSource* operator->() const noexcept { return this; }

    // The parsed HEADER as a SafetensorsFile&, for the many helpers whose
    // parameter type is `const SafetensorsFile&` but which only ever read the
    // index (sizing, config_from_file, arch probes). It is a header-only
    // object: any attempt to materialize through it throws, so a helper that
    // secretly reads bytes fails loudly here rather than reading a null base.
    const SafetensorsFile& header() const { return *hdr(); }
    // The same header as a shared handle (an identity that outlives the call: plan::layout_of memoizes on it).
    std::shared_ptr<const SafetensorsFile> header_handle() const { return hdr(); }

    // Execution only: obtain the already-prepared selected storage. This
    // cannot reopen, hash or stat a source. The active stage owns its lifetime.
    std::shared_ptr<SafetensorsFile> read() const;

    // CPU preparation resolves and single-flights physical storage before a
    // GPU stage can run. The returned pool owner belongs to the job attempt.
    std::shared_ptr<ModelBase> prepare(const ModelRef& role,
        const SafetensorsFile::TensorPreparations& tensors = {}) const;

    // Admit every selected source/conversion in one CPU preparation unit before
    // the first payload read. Returned owners retain the complete source set.
    struct PreparationRequest;
    struct PreparationOutput {
        struct Quote {
            std::size_t destination_bytes = 0, peak_bytes = 0;
            // Only the active snapshot owns these physical prerequisites.
            // The callback itself must capture metadata, never these holds.
            std::vector<std::shared_ptr<const void>> holds;
            std::vector<const void*> allocation_ids;
        };
        ContentKey key;
        std::size_t destination_bytes = 0;
        std::size_t peak_bytes = 0;
        std::function<Quote()> quote{};
    };
    using AdmissionCheck = std::function<bool(std::size_t, const std::shared_ptr<HostAdmissionTicket>&)>;
    static std::vector<std::shared_ptr<ModelBase>> prepare_batch(
        const std::vector<PreparationRequest>& requests, const ModelRef& role,
        AdmissionCheck* admission = nullptr,
        const std::vector<PreparationOutput>& outputs = {},
        const std::function<void()>& continuation = {},
        // Credit an earlier stage funded for this batch (ModelPool::top_up).
        std::shared_ptr<ModelPool::HostReservation> fund = {});



private:
    // The process cache owns current headers; this source retains exactly its
    // captured snapshot. Copies share the hold so returned references survive
    // replacement in the process cache. No source stores tensor bytes.
    struct Cell {
        std::mutex mu;
        std::optional<std::string> content_sha256;
        std::shared_ptr<const SafetensorsFile> header;
        std::weak_ptr<SafetensorsFile> resident;
    };
    std::shared_ptr<const SafetensorsFile> hdr() const {
        std::lock_guard<std::mutex> lk(cell_->mu);
        // The captured immutable header remains valid independently of its
        // former pathname. Hot geometry/configuration queries never stat disk.
        if (cell_->header) return cell_->header;
        std::error_code error;
        const auto current = FileVersion::read(path_, error);
        if (!current) {
            throw std::runtime_error("cannot read model header: " +
                                     path_.string() + ": " + error.message());
        }
        if (!captured_version_ || current != captured_version_)
            throw std::runtime_error("model source changed before header capture: " + path_.string());
        auto header = cached_header(path_);
        if (!header || header->source_version() != captured_version_ ||
            FileVersion::read(path_) != captured_version_)
            throw std::runtime_error("model source changed during header capture: " + path_.string());
        cell_->header = std::move(header);
        return cell_->header;
    }

    std::filesystem::path path_;
    std::optional<FileVersion> captured_version_;
    std::shared_ptr<Cell> cell_ = std::make_shared<Cell>();
    std::vector<std::string> prefixes_{""};
    std::string selection_tag_ = "0:";
};

struct ModelSource::PreparationRequest {
    ModelSource source;
    SafetensorsFile::TensorPreparations tensors;
    // A complete warm derived output can replace this prerequisite entirely.
    std::optional<ContentKey> satisfied_by;
};

}  // namespace foxburrow
