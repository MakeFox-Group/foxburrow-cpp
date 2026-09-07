#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/header_cache.hpp"
#include "foxburrow/versioned_file_cache.hpp"

#include <filesystem>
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

// A weight file's IDENTITY plus its HEADER -- never its bytes.
//
// This is what a Pipeline::Bundle carries and what a loader closure captures.
// It replaces shared_ptr<SafetensorsFile> at both places, and the difference
// is the whole point of the change: a SafetensorsFile now holds its entire
// data section in RAM (no mmap, no fd -- see safetensors.hpp), so keeping one
// around "for the header" or "in case the loader re-runs" was keeping tens of
// GiB of duplicate host memory around and pinning it for the life of every
// master. Measured on the way in: prepare_pipeline opened all four H3 files
// per job -- ~34 GiB read per submission -- to answer questions the header
// answers by itself.
//
// So: identity + header here, always cheap (open_header reads no tensor data
// and closes the file before it returns). Bytes only through read(), which
// hands back a TRANSIENT SafetensorsFile the caller must let die when its
// loader returns. Nothing about a ModelSource keeps a file open, and nothing
// about it keeps a data section resident.
//
// The header is fetched lazily and cached, so a source that is only ever
// compared or logged never touches the disk at all. Once captured, metadata
// remains usable for resident weights if the path disappears (ENOENT). Other
// filesystem errors still fail, and an existing replacement refreshes metadata.
class ModelSource {
public:
    ModelSource() = default;
    explicit ModelSource(std::filesystem::path p) : path_(std::move(p)) {}

    // Present iff a path was set. Mirrors the shared_ptr truthiness the
    // Bundle members had, so `if (bundle.vae)` reads as before.
    explicit operator bool() const noexcept { return !path_.empty(); }
    bool empty() const noexcept { return path_.empty(); }

    const std::filesystem::path& path() const noexcept { return path_; }

    // Identity: two sources are the same file. This is what Pipeline::
    // set_bundle compares to decide "same bundle as last job".
    friend bool operator==(const ModelSource& a, const ModelSource& b) noexcept {
        return a.path_ == b.path_;
    }
    friend bool operator!=(const ModelSource& a, const ModelSource& b) noexcept {
        return !(a == b);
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

    // ---- BYTES: transient, caller-scoped ------------------------------------
    // Reads the WHOLE data section into RAM and returns it. The caller owns
    // the result for exactly as long as it needs the bytes -- typically the
    // body of one loader call -- and lets it go. Do not store this on a
    // module, a closure, or a Bundle: that is the retention this class exists
    // to end. If the read cannot fit in RAM the daemon evicts host masters to
    // make room (safetensors.cpp), because a model that cannot be loaded is a
    // burrow that cannot work. This always opens the captured path and
    // propagates read errors, even if metadata survives a move or deletion.
    std::shared_ptr<SafetensorsFile> read() const {
        return SafetensorsFile::open(path_);
    }

private:
    // The process cache owns current headers. Keep snapshots referenced by this
    // value alive as well: header()/metadata() return references, which must
    // survive a later lookup discovering an on-disk replacement. Copies share
    // these holds; no cell performs its own parse or stores tensor bytes.
    struct Cell {
        std::mutex mu;
        std::optional<FileVersion> version;
        std::vector<std::shared_ptr<const SafetensorsFile>> snapshots;
    };
    std::shared_ptr<const SafetensorsFile> hdr() const {
        std::lock_guard<std::mutex> lk(cell_->mu);
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::error_code error;
            const auto before = FileVersion::read(path_, error);
            if (!before) {
                // A moved/deleted path does not invalidate captured geometry
                // needed to size already-resident weights. Keep the version:
                // if this path reappears, normal invalidation resumes below.
                if (error == std::errc::no_such_file_or_directory &&
                    !cell_->snapshots.empty())
                    return cell_->snapshots.back();
                throw std::runtime_error("cannot read model header: " +
                                         path_.string() + ": " + error.message());
            }
            // Excluded LoRA headers live only in the source value. Reuse that
            // hold while unchanged instead of parsing/appending on every get().
            if (!cell_->snapshots.empty() && cell_->version == before)
                return cell_->snapshots.back();
            auto header = cached_header(path_);
            if (FileVersion::read(path_) != before) continue;
            if (!header) throw std::runtime_error("cannot read model header: " + path_.string());
            cell_->snapshots.push_back(header);
            cell_->version = before;
            return header;
        }
        throw std::runtime_error("model changed repeatedly while reading its header: " + path_.string());
    }

    std::filesystem::path path_;
    std::shared_ptr<Cell> cell_ = std::make_shared<Cell>();
};

}  // namespace foxburrow
