#pragma once

#include "foxburrow/safetensors.hpp"

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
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
// compared or logged never touches the disk at all.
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
    // burrow that cannot work.
    std::shared_ptr<SafetensorsFile> read() const {
        return SafetensorsFile::open(path_);
    }

private:
    // The cached header lives behind a shared cell so a ModelSource stays a
    // plain copyable value (Bundle is passed by value); copies share one
    // parse. Header-only: it holds no data bytes and no descriptor.
    struct Cell {
        std::mutex mu;
        std::shared_ptr<SafetensorsFile> header;
    };
    std::shared_ptr<SafetensorsFile> hdr() const {
        std::lock_guard<std::mutex> lk(cell_->mu);
        if (!cell_->header) cell_->header = SafetensorsFile::open_header(path_);
        return cell_->header;
    }

    std::filesystem::path path_;
    std::shared_ptr<Cell> cell_ = std::make_shared<Cell>();
};

}  // namespace foxburrow
