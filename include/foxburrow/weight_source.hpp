#pragma once

#include "foxburrow/safetensors.hpp"
#include "foxburrow/weights.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <torch/torch.h>

namespace foxburrow {

// ONE lookup surface over the two places a loader can get a tensor from:
// a Weights HOST MASTER (RAM, the real source) or a transient SafetensorsFile
// (the cold-load read, alive only for the loader call that opened it).
//
// Every family loader used to take `SafetensorsFile&` and read `f.get(k)` /
// `f.materialize(k)`, which meant it could ONLY load from a file -- so a
// re-materialise after VRAM eviction re-read the file every time, and the
// file had to be kept alive to make that possible. That retention is what
// this whole change removes. A loader that reads through a WeightSource is
// indifferent to where the bytes are: on the cold path it is handed the
// file, on every re-materialise it is handed the master, and the file dies
// the moment the cold load returns.
//
// MASTER FIRST, AND A MISS AGAINST A PRESENT MASTER IS A REAL MISS. Falling
// through to the file would silently reintroduce the read the master exists
// to remove and hide a mis-built master.
class WeightSource {
public:
    WeightSource(const Weights* host, SafetensorsFile* file) : h_(host), f_(file) {}
    explicit WeightSource(const Weights& host) : h_(&host), f_(nullptr) {}
    explicit WeightSource(SafetensorsFile& file) : h_(nullptr), f_(&file) {}
    // The host master this source reads through, if any (identity only).
    [[nodiscard]] const Weights* host() const noexcept { return h_; }

    // Header facts. Mirrors SafetensorsFile::get's TensorEntry closely enough
    // that `if (auto e = src.get(k)) ... e->dtype / e->shape / e->bytes` reads
    // unchanged. `data` is NOT provided: read bytes through materialize().
    struct Entry {
        std::string          dtype;    // safetensors spelling: "U8", "F8_E4M3", "BF16", ...
        std::vector<int64_t> shape;
        std::size_t          bytes = 0;
    };
    std::optional<Entry> get(std::string_view key) const {
        if (h_) {
            const torch::Tensor* t = h_->get(key);
            if (!t || !t->defined()) return std::nullopt;
            Entry e;
            e.dtype = st_dtype(t->scalar_type());
            e.shape.assign(t->sizes().begin(), t->sizes().end());
            e.bytes = static_cast<std::size_t>(t->nbytes());
            return e;
        }
        auto fe = f_->get(key);
        if (!fe) return std::nullopt;
        Entry e;
        e.dtype = fe->dtype;
        e.shape = fe->shape;
        e.bytes = fe->bytes;
        return e;
    }
    bool has(std::string_view key) const { return get(key).has_value(); }

    // The tensor at FILE dtype, on the CPU. From the master this is a view
    // that shares the master's storage (the caller copies to the GPU or
    // clones); from the file it is the file's own view, valid while the file
    // is. Either way: do not store it past the loader.
    torch::Tensor materialize(std::string_view key) const {
        if (h_) { const torch::Tensor* t = h_->get(key); return t ? *t : torch::Tensor{}; }
        return f_->materialize(key);
    }
    // Converted, contiguous, ready to upload.
    torch::Tensor materialize_ready(std::string_view key, c10::ScalarType dt) const {
        if (h_) {
            const torch::Tensor* t = h_->get(key);
            if (!t || !t->defined())
                throw std::out_of_range("prepared host weight is missing: " + std::string(key));
            if (t->scalar_type() != dt || !t->is_contiguous())
                throw std::logic_error("host weight layout was not prepared before execution: " + std::string(key));
            return *t;
        }
        return f_->materialize_ready(key, dt);
    }
    // All keys (master: stripped keys as inserted; file: full keys). Both are
    // full keys in practice because capture_file_to_host inserts unstripped.
    std::vector<std::string> keys() const {
        return h_ ? h_->keys() : f_->keys();
    }
    std::size_t sum_bytes_with_prefix(std::string_view prefix) const {
        if (!h_) return f_->sum_bytes_with_prefix(prefix);
        std::size_t n = 0;
        for (const auto& k : h_->keys())
            if (k.size() >= prefix.size() && k.compare(0, prefix.size(), prefix) == 0)
                if (const torch::Tensor* t = h_->get(k)) n += static_cast<std::size_t>(t->nbytes());
        return n;
    }

    bool from_master() const noexcept { return h_ != nullptr; }
    // The raw file, ONLY for callers that need one during a cold load and
    // are handing it to a helper that has not been converted (throws if the
    // source is a master -- that helper must be converted before it can run
    // on the restore path).
    SafetensorsFile& file_or_throw(const char* who) const {
        if (!f_) throw std::logic_error(std::string(who) +
                 ": needs the raw file but this load is from the host master");
        return *f_;
    }

    static std::string st_dtype(c10::ScalarType t) {
        switch (t) {
            case torch::kUInt8:         return "U8";
            case torch::kInt8:          return "I8";
            case torch::kFloat8_e4m3fn: return "F8_E4M3";
            case torch::kBFloat16:      return "BF16";
            case torch::kFloat16:       return "F16";
            case torch::kFloat32:       return "F32";
            case torch::kInt32:         return "I32";
            case torch::kInt64:         return "I64";
            case torch::kBool:          return "BOOL";
            default:                    return "OTHER";
        }
    }

private:
    const Weights*   h_;
    SafetensorsFile* f_;
};

}  // namespace foxburrow
