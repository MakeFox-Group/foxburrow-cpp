#include "foxburrow/fp8_calib_cache.hpp"

#include <cmath>

#include "foxburrow/component_id.hpp"   // payload_hash_of, Digest128
#include "foxburrow/fp_cache.hpp"       // the sha256 the registry already keeps

#include <spdlog/spdlog.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace foxburrow::fp8 {

namespace {

std::mutex& mu() { static std::mutex m; return m; }
std::filesystem::path& dir_ref() { static std::filesystem::path d; return d; }

// One fixed-size header, then the floats. A struct rather than JSON because this is
// read on the load path of every promoted model and holds nothing a human edits.
struct Header {
    // '2': FBCALIB1 files can carry the 1/448 poisoned scales minted while
    // the dynamic quantiser's no-observation sentinel was foldable into the
    // calibration max (2026-08-23 torn-slab window) — nothing else in the
    // key distinguishes them, so the whole generation is orphaned. They
    // regenerate on the next calibration with the sentinel now masked.
    char          magic[8] = {'F','B','C','A','L','I','B','2'};
    std::uint32_t count    = 0;
    std::uint32_t arch     = 0;
    std::uint64_t layout   = 0;   // low 64 bits of the layer-name digest
};

std::uint64_t digest64(const std::string& s) {
    return payload_hash_of(s).digest.lo;
}

std::filesystem::path file_for(const std::filesystem::path& dir, const CalibId& id,
                               const std::string& layout_digest) {
    // The NAME is the content, so a rename cannot hit a stale entry and an edit cannot
    // miss one. Variant/policy/layout ride in the name too, so a config change lands on
    // a different file rather than reinterpreting an old one.
    const std::string stem =
        id.content + "-" + std::to_string(id.arch) + "-" +
        std::to_string(digest64(id.variant + "|" + id.policy + "|" + layout_digest));
    return dir / (stem + ".fp8calib");
}

}  // namespace

void set_calib_cache_dir(std::filesystem::path dir) {
    std::lock_guard<std::mutex> lk(mu());
    dir_ref() = std::move(dir);
}

std::filesystem::path calib_cache_dir() {
    std::lock_guard<std::mutex> lk(mu());
    return dir_ref();
}

std::string layout_digest_of(const std::vector<std::string>& names) {
    std::string all;
    all.reserve(names.size() * 24);
    for (const auto& n : names) { all += n; all.push_back('\n'); }
    return payload_hash_of(all).digest.hex();
}

std::string sha_for_checkpoint(const std::filesystem::path& dir, const std::string& stem) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return {};
    // The registry writes one .fpcache per directory; the row is keyed by BASENAME and
    // we only have a stem, so try the extensions a checkpoint actually uses.
    FpCache fc(dir);
    fc.load();
    for (const char* ext : {".safetensors", ".ckpt", ".pt"}) {
        if (auto row = fc.get(stem + ext); row && !row->sha256.empty()) return row->sha256;
    }
    return {};
}

std::optional<std::vector<float>>
calib_load(const CalibId& id, const std::string& layout_digest, std::size_t expect_n) {
    // One locked read of the directory (calib_cache_dir); dir_ref() is only
    // for the accessors that hold mu().
    const auto dir = calib_cache_dir();
    if (dir.empty() || id.content.empty() || expect_n == 0) return std::nullopt;
    const auto p = file_for(dir, id, layout_digest);
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return std::nullopt;

    std::ifstream f(p, std::ios::binary);
    if (!f) return std::nullopt;
    Header h{};
    f.read(reinterpret_cast<char*>(&h), sizeof(h));
    // Compare against the struct's own default so save and load can never
    // drift again (the FBCALIB1->2 bump updated only the writer at first —
    // every freshly-saved file was unreadable and every load recalibrated).
    if (!f || std::memcmp(h.magic, Header{}.magic, 8) != 0) return std::nullopt;
    // Every field is re-checked rather than trusted: this file outlives the process that
    // wrote it, and a mismatch must read as "calibrate", never as "apply anyway".
    if (h.count != expect_n) return std::nullopt;
    if (h.arch != static_cast<std::uint32_t>(id.arch)) return std::nullopt;
    if (h.layout != digest64(layout_digest)) return std::nullopt;

    std::vector<float> out(expect_n);
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(expect_n * sizeof(float)));
    if (!f) return std::nullopt;
    // `v > 0.0f` IS NOT ENOUGH, AND THIS FILE PROVED IT.
    //
    // It rejects zero and NaN, and admits everything else — including
    // denormals. Found on this box in
    //   8b97cc85...fp8calib   636 layers, 3 poisoned:
    //     layer 1  2.83e-09    layer 2  8.83e-43    layer 3  1.68e-43
    //
    // Trace layer 2 through quantize_act_'s frozen branch:
    //     host_scale = 8.83e-43 * 8.0 (headroom) = 7.06e-42   <- FINITE
    //     inv        = 1.0f / 7.06e-42           = 1.42e+41   <- > FLT_MAX, so inf
    //     x_fp8[i]   = to_e4m3(x[i] * inf)
    // and any x[i] == 0 gives 0 * inf = NaN. Activations are full of zeros, so
    // the layer emits NaN into the GEMM and the whole row comes out NaN. The
    // at-use isfinite guard does not catch it because host_scale is finite; it
    // is `inv` that overflows.
    //
    // A file carrying one of these poisons the model on EVERY load, forever,
    // which is why some checkpoints failed reproducibly across restarts. Reject
    // the whole file: the model recalibrates, costs one slow generation, and is
    // correct. See kMinSaneActScale in no_init_layers.hpp for the same bound on
    // the freeze side.
    for (float v : out) {
        if (!std::isfinite(v) || v < kMinPersistedActScale) {
            spdlog::error("[fp8-calib] REJECTING {} — it holds an unusable "
                          "activation scale ({:.6g}). A scale this small makes "
                          "1/(s*headroom) overflow to inf, and 0 * inf = NaN out "
                          "of every zero in the activation. Recalibrating.",
                          p.string(), v);
            return std::nullopt;
        }
    }
    return out;
}

void calib_save(const CalibId& id, const std::string& layout_digest,
                const std::vector<float>& scales) {
    const auto dir = calib_cache_dir();
    if (dir.empty() || id.content.empty() || scales.empty()) return;
    // Never persist what the loader would have to reject. Writing one of these
    // is what turned a transient bad freeze into a permanent, restart-surviving
    // fault. See the note in calib_load.
    for (float v : scales) {
        if (!std::isfinite(v) || v < kMinPersistedActScale) {
            spdlog::error("[fp8-calib] NOT persisting this calibration — layer "
                          "scale {:.6g} is unusable (1/(s*headroom) overflows to "
                          "inf, and 0 * inf = NaN). The layer stays dynamic.", v);
            return;
        }
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto p   = file_for(dir, id, layout_digest);
    // Write to a temp and rename, so a crash mid-write cannot leave a short file that
    // the loader would have to be clever about.
    // Unique per writer: two lanes calibrating the same key at once wrote the
    // same "<file>.tmp" and renamed an interleaved file into place.
    const auto tmp = p.string() + ".tmp." + std::to_string(::getpid()) + "."
                   + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            static std::once_flag warned;
            std::call_once(warned, [&] {
                spdlog::warn("[fp8-calib] cannot write {} — calibration will not persist "
                             "(this costs a slow first generation per load, nothing else)",
                             tmp);
            });
            return;
        }
        Header h{};
        h.count  = static_cast<std::uint32_t>(scales.size());
        h.arch   = static_cast<std::uint32_t>(id.arch);
        h.layout = digest64(layout_digest);
        f.write(reinterpret_cast<const char*>(&h), sizeof(h));
        f.write(reinterpret_cast<const char*>(scales.data()),
                static_cast<std::streamsize>(scales.size() * sizeof(float)));
        if (!f) { f.close(); std::filesystem::remove(tmp, ec); return; }
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) std::filesystem::remove(tmp, ec);
}

}  // namespace foxburrow::fp8
