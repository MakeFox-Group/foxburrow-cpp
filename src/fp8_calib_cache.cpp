#include "foxburrow/fp8_calib_cache.hpp"

#include "foxburrow/component_id.hpp"   // payload_hash_of, Digest128
#include "foxburrow/fp_cache.hpp"       // the sha256 the registry already keeps

#include <spdlog/spdlog.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>

namespace foxburrow::fp8 {

namespace {

std::mutex& mu() { static std::mutex m; return m; }
std::filesystem::path& dir_ref() { static std::filesystem::path d; return d; }

// One fixed-size header, then the floats. A struct rather than JSON because this is
// read on the load path of every promoted model and holds nothing a human edits.
struct Header {
    char          magic[8] = {'F','B','C','A','L','I','B','1'};
    std::uint32_t count    = 0;
    std::uint32_t arch     = 0;
    std::uint64_t layout   = 0;   // low 64 bits of the layer-name digest
};

std::uint64_t digest64(const std::string& s) {
    return payload_hash_of(s).digest.lo;
}

std::filesystem::path file_for(const CalibId& id, const std::string& layout_digest) {
    // The NAME is the content, so a rename cannot hit a stale entry and an edit cannot
    // miss one. Variant/policy/layout ride in the name too, so a config change lands on
    // a different file rather than reinterpreting an old one.
    const std::string stem =
        id.content + "-" + std::to_string(id.arch) + "-" +
        std::to_string(digest64(id.variant + "|" + id.policy + "|" + layout_digest));
    return dir_ref() / (stem + ".fp8calib");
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
    if (dir_ref().empty() || id.content.empty() || expect_n == 0) return std::nullopt;
    const auto p = file_for(id, layout_digest);
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return std::nullopt;

    std::ifstream f(p, std::ios::binary);
    if (!f) return std::nullopt;
    Header h{};
    f.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!f || std::memcmp(h.magic, "FBCALIB1", 8) != 0) return std::nullopt;
    // Every field is re-checked rather than trusted: this file outlives the process that
    // wrote it, and a mismatch must read as "calibrate", never as "apply anyway".
    if (h.count != expect_n) return std::nullopt;
    if (h.arch != static_cast<std::uint32_t>(id.arch)) return std::nullopt;
    if (h.layout != digest64(layout_digest)) return std::nullopt;

    std::vector<float> out(expect_n);
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(expect_n * sizeof(float)));
    if (!f) return std::nullopt;
    for (float v : out) if (!(v > 0.0f)) return std::nullopt;   // a zero scale is a zeroed GEMM
    return out;
}

void calib_save(const CalibId& id, const std::string& layout_digest,
                const std::vector<float>& scales) {
    if (dir_ref().empty() || id.content.empty() || scales.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(dir_ref(), ec);
    const auto p   = file_for(id, layout_digest);
    // Write to a temp and rename, so a crash mid-write cannot leave a short file that
    // the loader would have to be clever about.
    const auto tmp = p.string() + ".tmp";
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
