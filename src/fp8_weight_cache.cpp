#include "foxburrow/fp8_weight_cache.hpp"

#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"
#include "foxburrow/weights.hpp"

#include <spdlog/spdlog.h>

#include <chrono>
#include <map>
#include <mutex>
#include <string>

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
constexpr const char* kVersion = "1";

}  // namespace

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
    stem += "-sm" + std::to_string(id.arch);
    if (!id.policy.empty()) stem += "-" + safe(id.policy);
    return d / (stem + ".safetensors");
}

std::shared_ptr<const Weights> load(const WeightId& id, const std::string& label,
                                    const std::string& prefix, c10::ScalarType dtype) {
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
            || !want("fb_arch", std::to_string(id.arch))
            || !want("fb_policy", id.policy)) {
            spdlog::warn("[fp8w] {} exists but its identity does not match — ignoring",
                         p.filename().string());
            return nullptr;
        }

        const auto keys = f->keys();
        if (keys.empty()) return nullptr;

        auto w = std::make_shared<Weights>(label, prefix, dtype, /*home_node=*/-1);
        for (const auto& k : keys) w->insert(k, f->materialize(k));
        w->finalize();

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        spdlog::info("[fp8w] HIT {} — {} tensors, {} MiB, {} ms (no bf16 read, "
                     "no quantise)", p.filename().string(), keys.size(),
                     w->bytes() >> 20, ms);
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

bool save(const WeightId& id, const Weights& w) {
    const auto p = weight_path(id);
    if (p.empty()) return false;
    std::error_code ec;
    if (std::filesystem::exists(p, ec)) return true;   // already cached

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
        {"fb_arch",    std::to_string(id.arch)},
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
    return true;
}

}  // namespace foxburrow::fp8w
