#include "foxburrow/config.hpp"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow {

const std::set<std::string>& known_capabilities() {
    static const std::set<std::string> caps = {
        "sdxl",
        "sdxl_hires",
        "sd15",
        "sd15_hires",
        "zimage",
        "zimage_hires",
        "upscale",
        "tags",
        "bgremove",
        "vlm",
    };
    return caps;
}

bool gpu_has_capability(const GpuConfig& g, const std::string& cap) {
    return g.capabilities.count(cap) > 0;
}

// ---------------------------------------------------------------------------
// Tiny line-based INI parser. Section headers `[name]`, then `key = value`
// lines. Comments start with `#` or `;`. Whitespace around keys and values
// is trimmed. Values containing `,` are split on demand by caller helpers.
// ---------------------------------------------------------------------------

namespace {

std::string trim(std::string s) {
    auto not_ws = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_ws));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_ws).base(), s.end());
    return s;
}

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            auto t = trim(cur);
            if (!t.empty()) out.push_back(std::move(t));
            cur.clear();
        } else {
            cur += c;
        }
    }
    auto t = trim(cur);
    if (!t.empty()) out.push_back(std::move(t));
    return out;
}

bool parse_bool(const std::string& v) {
    auto lv = to_lower(trim(v));
    return lv == "true" || lv == "yes" || lv == "1" || lv == "on";
}

int parse_int(const std::string& v) {
    return std::stoi(trim(v));
}

using Section = std::unordered_map<std::string, std::string>;
using Ini = std::vector<std::pair<std::string, Section>>;  // ordered

Ini parse_ini(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("config: cannot open " + path.string());
    }
    Ini ini;
    std::string current_section;
    Section current;
    std::string line;
    int lineno = 0;
    auto flush_section = [&]() {
        if (!current_section.empty() || !current.empty()) {
            ini.emplace_back(current_section, std::move(current));
            current.clear();
        }
    };
    while (std::getline(f, line)) {
        ++lineno;
        auto s = trim(line);
        if (s.empty() || s[0] == '#' || s[0] == ';') continue;
        if (s.front() == '[' && s.back() == ']') {
            flush_section();
            current_section = s.substr(1, s.size() - 2);
            continue;
        }
        const auto eq = s.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("config: " + path.string() + ":" +
                std::to_string(lineno) + ": expected `key = value`");
        }
        auto k = trim(s.substr(0, eq));
        auto v = trim(s.substr(eq + 1));
        // Strip any inline `#` / `;` comment (only if preceded by whitespace
        // or at start, so URLs with `#` survive — not a concern for our keys
        // but worth being conservative).
        for (size_t i = 0; i < v.size(); ++i) {
            if ((v[i] == '#' || v[i] == ';') &&
                (i == 0 || std::isspace(static_cast<unsigned char>(v[i - 1]))))
            {
                v = trim(v.substr(0, i));
                break;
            }
        }
        current[k] = v;
    }
    flush_section();
    return ini;
}

// Find a section by exact name; returns nullptr if missing.
const Section* find_section(const Ini& ini, const std::string& name) {
    for (const auto& [n, s] : ini) {
        if (n == name) return &s;
    }
    return nullptr;
}

// Find all sections whose name starts with `prefix` (case-sensitive).
std::vector<std::pair<std::string, const Section*>>
find_sections_with_prefix(const Ini& ini, const std::string& prefix) {
    std::vector<std::pair<std::string, const Section*>> out;
    for (const auto& [n, s] : ini) {
        if (n.rfind(prefix, 0) == 0) out.emplace_back(n, &s);
    }
    return out;
}

template <typename T>
T get_or(const Section& s, const std::string& key, T fallback);

template <>
std::string get_or<std::string>(const Section& s, const std::string& key, std::string fallback) {
    auto it = s.find(key);
    return (it == s.end()) ? std::move(fallback) : it->second;
}
template <>
int get_or<int>(const Section& s, const std::string& key, int fallback) {
    auto it = s.find(key);
    return (it == s.end()) ? fallback : parse_int(it->second);
}
template <>
bool get_or<bool>(const Section& s, const std::string& key, bool fallback) {
    auto it = s.find(key);
    return (it == s.end()) ? fallback : parse_bool(it->second);
}

std::optional<int> get_opt_int(const Section& s, const std::string& key) {
    auto it = s.find(key);
    if (it == s.end()) return std::nullopt;
    return parse_int(it->second);
}

}  // namespace

Config load_config_from_ini(const std::filesystem::path& path) {
    auto ini = parse_ini(path);
    Config c;

    if (auto* s = find_section(ini, "server")) {
        c.server.address        = get_or<std::string>(*s, "address",        c.server.address);
        c.server.port           = get_or<int>(*s, "port",                   c.server.port);
        c.server.io_threads     = get_or<int>(*s, "io_threads",             c.server.io_threads);
        c.server.hasher_threads = get_or<int>(*s, "hasher_threads",         c.server.hasher_threads);
        c.server.enabled        = get_or<bool>(*s, "enabled",               c.server.enabled);
        c.server.api_token      = get_or<std::string>(*s, "api_token",      c.server.api_token);
    }

    if (auto* s = find_section(ini, "dirs")) {
        if (auto it = s->find("checkpoints"); it != s->end()) c.dirs.checkpoints = it->second;
        if (auto it = s->find("loras");       it != s->end()) c.dirs.loras       = it->second;
        if (auto it = s->find("zimage");      it != s->end()) c.dirs.zimage      = it->second;
        if (auto it = s->find("upscalers");   it != s->end()) c.dirs.upscalers   = it->second;
        if (auto it = s->find("taggers");     it != s->end()) c.dirs.taggers     = it->second;
        if (auto it = s->find("bgremovers");  it != s->end()) c.dirs.bgremovers  = it->second;
        if (auto it = s->find("vlm");         it != s->end()) c.dirs.vlm         = it->second;
        if (auto it = s->find("vaes");        it != s->end()) c.dirs.vaes        = it->second;
    }

    if (auto* s = find_section(ini, "vae")) {
        c.vae.sdxl   = get_or<std::string>(*s, "sdxl",   "");
        c.vae.sd15   = get_or<std::string>(*s, "sd15",   "");
        c.vae.zimage = get_or<std::string>(*s, "zimage", "");
    }

    if (auto* s = find_section(ini, "tokenizers")) {
        if (auto it = s->find("clip");  it != s->end()) c.tokenizers.clip  = it->second;
        if (auto it = s->find("qwen3"); it != s->end()) c.tokenizers.qwen3 = it->second;
    }

    if (auto* s = find_section(ini, "caches")) {
        c.caches.checkpoint_gib = get_or<int>(*s, "checkpoint_gib", c.caches.checkpoint_gib);
        c.caches.lora_gib       = get_or<int>(*s, "lora_gib",       c.caches.lora_gib);
        c.caches.vae_gib        = get_or<int>(*s, "vae_gib",        c.caches.vae_gib);
    }

    if (auto* s = find_section(ini, "defaults")) {
        c.defaults.batch_window_ms       = get_or<int>(*s, "batch_window_ms",       c.defaults.batch_window_ms);
        c.defaults.batch_max             = get_or<int>(*s, "batch_max",             c.defaults.batch_max);
        c.defaults.vae_tile_batch        = get_or<int>(*s, "vae_tile_batch",        c.defaults.vae_tile_batch);
        c.defaults.upscale_tile_batch    = get_or<int>(*s, "upscale_tile_batch",    c.defaults.upscale_tile_batch);
        c.defaults.cudnn_workspace_mib   = get_or<int>(*s, "cudnn_workspace_mib",   c.defaults.cudnn_workspace_mib);
        c.defaults.max_input_edge        = get_or<int>(*s, "max_input_edge",        c.defaults.max_input_edge);
        c.defaults.max_output_edge       = get_or<int>(*s, "max_output_edge",       c.defaults.max_output_edge);
        c.defaults.cache_interval        = get_or<int>(*s, "cache_interval",        c.defaults.cache_interval);
        c.defaults.cache_branch_id       = get_or<int>(*s, "cache_branch_id",       c.defaults.cache_branch_id);
        c.defaults.hires_cache_interval  = get_or<int>(*s, "hires_cache_interval",  c.defaults.hires_cache_interval);
    }

    for (auto [name, sptr] : find_sections_with_prefix(ini, "GPU-")) {
        const Section& s = *sptr;
        GpuConfig g;
        g.uuid     = name;     // includes the "GPU-" prefix to match cudaDeviceGetUuid
        g.name     = get_or<std::string>(s, "name", "");
        g.enabled  = get_or<bool>(s, "enabled", true);
        const auto role_str = get_or<std::string>(s, "role", "mixed");
        if      (role_str == "primary") g.role = GpuRole::Primary;
        else if (role_str == "aux")     g.role = GpuRole::Aux;
        else if (role_str == "mixed")   g.role = GpuRole::Mixed;
        else {
            spdlog::warn("config: [{}]: unknown role '{}' (using 'mixed')", name, role_str);
            g.role = GpuRole::Mixed;
        }
        for (const auto& m : split_csv(get_or<std::string>(s, "pinned", ""))) {
            g.pinned_models.insert(m);
        }
        for (const auto& cap : split_csv(get_or<std::string>(s, "capabilities", ""))) {
            if (!known_capabilities().count(cap)) {
                spdlog::warn("config: [{}]: unknown capability '{}' (will be ignored)",
                             name, cap);
            }
            g.capabilities.insert(cap);
        }
        g.batch_window_ms       = get_opt_int(s, "batch_window_ms");
        g.batch_max             = get_opt_int(s, "batch_max");
        g.vae_tile_batch        = get_opt_int(s, "vae_tile_batch");
        g.upscale_tile_batch    = get_opt_int(s, "upscale_tile_batch");
        g.cudnn_workspace_mib   = get_opt_int(s, "cudnn_workspace_mib");
        g.max_input_edge        = get_opt_int(s, "max_input_edge");
        g.max_output_edge       = get_opt_int(s, "max_output_edge");
        c.gpus.push_back(std::move(g));
    }

    return c;
}

// ---------------------------------------------------------------------------
// CUDA UUID lookup. Format the 16 raw bytes the same way nvidia-smi -L does:
//   GPU-XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX
// ---------------------------------------------------------------------------

std::string cuda_device_uuid(int device_index) {
    // CUDA 13 removed the standalone `cudaDeviceGetUuid` runtime call; the
    // canonical 16-byte UUID still lives in cudaDeviceProp::uuid.
    cudaDeviceProp prop{};
    auto err = cudaGetDeviceProperties(&prop, device_index);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceProperties: ") +
                                 cudaGetErrorString(err));
    }
    const cudaUUID_t& u = prop.uuid;
    auto hex2 = [](unsigned char b) {
        static const char* h = "0123456789abcdef";
        std::string s(2, ' ');
        s[0] = h[(b >> 4) & 0xF];
        s[1] = h[b & 0xF];
        return s;
    };
    std::ostringstream os;
    os << "GPU-";
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(u.bytes);
    static const int section_sizes[] = {4, 2, 2, 2, 6};
    int idx = 0;
    for (int si = 0; si < 5; ++si) {
        if (si > 0) os << '-';
        for (int j = 0; j < section_sizes[si]; ++j) {
            os << hex2(bytes[idx++]);
        }
    }
    return os.str();
}

std::filesystem::path resolve_vae_path(const std::string& name_or_path,
                                       const std::filesystem::path& vaes_dir)
{
    if (name_or_path.empty()) return {};
    std::filesystem::path p(name_or_path);
    // Path-shaped values (absolute or contain a separator) are taken as-is.
    // Anything else is treated as a stem under the configured vaes dir.
    if (p.is_absolute() || name_or_path.find('/') != std::string::npos) {
        return p;
    }
    if (vaes_dir.empty()) return {};
    return vaes_dir / (name_or_path + ".safetensors");
}

}  // namespace foxburrow
