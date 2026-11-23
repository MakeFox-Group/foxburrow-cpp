#include "foxburrow/prompt_embeddings.hpp"

#include "foxburrow/checksum.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace foxburrow {

namespace {

constexpr int kRescanSeconds = 30;
constexpr int kMaxVectors = 75;               // what one 75-token chunk can hold
constexpr std::uint64_t kMaxHeaderBytes = 16 * 1024 * 1024;
constexpr std::uintmax_t kMaxFileBytes = 64ull * 1024 * 1024;   // an SDXL embedding is KBs to a few MB

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_sha256(std::string_view text) {
    return text.size() == 64 && std::all_of(text.begin(), text.end(), [](char c) {
        return std::isxdigit(static_cast<unsigned char>(c)) != 0;
    });
}

// The file's bytes, its JSON header and where the data section starts.
struct SafetensorsBytes {
    std::vector<char> bytes;
    nlohmann::json header;
    std::size_t data_start = 0;
};

SafetensorsBytes read_safetensors(const std::filesystem::path& path) {
    const auto size = std::filesystem::file_size(path);
    if (size < 8 || size > kMaxFileBytes)
        throw std::runtime_error("size " + std::to_string(size) + " is not that of an embedding");
    SafetensorsBytes file;
    file.bytes.resize(static_cast<std::size_t>(size));
    std::ifstream in(path, std::ios::binary);
    if (!in.read(file.bytes.data(), static_cast<std::streamsize>(size)))
        throw std::runtime_error("read failed");
    std::uint64_t header_bytes = 0;
    for (int i = 7; i >= 0; --i)
        header_bytes = (header_bytes << 8) | static_cast<unsigned char>(file.bytes[static_cast<std::size_t>(i)]);
    if (header_bytes == 0 || header_bytes > kMaxHeaderBytes || 8 + header_bytes > size)
        throw std::runtime_error("not a safetensors file");
    file.header = nlohmann::json::parse(file.bytes.begin() + 8,
                                        file.bytes.begin() + 8 + static_cast<std::ptrdiff_t>(header_bytes));
    if (!file.header.is_object()) throw std::runtime_error("not a safetensors file");
    file.data_start = 8 + static_cast<std::size_t>(header_bytes);
    return file;
}

// Tensor `key` as host fp32 [rows, width]; throws when it is absent or not that shape.
torch::Tensor read_matrix(const SafetensorsBytes& file, const char* key, std::int64_t width) {
    const auto it = file.header.find(key);
    if (it == file.header.end()) throw std::runtime_error(std::string("no '") + key + "' tensor");
    const auto dtype_name = it->at("dtype").get<std::string>();
    const auto shape = it->at("shape").get<std::vector<std::int64_t>>();
    const auto offsets = it->at("data_offsets").get<std::vector<std::uint64_t>>();
    c10::ScalarType dtype;
    std::size_t element = 0;
    if (dtype_name == "F32") { dtype = torch::kFloat32; element = 4; }
    else if (dtype_name == "F16") { dtype = torch::kFloat16; element = 2; }
    else if (dtype_name == "BF16") { dtype = torch::kBFloat16; element = 2; }
    else throw std::runtime_error(std::string("'") + key + "' is " + dtype_name);
    if (shape.size() != 2 || shape[1] != width || shape[0] < 1 || shape[0] > kMaxVectors)
        throw std::runtime_error(std::string("'") + key + "' is not [1.." + std::to_string(kMaxVectors) +
                                 ", " + std::to_string(width) + "]");
    if (offsets.size() != 2 || offsets[1] < offsets[0] ||
        offsets[1] - offsets[0] != static_cast<std::uint64_t>(shape[0] * shape[1]) * element ||
        file.data_start + offsets[1] > file.bytes.size())
        throw std::runtime_error(std::string("'") + key + "' has bad offsets");
    auto* data = const_cast<char*>(file.bytes.data() + file.data_start + offsets[0]);
    return torch::from_blob(data, {shape[0], shape[1]}, torch::TensorOptions().dtype(dtype))
        .to(torch::kFloat32).clone().contiguous();
}

// The pair of matrices, checked to agree on the vector count.
std::pair<torch::Tensor, torch::Tensor> read_pair(const std::filesystem::path& path) {
    const auto file = read_safetensors(path);
    auto left = read_matrix(file, "clip_l", 768);
    auto right = read_matrix(file, "clip_g", 1280);
    if (left.size(0) != right.size(0)) throw std::runtime_error("clip_l and clip_g differ in vector count");
    if (!torch::isfinite(left).all().item<bool>() || !torch::isfinite(right).all().item<bool>())
        throw std::runtime_error("non-finite values");
    return {std::move(left), std::move(right)};
}

}  // namespace

std::string prompt_embedding_word(std::string_view sha256) {
    return "fbemb" + lower(sha256);
}

struct EmbeddingStore::State {
    struct Seen {
        std::uintmax_t size = 0;
        std::filesystem::file_time_type time{};
        std::string sha256;   // empty: did not pass the check
    };
    mutable std::mutex mu;
    std::filesystem::path dir;
    std::filesystem::path index;
    std::map<std::filesystem::path, Seen> seen;   // every file walked, by path
    std::map<std::string, std::filesystem::path> by_hash;
    std::function<void()> on_change;
    std::thread thread;
    std::condition_variable cv;
    bool stop = false;
    bool running = false;

    // The index file: one line per file walked, "sha256 size time path", the
    // hash "-" for a file that did not pass the check (so it is not read again
    // until it changes). A line that does not parse is skipped.
    void load_index() {
        if (index.empty()) return;
        std::ifstream in(index);
        std::string line;
        std::size_t count = 0;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            std::string hash;
            std::uintmax_t size = 0;
            long long ticks = 0;
            if (!(fields >> hash >> size >> ticks)) continue;
            std::string path;
            std::getline(fields >> std::ws, path);
            if (path.empty() || (hash != "-" && !is_sha256(hash))) continue;
            Seen file;
            file.size = size;
            file.time = std::filesystem::file_time_type(std::filesystem::file_time_type::duration(ticks));
            file.sha256 = hash == "-" ? std::string() : hash;
            seen[path] = std::move(file);
            ++count;
        }
        if (count) spdlog::info("[embeddings] index {}: {} file(s) known", index.string(), count);
    }

    void save_index(const std::map<std::filesystem::path, Seen>& files) const {
        if (index.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(index.parent_path(), ec);
        const auto part = index.string() + ".part";
        {
            std::ofstream out(part, std::ios::trunc);
            for (const auto& [path, file] : files)
                out << (file.sha256.empty() ? std::string("-") : file.sha256) << ' ' << file.size << ' '
                    << static_cast<long long>(file.time.time_since_epoch().count()) << ' ' << path.string() << '\n';
            if (!out) {
                spdlog::warn("[embeddings] index {}: write failed", part);
                return;
            }
        }
        std::filesystem::rename(part, index, ec);
        if (ec) spdlog::warn("[embeddings] index {}: {}", index.string(), ec.message());
    }

    // One walk: re-examine new or changed files, drop vanished ones. True when
    // the advertised set changed.
    bool walk() {
        std::map<std::filesystem::path, Seen> previous;
        std::filesystem::path root;
        {
            std::lock_guard lock(mu);
            previous = seen;
            root = dir;
        }
        std::map<std::filesystem::path, Seen> next;
        std::error_code ec;
        for (auto it = std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            const auto& entry = *it;
            std::error_code fe;
            if (!entry.is_regular_file(fe) || lower(entry.path().extension().string()) != ".safetensors") continue;
            const auto name = entry.path().filename().string();
            if (!name.empty() && name.front() == '.') continue;   // a download still in progress
            Seen now;
            now.size = entry.file_size(fe);
            if (fe) continue;
            now.time = entry.last_write_time(fe);
            if (fe) continue;
            if (const auto old = previous.find(entry.path());
                old != previous.end() && old->second.size == now.size && old->second.time == now.time) {
                next[entry.path()] = old->second;
                continue;
            }
            try {
                read_pair(entry.path());
                now.sha256 = lower(sha256_file(entry.path()));
            } catch (const std::exception& error) {
                spdlog::warn("[embeddings] {}: left out ({})", entry.path().string(), error.what());
            }
            next[entry.path()] = std::move(now);
        }
        if (ec) spdlog::warn("[embeddings] walking {}: {}", root.string(), ec.message());
        std::map<std::string, std::filesystem::path> hashes;
        for (const auto& [path, file] : next)
            if (!file.sha256.empty()) hashes.emplace(file.sha256, path);
        const bool files_changed = next.size() != previous.size() ||
            !std::equal(next.begin(), next.end(), previous.begin(), [](const auto& a, const auto& b) {
                return a.first == b.first && a.second.size == b.second.size && a.second.time == b.second.time &&
                       a.second.sha256 == b.second.sha256;
            });
        if (files_changed) save_index(next);
        std::lock_guard lock(mu);
        const bool changed = [&] {
            if (hashes.size() != by_hash.size()) return true;
            for (auto a = hashes.begin(), b = by_hash.begin(); a != hashes.end(); ++a, ++b)
                if (a->first != b->first) return true;
            return false;
        }();
        seen = std::move(next);
        by_hash = std::move(hashes);
        return changed;
    }
};

EmbeddingStore& EmbeddingStore::instance() {
    static EmbeddingStore store;
    return store;
}

EmbeddingStore::State& EmbeddingStore::state() const {
    static State state;
    return state;
}

void EmbeddingStore::start(const std::filesystem::path& dir, const std::filesystem::path& index) {
    auto& s = state();
    {
        std::lock_guard lock(s.mu);
        if (s.running || dir.empty()) return;
        s.dir = dir;
        s.index = index;
        s.stop = false;
        s.running = true;
        s.load_index();
    }
    const auto begun = std::chrono::steady_clock::now();
    s.walk();
    spdlog::info("[embeddings] {}: {} embedding(s) in {} ms", dir.string(), hashes().size(),
                 std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begun).count());
    s.thread = std::thread([&s] {
        for (;;) {
            {
                std::unique_lock lock(s.mu);
                if (s.cv.wait_for(lock, std::chrono::seconds(kRescanSeconds), [&] { return s.stop; })) return;
            }
            try {
                if (!s.walk()) continue;
                std::function<void()> callback;
                std::size_t count = 0;
                {
                    std::lock_guard lock(s.mu);
                    callback = s.on_change;
                    count = s.by_hash.size();
                }
                spdlog::info("[embeddings] now {} embedding(s)", count);
                if (callback) callback();
            } catch (const std::exception& error) {
                spdlog::error("[embeddings] walk failed (next one in {} s): {}", kRescanSeconds, error.what());
            }
        }
    });
}

void EmbeddingStore::stop() {
    auto& s = state();
    {
        std::lock_guard lock(s.mu);
        if (!s.running) return;
        s.stop = true;
    }
    s.cv.notify_all();
    if (s.thread.joinable()) s.thread.join();
    std::lock_guard lock(s.mu);
    s.running = false;
}

void EmbeddingStore::set_on_change(std::function<void()> callback) {
    auto& s = state();
    std::lock_guard lock(s.mu);
    s.on_change = std::move(callback);
}

bool EmbeddingStore::has(std::string_view sha256) const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    return s.by_hash.count(lower(sha256)) != 0;
}

std::vector<std::string> EmbeddingStore::hashes() const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    std::vector<std::string> out;
    out.reserve(s.by_hash.size());
    for (const auto& [hash, _] : s.by_hash) out.push_back(hash);
    return out;
}

SdxlPromptEmbedding EmbeddingStore::load(std::string_view sha256) const {
    if (!is_sha256(sha256)) throw std::invalid_argument("embedding '" + std::string(sha256) + "' is not a sha256");
    const auto key = lower(sha256);
    std::filesystem::path path;
    {
        auto& s = state();
        std::lock_guard lock(s.mu);
        const auto it = s.by_hash.find(key);
        if (it == s.by_hash.end())
            throw std::runtime_error("embedding '" + key + "' is not available on this burrow");
        path = it->second;
    }
    SdxlPromptEmbedding embedding;
    embedding.name = prompt_embedding_word(key);
    try {
        auto [left, right] = read_pair(path);
        embedding.clip_l = std::move(left);
        embedding.clip_g = std::move(right);
    } catch (const std::exception& error) {
        throw std::runtime_error("embedding '" + key + "' (" + path.string() + ") does not read: " + error.what());
    }
    return embedding;
}

}  // namespace foxburrow
