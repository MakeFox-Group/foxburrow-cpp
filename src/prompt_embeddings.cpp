#include "foxburrow/prompt_embeddings.hpp"

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace foxburrow {

namespace {

constexpr int kRescanSeconds = 30;
constexpr int kMaxVectors = 75;               // what one 75-token chunk can hold
constexpr std::uint64_t kMaxHeaderBytes = 16 * 1024 * 1024;
// The largest an SDXL embedding can be is 75 x (768 + 1280) fp32 values,
// 600 KiB, and a header: 4 MiB is room to spare, and bounds what a request
// naming 64 of them reads and hashes at submit.
constexpr std::uintmax_t kMaxFileBytes = 4ull * 1024 * 1024;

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

std::vector<char> read_file(const std::filesystem::path& path) {
    const auto size = std::filesystem::file_size(path);
    if (size < 8 || size > kMaxFileBytes)
        throw std::runtime_error("size " + std::to_string(size) + " is not that of an embedding");
    std::vector<char> bytes(static_cast<std::size_t>(size));
    std::ifstream in(path, std::ios::binary);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(size)) || in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("read failed (or the file changed while it was read)");
    return bytes;
}

std::string sha256_of(const std::vector<char>& bytes) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) ||
        !EVP_DigestUpdate(ctx.get(), bytes.data(), bytes.size()) ||
        !EVP_DigestFinal_ex(ctx.get(), digest, &length))
        throw std::runtime_error("sha256 failed");
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(length * 2, '0');
    for (unsigned int i = 0; i < length; ++i) {
        hex[2 * i] = kHex[digest[i] >> 4];
        hex[2 * i + 1] = kHex[digest[i] & 15];
    }
    return hex;
}

// Tensor `key` of the safetensors bytes as host fp32 [rows, width]; throws
// when it is absent, not that shape, or not wholly inside the data section.
torch::Tensor read_matrix(const std::vector<char>& bytes, const nlohmann::json& header, std::size_t data_start,
                          const char* key, std::int64_t width) {
    const auto it = header.find(key);
    if (it == header.end()) throw std::runtime_error(std::string("no '") + key + "' tensor");
    const auto dtype_name = it->at("dtype").get<std::string>();
    const auto shape = it->at("shape").get<std::vector<std::int64_t>>();
    const auto offsets = it->at("data_offsets").get<std::vector<std::uint64_t>>();
    c10::ScalarType dtype;
    std::uint64_t element = 0;
    if (dtype_name == "F32") { dtype = torch::kFloat32; element = 4; }
    else if (dtype_name == "F16") { dtype = torch::kFloat16; element = 2; }
    else if (dtype_name == "BF16") { dtype = torch::kBFloat16; element = 2; }
    else throw std::runtime_error(std::string("'") + key + "' is " + dtype_name);
    if (shape.size() != 2 || shape[1] != width || shape[0] < 1 || shape[0] > kMaxVectors)
        throw std::runtime_error(std::string("'") + key + "' is not [1.." + std::to_string(kMaxVectors) +
                                 ", " + std::to_string(width) + "]");
    // (each bound by subtraction from a known size: nothing here can wrap)
    const std::uint64_t data_bytes = bytes.size() - data_start;
    const std::uint64_t wanted = static_cast<std::uint64_t>(shape[0]) * static_cast<std::uint64_t>(shape[1]) * element;
    if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > data_bytes ||
        offsets[1] - offsets[0] != wanted)
        throw std::runtime_error(std::string("'") + key + "' has bad offsets");
    // (copied into a tensor of its own: the bytes sit at whatever alignment the header left them)
    auto raw = torch::empty({shape[0], shape[1]}, torch::TensorOptions().dtype(dtype));
    std::memcpy(raw.data_ptr(), bytes.data() + data_start + offsets[0], static_cast<std::size_t>(wanted));
    return raw.to(torch::kFloat32).contiguous();
}

// The pair of matrices of a file's bytes, checked as a prompt needs them.
std::pair<torch::Tensor, torch::Tensor> read_pair(const std::vector<char>& bytes) {
    std::uint64_t header_bytes = 0;
    for (int i = 7; i >= 0; --i)
        header_bytes = (header_bytes << 8) | static_cast<unsigned char>(bytes[static_cast<std::size_t>(i)]);
    if (header_bytes == 0 || header_bytes > kMaxHeaderBytes || header_bytes > bytes.size() - 8)
        throw std::runtime_error("not a safetensors file");
    const auto header = nlohmann::json::parse(bytes.begin() + 8,
                                              bytes.begin() + 8 + static_cast<std::ptrdiff_t>(header_bytes));
    if (!header.is_object()) throw std::runtime_error("not a safetensors file");
    const std::size_t data_start = 8 + static_cast<std::size_t>(header_bytes);
    auto left = read_matrix(bytes, header, data_start, "clip_l", 768);
    auto right = read_matrix(bytes, header, data_start, "clip_g", 1280);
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
    std::uint64_t generation = 0;
    bool root_missing = false;   // the walker's own
    std::function<void()> on_change;
    bool in_callback = false;   // the walker is inside on_change (set_on_change waits it out)
    bool starting = false;      // a start() is under way (stop() and another start() wait it out)
    std::thread::id walker;     // the walker's id while it runs, under mu (set_on_change reads it)
    std::thread thread;
    std::condition_variable cv;
    bool stop = false;
    bool running = false;

    // The index file: one line per file walked, "sha256<TAB>size<TAB>time<TAB>path",
    // the hash "-" for a file that did not pass the check (so it is not read
    // again until it changes). A line that does not parse is skipped.
    void load_index() {
        if (index.empty()) return;
        std::ifstream in(index);
        std::string line;
        std::size_t count = 0;
        while (std::getline(in, line)) {
            const auto a = line.find('\t');
            const auto b = a == std::string::npos ? a : line.find('\t', a + 1);
            const auto c = b == std::string::npos ? b : line.find('\t', b + 1);
            if (c == std::string::npos || c + 1 >= line.size()) continue;
            const std::string hash = line.substr(0, a);
            if (hash != "-" && !is_sha256(hash)) continue;
            Seen file;
            const std::string size_text = line.substr(a + 1, b - a - 1);
            if (size_text.empty() || !std::isdigit(static_cast<unsigned char>(size_text.front()))) continue;
            try {
                file.size = std::stoull(size_text);
                file.time = std::filesystem::file_time_type(
                    std::filesystem::file_time_type::duration(std::stoll(line.substr(b + 1, c - b - 1))));
            } catch (const std::exception&) {
                continue;
            }
            // (a file over the cap is no embedding, whatever an older build wrote down for it)
            file.sha256 = hash == "-" || file.size > kMaxFileBytes ? std::string() : hash;
            seen[line.substr(c + 1)] = std::move(file);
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
                out << (file.sha256.empty() ? std::string("-") : file.sha256) << '\t' << file.size << '\t'
                    << static_cast<long long>(file.time.time_since_epoch().count()) << '\t' << path.string() << '\n';
            out.close();
            if (!out) {
                spdlog::warn("[embeddings] index {}: write failed", part);
                return;
            }
        }
        std::filesystem::rename(part, index, ec);
        if (ec) spdlog::warn("[embeddings] index {}: {}", index.string(), ec.message());
    }

    // One walk: re-examine new or changed files, drop vanished ones. True when
    // the advertised set changed. A walk the directory listing broke off, or
    // stop() cut short, is thrown away whole: what it did not reach is not
    // gone. `used` (if given) says whether the walk was kept.
    bool walk(bool* used = nullptr) {
        if (used) *used = false;
        std::map<std::filesystem::path, Seen> previous;
        std::filesystem::path root;
        {
            std::lock_guard lock(mu);
            previous = seen;
            root = dir;
        }
        std::map<std::filesystem::path, Seen> next;
        std::error_code ec;
        // A directory that is not there holds no embeddings: an ordinary,
        // empty walk, said once (and again when it comes back), not a failed
        // one every 30 s.
        if (std::error_code missing; !std::filesystem::exists(root, missing) && !missing) {
            if (!root_missing) spdlog::warn("[embeddings] {} does not exist: no embeddings until it does", root.string());
            root_missing = true;
        } else {
            if (root_missing) spdlog::info("[embeddings] {} is there now", root.string());
            root_missing = false;
        }
        for (auto it = root_missing ? std::filesystem::recursive_directory_iterator()
                                    : std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            {
                // (a stop() does not wait for a long walk: shutdown during a
                // first walk that hashes every file must not hang on it)
                std::lock_guard lock(mu);
                if (stop) return false;
            }
            const auto& entry = *it;
            std::error_code fe;
            if (!entry.is_regular_file(fe) || lower(entry.path().extension().string()) != ".safetensors") continue;
            const auto name = entry.path().filename().string();
            if (!name.empty() && name.front() == '.') continue;   // a download still in progress
            // (a name the index cannot hold on one line is not one this store serves)
            if (entry.path().string().find_first_of("\t\n\r") != std::string::npos) continue;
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
                const auto bytes = read_file(entry.path());
                read_pair(bytes);
                now.sha256 = sha256_of(bytes);
            } catch (const std::exception& error) {
                spdlog::warn("[embeddings] {}: left out ({})", entry.path().string(), error.what());
            }
            next[entry.path()] = std::move(now);
        }
        if (ec) {
            spdlog::warn("[embeddings] walking {}: {} (this walk is not used)", root.string(), ec.message());
            return false;
        }
        std::map<std::string, std::filesystem::path> hashes;
        for (const auto& [path, file] : next)
            if (!file.sha256.empty()) hashes.emplace(file.sha256, path);
        const bool files_changed = next.size() != previous.size() ||
            !std::equal(next.begin(), next.end(), previous.begin(), [](const auto& a, const auto& b) {
                return a.first == b.first && a.second.size == b.second.size && a.second.time == b.second.time &&
                       a.second.sha256 == b.second.sha256;
            });
        // (not while the directory is gone: when it comes back, what was there need not be read again)
        if (files_changed && !root_missing) save_index(next);
        if (used) *used = true;
        std::lock_guard lock(mu);
        const bool changed = hashes.size() != by_hash.size() ||
            !std::equal(hashes.begin(), hashes.end(), by_hash.begin(),
                        [](const auto& a, const auto& b) { return a.first == b.first; });
        seen = std::move(next);
        by_hash = std::move(hashes);
        if (changed) ++generation;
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
        std::unique_lock lock(s.mu);
        // (one start() at a time: a second one waits for the first to finish,
        // then finds the store running, or not, as the first left it)
        s.cv.wait(lock, [&] { return !s.starting; });
        if (s.running || dir.empty()) return;
        s.dir = dir;
        s.index = index;
        s.stop = false;
        s.running = true;
        s.starting = true;
    }
    // Anything that ends start() before the walker exists (the index
    // throwing, the thread not being made) leaves the store not
    // running, so a later start() can try again. Either way start() is over:
    // stop() and another start(), which wait while it runs, may go on.
    struct EndOfStart {
        State& s;
        bool made = false;
        ~EndOfStart() {
            std::lock_guard lock(s.mu);
            if (!made) s.running = false;
            s.starting = false;
            s.cv.notify_all();
        }
    } guard{s};
    {
        std::lock_guard lock(s.mu);
        s.load_index();
    }
    // (registered after the state exists, so it runs before the state is
    // destroyed: an early return from main must not destroy a running thread)
    static const bool stopped_at_exit = [] {
        std::atexit([] { EmbeddingStore::instance().stop(); });
        return true;
    }();
    (void)stopped_at_exit;
    // Every walk, the first included, runs on the walker thread, like the
    // LoRA hashers: start-up does not wait for it. Until the first walk ends
    // the store holds nothing, and the bot learns of what it finds through
    // on_change (an inventory delta), as with any file added later. With an
    // index, the first walk only stats the files it already knows.
    std::unique_lock thread_lock(s.mu);
    s.thread = std::thread([&s, dir] {
        {
            std::lock_guard lock(s.mu);
            s.walker = std::this_thread::get_id();
        }
        for (bool first = true;; first = false) {
            if (!first) {
                std::unique_lock lock(s.mu);
                if (s.cv.wait_for(lock, std::chrono::seconds(kRescanSeconds), [&] { return s.stop; })) {
                    s.walker = {};
                    return;
                }
            }
            try {
                const auto begun = std::chrono::steady_clock::now();
                bool used = false;
                const bool changed = s.walk(&used);
                if (first && used) {
                    std::size_t count = 0;
                    {
                        std::lock_guard lock(s.mu);
                        count = s.by_hash.size();
                    }
                    spdlog::info("[embeddings] {}: {} embedding(s) in {} ms", dir.string(), count,
                                 std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - begun).count());
                }
                if (!changed) continue;
                std::function<void()> callback;
                std::size_t count = 0;
                {
                    std::lock_guard lock(s.mu);
                    callback = s.on_change;
                    count = s.by_hash.size();
                    s.in_callback = static_cast<bool>(callback);
                }
                spdlog::info("[embeddings] now {} embedding(s)", count);
                if (callback) {
                    try {
                        callback();
                    } catch (...) {
                        std::lock_guard lock(s.mu);
                        s.in_callback = false;
                        s.cv.notify_all();
                        throw;
                    }
                    std::lock_guard lock(s.mu);
                    s.in_callback = false;
                    s.cv.notify_all();
                }
            } catch (const std::exception& error) {
                spdlog::error("[embeddings] walk failed (next one in {} s): {}", kRescanSeconds, error.what());
            } catch (...) {
                spdlog::error("[embeddings] walk failed with a non-std exception (next one in {} s)", kRescanSeconds);
            }
        }
    });
    guard.made = true;
}

void EmbeddingStore::stop() {
    auto& s = state();
    {
        std::unique_lock lock(s.mu);
        // (a start() under way is let finish: its walker, if it makes one, is
        // joined below, a first walk still running included)
        s.cv.wait(lock, [&] { return !s.starting; });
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
    std::unique_lock lock(s.mu);
    s.on_change = std::move(callback);
    // (a call already under way finishes before this returns: whoever clears
    // the callback can then let its target go; never called from inside it)
    if (std::this_thread::get_id() != s.walker)
        s.cv.wait(lock, [&] { return !s.in_callback; });
}

bool EmbeddingStore::has(std::string_view sha256) const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    return s.by_hash.count(lower(sha256)) != 0;
}

EmbeddingStore::Snapshot EmbeddingStore::snapshot() const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    Snapshot out;
    out.generation = s.generation;
    out.hashes.reserve(s.by_hash.size());
    for (const auto& [hash, _] : s.by_hash) out.hashes.push_back(hash);
    return out;
}

std::uint64_t EmbeddingStore::generation() const {
    auto& s = state();
    std::lock_guard lock(s.mu);
    return s.generation;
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
            throw std::runtime_error("embedding 'sha256=" + key + "' is not available on this burrow");
        path = it->second;
    }
    SdxlPromptEmbedding embedding;
    embedding.name = prompt_embedding_word(key);
    try {
        const auto bytes = read_file(path);
        if (sha256_of(bytes) != key) throw std::runtime_error("its content changed");
        auto [left, right] = read_pair(bytes);
        embedding.clip_l = std::move(left);
        embedding.clip_g = std::move(right);
    } catch (const std::exception& error) {
        throw std::runtime_error("embedding 'sha256=" + key + "' (" + path.string() + ") does not read: " + error.what());
    }
    return embedding;
}

}  // namespace foxburrow
