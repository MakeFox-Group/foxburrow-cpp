#include "foxburrow/h2d_transfer_scope.hpp"
#include "foxburrow/safetensors_metadata.hpp"
#include "foxburrow/versioned_file_cache.hpp"
#include "foxburrow/weight_manifest.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <thread>

namespace {
std::size_t component_bytes = 0;
foxburrow::IoPhaseTotals h2d;

template <typename Operation>
void rejects(Operation&& operation, std::string_view message) {
    try { operation(); }
    catch (const std::runtime_error& e) {
        if (std::string_view(e.what()).find(message) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected rejection: " + std::string(message));
}

std::array<unsigned char, 8> prefix(std::uint64_t length) {
    std::array<unsigned char, 8> out{};
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = (length >> (8 * i)) & 0xff;
    return out;
}

foxburrow::SafetensorsMetadata parse(std::string_view json) {
    const auto length = prefix(json.size());
    return foxburrow::read_safetensors_metadata(8 + json.size(),
        [&](void* out, std::size_t count, std::size_t offset) {
            if (offset == 0) std::memcpy(out, length.data(), count);
            else { assert(offset == 8 && count == json.size()); std::memcpy(out, json.data(), count); }
        });
}

void write_file(const std::filesystem::path& path, const std::string& body) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << body;
}

void metadata_limits(const std::filesystem::path& directory) {
    const auto valid = parse(R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})");
    assert(valid.header["w"]["shape"][0] == 2);
    rejects([] { parse("[]"); }, "must be an object");
    rejects([] { parse("{"); }, "parse error");
    rejects([] { parse(R"({"w":{"shape":3}})"); }, "shape array");

    nlohmann::json rank = {{"w", {{"shape", std::vector<int>(33, 1)}}}};
    rejects([&] { parse(rank.dump()); }, "rank limit");
    std::string deep(20, '[');
    deep += "0";
    deep += std::string(20, ']');
    rejects([&] { parse("{\"__metadata__\": " + deep + "}"); }, "nesting limit");

    std::string many = "{";
    for (std::size_t i = 0; i <= foxburrow::SafetensorsMetadataLimits::tensors; ++i) {
        if (i != 0) many += ',';
        many += "\"w" + std::to_string(i) + "\":{\"shape\":[]}";
    }
    many += '}';
    rejects([&] { parse(many); }, "tensor count limit");

    std::string nodes = "{\"__metadata__\": [";
    for (std::size_t i = 0; i <= foxburrow::SafetensorsMetadataLimits::json_events; ++i) {
        if (i != 0) nodes += ',';
        nodes += '0';
    }
    nodes += "]}";
    rejects([&] { parse(nodes); }, "structure limit");

    // The file is physically sparse. Rejection must occur after exactly the
    // length prefix, without reading or allocating its advertised header.
    const auto path = directory / "huge.safetensors";
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0);
    const std::uint64_t length = 8ULL << 30;
    const auto bytes = prefix(length);
    assert(::write(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size()));
    assert(::ftruncate(fd, static_cast<off_t>(length + 8)) == 0);
    std::size_t total_read = 0;
    rejects([&] {
        foxburrow::read_safetensors_metadata(length + 8,
            [&](void* out, std::size_t count, std::size_t offset) {
                assert(::pread(fd, out, count, static_cast<off_t>(offset)) == static_cast<ssize_t>(count));
                total_read += count;
            });
    }, "100 MB");
    assert(total_read == 8);
    ::close(fd);
}

void versioned_headers(const std::filesystem::path& directory) {
    foxburrow::VersionedFileCache<std::string> cache;
    std::atomic<int> reads = 0;
    const auto loader = [&](const auto& path) {
        ++reads;
        std::ifstream file(path);
        auto text = std::make_shared<std::string>(std::istreambuf_iterator<char>(file),
                                                  std::istreambuf_iterator<char>());
        return foxburrow::VersionedFileCache<std::string>::Loaded{text, text->size()};
    };
    const auto path = directory / "model.safetensors";
    write_file(path, "first");
    std::array<std::shared_ptr<const std::string>, 16> headers;
    std::vector<std::thread> threads;
    for (std::size_t i = 0; i < headers.size(); ++i)
        threads.emplace_back([&, i] { headers[i] = cache.get(path, loader); });
    for (auto& thread : threads) thread.join();
    assert(reads == 1);
    for (const auto& header : headers) assert(header == headers.front());
    assert(cache.get(directory / "." / "model.safetensors", loader) == headers.front());
    assert(reads == 1 && cache.stats().files == 1 && cache.stats().bytes == 5);

    const auto replaced = directory / "replacement";
    write_file(replaced, "second");
    std::filesystem::rename(replaced, path);
    const auto newer = cache.get(path, loader);
    assert(*newer == "second" && *headers.front() == "first" && reads == 2);
    const auto original_time = std::filesystem::last_write_time(path);
    write_file(path, "third!");
    std::filesystem::last_write_time(path, original_time);
    assert(*cache.get(path, loader) == "third!" && reads == 3);

    // Replacement while a cold loader runs must discard that version and retry.
    write_file(path, "start");
    int attempts = 0;
    const auto current = cache.get(path, [&](const auto& source) {
        auto value = loader(source);
        if (++attempts == 1) write_file(source, "finish");
        return value;
    });
    assert(attempts == 2 && *current == "finish");

    const auto excluded = directory / "loras";
    std::filesystem::create_directory(excluded);
    const auto lora = excluded / "a.safetensors";
    write_file(lora, "lora");
    cache.get(lora, loader);
    assert(cache.stats().files == 2);
    cache.exclude(excluded);
    const auto alias = directory / "lora-alias";
    std::filesystem::create_directory_symlink(excluded, alias);
    const int before = reads;
    cache.get(lora, loader);
    cache.get(alias / "a.safetensors", loader);
    assert(reads == before + 2 && cache.stats().files == 1);
    std::filesystem::remove(path);
    assert(!cache.get(path, loader) && cache.stats().files == 0);
}

void weight_manifest() {
    using foxburrow::WeightRequirement;
    const std::vector<WeightRequirement> required = {
        {"model.embedding.weight", {2, 3}, true},
        {"model.layer.weight", {3, 3}, true},
        {"model.norm.weight", {3}, true},
        {"model.derived_buffer", {3}, false}
    };
    struct Entry { std::vector<std::int64_t> shape; };
    std::unordered_map<std::string, Entry> archive;
    for (const auto& weight : required) if (weight.required) archive[weight.name] = {weight.shape};
    const auto lookup = [&](const std::string& name) -> std::optional<Entry> {
        const auto found = archive.find(name);
        if (found == archive.end()) return std::nullopt;
        return found->second;
    };
    const auto validate = [&] { foxburrow::validate_weight_manifest(required, lookup); };
    validate();  // the explicitly optional buffer can be absent
    for (const auto& weight : required) {
        if (!weight.required) continue;
        const auto saved = archive.extract(weight.name);
        rejects(validate, weight.name);
        archive[weight.name] = saved.mapped();
    }
    archive["model.derived_buffer"] = {{3}};
    validate();
    archive["model.derived_buffer"] = {{4}};
    rejects(validate, "model.derived_buffer");
    archive.erase("model.derived_buffer");
    archive["model.layer.weight"] = {{2, 3}};
    rejects(validate, "model.layer.weight");
}

void transfers() {
    { foxburrow::H2DTransferScope copy(128); }
    { foxburrow::H2DTransferScope cpu(256, false); }
    { foxburrow::H2DTransferScope empty(0); }
    rejects([] {
        foxburrow::H2DTransferScope failed(64);
        throw std::runtime_error("copy failed");
    }, "copy failed");
    { foxburrow::H2DTransferScope retry(64); }
    assert(component_bytes == 256 && h2d.bytes == 256 && h2d.calls == 3);
}
}  // namespace

namespace foxburrow {
void add_component_h2d_bytes(std::size_t bytes) { component_bytes += bytes; }
void io_meter_add(IoPhase phase, std::int64_t us, std::uint64_t bytes) noexcept {
    assert(phase == IoPhase::H2D);
    h2d.us += us;
    h2d.bytes += bytes;
    ++h2d.calls;
}
}  // namespace foxburrow

int main() {
    std::string pattern = "/tmp/foxburrow-model-loading-XXXXXX";
    const char* created = ::mkdtemp(pattern.data());
    assert(created != nullptr);
    const std::filesystem::path directory(created);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{directory};
    metadata_limits(directory);
    versioned_headers(directory);
    weight_manifest();
    transfers();
    std::cout << "model loading checks passed\n";
}
