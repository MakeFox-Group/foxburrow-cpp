#include "foxburrow/failure.hpp"
#include "foxburrow/ascii_case.hpp"
#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/prompt_embeddings.hpp"

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <torch/torch.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace foxburrow {

namespace {

constexpr int kMaxVectors = 75;               // what one 75-token chunk can hold
constexpr std::uint64_t kMaxHeaderBytes = 16 * 1024 * 1024;
constexpr std::uintmax_t kMaxFileBytes = kMaxPromptEmbeddingBytes;

std::vector<char> read_file(const std::filesystem::path& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) throw_model_file_error(error.value(), path, "stat");
    if (size < 8 || size > kMaxFileBytes)
        throw NotAPromptEmbedding("size " + std::to_string(size) + " is not that of an embedding");
    std::vector<char> bytes(static_cast<std::size_t>(size));
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) throw_model_file_error(errno ? errno : EIO, path, "open");
    if (!in.read(bytes.data(), static_cast<std::streamsize>(size)) || in.peek() != std::char_traits<char>::eof())
        throw JobFailure(ErrorReason::ModelFileUnreadable, "read failed (or the file changed while it was read)");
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
    if (it == header.end()) throw JobFailure(ErrorReason::ModelUnusable, std::string("no '") + key + "' tensor");
    const auto dtype_name = it->at("dtype").get<std::string>();
    const auto shape = it->at("shape").get<std::vector<std::int64_t>>();
    const auto offsets = it->at("data_offsets").get<std::vector<std::uint64_t>>();
    c10::ScalarType dtype;
    std::uint64_t element = 0;
    if (dtype_name == "F32") { dtype = torch::kFloat32; element = 4; }
    else if (dtype_name == "F16") { dtype = torch::kFloat16; element = 2; }
    else if (dtype_name == "BF16") { dtype = torch::kBFloat16; element = 2; }
    else throw JobFailure(ErrorReason::ModelUnusable, std::string("'") + key + "' is " + dtype_name);
    if (shape.size() != 2 || shape[1] != width || shape[0] < 1 || shape[0] > kMaxVectors)
        throw JobFailure(ErrorReason::ModelUnusable, std::string("'") + key + "' is not [1.." +
                                                         std::to_string(kMaxVectors) + ", " + std::to_string(width) +
                                                         "]");
    // (each bound by subtraction from a known size: nothing here can wrap)
    const std::uint64_t data_bytes = bytes.size() - data_start;
    const std::uint64_t wanted = static_cast<std::uint64_t>(shape[0]) * static_cast<std::uint64_t>(shape[1]) * element;
    if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > data_bytes ||
        offsets[1] - offsets[0] != wanted)
        throw JobFailure(ErrorReason::ModelUnusable, std::string("'") + key + "' has bad offsets");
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
        throw JobFailure(ErrorReason::ModelUnusable, "not a safetensors file");
    const auto header = nlohmann::json::parse(bytes.begin() + 8,
                                              bytes.begin() + 8 + static_cast<std::ptrdiff_t>(header_bytes));
    if (!header.is_object()) throw JobFailure(ErrorReason::ModelUnusable, "not a safetensors file");
    const std::size_t data_start = 8 + static_cast<std::size_t>(header_bytes);
    auto left = read_matrix(bytes, header, data_start, "clip_l", 768);
    auto right = read_matrix(bytes, header, data_start, "clip_g", 1280);
    if (left.size(0) != right.size(0))
        throw JobFailure(ErrorReason::ModelUnusable, "clip_l and clip_g differ in vector count");
    if (!torch::isfinite(left).all().item<bool>() || !torch::isfinite(right).all().item<bool>())
        throw JobFailure(ErrorReason::ModelUnusable, "non-finite values");
    return {std::move(left), std::move(right)};
}

}  // namespace

std::string prompt_embedding_word(std::string_view sha256) {
    return "fbemb" + ascii_lower(sha256);
}

void check_prompt_embedding(const std::filesystem::path& file) {
    const auto bytes = read_file(file);   // (its size is the file's own say; a read that failed is not)
    // (what the reader says of the BYTES: a library's or the machine's failure is not the file's)
    try {
        read_pair(bytes);
    } catch (const NotAPromptEmbedding&) {
        throw;
    } catch (const std::runtime_error& error) {
        throw NotAPromptEmbedding(error.what());
    } catch (const nlohmann::json::exception& error) {
        throw NotAPromptEmbedding(error.what());
    }
}

SdxlPromptEmbedding load_prompt_embedding(const std::filesystem::path& file, std::string_view sha256) {
    const auto key = ascii_lower(sha256);
    SdxlPromptEmbedding embedding;
    embedding.name = prompt_embedding_word(key);
    try {
        const auto bytes = read_file(file);
        // (a file replaced since it was registered is another file: this one is not here)
        if (sha256_of(bytes) != key) throw JobFailure(ErrorReason::ModelUnknown, "its content changed");
        auto [left, right] = read_pair(bytes);
        embedding.clip_l = std::move(left);
        embedding.clip_g = std::move(right);
    } catch (const nlohmann::json::exception& error) {   // (the header's own bytes)
        throw JobFailure(ErrorReason::ModelUnusable, "embedding 'sha256=" + key + "' (" + file.string()
                         + ") does not read: " + error.what());
    } catch (const std::exception& error) {   // (the reason the read gave, by its type)
        const auto failure = with_prefix(failure_of(error),
                                         "embedding 'sha256=" + key + "' (" + file.string() + ") does not read: ");
        throw JobFailure(failure.reason, failure.message);
    }
    return embedding;
}

}  // namespace foxburrow
