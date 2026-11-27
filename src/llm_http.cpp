#include "foxburrow/llm_http.hpp"

#include "foxburrow/embed_local.hpp"
#include "foxburrow/gemma4_chat.hpp"
#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/llm_service.hpp"
#include "foxburrow/socket_deadline.hpp"

#include <boost/asio/write.hpp>
#include <nlohmann/json.hpp>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <spdlog/spdlog.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <istream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

namespace foxburrow {

namespace {

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
using tcp = asio::ip::tcp;
using Json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

constexpr std::string_view kPrefix = "/api/v1/llm/";
constexpr auto kIoTimeout = std::chrono::seconds(30);
// A streamed reply with nothing to send for this long sends an SSE comment,
// which keeps proxies from closing it and finds a client that has gone.
constexpr auto kKeepalive = std::chrono::seconds(15);
// A request whose engine produces nothing for this long has failed (from its
// admission: a request waiting its turn has not stalled).
constexpr auto kStall = std::chrono::minutes(5);
// A request (waiting its turn or running) looks this often, when nothing
// comes from the engine, for a client that has gone.
constexpr auto kPeerPoll = std::chrono::seconds(1);

std::string dump(const Json& j) { return j.dump(-1, ' ', false, Json::error_handler_t::replace); }

// The client closed or reset its connection: a peek reads its end (0) or an
// error other than "nothing yet". (A client that shuts down its sending side
// after its request reads as gone too.)
bool peer_gone(tcp::socket& socket) {
    char peek = 0;
    const auto got = ::recv(socket.native_handle(), &peek, 1, MSG_PEEK | MSG_DONTWAIT);
    return got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

std::string random_id(const char* prefix) {
    unsigned char bytes[12];
    if (RAND_bytes(bytes, sizeof bytes) != 1) throw std::runtime_error("RAND_bytes failed");
    std::string out = prefix;
    char hex[3];
    for (const auto b : bytes) {
        std::snprintf(hex, sizeof hex, "%02x", b);
        out += hex;
    }
    return out;
}

std::int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// True when the connection can serve another request; `sent`, when given,
// says whether the response went out at all.
bool write_response(tcp::socket& socket, unsigned version, bool keep_alive, http::status status, const Json& body,
                    bool* sent = nullptr) {
    http::response<http::string_body> res{status, version};
    res.set(http::field::server, "foxburrow-cpp/0.1");
    res.set(http::field::content_type, "application/json");
    res.keep_alive(keep_alive);
    res.body() = dump(body);
    res.prepare_payload();
    beast::error_code ec;
    {
        SocketDeadline deadline(socket, kIoTimeout);
        http::write(socket, res, ec);
    }
    if (sent) *sent = !ec;
    return !ec && keep_alive;
}

// OpenAI's error envelope, with the burrow's code for routing decisions.
Json error_body(std::string_view message, std::string_view type, std::string_view code) {
    return {{"error", {{"message", message}, {"type", type}, {"code", code}}}};
}

bool key_ok(const http::request<http::empty_body>& req, const std::string& key) {
    const auto auth = req.find(http::field::authorization);
    if (auth == req.end()) return false;
    const std::string_view v(auth->value().data(), auth->value().size());
    constexpr std::string_view bearer = "Bearer ";
    if (v.size() <= bearer.size() || v.substr(0, bearer.size()) != bearer) return false;
    const auto supplied = v.substr(bearer.size());
    return supplied.size() == key.size() && CRYPTO_memcmp(supplied.data(), key.data(), key.size()) == 0;
}

// A refusal with its own status and code (the other refusals map from the
// standard exception types in handle_llm_request).
struct ApiError : std::runtime_error {
    ApiError(http::status s, std::string c, const std::string& message)
        : std::runtime_error(message), status(s), code(std::move(c)) {}
    http::status status;
    std::string code;
};

// One image of a request, in the order the template renders them (§4.3).
struct ChatImage {
    enum class Kind {
        Raw,        // an image file (an OpenAI data: URL), encoded on this burrow's EMBED cards
        Inline,     // an image_embeds part with its data
        Reference,  // an image_embeds part without data: the card must have it cached
    } kind = Kind::Raw;
    std::vector<std::uint8_t> file;          // Raw: the image file
    torch::Tensor native;                    // Inline, or Raw once encoded: bf16 [tokens, 1152] on the host
    std::int64_t tokens = 0;
    std::array<std::uint8_t, 32> digest{};   // its key in the prefix cache, computed by the burrow
    std::string sha_hex;                     // Reference: the client's sha256, for the 409
};

// The request as the engine needs it.
struct ChatRequest {
    std::vector<std::int32_t> prompt;
    std::vector<ChatImage> images;
    std::vector<gemma4::ImageSpan> spans;    // one per image, in prompt order
    gemma4::SamplingParams sampling;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false;
    // A request the card cannot take now waits its turn (as vLLM's do);
    // `"queue": false` (a router that places it elsewhere) is refused at once.
    bool queue = true;
    std::string model;
    std::optional<gemma4::Constraint> constraint;   // response_format, or the tool-call grammar
    // For the request's log lines.
    bool thinking = false;
    std::size_t tools = 0;
    std::string format = "text";
    int encoded = 0;              // raw images encoded for this request (the rest came from the cache)
    double encode_seconds = 0;
    Clock::time_point received = Clock::now();
    Clock::time_point submitted{};   // handed to the engine (its first-token time counts from here)
};

[[noreturn]] void bad_request(const std::string& what) { throw std::invalid_argument(what); }

std::array<std::uint8_t, 32> sha256_of(std::initializer_list<std::pair<const void*, std::size_t>> parts) {
    std::array<std::uint8_t, 32> out{};
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    unsigned int length = 0;
    bool ok = ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1;
    for (const auto& [data, size] : parts) ok = ok && EVP_DigestUpdate(ctx.get(), data, size) == 1;
    ok = ok && EVP_DigestFinal_ex(ctx.get(), out.data(), &length) == 1 && length == out.size();
    if (!ok) throw std::runtime_error("sha256 failed");
    return out;
}

std::string hex_of(std::span<const std::uint8_t> bytes) {
    std::string out;
    char b[3];
    for (const auto x : bytes) {
        std::snprintf(b, sizeof b, "%02x", x);
        out += b;
    }
    return out;
}

std::vector<std::uint8_t> base64_bytes(std::string_view text, const char* what);

// A body arrives within the I/O timeout plus a second per MiB: each read has
// the timeout, and the whole body this (more than the one timeout the whole
// body had when it was read at once), so no client holds its connection's
// thread by trickling. (Checked before each read, so a body's bound is this
// and one more read's timeout: about 30 + 216 + 30 s for the largest, 226 MB;
// a refused body is drained within the same bound.)
constexpr double kBodyBytesPerSecond = 1 << 20;

// The request body as a stream, read from the socket as the JSON parser asks
// for it, a chunk at a time (§4.2): the body is never held whole.
class BodyStreambuf : public std::streambuf {
public:
    BodyStreambuf(tcp::socket& socket, beast::flat_buffer& buffer, http::request_parser<http::buffer_body>& parser)
        : socket_(socket), buffer_(buffer), parser_(parser), started_(Clock::now()) {}

    // The read's failure (a deadline, the body limit, the peer gone), if one ended the stream.
    const beast::error_code& error() const { return error_; }

    // Reads and drops what is left of the body (a body the route does not parse).
    void drain() {
        while (underflow() != traits_type::eof()) setg(chunk_.data(), egptr(), egptr());
    }

protected:
    int_type underflow() override {
        if (gptr() < egptr()) return traits_type::to_int_type(*gptr());
        while (!parser_.is_done() && !error_) {
            const auto allowed = std::chrono::duration<double>(kIoTimeout).count()
                                 + static_cast<double>(received_) / kBodyBytesPerSecond;
            if (std::chrono::duration<double>(Clock::now() - started_).count() > allowed) {
                error_ = beast::error::timeout;
                break;
            }
            auto& body = parser_.get().body();
            body.data = chunk_.data();
            body.size = chunk_.size();
            {
                SocketDeadline deadline(socket_, kIoTimeout);
                http::read(socket_, buffer_, parser_, error_);
            }
            if (error_ == http::error::need_buffer) error_ = {};
            const auto got = chunk_.size() - body.size;
            received_ += got;
            if (got > 0) {
                setg(chunk_.data(), chunk_.data(), chunk_.data() + got);
                return traits_type::to_int_type(*gptr());
            }
        }
        return traits_type::eof();
    }

private:
    tcp::socket& socket_;
    beast::flat_buffer& buffer_;
    http::request_parser<http::buffer_body>& parser_;
    Clock::time_point started_;
    std::uint64_t received_ = 0;
    std::array<char, 64 << 10> chunk_{};
    beast::error_code error_;
};

// The body's JSON, built as it is parsed (§4.2), but for the "data" string of
// each image_embeds part of a message (messages[i].content[j].image_embeds.data):
// decoded the moment it is complete into its own bytes, `staged`, the tree
// holding its index there instead -- so at most one image's base64 is held at
// a time, beside the text. (But where the part's "type" came before its
// image_embeds and is another string, its data is left the client's string,
// whole, in the tree, as any text field is: collect_images ignores such a
// part, unless a later repeated "type" makes it an image_embeds part, whose
// string data it then decodes. JSON's key order does not let the type always
// be known first. The body limit bounds such strings as it bounds text.) A
// client's own value there that is no string
// is refused (an index is the parser's alone). nlohmann's SAX parser keeps
// its own stack of the nesting, not the call stack; this one a pointer a
// level, and the keys of the first six levels only, the only ones the path
// test reads.
class BodySax final : public nlohmann::json_sax<Json> {
public:
    Json root;
    std::vector<std::vector<std::uint8_t>> staged;
    std::optional<ApiError> api_error;          // a refusal met while parsing
    std::optional<std::string> bad;             // a malformed request met while parsing
    std::string syntax;                         // the parser's own error, if any

    bool null() override { return value(nullptr); }
    bool boolean(bool v) override { return value(v); }
    bool number_integer(number_integer_t v) override { return value(v); }
    bool number_unsigned(number_unsigned_t v) override { return value(v); }
    bool number_float(number_float_t v, const string_t&) override { return value(v); }
    bool binary(binary_t& v) override { return value(std::move(v)); }

    bool string(string_t& v) override {
        // (a string anywhere else, or the data of a part whose type came first and is another, is kept
        // as it is; it does not go through value(), which refuses any value but null at the data path:
        // that refusal is for numbers and the like there, never for a client's string)
        if (!at_image_data()) return place(Json(std::move(v))) != nullptr;
        try {
            staged.push_back(base64_bytes(v, "image_embeds data"));
        } catch (const ApiError& e) {
            api_error = e;
            return false;
        }
        return place(Json(staged.size() - 1)) != nullptr;
    }

    bool start_object(std::size_t) override { return open(Json::object()); }
    bool end_object() override { return close(); }
    bool start_array(std::size_t) override { return open(Json::array()); }
    bool end_array() override { return close(); }
    bool key(string_t& k) override {
        key_ = k;
        slot_ = &(*nodes_.back())[k];
        return true;
    }
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception& e) override {
        syntax = e.what();
        return false;
    }

    // The parse done: staged bytes no image part names any more (a duplicate
    // key replaced the part, its data, its message) are let go now.
    void release_unreferenced() {
        std::vector<bool> named(staged.size(), false);
        if (root.is_object() && root.contains("messages") && root["messages"].is_array())
            for (const auto& m : root["messages"])
                if (m.is_object() && m.contains("content") && m["content"].is_array())
                    for (const auto& part : m["content"])
                        if (part.is_object() && part.contains("image_embeds") && part["image_embeds"].is_object()
                            && part["image_embeds"].contains("data") && part["image_embeds"]["data"].is_number_unsigned()) {
                            const auto i = part["image_embeds"]["data"].get<std::size_t>();
                            if (i < named.size()) named[i] = true;
                        }
        for (std::size_t i = 0; i < staged.size(); ++i)
            if (!named[i]) std::vector<std::uint8_t>().swap(staged[i]);
    }

private:
    static constexpr std::size_t kPathDepth = 6;
    std::vector<Json*> nodes_;                     // the containers open, outermost first
    std::array<std::string, kPathDepth> keys_;     // the key each of the first six has in its parent
    std::string key_;          // the current object's last key
    Json* slot_ = nullptr;     // where that key's value goes

    // messages[i].content[j].image_embeds."data": the containers open are the
    // root object, the messages array, a message, its content array, a part,
    // and its image_embeds object, at key "data".
    bool at_data_path() const {
        return nodes_.size() == kPathDepth && key_ == "data" && keys_[1] == "messages" && nodes_[1]->is_array()
               && keys_[3] == "content" && nodes_[3]->is_array() && keys_[5] == "image_embeds" && nodes_[5]->is_object();
    }

    // There, a string is decoded unless the part's type came first and is
    // another (a later repeated "type" key cannot make an index of a client's
    // value: no value there but a string is taken, whatever the type).
    bool at_image_data() const {
        if (!at_data_path()) return false;
        const auto& part = *nodes_[4];
        const auto type = part.find("type");
        return type == part.end() || !type->is_string() || *type == "image_embeds";
    }

    bool value(Json v) {
        // (null there is no data: the image sent by reference, as collect_images reads it)
        if (at_data_path() && !v.is_null()) {
            bad = "image_embeds data must be a base64 string";
            return false;
        }
        return place(std::move(v)) != nullptr;
    }

    // Where `v` went: the root, the open array's end, or the open object's
    // slot for its last key.
    Json* place(Json v) {
        if (nodes_.empty()) {
            root = std::move(v);
            return &root;
        }
        if (nodes_.back()->is_array()) {
            nodes_.back()->push_back(std::move(v));
            return &nodes_.back()->back();
        }
        *slot_ = std::move(v);
        return slot_;
    }

    bool open(Json container) {
        const bool in_object = !nodes_.empty() && nodes_.back()->is_object();
        if (nodes_.size() < kPathDepth) keys_[nodes_.size()] = in_object ? key_ : std::string();
        nodes_.push_back(place(std::move(container)));
        key_.clear();
        return true;
    }

    bool close() {
        nodes_.pop_back();
        key_.clear();   // (an object's next value comes after its key())
        return true;
    }
};

std::vector<std::uint8_t> base64_bytes(std::string_view text, const char* what) {
    if (text.empty() || text.size() % 4 != 0)
        throw ApiError(http::status::bad_request, "invalid_image", std::string(what) + " is not valid base64");
    std::vector<std::uint8_t> out(text.size() / 4 * 3);
    const int n = EVP_DecodeBlock(out.data(), reinterpret_cast<const unsigned char*>(text.data()), static_cast<int>(text.size()));
    if (n < 0) throw ApiError(http::status::bad_request, "invalid_image", std::string(what) + " is not valid base64");
    std::size_t padding = 0;
    for (auto it = text.rbegin(); it != text.rend() && *it == '=' && padding < 2; ++it) ++padding;
    out.resize(static_cast<std::size_t>(n) - padding);
    return out;
}

// An OpenAI image URL's bytes: data: URLs only (the burrow fetches nothing).
std::vector<std::uint8_t> image_url_bytes(const std::string& url) {
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0)
        throw ApiError(http::status::bad_request, "remote_image", "image URLs are not fetched: send the image as a data: URL");
    const auto comma = url.find(',');
    if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
        throw ApiError(http::status::bad_request, "invalid_image", "an image must be a base64 data: URL");
    auto bytes = base64_bytes(std::string_view(url).substr(comma + 1), "the image data");
    if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 && std::memcmp(bytes.data() + 8, "WEBP", 4) == 0)
        throw ApiError(http::status::bad_request, "unsupported_image", "WebP images are not supported yet: send JPEG or PNG");
    return bytes;
}

// Every image part of the messages, in order: what the template renders as
// one <|image|> each. An image_embeds part's data is its staged bytes' index
// when the body was parsed as it arrived (BodySax), else its base64. (Staged
// bytes are moved out: a body's images are collected once.)
std::vector<ChatImage> collect_images(const Json& body, const LlmService& service,
                                      std::span<std::vector<std::uint8_t>> staged) {
    std::vector<ChatImage> images;
    if (!body.contains("messages") || !body["messages"].is_array()) return images;
    for (const auto& m : body["messages"]) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        int in_message = 0;
        for (const auto& part : m["content"]) {
            if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) continue;
            const auto type = part["type"].get<std::string>();
            if (type != "image_url" && type != "input_image" && type != "image_embeds") continue;
            // Only a user turn renders its images in place (the template
            // drops or moves them elsewhere).
            if (m.value("role", std::string()) != "user")
                throw ApiError(http::status::bad_request, "invalid_image", "images are accepted in user messages only");
            if (++in_message > 4) throw ApiError(http::status::bad_request, "too_many_images", "at most 4 images per message");
            if (service.encoder_identity().empty())
                throw ApiError(http::status::bad_request, "no_vision", "this model is served without vision");
            ChatImage image;
            if (type == "image_embeds") {
                const auto& e = part.contains("image_embeds") ? part["image_embeds"] : Json();
                if (!e.is_object()) bad_request("image_embeds must be an object");
                if (e.value("encoder", std::string()) != service.encoder_identity())
                    throw ApiError(http::status::bad_request, "encoder_mismatch",
                                   "image_embeds were made by another encoder than this card's (" + service.encoder_identity() + ")");
                if (e.value("dtype", std::string()) != "bf16") bad_request("image_embeds dtype must be bf16");
                const auto& shape = e.contains("shape") ? e["shape"] : Json();
                if (!shape.is_array() || shape.size() != 2 || !shape[0].is_number_integer() || shape[1] != gemma4::kVisionWidth
                    || shape[0].get<std::int64_t>() < 1 || shape[0].get<std::int64_t>() > gemma4::kMaxSoftTokens)
                    bad_request("image_embeds shape must be [tokens, 1152], tokens 1.." + std::to_string(gemma4::kMaxSoftTokens));
                image.tokens = shape[0].get<std::int64_t>();
                image.sha_hex = e.value("sha256", std::string());
                if (image.sha_hex.size() != 64 || image.sha_hex.find_first_not_of("0123456789abcdef") != std::string::npos)
                    bad_request("image_embeds sha256 must be 64 lowercase hex digits");
                if (e.contains("data") && !e["data"].is_null()) {
                    std::vector<std::uint8_t> decoded;
                    const auto& data = e["data"];
                    if (data.is_number_unsigned() && data.get<std::size_t>() < staged.size()) {
                        decoded = std::move(staged[data.get<std::size_t>()]);
                    } else if (data.is_string()) {
                        decoded = base64_bytes(data.get_ref<const std::string&>(), "image_embeds data");
                    } else {
                        bad_request("image_embeds data must be a base64 string");
                    }
                    const auto& bytes = decoded;
                    if (static_cast<std::int64_t>(bytes.size()) != image.tokens * gemma4::kVisionWidth * 2)
                        bad_request("image_embeds data does not hold shape's bf16 values");
                    // Only a hash the burrow computed enters the prefix cache.
                    image.digest = sha256_of({{bytes.data(), bytes.size()}});
                    if (hex_of(image.digest) != image.sha_hex)
                        throw ApiError(http::status::bad_request, "sha256_mismatch", "image_embeds sha256 does not match its data");
                    image.native = torch::empty({image.tokens, gemma4::kVisionWidth}, torch::kBFloat16);
                    std::memcpy(image.native.data_ptr(), bytes.data(), bytes.size());
                    image.kind = ChatImage::Kind::Inline;
                } else {
                    // Usable only if the card's cache holds the image under
                    // this hash, which only its own computed hashes enter.
                    for (std::size_t i = 0; i < 32; ++i)
                        image.digest[i] = static_cast<std::uint8_t>(std::stoi(image.sha_hex.substr(2 * i, 2), nullptr, 16));
                    image.kind = ChatImage::Kind::Reference;
                }
            } else {
                const auto& u = part.contains("image_url") ? part["image_url"] : Json();
                const auto url = u.is_string() ? u.get<std::string>()
                                 : u.is_object() && u.contains("url") && u["url"].is_string() ? u["url"].get<std::string>() : "";
                if (url.empty()) bad_request(type + " needs an image_url");
                image.file = image_url_bytes(url);
                const auto [height, width] = gemma4::image_size_for_vision(image.file.data(), image.file.size());
                image.tokens = gemma4::vision_tokens(height, width, gemma4::kMaxSoftTokens);
                // Known before encoding, so a client resending the same file
                // finds it in the prefix cache and nothing is encoded again.
                static constexpr char kTag[] = "foxburrow-raw-image";
                const auto& identity = service.encoder_identity();
                image.digest = sha256_of({{kTag, sizeof kTag}, {identity.data(), identity.size()},
                                          {image.file.data(), image.file.size()}});
                image.kind = ChatImage::Kind::Raw;
            }
            images.push_back(std::move(image));
        }
    }
    return images;
}

// Each <|image|> of the tokenized prompt becomes <|image>, the image's soft
// tokens and <image|> (as Gemma4Processor expands it); records the spans.
void expand_images(ChatRequest& r) {
    std::vector<std::int32_t> out;
    std::size_t next = 0;
    for (const auto id : r.prompt) {
        if (id != gemma4::kImage) {
            out.push_back(id);
            continue;
        }
        if (next >= r.images.size()) bad_request("images are served in user and assistant messages only");
        const auto& image = r.images[next++];
        out.push_back(gemma4::kImageBegin);
        gemma4::ImageSpan span;
        span.start = static_cast<std::int64_t>(out.size());
        span.length = image.tokens;
        span.sha256 = image.digest;
        out.insert(out.end(), static_cast<std::size_t>(image.tokens), gemma4::kImage);
        out.push_back(gemma4::kImageEnd);
        r.spans.push_back(span);
    }
    if (next != r.images.size()) bad_request("images are served in user and assistant messages only");
    r.prompt = std::move(out);
}

std::vector<std::string> stop_list(const Json& v) {
    std::vector<std::string> out;
    if (v.is_string()) out.push_back(v.get<std::string>());
    else if (v.is_array()) {
        for (const auto& s : v) {
            if (!s.is_string()) bad_request("stop must be a string or a list of strings");
            out.push_back(s.get<std::string>());
        }
    } else if (!v.is_null()) bad_request("stop must be a string or a list of strings");
    if (out.size() > 16) bad_request("at most 16 stop strings");
    return out;
}

bool thinking_requested(const Json& body) {
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) return kw["enable_thinking"].get<bool>();
    }
    // OpenRouter's shape, which the bot sends. Gemma has no effort levels:
    // any effort but "none" means thinking on.
    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        const auto& r = body["reasoning"];
        if (r.contains("enabled") && r["enabled"].is_boolean()) return r["enabled"].get<bool>();
        if (r.contains("effort") && r["effort"].is_string()) return r["effort"].get<std::string>() != "none";
        if (r.contains("max_tokens")) return true;
    }
    return false;
}

// The thought channel's token budget (LLM_DESIGN §5.6): only an integer
// reasoning.max_tokens sets one, as given (at least 1; one past INT64_MAX reads
// as negative, so 1). When it is spent the engine closes the channel and the
// answer follows. An effort alone sets none -- Gemma has no effort levels, and
// the cloud copies of this model (Venice, OpenRouter's providers) take an
// effort as a hint: the model thinks until it is done, within max_tokens.
// (Owner 2026-10-29: the effort's share of max_tokens -- the bot's "low" became
// 1,024 tokens -- cut 51% of chat replies' thinking off mid-thought, and the
// replies went astray.) -1 (no budget) also for the vLLM-style
// chat_template_kwargs switch.
std::int64_t thinking_budget(const Json& body) {
    if (!body.contains("reasoning") || !body["reasoning"].is_object()) return -1;
    const auto& r = body["reasoning"];
    if (r.contains("max_tokens") && r["max_tokens"].is_number_integer())
        return std::max<std::int64_t>(1, r["max_tokens"].get<std::int64_t>());
    return -1;
}

// Client text is never read as control tokens. Every special token starts
// with '<', and every '<' the template writes begins one of its own complete
// control tokens. So each '<' in the client's strings and keys -- after
// normalization, so tool arguments sent as JSON text are already decoded --
// is held as kHold while the template runs, then put back as a '<' marked
// literal, and the tokenizer starts no special token on a literal byte:
// however the template joins client fragments, no control token can begin in
// them. The client cannot spell kHold itself (its '<' is held), and the
// template cannot (its '<' is always followed by its own token's text). kHold
// passes the template's quoting unchanged (no backslash, quote or control
// character), and keys sort as before: it starts with the '<' it stands for.
constexpr std::string_view kHold = "<{fb}>";

bool hold_text(const std::string& s, std::string& out) {
    if (s.find('<') == std::string::npos) return false;
    out.clear();
    out.reserve(s.size() + 8);
    for (const char c : s) {
        if (c == '<') out += kHold;
        else out += c;
    }
    return true;
}

// `v` with each '<' of its strings and keys held; `held` set when any was.
Json hold_json(const Json& v, bool& held) {
    std::string text;
    if (v.is_string()) {
        if (!hold_text(v.get_ref<const std::string&>(), text)) return v;
        held = true;
        return text;
    }
    if (v.is_array()) {
        Json out = Json::array();
        for (const auto& item : v) out.push_back(hold_json(item, held));
        return out;
    }
    if (v.is_object()) {
        Json out = Json::object();
        for (const auto& [key, item] : v.items()) {
            if (hold_text(key, text)) held = true;
            else text = key;
            out[text] = hold_json(item, held);
        }
        return out;
    }
    return v;
}

// The prompt, and (when client text spells special tokens) which of its bytes
// are that text, to be read as ordinary characters.
struct Rendered {
    std::string text;
    std::vector<std::uint8_t> literal;   // empty: no client text spells a special token
};

Rendered render(const Json& body) {
    if (!body.contains("messages")) bad_request("messages is required");
    Gemma4ChatOptions options;
    options.enable_thinking = thinking_requested(body);
    // (earlier turns' thinking stays out unless asked for: Gemma4ChatOptions::preserve_thinking)
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("preserve_thinking")) {
            if (!kw["preserve_thinking"].is_boolean()) bad_request("chat_template_kwargs.preserve_thinking must be a boolean");
            options.preserve_thinking = kw["preserve_thinking"].get<bool>();
        }
    }
    options.add_generation_prompt = body.value("add_generation_prompt", true);
    bool held = false;
    const auto messages = hold_json(normalize_chat_messages(body["messages"]), held);
    const auto tools = body.contains("tools") ? hold_json(body["tools"], held) : Json();
    Rendered r;
    const auto text = render_chat_prompt(messages, tools, options);
    if (!held) {
        r.text = text;
        return r;
    }
    r.text.reserve(text.size());
    r.literal.reserve(text.size());
    for (std::size_t pos = 0; pos < text.size();) {
        const bool client = std::string_view(text).substr(pos, kHold.size()) == kHold;
        r.text += text[pos];
        r.literal.push_back(client ? 1 : 0);
        pos += client ? kHold.size() : 1;
    }
    return r;
}

std::vector<std::int32_t> tokenize(const Rendered& r, const LlmService& service) {
    return service.tokenizer().encode(r.text, r.literal);
}

ChatRequest parse_chat(const Json& body, LlmService& service, std::span<std::vector<std::uint8_t>> staged) {
    ChatRequest r;
    if (!body.is_object()) bad_request("the body must be a JSON object");
    r.model = body.value("model", service.settings().name);
    if (r.model != service.settings().name) throw std::out_of_range("model '" + r.model + "' is not served here");
    if (body.contains("n") && body["n"] != 1) bad_request("only n = 1 is supported");
    const bool thinking = thinking_requested(body);
    r.thinking = thinking;
    if (body.contains("tools") && body["tools"].is_array()) r.tools = body["tools"].size();
    if (body.contains("response_format") && !body["response_format"].is_null()) {
        const auto& rf = body["response_format"];
        if (!rf.is_object() || !rf.contains("type") || !rf["type"].is_string())
            bad_request("response_format must be an object with a type");
        const auto type = rf["type"].get<std::string>();
        r.format = type;
        if (type == "json_object") {
            r.constraint = service.grammar().json_object(thinking);
        } else if (type == "json_schema") {
            if (!rf.contains("json_schema") || !rf["json_schema"].is_object() || !rf["json_schema"].contains("schema")
                || !rf["json_schema"]["schema"].is_object())
                bad_request("response_format json_schema needs a json_schema.schema object");
            // In the client's key order: properties are generated in schema order.
            r.constraint = service.grammar().json_schema(dump(rf["json_schema"]["schema"]), thinking);
        } else if (type != "text") {
            bad_request("response_format type '" + type + "' is not supported");
        }
    }
    // Tool calls: once the model opens a call, its name and arguments are held
    // to the declared tools (§5.6), so a malformed call cannot be produced.
    const bool have_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
    auto choice = gemma4::ToolChoice::Auto;
    std::string only;
    if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
        const auto& tc = body["tool_choice"];
        if (tc == "none") {
            choice = gemma4::ToolChoice::None;
        } else if (tc == "required") {
            choice = gemma4::ToolChoice::Required;
        } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object()
                   && tc["function"].contains("name") && tc["function"]["name"].is_string()) {
            choice = gemma4::ToolChoice::Required;
            only = tc["function"]["name"].get<std::string>();
        } else if (tc != "auto") {
            bad_request("tool_choice must be auto, none, required or {\"type\": \"function\", \"function\": {\"name\": ...}}");
        }
    }
    if (choice == gemma4::ToolChoice::Required && !have_tools) bad_request("tool_choice requires tools");
    if (r.constraint) {
        // A JSON answer and tool calls are separate grammars; one cannot
        // silently disable the other.
        if (have_tools && choice != gemma4::ToolChoice::None)
            bad_request("response_format with callable tools is not supported: send tool_choice \"none\" or no response_format");
    } else if (have_tools) {
        // Without tools the template declares none, so "none" needs no grammar.
        r.constraint = service.grammar().tool_calls(body["tools"], choice, only);
    }
    r.images = collect_images(body, service, staged);
    r.prompt = tokenize(render(body), service);
    expand_images(r);

    auto& s = r.sampling;
    // The checkpoint's generation defaults (generation_config.json).
    s.temperature = body.contains("temperature") && body["temperature"].is_number() ? body["temperature"].get<double>() : 1.0;
    s.top_p = body.contains("top_p") && body["top_p"].is_number() ? body["top_p"].get<double>() : 0.95;
    s.top_k = body.contains("top_k") && body["top_k"].is_number_integer() ? body["top_k"].get<int>() : 64;
    if (s.top_k < 0) s.top_k = 0;
    if (s.temperature < 0 || s.top_p <= 0 || s.top_p > 1) bad_request("temperature must be >= 0 and top_p in (0, 1]");
    if (body.contains("seed") && body["seed"].is_number_integer()) s.seed = body["seed"].get<std::uint64_t>();
    const auto context = service.settings().context;
    const auto room = context - static_cast<std::int64_t>(r.prompt.size());
    s.max_tokens = room;
    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        if (body.contains(key) && body[key].is_number_integer()) {
            s.max_tokens = body[key].get<std::int64_t>();
            break;
        }
    }
    if (s.max_tokens < 1) bad_request("max_tokens must be at least 1");
    s.thinking_budget = thinking ? thinking_budget(body) : -1;
    // DRY inside the thought (llama.cpp's names; on by the engine's defaults,
    // SamplingParams, unless the request gives its own: a multiplier of 0 is off).
    // A field of the wrong type is refused, not ignored (a test would measure
    // nothing); dry_penalty_last_n -1 is the whole thought, 0 off, as there.
    // The breakers are the engine's own (dry_sequence_breakers is refused).
    if (body.contains("dry_sequence_breakers")) bad_request("dry_sequence_breakers is not supported: the breakers are fixed");
    const auto dry_number = [&](const char* key, double low, double high) -> std::optional<double> {
        if (!body.contains(key)) return std::nullopt;
        if (!body[key].is_number()) bad_request(std::string(key) + " must be a number");
        const auto v = body[key].get<double>();
        if (!(v >= low && v <= high)) bad_request(fmt::format("{} must be from {} to {}", key, low, high));
        return v;
    };
    const auto dry_integer = [&](const char* key, std::int64_t low, std::int64_t high) -> std::optional<std::int64_t> {
        if (!body.contains(key)) return std::nullopt;
        if (!body[key].is_number_integer()) bad_request(std::string(key) + " must be an integer");
        // (an unsigned one past the range is refused before it is read as signed, where it would wrap)
        if (body[key].is_number_unsigned() && body[key].get<std::uint64_t>() > static_cast<std::uint64_t>(high))
            bad_request(fmt::format("{} must be from {} to {}", key, low, high));
        const auto v = body[key].get<std::int64_t>();
        if (v < low || v > high) bad_request(fmt::format("{} must be from {} to {}", key, low, high));
        return v;
    };
    if (const auto v = dry_number("dry_multiplier", 0.0, 100.0)) s.dry_multiplier = *v;
    if (const auto v = dry_number("dry_base", 1.0, 100.0)) s.dry_base = *v;
    // (the ranges are what the engine can act on: a run is matched up to
    // kDryMaxRun tokens, so a longer allowed length would never penalize)
    if (const auto v = dry_integer("dry_allowed_length", 1, gemma4::kDryMaxRun)) s.dry_allowed_length = static_cast<int>(*v);
    if (const auto v = dry_integer("dry_penalty_last_n", -1, 1 << 20))
        s.dry_last_n = *v < 0 ? std::numeric_limits<int>::max() : static_cast<int>(*v);
    if (body.contains("logprobs") && body["logprobs"].is_boolean()) s.logprobs = body["logprobs"].get<bool>();
    if (body.contains("top_logprobs") && body["top_logprobs"].is_number_integer()) {
        s.top_logprobs = body["top_logprobs"].get<int>();
        if (s.top_logprobs < 0 || s.top_logprobs > 20) bad_request("top_logprobs must be 0..20");
    }
    r.stop = stop_list(body.contains("stop") ? body["stop"] : Json());
    r.stream = body.value("stream", false);
    if (body.contains("stream_options") && body["stream_options"].is_object())
        r.include_usage = body["stream_options"].value("include_usage", false);
    if (body.contains("queue")) {
        if (!body["queue"].is_boolean()) bad_request("queue must be true or false");
        r.queue = body["queue"].get<bool>();
    }
    return r;
}

Json logprobs_json(const std::vector<gemma4::TokenLogprob>& lps, const Gemma4Tokenizer& tok) {
    Json content = Json::array();
    for (const auto& lp : lps) {
        Json top = Json::array();
        for (const auto& [id, value] : lp.top)
            top.push_back({{"token", tok.piece_text(id)}, {"logprob", value}});
        content.push_back({{"token", tok.piece_text(lp.id)}, {"logprob", lp.logprob}, {"top_logprobs", top}});
    }
    return {{"content", content}};
}

// Stop strings apply to the content as it is released: text that may begin a
// stop string is held back until it cannot.
struct StopFilter {
    std::vector<std::string> stops;
    std::string held;
    bool hit = false;
    std::size_t released = 0;   // content bytes let through; after a hit, where the stop string began
    std::string push(const std::string& text) {
        auto out = take(text);
        released += out.size();
        return out;
    }
    std::string finish() {
        auto out = std::move(held);
        held.clear();
        released += out.size();
        return out;
    }
private:
    std::string take(const std::string& text) {
        if (stops.empty()) return text;
        held += text;
        // The earliest stop string the text holds, whichever of them it is
        // (the first in the list that matched could begin after another).
        std::size_t first = std::string::npos;
        for (const auto& s : stops)
            if (!s.empty()) first = std::min(first, held.find(s));
        if (first != std::string::npos) {
            hit = true;
            auto out = held.substr(0, first);
            held.clear();
            return out;
        }
        std::size_t keep = 0;
        for (const auto& s : stops) {
            for (std::size_t n = std::min(s.size() - 1, held.size()); n > keep; --n)
                if (held.compare(held.size() - n, n, s, 0, n) == 0) { keep = n; break; }
        }
        auto out = held.substr(0, held.size() - keep);
        held.erase(0, held.size() - keep);
        return out;
    }
};

// Gemma's tool call as an OpenAI tool_calls entry.
Json tool_call_json(const Gemma4ToolCall& c, int index) {
    return {{"index", index}, {"id", random_id("call_")}, {"type", "function"},
            {"function", {{"name", c.name}, {"arguments", dump(c.arguments)}}}};
}

Json usage_json(const gemma4::GenerationEvent& done, std::int64_t reasoning_tokens) {
    return {{"prompt_tokens", done.prompt_tokens},
            {"completion_tokens", done.completion_tokens},
            {"total_tokens", done.prompt_tokens + done.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", done.cached_tokens}}},
            {"completion_tokens_details", {{"reasoning_tokens", reasoning_tokens}}}};
}

const char* refusal_message(gemma4::Refusal r) {
    switch (r) {
        case gemma4::Refusal::Slots: return "every sequence slot on this card is in use";
        case gemma4::Refusal::Pages: return "the card's KV cache cannot hold this request now";
        case gemma4::Refusal::Context: return "the request does not fit this card's context limit";
        case gemma4::Refusal::Capacity: return "the request needs more KV cache than this card has";
        default: return "refused";
    }
}

class SseWriter {
public:
    SseWriter(tcp::socket& socket, unsigned version) : socket_(socket) {
        http::response<http::empty_body> res{http::status::ok, version};
        res.set(http::field::server, "foxburrow-cpp/0.1");
        res.set(http::field::content_type, "text/event-stream");
        res.set(http::field::cache_control, "no-cache");
        res.keep_alive(true);
        res.chunked(true);
        http::response_serializer<http::empty_body> sr{res};
        beast::error_code ec;
        SocketDeadline deadline(socket_, kIoTimeout);
        http::write_header(socket_, sr, ec);
        ok_ = !ec;
    }
    bool ok() const { return ok_; }
    bool event(const Json& data) { return chunk("data: " + dump(data) + "\n\n"); }
    bool done() { return chunk("data: [DONE]\n\n") && last(); }
    bool comment() { return chunk(": keepalive\n\n"); }
private:
    bool chunk(const std::string& s) {
        if (!ok_) return false;
        beast::error_code ec;
        SocketDeadline deadline(socket_, kIoTimeout);
        asio::write(socket_, http::make_chunk(asio::buffer(s)), ec);
        ok_ = !ec;
        return ok_;
    }
    bool last() {
        beast::error_code ec;
        SocketDeadline deadline(socket_, kIoTimeout);
        asio::write(socket_, http::make_chunk_last(), ec);
        ok_ = !ec;
        return ok_;
    }
    tcp::socket& socket_;
    bool ok_ = false;
};

// Runs one admitted request to the end, streaming or not. False: the
// connection is no longer usable.
bool run_chat(tcp::socket& socket, unsigned version, bool keep_alive, LlmService& service, const ChatRequest& req,
              const std::shared_ptr<gemma4::GenerationStream>& stream, std::int64_t prompt_cached) {
    const auto& tok = service.tokenizer();
    const auto id = random_id("chatcmpl-");
    const auto created = unix_now();
    Gemma4OutputParser parser(tok);
    StopFilter stops;
    stops.stops = req.stop;
    std::string content, reasoning;
    std::vector<Gemma4ToolCall> calls;
    std::vector<gemma4::TokenLogprob> logprobs;
    std::int64_t reasoning_tokens = 0;
    bool in_reasoning = false;

    // One line when the request starts, one when it ends, every request.
    // (from the engine's taking it: a wait it began there is subtracted whole)
    const auto admitted = req.submitted == Clock::time_point{} ? Clock::now() : req.submitted;
    std::optional<Clock::time_point> first_token;
    double queued_before_first = 0;   // of the time it waited (queued, parked), what came before its first token
    std::int64_t generated = 0;
    spdlog::info("llm[{}] start: prompt {} tokens, {} image(s) ({} encoded in {:.2f} s), thinking {} (budget {}), "
                 "{} tool(s), format {}, max_tokens {}, temperature {}, {}{}", id, req.prompt.size(), req.images.size(),
                 req.encoded, req.encode_seconds, req.thinking ? "on" : "off", req.sampling.thinking_budget, req.tools,
                 req.format, req.sampling.max_tokens, req.sampling.temperature, req.stream ? "streamed" : "whole",
                 stream->waiting() ? fmt::format(", waiting its turn ({} waiting)", service.engine().waiting()) : "");
    auto log_end = [&](std::string_view outcome, std::int64_t cached, std::int64_t completion) {
        const auto now = Clock::now();
        const double total = std::chrono::duration<double>(now - req.received).count();
        // (a request that waited its turn: the first token from its admission;
        // `queued`: every wait, a park mid-reply's included)
        const double queued = std::chrono::duration<double>(stream->waited()).count();
        const double ttft = first_token
            ? std::chrono::duration<double>(*first_token - admitted).count() - queued_before_first : -1.0;
        // The decode rate: the tokens after the first over the time since it
        // (counting the first too, a one-token reply logged 90,000 tok/s).
        // `completion` counts the tokens the engine sampled (with the stop
        // token when one ended the reply: sampled after the first token, it
        // belongs in the rate). Time parked mid-reply is not decoding.
        const double decode = first_token
            ? std::chrono::duration<double>(now - *first_token).count() - (queued - queued_before_first) : 0.0;
        const double rate = completion > 1 && decode > 0 ? static_cast<double>(completion - 1) / decode : 0.0;
        spdlog::info("llm[{}] end: {}; prompt {} ({} cached), completion {} ({} reasoning), content {} chars, "
                     "reasoning {} chars, {} tool call(s); queued {:.2f} s, first token {:.2f} s, {:.1f} tok/s, "
                     "total {:.1f} s",
                     id, outcome, req.prompt.size(), cached, completion, reasoning_tokens, content.size(),
                     reasoning.size(), calls.size(), queued, ttft, rate, total);
        // A reply that ran out of budget with nothing to show: what it was doing
        // (not for a budget of a token or two, a client warming the cache: it
        // asked for nothing to show).
        if (outcome == "length" && content.empty() && calls.empty() && req.sampling.max_tokens > 2) {
            const auto tail = [](const std::string& s) { return s.size() > 600 ? s.substr(s.size() - 600) : s; };
            if (reasoning.empty())
                spdlog::warn("llm[{}] used its whole budget without an answer, and without reasoning", id);
            else
                spdlog::warn("llm[{}] used its whole budget without an answer; the reasoning ends: {}", id, tail(reasoning));
        }
    };

    std::optional<SseWriter> sse;
    if (req.stream) {
        sse.emplace(socket, version);
        if (!sse->ok()) {
            stream->cancel();
            log_end("client left", prompt_cached, 0);
            return false;
        }
    }
    auto chunk = [&](Json delta, Json finish, const std::vector<gemma4::TokenLogprob>* lps) {
        Json choice = {{"index", 0}, {"delta", std::move(delta)}, {"logprobs", lps && !lps->empty() ? logprobs_json(*lps, tok) : Json()},
                       {"finish_reason", std::move(finish)}};
        return sse->event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req.model},
                           {"choices", Json::array({std::move(choice)})}});
    };
    // The stream's first chunk once the request is admitted, as vLLM's comes
    // once it is scheduled (a client's first-chunk timer measures the wait;
    // the keepalive comments meanwhile keep the connection open).
    bool role_sent = false;
    auto send_role = [&] {
        if (!sse || role_sent || stream->waiting()) return true;
        role_sent = true;
        return chunk({{"role", "assistant"}, {"content", ""}}, Json(), nullptr);
    };
    if (!send_role()) {
        stream->cancel();
        log_end("client left", prompt_cached, 0);
        return false;
    }

    // A stop string ends the reply where it begins: nothing after it reaches
    // the client (the parser's tail at the end included). A call is placed
    // at the content bytes that came before it: it waits while what may
    // begin a stop string lies before it, goes once that text is let
    // through, and is dropped only if a stop string begins before it.
    struct HeldCall {
        std::size_t at;
        Gemma4ToolCall call;
    };
    std::vector<HeldCall> held_calls;
    // The held calls the content let through so far move to `calls`, in
    // order; their places come back.
    auto release_calls = [&] {
        std::vector<std::size_t> places;
        std::size_t n = 0;
        while (n < held_calls.size() && held_calls[n].at <= stops.released) ++n;
        for (std::size_t k = 0; k < n; ++k) {
            places.push_back(held_calls[k].at);
            calls.push_back(std::move(held_calls[k].call));
        }
        held_calls.erase(held_calls.begin(), held_calls.begin() + static_cast<std::ptrdiff_t>(n));
        if (stops.hit) held_calls.clear();   // the rest came after the stop string began
        return places;
    };
    // Streamed in their order: `text` (the content let through just now) up
    // to each released call's place, the call, then the rest, the thinking
    // and the log-probabilities.
    auto stream_out = [&](const std::string& text, const std::vector<std::size_t>& places, std::size_t first_call,
                          const std::string& thinking, const std::vector<gemma4::TokenLogprob>* lps) {
        const std::size_t base = stops.released - text.size();
        std::size_t from = 0;
        for (std::size_t k = 0; k < places.size(); ++k) {
            const std::size_t upto = std::min(text.size(), places[k] - std::min(places[k], base));
            Json delta = Json::object();
            if (upto > from) delta["content"] = text.substr(from, upto - from);
            const auto i = first_call + k;
            delta["tool_calls"] = Json::array({tool_call_json(calls[i], static_cast<int>(i))});
            if (!chunk(std::move(delta), Json(), nullptr)) return false;
            from = std::max(from, upto);
        }
        if (from == text.size() && thinking.empty() && !(lps && !lps->empty())) return true;
        Json delta = Json::object();
        if (from < text.size()) delta["content"] = text.substr(from);
        if (!thinking.empty()) {
            delta["reasoning_content"] = thinking;
            delta["reasoning_details"] = Json::array({{{"type", "reasoning.text"}, {"text", thinking}}});
        }
        return chunk(std::move(delta), Json(), lps);
    };
    // One token's output (content or thinking, and the calls it closes, which
    // follow its content).
    auto deliver = [&](const Gemma4OutputParser::Delta& d, const std::vector<gemma4::TokenLogprob>* lps) {
        if (stops.hit) return true;
        const auto text = stops.push(d.content);
        content += text;
        const bool thinking = !stops.hit && !d.reasoning.empty();
        if (thinking) reasoning += d.reasoning;
        if (!stops.hit)
            for (const auto& c : d.calls) held_calls.push_back({stops.released + stops.held.size(), c});
        const auto first_call = calls.size();
        const auto places = release_calls();
        return !sse || stream_out(text, places, first_call, thinking ? d.reasoning : std::string(), lps);
    };

    auto last_event = Clock::now();
    auto last_comment = Clock::now();
    auto last_peer_look = Clock::now();
    for (;;) {
        // A client that left is looked for every kPeerPoll, streamed or not,
        // waiting its turn or running: one gone while it waited leaves the
        // queue before the room it waited for comes (seen only at its first
        // token, it held the card through its prompt's read), and one gone
        // mid-reply ends it. A request waiting its turn has not stalled (the
        // stall counts from its admission); a streamed one is kept alive by
        // a comment every kKeepalive.
        auto event = stream->next(Clock::now() + kPeerPoll);
        if (!send_role()) {
            stream->cancel();
            log_end("client left", prompt_cached, generated);
            return false;
        }
        if (!event) {
            last_peer_look = Clock::now();
            if (peer_gone(socket)) {
                stream->cancel();
                log_end("client left", prompt_cached, generated);
                return false;
            }
            const auto now = Clock::now();
            if (stream->waiting()) last_event = now;
            if (now - last_event > kStall) {
                stream->cancel();
                log_end("stalled", prompt_cached, generated);
                if (sse) { chunk(Json::object(), "error", nullptr); return false; }
                return write_response(socket, version, false, http::status::gateway_timeout,
                                      error_body("the engine stopped producing output", "server_error", "stalled"));
            }
            if (sse && now - last_comment >= kKeepalive) {
                if (!sse->comment()) {
                    stream->cancel();
                    log_end("client left", prompt_cached, generated);
                    return false;
                }
                last_comment = now;
            }
            continue;
        }
        last_event = Clock::now();
        // BY THE CLOCK, NOT ONLY IN A LULL. The look above runs when a second passes
        // with no event, and a reply in full flow has no such second: a reply that is
        // not streamed writes nothing to the socket until its end, so nothing else
        // would notice either. Measured 2026-11-26: the bot dropped a Prompt Assist
        // request 3 s in (its user pressed Cancel) and the reply ran its whole 10 s,
        // 1,454 tokens for nobody, ending "stop".
        // (peer_gone reads end-of-stream as gone, here as in the lull: a client that
        // closes its sending side after the request and waits for the answer is taken
        // to have left. No client of this endpoint does that; one that did was already
        // cut off whenever its reply paused for a second.)
        if (last_event - last_peer_look >= kPeerPoll) {
            last_peer_look = last_event;
            if (peer_gone(socket)) {
                stream->cancel();
                log_end("client left", prompt_cached, generated);
                return false;
            }
        }
        if (event->kind == gemma4::GenerationEvent::Kind::Failed) {
            log_end("failed: " + event->error, event->cached_tokens, event->completion_tokens);
            if (sse) { chunk(Json::object(), "error", nullptr); return false; }
            return write_response(socket, version, keep_alive, http::status::internal_server_error,
                                  error_body(event->error, "server_error", "engine_failed"));
        }
        if (event->kind == gemma4::GenerationEvent::Kind::Delta) {
            if (!event->ids.empty() && !first_token) {
                // (when the engine made it, and the waits before: a park that
                // began since is the reply's, not its first token's)
                first_token = event->made;
                queued_before_first = event->waited;
            }
            generated += static_cast<std::int64_t>(event->ids.size());
            for (const auto token : event->ids) {
                if (in_reasoning) ++reasoning_tokens;
                if (token == gemma4::kChannel) in_reasoning = true;
                if (token == gemma4::kChannelEnd) in_reasoning = false;
            }
            // Token by token, so content, thinking and calls keep their order.
            // A token's log-probability goes with it, none after a stop string:
            // the token that brought it is the last kept. (The engine sends a
            // token an event with its log-probability, and an event without a
            // token only with text held back at a stop token, which this side
            // decodes from the tokens itself. Were an event's counts to differ,
            // all of them would go with its last token.)
            const bool paired = event->logprobs.size() == event->ids.size();
            bool delivered = true;
            for (std::size_t k = 0; k < event->ids.size() && delivered; ++k) {
                std::vector<gemma4::TokenLogprob> lp;
                if (paired) lp.push_back(event->logprobs[k]);
                else if (k + 1 == event->ids.size()) lp = event->logprobs;
                if (!stops.hit) logprobs.insert(logprobs.end(), lp.begin(), lp.end());
                delivered = deliver(parser.push(event->ids[k]), &lp);
            }
            if (!delivered) {
                stream->cancel();
                log_end("client left", prompt_cached, generated);
                return false;
            }
            if (stops.hit) {
                // A stop string ends the reply here; the engine frees the
                // sequence. The Delta's counts stand for the reply's (a Delta
                // without them reported a stopped reply as 0 tokens of 0).
                stream->cancel();
                event->kind = gemma4::GenerationEvent::Kind::Finished;
                event->finish_reason = "stop";
            } else {
                continue;
            }
        }
        // Finished.
        auto left = [&] {   // the client left while the reply's end went out
            log_end("client left", event->cached_tokens, event->completion_tokens);
            return false;
        };
        auto tail = parser.finish();
        if (!deliver(tail, nullptr)) return left();
        if (!stops.hit) {
            // No stop string after all: the held text, then the calls that
            // waited on it.
            const auto rest = stops.finish();
            content += rest;
            const auto first_call = calls.size();
            const auto places = release_calls();
            if (sse && !stream_out(rest, places, first_call, std::string(), nullptr)) return left();
        }
        // "tool_calls" exactly when the reply carries calls: <|tool_response>
        // after no call (or after a malformed one, kept as content) is a stop.
        std::string finish = event->finish_reason;
        if (!calls.empty()) finish = "tool_calls";
        else if (finish == "tool_calls") finish = "stop";
        const auto usage = usage_json(*event, reasoning_tokens);
        // (what the engine cut short: a thought at its budget, a reply repeating itself)
        if (!event->cut.empty()) spdlog::warn("llm[{}] {}", id, event->cut);
        if (event->dry_steps > 0) spdlog::info("llm[{}] dry: {} token(s) drawn under a penalty", id, event->dry_steps);
        if (sse) {
            // (logged once the last writes went out, or as the client leaving)
            if (!chunk(Json::object(), finish, nullptr)) return left();
            if (req.include_usage
                && !sse->event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req.model},
                                {"choices", Json::array()}, {"usage", usage}}))
                return left();
            if (!sse->done()) return left();
            log_end(finish, event->cached_tokens, event->completion_tokens);
            return true;
        }
        Json message = {{"role", "assistant"}, {"content", content.empty() && !calls.empty() ? Json() : Json(content)}};
        if (!reasoning.empty()) {
            message["reasoning_content"] = reasoning;
            message["reasoning_details"] = Json::array({{{"type", "reasoning.text"}, {"text", reasoning}}});
        }
        if (!calls.empty()) {
            Json tc = Json::array();
            for (std::size_t i = 0; i < calls.size(); ++i) {
                auto j = tool_call_json(calls[i], static_cast<int>(i));
                j.erase("index");
                tc.push_back(std::move(j));
            }
            message["tool_calls"] = std::move(tc);
        }
        Json choice = {{"index", 0}, {"message", std::move(message)},
                       {"logprobs", req.sampling.logprobs ? logprobs_json(logprobs, tok) : Json()}, {"finish_reason", finish}};
        // (logged once the reply went out, or as the client leaving)
        bool sent = false;
        const bool usable = write_response(socket, version, keep_alive, http::status::ok,
                                           {{"id", id}, {"object", "chat.completion"}, {"created", created},
                                            {"model", req.model}, {"choices", Json::array({std::move(choice)})},
                                            {"usage", usage}},
                                           &sent);
        if (!sent) return left();
        log_end(finish, event->cached_tokens, event->completion_tokens);
        return usable;
    }
}

}  // namespace

bool is_llm_target(std::string_view target) {
    return target.substr(0, kPrefix.size()) == kPrefix;
}

bool handle_llm_request(tcp::socket& socket, beast::flat_buffer& buffer,
                        http::request_parser<http::empty_body>&& header, std::uint64_t conn_id) {
    const auto version = header.get().version();
    auto* service = LlmService::instance();
    if (!service) {
        write_response(socket, version, false, http::status::not_found,
                       error_body("this burrow serves no LLM", "invalid_request_error", "no_llm"));
        return false;
    }
    if (!key_ok(header.get(), service->settings().api_key)) {
        write_response(socket, version, false, http::status::unauthorized,
                       error_body("missing or invalid LLM API key", "authentication_error", "unauthorized"));
        return false;
    }
    // No fixed cap: the largest request a card can take is its whole context
    // as inline image embeddings in base64 (about 3.1 KB a token), plus room
    // for the JSON around it (§4.2).
    const std::uint64_t limit = static_cast<std::uint64_t>(service->settings().context) * 3200 + (16ull << 20);
    if (const auto length = header.content_length(); length && *length > limit) {
        write_response(socket, version, false, http::status::payload_too_large,
                       error_body("request body exceeds this card's context", "invalid_request_error", "body_too_large"));
        return false;
    }
    // The body is read as it is parsed (§4.2), never held whole; a route that
    // parses none reads it and drops it, so the connection stays in step.
    http::request_parser<http::buffer_body> parser(std::move(header));
    parser.body_limit(limit);
    BodyStreambuf body_stream(socket, buffer, parser);
    const auto& req = parser.get();
    bool keep_alive = req.keep_alive();
    const std::string target(req.target());
    const std::string path = target.substr(0, target.find('?'));
    const auto route = path.substr(kPrefix.size());
    // A body that could not be read: past the limit (said so), or the peer
    // gone or too slow (nothing to say). Either way the connection ends.
    const auto read_failed = [&] {
        const auto& ec = body_stream.error();
        if (!ec) return false;
        if (ec == http::error::body_limit)
            write_response(socket, version, false, http::status::payload_too_large,
                           error_body("request body exceeds this card's context", "invalid_request_error", "body_too_large"));
        else
            spdlog::warn("http[{}] llm read: {}", conn_id, ec.message());
        return true;
    };
    const auto drain = [&] {
        body_stream.drain();
        return !read_failed();
    };

    if (service->state() != LlmService::State::Ready) {
        if (!drain()) return false;
        const bool failed = service->state() == LlmService::State::Failed;
        return write_response(socket, version, keep_alive, http::status::service_unavailable,
                              error_body(failed ? "the LLM failed to load on this burrow" : "the LLM is still loading",
                                         "server_error", failed ? "failed" : "loading"));
    }
    const auto& settings = service->settings();

    try {
        if (req.method() != http::verb::post && !drain()) return false;
        if (route == "models" && req.method() == http::verb::get) {
            const auto kv = service->engine().kv_stats();
            return write_response(socket, version, keep_alive, http::status::ok,
                {{"object", "list"}, {"data", Json::array({{{"id", settings.name}, {"object", "model"}, {"created", unix_now()},
                                                              {"owned_by", "foxburrow"}, {"max_model_len", settings.context},
                                                              // the encoder whose image_embeds this card accepts (§6.2)
                                                              {"encoder", service->encoder_identity()},
                                                              {"max_soft_tokens", gemma4::kMaxSoftTokens},
                                                              {"image_width", gemma4::kVisionWidth},
                                                              // the card's load now: sequences running (of its
                                                              // slots) and requests waiting their turn; and its
                                                              // KV pool's pages (those a step's chunks may need
                                                              // aside: the rest is what sequences can hold)
                                                              {"running", kv.live}, {"slots", kv.slots},
                                                              {"waiting", service->engine().waiting()},
                                                              {"kv_pages", kv.pages - kv.reserve}}})}});
        }
        if (req.method() != http::verb::post)
            return write_response(socket, version, keep_alive, http::status::method_not_allowed,
                                  error_body("use POST", "invalid_request_error", "method_not_allowed"));
        // Parsed as it arrives: each image_embeds string decoded once complete
        // (BodySax). A body refused before its end is read to its end and
        // dropped, as one was when it was read whole, so the client reads the
        // refusal (closed with its body unread, the socket would reset).
        BodySax sax;
        bool parsed = false;
        {
            std::istream in(&body_stream);
            parsed = Json::sax_parse(in, &sax);
        }
        if (read_failed()) return false;
        if (!parser.is_done() && !drain()) return false;
        if (sax.api_error) throw *sax.api_error;
        if (sax.bad) bad_request(*sax.bad);
        if (!parsed) bad_request("the body is not valid JSON" + (sax.syntax.empty() ? std::string() : ": " + sax.syntax));
        sax.release_unreferenced();
        const auto& body = sax.root;

        if (route == "tokenize") {
            std::vector<std::int32_t> ids;
            if (body.contains("messages")) {
                // Images counted exactly as a chat request expands them.
                ChatRequest r;
                r.images = collect_images(body, *service, sax.staged);
                r.prompt = tokenize(render(body), *service);
                expand_images(r);
                ids = std::move(r.prompt);
            }
            else if (body.contains("prompt") && body["prompt"].is_string()) ids = service->tokenizer().encode(body["prompt"].get<std::string>());
            else bad_request("messages or prompt is required");
            return write_response(socket, version, keep_alive, http::status::ok,
                                  {{"count", ids.size()}, {"max_model_len", settings.context}, {"tokens", ids}});
        }
        if (route == "chat/completions") {
            auto chat = parse_chat(body, *service, sax.staged);
            // Admission first: a raw image the card's prefix cache already
            // holds is never encoded. The raw images it lacks are encoded on
            // this burrow's EMBED cards, all at once, and admission is asked
            // again with their encodings; client references it lacks are a 409.
            for (int round = 0;; ++round) {
                gemma4::GenerationRequest gen;
                gen.prompt = chat.prompt;
                gen.sampling = chat.sampling;
                gen.constraint = chat.constraint;
                gen.images = chat.spans;
                std::vector<torch::Tensor> rows;
                for (std::size_t i = 0; i < chat.images.size(); ++i) {
                    if (chat.images[i].native.defined()) rows.push_back(chat.images[i].native);
                    else gen.images_by_reference.push_back(i);
                }
                if (!rows.empty()) gen.image_embeddings = torch::cat(rows, 0);
                chat.submitted = Clock::now();
                auto submitted = chat.queue ? service->engine().submit_or_wait(std::move(gen))
                                            : service->engine().submit(std::move(gen));
                if (submitted.refusal == gemma4::Refusal::ImageMissing) {
                    Json missing = Json::array();
                    std::vector<std::size_t> to_encode;
                    for (const auto i : submitted.missing_images) {
                        if (chat.images[i].kind == ChatImage::Kind::Reference) missing.push_back(chat.images[i].sha_hex);
                        else to_encode.push_back(i);
                    }
                    if (!missing.empty()) {
                        auto err = error_body("images referenced by hash are not cached on this card", "invalid_request_error",
                                              "embeddings_needed");
                        err["error"]["missing"] = missing;
                        return write_response(socket, version, keep_alive, http::status::conflict, err);
                    }
                    if (round > 0 || to_encode.empty()) throw std::logic_error("images with data were refused as missing");
                    // Every encode this request started is cancelled (or its
                    // result released) when the request leaves by any path:
                    // an abandoned exclusive EMBED would keep its card held.
                    struct Encodes {
                        std::vector<std::pair<std::size_t, std::shared_ptr<EmbedJob>>> jobs;
                        ~Encodes() {
                            for (auto& [i, job] : jobs) discard_local_embed(job);
                        }
                    } encodes;
                    const auto encode_started = Clock::now();
                    for (const auto i : to_encode)
                        encodes.jobs.emplace_back(i, submit_local_embed(EncodedImageBytes(std::move(chat.images[i].file))));
                    chat.encoded = static_cast<int>(to_encode.size());
                    const auto deadline = Clock::now() + kStall;
                    for (auto& [i, job] : encodes.jobs) {
                        // In short waits, so a client that has gone is noticed
                        // and its encodes are cancelled.
                        for (;;) {
                            const auto state = job->wait_terminal(std::min(deadline, Clock::now() + std::chrono::milliseconds(250)));
                            if (state == JobState::Done || state == JobState::Failed || state == JobState::Cancelled) break;
                            if (Clock::now() >= deadline) break;
                            if (peer_gone(socket)) return false;
                        }
                        auto encoded = await_local_embed(job, Clock::now());
                        job.reset();   // taken: nothing left to discard
                        if (encoded.meta.value("encoder", std::string()) != service->encoder_identity())
                            throw std::runtime_error("this burrow's vision encoder is not the one the LLM's projector was trained with");
                        if (encoded.tokens.size(0) != chat.images[i].tokens)
                            throw std::runtime_error("an image encoded to another token count than its size gives");
                        chat.images[i].native = std::move(encoded.tokens);
                    }
                    chat.encode_seconds = std::chrono::duration<double>(Clock::now() - encode_started).count();
                    continue;
                }
                if (submitted.refusal != gemma4::Refusal::None)
                    return write_response(socket, version, keep_alive, http::status::service_unavailable,
                                          error_body(refusal_message(submitted.refusal), "server_error",
                                                     gemma4::to_string(submitted.refusal)));
                return run_chat(socket, version, keep_alive, *service, chat, submitted.stream, submitted.cached_tokens);
            }
        }
        return write_response(socket, version, keep_alive, http::status::not_found,
                              error_body("no such LLM route", "invalid_request_error", "not_found"));
    } catch (const ApiError& e) {
        return write_response(socket, version, keep_alive, e.status, error_body(e.what(), "invalid_request_error", e.code));
    } catch (const NoEncoder& e) {
        return write_response(socket, version, keep_alive, http::status::bad_request,
                              error_body(e.what(), "invalid_request_error", "no_encoder"));
    } catch (const std::out_of_range& e) {
        return write_response(socket, version, keep_alive, http::status::not_found,
                              error_body(e.what(), "invalid_request_error", "model_not_found"));
    } catch (const std::domain_error& e) {
        return write_response(socket, version, keep_alive, http::status::bad_request,
                              error_body(e.what(), "invalid_request_error", "unsupported"));
    } catch (const std::invalid_argument& e) {
        return write_response(socket, version, keep_alive, http::status::bad_request,
                              error_body(e.what(), "invalid_request_error", "invalid_request"));
    } catch (const std::exception& e) {
        spdlog::error("http[{}] llm {}: {}", conn_id, route, e.what());
        return write_response(socket, version, false, http::status::internal_server_error,
                              error_body(e.what(), "server_error", "internal"));
    }
}

}  // namespace foxburrow
