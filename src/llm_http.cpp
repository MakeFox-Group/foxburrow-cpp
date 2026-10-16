#include "foxburrow/llm_http.hpp"

#include "foxburrow/gemma4_chat.hpp"
#include "foxburrow/llm_service.hpp"
#include "foxburrow/socket_deadline.hpp"

#include <boost/asio/write.hpp>
#include <nlohmann/json.hpp>
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdio>
#include <optional>
#include <string>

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
// A request whose engine produces nothing for this long has failed.
constexpr auto kStall = std::chrono::minutes(5);

std::string dump(const Json& j) { return j.dump(-1, ' ', false, Json::error_handler_t::replace); }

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

bool write_response(tcp::socket& socket, unsigned version, bool keep_alive, http::status status, const Json& body) {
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

// The request as the engine needs it.
struct ChatRequest {
    std::vector<std::int32_t> prompt;
    gemma4::SamplingParams sampling;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false;
    std::string model;
    std::optional<gemma4::Constraint> constraint;   // response_format, or the tool-call grammar
};

[[noreturn]] void bad_request(const std::string& what) { throw std::invalid_argument(what); }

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

std::string render(const Json& body, const LlmService& service) {
    if (!body.contains("messages")) bad_request("messages is required");
    for (const auto& m : body["messages"]) {
        if (m.is_object() && m.contains("content") && m["content"].is_array()) {
            for (const auto& part : m["content"]) {
                if (part.is_object() && part.contains("type") && part["type"].is_string()
                    && (part["type"] == "image_url" || part["type"] == "input_image" || part["type"] == "image_embeds"))
                    throw std::domain_error("images are not served by this burrow yet");
            }
        }
    }
    Gemma4ChatOptions options;
    options.enable_thinking = thinking_requested(body);
    options.add_generation_prompt = body.value("add_generation_prompt", true);
    const auto messages = normalize_chat_messages(body["messages"]);
    const auto tools = body.contains("tools") ? body["tools"] : Json();
    (void)service;
    return render_chat_prompt(messages, tools, options);
}

ChatRequest parse_chat(const Json& body, LlmService& service) {
    ChatRequest r;
    if (!body.is_object()) bad_request("the body must be a JSON object");
    r.model = body.value("model", service.settings().name);
    if (r.model != service.settings().name) throw std::out_of_range("model '" + r.model + "' is not served here");
    if (body.contains("n") && body["n"] != 1) bad_request("only n = 1 is supported");
    const bool thinking = thinking_requested(body);
    if (body.contains("response_format") && !body["response_format"].is_null()) {
        const auto& rf = body["response_format"];
        if (!rf.is_object() || !rf.contains("type") || !rf["type"].is_string())
            bad_request("response_format must be an object with a type");
        const auto type = rf["type"].get<std::string>();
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
    r.prompt = service.tokenizer().encode(render(body, service));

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
    if (body.contains("logprobs") && body["logprobs"].is_boolean()) s.logprobs = body["logprobs"].get<bool>();
    if (body.contains("top_logprobs") && body["top_logprobs"].is_number_integer()) {
        s.top_logprobs = body["top_logprobs"].get<int>();
        if (s.top_logprobs < 0 || s.top_logprobs > 20) bad_request("top_logprobs must be 0..20");
    }
    r.stop = stop_list(body.contains("stop") ? body["stop"] : Json());
    r.stream = body.value("stream", false);
    if (body.contains("stream_options") && body["stream_options"].is_object())
        r.include_usage = body["stream_options"].value("include_usage", false);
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
    std::string push(const std::string& text) {
        if (stops.empty()) return text;
        held += text;
        for (const auto& s : stops) {
            if (s.empty()) continue;
            if (const auto at = held.find(s); at != std::string::npos) {
                hit = true;
                auto out = held.substr(0, at);
                held.clear();
                return out;
            }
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
    std::string finish() { auto out = std::move(held); held.clear(); return out; }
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
              const std::shared_ptr<gemma4::GenerationStream>& stream) {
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

    std::optional<SseWriter> sse;
    if (req.stream) {
        sse.emplace(socket, version);
        if (!sse->ok()) { stream->cancel(); return false; }
    }
    auto chunk = [&](Json delta, Json finish, const std::vector<gemma4::TokenLogprob>* lps) {
        Json choice = {{"index", 0}, {"delta", std::move(delta)}, {"logprobs", lps && !lps->empty() ? logprobs_json(*lps, tok) : Json()},
                       {"finish_reason", std::move(finish)}};
        return sse->event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req.model},
                           {"choices", Json::array({std::move(choice)})}});
    };
    if (sse && !chunk({{"role", "assistant"}, {"content", ""}}, Json(), nullptr)) { stream->cancel(); return false; }

    auto deliver = [&](const Gemma4OutputParser::Delta& d, const std::vector<gemma4::TokenLogprob>* lps) {
        const auto text = stops.push(d.content);
        reasoning += d.reasoning;
        content += text;
        const auto first_call = static_cast<int>(calls.size());
        calls.insert(calls.end(), d.calls.begin(), d.calls.end());
        if (!sse || (text.empty() && d.reasoning.empty() && d.calls.empty() && !(lps && !lps->empty()))) return true;
        Json delta = Json::object();
        if (!text.empty()) delta["content"] = text;
        if (!d.reasoning.empty()) {
            delta["reasoning_content"] = d.reasoning;
            delta["reasoning_details"] = Json::array({{{"type", "reasoning.text"}, {"text", d.reasoning}}});
        }
        if (!d.calls.empty()) {
            Json tc = Json::array();
            for (std::size_t i = 0; i < d.calls.size(); ++i) tc.push_back(tool_call_json(d.calls[i], first_call + static_cast<int>(i)));
            delta["tool_calls"] = std::move(tc);
        }
        return chunk(std::move(delta), Json(), lps);
    };

    auto last_event = Clock::now();
    for (;;) {
        const auto deadline = sse ? Clock::now() + kKeepalive : Clock::now() + kStall;
        auto event = stream->next(deadline);
        if (!event) {
            if (Clock::now() - last_event > kStall) {
                stream->cancel();
                if (sse) { chunk(Json::object(), "error", nullptr); return false; }
                return write_response(socket, version, false, http::status::gateway_timeout,
                                      error_body("the engine stopped producing output", "server_error", "stalled"));
            }
            if (sse && !sse->comment()) { stream->cancel(); return false; }
            continue;
        }
        last_event = Clock::now();
        if (event->kind == gemma4::GenerationEvent::Kind::Failed) {
            if (sse) { chunk(Json::object(), "error", nullptr); return false; }
            return write_response(socket, version, keep_alive, http::status::internal_server_error,
                                  error_body(event->error, "server_error", "engine_failed"));
        }
        if (event->kind == gemma4::GenerationEvent::Kind::Delta) {
            for (const auto token : event->ids) {
                if (in_reasoning) ++reasoning_tokens;
                if (token == gemma4::kChannel) in_reasoning = true;
                if (token == gemma4::kChannelEnd) in_reasoning = false;
            }
            Gemma4OutputParser::Delta d;
            for (const auto token : event->ids) {
                auto part = parser.push(token);
                d.reasoning += part.reasoning;
                d.content += part.content;
                d.calls.insert(d.calls.end(), part.calls.begin(), part.calls.end());
            }
            logprobs.insert(logprobs.end(), event->logprobs.begin(), event->logprobs.end());
            if (!deliver(d, &event->logprobs)) { stream->cancel(); return false; }
            if (stops.hit) {
                // A stop string ends the reply here; the engine frees the sequence.
                stream->cancel();
                event->kind = gemma4::GenerationEvent::Kind::Finished;
                event->finish_reason = "stop";
            } else {
                continue;
            }
        }
        // Finished.
        auto tail = parser.finish();
        if (!deliver(tail, nullptr)) return false;
        if (!stops.hit) {
            const auto rest = stops.finish();
            content += rest;
            if (sse && !rest.empty() && !chunk({{"content", rest}}, Json(), nullptr)) return false;
        }
        // "tool_calls" exactly when the reply carries calls: <|tool_response>
        // after no call (or after a malformed one, kept as content) is a stop.
        std::string finish = event->finish_reason;
        if (!calls.empty()) finish = "tool_calls";
        else if (finish == "tool_calls") finish = "stop";
        const auto usage = usage_json(*event, reasoning_tokens);
        if (sse) {
            if (!chunk(Json::object(), finish, nullptr)) return false;
            if (req.include_usage
                && !sse->event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", req.model},
                                {"choices", Json::array()}, {"usage", usage}}))
                return false;
            return sse->done();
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
        return write_response(socket, version, keep_alive, http::status::ok,
                              {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", req.model},
                               {"choices", Json::array({std::move(choice)})}, {"usage", usage}});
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
    http::request_parser<http::string_body> parser(std::move(header));
    parser.body_limit(limit);
    beast::error_code ec;
    {
        SocketDeadline deadline(socket, kIoTimeout);
        http::read(socket, buffer, parser, ec);
    }
    if (ec) {
        spdlog::warn("http[{}] llm read: {}", conn_id, ec.message());
        return false;
    }
    const auto& req = parser.get();
    const bool keep_alive = req.keep_alive();
    const std::string target(req.target());
    const std::string path = target.substr(0, target.find('?'));
    const auto route = path.substr(kPrefix.size());

    if (service->state() != LlmService::State::Ready) {
        const bool failed = service->state() == LlmService::State::Failed;
        return write_response(socket, version, keep_alive, http::status::service_unavailable,
                              error_body(failed ? "the LLM failed to load on this burrow" : "the LLM is still loading",
                                         "server_error", failed ? "failed" : "loading"));
    }
    const auto& settings = service->settings();

    try {
        if (route == "models" && req.method() == http::verb::get) {
            return write_response(socket, version, keep_alive, http::status::ok,
                {{"object", "list"}, {"data", Json::array({{{"id", settings.name}, {"object", "model"}, {"created", unix_now()},
                                                              {"owned_by", "foxburrow"}, {"max_model_len", settings.context}}})}});
        }
        if (req.method() != http::verb::post)
            return write_response(socket, version, keep_alive, http::status::method_not_allowed,
                                  error_body("use POST", "invalid_request_error", "method_not_allowed"));
        const auto body = Json::parse(req.body(), nullptr, false);
        if (body.is_discarded()) bad_request("the body is not valid JSON");

        if (route == "tokenize") {
            std::vector<std::int32_t> ids;
            if (body.contains("messages")) ids = service->tokenizer().encode(render(body, *service));
            else if (body.contains("prompt") && body["prompt"].is_string()) ids = service->tokenizer().encode(body["prompt"].get<std::string>());
            else bad_request("messages or prompt is required");
            return write_response(socket, version, keep_alive, http::status::ok,
                                  {{"count", ids.size()}, {"max_model_len", settings.context}, {"tokens", ids}});
        }
        if (route == "chat/completions") {
            const auto chat = parse_chat(body, *service);
            gemma4::GenerationRequest gen;
            gen.prompt = chat.prompt;
            gen.sampling = chat.sampling;
            gen.constraint = chat.constraint;
            auto submitted = service->engine().submit(std::move(gen));
            if (submitted.refusal == gemma4::Refusal::ImageMissing) {
                Json missing = Json::array();
                for (const auto& d : submitted.missing_images) {
                    std::string hex;
                    char b[3];
                    for (const auto x : d.bytes) { std::snprintf(b, sizeof b, "%02x", x); hex += b; }
                    missing.push_back(hex);
                }
                auto err = error_body("images referenced by hash are not cached on this card", "invalid_request_error",
                                      "embeddings_needed");
                err["error"]["missing"] = missing;
                return write_response(socket, version, keep_alive, http::status::conflict, err);
            }
            if (submitted.refusal != gemma4::Refusal::None)
                return write_response(socket, version, keep_alive, http::status::service_unavailable,
                                      error_body(refusal_message(submitted.refusal), "server_error",
                                                 gemma4::to_string(submitted.refusal)));
            return run_chat(socket, version, keep_alive, *service, chat, submitted.stream);
        }
        return write_response(socket, version, keep_alive, http::status::not_found,
                              error_body("no such LLM route", "invalid_request_error", "not_found"));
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
