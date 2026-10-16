#pragma once

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/event_bus.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace foxburrow {

// Beast-based HTTP + WebSocket server. All API routes under /api/v1/.
//
// Authentication: a single shared `api_token`. Accept either
// `Authorization: Bearer <token>` header or `?apikey=<token>` query.
// Empty token disables auth (dev mode, with a startup warning).
class HttpServer {
public:
    // `address` is the interface to bind. It was parsed into ServerConfig and
    // then IGNORED — the acceptor hardcoded INADDR_ANY — so an operator who set
    // `address = 127.0.0.1` to keep an unauthenticated API off a shared host got
    // 0.0.0.0 anyway, and the startup line even printed "listening on 0.0.0.0"
    // as if that were the configuration. Empty = bind all interfaces.
    // `stream_handlers` adds handler threads for long-lived streamed replies
    // (the LLM's sequence slots).
    HttpServer(Dispatcher& dispatcher, EventBus& bus,
               uint16_t port, int io_threads = 4,
               std::string api_token = "",
               std::string address = "",
               int stream_handlers = 0);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Block this thread until the server is stopped (e.g. by SIGINT).
    void run();
    // May be called by a normal control thread; teardown stays in run().
    void request_stop();
    void stop();

private:
    void io_loop();

    Dispatcher& dispatcher_;
    EventBus&   events_;
    uint16_t port_;
    int io_threads_;
    std::string api_token_;
    std::atomic<bool> stop_{false};
    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    std::mutex teardown_mu_;
    bool stopped_ = false;
    std::vector<std::thread> threads_;
    // 1 Hz heartbeat broadcaster (PLAN.md §3 / EXPECTATIONS §15).
    std::thread              heartbeat_thread_;
    // Underlying io_context and acceptor live in the .cpp (PIMPL-light).
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Install the request-validation ceiling for width/height/hires output edge:
// the LARGEST eff_max_output_edge across enabled cards. Call once at startup.
//
// `max_output_edge` is documented, parsed from [defaults] and every
// [GPU-<uuid>] section, has eff_* resolvers and ships as 4096 — and nothing in
// the tree read it. Every request was validated against a hardcoded 8192
// instead, so a card configured `max_output_edge = 2048` got no protection.
// Clamped to the hard arithmetic bound internally; 0 or negative leaves the
// default in place.
//
// This is the FLEET-WIDE bound and it only decides whether a request is
// admissible anywhere. The PER-CARD value is enforced separately, by
// Gpu::max_output_edge() in the scheduler's fit gate, so a card configured
// below its widest peer is skipped for stages it may not produce.
void set_max_output_edge_limit(int edge);

// Read back the installed fleet-wide ceiling. The upscale op needs it: its
// output edge is input_edge * model_scale, which no submit-time validator can
// bound because the scale is a property of the chosen upscaler, not the request.
int max_output_edge_limit_value();

}  // namespace foxburrow
