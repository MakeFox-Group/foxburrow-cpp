#pragma once

#include "foxburrow/dispatcher.hpp"
#include "foxburrow/event_bus.hpp"

#include <atomic>
#include <cstdint>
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
    HttpServer(Dispatcher& dispatcher, EventBus& bus,
               uint16_t port, int io_threads = 4,
               std::string api_token = "");
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Block this thread until the server is stopped (e.g. by SIGINT).
    void run();
    void stop();

private:
    void io_loop();

    Dispatcher& dispatcher_;
    EventBus&   events_;
    uint16_t port_;
    int io_threads_;
    std::string api_token_;
    std::atomic<bool> stop_{false};
    std::vector<std::thread> threads_;
    // 1 Hz heartbeat broadcaster (PLAN.md §3 / EXPECTATIONS §15).
    std::thread              heartbeat_thread_;
    // Underlying io_context and acceptor live in the .cpp (PIMPL-light).
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
