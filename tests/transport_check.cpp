#include "foxburrow/delivery_token.hpp"
#include "foxburrow/inbound_frame_budget.hpp"
#include "foxburrow/socket_deadline.hpp"

#include <boost/asio/executor_work_guard.hpp>
#include <boost/asio/read.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace asio = boost::asio;
namespace http = boost::beast::http;
using tcp = asio::ip::tcp;
using namespace std::chrono_literals;

void check(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}

struct Connection {
    asio::io_context io;
    asio::executor_work_guard<asio::io_context::executor_type> work{io.get_executor()};
    tcp::acceptor listener{io, {asio::ip::address_v4::loopback(), 0}};
    tcp::socket peer{io}, server{io};
    std::thread runner;
    Connection() {
        peer.connect(listener.local_endpoint());
        listener.accept(server);
        runner = std::thread([this] { io.run(); });
    }
    ~Connection() { work.reset(); io.stop(); if (runner.joinable()) runner.join(); }
};

void stalled_request(bool body) {
    Connection c;
    const std::string input = body ? "POST / HTTP/1.1\r\nHost: test\r\nContent-Length: 8\r\n\r\nx"
                                   : "G";
    asio::write(c.peer, asio::buffer(input));
    boost::beast::flat_buffer buffer;
    http::request_parser<http::string_body> parser;
    boost::system::error_code ec;
    const auto start = std::chrono::steady_clock::now();
    {
        foxburrow::SocketDeadline deadline(c.server, 50ms);
        if (body) http::read(c.server, buffer, parser, ec);
        else http::read_header(c.server, buffer, parser, ec);
    }
    check(bool(ec), "partial request unexpectedly succeeded");
    check(std::chrono::steady_clock::now() - start < 2s, "partial request did not time out");
}

void stalled_response() {
    Connection c;
    c.server.set_option(asio::socket_base::send_buffer_size(4096));
    c.peer.set_option(asio::socket_base::receive_buffer_size(4096));
    std::vector<char> response(8 * 1024 * 1024, 'x');
    boost::system::error_code ec;
    const auto start = std::chrono::steady_clock::now();
    {
        foxburrow::SocketDeadline deadline(c.server, 50ms);
        asio::write(c.server, asio::buffer(response), ec);
    }
    check(bool(ec), "stalled reader did not interrupt write");
    check(std::chrono::steady_clock::now() - start < 2s, "response did not time out");
}

void cancelled_deadline() {
    Connection c;
    for (int i = 0; i != 100; ++i) {
        foxburrow::SocketDeadline deadline(c.server, 50ms);
    }
    std::this_thread::sleep_for(100ms);
    const std::string input = "GET / HTTP/1.1\r\nHost: test\r\n\r\n";
    asio::write(c.peer, asio::buffer(input));
    boost::beast::flat_buffer buffer;
    http::request_parser<http::empty_body> parser;
    boost::system::error_code ec;
    {
        foxburrow::SocketDeadline deadline(c.server, 1s);
        http::read_header(c.server, buffer, parser, ec);
    }
    check(!ec, "cancelled deadline shut down later operation");
}

void backlog_and_tokens() {
    foxburrow::InboundFrameBudget budget;
    for (int i = 0; i != 4; ++i) {
        check(budget.can_read(), "small-frame budget filled early");
        budget.queued(1);
    }
    check(!budget.can_read(), "unbounded frame queue");
    for (int i = 0; i != 4; ++i) budget.finished(1);
    const auto n = foxburrow::InboundFrameBudget::max_frame_bytes;
    budget.queued(n); check(budget.can_read(), "second large frame should fit");
    budget.queued(n); check(!budget.can_read(), "unbounded byte queue");
    budget.finished(n); check(budget.can_read(), "completion failed to resume reads");
    budget.finished(n);
    const auto token = foxburrow::delivery_token("instance:result", 17);
    check(foxburrow::delivery_revision("instance:result", token) == 17, "valid token rejected");
    for (const auto invalid : {"", "instance:result:0", "instance:result:17x",
             "instance:result:-1", "instance:result:18446744073709551616",
             "other:result:17", "instance:terminal:17", "instance:resultx:17"})
        check(!foxburrow::delivery_revision("instance:result", invalid), "stale/malformed token accepted");
}

int main() {
    try {
        stalled_request(false); stalled_request(true); stalled_response();
        cancelled_deadline(); backlog_and_tokens();
        std::cout << "transport deadline, backlog and token checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
