#pragma once

#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/steady_timer.hpp>

#include <chrono>
#include <cerrno>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <system_error>
#include <sys/socket.h>
#include <unistd.h>

namespace foxburrow {

// Bounds a synchronous operation while the socket's io_context runs elsewhere.
// A duplicate descriptor identifies the connection even if its original fd is
// closed/reused. Expiry shuts down that connection, interrupting blocked I/O.
class SocketDeadline {
public:
    SocketDeadline(boost::asio::ip::tcp::socket& socket,
                   std::chrono::steady_clock::duration duration)
        : state_(std::make_shared<State>()), timer_(socket.get_executor()) {
        state_->fd = ::fcntl(socket.native_handle(), F_DUPFD_CLOEXEC, 0);
        if (state_->fd < 0)
            throw std::system_error(errno, std::generic_category(), "duplicate deadline socket");
        timer_.expires_after(duration);
        timer_.async_wait([state = state_](const boost::system::error_code& ec) {
            if (ec) return;
            std::lock_guard lock(state->mu);
            if (state->armed) {
                state->armed = false;
                ::shutdown(state->fd, SHUT_RDWR);
            }
        });
    }

    ~SocketDeadline() {
        // Serialize against a timeout already dispatched on an I/O thread.
        // Once this returns no callback may shut down a later operation.
        std::lock_guard lock(state_->mu);
        state_->armed = false;
        // A progress writer can finish many chunks before cancelled timer
        // callbacks run. Release the duplicate now; disarming under this
        // mutex prevents any later callback from touching a reused descriptor.
        if (state_->fd >= 0) {
            ::close(state_->fd);
            state_->fd = -1;
        }
        // The timer's destructor cancels its wait without a throwing cancel API.
    }
    SocketDeadline(const SocketDeadline&) = delete;
    SocketDeadline& operator=(const SocketDeadline&) = delete;

private:
    struct State {
        ~State() { if (fd >= 0) ::close(fd); }
        std::mutex mu;
        int fd = -1;
        bool armed = true;
    };
    std::shared_ptr<State> state_;
    boost::asio::steady_timer timer_;
};

} // namespace foxburrow
