#include "foxburrow/lane.hpp"

#include "foxburrow/event_bus.hpp"
#include "foxburrow/events.hpp"

#include <c10/cuda/CUDAGuard.h>

namespace foxburrow {

Lane::Lane(int index, Gpu& card, int split_slot, int split_count, bool tagger)
    : index_(index),
      card_(card),
      split_slot_(split_slot),
      split_count_(split_count > 1 ? split_count : 1),
      tagger_(tagger),
      crash_slot_(index) {
    // Split lanes each get a distinct pool stream on the physical device so
    // their kernels overlap; a non-split card keeps the default stream
    // (identical scheduling to pre-split). getStreamFromPool touches the
    // device, so guard it. The tagger lane always has a stream of its own:
    // it runs beside whatever the card's scheduler slots are running.
    if (split_count_ > 1 || tagger_) {
        c10::cuda::CUDAGuard g(static_cast<int8_t>(card_.cuda_index()));
        stream_ = c10::cuda::getStreamFromPool(
            /*isHighPriority=*/false,
            static_cast<c10::DeviceIndex>(card_.cuda_index()));
    }
}

c10::cuda::CUDAStream Lane::stream() const {
    return stream_ ? *stream_
                   : c10::cuda::getDefaultCUDAStream(
                         static_cast<c10::DeviceIndex>(card_.cuda_index()));
}

void Lane::bump_pending(std::ptrdiff_t delta) noexcept {
    if (delta >= 0) {
        pending_work_.fetch_add(static_cast<std::size_t>(delta),
                                std::memory_order_acq_rel);
    } else {
        const auto sub = static_cast<std::size_t>(-delta);
        std::size_t cur = pending_work_.load(std::memory_order_acquire);
        while (cur > 0
               && !pending_work_.compare_exchange_weak(
                      cur, cur > sub ? cur - sub : 0,
                      std::memory_order_acq_rel)) {
            // CAS retry.
        }
    }
}

void Lane::set_busy() {
    auto prev = busy_.exchange(Gpu::Busy::Busy, std::memory_order_acq_rel);
    if (prev != Gpu::Busy::Busy) {
        if (auto* bus = card_.bus()) bus->publish(GpuBusy{index_});
    }
}

void Lane::set_ready() {
    auto prev = busy_.exchange(Gpu::Busy::Ready, std::memory_order_acq_rel);
    if (prev != Gpu::Busy::Ready) {
        if (auto* bus = card_.bus()) bus->publish(GpuReady{index_});
    }
}

void Lane::set_active_model(std::string label) {
    std::lock_guard<std::mutex> lk(active_mu_);
    active_model_ = std::move(label);
    active_since_ = std::chrono::steady_clock::now();
}

void Lane::clear_active_model() {
    std::lock_guard<std::mutex> lk(active_mu_);
    active_model_.clear();
    current_op_.clear();
    active_since_ = {};
}

std::string Lane::active_model() const {
    std::lock_guard<std::mutex> lk(active_mu_);
    return active_model_;
}

double Lane::active_model_age_s() const {
    std::lock_guard<std::mutex> lk(active_mu_);
    if (active_model_.empty()) return 0.0;
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - active_since_).count();
}

void Lane::set_current_op(std::string op) {
    std::lock_guard<std::mutex> lk(active_mu_);
    current_op_ = std::move(op);
}

std::string Lane::current_op() const {
    std::lock_guard<std::mutex> lk(active_mu_);
    return current_op_;
}

double Lane::current_op_running_ms() const {
    // Measured from active_since_ (set when the MODEL became active), not from
    // set_current_op. Preserved verbatim from the pre-split implementation --
    // the scheduler's predicted_free_ms is calibrated against this meaning.
    std::lock_guard<std::mutex> lk(active_mu_);
    if (current_op_.empty() || active_since_.time_since_epoch().count() == 0) return 0.0;
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - active_since_).count();
}

}  // namespace foxburrow
