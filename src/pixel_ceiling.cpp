#include "foxburrow/pixel_ceiling.hpp"

#include "foxburrow/gpu.hpp"
#include "foxburrow/owned_tasks.hpp"

#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace foxburrow {
namespace {
// The advertisement's own sanity ceiling (dispatcher.cpp): sizes are worked
// out up to it and no further.
constexpr std::size_t kPixelLimit = 8ULL * 1024 * 1024;
// The smallest side tried. A card that cannot hold this has no ceiling to
// advertise that the fit tests would not already give.
constexpr int kFloorSide = 512;
// How often one asking is taken up again after its plans threw.
constexpr int kAttempts = 3;

struct Waiting {
    const Gpu* card = nullptr;
    PixelCeilingRequest request;
    std::string asked_key;
};

struct Asked {
    bool taken = false;              // waiting, running or done
    int failures = 0;
    std::size_t text_weight = 0;     // the lightest taken up so far
};

struct State {
    std::mutex mu;
    std::unordered_map<std::string, Asked> asked;
    std::deque<Waiting> waiting;
    bool running = false;
    // card, architecture, text weight and what the card placed -> the ceiling
    // found (SIZE_MAX: everything up to the limit fits; 0: not even the floor).
    std::unordered_map<std::string, std::size_t> found;
    // (card, family, placeable) -> the largest ceiling among them
    std::unordered_map<std::string, std::size_t> advertised;
    OwnedTasks tasks;
};
State& state() {
    static State s;
    return s;
}

std::string advertised_key(int cuda, ModelFamily family, std::size_t placeable) {
    return std::to_string(cuda) + ":" + std::string(family_to_string(family)) + ":" + std::to_string(placeable);
}

// The first size of this shape (aw:ah) that does not fit, in pixels; SIZE_MAX
// when every size up to the limit fits; 0 when not even the floor does.
std::size_t first_size_that_misses(const PixelCeilingRequest& request, int aw, int ah,
                                   std::size_t placeable, int max_edge) {
    const int step = std::max(1, request.step);
    const auto pixels = [&](int k) {
        return static_cast<std::size_t>(aw) * k * step * static_cast<std::size_t>(ah) * k * step;
    };
    const auto fits = [&](int k) {
        const auto smallest = request.smallest_plan(aw * k * step, ah * k * step);
        return smallest != 0 && smallest <= placeable;
    };
    int low = std::max(1, kFloorSide / step / std::max(aw, ah));
    // (the largest multiple inside the edge limit and just past the pixel limit)
    int high = max_edge / step / std::max(aw, ah);
    while (high > low && pixels(high - 1) > kPixelLimit) --high;
    if (high <= low) return SIZE_MAX;
    if (!fits(low)) return 0;
    if (fits(high)) return SIZE_MAX;
    // low fits, high does not: a plan's bytes only grow with the picture.
    while (high - low > 1) {
        const int middle = low + (high - low) / 2;
        if (fits(middle)) low = middle;
        else high = middle;
    }
    return pixels(high);
}

void work_out() {
    auto& s = state();
    for (;;) {
        Waiting item;
        {
            std::lock_guard lock(s.mu);
            if (s.waiting.empty()) {
                s.running = false;
                return;
            }
            item = std::move(s.waiting.front());
            s.waiting.pop_front();
        }
        const auto& card = *item.card;
        const auto& request = item.request;
        const auto family = std::string(family_to_string(request.family));
        const auto begin = std::chrono::steady_clock::now();
        try {
            if (card.power_status() != Gpu::Power::Online) throw std::runtime_error("card is not online");
            const auto placeable = card.placeable_vram();
            if (placeable == 0) throw std::runtime_error("card has no arena");
            torch::NoGradGuard no_grad;
            const auto architecture = request.architecture();
            const auto key = card.uuid() + ":" + family + ":" + architecture + ":"
                + std::to_string(request.text_weight) + ":" + std::to_string(placeable);
            {
                std::lock_guard lock(s.mu);
                if (s.found.count(key)) continue;   // known on this card
            }
            const int max_edge = card.max_output_edge() > 0 ? card.max_output_edge() : 4096;
            // Square, tall and wide: the most pixels any of them fits is the ceiling.
            std::size_t ceiling = 0;
            for (const auto& [aw, ah] : {std::pair{1, 1}, std::pair{1, 2}, std::pair{2, 1}}) {
                const auto miss = first_size_that_misses(request, aw, ah, placeable, max_edge);
                const auto top = miss == SIZE_MAX ? SIZE_MAX : (miss == 0 ? 0 : miss - 1);
                ceiling = std::max(ceiling, top);
            }
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
            {
                std::lock_guard lock(s.mu);
                s.found.emplace(key, ceiling);
                if (ceiling != 0) {
                    auto& best = s.advertised[advertised_key(card.cuda_index(), request.family, placeable)];
                    best = std::max(best, ceiling);
                }
            }
            if (ceiling == SIZE_MAX)
                spdlog::info("[pixel-ceiling] cuda={} family={} places {} MiB: every size up to the limit fits ({:.0f} ms)",
                    card.cuda_index(), family, placeable >> 20, elapsed);
            else if (ceiling == 0)
                spdlog::warn("[pixel-ceiling] cuda={} family={} places {} MiB: not even {} px a side fits ({:.0f} ms)",
                    card.cuda_index(), family, placeable >> 20, kFloorSide, elapsed);
            else
                spdlog::info("[pixel-ceiling] cuda={} family={} places {} MiB: the largest denoise is {} px ({:.0f} ms)",
                    card.cuda_index(), family, placeable >> 20, ceiling, elapsed);
        } catch (const std::exception& error) {
            spdlog::warn("[pixel-ceiling] cuda={} family={}: could not be worked out: {}",
                card.cuda_index(), family, error.what());
            // (taken up again by a later plan build, a bounded number of times)
            std::lock_guard lock(s.mu);
            if (const auto asked = s.asked.find(item.asked_key); asked != s.asked.end()) {
                if (++asked->second.failures < kAttempts) asked->second.taken = false;
            }
        }
    }
}
}  // namespace

void request_pixel_ceiling(const Gpu& card, PixelCeilingRequest request) {
    if (!request.smallest_plan || !request.architecture) return;
    auto& s = state();
    const auto asked_key = card.uuid() + ":" + std::string(family_to_string(request.family)) + ":"
        + request.weights + ":" + std::to_string(card.placeable_vram());
    std::lock_guard lock(s.mu);
    auto& asked = s.asked[asked_key];
    if (asked.taken && request.text_weight >= asked.text_weight) return;
    if (!asked.taken && asked.failures >= kAttempts) return;
    asked.taken = true;
    asked.text_weight = request.text_weight;
    s.waiting.push_back({&card, std::move(request), asked_key});
    if (s.running) return;
    s.running = true;
    try {
        s.tasks.start([] { work_out(); });
    } catch (const std::exception& error) {
        s.running = false;
        s.waiting.clear();
        asked.taken = false;
        ++asked.failures;
        spdlog::warn("[pixel-ceiling] background thread could not start: {}", error.what());
    }
}

std::size_t exact_pixel_ceiling(int cuda_index, ModelFamily family, std::size_t placeable) {
    auto& s = state();
    std::lock_guard lock(s.mu);
    const auto found = s.advertised.find(advertised_key(cuda_index, family, placeable));
    return found == s.advertised.end() ? 0 : found->second;
}

}  // namespace foxburrow
