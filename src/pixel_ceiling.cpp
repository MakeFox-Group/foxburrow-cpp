#include "foxburrow/pixel_ceiling.hpp"

#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"

#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace foxburrow {
namespace {
// The advertisement's own sanity ceiling (dispatcher.cpp): sizes are worked
// out up to it and no further.
constexpr std::size_t kPixelLimit = 8ULL * 1024 * 1024;
// The smallest side tried. A card that cannot hold this is advertised for
// nothing larger.
constexpr int kFloorSide = 512;
// How often one asking is taken up again after its plans threw.
constexpr int kAttempts = 3;

struct Asked {
    bool taken = false;              // waiting, running or done
    int failures = 0;
    std::size_t text_weight = 0;     // the lightest taken up so far
};

// One card's figure for one architecture and text weight.
//
// Worked out against the WHOLE card (its sealed budget), not what it places at
// the moment: a tagging card places less while its tagger sits and more while
// that is withheld, several times a minute, and a figure keyed on the moment
// was unknown again at every change (the advertisement fell back to the old
// formula each time). With less room than the whole card nothing more fits, so
// the whole card's figure bounds the card at all times; what the tagger takes
// is the exact plan's to judge at placement.
struct Found {
    int cuda = -1;
    ModelFamily family = ModelFamily::Unknown;
    std::size_t ceiling = 0;         // SIZE_MAX: everything up to the limit fits
};

struct State {
    std::mutex mu;
    std::unordered_map<std::string, Asked> asked;
    std::deque<std::pair<PixelCeilingRequest, std::string>> waiting;   // with its asked key
    bool running = false;
    bool stopping = false;
    std::unordered_map<std::string, Found> found;   // card, family, architecture, text weight
    // A thread of its own, not an OwnedTasks worker: those carry over the
    // execution and committed-plan scopes of whichever thread started them,
    // and a plan replay under another stage's committed plan is not this one.
    std::thread worker;
    ~State() {
        if (worker.joinable()) worker.join();
    }
};
State& state() {
    static State s;
    return s;
}

std::string asked_key(ModelFamily family, const std::string& weights) {
    return std::string(family_to_string(family)) + ":" + weights;
}

// The first size of this shape (aw:ah) that does not fit, in pixels; SIZE_MAX
// when every size up to the limit fits; 0 when not even the floor does.
std::size_t first_size_that_misses(const PixelCeilingRequest& request, const Gpu& card, int aw, int ah,
                                   std::size_t placeable, int max_edge) {
    const int step = std::max(1, request.step);
    const auto pixels = [&](int k) {
        return static_cast<std::size_t>(aw) * k * step * static_cast<std::size_t>(ah) * k * step;
    };
    const auto fits = [&](int k) {
        const auto smallest = request.smallest_plan(card, aw * k * step, ah * k * step);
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

// One card for one asking. Throws what the plans throw.
void work_out_card(State& s, const PixelCeilingRequest& request, const std::string& architecture, Gpu& card) {
    const auto family = std::string(family_to_string(request.family));
    const auto placeable = card.whole_vram();
    if (card.power_status() != Gpu::Power::Online || placeable == 0) return;
    const auto key = card.uuid() + ":" + family + ":" + architecture + ":" + std::to_string(request.text_weight);
    {
        std::lock_guard lock(s.mu);
        if (s.found.count(key)) return;
    }
    const auto begin = std::chrono::steady_clock::now();
    const int max_edge = card.max_output_edge() > 0 ? card.max_output_edge() : 4096;
    // Square, tall and wide: the most pixels any of them fits is the ceiling.
    std::size_t ceiling = 0;
    for (const auto& [aw, ah] : {std::pair{1, 1}, std::pair{1, 2}, std::pair{2, 1}}) {
        const auto miss = first_size_that_misses(request, card, aw, ah, placeable, max_edge);
        // (not even the floor: advertised for nothing as large as the floor)
        const auto top = miss == SIZE_MAX ? SIZE_MAX
            : (miss == 0 ? static_cast<std::size_t>(kFloorSide) * kFloorSide - 1 : miss - 1);
        ceiling = std::max(ceiling, top);
    }
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    {
        std::lock_guard lock(s.mu);
        s.found[key] = Found{card.cuda_index(), request.family, ceiling};
    }
    if (ceiling == SIZE_MAX)
        spdlog::info("[pixel-ceiling] cuda={} family={} whole card {} MiB: every size up to the limit fits ({:.0f} ms)",
            card.cuda_index(), family, placeable >> 20, elapsed);
    else
        spdlog::info("[pixel-ceiling] cuda={} family={} whole card {} MiB: the largest denoise is {} px ({:.0f} ms)",
            card.cuda_index(), family, placeable >> 20, ceiling, elapsed);
}

void work_out() {
    auto& s = state();
    for (;;) {
        PixelCeilingRequest request;
        std::string key;
        {
            std::lock_guard lock(s.mu);
            if (s.stopping || s.waiting.empty()) {
                s.running = false;
                return;
            }
            request = std::move(s.waiting.front().first);
            key = std::move(s.waiting.front().second);
            s.waiting.pop_front();
        }
        bool failed = false;
        try {
            torch::NoGradGuard no_grad;
            const auto architecture = request.architecture();
            if (!Gpus::initialised()) throw std::runtime_error("no cards");
            for (auto* card : Gpus::instance().all()) {
                {
                    std::lock_guard lock(s.mu);
                    if (s.stopping) break;
                }
                if (!card) continue;
                try {
                    work_out_card(s, request, architecture, *card);
                } catch (const std::exception& error) {
                    failed = true;
                    spdlog::warn("[pixel-ceiling] cuda={} family={}: could not be worked out: {}",
                        card->cuda_index(), family_to_string(request.family), error.what());
                }
            }
        } catch (const std::exception& error) {
            failed = true;
            spdlog::warn("[pixel-ceiling] family={}: could not be worked out: {}",
                family_to_string(request.family), error.what());
        }
        if (failed) {
            // (taken up again by a later plan build, a bounded number of times;
            // the cards that were worked out are kept)
            std::lock_guard lock(s.mu);
            if (const auto asked = s.asked.find(key); asked != s.asked.end())
                if (++asked->second.failures < kAttempts) asked->second.taken = false;
        }
    }
}
}  // namespace

bool pixel_ceiling_wanted(ModelFamily family, const std::string& weights, std::size_t text_weight) {
    auto& s = state();
    std::lock_guard lock(s.mu);
    if (s.stopping) return false;
    const auto asked = s.asked.find(asked_key(family, weights));
    if (asked == s.asked.end()) return true;
    if (asked->second.taken) return text_weight < asked->second.text_weight;
    return asked->second.failures < kAttempts;
}

void request_pixel_ceiling(PixelCeilingRequest request) {
    if (!request.smallest_plan || !request.architecture) return;
    auto& s = state();
    const auto key = asked_key(request.family, request.weights);
    std::lock_guard lock(s.mu);
    if (s.stopping) return;
    auto& asked = s.asked[key];
    if (asked.taken && request.text_weight >= asked.text_weight) return;
    if (!asked.taken && asked.failures >= kAttempts) return;
    asked.taken = true;
    asked.text_weight = request.text_weight;
    s.waiting.emplace_back(std::move(request), key);
    if (s.running) return;
    // (the thread before this one has set `running` false as its last act
    // under this lock, and takes no lock after it)
    if (s.worker.joinable()) s.worker.join();
    s.running = true;
    try {
        s.worker = std::thread([] { work_out(); });
    } catch (const std::exception& error) {
        s.running = false;
        s.waiting.pop_back();
        asked.taken = false;
        ++asked.failures;
        spdlog::warn("[pixel-ceiling] background thread could not start: {}", error.what());
    }
}

std::size_t exact_pixel_ceiling(int cuda_index, ModelFamily family) {
    auto& s = state();
    std::lock_guard lock(s.mu);
    // The most among the architectures and prompts worked out on the card.
    std::size_t most = 0;
    for (const auto& [key, found] : s.found) {
        (void)key;
        if (found.cuda != cuda_index || found.family != family) continue;
        most = std::max(most, found.ceiling);
    }
    return most;
}

void stop_pixel_ceilings() {
    auto& s = state();
    std::thread worker;
    {
        std::lock_guard lock(s.mu);
        s.stopping = true;
        s.waiting.clear();
        worker = std::move(s.worker);
    }
    if (worker.joinable()) worker.join();
}

}  // namespace foxburrow
