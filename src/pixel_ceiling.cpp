#include "foxburrow/plan_cache.hpp"
#include "foxburrow/pixel_ceiling.hpp"
#include "foxburrow/cuda_thread.hpp"

#include "foxburrow/gpu.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/scheduler.hpp"   // gpu_op_allowed

#include <c10/cuda/CUDAFunctions.h>
#include <spdlog/spdlog.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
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
// How often one card's plans may throw for one asking before the card is
// left out of it.
constexpr int kAttempts = 3;
// An asking that left a card out for a passing reason (offline, being
// rebuilt) is taken up again by a later plan build, this long after at the
// soonest: a card away for good is not asked about at every plan build.
constexpr auto kAskAgain = std::chrono::seconds(30);

struct Asked {
    bool taken = false;              // waiting, running or done
    std::size_t text_weight = 0;     // the lightest taken up so far
    // (set when a card was left out for a passing reason: the asking is
    // taken up again from then on, at the same text weight)
    bool incomplete = false;
    std::chrono::steady_clock::time_point again{};
};

// One card's figure for one architecture and text weight.
//
// Worked out against the WHOLE card (its sealed budget), not what it places at
// the moment: a tagging card places less while its tagger sits and more while
// that is withheld, several times a minute, and a figure keyed on the moment
// was unknown again at every change (the advertisement fell back to the old
// formula each time). With less room than the whole card nothing more fits, so
// the whole card's figure bounds the card at all times; what the tagger takes
// is the exact plan's to judge at placement. The budget it was worked out for
// is kept: a card whose budget has grown since is not bounded by it.
struct Found {
    int cuda = -1;
    ModelFamily family = ModelFamily::Unknown;
    bool hires = false;
    std::size_t whole = 0;
    std::size_t ceiling = 0;         // SIZE_MAX: everything up to the limit fits
};

struct State {
    std::mutex mu;
    std::condition_variable wake;
    std::unordered_map<std::string, Asked> asked;
    std::deque<std::pair<PixelCeilingRequest, std::string>> waiting;   // with its asked key
    bool started = false;
    bool stopping = false;
    std::unordered_map<std::string, Found> found;      // card, family, architecture, text weight
    std::unordered_map<std::string, int> card_throws;  // the same key -> throws in a row
    // One thread of its own for the life of the process, not an OwnedTasks
    // worker: those carry over the execution and committed-plan scopes of
    // whichever thread started them, and a plan replay under another stage's
    // committed plan is not this one.
    std::thread worker;
    ~State() {
        // (stop_pixel_ceilings has joined it on every ordinary way out)
        {
            std::lock_guard lock(mu);
            stopping = true;
        }
        wake.notify_all();
        if (worker.joinable()) worker.join();
    }
};
State& state() {
    static State s;
    return s;
}

// "sdxl" / "sdxl_hires": the family and which of its denoises.
std::string kind_of(ModelFamily family, bool hires) {
    return std::string(family_to_string(family)) + (hires ? "_hires" : "");
}

std::string asked_key(ModelFamily family, bool hires, const std::string& weights) {
    return kind_of(family, hires) + ":" + weights;
}

// The first size of this shape (aw:ah) that does not fit, in pixels; SIZE_MAX
// when every size up to the limit fits; 0 when not even the floor does.
std::size_t first_size_that_misses(const PixelCeilingRequest& request, const Gpu& card, int aw, int ah,
                                   std::size_t whole, int max_edge) {
    const int step = std::max(1, request.step);
    const auto pixels = [&](int k) {
        return static_cast<std::size_t>(aw) * k * step * static_cast<std::size_t>(ah) * k * step;
    };
    const auto fits = [&](int k) {
        const auto smallest = request.smallest_plan(card, aw * k * step, ah * k * step);
        spdlog::debug("[pixel-ceiling] cuda={} {} {}x{}: smallest complete plan {} MiB of {} MiB",
            card.cuda_index(), kind_of(request.family, request.hires), aw * k * step, ah * k * step,
            smallest >> 20, whole >> 20);
        // (no complete plan at all is not a size that misses: the family's
        // plans cannot be made here at the moment)
        if (smallest == 0) throw std::runtime_error("no complete plan");
        return smallest <= whole;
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

enum class Outcome { Done, NotThisCard, LeftOut };

// One card for one asking. Throws what the plans throw.
Outcome work_out_card(State& s, const PixelCeilingRequest& request, const std::string& architecture, Gpu& card) {
    // A card that never runs the family is not planned for it: its plans
    // would be cuDNN and attention state the card has no other use for, and
    // its figure would bound nothing (the dispatcher advertises it nothing).
    const bool runs_family = std::ranges::any_of(card.lane_indices(), [&](int lane) {
        return gpu_op_allowed(lane, request.op);
    });
    if (!runs_family) return Outcome::NotThisCard;
    // Away, being rebuilt, or without a sealed budget yet: asked about again.
    const auto whole = card.whole_vram();
    if (card.power_status() != Gpu::Power::Online || card.defragging() || whole <= 1) return Outcome::LeftOut;
    const auto family = kind_of(request.family, request.hires);
    const auto key = card.uuid() + ":" + family + ":" + architecture + ":" + std::to_string(request.text_weight);
    {
        std::lock_guard lock(s.mu);
        if (const auto known = s.found.find(key); known != s.found.end() && known->second.whole >= whole)
            return Outcome::Done;
        if (const auto throws = s.card_throws.find(key); throws != s.card_throws.end() && throws->second >= kAttempts)
            return Outcome::NotThisCard;
    }
    // This thread has no CUDA context of its own until it is given one, and
    // the first library call that asks which device is current says so in
    // the driver's error log ("No CUDA context is current to the calling
    // thread") -- c10::cuda::set_device among them, which asks first. The
    // card whose plans are about to be built is attached, then made current.
    // (a thread the driver cannot answer for plans nothing here: the card is
    // left out of this asking, which is taken up again later)
    if (!attach_cuda_thread(card.cuda_index())) return Outcome::LeftOut;
    c10::cuda::set_device(static_cast<c10::DeviceIndex>(card.cuda_index()));
    // (kernels this planning loads are no running stage's first run, for as
    // long as it plans)
    const Gpu::ForeignActivity foreign(card);
    const auto begin = std::chrono::steady_clock::now();
    const int max_edge = card.max_output_edge() > 0 ? card.max_output_edge() : 4096;
    // Square, tall and wide: the most pixels any of them fits is the ceiling.
    std::size_t ceiling = 0;
    try {
        for (const auto& [aw, ah] : {std::pair{1, 1}, std::pair{1, 2}, std::pair{2, 1}}) {
            const auto miss = first_size_that_misses(request, card, aw, ah, whole, max_edge);
            // (not even the floor: advertised for nothing as large as the floor)
            const auto top = miss == SIZE_MAX ? SIZE_MAX
                : (miss == 0 ? static_cast<std::size_t>(kFloorSide) * kFloorSide - 1 : miss - 1);
            ceiling = std::max(ceiling, top);
        }
    } catch (...) {
        std::lock_guard lock(s.mu);
        ++s.card_throws[key];
        throw;
    }
    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    {
        std::lock_guard lock(s.mu);
        s.found[key] = Found{card.cuda_index(), request.family, request.hires, whole, ceiling};
        s.card_throws.erase(key);
    }
    if (ceiling == SIZE_MAX)
        spdlog::info("[pixel-ceiling] cuda={} {} whole card {} MiB: every size up to the limit fits ({:.0f} ms)",
            card.cuda_index(), family, whole >> 20, elapsed);
    else
        spdlog::info("[pixel-ceiling] cuda={} {} whole card {} MiB: the largest denoise is {} px ({:.0f} ms)",
            card.cuda_index(), family, whole >> 20, ceiling, elapsed);
    return Outcome::Done;
}

void work_out() {
    auto& s = state();
    for (;;) {
        PixelCeilingRequest request;
        std::string key;
        {
            std::unique_lock lock(s.mu);
            s.wake.wait(lock, [&] { return s.stopping || !s.waiting.empty(); });
            if (s.stopping) return;
            request = std::move(s.waiting.front().first);
            key = std::move(s.waiting.front().second);
            s.waiting.pop_front();
        }
        // A card left out for a passing reason, or whose plans threw (fewer
        // times than it is allowed), has the asking taken up again later.
        bool again = false;
        try {
            torch::NoGradGuard no_grad;
            const auto architecture = request.architecture();
            if (!Gpus::initialised()) throw std::runtime_error("no cards");
            for (auto* card : Gpus::instance().all()) {
                {
                    std::lock_guard lock(s.mu);
                    if (s.stopping) return;
                }
                if (!card) continue;
                try {
                    if (work_out_card(s, request, architecture, *card) == Outcome::LeftOut) again = true;
                } catch (const std::exception& error) {
                    again = true;
                    spdlog::warn("[pixel-ceiling] cuda={} {}: could not be worked out: {}",
                        card->cuda_index(), kind_of(request.family, request.hires), error.what());
                }
            }
        } catch (const std::exception& error) {
            again = true;
            spdlog::warn("[pixel-ceiling] {}: could not be worked out: {}",
                kind_of(request.family, request.hires), error.what());
        }
        if (again) {
            std::lock_guard lock(s.mu);
            if (const auto asked = s.asked.find(key); asked != s.asked.end()) {
                asked->second.taken = false;
                asked->second.incomplete = true;
                asked->second.again = std::chrono::steady_clock::now() + kAskAgain;
            }
        }
    }
}

// Whether an asking of this weight is taken up, as things stand (lock held).
bool wanted_locked(const State& s, const std::string& key, std::size_t text_weight) {
    if (s.stopping) return false;
    const auto asked = s.asked.find(key);
    if (asked == s.asked.end()) return true;
    if (asked->second.taken) return text_weight < asked->second.text_weight;
    if (!asked->second.incomplete) return true;
    // (taken up again for the cards it left out: by a prompt no heavier than
    // the one it was worked out for, so the cards it did work out stand)
    return text_weight <= asked->second.text_weight
        && std::chrono::steady_clock::now() >= asked->second.again;
}
}  // namespace

bool pixel_ceiling_wanted(ModelFamily family, bool hires, const std::string& weights, std::size_t text_weight) {
    auto& s = state();
    std::lock_guard lock(s.mu);
    return wanted_locked(s, asked_key(family, hires, weights), text_weight);
}

void request_pixel_ceiling(PixelCeilingRequest request) {
    if (!request.smallest_plan || !request.architecture || request.op.empty()) return;
    // (a coverage probe plans for the plan cache alone: the card's ceiling is asked by a job's own build)
    if (plan::PlanProbeScope::current()) return;
    auto& s = state();
    const auto key = asked_key(request.family, request.hires, request.weights);
    {
        std::lock_guard lock(s.mu);
        if (!wanted_locked(s, key, request.text_weight)) return;
        if (!s.started) {
            try {
                s.worker = std::thread([] { work_out(); });
            } catch (const std::exception& error) {
                spdlog::warn("[pixel-ceiling] background thread could not start: {}", error.what());
                return;
            }
            s.started = true;
        }
        auto& asked = s.asked[key];
        asked.taken = true;
        asked.incomplete = false;
        asked.text_weight = request.text_weight;
        s.waiting.emplace_back(std::move(request), key);
    }
    s.wake.notify_one();
}

std::size_t exact_pixel_ceiling(int cuda_index, ModelFamily family, bool hires, std::size_t whole) {
    auto& s = state();
    std::lock_guard lock(s.mu);
    // The most among the architectures and prompts worked out on the card
    // with at least the budget it has now.
    const auto most_of = [&](bool which) {
        std::size_t most = 0;
        for (const auto& [key, found] : s.found) {
            (void)key;
            if (found.cuda != cuda_index || found.family != family || found.hires != which
                || found.whole < whole) continue;
            most = std::max(most, found.ceiling);
        }
        return most;
    };
    const auto own = most_of(hires);
    // (a hires pass not worked out yet is bounded by the first pass's figure:
    // it never fits where a first pass of that size does not)
    return own == 0 && hires ? most_of(false) : own;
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
    s.wake.notify_all();
    if (worker.joinable()) worker.join();
}

}  // namespace foxburrow
