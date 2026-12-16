// The plan-system design's Q-F: how long does one template evaluation take?
//
// Reads event dumps written by `prove.py dump` (one file per trace: int64 pairs, kind 0 = allocation of
// <requested bytes>, kind 1 = free of allocation <number>, in trace order) and times what a template
// evaluation does per job, on the WHOLE event list (no loop collapsed: the worst case):
//   1. every allocation's size from its formula: align512(K x ceil(H/a) x ceil(W/b)), the common shape of
//      the measured formulas (Q-B), from bound symbols;
//   2. the engine's Meta allocator replayed on those sizes (lora.cpp: best-fit graph-pool slots), giving
//      peak and pool -- with the engine's own linear scan, and with an ordered multiset.
// Build: g++ -O2 -std=c++20 evalbench.cpp -o evalbench
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <vector>

struct Event { std::int64_t kind, value; };
struct Formula { std::int64_t k, a, b; };   // bytes = align512(k * ceil(h/a) * ceil(w/b))

static std::int64_t ceil_div(std::int64_t x, std::int64_t d) { return (x + d - 1) / d; }

template <bool Linear>
static std::pair<std::int64_t, std::int64_t> evaluate(const std::vector<Event>& events,
                                                      const std::vector<Formula>& formulas,
                                                      std::int64_t h, std::int64_t w,
                                                      std::vector<std::int64_t>& held) {
    std::int64_t live = 0, peak = 0, pool = 0;
    std::vector<std::int64_t> slots_linear;
    std::multiset<std::int64_t> slots_ordered;
    held.assign(formulas.size() + 2, 0);
    std::size_t made = 0;
    for (const auto& e : events) {
        if (e.kind == 0) {
            const auto& f = formulas[made];
            std::int64_t bytes = f.k * ceil_div(h, f.a) * ceil_div(w, f.b);
            bytes = (bytes + 511) / 512 * 512;
            if constexpr (Linear) {
                std::size_t best = slots_linear.size();
                for (std::size_t i = 0; i < slots_linear.size(); ++i)
                    if (slots_linear[i] >= bytes && (best == slots_linear.size() || slots_linear[i] < slots_linear[best])) best = i;
                if (best == slots_linear.size()) pool += bytes;
                else { bytes = slots_linear[best]; slots_linear[best] = slots_linear.back(); slots_linear.pop_back(); }
            } else {
                auto it = slots_ordered.lower_bound(bytes);
                if (it == slots_ordered.end()) pool += bytes;
                else { bytes = *it; slots_ordered.erase(it); }
            }
            ++made;
            held[made] = bytes;           // (numbered from 1, as the Meta allocator does)
            live += bytes;
            if (live > peak) peak = live;
        } else if (e.value > 0 && static_cast<std::size_t>(e.value) <= made) {
            const auto bytes = held[e.value];
            held[e.value] = 0;
            live -= bytes;
            if (bytes) { if constexpr (Linear) slots_linear.push_back(bytes); else slots_ordered.insert(bytes); }
        }
    }
    return {peak, pool};
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        std::vector<Event> events;
        Event e;
        while (in.read(reinterpret_cast<char*>(&e), sizeof e)) events.push_back(e);
        std::vector<Formula> formulas;
        for (const auto& ev : events)
            if (ev.kind == 0) formulas.push_back({ev.value > 4096 ? ev.value / 4096 : 1, 8, 8});
        std::vector<std::int64_t> held;
        std::int64_t sink = 0;
        auto time = [&](auto fn) {
            const int reps = 20;
            std::vector<double> ms;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                auto [peak, pool] = fn(512 + r);
                sink += peak + pool;
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            return std::pair{ms[reps / 2], ms[reps - 1]};
        };
        const auto lin = time([&](std::int64_t s) { return evaluate<true>(events, formulas, s, s, held); });
        const auto ord = time([&](std::int64_t s) { return evaluate<false>(events, formulas, s, s, held); });
        std::printf("%s | events %zu allocations %zu | linear scan median %.3f ms max %.3f | ordered set median %.3f ms max %.3f\n",
                    argv[i], events.size(), formulas.size(), lin.first, lin.second, ord.first, ord.second);
    }
    return 0;
}
