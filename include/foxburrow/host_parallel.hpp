#pragma once

// A few plain threads over one host buffer, for the preparation work that runs
// beside the GPU (the LoRA bake's bounce copies, the fp8 promote). Preparation
// threads hold ATen to one thread (CpuPreparationThreadScope), so a pass over a
// multi-GiB weight bag is one core's memory bandwidth unless it is split. The
// workers are a small fixed count, started for one pass and joined before it
// returns; they must only do arithmetic on memory allocated before they start,
// since the funded tensor allocator is thread-local.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

namespace foxburrow {

inline constexpr std::size_t kHostParallelMaxWorkers = 8;

// fn(worker, begin, end) over [0, count) in `workers` contiguous shares, the
// calling thread taking share 0. Below `min_split` elements the caller does it
// all. A thread that cannot be started is not an error: the caller runs that
// share itself, and every started thread is joined before this returns, so a
// failed start can neither abort the process nor leave a worker running. fn
// must not throw.
template <class F>
void host_parallel_for(std::size_t count, std::size_t workers, std::size_t min_split, F&& fn) {
    workers = std::clamp<std::size_t>(workers, 1, kHostParallelMaxWorkers);
    if (count < min_split) workers = 1;
    const auto chunk = (count + workers - 1) / workers;
    std::array<std::thread, kHostParallelMaxWorkers - 1> helpers;
    for (std::size_t w = 1; w < workers; ++w) {
        const auto begin = std::min(count, w * chunk), end = std::min(count, (w + 1) * chunk);
        try {
            helpers[w - 1] = std::thread([&fn, w, begin, end] { fn(w, begin, end); });
        } catch (...) {
            fn(w, begin, end);   // no thread to be had: this one does that share
        }
    }
    fn(std::size_t{0}, std::size_t{0}, std::min(count, chunk));
    for (auto& helper : helpers)
        if (helper.joinable()) helper.join();
}

// One copy split across a few threads: a single core moves ~3-4 GB/s on
// maltose, less while it also takes the destination's first-touch faults.
inline void parallel_memcpy(void* dst, const void* src, std::size_t bytes, std::size_t workers = 3) {
    constexpr std::size_t kMinSplit = std::size_t{8} << 20;
    if (!bytes) return;   // an empty tensor's pointers may be null
    host_parallel_for(bytes, workers, kMinSplit, [&](std::size_t, std::size_t begin, std::size_t end) {
        std::memcpy(static_cast<std::uint8_t*>(dst) + begin, static_cast<const std::uint8_t*>(src) + begin,
                    end - begin);
    });
}

}  // namespace foxburrow
