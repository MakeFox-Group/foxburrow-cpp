// gemma4_engine_bench — the engine's decode with N conversations at once, the
// shape of the owner's workload (3-4 conversations at 32-64K): each a
// distinct slice of real text of the given length, greedy, no reference
// forward. The prompts are read (and cached) first; the timed part, and the
// part a profiler captures (nsys --capture-range=cudaProfilerApi), is the
// decode that follows with every conversation decoding together. With 0
// decode tokens the prompt reads are the part captured, each timed (with
// its first sampled token and the 1 ms polling; the first read also carries
// the process's warm-up: the later ones are the steady rate).
//
//   gemma4_engine_bench [--no-speculate] [--kv bf16|fp8_e4m3|fp8_e5m2] <model dir> <cuda index> <conversations>
//                       <prompt tokens> <decode tokens> <text file>...

#include "foxburrow/card_lock.hpp"
#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_engine.hpp"
#include "foxburrow/gemma4_model.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace foxburrow::gemma4;
using Clock = std::chrono::steady_clock;

namespace {

constexpr std::int64_t kWarmTokens = 8;   // decode steps before timing starts

// What a conversation's events said: its first token's time and the prompt
// tokens its admission found cached, and when it finished.
struct Seen {
    bool started = false;
    Clock::time_point first{}, finished{};
    std::int64_t cached = 0;
};

// Every stream's tokens so far; false when a stream failed.
bool drain(std::vector<std::shared_ptr<GenerationStream>>& streams, std::vector<std::int64_t>& got,
           std::vector<bool>& done, std::vector<Seen>* seen = nullptr) {
    for (std::size_t i = 0; i < streams.size(); ++i) {
        while (!done[i]) {
            auto e = streams[i]->next(Clock::now());
            if (!e) break;
            if (e->kind == GenerationEvent::Kind::Failed) {
                std::fprintf(stderr, "conversation %zu failed: %s\n", i, e->error.c_str());
                return false;
            }
            if (seen && !(*seen)[i].started && !e->ids.empty()) {
                (*seen)[i].started = true;
                (*seen)[i].first = e->made;
                (*seen)[i].cached = e->cached_tokens;
            }
            got[i] += static_cast<std::int64_t>(e->ids.size());
            if (e->kind == GenerationEvent::Kind::Finished) {
                done[i] = true;
                if (seen) (*seen)[i].finished = Clock::now();
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    // (a line at a time: a log of both streams keeps their order, a refusal after the lines before it)
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // (--no-speculate, anywhere: no drafts, the decode a step a token, as a
    // chat reply mostly is; raw text continued repeats itself and drafts far)
    // (--kv <dtype>, anywhere: the KV pool's element as [llm] kv_dtype
    // names it, bf16 by default)
    bool speculate = true;
    std::string kv = "bf16";
    const auto drop = [&](int i, int count) {
        for (int j = i; j + count < argc; ++j) argv[j] = argv[j + count];
        argc -= count;
        argv[argc] = nullptr;
    };
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--no-speculate") {
            speculate = false;
            drop(i--, 1);
        } else if (std::string(argv[i]) == "--kv") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--kv needs a value: bf16, fp8_e4m3 or fp8_e5m2\n");
                return 2;
            }
            kv = argv[i + 1];
            drop(i--, 2);
        }
    if (argc < 7) {
        std::fprintf(stderr, "usage: gemma4_engine_bench [--no-speculate] [--kv bf16|fp8_e4m3|fp8_e5m2] <model dir> "
                             "<cuda index> <conversations> <prompt tokens> <decode tokens> <text file>...\n");
        return 2;
    }
    torch::ScalarType kv_dtype;
    try {
        kv_dtype = kv_dtype_named(kv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "--kv: %s\n", e.what());
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::stoi(argv[2])));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
    const int n = std::stoi(argv[3]);
    const std::int64_t prompt_tokens = std::stoll(argv[4]), decode = std::stoll(argv[5]);
    if (n < 1 || prompt_tokens < 2 || decode < 0) {
        std::fprintf(stderr, "conversations and prompt tokens (2 or more) must be positive, decode tokens not negative\n");
        return 2;
    }
    c10::cuda::CUDAGuard guard(device);

    std::string text;
    for (int i = 6; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        text.append(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    const auto tokenizer = foxburrow::Gemma4Tokenizer::load(dir / "tokenizer.json");
    std::vector<std::int32_t> ids;
    tokenizer.encode_plain(text, ids);
    if (static_cast<std::int64_t>(ids.size()) < n * prompt_tokens) {
        std::fprintf(stderr, "the text is %zu tokens, %lld needed\n", ids.size(), static_cast<long long>(n * prompt_tokens));
        return 2;
    }
    std::vector<std::vector<std::int32_t>> prompts;
    for (int i = 0; i < n; ++i) {
        std::vector<std::int32_t> p{2};   // <bos>
        p.insert(p.end(), ids.begin() + i * prompt_tokens, ids.begin() + (i + 1) * prompt_tokens - 1);
        prompts.push_back(std::move(p));
    }

    const auto weights = load_gemma4_weights_direct(dir, device);
    // The pool as the daemon sizes it (llm_service.cpp): what the card has
    // left less the steps' working set, measured by a probe engine. (A fixed
    // 3 GiB margin gave 6,388 pages to the daemon's 10,102: 24 conversations
    // of 1,000 tokens were refused here and ran there.)
    const auto card_free = [] {
        std::size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) throw std::runtime_error("cudaMemGetInfo failed");
        return free;
    };
    c10::cuda::CUDACachingAllocator::emptyCache();
    const std::int64_t page_bytes = kv_page_bytes(kv_dtype);
    EngineConfig config;
    config.slots = std::max(32, n);
    config.context = 65536;
    config.step_tokens = 2048;
    config.kv_dtype = kv_dtype;
    config.speculate = speculate;
    // (no CPU tier, unlike the daemon: it needs the burrow's host memory
    // domain, which this process has not; it uses no card memory either)
    std::size_t working = 0;
    {
        auto probe = config;
        probe.pages = KvManager::chunk_reserve(config.step_tokens) + 1;
        probe.measure = true;
        const auto before = card_free();
        const Engine probe_engine(weights, tokenizer, probe);
        if (!probe_engine.measure_failure().empty()) {
            std::fprintf(stderr, "the engine's largest steps did not run: %s\n", probe_engine.measure_failure().c_str());
            return 2;
        }
        const auto pool = static_cast<std::size_t>((probe.pages + 1) * page_bytes);
        const auto after = card_free();
        working = before > after + pool ? before - after - pool : 0;
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto free = card_free();
    if (free <= working + static_cast<std::size_t>(page_bytes) * (KvManager::chunk_reserve(config.step_tokens) + 1)) {
        std::fprintf(stderr, "not enough memory left for a KV pool (the steps' working set takes %zu MiB of the %zu MiB the "
                     "weights left)\n", working >> 20, free >> 20);
        return 2;
    }
    config.pages = static_cast<std::int64_t>((free - working) / static_cast<std::size_t>(page_bytes)) - 1;
    Engine engine(weights, tokenizer, config);

    // The request's stream; null when refused (said here).
    auto submit = [&](const std::vector<std::int32_t>& p, std::int64_t max_tokens) {
        GenerationRequest r;
        r.prompt = p;
        r.sampling.temperature = 0.0;
        r.sampling.max_tokens = max_tokens;
        auto s = engine.submit(std::move(r));
        if (s.refusal != Refusal::None) {
            // (the pool as the refusal found it)
            const auto kv = engine.kv_stats();
            std::fprintf(stderr,
                         "refused: %s (pool %lld pages: %lld free, %lld cache-only, %lld held; %lld promised to the "
                         "running, %lld the chunks' reserve; %lld of %lld slots live)\n",
                         to_string(s.refusal), static_cast<long long>(kv.pages), static_cast<long long>(kv.free),
                         static_cast<long long>(kv.evictable), static_cast<long long>(kv.held),
                         static_cast<long long>(kv.outstanding), static_cast<long long>(kv.reserve),
                         static_cast<long long>(kv.live), static_cast<long long>(kv.slots));
            return std::shared_ptr<GenerationStream>();
        }
        return s.stream;
    };

    // Read every prompt once, one after another, so the timed run starts cached.
    // (The capture, once started, ends on every way out.)
    struct Capture {
        bool on = false;
        void start() {
            cudaProfilerStart();
            on = true;
        }
        void stop() {
            if (on) cudaProfilerStop();
            on = false;
        }
        ~Capture() { stop(); }
    } capture;
    if (decode == 0) capture.start();
    const auto read0 = Clock::now();
    for (const auto& p : prompts) {
        const auto t0 = Clock::now();
        auto stream = submit(p, 1);
        if (!stream) return 1;
        std::vector<std::shared_ptr<GenerationStream>> one{stream};
        std::vector<std::int64_t> got(1, 0);
        std::vector<bool> done(1, false);
        while (!done[0]) {
            if (!drain(one, got, done)) return 1;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (decode == 0) {
            const double s = std::chrono::duration<double>(Clock::now() - t0).count();
            std::printf("prompt of %zu tokens read (and a token sampled) in %.2f s: %.0f tok/s\n", p.size(), s,
                        static_cast<double>(p.size()) / s);
        }
    }
    std::printf("%d prompts of %lld tokens read in %.1f s\n", n, static_cast<long long>(prompt_tokens),
                std::chrono::duration<double>(Clock::now() - read0).count());
    if (decode == 0) return 0;   // (the capture ends with `capture`)
    {
        // (what the timed run starts from: the prompts' pages cached, warm the windows they resume at)
        const auto kv = engine.kv_stats();
        std::printf("pool %lld pages: %lld free, %lld cached (%lld warm, %lld tepid), %lld held\n",
                    static_cast<long long>(kv.pages), static_cast<long long>(kv.free),
                    static_cast<long long>(kv.evictable), static_cast<long long>(kv.warm),
                    static_cast<long long>(kv.tepid), static_cast<long long>(kv.held));
    }

    // All together: wait for every conversation to be decoding, then time
    // until the first one finishes (after that, fewer than n decode a step).
    // Every live conversation gets one token a step, so the first to finish
    // counts the timed steps.
    std::vector<std::shared_ptr<GenerationStream>> streams;
    const auto stop_all = [&] {
        for (auto& s : streams) s->cancel();
    };
    for (const auto& p : prompts) {
        auto s = submit(p, kWarmTokens + decode);
        if (!s) {
            stop_all();
            return 1;
        }
        streams.push_back(std::move(s));
    }
    const auto submitted = Clock::now();
    std::vector<std::int64_t> got(static_cast<std::size_t>(n), 0), at_start;
    std::vector<bool> done(static_cast<std::size_t>(n), false);
    std::vector<Seen> seen(static_cast<std::size_t>(n));
    // Each conversation's prompt tokens cached at its admission, when the
    // engine made its first token, and when its end was read here (up to the
    // polling's millisecond and the other streams' draining later), from the
    // submissions; printed on every way out of the timed run.
    const auto report = [&] {
        const auto since = [&](Clock::time_point t) { return std::chrono::duration<double>(t - submitted).count(); };
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (!seen[i].started) {
                std::printf("conversation %zu: no token yet\n", i);
                continue;
            }
            std::printf("conversation %zu: %lld of %lld prompt tokens cached, first token at %.2f s", i,
                        static_cast<long long>(seen[i].cached), static_cast<long long>(prompts[i].size()),
                        since(seen[i].first));
            if (done[i]) std::printf(", its end read at %.2f s", since(seen[i].finished));
            std::printf("\n");
        }
    };
    const auto fail = [&](const std::string& why) {
        stop_all();
        report();
        if (!why.empty()) std::fprintf(stderr, "%s\n", why.c_str());
        return 1;
    };
    const std::string finished_early = "a conversation finished before every one was decoding: no timed decode";
    while (*std::min_element(got.begin(), got.end()) < kWarmTokens) {
        if (!drain(streams, got, done, &seen)) return fail("");   // (drain said why)
        for (int i = 0; i < n; ++i) {
            if (done[static_cast<std::size_t>(i)] && got[static_cast<std::size_t>(i)] < kWarmTokens + decode)
                return fail("conversation " + std::to_string(i) + " stopped after "
                            + std::to_string(got[static_cast<std::size_t>(i)]) + " tokens (an end token): no timed decode");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    at_start = got;
    // (one that finished before the last began decoding -- the others still
    // reading their prompts -- leaves no steps with all of them decoding)
    if (std::find(done.begin(), done.end(), true) != done.end()) return fail(finished_early);
    capture.start();
    const auto t0 = Clock::now();
    while (std::find(done.begin(), done.end(), true) == done.end()) {
        if (!drain(streams, got, done, &seen)) return fail("");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    capture.stop();
    const auto first = static_cast<std::size_t>(std::find(done.begin(), done.end(), true) - done.begin());
    const std::int64_t tokens = n * (got[first] - at_start[first]);
    // (all its tokens in before the timing began, its end in an event of its own read after: the same case)
    if (tokens <= 0) return fail(finished_early);
    stop_all();
    report();
    std::printf("%d conversations at %lld tokens: %lld tokens in %.2f s: %.1f tok/s each, %.1f in total, %.2f ms a step\n",
                n, static_cast<long long>(prompt_tokens), static_cast<long long>(tokens), seconds,
                static_cast<double>(tokens) / n / seconds, static_cast<double>(tokens) / seconds,
                1000.0 * seconds * n / static_cast<double>(tokens));
    return 0;
}
