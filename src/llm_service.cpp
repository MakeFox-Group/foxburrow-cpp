#include "foxburrow/failure.hpp"
#include "foxburrow/failure_throw.hpp"
#include "foxburrow/llm_service.hpp"

#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_vision.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <future>
#include <string>

namespace foxburrow {

namespace {
std::unique_ptr<LlmService> g_service;
}

void LlmService::start(Settings settings) {
    if (g_service) throw std::logic_error("llm: started twice");
    g_service.reset(new LlmService(std::move(settings)));
    g_service->loader_ = std::thread([] { g_service->load(); });
}

LlmService* LlmService::instance() { return g_service.get(); }

nlohmann::json LlmService::status_json() {
    auto out = nlohmann::json::array();
    auto* service = instance();
    if (!service) return out;
    const auto state = service->state();
    nlohmann::json e;
    e["gpu"] = service->settings_.cuda_index;
    e["model"] = service->settings_.name;
    e["state"] = state == State::Ready ? "ready" : state == State::Loading ? "loading" : "failed";
    e["context"] = service->settings_.context;
    if (state == State::Ready) {
        auto& engine = service->engine();
        const auto kv = engine.kv_stats();
        e["slots"] = kv.slots;
        e["free_slots"] = kv.slots - kv.live;
        e["waiting"] = engine.waiting();
        // Pages a new conversation could take now, at most: free or holding
        // only cache, less what admitted conversations may still grow into
        // and the prompt chunks' reserve (an upper bound: admission also
        // keeps the cache pages its prefix match pins; the card's admission
        // is the authority).
        e["kv_pages"] = kv.pages;
        e["free_pages"] = std::max<std::int64_t>(0, kv.free + kv.evictable - kv.outstanding - kv.reserve);
        e["host_pages"] = kv.host_pages;
        // The vision encoder whose image_embeds this card accepts (§6.2), so a
        // client holding encodings sends only matching ones ("" without vision).
        e["encoder"] = service->encoder_identity();
        // A conversation of T tokens holds ceil(T / 64) global pages and, per
        // sliding group, the pages of its last window (ceil(min(T, 1024) / 16) + 1).
        e["layout"] = {{"global_page_tokens", gemma4::kGlobalPageTokens},
                       {"sliding_page_tokens", gemma4::kSlidingPageTokens},
                       {"sliding_groups", gemma4::kGroups - 1},
                       {"window", service->weights_->config.window}};
    }
    out.push_back(std::move(e));
    return out;
}

void LlmService::stop() {
    if (!g_service) return;
    if (g_service->loader_.joinable()) g_service->loader_.join();
    // (no longer Ready before the engine goes: status_json reads it only
    // then; the server's threads are stopped before this, which is what
    // keeps a status frame from racing the reset itself)
    g_service->state_.store(State::Failed, std::memory_order_release);
    g_service->engine_.reset();
    g_service->weights_.reset();
    g_service->grammar_.reset();
    g_service.reset();
}

void LlmService::load() {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(settings_.cuda_index));
        // cudaSetDevice must precede CUDAGuard on a fresh thread: the guard's
        // device query otherwise probes for a context this thread does not have.
        C10_CUDA_CHECK(cudaSetDevice(settings_.cuda_index));
        const c10::cuda::CUDAGuard guard(device);
        spdlog::info("llm: loading '{}' from {} onto cuda:{}", settings_.name, settings_.dir.string(), settings_.cuda_index);
        tokenizer_ = std::make_unique<Gemma4Tokenizer>(Gemma4Tokenizer::load(settings_.dir / "tokenizer.json"));
        // The grammar compiler's vocabulary is prepared on the host while the
        // weights are read onto the card.
        auto grammar = std::async(std::launch::async, [&] { return std::make_unique<gemma4::GrammarCompiler>(*tokenizer_); });
        // The encoder identity this card's projector accepts (§6.2), digested
        // from the checkpoint's own tower on the host meanwhile too.
        auto identity = std::async(std::launch::async, [&] { return gemma4::vision_encoder_identity_of_checkpoint(settings_.dir); });
        weights_ = std::make_unique<gemma4::Weights>(gemma4::load_gemma4_weights_direct(settings_.dir, device));
        c10::cuda::CUDACachingAllocator::emptyCache();
        grammar_ = grammar.get();
        encoder_identity_ = identity.get();
        spdlog::info("llm: '{}' accepts image encodings of encoder {}", settings_.name, encoder_identity_);

        // The KV pool is what the card has left once the weights are on it,
        // less the working set the engine's steps take beside it, measured:
        // a probe engine on the least pool captures the decode graphs and
        // runs the largest steps the engine takes (EngineConfig::measure),
        // and what the card gave it beyond its pool is that working set
        // (graphs, activations, dequantised matrices, the prompt keys formed
        // ahead, the sampled rows' logits, library workspaces), as the
        // allocator took it.
        const auto card_free = [] {
            std::size_t free = 0, total = 0;
            if (const auto status = cudaMemGetInfo(&free, &total); status != cudaSuccess)
                throw_cuda_error(status, "cudaMemGetInfo failed");
            return free;
        };
        gemma4::EngineConfig config;
        config.slots = settings_.slots;
        config.context = settings_.context;
        config.step_tokens = settings_.step_tokens;
        config.kv_dtype = gemma4::kv_dtype_named(settings_.kv_dtype);
        config.speculate = settings_.speculate;
        const std::int64_t page_bytes = gemma4::kv_page_bytes(config.kv_dtype);
        std::size_t working = 0;
        {
            auto probe = config;
            probe.pages = gemma4::KvManager::chunk_reserve(config.step_tokens) + 1;
            probe.measure = true;
            const auto before = card_free();
            const gemma4::Engine engine(*weights_, *tokenizer_, probe);
            if (!engine.measure_failure().empty())
                throw std::runtime_error("the engine's largest steps did not run: " + engine.measure_failure());
            const auto after = card_free();
            // (its pool and scratch page: the real pool's own share)
            const auto pool = static_cast<std::size_t>((probe.pages + 1) * page_bytes);
            working = before > after + pool ? before - after - pool : 0;
        }
        c10::cuda::CUDACachingAllocator::emptyCache();
        const auto free = card_free();
        if (free <= working + static_cast<std::size_t>(page_bytes) * (gemma4::KvManager::chunk_reserve(config.step_tokens) + 1))
            throw std::runtime_error("not enough memory left for a KV pool (the steps' working set takes " +
                                     std::to_string(working >> 20) + " MiB of the " + std::to_string(free >> 20) +
                                     " MiB the weights left)");
        config.pages = static_cast<std::int64_t>((free - working) / static_cast<std::size_t>(page_bytes)) - 1;
        spdlog::info("llm: the steps' working set measured at {} MiB beside the KV pool", working >> 20);
        config.host_tier = true;   // (the probe had none: it uses no card memory)
        engine_ = std::make_unique<gemma4::Engine>(*weights_, *tokenizer_, config);
        spdlog::info("llm: '{}' ready on cuda:{} in {:.0f} s: weights {:.2f} GiB, KV pool {} pages ({:.2f} GiB, {}), "
                     "{} slots, context {}", settings_.name, settings_.cuda_index,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     static_cast<double>(weights_->device_bytes()) / (1u << 30), config.pages,
                     static_cast<double>(config.pages * page_bytes) / (1u << 30), settings_.kv_dtype, config.slots,
                     config.context);
        state_.store(State::Ready, std::memory_order_release);
    } catch (const std::exception& e) {
        spdlog::error("llm: '{}' failed to load: {}", settings_.name, e.what());
        state_.store(State::Failed, std::memory_order_release);
    }
}

}  // namespace foxburrow
