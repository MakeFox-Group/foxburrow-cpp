#include "foxburrow/llm_service.hpp"

#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_vision.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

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

void LlmService::stop() {
    if (!g_service) return;
    if (g_service->loader_.joinable()) g_service->loader_.join();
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
        // less the working set of one full step (activations, dequantised
        // matrices, the logits of every sampled row), measured as the
        // reference step's peak would need: kept at a fixed fraction until
        // the step's plan is computed from its geometry (§5, A.2), and the
        // global keys a prompt step forms ahead at most on top.
        std::size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) throw std::runtime_error("cudaMemGetInfo failed");
        const std::int64_t page_bytes = gemma4::kLayersPerGroup * gemma4::kRegion * 2;
        const std::size_t working = std::max<std::size_t>(std::size_t{3} << 30, free / 6)
                                  + static_cast<std::size_t>(settings_.context * gemma4::kPromptKeyBytes);
        if (free <= working + static_cast<std::size_t>(page_bytes) * 256)
            throw std::runtime_error("not enough memory left for a KV pool (the step's working set holds " +
                                     std::to_string(working >> 20) + " MiB, " +
                                     std::to_string((settings_.context * gemma4::kPromptKeyBytes) >> 20) +
                                     " MiB of it the context's prompt keys)");
        gemma4::EngineConfig config;
        config.slots = settings_.slots;
        config.context = settings_.context;
        config.step_tokens = settings_.step_tokens;
        config.pages = static_cast<std::int64_t>((free - working) / static_cast<std::size_t>(page_bytes));
        engine_ = std::make_unique<gemma4::Engine>(*weights_, *tokenizer_, config);
        spdlog::info("llm: '{}' ready on cuda:{} in {:.0f} s: weights {:.2f} GiB, KV pool {} pages ({:.2f} GiB), "
                     "{} slots, context {}", settings_.name, settings_.cuda_index,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     static_cast<double>(weights_->device_bytes()) / (1u << 30), config.pages,
                     static_cast<double>(config.pages * page_bytes) / (1u << 30), config.slots, config.context);
        state_.store(State::Ready, std::memory_order_release);
    } catch (const std::exception& e) {
        spdlog::error("llm: '{}' failed to load: {}", settings_.name, e.what());
        state_.store(State::Failed, std::memory_order_release);
    }
}

}  // namespace foxburrow
