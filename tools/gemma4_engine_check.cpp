// gemma4_engine_check — the batched, paged engine against the reference
// forward pass on the same prompts: greedy continuations must agree, with
// every prompt in flight at once (prompt chunks and decodes in the same steps).
//
//   gemma4_engine_check <model dir> <cuda index> <greedy tokens> < cases.jsonl
//
// Input: {"ids": [...]} per line (gemma4_forward_check's format). Prints, per
// case, how many greedy tokens agree before the first difference, and the
// engine's throughput.

#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_engine.hpp"
#include "foxburrow/gemma4_model.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <iostream>
#include <string>

using namespace foxburrow::gemma4;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: gemma4_engine_check <model dir> <cuda index> <greedy tokens> < cases.jsonl\n";
        return 2;
    }
    const std::filesystem::path dir = argv[1];
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::stoi(argv[2])));
    const int greedy = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device);

    std::vector<std::vector<std::int32_t>> cases;
    std::string line;
    while (std::getline(std::cin, line))
        if (!line.empty()) cases.push_back(nlohmann::json::parse(line).at("ids").get<std::vector<std::int32_t>>());

    const auto tokenizer = foxburrow::Gemma4Tokenizer::load(dir / "tokenizer.json");
    const auto weights = load_gemma4_weights_direct(dir, device);

    // Reference continuations first.
    std::vector<std::vector<std::int32_t>> expected;
    {
        const ReferenceModel reference(weights);
        for (const auto& ids : cases) {
            auto cache = reference.new_cache(static_cast<std::int64_t>(ids.size()) + greedy + 1);
            auto logits = reference.forward(ids, cache);
            std::vector<std::int32_t> out;
            auto next = logits[logits.size(0) - 1].argmax().item<std::int32_t>();
            for (int g = 0; g < greedy; ++g) {
                if (next == kEos || next == kTurnEnd || next == kToolResponse) break;
                out.push_back(next);
                const std::int32_t step[1] = {next};
                next = reference.forward(step, cache)[0].argmax().item<std::int32_t>();
            }
            expected.push_back(std::move(out));
        }
    }
    c10::cuda::CUDACachingAllocator::emptyCache();

    // The pool: what the card has left, less a margin for the step's working set.
    std::size_t free = 0, total = 0;
    cudaMemGetInfo(&free, &total);
    const std::int64_t page_bytes = 5 * kRegion * 2;
    EngineConfig config;
    config.slots = 32;
    config.context = 65536;
    config.step_tokens = 2048;
    config.pages = static_cast<std::int64_t>((free - std::min<std::size_t>(free / 2, std::size_t{3} << 30)) / page_bytes);
    spdlog::info("engine check: {} pages ({:.2f} GiB) for KV", config.pages,
                 static_cast<double>(config.pages * page_bytes) / (1u << 30));
    Engine engine(weights, tokenizer, config);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<GenerationStream>> streams;
    for (const auto& ids : cases) {
        GenerationRequest r;
        r.prompt = ids;
        r.sampling.temperature = 0.0;
        r.sampling.max_tokens = greedy;
        auto submitted = engine.submit(std::move(r));
        if (submitted.refusal != Refusal::None) {
            std::cout << "refused: " << to_string(submitted.refusal) << "\n";
            return 1;
        }
        streams.push_back(submitted.stream);
    }
    bool all_ok = true;
    std::int64_t generated = 0;
    for (std::size_t n = 0; n < streams.size(); ++n) {
        std::vector<std::int32_t> got;
        for (;;) {
            auto event = streams[n]->next(std::chrono::steady_clock::now() + std::chrono::minutes(10));
            if (!event) { std::cout << "case " << n << ": timed out\n"; return 1; }
            if (event->kind == GenerationEvent::Kind::Failed) { std::cout << "case " << n << ": failed: " << event->error << "\n"; return 1; }
            got.insert(got.end(), event->ids.begin(), event->ids.end());
            if (event->kind == GenerationEvent::Kind::Finished) break;
        }
        generated += static_cast<std::int64_t>(got.size());
        std::size_t agree = 0;
        while (agree < std::min(got.size(), expected[n].size()) && got[agree] == expected[n][agree]) ++agree;
        const bool ok = agree == expected[n].size() && got.size() == expected[n].size();
        all_ok = all_ok && ok;
        std::cout << "case " << n << ": " << agree << "/" << expected[n].size() << " greedy tokens agree"
                  << (ok ? "" : " (DIFFERS)") << "\n  " << tokenizer.decode(got, true).substr(0, 200) << "\n";
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << generated << " tokens in " << seconds << " s with " << cases.size() << " in flight\n";
    return all_ok ? 0 : 1;
}
