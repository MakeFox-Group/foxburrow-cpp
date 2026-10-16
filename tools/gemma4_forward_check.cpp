// gemma4_forward_check — the reference forward pass, for logit parity with
// tools/llm/gemma4_forward_reference.py (vLLM) on the same token ids.
//
//   gemma4_forward_check <model dir> <cuda index> <greedy tokens> <top k> < cases.jsonl > ours.jsonl
//
// Input:  {"ids": [...]} per line (a rendered, tokenised prompt).
// Output: {"prompt_top": [[[id, logprob], ...] per position t, predicting t+1],
//          "greedy": [ids], "greedy_top": [[[id, logprob], ...] per step],
//          "prefill_ms": x, "decode_ms_per_token": y}

#include "foxburrow/gemma4_model.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <iostream>
#include <string>

namespace {

nlohmann::json top_k(const torch::Tensor& logits_row, int k) {
    const auto logprobs = torch::log_softmax(logits_row.to(torch::kFloat32), -1);
    const auto [values, indices] = torch::topk(logprobs, k);
    const auto v = values.to(torch::kCPU), i = indices.to(torch::kCPU);
    nlohmann::json out = nlohmann::json::array();
    for (int j = 0; j < k; ++j) out.push_back({i[j].item<std::int64_t>(), v[j].item<double>()});
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: gemma4_forward_check <model dir> <cuda index> <greedy tokens> <top k> < cases.jsonl\n";
        return 2;
    }
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::stoi(argv[2])));
    const int greedy = std::stoi(argv[3]);
    const int k = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device);

    const auto t0 = std::chrono::steady_clock::now();
    const auto weights = foxburrow::gemma4::load_gemma4_weights_direct(argv[1], device);
    spdlog::info("gemma4: weights on {} ({:.2f} GiB) in {:.1f} s", device.str(),
                 static_cast<double>(weights.device_bytes()) / (1u << 30),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const foxburrow::gemma4::ReferenceModel model(weights);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto in = nlohmann::json::parse(line);
        const auto ids = in.at("ids").get<std::vector<std::int32_t>>();
        auto cache = model.new_cache(static_cast<std::int64_t>(ids.size()) + greedy + 1);

        nlohmann::json out;
        auto start = std::chrono::steady_clock::now();
        const auto logits = model.forward(ids, cache);
        torch::cuda::synchronize(device.index());
        out["prefill_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        nlohmann::json prompt_top = nlohmann::json::array();
        for (std::int64_t t = 0; t < logits.size(0); ++t) prompt_top.push_back(top_k(logits[t], k));
        out["prompt_top"] = std::move(prompt_top);

        nlohmann::json tokens = nlohmann::json::array(), steps = nlohmann::json::array();
        auto next = logits[logits.size(0) - 1].argmax().item<std::int32_t>();
        start = std::chrono::steady_clock::now();
        for (int g = 0; g < greedy; ++g) {
            tokens.push_back(next);
            if (next == 1 || next == 106 || next == 50) break;   // <eos>, <turn|>, <|tool_response>
            const std::int32_t step[1] = {next};
            const auto l = model.forward(step, cache);
            steps.push_back(top_k(l[0], k));
            next = l[0].argmax().item<std::int32_t>();
        }
        torch::cuda::synchronize(device.index());
        out["greedy"] = std::move(tokens);
        out["greedy_top"] = std::move(steps);
        out["decode_ms_per_token"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
                                     / std::max<std::size_t>(1, out["greedy"].size());
        std::cout << out.dump() << std::endl;
    }
    return 0;
}
