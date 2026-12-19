// gemma4_forward_check — the reference forward pass, for logit parity with
// tools/llm/gemma4_forward_reference.py (vLLM) on the same token ids.
//
//   gemma4_forward_check <model dir> <cuda index> <greedy tokens> <top k> [trace dir] < cases.jsonl > ours.jsonl
//
// Input:  {"ids": [...]} per line (a rendered, tokenised prompt).
// Output: {"prompt_top": [[[id, logprob], ...] per position t, predicting t+1],
//          "greedy": [ids], "greedy_top": [[[id, logprob], ...] per step],
//          "prefill_ms": x, "decode_ms_per_token": y}
// With a trace dir, case n's prompt pass writes <dir>/case<n>.pt: the token
// ids and the residual stream entering every layer and after the last
// (torch.load-able), for tools/llm/gemma4_layer_reference.py.
// Logs go to stderr so stdout stays JSON.

#include "foxburrow/card_lock.hpp"
#include "foxburrow/gemma4_model.hpp"
#include "foxburrow/gemma4_ops.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <torch/serialize.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <string>

namespace {

// Top-k log-probabilities of each row, a chunk of rows at a time: the logits
// of a long prompt never exist all at once.
nlohmann::json top_k_rows(const foxburrow::gemma4::ReferenceModel& model, const torch::Tensor& hidden, int k) {
    nlohmann::json out = nlohmann::json::array();
    constexpr std::int64_t kRows = 128;
    for (std::int64_t r0 = 0; r0 < hidden.size(0); r0 += kRows) {
        const auto rows = std::min(kRows, hidden.size(0) - r0);
        const auto logprobs = torch::log_softmax(model.logits(hidden.narrow(0, r0, rows)), -1);
        const auto [values, indices] = torch::topk(logprobs, k);
        const auto v = values.to(torch::kCPU), i = indices.to(torch::kCPU);
        for (std::int64_t r = 0; r < rows; ++r) {
            nlohmann::json row = nlohmann::json::array();
            for (int j = 0; j < k; ++j) row.push_back({i[r][j].item<std::int64_t>(), v[r][j].item<double>()});
            out.push_back(std::move(row));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::set_default_logger(spdlog::stderr_color_mt("stderr"));
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: gemma4_forward_check <model dir> <cuda index> <greedy tokens> <top k> [trace dir] < cases.jsonl\n";
        return 2;
    }
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::stoi(argv[2])));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
    const int greedy = std::stoi(argv[3]);
    const int k = std::stoi(argv[4]);
    const std::string trace_dir = argc == 6 ? argv[5] : "";
    c10::cuda::CUDAGuard guard(device);

    const auto t0 = std::chrono::steady_clock::now();
    const auto weights = foxburrow::gemma4::load_gemma4_weights_direct(argv[1], device);
    spdlog::info("gemma4: weights on {} ({:.2f} GiB) in {:.1f} s", device.str(),
                 static_cast<double>(weights.device_bytes()) / (1u << 30),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    foxburrow::gemma4::ReferenceModel model(weights);

    std::string line;
    for (int n = 0; std::getline(std::cin, line); ++n) {
        if (line.empty()) continue;
        const auto in = nlohmann::json::parse(line);
        const auto ids = in.at("ids").get<std::vector<std::int32_t>>();
        auto cache = model.new_cache(static_cast<std::int64_t>(ids.size()) + greedy + 1);

        nlohmann::json out;
        std::vector<torch::Tensor> trace;
        if (!trace_dir.empty()) model.set_trace(&trace);
        auto start = std::chrono::steady_clock::now();
        const auto hidden = model.forward(ids, cache, false);
        model.set_trace(nullptr);
        torch::cuda::synchronize(device.index());
        out["prefill_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (!trace_dir.empty()) {
            std::vector<torch::Tensor> saved;
            saved.push_back(torch::tensor(std::vector<std::int64_t>(ids.begin(), ids.end())));
            const auto index = torch::tensor(std::vector<std::int64_t>(ids.begin(), ids.end())).to(device);
            saved.push_back(foxburrow::gemma4::ops::embed(weights, index).to(torch::kCPU));
            for (const auto& t : trace) saved.push_back(t.to(torch::kCPU));
            const auto bytes = torch::pickle_save(c10::IValue(c10::List<torch::Tensor>(saved)));
            std::ofstream(trace_dir + "/case" + std::to_string(n) + ".pt", std::ios::binary)
                .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        out["prompt_top"] = top_k_rows(model, hidden, k);

        nlohmann::json tokens = nlohmann::json::array(), steps = nlohmann::json::array();
        auto next = static_cast<std::int32_t>(out["prompt_top"].back()[0][0].get<std::int64_t>());
        start = std::chrono::steady_clock::now();
        for (int g = 0; g < greedy; ++g) {
            tokens.push_back(next);
            if (next == 1 || next == 106 || next == 50) break;   // <eos>, <turn|>, <|tool_response>
            const std::int32_t step[1] = {next};
            const auto h = model.forward(step, cache, false);
            auto row = top_k_rows(model, h, k)[0];
            next = static_cast<std::int32_t>(row[0][0].get<std::int64_t>());
            steps.push_back(std::move(row));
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
