// plan_eval_bench — a stored template's evaluation time, alone (design-unified-plan-system-2026-12-16.md
// §12's 2 ms bar), out of the daemon: no other job's trace on the CPU, the same file a job's evaluation reads.
//
//   plan_eval_bench [--cuda N] [--repeat R] [--flush] <file.tpl | directory>...
//
// Each variant of each file is evaluated at bindings drawn from its own verified values (R3's sets: the i-th
// binding takes each symbol's i-th verified value, the last one when a symbol has fewer), R times each. The
// first evaluation of a variant prepares its library operators (cuDNN, cuBLASLt heuristics: the uses phase,
// outside the bar); the rest find them prepared. --flush writes 256 MiB between evaluations, so each starts
// with cold caches, as a job after idle does. Prints per variant the phases' medians (values and guards,
// uses, replay, plans) and the bar's time (all but uses) at its median and worst, and the replay's counts.

#include "foxburrow/meta_operator_plan.hpp"
#include "foxburrow/plan_store.hpp"
#include "foxburrow/plan_template.hpp"
#include "foxburrow/reduction_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void flush_caches() {
    static std::vector<unsigned char> sink(std::size_t{256} << 20);
    static unsigned char value = 0;
    std::memset(sink.data(), ++value, sink.size());
}

}  // namespace

int main(int argc, char** argv) {
    int cuda = 0;
    int repeat = 5;
    bool flush = false;
    std::vector<std::filesystem::path> files;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cuda" && i + 1 < argc) cuda = std::atoi(argv[++i]);
        else if (arg == "--repeat" && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--flush") flush = true;
        else if (std::filesystem::is_directory(arg)) {
            for (const auto& entry : std::filesystem::directory_iterator(arg))
                if (entry.path().extension() == ".tpl") files.push_back(entry.path());
        } else {
            files.emplace_back(arg);
        }
    }
    if (files.empty()) {
        std::fprintf(stderr, "usage: plan_eval_bench [--cuda N] [--repeat R] [--flush] <file.tpl | directory>...\n");
        return 2;
    }
    std::sort(files.begin(), files.end());
    // (the operator kinds a template's uses name, registered as the daemon does at boot)
    foxburrow::install_meta_operator_planning();
    foxburrow::install_meta_reduction_planning();
    for (const auto& path : files) {
        std::pair<std::string, foxburrow::plan::store::StoredKey> stored;
        try {
            stored = foxburrow::plan::store::read_file(path);
        } catch (const std::exception& e) {
            std::printf("%s: %s\n", path.filename().c_str(), e.what());
            continue;
        }
        const auto& [key, state] = stored;
        std::printf("%s\n", key.substr(0, 160).c_str());
        for (std::size_t vi = 0; vi < state.variants.size(); ++vi) {
            const auto& sv = state.variants[vi];
            std::size_t combos = 1;
            for (const auto& s : sv.verified) combos = std::max(combos, s.size());
            std::vector<double> phase[4], bar;
            std::uint64_t ops = 0, reused = 0, skipped = 0, evaluations = 0, refused = 0;
            for (std::size_t c = 0; c < combos; ++c) {
                std::vector<std::int64_t> bindings;
                for (const auto& s : sv.verified) {
                    if (s.empty()) { bindings.push_back(0); continue; }
                    auto it = s.begin();
                    std::advance(it, static_cast<std::ptrdiff_t>(std::min(c, s.size() - 1)));
                    bindings.push_back(*it);
                }
                for (int r = 0; r < repeat; ++r) {
                    if (flush) flush_caches();
                    const auto result = sv.variant->evaluate(bindings, cuda);
                    if (!result.applies) { ++refused; break; }
                    ++evaluations;
                    for (int p = 0; p < 4; ++p) phase[p].push_back(result.phase_ms[p]);
                    bar.push_back(result.phase_ms[0] + result.phase_ms[2] + result.phase_ms[3]);
                    ops = result.replay_ops;
                    reused = result.replay_reused;
                    skipped = result.replay_skipped;
                }
            }
            const auto worst = bar.empty() ? 0.0 : *std::max_element(bar.begin(), bar.end());
            std::printf("  variant %zu/%zu: %llu evaluations (%llu refused)  bar p50 %.3f worst %.3f ms  "
                        "[values %.3f uses %.3f replay %.3f plans %.3f]  ops %llu reused %llu skipped %llu\n",
                        vi + 1, state.variants.size(), static_cast<unsigned long long>(evaluations),
                        static_cast<unsigned long long>(refused), median(bar), worst, median(phase[0]),
                        median(phase[1]), median(phase[2]), median(phase[3]),
                        static_cast<unsigned long long>(ops), static_cast<unsigned long long>(reused),
                        static_cast<unsigned long long>(skipped));
        }
    }
    return 0;
}
