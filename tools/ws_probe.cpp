// ws_probe — is the measured working-set data real, and does it agree with the
// constants the admission gate actually uses?
//
// Exploratory, NOT a guard: prints numbers, always exits 0.
//
// The question is narrow. `planner_family_working_set` returns
// `default_family_ws(family) * learned_inflation`, clamped to 0.7x the arena
// span. It never consults ProfileStore. Meanwhile the daemon has been writing
// data/profiles/stage_profiles-*.jsonl for months. Before replacing the
// constant with the measurement, the measurement has to be shown to exist, to
// be non-zero, and to be sane -- three things reading the code cannot
// establish, because the writer-side journal fields tell a confusing story:
// of the seven per-stage measurement fields, SIX are zero in 100% of rows
// (live_peak, extent, trapped_peak, residual, allocs, frees). Only
// live_peak_carve carries data, and ingest_line prefers it -- so the series
// named `live_peak` inside the store is fed from live_peak_carve. That is easy
// to misread in either direction, hence this probe.
//
// Prints, per family: sample count, p50/p95/max of the worst stage, and the
// per-stage/per-bucket breakdown, against the hardcoded default_family_ws.

#include "foxburrow/profile_store.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

// A verbatim copy of the constant table in src/planner_shadow.cpp's anonymous
// namespace -- the thing under test. Kept as a copy on purpose: the point is to
// compare the measurement against what the gate believes, and linking the real
// one would drag in the CUDA core.
std::size_t default_family_ws(const std::string& f) {
    if (f == "ltx")   return std::size_t(22) << 30;
    if (f == "h3")    return std::size_t(16) << 30;
    if (f == "anima") return std::size_t(10) << 30;
    if (f == "sdxl" || f == "sd15") return std::size_t(10) << 30;
    if (f == "zimage" || f == "flux2") return std::size_t(9) << 30;
    return std::size_t(2) << 30;
}

double mib(std::uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "data/profiles";

    foxburrow::planner::ProfileStore store;
    const std::size_t landed = store.load_directory(dir);
    std::printf("loaded %zu samples from %s\n\n", landed, dir.c_str());
    if (landed == 0) {
        std::printf("NO SAMPLES — the store is empty. Anything reading it gets\n"
                    "nullopt and falls back to the constant.\n");
        return 0;
    }

    const std::vector<std::string> fams = {"sdxl", "sd15", "anima", "ltx",
                                           "h3", "zimage", "flux2",
                                           "upscale", "bgremove"};

    std::printf("%-9s %8s %11s %11s %11s %11s %8s\n", "family", "samples",
                "worst p50", "worst p95", "worst max", "gate const", "p95/const");
    for (const auto& f : fams) {
        const auto w = store.worst_for_family(f);
        const double c = static_cast<double>(default_family_ws(f));
        if (!w) {
            std::printf("%-9s %8s %11s %11s %11s %11.0f %8s\n", f.c_str(), "-",
                        "-", "-", "-", mib(default_family_ws(f)), "-");
            continue;
        }
        std::printf("%-9s %8zu %11.0f %11.0f %11.0f %11.0f %8.2f\n", f.c_str(),
                    w->count, mib(w->live_peak_p50), mib(w->live_peak_p95),
                    mib(w->live_peak_max), mib(default_family_ws(f)),
                    c > 0 ? static_cast<double>(w->live_peak_p95) / c : 0.0);
    }

    // The per-geometry breakdown is the half that decides whether a per-JOB
    // number is possible at all: if p95 does not move with pixels, geometry is
    // not a usable input and the honest answer is one number per family.
    std::printf("\nsdxl per stage x geometry (MiB p95, samples in parens)\n");
    const std::vector<std::string> stages = {
        "sdxl_text_encode", "sdxl_denoise_base", "sdxl_denoise_hires",
        "sdxl_vae_decode_final", "sdxl_vae_encode", "sdxl_finalize"};
    const std::vector<std::size_t> px = {
        0, 512ull * 512, 768ull * 768, 832ull * 1216, 1024ull * 1024,
        1216ull * 1216, 1536ull * 1536, 2048ull * 2048};

    std::printf("%-24s", "stage");
    for (auto p : px) std::printf("%12s", p == 0 ? "none" : std::to_string(p / 1000).c_str());
    std::printf("\n");
    for (const auto& s : stages) {
        std::printf("%-24s", s.c_str());
        for (auto p : px) {
            const auto st = store.lookup(s, "sdxl", p);
            if (st && st->count > 0) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.0f(%zu)", mib(st->live_peak_p95),
                              st->count);
                std::printf("%12s", buf);
            } else {
                std::printf("%12s", "-");
            }
        }
        std::printf("\n");
    }
    std::printf("\n(column header = kilopixels; 'none' = bucket 0, stages whose\n"
                " working set does not scale with geometry)\n");
    return 0;
}
