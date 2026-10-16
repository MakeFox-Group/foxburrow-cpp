#include "foxburrow/dit_fit_record.hpp"

#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

namespace foxburrow {

namespace {

struct Point {
    std::int64_t tokens = 0;
    std::size_t bytes = 0;
};

std::mutex& record_mutex() {
    static std::mutex m;
    return m;
}

// (cuda, op, setup) -> misses. Only the frontier is kept: a miss at fewer
// tokens and at least as many bytes says everything a later one would.
std::map<std::tuple<int, std::string, std::string>, std::vector<Point>>& record() {
    static std::map<std::tuple<int, std::string, std::string>, std::vector<Point>> r;
    return r;
}

constexpr std::size_t kMaxPointsPerSetup = 64;

}  // namespace

std::optional<DitShape> dit_shape_for(const GenerateParams& params, ModelFamily family) {
    DitShape shape;
    std::string passes;
    if (family == ModelFamily::LTX) {
        const auto geometry = LtxPipeline::geometry_for(params);
        shape.op_tag = "ltx_dit_sample";
        shape.tokens = geometry.tokens();
        passes = geometry.two_stage() ? "2" : "1";
    } else if (family == ModelFamily::MinimaxH3) {
        const auto geometry = MinimaxH3Pipeline::geometry_for(params);
        shape.op_tag = "h3_dit_sample";
        shape.tokens = geometry.video_tokens();
        passes = MinimaxH3Pipeline::two_pass_for(params) ? "2" : "1";
    } else {
        return std::nullopt;
    }
    std::vector<std::string> loras;
    for (const auto& lora : params.loras)
        loras.push_back(lora.name + "@" + std::to_string(std::lround(lora.scale * 1000.0f)));
    std::sort(loras.begin(), loras.end());
    shape.setup = std::string(family_to_string(family)) + "|" + params.model + "|passes=" + passes
                + "|refine=" + std::to_string(params.refine_steps)
                + "|guides=" + (params.init_image.empty() ? "0" : "1") + (params.end_image.empty() ? "0" : "1")
                + "|negative=" + (params.negative_prompt.empty() ? "0" : "1")
                + "|fbcache=" + std::to_string(params.fbcache_override)
                + "|loras=";
    for (const auto& lora : loras) shape.setup += lora + ",";
    return shape;
}

void note_dit_never_fits(int cuda, const DitShape& shape, std::size_t smallest_complete_bytes) {
    if (shape.tokens <= 0 || smallest_complete_bytes == 0) return;
    std::lock_guard lock(record_mutex());
    auto& points = record()[{cuda, shape.op_tag, shape.setup}];
    const Point miss{shape.tokens, smallest_complete_bytes};
    // Already implied: a recorded miss at no more tokens and no fewer bytes.
    for (const auto& p : points)
        if (p.tokens <= miss.tokens && p.bytes >= miss.bytes) return;
    std::erase_if(points, [&](const Point& p) { return miss.tokens <= p.tokens && miss.bytes >= p.bytes; });
    points.push_back(miss);
    if (points.size() > kMaxPointsPerSetup) {
        // Keep the strongest evidence: the fewest tokens.
        std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.tokens < b.tokens; });
        points.resize(kMaxPointsPerSetup);
    }
}

bool dit_never_fits(int cuda, const DitShape& shape, std::size_t placeable) {
    if (placeable == 0) return false;
    std::lock_guard lock(record_mutex());
    const auto it = record().find({cuda, shape.op_tag, shape.setup});
    if (it == record().end()) return false;
    return std::ranges::any_of(it->second, [&](const Point& p) {
        return p.tokens <= shape.tokens && p.bytes > placeable;
    });
}

}  // namespace foxburrow
