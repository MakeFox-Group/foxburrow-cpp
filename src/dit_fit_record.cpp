#include "foxburrow/dit_fit_record.hpp"

#include "foxburrow/component_id.hpp"
#include "foxburrow/ltx_pipeline.hpp"
#include "foxburrow/minimax_h3_pipeline.hpp"
#include "foxburrow/runtime_tuning.hpp"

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

using RecordKey = std::tuple<int, StageOp, std::string>;

struct Setup {
    std::vector<Point> points;
    std::uint64_t touched = 0;   // when last recorded, for the bound below
};

std::mutex& record_mutex() {
    static std::mutex m;
    return m;
}

// (cuda, op, setup) -> misses. Only the frontier is kept: a miss at fewer
// tokens and at least as many bytes says everything a later one would.
std::map<RecordKey, Setup>& record() {
    static std::map<RecordKey, Setup> r;
    return r;
}

std::uint64_t& record_clock() {
    static std::uint64_t clock = 0;
    return clock;
}

constexpr std::size_t kMaxPointsPerSetup = 64;
// The setup carries the prompt, so the record holds one entry per distinct
// request shape; the least recently recorded goes first. A forgotten miss
// only costs the next such job its exact plan test.
constexpr std::size_t kMaxSetups = 4096;

std::string milli(double value) { return std::to_string(std::llround(value * 1000.0)); }

}  // namespace

std::optional<DitShape> dit_shape_for(const GenerateParams& params, ModelFamily family) {
    // Reference pictures add rows by each picture's own shape, which only the
    // decoded picture tells: such a job is not recorded, and placement tests
    // its exact plans on every card as for any job.
    if (!params.ref_images.empty()) return std::nullopt;
    DitShape shape;
    std::string passes;
    std::string branch;
    if (family == ModelFamily::LTX) {
        const auto geometry = LtxPipeline::geometry_for(params);
        shape.op = StageOp{ModelFamily::LTX, StageStep::DitSample};
        shape.tokens = geometry.tokens();
        passes = geometry.two_stage() ? "2" : "1";
        branch = std::string("|audio=") + (runtime_tuning().ltx_audio ? "1" : "0");
    } else if (family == ModelFamily::MinimaxH3) {
        const auto geometry = MinimaxH3Pipeline::geometry_for(params);
        shape.op = StageOp{ModelFamily::MinimaxH3, StageStep::DitSample};
        shape.tokens = geometry.video_tokens();
        passes = MinimaxH3Pipeline::two_pass_for(params) ? "2" : "1";
    } else {
        return std::nullopt;
    }
    std::vector<std::string> loras;
    for (const auto& lora : params.loras)
        loras.push_back(lora.name + "@" + milli(lora.scale));
    std::sort(loras.begin(), loras.end());
    // Everything but the picture's size that a DiT plan's bytes follow. The
    // prompts are in it whole (as a digest): their token counts size the text
    // rows and the guided pass, and no count is known before they are encoded.
    // With the frames fixed too, a plan's bytes only grow with the tokens.
    std::string prompts = params.positive_prompt;
    prompts.push_back('\0');
    prompts += params.negative_prompt;
    shape.setup = std::string(family_to_string(family)) + "|" + params.model
                + "|te=" + params.text_encoder_override
                + "|passes=" + passes
                + "|refine=" + std::to_string(params.refine_steps) + "@" + milli(params.refine_sigma)
                + "|steps=" + std::to_string(params.steps)
                // (the words the record has always held: an unnamed sampler and schedule were the struct's
                //  "euler_a" and "karras" defaults until E8, so the records written before still match)
                + "|sampler=" + (params.sampler || !params.sampler_word.empty() ? sampler_text(params) : "euler_a")
                + "/" + (params.scheduler || !params.scheduler_word.empty() ? scheduler_text(params) : "karras")
                + "|shift=" + milli(params.flow_shift)
                + "|cfg=" + milli(params.cfg_scale)
                + "|frames=" + std::to_string(params.frames) + "@" + std::to_string(params.fps)
                + "|guides=" + (params.init_image.empty() ? "0" : "1") + (params.end_image.empty() ? "0" : "1")
                + "|fbcache=" + std::to_string(params.fbcache_override)
                + branch
                + "|prompts=" + fold_digest(prompts).hex()
                + "|loras=";
    for (const auto& lora : loras) shape.setup += lora + ",";
    return shape;
}

void note_dit_never_fits(int cuda, const DitShape& shape, std::size_t smallest_complete_bytes) {
    if (shape.tokens <= 0 || smallest_complete_bytes == 0) return;
    std::lock_guard lock(record_mutex());
    auto& all = record();
    auto& setup = all[{cuda, shape.op, shape.setup}];
    setup.touched = ++record_clock();
    auto& points = setup.points;
    const Point miss{shape.tokens, smallest_complete_bytes};
    // Already implied: a recorded miss at no more tokens and no fewer bytes.
    bool implied = false;
    for (const auto& p : points)
        if (p.tokens <= miss.tokens && p.bytes >= miss.bytes) implied = true;
    if (!implied) {
        std::erase_if(points, [&](const Point& p) { return miss.tokens <= p.tokens && miss.bytes >= p.bytes; });
        points.push_back(miss);
        if (points.size() > kMaxPointsPerSetup) {
            // Keep the strongest evidence: the fewest tokens.
            std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.tokens < b.tokens; });
            points.resize(kMaxPointsPerSetup);
        }
    }
    if (all.size() > kMaxSetups) {
        auto oldest = all.begin();
        for (auto it = all.begin(); it != all.end(); ++it)
            if (it->second.touched < oldest->second.touched) oldest = it;
        all.erase(oldest);
    }
}

bool dit_never_fits(int cuda, const DitShape& shape, std::size_t placeable) {
    if (placeable == 0) return false;
    std::lock_guard lock(record_mutex());
    const auto it = record().find({cuda, shape.op, shape.setup});
    if (it == record().end()) return false;
    return std::ranges::any_of(it->second.points, [&](const Point& p) {
        return p.tokens <= shape.tokens && p.bytes > placeable;
    });
}

void forget_dit_fits() {
    std::lock_guard lock(record_mutex());
    record().clear();
}

}  // namespace foxburrow
