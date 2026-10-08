// train_caption_check -- the caption variants a training job caches, printed.
//
// Runs train_caption_variants on a fixed tag caption with and without Anima's
// section order (TrainParams::caption_sections) and prints every variant, then
// checks what the section order promises: in every variant the quality / meta /
// safety tags come first, then the subject count, then the trigger, then the
// general tags, and no tag is in a section's place that is not its own.
// Host-only; exits non-zero when a variant breaks the order.
#include "foxburrow/train_job.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace foxburrow {
std::vector<std::string> train_caption_variants(const TrainParams& params, const TrainImage& image,
                                                std::uint64_t image_index);
int caption_section(const std::string& tag);
}

namespace {

std::vector<std::string> split(const std::string& caption) {
    std::vector<std::string> tags;
    std::size_t at = 0;
    while (at <= caption.size()) {
        const auto comma = caption.find(',', at);
        auto tag = caption.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        while (!tag.empty() && tag.front() == ' ') tag.erase(0, 1);
        while (!tag.empty() && tag.back() == ' ') tag.pop_back();
        if (!tag.empty()) tags.push_back(tag);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return tags;
}

}  // namespace

int main() {
    using namespace foxburrow;
    TrainImage image;
    image.captions = {"solo, looking at viewer, masterpiece, 1boy, robot, red scarf, score_7, standing, library, "
                      "safe, holding book, best quality, highres"};
    TrainParams params;
    params.trigger = "banyue";
    params.caption_variants = 8;
    params.tag_dropout = 0.35;
    params.seed = 20261007;
    int broken = 0;
    for (const bool sections : {false, true}) {
        params.caption_sections = sections;
        std::printf("sections=%d\n", sections ? 1 : 0);
        for (const auto& variant : train_caption_variants(params, image, 3)) {
            std::printf("  %s\n", variant.c_str());
            if (!sections) continue;
            // quality/meta (0), count (1), trigger, general (2): never out of order.
            int stage = 0;
            bool seen_trigger = false;
            for (const auto& tag : split(variant)) {
                if (tag == params.trigger) {
                    if (seen_trigger || stage > 1) ++broken;
                    seen_trigger = true;
                    stage = 2;
                    continue;
                }
                const int section = caption_section(tag);
                if (section < stage || (section < 2 && seen_trigger)) ++broken;
                stage = std::max(stage, section);
            }
            if (!seen_trigger) ++broken;
        }
    }
    std::printf("%s\n", broken ? "FAILED" : "OK");
    return broken ? 1 : 0;
}
