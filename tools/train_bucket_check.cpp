// train_bucket_check -- a training dataset's buckets and schedule, checked.
//
// Writes a dataset container of made-up images (the loader reads the manifest
// only: no image is decoded) and loads it as training requests do:
//   - at one resolution, every image is one entry in the bucket nearest its
//     aspect, of about resolution^2 pixels, on the family's pixel grid;
//   - with `resolutions` (multi-resolution training) every image is one entry
//     per resolution, one after the other, each in a bucket of that
//     resolution's area; an epoch uses every entry, so it is that many times
//     as long; and the entries of the request's own `resolution` are bucketed
//     exactly as a request with that resolution alone buckets them.
// Host-only; exits non-zero on the first check that fails.
#include "foxburrow/train_job.hpp"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok    " : "FAILED", what.c_str());
    if (!ok) ++failures;
}

}  // namespace

int main() {
    using namespace foxburrow;
    const std::vector<std::pair<int, int>> sources{{1024, 1024}, {832, 1216}, {1216, 832}, {2048, 1152},
                                                   {600, 1500}, {3000, 2000}, {512, 512}};
    nlohmann::json manifest;
    manifest["images"] = nlohmann::json::array();
    for (std::size_t index = 0; index < sources.size(); ++index)
        manifest["images"].push_back({{"offset", index}, {"length", 1}, {"width", sources[index].first},
                                      {"height", sources[index].second}, {"caption", "a picture"}});
    const auto text = manifest.dump();
    const auto path = std::filesystem::temp_directory_path()
        / ("train_bucket_check." + std::to_string(::getpid()) + ".fbds");
    {
        std::ofstream out(path, std::ios::binary);
        out.write("FBDS1\n", 6);
        std::uint64_t length = text.size();
        for (int byte = 0; byte < 8; ++byte) out.put(static_cast<char>((length >> (8 * byte)) & 0xff));
        out << text << std::string(sources.size(), 'x');
    }

    const auto request = [](ModelFamily family, nlohmann::json more) {
        more["family"] = family == ModelFamily::Anima ? "anima" : "sdxl";
        more["model"] = "check";
        more["repeats"] = 2;
        more["epochs"] = 3;
        more["seed"] = 7;
        return parse_train_params(more);
    };
    // Every entry sits in a bucket on the grid, of about its resolution's
    // area, and of the orientation the picture has.
    const auto well_bucketed = [&](const TrainDataset& dataset, int grid) {
        for (const auto& image : dataset.images) {
            const auto& bucket = dataset.buckets.at(static_cast<std::size_t>(image.bucket));
            const double area = static_cast<double>(bucket.width) * bucket.height;
            const double wanted = static_cast<double>(image.resolution) * image.resolution;
            if (bucket.width % grid || bucket.height % grid) return false;
            if (area > wanted * 1.001 || area < wanted * 0.80) return false;
            if ((image.width > image.height) != (bucket.width > bucket.height) && image.width != image.height)
                return false;
            if (image.resized_width < bucket.width || image.resized_height < bucket.height) return false;
            if (image.crop_left + bucket.width > image.resized_width
                || image.crop_top + bucket.height > image.resized_height) return false;
        }
        return true;
    };

    for (const auto family : {ModelFamily::SDXL, ModelFamily::Anima}) {
        const int grid = family == ModelFamily::SDXL ? 64 : 16;
        const std::string name = family == ModelFamily::SDXL ? "sdxl" : "anima";
        const auto one_params = request(family, {{"resolution", 1024}});
        const auto one = load_train_dataset(path, one_params);
        check(one_params.resolutions == std::vector<int>{1024},
              name + ": a request without `resolutions` trains at its resolution alone");
        check(one.images.size() == sources.size() && well_bucketed(one, grid),
              name + ": one entry per image, each in a bucket of its aspect and about resolution^2 pixels");
        check(one.steps_per_epoch == static_cast<int>(sources.size()) * 2
              && one.steps.size() == sources.size() * 2 * 3,
              name + ": an epoch is every image at its repeats (batch 1)");

        const auto many_params = request(family, {{"resolutions", {1024, 768, 512}}});
        const auto many = load_train_dataset(path, many_params);
        check(many_params.resolution == 1024,
              name + ": the request's resolution is the largest it trains at, unless it names one");
        check(many.images.size() == sources.size() * 3 && well_bucketed(many, grid),
              name + ": with three resolutions, three entries per image, each in a bucket of its own resolution");
        bool in_a_row = true, same_as_alone = true;
        for (std::size_t index = 0; index < sources.size(); ++index) {
            const auto& first = many.images[3 * index];
            for (int copy = 0; copy < 3; ++copy) {
                const auto& entry = many.images[3 * index + static_cast<std::size_t>(copy)];
                in_a_row = in_a_row && entry.offset == first.offset
                    && entry.resolution == many_params.resolutions[static_cast<std::size_t>(copy)];
            }
            const auto& alone = one.images[index];
            const auto& alone_bucket = one.buckets[static_cast<std::size_t>(alone.bucket)];
            const auto& bucket = many.buckets[static_cast<std::size_t>(first.bucket)];
            same_as_alone = same_as_alone && bucket.width == alone_bucket.width && bucket.height == alone_bucket.height
                && first.crop_left == alone.crop_left && first.crop_top == alone.crop_top
                && first.resized_width == alone.resized_width && first.resized_height == alone.resized_height;
        }
        check(in_a_row, name + ": an image's entries are one after the other, in the order the request names "
                               "its resolutions");
        check(same_as_alone, name + ": at the request's own resolution an image is bucketed as without the others");
        check(many.steps_per_epoch == 3 * one.steps_per_epoch && many.steps.size() == 3 * one.steps.size(),
              name + ": an epoch is the dataset once per resolution");
        bool one_bucket_a_step = true;
        for (const auto& step : many.steps)
            for (const int image : step.images)
                one_bucket_a_step = one_bucket_a_step
                    && many.images[static_cast<std::size_t>(image)].bucket == step.bucket;
        check(one_bucket_a_step, name + ": every step's images are of the step's bucket");
    }

    for (const auto& bad : {nlohmann::json{{"resolutions", nlohmann::json::array()}},
                            nlohmann::json{{"resolutions", {1024, 1024}}},
                            nlohmann::json{{"resolutions", {1024, 128}}},
                            nlohmann::json{{"resolutions", {1024, 896, 768, 640, 512}}},
                            nlohmann::json{{"resolutions", 1024}}}) {
        bool refused = false;
        try { request(ModelFamily::Anima, bad); } catch (const std::exception&) { refused = true; }
        check(refused, "refused: " + bad.dump());
    }

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
