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

#include <algorithm>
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
        if (!more.contains("repeats")) more["repeats"] = 2;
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

    {
        // A bucket range the request states is the range at its (largest)
        // resolution, and half of it at half the resolution.
        const auto params = request(ModelFamily::Anima, {{"resolutions", {1024, 512}},
            {"bucket", {{"min", 768}, {"max", 1536}, {"step", 128}}}});
        const auto dataset = load_train_dataset(path, params);
        bool in_range = true;
        for (const auto& image : dataset.images) {
            const auto& bucket = dataset.buckets.at(static_cast<std::size_t>(image.bucket));
            const int low = image.resolution == 1024 ? 768 : 384, high = image.resolution == 1024 ? 1536 : 768;
            in_range = in_range && bucket.width >= low && bucket.height >= low && bucket.width <= high
                && bucket.height <= high;
        }
        check(in_range, "a stated bucket range holds at the largest resolution and in proportion at the others");
    }
    {
        // A range that leaves a smaller resolution no bucket is refused when
        // the dataset is loaded, by name.
        const auto params = request(ModelFamily::Anima, {{"resolutions", {1024, 700}},
            {"bucket", {{"min", 1024}, {"max", 1024}}}});
        std::string refusal;
        try { load_train_dataset(path, params); } catch (const std::exception& error) { refusal = error.what(); }
        check(refusal.find("admits no shape") != std::string::npos,
              "refused: a bucket range that admits no shape at one of the resolutions");
    }
    {
        // The image limit counts the manifest's images, not their entries.
        const int limit = training_tuning().max_images;
        const auto params = request(ModelFamily::Anima, {{"resolutions", {1024, 768, 512}}});
        training_tuning().max_images = static_cast<int>(sources.size());
        bool loaded = true;
        try { load_train_dataset(path, params); } catch (const std::exception&) { loaded = false; }
        training_tuning().max_images = static_cast<int>(sources.size()) - 1;
        bool refused = false;
        try { load_train_dataset(path, params); } catch (const std::exception&) { refused = true; }
        training_tuning().max_images = limit;
        check(loaded && refused, "the image limit counts images, whatever the number of resolutions");
    }
    {
        // Regularisation images: as many uses an epoch as the training
        // images have, or a few more, and one image's entries all alike. The
        // figures are chosen so that the training images' uses (five images
        // at three resolutions, once each: 15) are reached in the middle of
        // the second regularisation image's entries (four uses an entry: 4,
        // 8, 12, then 16): that image is topped up at all three all the same.
        auto mixed = manifest;
        for (const std::size_t index : {std::size_t{1}, std::size_t{4}}) {
            mixed["images"][index]["regularisation"] = true;
            mixed["images"][index]["repeats"] = 4;
        }
        const auto mixed_text = mixed.dump();
        const auto mixed_path = std::filesystem::temp_directory_path()
            / ("train_bucket_check." + std::to_string(::getpid()) + ".reg.fbds");
        {
            std::ofstream out(mixed_path, std::ios::binary);
            out.write("FBDS1\n", 6);
            std::uint64_t length = mixed_text.size();
            for (int byte = 0; byte < 8; ++byte) out.put(static_cast<char>((length >> (8 * byte)) & 0xff));
            out << mixed_text << std::string(sources.size(), 'x');
        }
        const auto params = request(ModelFamily::Anima, {{"resolutions", {1024, 768, 512}}, {"repeats", 1}});
        TrainDataset dataset;
        try { dataset = load_train_dataset(mixed_path, params); }
        catch (const std::exception& error) { check(false, std::string("the mixed dataset loads: ") + error.what()); }
        std::error_code gone;
        std::filesystem::remove(mixed_path, gone);
        std::vector<int> uses(dataset.images.size(), 0);
        for (const auto& step : dataset.steps)
            if (step.epoch == 0)
                for (const int image : step.images) ++uses[static_cast<std::size_t>(image)];
        int training = 0, regular = 0;
        bool alike = true;
        for (std::size_t index = 0; index < dataset.images.size(); ++index) {
            (dataset.images[index].regularisation ? regular : training) += uses[index];
            if (index && dataset.images[index].source == dataset.images[index - 1].source)
                alike = alike && uses[index] == uses[index - 1];
        }
        check(training == static_cast<int>(sources.size() - 2) * 3 && regular == 2 * 3 * 4,
              "regularisation images are used as often as the training images, to within one image's round");
        check(alike, "an image's entries at its resolutions are all used the same number of times");
    }

    {
        // Held-out validation images: that many of the images, one entry
        // each at the request's own resolution, in no step; the same ones for
        // the same seed; and a request that would hold out every image, or
        // names levels outside (0, 1), is refused.
        const nlohmann::json held{{"resolutions", {1024, 512}}, {"validation", {{"images", 2}}}};
        const auto params = request(ModelFamily::Anima, held);
        const auto dataset = load_train_dataset(path, params);
        check(dataset.validation.size() == 2 && dataset.images.size() == (sources.size() - 2) * 2 + 2,
              "two images held out: one entry each, the others one per resolution");
        bool apart = true;
        for (const int entry : dataset.validation) {
            const auto& image = dataset.images.at(static_cast<std::size_t>(entry));
            // (cached like any image: its bucket lists it)
            const auto& listed = dataset.buckets.at(static_cast<std::size_t>(image.bucket)).images;
            apart = apart && image.validation && image.resolution == 1024
                && std::find(listed.begin(), listed.end(), entry) != listed.end();
        }
        std::size_t flagged = 0;
        for (const auto& image : dataset.images) flagged += image.validation ? 1 : 0;
        for (const auto& step : dataset.steps)
            for (const int image : step.images)
                apart = apart && !dataset.images[static_cast<std::size_t>(image)].validation;
        check(apart && flagged == 2, "a held-out image is bucketed at the request's resolution and is in no step");
        check(dataset.steps_per_epoch == static_cast<int>(sources.size() - 2) * 2 * 2,
              "an epoch is the images that are left, at their repeats and resolutions");
        const auto again = load_train_dataset(path, request(ModelFamily::Anima, held));
        bool same = again.validation == dataset.validation;
        for (std::size_t index = 0; same && index < dataset.validation.size(); ++index)
            same = again.images[static_cast<std::size_t>(again.validation[index])].source
                == dataset.images[static_cast<std::size_t>(dataset.validation[index])].source;
        check(same, "the same request holds out the same images");
        std::string refusal;
        try {
            load_train_dataset(path, request(ModelFamily::Anima,
                {{"validation", {{"images", static_cast<int>(sources.size())}}}}));
        } catch (const std::exception& error) { refusal = error.what(); }
        check(refusal.find("leaves no image to train on") != std::string::npos,
              "refused: holding out every image");
        const std::vector<std::pair<nlohmann::json, std::string>> refusals{
            {{{"validation", {{"images", 65}}}}, "validation images out of range"},
            {{{"validation", {{"images", 1}, {"levels", {0.5, 1.0}}}}}, "a validation level is above 0 and below 1"},
            {{{"validation", {{"images", 1}, {"levels", nlohmann::json::array()}}}}, "validation levels is a list"}};
        for (const auto& [bad, why] : refusals) {
            std::string message;
            try { request(ModelFamily::Anima, bad); } catch (const std::exception& error) { message = error.what(); }
            check(message.find(why) != std::string::npos, "refused: " + bad.dump());
        }
        // A request that holds nothing out is the request without the option:
        // the same entries and the same steps.
        const auto plain = load_train_dataset(path, request(ModelFamily::Anima, {{"resolutions", {1024, 512}}}));
        const auto none = load_train_dataset(path, request(ModelFamily::Anima,
            {{"resolutions", {1024, 512}}, {"validation", {{"images", 0}}}}));
        bool unchanged = none.validation.empty() && !plain.steps.empty() && none.images.size() == plain.images.size()
            && none.steps.size() == plain.steps.size();
        for (std::size_t index = 0; unchanged && index < plain.steps.size(); ++index)
            unchanged = none.steps[index].images == plain.steps[index].images
                && none.steps[index].seed == plain.steps[index].seed
                && none.steps[index].variants == plain.steps[index].variants;
        check(unchanged, "holding out no image leaves the entries and the steps as they were");
        // What is held out decides the steps and so the request's digest;
        // the levels it is measured at do not.
        const auto digest = [&](nlohmann::json more) { return request(ModelFamily::Anima, more).request_digest; };
        check(digest({{"validation", {{"images", 2}}}}) == digest({{"validation", {{"images", 2}, {"levels", {0.5}}}}})
              && digest({{"validation", {{"images", 2}}}}) != digest({{"validation", {{"images", 3}}}}),
              "the request digest follows the number held out, not the levels");
        const auto bare = digest(nlohmann::json::object());
        check(digest({{"validation", {{"images", 0}}}}) == bare && digest({{"validation", nullptr}}) == bare
              && digest({{"validation", {{"levels", {0.5}}}}}) == bare,
              "a request that holds nothing out has the digest of the request without the section");
        // A held-out image's caption is as supplied in every variant.
        TrainImage captioned;
        captioned.captions = {"solo, standing, red scarf, library, holding book, smile"};
        captioned.validation = true;
        auto caption_params = request(ModelFamily::Anima, {{"caption", {{"trigger", "banyue"}, {"tag_dropout", 0.5}}}});
        bool as_supplied = true;
        for (const auto& variant : train_caption_variants(caption_params, captioned, 3))
            as_supplied = as_supplied && variant == "banyue, " + captioned.captions.front();
        captioned.validation = false;
        bool varied = false;
        for (const auto& variant : train_caption_variants(caption_params, captioned, 3))
            varied = varied || variant != "banyue, " + captioned.captions.front();
        check(as_supplied && varied, "a held-out image's caption is neither shuffled nor thinned; a training image's is");
    }
    {
        // Regularisation images are never held out: with two of the seven,
        // four of the other five can be, and five cannot.
        auto mixed = manifest;
        for (const std::size_t index : {std::size_t{0}, std::size_t{3}}) mixed["images"][index]["regularisation"] = true;
        const auto mixed_text = mixed.dump();
        const auto mixed_path = std::filesystem::temp_directory_path()
            / ("train_bucket_check." + std::to_string(::getpid()) + ".held.fbds");
        {
            std::ofstream out(mixed_path, std::ios::binary);
            out.write("FBDS1\n", 6);
            std::uint64_t length = mixed_text.size();
            for (int byte = 0; byte < 8; ++byte) out.put(static_cast<char>((length >> (8 * byte)) & 0xff));
            out << mixed_text << std::string(sources.size(), 'x');
        }
        bool spared = false;
        std::string refusal;
        try {
            const auto dataset = load_train_dataset(mixed_path, request(ModelFamily::Anima,
                {{"validation", {{"images", 4}}}}));
            spared = dataset.validation.size() == 4;
            for (const int entry : dataset.validation)
                spared = spared && !dataset.images[static_cast<std::size_t>(entry)].regularisation;
            load_train_dataset(mixed_path, request(ModelFamily::Anima, {{"validation", {{"images", 5}}}}));
        } catch (const std::exception& error) { refusal = error.what(); }
        std::error_code gone;
        std::filesystem::remove(mixed_path, gone);
        check(spared && refusal.find("leaves no image to train on") != std::string::npos,
              "regularisation images are never held out, and do not count as images left to train on");
    }

    for (const auto& bad : {nlohmann::json{{"resolutions", nlohmann::json::array()}},
                            nlohmann::json{{"resolutions", {1024, 1024}}},
                            nlohmann::json{{"resolutions", {1024, 128}}},
                            nlohmann::json{{"resolutions", {1024, 896, 768, 640, 512}}},
                            nlohmann::json{{"resolutions", 1024}},
                            nlohmann::json{{"resolutions", {1024, 512}}, {"resolution", 512}}}) {
        std::string refusal;
        try { request(ModelFamily::Anima, bad); } catch (const std::exception& error) { refusal = error.what(); }
        check(refusal.find("invalid training request") != std::string::npos, "refused: " + bad.dump());
    }

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
