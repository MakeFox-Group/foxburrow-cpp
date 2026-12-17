#pragma once
#include "foxburrow/content_key.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/weights.hpp"
#include <optional>
namespace foxburrow {
struct GenerateParams;
struct AnimaImageBox { bool full_res = false; int x1 = 0, y1 = 0, x2 = 0, y2 = 0; };
struct AnimaImagePreparationPlan {
    ContentKey key;
    ImageDecodePlan image;
    std::optional<ImageDecodePlan> mask;
    AnimaImageBox box;
    int width = 0, height = 0;
    // Which picture of the request: its source image (-1), or reference
    // `reference` of GenerateParams::ref_images (no mask, no crop box).
    int reference = -1;
    std::size_t peak_bytes = 0, destination_bytes = 0;
};
struct PreparedAnimaImage {
    int width = 0, height = 0;
    AnimaImageBox box;
    torch::Tensor original, cropped, mask_original, mask_cropped;
    std::vector<std::shared_ptr<HostWeightSlab>> storage;
};
AnimaImagePreparationPlan plan_anima_image(const GenerateParams& request, int width, int height, int reference = -1);
std::shared_ptr<const PreparedAnimaImage> prepare_anima_image(
    const GenerateParams& request, const AnimaImagePreparationPlan& plan);
// The request's CPU-prepared picture for a GPU stage of `family` (its name in the error when there is none).
// Its sizes are checked where it enters the device (fb::prepared_input).
const PreparedAnimaImage& prepared_picture(const GenerateParams& request, const char* family);
}
