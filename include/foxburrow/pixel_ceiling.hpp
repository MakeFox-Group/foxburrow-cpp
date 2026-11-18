#pragma once

// THE PICTURE SIZE A CARD CAN DENOISE, FROM ITS OWN PLANS.
//
// What a burrow advertises as its largest picture was a bytes-a-pixel figure
// that leaves out the weights the denoise itself keeps resident: every 12 GB
// card said 8 megapixels of SDXL where its exact plans stop near 4, and the bot
// sent work by that (maltose 2026-11-17: a 2048x2048 hires job that no card
// there admitted). The exact figure is worked out from the family's own plan
// builder -- the same metadata replay placement uses, on shape-only tensors:
// nothing is generated and no card memory is touched -- for the lightest
// denoise there is (no regions, no LoRA at the output, one picture, no source
// image, the shortest prompt seen), at growing sizes, taking the first size
// whose smallest complete plan no longer fits what the card can place.
//
// Nothing heavier fits where the lightest does not, so no job above the figure
// can run on the card: it is the most the card is advertised for. A job below
// it that is heavier is still judged, and refused if need be, by its own exact
// plan at placement.
//
// Asked for by a denoise stage's own plan build, with the weights and prompts
// that build has in hand; worked out on a background thread, once per card and
// architecture (again when a lighter prompt is seen). Nothing is said of a
// card until it has been worked out.

#include "foxburrow/model_family.hpp"

#include <cstddef>
#include <functional>
#include <string>

namespace foxburrow {

class Gpu;

struct PixelCeilingRequest {
    ModelFamily family = ModelFamily::Unknown;
    // What the asking is about besides the card and what it places: the
    // weights' identity, cheap to form. One asking per value is taken up.
    std::string weights;
    // How light the prompts in hand are (text elements; less is lighter). An
    // asking is taken up again only for a lighter one than any before it.
    std::size_t text_weight = 0;
    // The finest step a side of the family's pictures can take, in pixels
    // (latents are an eighth of the picture; a DiT patches them by two more).
    int step = 8;
    // The architecture the plans depend on (may be dear to form: called on
    // the background thread). Cards are worked out once per value.
    std::function<std::string()> architecture;
    // The smallest complete plan of the lightest denoise at this size, in
    // bytes; 0 when there is none. Owns everything it needs.
    std::function<std::size_t(int width, int height)> smallest_plan;
};

// Takes the asking up unless this card has it already. Cheap when it has.
void request_pixel_ceiling(const Gpu& card, PixelCeilingRequest request);

// The most pixels any denoise of the family can have on the card, which
// places `placeable` bytes now; 0 while that has not been worked out.
std::size_t exact_pixel_ceiling(int cuda_index, ModelFamily family, std::size_t placeable);

}  // namespace foxburrow
