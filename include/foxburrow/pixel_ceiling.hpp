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
// that build has in hand, and then worked out for EVERY card of the burrow
// that runs the family, on a background thread, once per architecture (again
// when a lighter prompt is seen, and for a card that was away or being
// rebuilt the first time): the burrow's figure is the
// most among its cards, and one card left at the old figure would hide what
// the others had learned. Nothing is said of a card until it has been worked
// out, which a burrow just started owes to its first plain job.
//
// A card's figure is the most among the architectures worked out on it. An
// architecture not yet seen there that is lighter than those is advertised
// too low until its first plain job (of any size the figure lets through)
// has it worked out as well.

#include "foxburrow/model_family.hpp"
#include "foxburrow/stage_op.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>

namespace foxburrow {

class Gpu;

struct PixelCeilingRequest {
    ModelFamily family = ModelFamily::Unknown;
    // Which denoise: a hires pass is not a first pass at the hires size. SDXL's
    // hires denoise plans well over twice the workspace of a first pass of
    // that size, and each has its own figure.
    bool hires = false;
    // The family's denoise op: a card that allows it on no lane never runs
    // the family, and is not planned for it. (None: the asking is not taken up.)
    std::optional<StageOp> op;
    // What the asking is about besides the cards: the weights' identity, cheap
    // to form. One asking per value is taken up.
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
    // The smallest complete plan of the lightest denoise at this size on this
    // card, in bytes; 0 when there is none. Owns everything it needs.
    std::function<std::size_t(const Gpu& card, int width, int height)> smallest_plan;
};

// Whether an asking with these would be taken up: the cheap test a plan build
// makes before it gathers what a request holds.
bool pixel_ceiling_wanted(ModelFamily family, bool hires, const std::string& weights, std::size_t text_weight);

// Takes the asking up for every card, unless it is had already.
void request_pixel_ceiling(PixelCeilingRequest request);

// The most pixels any denoise of the family (its hires pass, or its first
// pass) can have on the card with the whole card (`whole`: Gpu::whole_vram
// now) to itself; 0 while that has not been worked out for at least that
// budget. A hires pass not worked out yet is bounded by the first pass's
// figure, which is never less. (What a tagger or another job takes of the
// card is the exact plan's to judge at placement.)
std::size_t exact_pixel_ceiling(int cuda_index, ModelFamily family, bool hires, std::size_t whole);

// Ends the background thread. Called before the dispatcher and the cards go.
void stop_pixel_ceilings();

}  // namespace foxburrow
