#pragma once

// Which cards can never hold a video job's DiT (owner, 2026-10-16: "if it
// genuinely can never fit on that card, [we] must NEVER try to place it
// there").
//
// A record, per card and DiT setup, of the smallest complete DiT plan that did
// not fit the card, by latent tokens. The setup is everything besides the
// picture's size that changes the plan's bytes (family, model, text encoder,
// prompts, LoRAs, pass count and refine, steps, sampler, shift, CFG, frames and
// fps, guide images, FBCache, LTX's audio branch); within one setup a plan's
// bytes only grow with the tokens. So once a setup's smallest complete plan at
// T tokens exceeded what a card can ever place, every job of that setup with T
// or more tokens can never fit that card either, and the video drain,
// placement (prep stages too, so the job's reservation lands where its DiT can
// run) and the claim keep off it. The bytes are compared with the card's
// placeable memory when asked, not when recorded. Jobs with reference pictures
// are not recorded (dit_shape_for).
//
// Learned only from exact plans (the drain's probe and placement's structural
// test): nothing is estimated, and a setup never planned on a card rules
// nothing out. A config reload forgets it all (forget_dit_fits): a card's
// stages may be planned differently after one. The [ltx]/[minimax_h3] tunables
// that shape a DiT plan (attention kernels, FBCache, model files) are read once
// at start and never reloaded, so they need no place in the setup.

#include "foxburrow/model_family.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/stage_op.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace foxburrow {

struct DitShape {
    StageOp     op;              // the DiT stage's op: ltx_dit_sample / h3_dit_sample
    std::string setup;           // what besides the tokens sizes its plans
    std::int64_t tokens = 0;     // the job's full-size latent tokens
};

// The DiT shape of a video generation; nullopt for anything else, and for a
// video with reference pictures.
std::optional<DitShape> dit_shape_for(const GenerateParams& params, ModelFamily family);

// A stage of `shape`'s DiT op had complete plans on card `cuda`, the smallest
// `smallest_complete_bytes`, and none fit the card's arena.
void note_dit_never_fits(int cuda, const DitShape& shape, std::size_t smallest_complete_bytes);

// Whether `shape` can never fit card `cuda`, which can place `placeable`
// bytes at most (0: unknown, rules nothing out).
bool dit_never_fits(int cuda, const DitShape& shape, std::size_t placeable);

// Forgets every recorded miss (config reload).
void forget_dit_fits();

}  // namespace foxburrow
