#pragma once

// Which cards can never hold a video job's DiT (owner, 2026-10-16: "if it
// genuinely can never fit on that card, [we] must NEVER try to place it
// there").
//
// A record, per card and DiT setup, of the smallest complete DiT plan that did
// not fit the card, by latent tokens. The setup is everything besides the
// tokens that changes the plan's bytes (family, model, LoRAs, pass count,
// guide images, a negative prompt, FBCache); within one setup a plan's bytes
// only grow with the tokens. So once a setup's smallest complete plan at T
// tokens exceeded what a card can ever place, every job of that setup with T or
// more tokens can never fit that card either, and the video drain, placement
// (prep stages too, so the job's reservation lands where its DiT can run) and
// the claim keep off it. The bytes are compared with the card's placeable
// memory when asked, not when recorded.
//
// Learned only from exact plans (the drain's probe and placement's structural
// test): nothing is estimated, and a setup never planned on a card rules
// nothing out.

#include "foxburrow/model_family.hpp"
#include "foxburrow/pipeline.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace foxburrow {

struct DitShape {
    std::string op_tag;          // the DiT stage's op: ltx_dit_sample / h3_dit_sample
    std::string setup;           // what besides the tokens sizes its plans
    std::int64_t tokens = 0;     // the job's full-size latent tokens
};

// The DiT shape of a video generation; nullopt for anything else.
std::optional<DitShape> dit_shape_for(const GenerateParams& params, ModelFamily family);

// A stage of `shape`'s DiT op had complete plans on card `cuda`, the smallest
// `smallest_complete_bytes`, and none fit the card's arena.
void note_dit_never_fits(int cuda, const DitShape& shape, std::size_t smallest_complete_bytes);

// Whether `shape` can never fit card `cuda`, which can place `placeable`
// bytes at most (0: unknown, rules nothing out).
bool dit_never_fits(int cuda, const DitShape& shape, std::size_t placeable);

}  // namespace foxburrow
