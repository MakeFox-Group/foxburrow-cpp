#pragma once

// Image encodings made on this burrow's own cards for the LLM endpoint
// (LLM_DESIGN §4.3, owner ruling 2026-10-16): a raw image in a chat request is
// an EMBED job like any other, marked exclusive, so the card it goes to
// finishes the work reserved on it and then runs only EMBED until none is
// pending. Never the LLM card: that card is outside the scheduler.

#include "foxburrow/encoded_image.hpp"
#include "foxburrow/job.hpp"

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <chrono>
#include <memory>

namespace foxburrow {

struct LocalEmbedding {
    torch::Tensor tokens;   // bf16 [tokens, 1152] on the host
    nlohmann::json meta;    // the job's result meta: shape, dtype, encoder, preprocessing
};

// How an EMBED job's failure says the image itself could not be decoded.
inline constexpr const char* kInvalidImage = "invalid image: ";

// Thrown when no card of this burrow can run EMBED (400 no_encoder).
struct NoEncoder : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Submits one image. Throws NoEncoder when no card can encode it.
std::shared_ptr<EmbedJob> submit_local_embed(EncodedImageBytes image);

// Waits for the encoding; cancels the job and throws std::runtime_error when
// the deadline passes first, and throws its error when it fails
// (std::invalid_argument when the image itself was the problem).
LocalEmbedding await_local_embed(const std::shared_ptr<EmbedJob>& job,
                                 std::chrono::steady_clock::time_point deadline);

// A job its requester no longer wants: cancelled if it is still running, its
// result released if it finished.
void discard_local_embed(const std::shared_ptr<EmbedJob>& job);

}  // namespace foxburrow
