#pragma once

// LTX-2.3 text conditioning: Gemma 3 12B -> 49-state aggregation -> [T, 4096].
//
// Reference: comfy/text_encoders/lt.py (LTXAVTEModel + DualLinearProjection).
//
// LTX does NOT use a single hidden state. It takes ALL 49 (the input to each of
// Gemma's 48 layers plus the final normed output), RMS-normalises each one
// independently, concatenates them into a 49*3840 = 188160-wide feature per
// token, and projects that down to the DiT's 4096. So the text encoder's
// "output" is a stack of every depth in the network, not its last word.
//
// The projection checkpoint carries BOTH a video (4096) and an audio (2048)
// head. Both heads consume the same hidden states and can share the stage
// projection ring when their weights are streamed.
//
// The scale factor is sqrt(out_features / source_dim) where source_dim is 3840
// — the width of ONE hidden state, taken before the concatenation, not the
// 188160 width of the concatenated vector. Reading it as the latter is an easy
// mistake that quietly shrinks the conditioning by a factor of 7.

#include "foxburrow/weight_source.hpp"
#include "foxburrow/gemma3_encoder.hpp"
#include "foxburrow/plan_dim.hpp"
#include "foxburrow/gemma3_tokenizer.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/content_key.hpp"

#include <string>
#include <memory>
#include <optional>
#include <utility>
#include <torch/torch.h>

namespace foxburrow {
class BlockPrefetcher;

class ModelSource;

struct PreparedLtxPrompt {
    torch::Tensor embedding;  // CPU BF16 [1,T,H], gathered before GPU dispatch
    torch::Tensor mask;       // CPU I64 [1,T], one for real tokens
    int64_t real_tokens = 0;
};

// A prompt as the encoder reads it: the prepared host tensors and the real-token count at run time
// (of), Meta stand-ins at a plan's sizes in its trace.
struct LtxPromptTensors {
    torch::Tensor embedding, mask;
    plan::Dim real_tokens;
    static LtxPromptTensors of(const PreparedLtxPrompt& prompt) {
        return {prompt.embedding, prompt.mask, prompt.real_tokens};
    }
};

struct PreparedLtxText {
    std::string source_content;
    PreparedLtxPrompt positive;
    std::optional<PreparedLtxPrompt> negative;
    std::shared_ptr<HostWeightSlab> storage;
};

struct LtxTextPreparationPlan {
    ContentKey key;
    std::string source_content;
    Gemma3Tokenizer::Encoded positive;
    std::optional<Gemma3Tokenizer::Encoded> negative;
    std::int64_t vocabulary = 0, hidden = 0;
    std::size_t destination_bytes = 0;
};
LtxTextPreparationPlan plan_ltx_text(const ModelSource& source,
    const std::string& positive, const std::optional<std::string>& negative);
std::shared_ptr<const PreparedLtxText> prepare_ltx_text(
    const ModelSource& source, const LtxTextPreparationPlan& plan);

class ResidentTensors;
class LtxTextEncoderImpl : public torch::nn::Module {
public:
    LtxTextEncoderImpl();

    // Both sources have completed CPU preparation. The projection is a
    // separate checkpoint; tokenization never runs inside model loading.
    void load(const WeightSource& gemma, const WeightSource& projection,
              torch::Device device, c10::ScalarType dtype);

    // Returns context tokens and the real-token suffix of the 49-state Gemma
    // history. Both projection heads consume that same explicit history.
    // One stage-owned prefetcher carries the declared projection ring across
    // video/audio heads and positive/negative prompts. Meta callers pass null.
    std::pair<torch::Tensor, torch::Tensor>
    encode(const LtxPromptTensors& prompt, torch::Device device, c10::ScalarType dtype,
           BlockPrefetcher* projections);

    // The text stage's output (stage_text_encode and its plan): the positive
    // prompt's video and audio contexts and, with a negative prompt, its rows
    // after them, the shorter padded to the longer: [rows, T, 4096 + 2048].
    torch::Tensor encode_context(const LtxPromptTensors& positive, const LtxPromptTensors* negative,
                                 torch::Device device, c10::ScalarType dtype, BlockPrefetcher* projections);

    // Audio-side context (2048 wide) from the same 49 hidden states. Required
    // once the audio branch runs: AVEmbeddingsProcessor builds both heads from
    // one Gemma pass and the audio blocks cross-attend to this.
    //
    // Takes the stack EXPLICITLY. It used to read a member that encode() left
    // behind, with "call me right after encode() with the same prompt" enforced
    // by nothing — and this module is a per-CARD shared copy, so two lanes could
    // interleave and build one job's audio context from another's prompt,
    // silently. Passing it makes the handoff a data dependency instead of a
    // convention.
    torch::Tensor encode_audio(const torch::Tensor& hidden, c10::ScalarType dtype,
                               BlockPrefetcher* projections);

    // The aggregation itself, exposed for testing: [B,49,T,3840] -> [B,T,4096].
    //
    // `mask` is the [B,T] token mask (1 = real, 0 = padding). Padding rows MUST
    // be zeroed after the per-token RMS norm — norm_and_concat_per_token_rms in
    // Lightricks' text_embeddings_connectors.py does exactly that. Leaving them
    // populated hands the DiT ~1000 context tokens of real Gemma activations
    // that every video token cross-attends to, which drowns the actual prompt.
    torch::Tensor project(const torch::Tensor& hidden, BlockPrefetcher* projections,
                          const torch::Tensor& mask = {});

    static constexpr int64_t kContextDim = 4096;
    static constexpr int64_t kMinTokens  = 1024;

    // The load's resident tensors, as its declared layout ("ltx-text") names them: Gemma's, then both projections
    // when they are resident (`projections`; a streamed alternative keeps them on the host). The audio projection is
    // not a registered module, so a plain module walk would miss it.
    void add_resident(ResidentTensors& tensors, bool projections) const;

public:
    nn::Linear    video_aggregate_embed{nullptr};
    nn::Linear    audio_aggregate_embed{nullptr};
private:
    // (last_hidden_ DELETED — the encode()->encode_audio() handoff is an explicit
    //  argument now; see encode_audio. A member handoff on a per-CARD shared copy
    //  let two lanes interleave and cross their prompts silently.)
    Gemma3Encoder gemma{nullptr};
};
TORCH_MODULE(LtxTextEncoder);


}  // namespace foxburrow
