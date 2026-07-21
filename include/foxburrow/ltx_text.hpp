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
// head. Only the video head is built here — the audio branch of this model is
// not generated, so loading a 1.5 GB matrix to discard its result would just be
// VRAM spent on nothing.
//
// The scale factor is sqrt(out_features / source_dim) where source_dim is 3840
// — the width of ONE hidden state, taken before the concatenation, not the
// 188160 width of the concatenated vector. Reading it as the latter is an easy
// mistake that quietly shrinks the conditioning by a factor of 7.

#include "foxburrow/gemma3_encoder.hpp"
#include "foxburrow/gemma3_tokenizer.hpp"
#include "foxburrow/no_init_layers.hpp"
#include "foxburrow/safetensors.hpp"

#include <string>
#include <torch/torch.h>

namespace foxburrow {

class LtxTextEncoderImpl : public torch::nn::Module {
public:
    LtxTextEncoderImpl();

    // Gemma weights and tokenizer come from the text-encoder file; the
    // projection is a separate checkpoint.
    void load(SafetensorsFile& gemma, SafetensorsFile& projection,
              torch::Device device, c10::ScalarType dtype);

    // Returns [1, T, 4096] context tokens for the DiT. T is the padded length
    // (>= 1024): LTX conditions on the full padded sequence, including the
    // left-padding positions, so no trimming happens here.
    torch::Tensor encode(const std::string& prompt, torch::Device device,
                         c10::ScalarType dtype);

    // Audio-side context (2048 wide) from the same 49 hidden states. Required
    // once the audio branch runs: AVEmbeddingsProcessor builds both heads from
    // one Gemma pass and the audio blocks cross-attend to this.
    //
    // Must be called immediately after encode() with the same prompt: it
    // consumes the hidden stack that call left behind rather than paying for a
    // second 11 GiB Gemma pass. The stack (385 MiB) is released here.
    torch::Tensor encode_audio(const std::string& prompt, torch::Device device,
                               c10::ScalarType dtype);

    // The aggregation itself, exposed for testing: [B,49,T,3840] -> [B,T,4096].
    //
    // `mask` is the [B,T] token mask (1 = real, 0 = padding). Padding rows MUST
    // be zeroed after the per-token RMS norm — norm_and_concat_per_token_rms in
    // Lightricks' text_embeddings_connectors.py does exactly that. Leaving them
    // populated hands the DiT ~1000 context tokens of real Gemma activations
    // that every video token cross-attends to, which drowns the actual prompt.
    torch::Tensor project(const torch::Tensor& hidden,
                          const torch::Tensor& mask = {});

    static constexpr int64_t kContextDim = 4096;
    static constexpr int64_t kMinTokens  = 1024;

public:
    nn::Linear    video_aggregate_embed{nullptr};
    nn::Linear    audio_aggregate_embed{nullptr};
private:
    torch::Tensor last_hidden_;   // [B,49,T,3840] handoff from encode()
    Gemma3Encoder gemma{nullptr};
    std::optional<Gemma3Tokenizer> tok_;
};
TORCH_MODULE(LtxTextEncoder);

int ltx_proj_check(const std::string& proj_ckpt, const std::string& dir, int device_index);
int ltx_text_selftest(const std::string& gemma_ckpt, const std::string& proj_ckpt,
                      int device_index, const std::string& prompt);

}  // namespace foxburrow
