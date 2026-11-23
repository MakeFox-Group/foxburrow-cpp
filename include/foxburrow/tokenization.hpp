#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

// CLIP's BPE tokenizer, shared between CLIP-L and CLIP-G in SDXL.
// vocab.json + merges.txt from openai/clip-vit-large-patch14.
class ClipBPE {
public:
    static constexpr int32_t kBOS = 49406;      // <|startoftext|>
    static constexpr int32_t kEOS = 49407;      // <|endoftext|>
    static constexpr int32_t kVocabSize = 49408;

    static ClipBPE load(const std::filesystem::path& vocab_json,
                        const std::filesystem::path& merges_txt);

    // Encode a UTF-8 string into BPE token ids. No BOS/EOS/padding added.
    std::vector<int32_t> encode(std::string_view text) const;

private:
    ClipBPE() = default;

    // Maps individual byte (0..255) to a unique single Unicode char used by
    // the BPE merges (the OpenAI "bytes_to_unicode" trick).
    static const std::unordered_map<uint8_t, std::string>& byte_to_unicode();

    // BPE merge step: word is a vector of UTF-8-encoded strings (each a
    // single byte-mapped char initially, then merged).
    std::vector<std::string> bpe_merge(std::vector<std::string> word) const;

    // Pre-tokenizer producing CLIP-style pre-tokens (English-focused; handles
    // contractions, letter runs, single digits, and "other" char runs).
    static std::vector<std::string> pretokenize(std::string_view text);

    std::unordered_map<std::string, int32_t> vocab_;      // BPE token string -> id
    std::unordered_map<std::string, int32_t> merge_ranks_; // "a b" -> rank
};

// A fragment of an A1111 prompt after attention parsing: a piece of text
// (possibly containing trailing space + whitespace) with an effective weight.
//
// Special sentinel: text == "BREAK" with weight == -1.0 means "force a chunk
// break here" (A1111's BREAK keyword).
struct PromptFragment {
    std::string text;
    float weight;
};

// Parse A1111 attention syntax. Handles:
//   (text)         -> weight *= 1.1
//   ((text))       -> weight *= 1.1^2
//   (text:0.5)     -> explicit weight 0.5
//   [text]         -> weight /= 1.1
//   \(  \)  \[  \] -> literal punctuation
//   \\             -> literal backslash
//   BREAK          -> forces chunk boundary (sentinel emitted)
std::vector<PromptFragment> parse_attention(std::string_view prompt);

// ---- A1111/Forge prompt editing: scheduling, alternation, composable (AND) ----

// One entry of a prompt schedule: the resolved prompt text in effect for all
// sampler steps up to and including `end_at_step` (1-based). Mirrors A1111's
// ScheduledPromptConditioning / get_learned_conditioning_prompt_schedules.
struct ScheduledPrompt {
    int         end_at_step;
    std::string text;
};

// Parse A1111 prompt-editing syntax into a per-step schedule for `steps` total
// sampler steps. Handles:
//   [a:b:N]   -> a until step N, then b   (N int = step, N float = fraction)
//   [b:N]     -> nothing until N, then b
//   [a::N]    -> a until N, then nothing
//   [a|b|c]   -> alternate a,b,c each step (cycles)
// Nested scheduling/alternation and attention parens/brackets are preserved as
// literal text (resolved later by parse_attention). Malformed input falls back
// to a single {steps, prompt} entry (A1111 LarkError behavior). steps >= 1.
//
// int_offset/flt_offset implement Forge's hires reschedule: base pass uses
// (0, 0.0); hires pass uses (base_steps, 1.0) with steps = hires_steps so that
// `[a:b:N]` boundaries carry over correctly into the hires sampling steps.
std::vector<ScheduledPrompt> parse_prompt_schedule(std::string_view prompt, int steps,
                                                   int int_offset = 0, double flt_offset = 0.0);

// One composable-diffusion subprompt (split on the AND keyword) + its weight.
struct ComposableSubprompt {
    std::string text;     // still contains scheduling/attention syntax
    float       weight;   // trailing ":w" on the subprompt, else 1.0
};

// Hard ceiling on composable subprompts. Each one is an independent CLIP-L +
// CLIP-G encode AND an entry in the advanced-conditioning cache, where every
// entry is then padded up to the LONGEST entry's chunk count — so the cost is
// subprompts x chunks, two quantities that were both unbounded while the encode
// reservation was sized for one batch=1 encode. A1111 tops out well under this.
inline constexpr std::size_t kMaxComposableSubprompts = 32;

// Split a prompt on the AND keyword (composable diffusion) and extract each
// subprompt's trailing ":weight". Mirrors A1111 get_multicond_prompt_list.
// No AND -> one subprompt (with any trailing ":weight" still applied, as A1111).
//
// Throws std::runtime_error past kMaxComposableSubprompts. Rejecting rather
// than truncating: dropping subprompts silently renders a different image.
std::vector<ComposableSubprompt> parse_composable(std::string_view prompt);

// Refuses a prompt whose subprompt weights are beyond anything a picture can
// be computed with. SDXL's guidance adds (conditional - unconditional) times
// weight times the guidance scale to a half-precision tensor, so a factor
// above half precision's largest value overflows wherever the two
// predictions differ by as much as 1, and they do. THE BOUND IS THAT, A
// POLICY, NOT THE POINT WHERE A PICTURE STOPS BEING COMPUTABLE: that point
// depends on the model and the prompt and lies far lower (a factor of a few
// thousand already gives no picture). What this catches up front is the
// weight nobody meant; a smaller one that still overflows is caught where it
// does, by the denoise, with the same message (prompt_weight_refusal).
//
// It is reached by accident, because a trailing ":number" is a weight with or
// without an AND (as in A1111): the prompt "seed: 1940085106" asks for a
// weight of 1.9 billion. It failed as a retryable "nonfinite latent" on every
// burrow it was sent to, five attempts, and the user was told nothing they
// could act on (production job 33133821, 2026-10-08).
//
// Throws std::runtime_error whose text classifies as an invalid request
// (terminal, never retried). The text names the number and not the prompt,
// which is user text and could read as another class of error.
void require_computable_weights(const std::vector<ComposableSubprompt>& subprompts, double cfg_scale);
// The refusal's text for one weight.
std::string prompt_weight_refusal(float weight, double cfg_scale);
// What a denoise fails with when one of its steps proved that a part's weight
// overflowed the picture (the model's outputs finite, their weighted
// combination not). It claims no arithmetic about the weight alone: a weight
// of 1.1 can be the one that tips a model output already near the limit.
std::string prompt_weight_overflow(float weight, double cfg_scale);

// One 77-token chunk: BOS + up to 75 content tokens + EOS, padded to 77.
// `weights` is parallel; BOS/EOS/pad slots are 1.0.
struct PromptChunk {
    std::vector<int32_t> tokens;   // size 77
    std::vector<float>   weights;  // size 77
    // Slots whose token embedding is replaced by a textual-inversion vector:
    // row `row` of embedding number `embedding` (an index into the list
    // build_chunks was given) goes in at `slot`. Empty for a prompt that names
    // no embedding, which is nearly every prompt.
    struct Override { int slot = 0; int embedding = 0; int row = 0; };
    std::vector<Override> overrides;
};

// Whether SDXL's emphasis (apply_emphasis, pipeline.cpp) takes a chunk's token
// rows' sums to check its renorm against: every weight positive and finite,
// the weights not all alike, and the largest below the bound past which the
// vector is scaled down for the fp32 range. The run and its resource plan ask
// here, so they cannot disagree.
inline bool emphasis_reads_token_rows(const std::vector<float>& weights) {
    constexpr float kLargest = std::numeric_limits<float>::max() / 65504.0f;
    float smallest = std::numeric_limits<float>::infinity();
    float largest = 0.0f;
    for (const float weight : weights) {
        if (!(weight > 0.0f) || !std::isfinite(weight)) return false;
        smallest = std::min(smallest, weight);
        largest = std::max(largest, weight);
    }
    return smallest < largest && largest < kLargest;
}

// A textual-inversion embedding a prompt can name: the name as this tokenizer
// encodes it, and how many vectors (token slots) the embedding fills.
struct PromptEmbedding {
    std::vector<int32_t> name_ids;
    int vectors = 0;
};

// Hard ceiling on 77-token chunks per prompt (~9,600 content tokens, tens of KB
// of text — far past any real prompt). Chunk count is the OTHER unbounded factor
// behind the advanced-conditioning blow-up: the cache pads every entry up to the
// longest entry's chunk count with real CLIP forwards, and the device tensor is
// [1, 77*chunks, 2048]. build_chunks throws past this.
inline constexpr std::size_t kMaxPromptChunks = 128;

// Different padding rules for the two SDXL encoders.
enum class PadTokenPolicy {
    EOS,   // CLIP-L: pad slots are EOS (49407)
    Zero,  // CLIP-G: pad slots are 0
};

// Convert an A1111-parsed prompt to 77-token chunks. BREAK forces a boundary.
// At chunk boundary, BOS/EOS are re-attached. Pad rule per encoder choice.
//
// Where the prompt's tokens spell the name of one of `embeddings`, the name is
// replaced by as many slots as the embedding has vectors, each recorded in the
// chunk's `overrides` (A1111 sd_hijack_clip: the name is matched on tokens,
// its slots take the surrounding emphasis, and an embedding is never split
// across two chunks).
std::vector<PromptChunk> build_chunks(
    const std::vector<PromptFragment>& fragments,
    const ClipBPE& bpe,
    PadTokenPolicy pad_policy,
    const std::vector<PromptEmbedding>& embeddings = {});

}  // namespace foxburrow
