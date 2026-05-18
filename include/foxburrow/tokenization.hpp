#pragma once

#include <cstdint>
#include <filesystem>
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

// One 77-token chunk: BOS + up to 75 content tokens + EOS, padded to 77.
// `weights` is parallel; BOS/EOS/pad slots are 1.0.
struct PromptChunk {
    std::vector<int32_t> tokens;   // size 77
    std::vector<float>   weights;  // size 77
};

// Different padding rules for the two SDXL encoders.
enum class PadTokenPolicy {
    EOS,   // CLIP-L: pad slots are EOS (49407)
    Zero,  // CLIP-G: pad slots are 0
};

// Convert an A1111-parsed prompt to 77-token chunks. BREAK forces a boundary.
// At chunk boundary, BOS/EOS are re-attached. Pad rule per encoder choice.
std::vector<PromptChunk> build_chunks(
    const std::vector<PromptFragment>& fragments,
    const ClipBPE& bpe,
    PadTokenPolicy pad_policy);

}  // namespace foxburrow
