#pragma once

// Gemma 3 tokenizer — SentencePiece **BPE**, not Unigram.
//
// This matters: t5_tokenizer.hpp in this tree is a Unigram (Viterbi) tokenizer
// and its algorithm produces different token boundaries. Gemma's model proto
// self-reports model_type=2 (BPE), so encoding is a merge loop driven by piece
// scores, not a lattice search.
//
// The model is not a separate file — it ships INSIDE the text-encoder
// safetensors as a U8 tensor named `spiece_model` (4.7 MB, 262144 pieces). We
// parse that protobuf directly rather than shipping a second vocab artifact
// that could drift out of sync with the weights.
//
// Settings read off the proto (do not assume the usual SentencePiece defaults):
//   normalizer       identity     — no NFKC, no whitespace squashing
//   add_dummy_prefix false        — a leading space is NOT synthesised
//   byte_fallback    on           — piece "<0x00>" is id 238, so byte b -> 238+b
//   unk_id           3
//
// Whitespace is still escaped to U+2581 (LOWER ONE EIGHTH BLOCK, "▁"), which is
// what makes "▁fox" a single token; with add_dummy_prefix off, a string that
// does not start with a space tokenises its first word WITHOUT the marker.

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class Gemma3Tokenizer {
public:
    // Parse the serialized SentencePiece ModelProto (the `spiece_model` blob).
    // Throws on a malformed proto or a missing byte-fallback range.
    static Gemma3Tokenizer from_spiece_proto(const uint8_t* data, std::size_t len);

    struct Encoded {
        std::vector<int64_t> ids;    // [T]
        std::vector<int64_t> mask;   // [T], 1 = real token, 0 = padding
    };

    // LTX feeds Gemma with add_bos=true, NO eos, and LEFT padding to a minimum
    // of 1024 tokens (comfy/text_encoders/lt.py:76). Left padding is not
    // cosmetic — with a causal LM the real tokens must be the SUFFIX so every
    // one of them can attend to the whole prompt.
    Encoded encode(const std::string& text, bool add_bos = true,
                   int64_t min_length = 1024) const;

    int32_t piece_id(const std::string& piece) const;
    std::size_t vocab_size() const { return scores_.size(); }

    static constexpr int32_t kPad = 0;
    static constexpr int32_t kEos = 1;
    static constexpr int32_t kBos = 2;
    static constexpr int32_t kUnk = 3;

private:
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<float>   scores_;
    std::vector<uint8_t> types_;      // SentencePiece piece type enum
    int32_t byte0_ = -1;              // id of "<0x00>"

    // USER_DEFINED pieces (type 4) are matched literally in the input before
    // BPE ever runs — that is how "<start_of_turn>" becomes one token instead
    // of being merged out of angle brackets. Keyed by first byte so the scan
    // does a hash lookup per character only for plausible starts.
    std::unordered_map<uint8_t, std::vector<std::string>> user_defined_;

    void bpe_segment(const std::string& escaped, std::vector<int64_t>& out) const;
    // Longest USER_DEFINED piece matching at `pos`, or empty.
    std::string match_user_defined(const std::string& s, std::size_t pos) const;
};

int gemma3_tokenizer_selftest(const std::string& ckpt);

}  // namespace foxburrow
