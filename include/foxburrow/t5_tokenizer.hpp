#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// T5 SentencePiece **Unigram** tokenizer (encode-only).
//
// Loaded from the HF fast `tokenizer.json` we ship at
// assets/t5_tokenizer/tokenizer.json (model.type == "Unigram", 32100 vocab
// entries). Produces the token id sequence that feeds the "Anima" model's
// in-DiT `llm_adapter.embed` — a learned 32128-row embedding table (the 28 rows
// past the 32100 tokenizer pieces are padding the caller never indexes; the
// tokenizer only ever emits ids in [0, 32100)).
//
// Only the ENCODE path is implemented; no decoding is needed for inference, so
// exact id-level parity with HF `T5TokenizerFast` is what matters.
//
// Pipeline, mirroring the shipped tokenizer.json in order:
//   1. normalizer  = Sequence[ Precompiled(charsmap), Strip(right),
//                              Replace(/ {2,}/ -> "▁") ]
//                    Precompiled/NFKC is approximated BEST-EFFORT (see the .cpp);
//                    the Strip + whitespace-collapse are implemented faithfully.
//   2. pre_tokenizer = Metaspace: space (U+0020) -> "▁" (U+2581, UTF-8 E2 96 81),
//                    add_prefix_space=true, prepend_scheme="first" => prepend one
//                    leading "▁". e.g. "a cat" -> "▁a▁cat".
//   3. model (Unigram): Viterbi best-path segmentation maximizing the sum of
//                    piece log-scores; code points covered by no piece emit
//                    <unk> (id 2). byte_fallback is off in this vocab.
//   4. post_processor = TemplateProcessing appending </s> (id 1). No BOS.
//
// Special ids: <pad>=0, </s>=1, <unk>=2, "▁"=3.
struct T5Tokenizer {
    static T5Tokenizer load(const std::filesystem::path& tokenizer_json_path);

    // Encode a UTF-8 prompt into T5 unigram ids, followed by </s> (id 1) when
    // `add_eos` is true. No padding/truncation — the caller pads/truncates to the
    // model's sequence length.
    std::vector<std::int64_t> encode(const std::string& text) const;

    int         eos_id() const { return 1; }              // </s>
    int         unk_id() const { return unk_id_; }         // <unk> (2)
    std::size_t vocab_size() const { return vocab_size_; } // model.vocab entries (32100)

    // Append </s> at the end of encode(). Default true; the caller may disable.
    bool add_eos = true;

private:
    struct Piece {
        std::int64_t id;
        float        score;  // Unigram log-probability
    };

    // SentencePiece nmt_nfkc normalization (the Precompiled charsmap's rules).
    static std::string nmt_nfkc(const std::string& text);
    // The full normalizer + Metaspace -> the UTF-8 string the Viterbi lattice
    // runs on.
    static std::string normalize_and_metaspace(const std::string& text);

    // NORMAL pieces only, keyed by the raw UTF-8 piece string (U+2581 for space).
    // Control / special tokens (added_tokens: <pad>, </s>, <unk>, <extra_id_*>)
    // are EXCLUDED — SentencePiece never produces them by segmenting ordinary
    // text, so they must not participate in the lattice.
    std::unordered_map<std::string, Piece> pieces_;

    int         unk_id_ = 2;             // model.unk_id
    float       unk_score_ = 0.0f;       // min(piece score) - 10.0 (SP kUnkPenalty)
    int         max_piece_chars_ = 1;    // longest NORMAL piece in code points (DP bound)
    std::size_t vocab_size_ = 0;         // total model.vocab entries (32100)
};

}  // namespace foxburrow
