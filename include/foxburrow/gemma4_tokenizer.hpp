#pragma once

// Gemma 4 tokenizer, loaded from the checkpoint's `tokenizer.json`.
//
// It reproduces the Hugging Face `tokenizers` pipeline this file describes,
// token for token, because the chat engine's prefix cache, its admission
// arithmetic and every parity check (LLM_DESIGN §8) assume the exact ids the
// reference produces:
//
//   added tokens   24 special tokens (<bos>, <|turn>, <|"|>, <|image|>, ...),
//                  none normalized, matched anywhere in the text,
//                  leftmost-longest, before anything else runs;
//   normalizer     every ' ' becomes U+2581 ("▁"); nothing else (no NFKC, no
//                  dummy prefix);
//   pre-tokenizer  Split on ' ' -- which the normalizer has already removed,
//                  so each run of text between special tokens is ONE word;
//   model          BPE over Unicode characters, merge ranks from the file,
//                  byte fallback to "<0xXX>" pieces, no dropout;
//   post-processor nothing added (the chat template writes <bos> itself);
//   decoder        "▁" -> ' ', byte pieces joined back into UTF-8, fused.
//
// This is not Gemma 3's SentencePiece proto (gemma3_tokenizer.hpp): Gemma 4
// ships only tokenizer.json, with explicit merges and no piece scores.

#include "foxburrow/versioned_file_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace foxburrow {

namespace gemma4 {
// Special token ids. load() verifies every one against the file.
inline constexpr std::int32_t kPad           = 0;
inline constexpr std::int32_t kEos           = 1;
inline constexpr std::int32_t kBos           = 2;
inline constexpr std::int32_t kToolDecl      = 46;      // <|tool>
inline constexpr std::int32_t kToolDeclEnd   = 47;      // <tool|>
inline constexpr std::int32_t kToolCall      = 48;      // <|tool_call>
inline constexpr std::int32_t kToolCallEnd   = 49;      // <tool_call|>
inline constexpr std::int32_t kToolResponse  = 50;      // <|tool_response>, also a stop token
inline constexpr std::int32_t kToolResponseEnd = 51;    // <tool_response|>
inline constexpr std::int32_t kQuote         = 52;      // <|"|>, Gemma's string delimiter
inline constexpr std::int32_t kThink         = 98;      // <|think|>
inline constexpr std::int32_t kChannel       = 100;     // <|channel>
inline constexpr std::int32_t kChannelEnd    = 101;     // <channel|>
inline constexpr std::int32_t kTurn          = 105;     // <|turn>
inline constexpr std::int32_t kTurnEnd       = 106;     // <turn|>
inline constexpr std::int32_t kRoleSystem    = 9731;    // "system" after <|turn> (an ordinary token, checked too)
inline constexpr std::int32_t kRoleModel     = 4368;    // "model" after <|turn> (likewise)
inline constexpr std::int32_t kImageBegin    = 255999;  // <|image>
inline constexpr std::int32_t kImage         = 258880;  // <|image|>, one per soft token
inline constexpr std::int32_t kImageEnd      = 258882;  // <image|>
inline constexpr std::int32_t kVocabSize     = 262144;
}  // namespace gemma4

class Gemma4Tokenizer {
public:
    static Gemma4Tokenizer load(const std::filesystem::path& tokenizer_json,
                                std::optional<FileVersion> expected_version = std::nullopt);

    // The whole HF pipeline: special tokens wherever their text appears, BPE
    // for everything between them.
    std::vector<std::int32_t> encode(std::string_view text) const;
    // The same, except that no special token is read over a byte marked in
    // `literal` (one flag a byte of `text`, or empty for none): a client's
    // text spelling "<|image|>" or "<turn|>" stays ordinary characters.
    std::vector<std::int32_t> encode(std::string_view text, std::span<const std::uint8_t> literal) const;
    // Appends the ids of `text`, which the caller guarantees holds no special
    // token text (or wants any such text read as ordinary characters).
    void encode_plain(std::string_view text, std::vector<std::int32_t>& out) const;

    // HF `decode`: byte pieces joined into UTF-8 (an invalid sequence becomes
    // one U+FFFD per byte), "▁" read as a space.
    std::string decode(std::span<const std::int32_t> ids, bool skip_special) const;

    // Incremental decoding for streamed output. Text is released only once its
    // UTF-8 is complete, so a character split across byte pieces is never
    // sent in halves. Concatenating every push() and the final finish() equals
    // decode() of the same ids.
    class StreamDecoder {
    public:
        StreamDecoder(const Gemma4Tokenizer& tokenizer, bool skip_special)
            : tokenizer_(&tokenizer), skip_special_(skip_special) {}
        std::string push(std::int32_t id);
        std::string finish();
    private:
        const Gemma4Tokenizer* tokenizer_;
        bool skip_special_;
        std::string pending_;   // bytes not yet released (an incomplete UTF-8 tail)
    };

    // The piece's text as the decoder would produce it on its own: a special
    // token's content, "▁" turned into ' ', a byte piece as its single byte.
    const std::string& piece_text(std::int32_t id) const { return piece_text_.at(static_cast<std::size_t>(id)); }
    const std::string& piece(std::int32_t id) const { return pieces_.at(static_cast<std::size_t>(id)); }
    bool is_special(std::int32_t id) const;
    bool is_byte_piece(std::int32_t id) const { return byte_value(id) >= 0; }
    std::optional<std::int32_t> token_id(std::string_view piece) const;
    std::size_t vocab_size() const { return pieces_.size(); }

private:
    struct StringHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    struct Merge { std::int32_t rank; std::int32_t merged; };

    std::vector<std::string> pieces_;       // id -> piece as stored in the vocab
    std::vector<std::string> piece_text_;   // id -> decoded text of the piece alone
    std::unordered_map<std::string, std::int32_t, StringHash, std::equal_to<>> vocab_;
    std::unordered_map<std::uint64_t, Merge> merges_;   // (left << 32 | right) -> rank, result
    std::array<std::int32_t, 256> byte_ids_{};          // byte b -> id of "<0xBB>"
    std::int32_t byte_first_ = -1, byte_last_ = -1;     // the byte pieces are contiguous
    // Special tokens: content -> id, and the ids as a sorted list.
    std::vector<std::pair<std::string, std::int32_t>> specials_;   // longest content first
    std::array<bool, 256> special_second_{};                       // the bytes that follow '<' in one
    std::vector<std::int32_t> special_ids_;                        // sorted

    int byte_value(std::int32_t id) const;
    void bpe_word(std::string_view normalized, std::vector<std::int32_t>& out) const;
    // The special token whose text starts at `pos`, longest first, or none.
    const std::pair<std::string, std::int32_t>* special_at(std::string_view text, std::size_t pos) const;
};

}  // namespace foxburrow
