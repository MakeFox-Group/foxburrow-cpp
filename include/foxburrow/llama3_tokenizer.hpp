#pragma once

#include "foxburrow/versioned_file_cache.hpp"

// Llama 3 / 3.1 tokenizer — tiktoken-style BPE over the GPT-2 byte-level
// alphabet, loaded from HuggingFace tokenizer.json (vocab=128256, 256
// special tokens, BPE merges over the byte-level marker characters).
//
// The pre-tokenizer matches the original Llama 3 regex semantics:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   | [^\r\n\p{L}\p{N}]? \p{L}+
//   | \p{N}{1,3}
//   |  ?[^\s\p{L}\p{N}]+[\r\n]*
//   | \s*[\r\n]+
//   | \s+(?!\S)
//   | \s+
//
// Implemented as a hand-rolled tokenizer (no PCRE/ICU dep). For unicode:
//   UTF-8 multibyte bytes (0x80..0xFF) are treated as letters so they stay
//   grouped — byte-level BPE then handles them correctly downstream.
//
// Encoding path is the only path supported (no detokenize needed).
//
// Special tokens used by JoyCaption's chat template:
//   128000 <|begin_of_text|>
//   128006 <|start_header_id|>
//   128007 <|end_header_id|>
//   128009 <|eot_id|>           (EOS for the assistant turn)
//   128001 <|end_of_text|>
//   128077 <|reserved_special_token_69|>  → image token sentinel
//   128078 <|reserved_special_token_70|>  → image prefix marker
//   128079 <|reserved_special_token_71|>  → image suffix marker

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foxburrow {

struct Llama3Tokenizer {
    static Llama3Tokenizer load(const std::filesystem::path& tokenizer_json_path,
                                std::optional<FileVersion> expected_version = std::nullopt);

    // Encode UTF-8 text into token ids. Special-token strings embedded in
    // the input (e.g. "<|begin_of_text|>") are recognized verbatim.
    // No BOS is prepended.
    std::vector<std::int64_t> encode(const std::string& text) const;

    // Apply JoyCaption's chat template, returning the token id sequence
    // ready to feed to the LLM. The system message and user message slots
    // are populated, the image-marker placeholders are inserted, and
    // assistant-generation prompt is appended.
    //
    // The returned sequence is the prefix BEFORE generation; the caller
    // must locate the `image_token_id` (= 128077) position and splice in
    // `image_seq_length` vision feature embeddings at that point during
    // the embed step.
    std::vector<std::int64_t> apply_joycaption_template(
        const std::string& system_message,
        const std::string& user_message,
        const std::string& date_string = "26 July 2024") const;

    // EOS token ids that should terminate generation.
    // (Llama 3.1 has THREE potential end tokens: <|end_of_text|>,
    // <|eom_id|>=128008, <|eot_id|>=128009. Chat models use eot_id.)
    std::vector<std::int64_t> eos_ids() const { return {128001, 128008, 128009}; }
    std::int64_t bos_id() const { return 128000; }
    std::int64_t image_token_id() const { return 128077; }

    std::int64_t vocab_size() const { return 128256; }

    // ---- Token-string ↔ id lookups (used by generation for decoding). ----
    // Decode a single token id → its raw BPE string (still byte-level encoded).
    std::string decode_one(std::int64_t id) const;
    // Decode a sequence of ids → human-readable UTF-8.
    std::string decode(const std::vector<std::int64_t>& ids,
                       bool skip_specials = true) const;

private:
    static std::unordered_map<unsigned char, std::uint32_t> byte_encoder_map();

    // BPE on a single byte-encoded chunk.
    std::vector<std::string> bpe_(const std::string& token) const;

    // Encode a single pre-tokenized chunk (UTF-8 string) → token ids.
    void encode_chunk_(const std::string& chunk,
                       std::vector<std::int64_t>& out) const;

    // Pre-tokenize text into chunks per Llama 3's regex.
    std::vector<std::string> pretokenize_(const std::string& text) const;

    std::unordered_map<std::string, std::int64_t> token_to_id_;
    std::unordered_map<std::int64_t, std::string> id_to_token_;
    std::unordered_map<std::string, std::int32_t> merge_ranks_;
    std::unordered_map<unsigned char, std::string> byte_to_unicode_;
    std::unordered_map<std::string, unsigned char> unicode_to_byte_;
    // Special tokens in longest-first order for greedy matching.
    std::vector<std::pair<std::string, std::int64_t>> special_tokens_;
    std::unordered_map<std::int64_t, bool> is_special_id_;
};

}  // namespace foxburrow
