#pragma once

#include "foxburrow/versioned_file_cache.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

// Byte-level BPE tokenizer for Qwen3 (GPT-style merges over UTF-8 bytes).
// Loaded from the HF `tokenizer.json` shipped with Tongyi-MAI/Z-Image-Turbo.
//
// We only support the *encoding* path; no decoding back to text is needed
// for inference. The encoded token id sequence is passed verbatim to the
// Qwen3 text encoder.
//
// Special tokens of interest (from Z-Image-Turbo's tokenizer_config.json):
//   <|endoftext|> = 151643  (BOS / pad)
//   <|im_end|>    = 151645  (EOS / end of conversation turn)
//   <|im_start|>  = 151644
//   The model's expected prompt format wraps text in chat tokens, e.g.:
//     <|im_start|>user\n{prompt}<|im_end|>
//   For the Z-Image pipeline the raw prompt is passed unwrapped — the
//   pipeline knows how to format if needed.
struct Qwen3Tokenizer {
    static Qwen3Tokenizer load(const std::filesystem::path& tokenizer_json_path,
                               std::optional<FileVersion> expected_version = std::nullopt);

    // Encode a UTF-8 prompt into Qwen3 token ids. No special tokens prepended.
    std::vector<int64_t> encode(const std::string& text) const;

    // Decode token ids back to a UTF-8 string (inverse of the byte-level BPE).
    // `skip_special` drops added/special tokens (e.g. <|im_end|>) from the output.
    // Needed for autoregressive generation (JoyCaption/Qwen2.5-VL captioning) —
    // the encode-only diffusion pipelines never call this.
    std::string decode(const std::vector<int64_t>& ids,
                       bool skip_special = true) const;

    // Convenience: encode with the special tokens BOS prepended only.
    std::vector<int64_t> encode_with_bos(const std::string& text) const;

    // Wrap a user message in Qwen3's chat template (no system prompt). Matches
    // diffusers Z-Image's `apply_chat_template(messages, add_generation_prompt=True,
    // enable_thinking=True)` output verbatim. The returned string is ready to
    // pass to `encode()`.
    std::string apply_chat_template(const std::string& user_message,
                                    bool enable_thinking = true) const;

    // Vocab lookups.
    std::int64_t bos_id = 151643;
    std::int64_t eos_id = 151645;
    std::int64_t pad_id = 151643;
    std::int64_t vocab_size = 151936;

private:
    // byte → unicode char index (GPT-2 byte-level byte-encoder mapping).
    static std::unordered_map<unsigned char, std::uint32_t> byte_encoder();

    // token string → id (covers all vocab tokens including special ones).
    std::unordered_map<std::string, std::int64_t> token_to_id_;
    // Reverse maps for decoding, built at load().
    std::unordered_map<std::int64_t, std::string> id_to_token_;     // byte-level marker string
    std::unordered_map<std::int64_t, std::string> id_to_special_;   // special content (verbatim)
    std::unordered_map<std::string, unsigned char> unicode_to_byte_;  // marker codepoint → raw byte
    // BPE merges in priority order: pair of (left, right) tokens → rank.
    std::unordered_map<std::string, std::int32_t> merge_ranks_;
    // The byte-level byte→unicode mapping used by GPT-2/Qwen tokenizers.
    std::unordered_map<unsigned char, std::string> byte_to_unicode_;

    // Special token strings (don't get BPE-merged; matched verbatim if present).
    std::vector<std::pair<std::string, std::int64_t>> special_tokens_;

    // Internal: run BPE over a list of byte-token strings.
    std::vector<std::string> bpe(const std::string& token) const;
};

}  // namespace foxburrow
