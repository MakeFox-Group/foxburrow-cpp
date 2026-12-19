#pragma once

// Standalone textual-inversion embeddings: the files under [dirs] embeddings,
// known by the sha256 of their content.
//
// A prompt names one as <emb:SHA256> (the bot writes the tag into the copy of
// the prompt it sends, from its own catalogue of names and aliases). The
// submit path swaps each tag for prompt_embedding_word(hash), a word nothing
// else spells, lists the hash in GenerateParams::embeddings and loads the
// vectors into GenerateParams::embedding_vectors before the job is accepted;
// prompt preparation then puts them in place of that word's tokens, as it
// does for the embeddings bundled in LoRAs.
//
// The files are the ModelRegistry's (kind Embedding): found, hashed, kept across restarts and dropped
// as every file it knows is. What it lists is what passed check_prompt_embedding: a safetensors file
// with "clip_l" [n, 768] and "clip_g" [n, 1280], 1 <= n <= 75, every value finite.

#include "foxburrow/sdxl_checkpoint.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace foxburrow {

// The word that stands for embedding `sha256` in a prompt once its tag is
// resolved: letters and the hash's own hex digits, so it is one word to the
// prompt parsers (no ':', '(', '[', "AND" or "BREAK" in it) and tokenizes the
// same alone as within a prompt.
std::string prompt_embedding_word(std::string_view sha256);

// Most distinct embeddings one request may name.
inline constexpr std::size_t kMaxPromptEmbeddings = 64;

// The largest file that can be one: 75 x (768 + 1280) fp32 values is 600 KiB, and a header. 4 MiB is
// room to spare, and bounds what a request naming 64 of them reads and hashes at submit.
inline constexpr std::uintmax_t kMaxPromptEmbeddingBytes = 4ull * 1024 * 1024;

// Throws, saying why, when `file` is not an embedding a prompt can use: NotAPromptEmbedding when its own
// bytes say so (it will not be one until it changes), anything else when it could not be read.
struct NotAPromptEmbedding : std::runtime_error {
    using std::runtime_error::runtime_error;
};
void check_prompt_embedding(const std::filesystem::path& file);

// The vectors of the embedding in `file`, named prompt_embedding_word(sha256), read now and checked to
// still be that content. Throws when the file no longer reads or no longer matches.
SdxlPromptEmbedding load_prompt_embedding(const std::filesystem::path& file, std::string_view sha256);

}  // namespace foxburrow
