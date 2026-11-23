#pragma once

// Standalone textual-inversion embeddings: the files under [dirs] embeddings,
// known by the sha256 of their content.
//
// A prompt names one as <emb:SHA256> (the bot writes the tag into the copy of
// the prompt it sends, from its own catalogue of names and aliases). The
// submit path swaps each tag for prompt_embedding_word(hash), a word nothing
// else spells, and lists the hash in GenerateParams::embeddings; prompt
// preparation then puts the file's vectors in place of that word's tokens,
// as it does for the embeddings bundled in LoRAs.
//
// The store walks its directory at start and every kRescanSeconds after,
// hashing only files it has not seen at their current size and time. What it
// advertises is what passed the check a prompt needs: a safetensors file with
// "clip_l" [n, 768] and "clip_g" [n, 1280], 1 <= n <= 75.

#include "foxburrow/sdxl_checkpoint.hpp"

#include <filesystem>
#include <functional>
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

class EmbeddingStore {
public:
    static EmbeddingStore& instance();

    // Start watching `dir` (no-op for an empty path). The first walk runs
    // before this returns, so the welcome inventory is complete. `index` is
    // where the walk keeps what it learnt (path, size, time, sha256) across
    // restarts, so a restart hashes only new or changed files; empty = none.
    void start(const std::filesystem::path& dir, const std::filesystem::path& index);
    void stop();

    // Called (on the store's thread) after a walk that changed the set.
    void set_on_change(std::function<void()> callback);

    bool has(std::string_view sha256) const;
    // The advertised hashes, sorted.
    std::vector<std::string> hashes() const;

    // The vectors of embedding `sha256`, named prompt_embedding_word(sha256).
    // Throws when the store does not hold it or the file no longer reads.
    SdxlPromptEmbedding load(std::string_view sha256) const;

private:
    EmbeddingStore() = default;
    struct State;
    State& state() const;
};

}  // namespace foxburrow
