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
// The store walks its directory in the background at start, again when inotify
// reports a change, and every [dirs] reconcile_minutes for what inotify lost,
// reading only files it has not seen at their current size and time; each is
// read once, and checked and hashed from those same bytes. What it advertises
// is what passed the check a prompt needs: a safetensors file with "clip_l"
// [n, 768] and "clip_g" [n, 1280], 1 <= n <= 75.

#include "foxburrow/sdxl_checkpoint.hpp"

#include <cstdint>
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

    // Start watching `dir` (no-op for an empty path). Every walk, the first
    // included, runs on a background thread, so start-up does not wait; what
    // a walk finds reaches the bot through on_change (inventory delta). Until
    // the first walk ends the store holds nothing (has() is false) and says so
    // in the inventory, so the bot routes no embedding job here. `index` is
    // where the walk keeps what it learnt (path, size, time, sha256) across
    // restarts, so a restart reads only new or changed files; empty = none.
    // The watcher is stopped at process exit if nothing stopped it before.
    // Changes are picked up through inotify within seconds, and by a full
    // sweep every `sweep_minutes` ([dirs] reconcile_minutes, as for LoRAs;
    // 0 = no sweep) for whatever inotify lost.
    void start(const std::filesystem::path& dir, const std::filesystem::path& index, int sweep_minutes);
    void stop();

    // Called (on the store's thread) after a walk that changed the set.
    void set_on_change(std::function<void()> callback);

    bool has(std::string_view sha256) const;

    // The advertised hashes, sorted, and the generation they belong to: it
    // grows by one each time the set changes.
    struct Snapshot {
        std::uint64_t generation = 0;
        std::vector<std::string> hashes;
    };
    Snapshot snapshot() const;
    std::vector<std::string> hashes() const { return snapshot().hashes; }
    std::uint64_t generation() const;

    // The vectors of embedding `sha256`, named prompt_embedding_word(sha256),
    // read now and checked to still be that content. Throws when the store
    // does not hold it, or its file no longer reads or no longer matches.
    SdxlPromptEmbedding load(std::string_view sha256) const;

private:
    EmbeddingStore() = default;
    struct State;
    State& state() const;
};

}  // namespace foxburrow
