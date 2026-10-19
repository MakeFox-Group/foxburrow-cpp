#pragma once

// The burrow's text embedders for EMBED jobs whose input is text: a
// Qwen3-Embedding checkpoint (Qwen3ForCausalLM), the text's vector being its
// last token's final normed hidden state, L2-normalised, the token appended
// to the text being <|endoftext|>, no instruction before it. That is how
// sentence-transformers runs these models, and how Arden's own embedder runs
// Qwen3-Embedding-0.6B, so vectors made here and there compare.
//
// Discovered beside the vision towers, by directory layout:
//   <[dirs] embedders>/<name>/config.json        (model_type "qwen3": the geometry)
//   <[dirs] embedders>/<name>/model.safetensors  (bf16, its tensors under their
//                                                 checkpoint names: embed_tokens,
//                                                 layers.N..., norm)
//   <[dirs] embedders>/<name>/tokenizer.json
//   <[dirs] embedders>/<name>/config_sentence_transformers.json or 1_Pooling/
//                                                (sentence-transformers' layout:
//                                                 what makes a Qwen3 an embedder)
// The name is the model's (the queue's `model`). Its config.json must say
// model_type "qwen3" and an architecture Qwen3ForCausalLM or Qwen3Model.
// EmbedderCache leaves these directories out. They are advertised apart from
// the vision towers ("text_embedders"; job kind text_embed), so a burrow with
// text embedders alone is never sent an image to encode.

#include "foxburrow/content_key.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_resource_plan.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

class ModelBase;
class Gpu;
struct StageResourcePlan;

// The most tokens a text is read to, its end token included: a longer text is
// cut to its first kTextEmbedMaxTokens - 1 and the end token appended
// (Arden's embedder's 3,072).
constexpr std::int64_t kTextEmbedMaxTokens = 3072;
// <|endoftext|>, appended to every text (Qwen3-Embedding's pooling token).
constexpr std::int64_t kTextEmbedEndToken = 151643;

// One card's copy of a text embedder.
struct LoadedTextEmbedder {
    Qwen3Model model{nullptr};
    std::size_t bytes = 0;
};

// Whether `dir` holds a text embedder (above: a Qwen3 in sentence-transformers'
// layout).
bool is_text_embedder_dir(const std::filesystem::path& dir);
// Whether `dir` holds any Qwen3 (config.json's model_type "qwen3"), an
// embedder or not: never a vision tower, whatever else it is.
bool is_qwen3_dir(const std::filesystem::path& dir);

// The exact plan for one forward of `batch` texts padded to `tokens` on `card`.
StageResourcePlan text_embedder_resource_plan(const std::shared_ptr<ModelBase>& prepared, const Gpu& card,
                                              std::int64_t batch, std::int64_t tokens);
// The tokens a forward's rows are padded to, its longest text having
// `longest`: rounded up to a multiple of 32 (so forwards come in few shapes),
// never past kTextEmbedMaxTokens.
constexpr std::int64_t text_embed_padded_tokens(std::int64_t longest) {
    const auto rounded = (longest + 31) / 32 * 32;
    return rounded < kTextEmbedMaxTokens ? rounded : kTextEmbedMaxTokens;
}
static_assert(kTextEmbedMaxTokens % 32 == 0);
// Texts of these token counts split into forwards (indices into `tokens`),
// each reading at most `budget` padded tokens (its texts times
// text_embed_padded_tokens of its longest), longest texts first. A text whose
// padded length exceeds the budget is a forward of its own.
std::vector<std::vector<std::size_t>> text_embed_forwards(const std::vector<std::int64_t>& tokens,
                                                          std::int64_t budget);
// The embedder's identity, which its vectors carry: a digest of its weight
// file's content (vectors compare only with vectors of the same identity).
const std::string& text_embedder_identity(const std::shared_ptr<ModelBase>& prepared);
// The model's width (the vector's length).
std::int64_t text_embedder_width(const std::shared_ptr<ModelBase>& prepared);
// The text as the embedder reads it: its tokens, cut as kTextEmbedMaxTokens
// says, the end token last. `truncated`: whether the text was cut.
std::vector<std::int64_t> text_embedder_tokens(const std::shared_ptr<ModelBase>& prepared, const std::string& text,
                                               bool& truncated);
// The texts' vectors: [B, width] fp32, unit length, on the ids' device. `ids`
// is [B, T] int64 on the card, each row a text's tokens padded after its end
// token; `last` [B] int64 on the card, each row's end token's position. Runs
// under the stage's admitted plan.
torch::Tensor text_embed(LoadedTextEmbedder& embedder, const torch::Tensor& ids, const torch::Tensor& last);

class TextEmbedderCache {
public:
    void set_dirs(std::vector<std::filesystem::path> dirs);

    // Names of all discoverable text embedders.
    std::vector<std::string> available_names() const;

    // CPU preparation: resolves the files and produces the host master (and the
    // tokenizer). An empty name takes the first embedder found.
    std::shared_ptr<ModelBase> prepare(const std::string& name);
    // True when prepare(name) will not read the disk.
    bool is_warm(const std::string& name) const;

    // The card's copy, from this stage's admitted plan.
    std::shared_ptr<LoadedTextEmbedder> get(const std::string& name, torch::Device device);

    void pin_model(const std::string& name, torch::Device device);
    bool is_pinned(const std::string& name, torch::Device device) const;

private:
    mutable std::shared_mutex meta_mu_;
    std::vector<std::filesystem::path> dirs_;
    std::unordered_set<std::string> pinned_;
    std::unordered_map<std::string, ContentKey> prepared_keys_;   // name -> last pooled key
};

TextEmbedderCache& global_text_embedder_cache();

}  // namespace foxburrow
