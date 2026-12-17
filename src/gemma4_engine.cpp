#include "foxburrow/gemma4_engine.hpp"

#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_fused.hpp"
#include "foxburrow/gemma4_gemv.hpp"
#include "foxburrow/gemma4_vision.hpp"   // kMaxSoftTokens
#include "foxburrow/gemma4_ops.hpp"
#include "foxburrow/gemma4_sample.hpp"
#include "foxburrow/vmm_space.hpp"
#include "foxburrow/plan_access.hpp"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <string_view>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace foxburrow::gemma4 {

// ---- GenerationStream ---------------------------------------------------------

std::optional<GenerationEvent> GenerationStream::next(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock lock(mu_);
    cv_.wait_until(lock, deadline, [&] { return !events_.empty() || wait_ended_; });
    wait_ended_ = false;
    if (events_.empty()) return std::nullopt;
    auto event = std::move(events_.front());
    events_.pop_front();
    return event;
}

void GenerationStream::push(GenerationEvent event) {
    {
        std::lock_guard lock(mu_);
        events_.push_back(std::move(event));
    }
    cv_.notify_one();
}

void GenerationStream::begin_wait() {
    std::lock_guard lock(mu_);
    if (waiting_.load(std::memory_order_acquire)) return;
    wait_from_ = std::chrono::steady_clock::now();
    waiting_.store(true, std::memory_order_release);
}

void GenerationStream::end_wait() {
    {
        std::lock_guard lock(mu_);
        if (!waiting_.load(std::memory_order_acquire)) return;
        waited_ += std::chrono::steady_clock::now() - wait_from_;
        waiting_.store(false, std::memory_order_release);
        wait_ended_ = true;
    }
    cv_.notify_one();
}

std::chrono::steady_clock::duration GenerationStream::waited() const {
    std::lock_guard lock(mu_);
    return waited_ + (waiting_.load(std::memory_order_acquire) ? std::chrono::steady_clock::now() - wait_from_
                                                                : std::chrono::steady_clock::duration{});
}

// ---- Engine state -------------------------------------------------------------

struct Engine::Sequence {
    int slot = -1;
    std::shared_ptr<GenerationStream> stream;
    std::vector<std::int32_t> tokens;   // the prompt, then what has been sampled
    std::int64_t prompt_len = 0;
    std::int64_t cached = 0;            // prompt tokens the prefix cache held at its admission (a resume leaves it)
    std::int64_t computed = 0;          // tokens whose KV is written
    // Tokens read as a prompt (in chunks, the last one sampled) before it
    // decodes: the prompt, or everything so far once it resumes from a park.
    std::int64_t read_to = 0;
    std::int64_t reserved_to = 0;       // tokens its KV reservation covers (grown as the reply grows)
    std::uint64_t order = 0;            // admission order: the newest is parked first
    bool may_wait = false;              // came by submit_or_wait (parked before one that did not)
    bool resumed = false;               // admitted again after a park (not parked again while it reads itself back)
    int deferred_steps = 0;             // decode steps skipped in a row for want of growth (see reserve_decodes)
    std::vector<Digest> hashes;         // chain hashes of its tokens as of its admission (extended at a park)
    std::vector<ImageSpan> images;
    std::vector<std::int64_t> image_row;   // each image's first row in image_native; -1: by reference
    std::int64_t image_end = 0;         // past the last image sent with data
    // The encodings as sent (native [image tokens, 1152], where they came:
    // the host), and their projection [.., hidden] on the card while the
    // prompt is read past them (dropped then: a reply holds no image rows on
    // the card; one resumed past its cache projects them again).
    torch::Tensor image_native;
    torch::Tensor image_embeddings;
    bool projected = false;
    SamplingParams sampling;
    std::mt19937_64 rng;
    Gemma4Tokenizer::StreamDecoder decoder;
    std::string held;                   // text kept back while it may begin a stop string
    std::int64_t generated = 0;

    // Structured output and tool calls (§5.6). MayThink: the first token may
    // open the thought channel instead of starting the answer; Thinking:
    // inside the channel, nothing is masked; On: every token is masked by the
    // grammar.
    enum class Grammar { Off, MayThink, Thinking, On } grammar = Grammar::Off;
    std::optional<xgrammar::GrammarMatcher> matcher;
    std::vector<std::int32_t> mask;     // the next token's allowed set, one bit per token
    bool masked = false;                // `mask` applies to this step's sample
    std::int64_t mask_row = -1;         // its row in the step's mask upload
    std::string grammar_error;          // the grammar failed: the request fails
    bool in_thought = false;            // inside <|channel> ... <channel|>
    std::int64_t thought_tokens = 0;    // the reply's thought tokens so far, every thought's (sampling.thinking_budget)
    std::size_t thought_from = 0;       // the thought's first token in `tokens`
    bool close_thought = false;         // the next token is the channel's end (fill_mask)
    bool end_answer = false;            // the answer repeats itself: it ends where its turn may end (fill_mask)
    std::int64_t end_answer_at = 0;     // `generated` when end_answer was set (kLoopEndGrace)
    bool called = false;                // a tool call of the answer is complete (<tool_call|> drawn)
    // DRY: this step's penalized tokens and what each logit loses (fill_dry;
    // empty: none), and how many tokens of the reply were drawn under one.
    std::vector<std::pair<std::int32_t, float>> dry;
    std::int64_t dry_steps = 0;
    // This step's draw may not open a thought (fill_mask: the reply's thinking
    // budget is spent, and no grammar's mask is there to take the token out).
    bool block_channel = false;
    std::size_t answer_from = 0;        // the answer's first token in `tokens` (past the prompt, or the thought)
    std::string cut;                    // what the engine cut short (GenerationEvent::cut)

    // Speculation (§5.7): this step's draft (read after its next token, not
    // in `tokens` until a draw agrees), and how many decode steps it drafts
    // nothing after a draft of which nothing was kept (doubling to
    // kSpeculateBackoff while drafts keep failing; none once one succeeds).
    std::vector<std::int32_t> draft;
    int draft_skip = 0, draft_penalty = 0;
    double draft_rate = 0.7;   // its share of draft tokens kept, a moving average (the chance a token is kept)
    bool ended = false;   // finished while a step in flight still names it (Engine::retired_)

    Sequence(const Gemma4Tokenizer& tok) : decoder(tok, false) {}
};

// One step's inputs, built on the host and copied to the card together.
struct Engine::StepBatch {
    torch::Tensor tokens;               // int64 [T]
    torch::Tensor positions64;          // int64 [T], for RoPE
    AttentionStep attention;            // int32 metadata + page tables
    torch::Tensor image_rows;           // int64 [I]: rows of T that take an image embedding
    torch::Tensor image_embeds;         // bf16 [I, hidden]
    torch::Tensor sample_rows;          // int64 [S]
    torch::Tensor live;                 // int32 [1] (a captured step's): its real rows, the rest padding
};

// One captured decode step for a batch bucket: replaying it runs the whole
// forward of `batch` tokens in one launch.
struct Engine::DecodeGraph {
    std::int64_t batch = 0;
    at::cuda::CUDAGraph graph;
    torch::Tensor logits;   // [batch, vocab], written by every replay
};

namespace {
// Decode steps captured per batch size (LLM_DESIGN §5.2), up to the first
// that holds every slot; past 16 a step reads each dense weight once still
// (kGemvWideTokens).
constexpr std::int64_t kGraphBuckets[] = {1, 2, 4, 8, 16, 24, 32};
constexpr std::int64_t kMaxGraphBatch = 32;
static_assert(kMaxGraphBatch <= kGemvWideTokens, "a captured decode step is one GEMV launch a projection");

// Speculation (§5.7). A draft follows the most recent earlier occurrence,
// among the last kLookupWindow tokens, of the longest suffix of the
// sequence's tokens of kMinMatch to kMaxMatch tokens; it is as long as that
// suffix, at most kMaxDraft, and only as long as it pays, measured: a draft
// row costs what the decode steps say it costs (another row of every matrix,
// its own experts, its conversation's attention: about half a one-row step
// at short context), against what a token costs in a step without drafts at
// this batch, each token's chance the reply's own record of kept drafts
// (Engine::row_ms_ by the conversation's length, plain_ms_; at 4 x 30K,
// drafts by the batch alone cost 10%, and by a short context's row cost
// 3%). No drafts past kSpeculateBatch sequences decoding.
constexpr std::int64_t kLookupWindow = 8192;
constexpr std::int64_t kMinMatch = 3, kMaxMatch = 16, kMaxDraft = 8;
// Jump-forward (§5.6): the most forced tokens taken after one sampled (the
// rest are forced again after these: a decode step stays within a graph).
constexpr std::int64_t kMaxForced = 8;
// The most rows one sequence reads in a decode step: its sampled token and
// either its draft or its forced tokens (a draft is never read under a
// grammar, and forced tokens come only from one: may_draft).
constexpr std::int64_t kMaxDecodeRows = 1 + std::max(kMaxDraft, kMaxForced);

// A spent thinking budget closes the thought at its next sentence end, or this
// many tokens past the budget (never mid-word: the 10-29 cut closed thoughts
// mid-sentence, and the answers went astray).
constexpr std::int64_t kThoughtGrace = 256;

// A reply repeating itself: its last tokens a run of one span of 1 to
// kLoopMaxPeriod tokens, over at least kLoopThoughtSpan tokens (a thought) or
// kLoopAnswerSpan (an answer: longer, so a shouted "AAAA..." or an emoji row
// is left alone) and four repeats ("¡¡¡¡...", "pink lips, pink lips, ...").
// Measured on prod 10-29..11-10: 13% of local replies thought until
// max_tokens, some of them so.
constexpr std::size_t kLoopMaxPeriod = 128;
constexpr std::size_t kLoopThoughtSpan = 64;
constexpr std::size_t kLoopAnswerSpan = 128;
// How many more tokens an answer found repeating itself may take to reach a
// place its grammar lets the turn end. One looping inside a JSON value never
// reaches it: it ran on to max_tokens and was thrown away by its reader all
// the same (prod 11-27: a Prompt Assist rewrite looping from token 1565 ran to
// 5120, 38 s, twice). Past this the reply ends as "length", cut where it is.
constexpr std::int64_t kLoopEndGrace = 64;

// Whether tokens[from..] end in such a run, over at least `min_span` tokens.
bool repeating(const std::vector<std::int32_t>& tokens, std::size_t from, std::size_t min_span) {
    const std::size_t n = tokens.size() > from ? tokens.size() - from : 0;
    const std::size_t end = tokens.size();
    for (std::size_t p = 1; p <= kLoopMaxPeriod; ++p) {
        const std::size_t span = std::max(min_span, 4 * p);
        if (span > n) break;
        bool periodic = true;
        for (std::size_t i = end - span + p; i < end; ++i) {
            if (tokens[i] != tokens[i - p]) {
                periodic = false;
                break;
            }
        }
        if (periodic) return true;
    }
    return false;
}

// Whether the token whose text is `text` (after `before`, the tokens just
// before it) ends a sentence: a line break in it, or . ! ? (closing quotes,
// brackets, asterisks and spaces after it allowed). A full stop after a short
// number ("1.", "3.5": a list's or a decimal's; a number of three digits or
// more, "in 2026.", ends), after a lone letter ("e.g.", "U.S.", but "I." ends)
// or after a common abbreviation does not.
bool ends_sentence(const std::string& before, const std::string& text) {
    if (text.find('\n') != std::string::npos) return true;
    const std::string tail = before + text;
    std::size_t i = tail.size();
    // (closers after it: ASCII ones, the UTF-8 closing quotes ” ’ » and the
    // CJK corner brackets 」 』)
    for (bool trimmed = true; trimmed && i > 0;) {
        trimmed = false;
        if (std::string_view(" \"')]*_`").find(tail[i - 1]) != std::string_view::npos) {
            --i;
            trimmed = true;
            continue;
        }
        for (const std::string_view closer : {"\xE2\x80\x9D", "\xE2\x80\x99", "\xC2\xBB", "\xE3\x80\x8D", "\xE3\x80\x8F"}) {
            if (i >= closer.size() && std::string_view(tail).substr(i - closer.size(), closer.size()) == closer) {
                i -= closer.size();
                trimmed = true;
                break;
            }
        }
    }
    if (i == 0) return false;
    // (the CJK full stop, exclamation and question marks)
    for (const std::string_view end : {"\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F"})
        if (i >= end.size() && std::string_view(tail).substr(i - end.size(), end.size()) == end) return true;
    const char c = tail[i - 1];
    if (c == '!' || c == '?') return true;
    if (c != '.') return false;
    // The word before the full stop (bytes of a UTF-8 letter count as letters).
    const auto in_word = [](char ch) {
        const auto u = static_cast<unsigned char>(ch);
        return u >= 0x80 || std::isalnum(u) != 0;
    };
    std::size_t w = i - 1;
    while (w > 0 && in_word(tail[w - 1])) --w;
    const std::string word = tail.substr(w, i - 1 - w);
    if (word.empty()) return true;   // ("..." or ". .": nothing before it to misread)
    if (std::all_of(word.begin(), word.end(), [](char ch) { return std::isdigit(static_cast<unsigned char>(ch)) != 0; }))
        return word.size() >= 3;
    if (std::isdigit(static_cast<unsigned char>(word.back()))) return false;
    if (word.size() == 1) return word == "I";
    std::string lower;
    for (const char ch : word) lower += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    for (const std::string_view abbreviation : {"etc", "vs", "mr", "mrs", "ms", "dr", "st", "approx", "eg", "ie"})
        if (lower == abbreviation) return false;
    return true;
}
constexpr std::size_t kSpeculateBatch = 8;
constexpr int kSpeculateBackoff = 64;
static_assert(std::size(kGraphBuckets) <= 8, "Engine::plain_ms_ holds a time a bucket");

// The graph bucket that holds `rows`, by index; -1 past the largest.
int bucket_index(std::int64_t rows) {
    for (std::size_t i = 0; i < std::size(kGraphBuckets); ++i)
        if (kGraphBuckets[i] >= rows) return static_cast<int>(i);
    return -1;
}

// A conversation's length class for a draft row's cost (Engine::row_ms_):
// below 4K, 8K, 16K, 32K tokens, and past.
std::size_t length_class(std::int64_t tokens) {
    std::size_t c = 0;
    for (std::int64_t edge = 4096; c < 4 && tokens >= edge; edge *= 2) ++c;
    return c;
}

// A moving average: a new measurement weighs a fifth (the first is the average).
void blend(double& average, double value) { average = average > 0 ? 0.8 * average + 0.2 * value : value; }

// The token at `pos` of the sequence's step: its own, then its draft's.
std::int32_t token_at(const std::vector<std::int32_t>& tokens, const std::vector<std::int32_t>& draft, std::int64_t pos) {
    const auto n = static_cast<std::int64_t>(tokens.size());
    return pos < n ? tokens[static_cast<std::size_t>(pos)] : draft[static_cast<std::size_t>(pos - n)];
}

// A row's logits are scaled by this float reciprocal, every group of the
// batched draw alike.
float inverse(double temperature) { return 1.f / static_cast<float>(temperature); }

// The engines a chunk's landing (a host function, launch_chunk) may name, by
// id, while their loops run. settle_lanes waits for every landing queued but
// one already running when a sticky error struck, which may outlive its
// engine: it looks the engine up here, holding this lock, which the loop's
// end takes too, so it finds a live engine or none.
std::mutex g_landing_mu;
std::unordered_map<std::uintptr_t, Engine*> g_landing_engines;
std::uintptr_t g_landing_next = 1;   // under g_landing_mu

// A landing's argument: its engine's id above, its chunk's launch number
// below. Ids run 1 to 2^24 - 1 and wrap past the live ones (the table holds
// an engine a card, so the search ends). An id comes back only after
// 16 million engine starts: a late landing of an engine gone that long
// could reach the engine holding its id again, and would pass there only
// with the same launch number modulo 2^40. A late landing of a live engine
// passes only 2^40 launches behind.
constexpr int kLandingChunkBits = 40;
constexpr std::uint64_t kLandingChunkMask = (std::uint64_t{1} << kLandingChunkBits) - 1;
constexpr std::uintptr_t kLandingIds = std::uintptr_t{1} << (64 - kLandingChunkBits);
static_assert(sizeof(std::uintptr_t) == 8, "a landing's argument packs 64 bits");
}

torch::ScalarType kv_dtype_named(const std::string& name) {
    if (name == "bf16") return torch::kBFloat16;
    if (name == "fp8_e4m3") return torch::kFloat8_e4m3fn;
    if (name == "fp8_e5m2") return torch::kFloat8_e5m2;
    throw std::invalid_argument("kv_dtype must be bf16, fp8_e4m3 or fp8_e5m2, not '" + name + "'");
}

std::int64_t kv_page_bytes(torch::ScalarType kv_dtype) {
    return kLayersPerGroup * kRegion * static_cast<std::int64_t>(c10::elementSize(kv_dtype));
}

Engine::Engine(const Weights& weights, const Gemma4Tokenizer& tokenizer, EngineConfig config)
    : w_(weights), tok_(tokenizer), config_(config),
      kv_(KvLimits{config.pages, config.slots, config.context, config.step_tokens, weights.config.window}),
      slots_(layer_slots(weights.config.global_layer)) {
    for (std::size_t id = 0; id < tok_.vocab_size(); ++id) {
        if (!tok_.is_special(static_cast<std::int32_t>(id))) continue;
        const auto bit = std::uint32_t{1} << (id % 32);
        if (!special_bits_.empty() && special_bits_.back().first == id / 32) special_bits_.back().second |= bit;
        else special_bits_.emplace_back(id / 32, bit);
    }
    const auto device = w_.final_norm.device();
    pool_ = torch::empty({config_.pages + 1, kLayersPerGroup, kRegion},
                         torch::TensorOptions().dtype(config_.kv_dtype).device(device));
    if (config_.host_tier) {
        try {
            host_ = std::make_unique<KvHostTier>(kv_, pool_);
        } catch (const std::exception& e) {
            spdlog::warn("gemma4 engine: no CPU KV tier (prefix pages the card lets go are read again): {}", e.what());
        }
    }
    sliding_inv_freq_ = ops::sliding_inv_freq(w_.config, device);
    global_inv_freq_ = ops::global_inv_freq(w_.config, device);

    // The captured steps' static inputs. Padding rows sit in row `slots` of
    // the page tables, every entry of which is the scratch page.
    table_pages_ = (config_.context + kSlidingPageTokens - 1) / kSlidingPageTokens;
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
    g_tokens_ = torch::zeros({kMaxGraphBatch}, i64);
    g_positions64_ = torch::zeros({kMaxGraphBatch}, i64);
    g_positions_ = torch::zeros({kMaxGraphBatch}, i32);
    g_rows_ = torch::full({kMaxGraphBatch}, config_.slots, i32);
    g_visible_ = torch::zeros({kMaxGraphBatch}, i32);
    g_sample_ = torch::arange(kMaxGraphBatch, i64);
    g_live_ = torch::full({1}, static_cast<std::int32_t>(kMaxGraphBatch), i32);
    const auto rows = static_cast<std::int64_t>(config_.slots) + 1;
    const auto pinned = [](torch::ScalarType type) {
        return torch::TensorOptions().dtype(type).device(torch::kCPU).pinned_memory(true);
    };
    h_tokens_ = torch::zeros({kMaxGraphBatch}, pinned(torch::kInt64));
    h_positions64_ = torch::zeros({kMaxGraphBatch}, pinned(torch::kInt64));
    h_positions_ = torch::zeros({kMaxGraphBatch}, pinned(torch::kInt32));
    h_rows_ = torch::zeros({kMaxGraphBatch}, pinned(torch::kInt32));
    h_visible_ = torch::zeros({kMaxGraphBatch}, pinned(torch::kInt32));
    h_tables_ = torch::full({kGroups, rows, table_pages_}, -1, pinned(torch::kInt32));
    for (int g = 0; g < kGroups; ++g) h_tables_[g][config_.slots].fill_(static_cast<std::int32_t>(config_.pages));
    g_tables_ = h_tables_.to(device);
    bit_shifts_ = torch::arange(32, i32);
    // DRY's breakers: a repeated run is looked for within a line and within
    // one stretch of prose, so a list's markers or a quote's opening repeat
    // freely.
    dry_breaker_.assign(tok_.vocab_size(), 0);
    dry_word_.assign(tok_.vocab_size(), 0);
    for (std::size_t id = 0; id < dry_breaker_.size(); ++id) {
        const auto token = static_cast<std::int32_t>(id);
        if (tok_.is_special(token)) {
            dry_breaker_[id] = 1;
            continue;
        }
        const auto& text = tok_.piece_text(token);
        // (a word's first token: a leading space, then something that is not one)
        if (text.size() >= 2 && text[0] == ' ' && text.find_first_not_of(' ') != std::string::npos) dry_word_[id] = 1;
        std::size_t first = 0, last = text.size();
        while (first < last && text[first] == ' ') ++first;
        while (last > first && text[last - 1] == ' ') --last;
        const auto core = std::string_view(text).substr(first, last - first);
        if (text.find('\n') != std::string::npos || core == ":" || core == "\"" || core == "*") dry_breaker_[id] = 1;
    }

    thread_ = std::thread([this] { loop(); });
    // Serve only once the decode graphs exist (or failed and are skipped).
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return captured_; });
}

Engine::~Engine() {
    {
        std::lock_guard lock(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

std::int64_t Engine::max_step_tokens() const {
    // (a chunk never cuts an image: the one its budget ends inside is read whole, at most kMaxSoftTokens - 1
    // past the budget; with no vision projection no image comes. A chunk spans sequences, each at most a
    // context: every slot's whole context is the most one can hold.)
    const std::int64_t past = w_.vision_projection.defined() ? kMaxSoftTokens - 1 : 0;
    return std::min(config_.slots * config_.context, config_.step_tokens + past);
}

std::vector<std::int64_t> Engine::image_rows(const GenerationRequest& request) {
    // Embedding rows exist only for the images that came with data, in prompt order.
    std::vector<bool> by_reference(request.images.size(), false);
    for (const auto k : request.images_by_reference) {
        if (k >= request.images.size()) throw std::invalid_argument("gemma4 engine: image reference out of range");
        by_reference[k] = true;
    }
    std::vector<std::int64_t> image_row;
    std::int64_t rows = 0;
    for (std::size_t k = 0; k < request.images.size(); ++k) {
        // (an image's span bounds a step's tokens: max_step_tokens)
        if (request.images[k].length < 1 || request.images[k].length > kMaxSoftTokens)
            throw std::invalid_argument("gemma4 engine: an image of " + std::to_string(request.images[k].length)
                                        + " soft tokens (1 to " + std::to_string(kMaxSoftTokens) + ")");
        image_row.push_back(by_reference[k] ? -1 : rows);
        if (!by_reference[k]) rows += request.images[k].length;
    }
    if (rows > 0 ? (!request.image_embeddings.defined() || request.image_embeddings.size(0) != rows)
                 : request.image_embeddings.defined() && request.image_embeddings.numel() > 0)
        throw std::invalid_argument("gemma4 engine: image embeddings do not match the images sent with data");
    return image_row;
}

std::shared_ptr<GenerationStream> Engine::failed_stream(std::int64_t prompt_tokens, const std::string& why) {
    auto stream = std::make_shared<GenerationStream>();
    GenerationEvent event;
    event.kind = GenerationEvent::Kind::Failed;
    event.error = why;
    event.prompt_tokens = prompt_tokens;
    stream->push(std::move(event));
    return stream;
}

Engine::Submitted Engine::admit_request(GenerationRequest& request, std::unique_ptr<Sequence>& out, bool may_wait,
                                        std::shared_ptr<GenerationStream> stream, const std::vector<Digest>* hashes,
                                        bool cached) {
    Submitted result;
    // (checked before admission reserves anything)
    auto image_row = image_rows(request);
    const auto max_new = std::max<std::int64_t>(1, request.sampling.max_tokens);
    auto admission = kv_.admit(request.prompt, request.images, request.images_by_reference, max_new,
                               config_.reply_reserve, hashes, cached);
    result.refusal = admission.refusal;
    result.missing_images = std::move(admission.missing_images);
    if (result.refusal != Refusal::None) return result;
    // Anything that throws from here on gives the slot and its pages back.
    try {
        // Admission promises the cache covers every image sent by reference,
        // so the engine never reads one; held here, where breaking it fails
        // this request alone rather than a step of every sequence.
        for (const auto k : request.images_by_reference)
            if (request.images[k].start + request.images[k].length > admission.cached_tokens)
                throw std::logic_error("gemma4 engine: an image by reference is not covered by the cache");

        auto s = std::make_unique<Sequence>(tok_);
        s->slot = admission.sequence;
        s->stream = stream ? std::move(stream) : std::make_shared<GenerationStream>();
        s->prompt_len = static_cast<std::int64_t>(request.prompt.size());
        s->tokens = std::move(request.prompt);
        s->cached = admission.cached_tokens;
        s->computed = admission.cached_tokens;
        s->read_to = s->prompt_len;
        s->reserved_to = s->prompt_len + std::min(max_new, config_.reply_reserve);
        s->order = next_order_.fetch_add(1, std::memory_order_relaxed);
        s->may_wait = may_wait;
        s->images = std::move(request.images);
        s->image_row = std::move(image_row);
        for (std::size_t k = 0; k < s->images.size(); ++k)
            if (s->image_row[k] >= 0) s->image_end = std::max(s->image_end, s->images[k].start + s->images[k].length);
        s->image_native = std::move(request.image_embeddings);
        s->sampling = std::move(request.sampling);
        s->sampling.max_tokens = max_new;
        s->rng.seed(s->sampling.seed ? *s->sampling.seed : std::random_device{}());
        if (request.constraint) {
            const auto& c = *request.constraint;
            s->matcher.emplace(c.grammar, std::vector<int>(c.stop_tokens.begin(), c.stop_tokens.end()));
            s->mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), 0);
            s->grammar = c.thought_first ? Sequence::Grammar::MayThink : Sequence::Grammar::On;
        }
        result.stream = s->stream;
        result.cached_tokens = s->cached;
        out = std::move(s);
    } catch (...) {
        kv_.release(admission.sequence);
        throw;
    }
    return result;
}

Engine::Submitted Engine::submit(GenerationRequest request) {
    std::unique_ptr<Sequence> s;
    auto result = admit_request(request, s, false);
    if (s) {
        std::unique_lock lock(mu_);
        if (stopping_) {
            // (the loop has ended or is ending: nothing would run it)
            lock.unlock();
            kv_.release(s->slot);
            result.stream = failed_stream(s->prompt_len, "the LLM engine stopped");
            return result;
        }
        incoming_.push_back(std::move(s));
        lock.unlock();
        cv_.notify_all();
    }
    return result;
}

Engine::Submitted Engine::submit_or_wait(GenerationRequest request) {
    (void)image_rows(request);   // a bad request is refused now, not at its turn
    // (hashed before the queue's lock, which the engine thread takes)
    std::vector<Digest> hashes = chain_hashes(request.prompt, request.images);
    const auto max_new = std::max<std::int64_t>(1, request.sampling.max_tokens);
    std::unique_lock queue(waiting_mu_);
    if (closed_) {
        Submitted result;
        result.stream = failed_stream(static_cast<std::int64_t>(request.prompt.size()), "the LLM engine stopped");
        return result;
    }
    if (waiting_.empty() && !parking_) {
        // Nobody waiting: in now if it fits.
        std::unique_ptr<Sequence> s;
        auto result = admit_request(request, s, true, nullptr, &hashes);
        if (s) {
            s->hashes = std::move(hashes);   // (kept for a park)
            std::unique_lock lock(mu_);
            if (stopping_) {
                lock.unlock();
                kv_.release(s->slot);
                result.stream = failed_stream(s->prompt_len, "the LLM engine stopped");
                return result;
            }
            incoming_.push_back(std::move(s));
            lock.unlock();
            cv_.notify_all();
            return result;
        }
        if (result.refusal != Refusal::Slots && result.refusal != Refusal::Pages) return result;
    } else {
        // Others waiting: it joins them (the engine thread's next look takes
        // every one that fits, oldest first), refused now only for what no
        // wait would mend.
        auto check = kv_.check(request.prompt, request.images, request.images_by_reference, max_new, &hashes);
        if (check.refusal != Refusal::None) {
            Submitted result;
            result.refusal = check.refusal;
            result.missing_images = std::move(check.missing_images);
            return result;
        }
    }
    Submitted result;
    result.stream = std::make_shared<GenerationStream>();
    result.stream->begin_wait();
    waiting_.push_back({std::move(request), result.stream, std::move(hashes), nullptr});
    ++enqueued_;
    {
        // (under mu_: the engine thread reads it in its sleep's condition)
        std::lock_guard lock(mu_);
        waiting_count_.store(waiting_.size(), std::memory_order_release);
    }
    queue.unlock();
    cv_.notify_all();
    return result;
}

void Engine::fail_stream(GenerationStream& stream, std::int64_t prompt, std::int64_t cached, std::int64_t generated,
                         const std::string& why) {
    stream.end_wait();
    GenerationEvent event;
    event.kind = GenerationEvent::Kind::Failed;
    event.error = why;
    event.prompt_tokens = prompt;
    event.cached_tokens = cached;
    event.completion_tokens = generated;
    stream.push(std::move(event));
}

void Engine::fail_waiter(const Waiting& w, const std::string& why) {
    if (w.parked)
        fail_stream(*w.stream, w.parked->prompt_len, w.parked->cached, w.parked->generated, why);
    else
        fail_stream(*w.stream, static_cast<std::int64_t>(w.request.prompt.size()), 0, 0, why);
}

Engine::Submitted Engine::readmit(Sequence& s, const std::vector<Digest>& hashes, bool cached) {
    std::vector<std::size_t> by_reference;
    for (std::size_t k = 0; k < s.images.size(); ++k)
        if (s.image_row[k] < 0) by_reference.push_back(k);
    // Its whole length is still at most its prompt and max_tokens.
    const auto left = std::max<std::int64_t>(1, s.sampling.max_tokens - s.generated);
    auto admission = kv_.admit(s.tokens, s.images, by_reference, left, config_.reply_reserve, &hashes, cached);
    Submitted result;
    result.refusal = admission.refusal;
    result.missing_images = std::move(admission.missing_images);
    if (result.refusal != Refusal::None) return result;
    const auto n = static_cast<std::int64_t>(s.tokens.size());
    s.slot = admission.sequence;
    s.computed = admission.cached_tokens;
    s.read_to = n;
    s.resumed = true;
    s.deferred_steps = 0;   // (a new life: skips counted toward its bound from none)
    s.reserved_to = n + std::min(left, config_.reply_reserve);
    // (its order stays: resumed, it is no newer than it was)
    return result;
}

void Engine::admit_waiting() {
    if (waiting_count_.load(std::memory_order_acquire) == 0) return;
    std::lock_guard queue(waiting_mu_);
    const auto store_count = [&] {
        std::lock_guard lock(mu_);
        waiting_count_.store(waiting_.size(), std::memory_order_release);
    };
    // Clients that left go first, wherever they wait (nothing to tell them;
    // a parked sequence's slot and pages are back already).
    waiting_.erase(std::remove_if(waiting_.begin(), waiting_.end(),
                                  [](const Waiting& w) { return w.stream->cancelled(); }),
                   waiting_.end());
    const auto now = std::chrono::steady_clock::now();
    if (!running_.empty() && ended_ == tried_ended_ && enqueued_ == tried_enqueued_ && now - tried_at_ < kWaitRetry) {
        store_count();
        return;
    }
    tried_ended_ = ended_;
    tried_enqueued_ = enqueued_;
    tried_at_ = now;
    running_.reserve(running_.size() + waiting_.size());   // (so an admission's push cannot throw)
    for (auto it = waiting_.begin(); it != waiting_.end();) {
        std::unique_ptr<Sequence> s;
        Submitted result;
        const auto admit = [&](bool cached) {
            return it->parked ? readmit(*it->parked, it->hashes, cached)
                              : admit_request(it->request, s, true, it->stream, &it->hashes, cached);
        };
        // (read whole, an image sent by reference has nothing to come from)
        const bool by_reference = it->parked
            ? std::any_of(it->parked->image_row.begin(), it->parked->image_row.end(), [](std::int64_t r) { return r < 0; })
            : !it->request.images_by_reference.empty();
        try {
            result = admit(true);
            // A cached prefix pins its window's pages beside the sliding
            // budget; read whole, those pages are room. A parked reply takes
            // that (a whole re-read, as vLLM's recompute) whenever it would
            // otherwise wait, so traffic that keeps the card busy cannot keep
            // it out; a request, when nothing else is live (Capacity, judged
            // cold, said it fits).
            if (result.refusal == Refusal::Pages && !by_reference && (it->parked || kv_.stats().live == 0))
                result = admit(false);
        } catch (const std::exception& e) {
            fail_waiter(*it, e.what());
            it = waiting_.erase(it);
            continue;
        }
        if (result.refusal == Refusal::None) {
            if (it->parked) s = std::move(it->parked);
            s->hashes = std::move(it->hashes);   // (kept for a park)
            it->stream->end_wait();
            running_.push_back(std::move(s));
            it = waiting_.erase(it);
            continue;
        }
        if (result.refusal == Refusal::Slots) break;   // no slot for anyone behind it either
        if (result.refusal == Refusal::Pages) {
            if (kv_.stats().live == 0) {
                // (refused with nothing else live and not to be read whole:
                // a parked reply whose images came by reference can only be
                // sent again with them)
                fail_waiter(*it, it->parked && by_reference
                                     ? "this reply was parked and cannot resume: its images were sent by reference; "
                                       "send the request again with them"
                                     : "the card's KV cache cannot hold this request");
                it = waiting_.erase(it);
                continue;
            }
            // A parked reply is not passed by a request that came later (it
            // would wait while they took the room it needs: vLLM likewise
            // takes nothing new while a preempted request waits); a request
            // is, by a smaller one behind it.
            if (it->parked) break;
            ++it;
            continue;
        }
        // (Context and Capacity were refused before it waited; an image sent
        // by reference may have left the cache while it did.)
        fail_waiter(*it, result.refusal == Refusal::ImageMissing
                             ? "an image sent by reference left this card's cache while the request waited; send it again"
                             : std::string("refused after waiting: ") + to_string(result.refusal));
        it = waiting_.erase(it);
    }
    store_count();
}

void Engine::reserve_decodes() {
    std::vector<Sequence*> live;
    for (const auto& s : running_)
        if (!s->stream->cancelled()) live.push_back(s.get());
    std::sort(live.begin(), live.end(), [](const Sequence* a, const Sequence* b) { return a->order < b->order; });
    std::vector<Sequence*> parked;
    parked.reserve(live.size());
    const auto is_parked = [&](const Sequence* s) { return std::find(parked.begin(), parked.end(), s) != parked.end(); };
    // parking_ is cleared however this ends (a throw included: set, it would
    // keep every request off submit_or_wait's direct path).
    struct ClearParking {
        Engine& engine;
        bool set = false;
        ~ClearParking() {
            if (!set) return;
            std::lock_guard queue(engine.waiting_mu_);
            engine.parking_ = false;
        }
    } clear_parking{*this};
    for (auto* s : live) {
        // (its next step reads every token it has not read: its last, and
        // any its grammar forced after it; a draft is made within what is
        // reserved, after this)
        const auto end = static_cast<std::int64_t>(s->tokens.size());
        if (is_parked(s) || s->computed < s->read_to || end <= s->reserved_to) continue;
        const auto target = std::min(s->prompt_len + s->sampling.max_tokens, end + config_.reply_reserve);
        // Which of two goes first: the one that came to wait (the bot's
        // last), then the newer.
        const auto parks_before = [](const Sequence* a, const Sequence* b) {
            return a->may_wait != b->may_wait ? a->may_wait : a->order > b->order;
        };
        bool deferred = false, parked_for_it = false;
        while (!kv_.grow(s->slot, target)) {
            // The first to park by that order, never one whose chunk the card
            // is reading, nor one reading itself back after a resume (parked
            // again before it decodes, it would be read again without end);
            // the sequence itself at worst (it decodes: no chunk of its is in
            // flight).
            Sequence* victim = nullptr;
            bool rereading_first = false;   // one reading itself back that would park before it
            for (auto* c : live) {
                if (is_parked(c)) continue;
                // (one reading itself back counts whether or not its chunk
                // is the one in flight)
                if (c->resumed && c->computed < c->read_to) {
                    rereading_first = rereading_first || parks_before(c, s);
                    continue;
                }
                if (in_chunk(c)) continue;
                if (!victim || parks_before(c, victim)) victim = c;
            }
            if (!victim) victim = s;
            // Only itself to park while ones that would park before it read
            // themselves back: it skips this step's decode instead (they are
            // read in a few steps, then parkable), unless others were parked
            // for it already this pass (it parks too: skipping would not keep
            // their room for it, which goes to the queue's front, them, in
            // this same pass) or it has waited kMaxDeferredSteps in a row (a
            // read that cannot go on must not hold it). The count resets when
            // it grows or resumes.
            if (victim == s && rereading_first && !parked_for_it && s->deferred_steps < kMaxDeferredSteps) {
                deferred = true;
                ++s->deferred_steps;
                break;
            }
            parked_for_it = true;
            // Its hashes brought up to its tokens before anything is let go
            // (what throws past this point leaves it running, its slot held).
            extend_chain_hashes(victim->hashes, victim->tokens, victim->images);
            if (parked.empty()) {
                // (a request coming before its reply is in the queue joins
                // the queue, behind it, rather than taking its room)
                std::lock_guard queue(waiting_mu_);
                parking_ = true;
                clear_parking.set = true;
            }
            // (its pages are room now: the card is done with them, the step
            // before delivered, its draw waited on, none in flight while
            // this runs, nor any chunk of its; the window it resumes at stays warm)
            kv_.release(victim->slot, true);
            victim->slot = -1;
            ++ended_;
            parked.push_back(victim);
            if (victim == s) break;
        }
        if (!is_parked(s) && !deferred) {
            s->reserved_to = target;
            s->deferred_steps = 0;
        }
    }
    if (parked.empty()) return;
    // Out of the running (the room reserved; should anything still throw,
    // the ones moved out so far are failed, the rest, still running with no
    // slot, by the step's failure path).
    std::vector<Waiting> entries;
    entries.reserve(parked.size());
    try {
        for (auto* p : parked) {
            const auto found = std::find_if(running_.begin(), running_.end(),
                                            [&](const std::unique_ptr<Sequence>& s) { return s.get() == p; });
            Waiting w;
            w.stream = (*found)->stream;
            w.parked = std::move(*found);
            running_.erase(found);
            w.hashes = std::move(w.parked->hashes);
            entries.push_back(std::move(w));
            parks_.fetch_add(1, std::memory_order_relaxed);
            // (one admitted this pass and parked before it ran is not news)
            if (entries.back().parked->generated > 0)
                spdlog::info("gemma4 engine: the KV pool is full: a reply parked at {} tokens until room frees",
                             entries.back().parked->tokens.size());
            entries.back().stream->begin_wait();
        }
    } catch (const std::exception& e) {
        for (const auto& w : entries) {
            try {
                fail_waiter(w, std::string("parked and not queued: ") + e.what());
            } catch (...) {
                // (nothing more to tell it with)
            }
        }
        throw;
    }
    // Into the queue, in front of the requests (oldest parked first): each
    // resumes from what the prefix cache keeps of it, with its sampling,
    // grammar and stop state as they were. One the queue cannot take (no
    // memory) is failed, not lost.
    std::lock_guard queue(waiting_mu_);
    for (auto& w : entries) {
        // (what the failure needs, taken before the entry moves)
        const auto stream = w.stream;
        const auto prompt = w.parked->prompt_len, cached = w.parked->cached, generated = w.parked->generated;
        try {
            auto at = std::find_if(waiting_.begin(), waiting_.end(), [&](const Waiting& other) {
                return !other.parked || other.parked->order > w.parked->order;
            });
            waiting_.insert(at, std::move(w));
            ++enqueued_;
        } catch (const std::exception& e) {
            try {
                fail_stream(*stream, prompt, cached, generated, std::string("parked and not queued: ") + e.what());
            } catch (...) {
                // (nothing more to tell it with; the next entries still go)
            }
        }
    }
    parking_ = false;
    clear_parking.set = false;
    std::lock_guard lock(mu_);
    waiting_count_.store(waiting_.size(), std::memory_order_release);
}

void Engine::fail_waiting(const std::string& why) {
    std::lock_guard queue(waiting_mu_);
    closed_ = true;
    for (const auto& w : waiting_) fail_waiter(w, why);
    waiting_.clear();
    std::lock_guard lock(mu_);
    waiting_count_.store(0, std::memory_order_release);
}

std::vector<Engine::Submitted> Engine::submit_all(std::vector<GenerationRequest> requests) {
    std::vector<Submitted> results;
    std::vector<std::unique_ptr<Sequence>> admitted;
    try {
        for (auto& r : requests) {
            std::unique_ptr<Sequence> s;
            results.push_back(admit_request(r, s, false));
            if (s) admitted.push_back(std::move(s));
        }
    } catch (...) {
        // A bad request fails the call: the ones admitted before it give back
        // their slots and pages.
        for (const auto& s : admitted) kv_.release(s->slot);
        throw;
    }
    {
        std::lock_guard lock(mu_);
        for (auto& s : admitted) incoming_.push_back(std::move(s));
    }
    cv_.notify_all();
    return results;
}

void Engine::loop() {
    const auto device = w_.final_norm.device();
    // cudaSetDevice must precede CUDAGuard on a fresh thread: the guard's
    // device query otherwise probes for a context this thread does not have.
    C10_CUDA_CHECK(cudaSetDevice(device.index()));
    const c10::cuda::CUDAGuard guard(device);
    auto make_lane = [&](Lane& lane, bool high) {
        lane.main = c10::cuda::getStreamFromPool(high, device.index());
        lane.experts = c10::cuda::getStreamFromPool(high, device.index());
        lane.fork.clear();
        lane.join.clear();
        for (std::size_t l = 0; l < w_.layers.size(); ++l) {
            lane.fork.emplace_back(cudaEventDisableTiming);
            lane.join.emplace_back(cudaEventDisableTiming);
        }
    };
    make_lane(decode_lane_, true);
    make_lane(prompt_lane_, false);
    {
        // (made once at their largest, so no step asks the allocator for a size of its own; counted in the
        // working set the service measures, as the per-step buffers' peaks were)
        const auto& c = w_.config;
        const auto experts_for = [&](Lane& lane, std::int64_t rows) {
            if (rows <= kGemvChunkTokens || !int4_experts_grouped_fits(c.hidden, c.expert_intermediate)) return;
            const c10::cuda::CUDAStreamGuard on_lane(*lane.main);
            lane.expert_pairs = expert_scratch(rows * c.top_k, c.hidden, c.expert_intermediate, device);
        };
        // Both lanes form prompt keys: a decode step's part of drafts or forced
        // tokens spans up to three global query tiles (kMaxDecodeRows), each of
        // which would otherwise form its context's keys again. At most a
        // context's keys a step (attach_prompt_keys keeps those that gain most).
        for (Lane* lane : {&prompt_lane_, &decode_lane_}) {
            const c10::cuda::CUDAStreamGuard on_lane(*lane->main);
            lane->prompt_keys = prompt_key_scratch(config_.context, device);
        }
        experts_for(prompt_lane_, max_step_tokens());
        experts_for(decode_lane_, config_.slots * kMaxDecodeRows);
    }
    const c10::cuda::CUDAStreamGuard stream_guard(*decode_lane_.main);
    torch::NoGradGuard no_grad;
    try {
        capture_graphs();
    } catch (const std::exception& e) {
        graphs_.clear();
        spdlog::error("gemma4 engine: decode graphs not captured, decoding without them: {}", e.what());
    }
    if (config_.measure) {
        try {
            run_largest_steps();
        } catch (const std::exception& e) {
            measure_failure_ = e.what();
            settle_lanes();
        }
    }
    {
        std::lock_guard lock(mu_);
        captured_ = true;
    }
    cv_.notify_all();
    if (config_.measure) return;   // (a probe serves nothing)
    // Named to the chunks' landings while this loop can queue them, and until
    // it has settled the lanes at its end.
    {
        std::lock_guard live(g_landing_mu);
        do {
            landing_id_ = g_landing_next;
            g_landing_next = g_landing_next % (kLandingIds - 1) + 1;
        } while (g_landing_engines.count(landing_id_) != 0);
        g_landing_engines.emplace(landing_id_, this);
    }
    struct Unregister {
        std::uintptr_t id;
        ~Unregister() {
            std::lock_guard live(g_landing_mu);
            g_landing_engines.erase(id);
        }
    } const unregister{landing_id_};
    for (;;) {
        {
            std::unique_lock lock(mu_);
            // (a step in flight whose replies all ended meanwhile is still delivered)
            cv_.wait(lock, [&] {
                return stopping_ || !incoming_.empty() || !running_.empty() || inflight_
                    || waiting_count_.load(std::memory_order_acquire) > 0;
            });
            if (stopping_) break;
            for (auto& s : incoming_) running_.push_back(std::move(s));
            incoming_.clear();
        }
        try {
            // (with something running, the step looks at the queue itself,
            // after funding the running replies' growth)
            if (running_.empty()) admit_waiting();
            if (!step()) {
                // Nothing could be funded this step (every chunk waits on the
                // shared reserve another sequence's chunk holds): look again
                // shortly rather than spinning.
                std::unique_lock lock(mu_);
                cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
        } catch (const std::exception& e) {
            // A failed step fails every sequence in it; the card stays up.
            // (Both lanes end first: what either queued, a chunk half
            // launched included, still writes pages that go back here.)
            spdlog::error("gemma4 engine: step failed: {}", e.what());
            settle_lanes();
            // (the step in flight fails with the rest; the ended replies it
            // named had their slots back and their ends told)
            inflight_.reset();
            retired_.clear();
            // (a copy that failed on the card, not in its call, would leave
            // the page-table mirror saying the card has rows it may not: every
            // row is sent again at the next replay)
            h_tables_.narrow(1, 0, config_.slots).fill_(-2);   // (the padding row's never changes)
            // (one a failed park let go of holds no slot: slot -1)
            for (auto& s : running_) {
                fail_stream(*s->stream, s->prompt_len, s->cached, s->generated, e.what());
                if (s->slot < 0) continue;   // (its end counted when it was let go)
                kv_.release(s->slot);
                ++ended_;
            }
            running_.clear();
        }
    }
    settle_lanes();
    inflight_.reset();
    retired_.clear();
    for (auto& s : running_)
        if (s->slot >= 0) kv_.release(s->slot);
    running_.clear();
    fail_waiting("the LLM engine stopped");
}

bool Engine::in_chunk(const Sequence* s) const {
    if (!chunk_) return false;
    return std::any_of(chunk_->parts.begin(), chunk_->parts.end(), [&](const Part& p) { return p.s == s; });
}

void Engine::settle_lanes() {
    std::string failed;   // (a sticky error fails every stream alike: said once)
    for (const auto* lane : {&decode_lane_, &prompt_lane_})
        for (const auto& stream : {lane->main, lane->experts}) {
            if (!stream) continue;
            try {
                stream->synchronize();
            } catch (const std::exception& e) {
                // (the card's error, sticky: nothing more runs on it to write the pages)
                if (failed.empty()) failed = e.what();
            }
        }
    if (!failed.empty()) spdlog::error("gemma4 engine: a lane failed: {}", failed);
    chunk_.reset();
    // Every landing queued has run by now, except after a sticky error,
    // when none still queued runs (one already running may, and is held to
    // the launches): the counts agree again either way.
    std::lock_guard lock(mu_);
    chunks_landed_ = chunks_launched_;
}

void Engine::launch_chunk(std::vector<Part> parts) {
    const c10::cuda::CUDAStreamGuard on_prompt(*prompt_lane_.main);
    // After every decode step queued so far: a page a decode released (or
    // let go as its sequence went on, while a step in flight still reads
    // it) may be among the chunk's, and a page a decode committed before
    // the card was through it may be shared into the chunk's sequence by
    // its admission.
    decoded_.block(*prompt_lane_.main);
    Chunk chunk{std::move(parts), torch::Tensor(), at::cuda::CUDAEvent(cudaEventDisableTiming)};
    chunk.logits = forward(build_batch(chunk.parts, prompt_lane_), prompt_lane_);
    chunk.done.record(*prompt_lane_.main);
    // Wakes the engine thread once the card is through the chunk (a host
    // function: no CUDA call in it). Counted as launched before it is queued,
    // so it never lands ahead of its count; one that fails to queue fails the
    // step, whose settle_lanes makes the counts agree. It carries its chunk's
    // launch number and counts only while that is the latest launch, the
    // chunk in flight: one of a chunk before that settle_lanes did not wait
    // for (already running when a sticky error struck) cannot pass for a
    // later chunk's. It finds its engine by id (g_landing_engines).
    std::uint64_t launch;
    {
        std::lock_guard lock(mu_);
        launch = ++chunks_launched_;
    }
    const auto argument = (static_cast<std::uint64_t>(landing_id_) << kLandingChunkBits) | (launch & kLandingChunkMask);
    C10_CUDA_CHECK(cudaLaunchHostFunc(
        prompt_lane_.main->stream(),
        [](void* packed) {
            const auto value = reinterpret_cast<std::uintptr_t>(packed);
            const std::lock_guard live(g_landing_mu);
            const auto found = g_landing_engines.find(value >> kLandingChunkBits);
            if (found == g_landing_engines.end()) return;
            Engine* self = found->second;
            {
                std::lock_guard lock(self->mu_);
                if ((value & kLandingChunkMask) == (self->chunks_launched_ & kLandingChunkMask))
                    self->chunks_landed_ = self->chunks_launched_;
            }
            self->cv_.notify_all();
        },
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(argument))));
    chunk_ = std::move(chunk);
}

void Engine::finish_chunk() {
    const c10::cuda::CUDAStreamGuard on_prompt(*prompt_lane_.main);
    auto chunk = std::move(*chunk_);
    chunk_.reset();
    sample(chunk.parts, chunk.logits);
}

bool Engine::step() {
    bool worked = false;
    // The decode step in flight (§5.1), delivered: the next launched first
    // from its tokens on the card when the same replies simply go on, which
    // then runs while the rest of this pass (its delivery, the chunks, the
    // queue) is done on the host.
    if (inflight_) {
        auto launched = std::move(*inflight_);
        inflight_.reset();
        deliver(std::move(launched));
        worked = true;
    }

    // Clients that left: free their sequences now (one whose prompt chunk is
    // in flight once the chunk is done: the card still writes its pages; one
    // a decode step in flight names once that step is delivered).
    std::erase_if(running_, [&](const std::unique_ptr<Sequence>& s) {
        if (!s->stream->cancelled() || in_chunk(s.get()) || in_inflight(s.get())) return false;
        kv_.release(s->slot);
        ++ended_;
        return true;
    });
    if (running_.empty()) return worked;

    // The chunk in flight, done: its tokens in, its last chunks' first tokens out.
    if (chunk_ && chunk_->done.query()) {
        finish_chunk();
        worked = true;
    }

    // While a chained step runs, the decodes wait for it (it is every reply
    // decoding; their growth was funded as it was launched); the queue is
    // still looked at (what it admits reads its prompt first) and the
    // prompts are read.
    if (inflight_) {
        admit_waiting();
        launch_prompt_chunk(worked);
        return worked;
    }

    // The decodes' reservations past their next token (parking the newest
    // while the pool cannot fund them), then the waiting requests and parked
    // replies the room left takes: growth first, so one admitted is not
    // parked in the pass that admits it (a later pass's growth may park it,
    // the newest, before its prompt is read).
    reserve_decodes();
    admit_waiting();

    // Every decode on the decode lane (high priority), one token each: a
    // prompt chunk in flight beside it slows the step, never holds it.
    // Captured graphs up to the largest bucket, eagerly beyond.
    // A decode reads every token of its sequence not yet read (its last, and
    // any its grammar forced after it), sampled after the last; with a draft
    // (speculation, at a small batch only, within its reservation and the
    // largest graph), the draft's tokens too, every row sampled.
    std::vector<Sequence*> decoding;
    for (auto& s : running_) {
        s->draft.clear();
        // (one whose next tokens are not reserved waits a step: deferred by
        // reserve_decodes while newer replies read themselves back)
        if (s->computed < s->read_to || s->stream->cancelled()
            || static_cast<std::int64_t>(s->tokens.size()) > s->reserved_to)
            continue;
        decoding.push_back(s.get());
    }
    std::int64_t rows = 0;
    for (const auto* s : decoding) rows += static_cast<std::int64_t>(s->tokens.size()) - s->computed;
    const std::int64_t graph_rows = graphs_.empty() ? 0 : graphs_.back()->batch;
    const auto plain_rows = rows;
    // What a token costs in a step of these rows without drafts, and a draft
    // row on top (0: not measured yet, and drafts are read to measure it).
    const auto plain_bucket = bucket_index(plain_rows);
    const double token_ms = plain_bucket >= 0 && !decoding.empty()
                                ? plain_ms_[static_cast<std::size_t>(plain_bucket)] / static_cast<double>(decoding.size())
                                : 0;
    std::vector<Part> decodes;
    for (auto* s : decoding) {
        const auto from = s->computed, end = static_cast<std::int64_t>(s->tokens.size());
        const auto& p = s->sampling;
        const bool drafts = may_draft(*s, decoding.size());
        if (drafts && s->draft_skip > 0) {
            --s->draft_skip;
        } else if (drafts) {
            // (room: its reservation, its token budget past the token this
            // step samples, the context, and the largest graph's rows)
            const auto room = std::min({s->reserved_to - end, p.max_tokens - s->generated - 1,
                                        config_.context - end, graph_rows - rows});
            if (room > 0) s->draft = propose_draft(*s, room);
            s->draft.resize(draft_pays(*s, s->draft.size(), token_ms));
        }
        const auto drafted = static_cast<std::int64_t>(s->draft.size());
        if (drafted > 0 && kv_.prepare(s->slot, from, end + drafted)) {
            rows += drafted;
            decodes.push_back({s, from, end + drafted, true, drafted + 1});
            continue;
        }
        s->draft.clear();
        if (!kv_.prepare(s->slot, from, end)) continue;
        decodes.push_back({s, from, end, true});
    }
    if (!decodes.empty()) {
        std::int64_t step_rows = 0;
        for (const auto& d : decodes) step_rows += d.to - d.from;
        const bool graphed = !graphs_.empty() && step_rows <= graph_rows;
        // An eager decode's working set is a step's, as a chunk's is: the
        // two never run at once (the KV pool leaves room for one step's).
        // The chunk's freed blocks stay cached for its own stream, but on
        // this card the allocator is torch's own, which releases every
        // stream's cached blocks and tries again before it reports a card
        // out of memory. The cost: past the largest graph (every slot,
        // normally), chunks and decodes alternate as they did in one step,
        // without the lanes' overlap.
        if (!graphed && chunk_) {
            chunk_->done.synchronize();
            finish_chunk();
        }
        // (timed for speculation: a graphed step with no chunk beside it,
        // from its launch to its draw on the host; the next step's launch,
        // when one is chained, runs meanwhile, while the card is busy)
        const bool timed = graphed && !chunk_;
        const auto t0 = std::chrono::steady_clock::now();
        const auto logits = graphed ? replay(decodes) : forward(build_batch(decodes, decode_lane_), decode_lane_);
        decoded_.record(*decode_lane_.main);
        auto launched = launch_sample(decodes, logits);
        launched.graphed = graphed;
        const auto ready = deliver(std::move(launched));
        // (a draft row's cost is measured only where every drafting
        // conversation is of one length class: a mixed step's average would
        // credit one class with another's rows)
        std::int64_t draft_rows = 0;
        std::optional<std::size_t> draft_class;
        bool one_class = true;
        for (const auto& d : decodes)
            if (d.sampled > 1) {
                draft_rows += d.sampled - 1;
                const auto c = length_class(d.from);
                one_class = one_class && (!draft_class || *draft_class == c);
                draft_class = c;
            }
        if (const auto bucket = bucket_index(step_rows - draft_rows); timed && bucket >= 0) {
            const double ms = std::chrono::duration<double, std::milli>(ready - t0).count();
            auto& plain = plain_ms_[static_cast<std::size_t>(bucket)];
            if (draft_rows == 0) blend(plain, ms);
            else if (plain > 0 && one_class && draft_class)
                blend(row_ms_[*draft_class], std::max(0.0, ms - plain) / static_cast<double>(draft_rows));
        }
        worked = true;
    }
    launch_prompt_chunk(worked);
    // Nothing to decode while a chunk runs: sleep until it lands (the host
    // function launch_chunk queued after it wakes this thread), the engine
    // ends or a request arrives (a deep chunk takes hundreds of
    // milliseconds). (Polled every millisecond, a 30K read's 15 chunks each
    // started up to a millisecond late.)
    if (!worked && chunk_) {
        std::unique_lock lock(mu_);
        cv_.wait_for(lock, std::chrono::milliseconds(100),
                     [&] { return stopping_ || !incoming_.empty() || chunks_landed_ == chunks_launched_; });
        return true;
    }
    return worked;
}

void Engine::launch_prompt_chunk(bool& worked) {
    // A new prompt chunk when none is in flight: prompt reads (a resumed
    // sequence's included: what the cache no longer held of it) within the
    // step budget, never splitting an image (one a read is inside goes
    // whole, past the budget if it must, and ends the chunk), the one with
    // the least left to read first but for a passed-over oldest (below; ties
    // in admission order: Sequence::order, which a resumed sequence keeps).
    // (In admission order alone, a cached conversation's tail of a few
    // hundred tokens waited behind a cold read admitted before it: at 8x
    // prod's busiest 15 minutes six waited for one 60K read, up to 16 s,
    // 2026-10-18; first those the budget ended, 7aaad08c, a tail of 2,176
    // still waited for it, 18.7 s.) A chunk that served another ahead
    // of the oldest read, not finishing it, is followed by chunks that offer
    // the oldest the budget first, the rest still shortest first, until one
    // serves it (one the pool cannot fund for it keeps them so, and the
    // others are taken shortest first meanwhile), so reads arriving without
    // end hold the oldest to every other chunk it can be funded in at worst
    // (each read becomes the oldest in turn).
    // Pages admissions took from RAM are on the card first (only a chunk
    // reads a prefix: a sequence decodes only once its prompt is read),
    // copied once the decodes queued are past them (a page a decode step in
    // flight still reads, let go as its sequence went on or ended, may be
    // among those taken for them).
    if (!chunk_) {
        if (host_) host_->restore(decoded_);
        // The reads in admission order (running_ is not: a resumed sequence
        // goes to its end), then shortest left first: all of them, or, while
        // the read a chunk passed over is still the oldest, all but it, which
        // comes first.
        std::vector<Sequence*> reads;
        for (const auto& s : running_)
            if (s->computed < s->read_to && !s->stream->cancelled()) reads.push_back(s.get());
        std::sort(reads.begin(), reads.end(), [](const Sequence* a, const Sequence* b) { return a->order < b->order; });
        const Sequence* oldest = reads.empty() ? nullptr : reads.front();
        const bool claim = oldest && passed_over_ == oldest->order;
        if (oldest)
            std::stable_sort(reads.begin() + (claim ? 1 : 0), reads.end(), [](const Sequence* a, const Sequence* b) {
                return a->read_to - a->computed < b->read_to - b->computed;
            });
        std::vector<Part> chunks;
        std::int64_t budget = config_.step_tokens;
        for (auto* s : reads) {
            if (budget <= 0) break;
            const auto from = s->computed;
            auto to = std::min(s->read_to, from + budget);
            for (const auto& image : s->images) {
                const auto a = image.start, b = image.start + image.length;
                if (to > a && to < b) to = (a > from) ? a : b;
            }
            while (to > from && !kv_.prepare(s->slot, from, to)) {
                auto shorter = from + (to - from) / 2;
                for (const auto& image : s->images) {
                    const auto a = image.start, b = image.start + image.length;
                    if (shorter > a && shorter < b) shorter = (a > from) ? a : from;
                }
                to = shorter;
            }
            if (to <= from) continue;
            chunks.push_back({s, from, to, to == s->read_to});
            budget -= to - from;
        }
        // (the oldest read neither first in the chunk nor finished by it is
        // passed over; offered first, it stays so until a chunk serves it;
        // a claim whose read is no longer the oldest, gone or parked, lapses)
        const auto at = std::find_if(chunks.begin(), chunks.end(), [&](const Part& p) { return p.s == oldest; });
        const bool served = at != chunks.end();
        if (!oldest)
            passed_over_.reset();
        else if (claim ? !served : (at != chunks.begin() && !(served && at->to == oldest->read_to)))
            passed_over_ = oldest->order;
        else
            passed_over_.reset();
        if (!chunks.empty()) {
            launch_chunk(std::move(chunks));
            worked = true;
        }
    }
}

void Engine::sample(const std::vector<Part>& parts, const torch::Tensor& logits) {
    auto step = launch_sample(parts, logits);
    finish_sample(step, nullptr);
}

bool Engine::in_inflight(const Sequence* s) const {
    return inflight_ && std::any_of(inflight_->parts.begin(), inflight_->parts.end(), [&](const Part& p) { return p.s == s; });
}

bool Engine::may_draft(const Sequence& s, std::size_t decoding) const {
    const auto& p = s.sampling;
    // (not while a thought is to close or an answer to end: its next token is
    // masked, fill_mask; nor in a thought under DRY: each token's penalties
    // come from the tokens before it, which a draft's rows do not have yet)
    return config_.speculate && decoding <= kSpeculateBatch && s.grammar == Sequence::Grammar::Off
        && !s.close_thought && !s.end_answer && !(p.dry_multiplier > 0.0 && s.in_thought)
        && (p.temperature <= 0.0 || p.top_k > 0)
        && static_cast<std::int64_t>(s.tokens.size()) == s.computed + 1;
}

std::size_t Engine::draft_pays(const Sequence& s, std::size_t proposed, double token_ms) const {
    double row_ms = 0;
    for (auto c = static_cast<std::ptrdiff_t>(length_class(s.computed)); c >= 0 && row_ms <= 0; --c)
        row_ms = row_ms_[static_cast<std::size_t>(c)];
    if (token_ms <= 0 || row_ms <= 0) return proposed;
    double chance = 1;
    std::size_t keep = 0;
    while (keep < proposed && (chance *= s.draft_rate) * token_ms >= row_ms) ++keep;
    return keep;
}

// The same replies, each simply going on: one row a reply, no grammar (its
// mask needs the token just drawn) nor a thought to close, no draft wanted (a
// chained step cannot draft: the reply's last token is on the card; judged
// by the tokens known now, the one before it), not at its last token nor
// the context's end; every reply ready to decode among them (one that
// finished its prompt, or ended, ends the chain: the next pass decodes as
// usual, drafts included).
bool Engine::chainable(const Launched& step) const {
    if (!config_.overlap || !step.graphed || step.parts.empty() || !step.drawn.tokens.defined() || graphs_.empty())
        return false;
    const auto n = step.parts.size();
    std::size_t ready = 0;
    for (const auto& s : running_)
        if (!s->stream->cancelled() && s->computed >= s->read_to) ++ready;
    if (ready != n) return false;
    const auto bucket = bucket_index(static_cast<std::int64_t>(n));
    const double token_ms = bucket >= 0 ? plain_ms_[static_cast<std::size_t>(bucket)] / static_cast<double>(n) : 0;
    const auto graph_room = graphs_.back()->batch - static_cast<std::int64_t>(n);
    for (const auto& part : step.parts) {
        const auto& s = *part.s;
        const auto end = static_cast<std::int64_t>(s.tokens.size());
        if (part.sampled != 1 || part.to - part.from != 1 || s.ended || s.stream->cancelled()
            || s.grammar != Sequence::Grammar::Off || s.close_thought || s.end_answer
            // (DRY reads the tokens before the one drawn: a chained step's
            // are still on the card)
            || (s.sampling.dry_multiplier > 0.0 && s.in_thought)
            // (a chained step is drawn before this step's token is judged:
            // none once the thought's budget may be spent by it, so the close
            // at a sentence end is masked in time; a repeat found by it is one
            // token late, harmless)
            || (s.in_thought && s.sampling.thinking_budget >= 0 && s.thought_tokens + 2 >= s.sampling.thinking_budget)
            || s.generated + 2 > s.sampling.max_tokens || end + 1 > config_.context)
            return false;
        if (!may_draft(s, n) || s.draft_skip > 0) continue;
        // The room the next ordinary step would draft in (step()'s, once
        // this step's token is in: its reservation, grown first if it is
        // past it; its token budget; the context; the largest graph's rows).
        const auto next_end = end + 1;
        const auto reserved = next_end > s.reserved_to ? config_.reply_reserve : s.reserved_to - next_end;
        const auto room = std::min({reserved, s.sampling.max_tokens - (s.generated + 1) - 1, config_.context - next_end,
                                    graph_room});
        if (room > 0 && draft_pays(s, propose_draft(s, 1).size(), token_ms) > 0) return false;
    }
    return true;
}

std::optional<Engine::Launched> Engine::launch_chained(const Launched& step) {
    // Each reply's next position reserved, its growth funded as
    // reserve_decodes funds it (one the pool cannot fund ends the chain: the
    // next pass parks for it).
    for (const auto& p : step.parts) {
        auto* s = p.s;
        const auto end = static_cast<std::int64_t>(s->tokens.size()) + 1;   // (its tokens once this step's is in)
        if (end <= s->reserved_to) continue;
        const auto target = std::min(s->prompt_len + s->sampling.max_tokens, end + config_.reply_reserve);
        if (!kv_.grow(s->slot, target)) return std::nullopt;
        s->reserved_to = target;
        s->deferred_steps = 0;
    }
    // Each reply's next row: the token the step before draws (on the card,
    // at its row), read at the position after its last.
    std::vector<Part> parts;
    for (const auto& p : step.parts) {
        auto* s = p.s;
        const auto at = static_cast<std::int64_t>(s->tokens.size());
        if (!kv_.prepare(s->slot, at, at + 1)) return std::nullopt;
        parts.push_back({s, at, at + 1, true});
    }
    const auto logits = replay(parts, &step.drawn.tokens);
    decoded_.record(*decode_lane_.main);
    // (a decode step, as far as a reply's draft backoff counts)
    for (const auto& p : parts)
        if (p.s->draft_skip > 0 && may_draft(*p.s, parts.size())) --p.s->draft_skip;
    auto next = launch_sample(std::move(parts), logits);
    next.graphed = true;
    chained_.fetch_add(1, std::memory_order_relaxed);
    return next;
}

std::chrono::steady_clock::time_point Engine::deliver(Launched step) {
    // The next step first, from this one's tokens on the card, so the card
    // runs it while the host delivers these (§5.1); then these.
    std::optional<Launched> next;
    if (chainable(step)) next = launch_chained(step);
    const auto ready = finish_sample(step, next ? &*next : nullptr);
    inflight_ = std::move(next);
    // Sequences that ended are let go once no step in flight names them.
    std::erase_if(retired_, [&](const std::unique_ptr<Sequence>& s) { return !in_inflight(s.get()); });
    return ready;
}

Engine::Launched Engine::launch_sample(std::vector<Part> parts, const torch::Tensor& logits) {
    Launched step;
    step.parts = std::move(parts);
    // The card may still be running the parts: compute the grammar masks
    // meanwhile, then send all of them to the card in one copy. A grammar
    // that fails fails its own sequence only.
    std::vector<Sequence*> masked;
    for (const auto& p : step.parts) {
        if (!p.sample) continue;
        try {
            fill_mask(*p.s);
        } catch (const std::exception& e) {
            p.s->grammar_error = e.what();
            p.s->masked = false;
        }
        if (p.s->masked) {
            p.s->mask_row = static_cast<std::int64_t>(masked.size());
            masked.push_back(p.s);
        }
        // (DRY's penalties of this step's one row; a draft's rows take none:
        // may_draft keeps a sequence under DRY from drafting)
        if (p.sampled == 1) fill_dry(*p.s);
        else p.s->dry.clear();
    }
    torch::Tensor allowed;   // bool [masked sequences, vocab]
    if (!masked.empty()) {
        const auto words = static_cast<std::int64_t>(masked.front()->mask.size());
        // (pinned: a copy from pageable memory would wait for the step; see draw_all)
        auto host = torch::empty({static_cast<std::int64_t>(masked.size()), words},
                                 torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
        for (std::size_t i = 0; i < masked.size(); ++i)
            std::copy(masked[i]->mask.begin(), masked[i]->mask.end(), host[static_cast<std::int64_t>(i)].data_ptr<std::int32_t>());
        allowed = host.to(w_.final_norm.device(), true).unsqueeze(2).bitwise_right_shift(bit_shifts_).bitwise_and(1)
                      .flatten(1).narrow(1, 0, kVocabSize).to(torch::kBool);
    }

    std::int64_t sampled = 0;
    for (const auto& p : step.parts)
        if (p.sample)
            for (std::int64_t j = 0; j < p.sampled; ++j) {
                step.pending.push_back(Pending{p.s, logits[sampled++]});
                step.pending.back().lazy = p.sampled > 1;
            }
    // (the host buffers the pending rows point into, alive until every emit)
    step.drawn = draw_all(step.pending, allowed);
    return step;
}

std::chrono::steady_clock::time_point Engine::finish_sample(Launched& step, const Launched* next) {
    const auto& parts = step.parts;
    for (const auto& p : parts) {
        auto& s = *p.s;
        if (s.ended) continue;   // (it ended in the step before: this row is nobody's)
        // (a draft's rows past its first stand once the draws keep them, below)
        s.computed = p.sampled > 1 ? p.from + 1 : p.to;
        kv_.commit(s.slot, std::span<const std::int32_t>(s.tokens).first(static_cast<std::size_t>(s.computed)));
        // Read past its last image: the projection leaves the card (the
        // steps that read it are done; its blocks go back to the lane that
        // made them).
        if (s.projected && s.computed >= s.image_end) {
            s.image_embeddings = torch::Tensor();
            s.projected = false;
        }
    }
    step.drawn.ready.synchronize();
    const auto ready = std::chrono::steady_clock::now();
    if (step.drawn.fill) step.drawn.fill(step.pending);
    const auto& pending = step.pending;
    std::vector<Sequence*> finished;
    std::size_t at = 0;
    for (const auto& p : parts) {
        if (!p.sample) continue;
        auto& s = *p.s;
        if (s.ended) {
            at += static_cast<std::size_t>(p.sampled);
            continue;
        }
        // A draft's rows in order, while each draw is the draft's token read
        // after it (that token's keys and values then stand): the first that
        // is not is the step's last token, the rows past it dropped (their
        // keys and values lie past `computed`, written over as it goes on).
        // Each draw is the one the reply makes a token at a time: its row's
        // logits, its generator's next uniform.
        const auto rows = static_cast<std::size_t>(p.sampled);
        std::int64_t kept = 0;
        bool done = false, cut = false;
        for (std::size_t j = 0; j < rows; ++j) {
            done = emit(pending[at + j]);
            if (done || j + 1 == rows || s.tokens.back() != s.draft[j]) break;
            // (a thought to close or an answer to end: the rows past this one
            // were drawn without that mask, fill_mask's, and are dropped; the
            // draft was right, so it is not judged)
            if (s.close_thought || s.end_answer) {
                cut = true;
                break;
            }
            ++kept;
            ++s.computed;
        }
        at += rows;
        if (rows > 1) {
            kv_.commit(s.slot, std::span<const std::int32_t>(s.tokens).first(static_cast<std::size_t>(s.computed)));
            drafted_.fetch_add(rows - 1, std::memory_order_relaxed);
            // (a cut row was right: kept in the count, though dropped for the mask)
            kept_.fetch_add(static_cast<std::uint64_t>(kept + (cut ? 1 : 0)), std::memory_order_relaxed);
            if (!cut) {
                // (nothing kept: no draft for a while, the longer the more fail)
                s.draft_penalty = kept > 0 ? 0 : std::min(kSpeculateBackoff, std::max(1, 2 * s.draft_penalty));
                s.draft_skip = s.draft_penalty;
                // (a token past the first disagreement was never judged: the
                // rate counts the kept and the one that was not)
                const auto judged = std::min<std::int64_t>(kept + 1, static_cast<std::int64_t>(rows) - 1);
                s.draft_rate = 0.7 * s.draft_rate + 0.3 * static_cast<double>(kept) / static_cast<double>(judged);
            }
        }
        s.draft.clear();
        if (done) finished.push_back(&s);
    }
    // Finished: their pages go back (a step in flight still writing one is
    // ahead of any other use on the card: later decodes are on its stream,
    // a chunk waits for decoded_), and the sequences with them, but one the
    // step in flight names is kept (retired_) until that step is delivered.
    const auto named = [&](const Sequence* s) {
        return next && std::any_of(next->parts.begin(), next->parts.end(), [&](const Part& p) { return p.s == s; });
    };
    for (auto* s : finished) {
        kv_.release(s->slot);
        s->ended = true;
    }
    ended_ += finished.size();
    std::erase_if(running_, [&](std::unique_ptr<Sequence>& s) {
        if (std::find(finished.begin(), finished.end(), s.get()) == finished.end()) return false;
        if (named(s.get())) retired_.push_back(std::move(s));
        return true;
    });
    return ready;
}

Engine::StepBatch Engine::build_batch(const std::vector<Part>& parts, const Lane& lane) {
    std::int64_t T = 0, max_pages = 1;
    for (const auto& p : parts) {
        T += p.to - p.from;
        for (int g = 0; g < kGroups; ++g)
            max_pages = std::max<std::int64_t>(max_pages, static_cast<std::int64_t>(kv_.page_table(p.s->slot, g).size()));
    }
    std::vector<std::int64_t> tokens(static_cast<std::size_t>(T)), positions64(static_cast<std::size_t>(T));
    std::vector<std::int32_t> positions(static_cast<std::size_t>(T)), rows(static_cast<std::size_t>(T)),
        visible(static_cast<std::size_t>(T));
    std::vector<std::int32_t> tables(static_cast<std::size_t>(kGroups * config_.slots * max_pages), -1);
    std::vector<std::int64_t> image_rows, sample_rows;
    std::vector<torch::Tensor> image_parts;
    std::vector<std::pair<std::int32_t, std::int32_t>> runs;   // each part's tokens, for the attention tiles
    bool prompt_part = false;
    std::int64_t at = 0;
    for (const auto& p : parts) {
        auto& s = *p.s;
        runs.emplace_back(static_cast<std::int32_t>(at), static_cast<std::int32_t>(p.to - p.from));
        prompt_part = prompt_part || p.to - p.from > 1;
        for (int g = 0; g < kGroups; ++g) {
            const auto& table = kv_.page_table(s.slot, g);
            std::copy(table.begin(), table.end(),
                      tables.begin() + static_cast<std::ptrdiff_t>((g * config_.slots + s.slot) * max_pages));
        }
        for (auto pos = p.from; pos < p.to; ++pos, ++at) {
            const auto i = static_cast<std::size_t>(at);
            tokens[i] = token_at(s.tokens, s.draft, pos);
            positions64[i] = pos;
            positions[i] = static_cast<std::int32_t>(pos);
            rows[i] = s.slot;
            visible[i] = static_cast<std::int32_t>(pos);
            for (std::size_t k = 0; k < s.images.size(); ++k) {
                const auto& image = s.images[k];
                if (pos < image.start || pos >= image.start + image.length) continue;
                visible[i] = static_cast<std::int32_t>(image.start + image.length - 1);
                // An image sent by reference was admitted only because the
                // cache covers it, so its positions are never read.
                if (s.image_row[k] < 0) throw std::logic_error("gemma4 engine: an image by reference is being read");
                image_rows.push_back(at);
                if (!s.projected) {
                    // The card applies the projector (§6.1): Linear(1152 -> hidden) on rmsnorm_noweight.
                    s.image_embeddings = fb::matmul(
                        ops::rms_norm(s.image_native.to(w_.final_norm.device()), torch::Tensor(), w_.config.rms_eps),
                        w_.vision_projection.t());
                    s.projected = true;
                }
                image_parts.push_back(s.image_embeddings[s.image_row[k] + (pos - image.start)]);
                break;
            }
        }
        if (p.sample)
            for (auto r = at - p.sampled; r < at; ++r) sample_rows.push_back(r);
    }

    const auto device = w_.final_norm.device();
    // From pageable memory a non-blocking copy is staged before it returns, so
    // the host vectors may go away at once (not so from pinned memory).
    auto to_device = [&](auto& v, torch::ScalarType type) {
        return torch::from_blob(v.data(), {static_cast<std::int64_t>(v.size())}, type).to(device, true);
    };
    StepBatch batch;
    batch.tokens = to_device(tokens, torch::kInt64);
    batch.positions64 = to_device(positions64, torch::kInt64);
    batch.attention.positions = to_device(positions, torch::kInt32);
    batch.attention.rows = to_device(rows, torch::kInt32);
    batch.attention.visible_end = to_device(visible, torch::kInt32);
    batch.attention.page_tables = torch::from_blob(tables.data(), {kGroups, config_.slots, max_pages}, torch::kInt32).to(device, true);
    // Decodes alone run one token per tile; prompt tokens share tiles. A
    // global layer forms each prompt part's keys (its sequence's, up to the
    // part's end) once for its tiles to copy: formed in each tile, a key was
    // formed again for every 4 tokens that read it (a 2,048-token chunk at
    // 28,672: 72.0 → 52.2 ms a global layer).
    if (prompt_part) {
        auto global_tiles = attention_tiles(runs, kGlobalTileTokens);
        auto sliding_tiles = attention_tiles(runs, kSlidingTileTokens);
        batch.attention.global_tiles = to_device(global_tiles, torch::kInt32).view({-1, 2});
        batch.attention.sliding_tiles = to_device(sliding_tiles, torch::kInt32).view({-1, 2});
        // At most a context's keys in all (the scratch the service sets
        // aside): many short parts deep into long conversations would
        // otherwise form whole contexts each. attach_prompt_keys keeps the
        // parts of two query tiles or more, those that gain most first. (A
        // sequence is one part of a step.)
        std::vector<std::array<std::int64_t, 3>> candidates;
        for (const auto& p : parts)
            if (p.to - p.from > 1) candidates.push_back({p.s->slot, p.to, p.to - p.from});
        if (!candidates.empty())
            attach_prompt_keys(batch.attention, std::move(candidates), lane.prompt_keys, config_.slots, device);
    }
    batch.sample_rows = to_device(sample_rows, torch::kInt64);
    if (!image_rows.empty()) {
        batch.image_rows = to_device(image_rows, torch::kInt64);
        batch.image_embeds = torch::stack(image_parts);
    }
    return batch;
}

// The captured step for the smallest bucket that holds these decodes, fed
// through its static inputs. Padding rows read and write the scratch page.
// A chained step's tokens are on the card (`drawn`, a row a part).
torch::Tensor Engine::replay(const std::vector<Part>& decodes, const torch::Tensor* drawn) {
    // A row a token: a part's rows are its tokens [from, to), each a query
    // of its own at its own position (the step's earlier rows of its
    // sequence written before any attends: a layer's keys and values go in
    // ahead of its attention).
    std::int64_t n = 0;
    for (const auto& p : decodes) n += p.to - p.from;
    DecodeGraph* graph = nullptr;
    for (auto& g : graphs_) {
        if (g->batch >= n) { graph = g.get(); break; }
    }
    if (!graph) throw std::logic_error("gemma4 engine: no decode graph for this batch");
    if (drawn && (drawn->size(0) != n || static_cast<std::int64_t>(decodes.size()) != n))
        throw std::logic_error("gemma4 engine: a chained step's tokens are not a row a part");
    const auto B = graph->batch;
    // The inputs are written into pinned host buffers and copied without a
    // wait (five synchronous copies from pageable memory waited on the
    // stream each step): the buffers are free again once the last replay's
    // copies are done.
    replay_inputs_copied_.synchronize();
    auto* tokens = h_tokens_.data_ptr<std::int64_t>();
    auto* positions64 = h_positions64_.data_ptr<std::int64_t>();
    auto* positions = h_positions_.data_ptr<std::int32_t>();
    auto* rows = h_rows_.data_ptr<std::int32_t>();
    auto* visible = h_visible_.data_ptr<std::int32_t>();
    std::fill_n(tokens, B, 0);
    std::fill_n(positions64, B, 0);
    std::fill_n(positions, B, 0);
    std::fill_n(rows, B, config_.slots);
    std::fill_n(visible, B, 0);
    std::vector<std::int64_t> sampled;   // the sampled rows, in order
    bool every_row = true;               // (each part one row, sampled)
    const auto table_rows = static_cast<std::int64_t>(config_.slots) + 1;
    std::int64_t at = 0;
    for (const auto& p : decodes) {
        const auto& s = *p.s;
        for (auto pos = p.from; pos < p.to; ++pos, ++at) {
            const auto u = static_cast<std::size_t>(at);
            tokens[u] = drawn ? 0 : token_at(s.tokens, s.draft, pos);   // (chained: copied in below)
            positions64[u] = pos;
            positions[u] = static_cast<std::int32_t>(pos);
            rows[u] = s.slot;
            visible[u] = static_cast<std::int32_t>(pos);
        }
        every_row = every_row && p.to - p.from == 1 && p.sample;
        if (p.sample)
            for (auto r = at - p.sampled; r < at; ++r) sampled.push_back(r);
        // Copy a page-table row to the card only when it changed: a decode
        // adds or releases a page once every 16 or 64 tokens.
        for (int g = 0; g < kGroups; ++g) {
            const auto& table = kv_.page_table(s.slot, g);
            const auto base = (g * table_rows + s.slot) * table_pages_;
            auto* mirror = h_tables_.data_ptr<std::int32_t>() + base;
            const auto used = std::min<std::size_t>(table.size(), static_cast<std::size_t>(table_pages_));
            if (std::equal(table.begin(), table.begin() + static_cast<std::ptrdiff_t>(used), mirror)
                && (used == static_cast<std::size_t>(table_pages_) || mirror[used] == -1))
                continue;
            std::copy_n(table.begin(), used, mirror);
            std::fill(mirror + used, mirror + table_pages_, -1);
            try {
                g_tables_[g][s.slot].copy_(h_tables_.view({kGroups, table_rows, table_pages_})[g][s.slot], true);
            } catch (...) {
                // (the mirror would say the card has the row: a value no
                // table holds sends it again at the next replay)
                std::fill(mirror, mirror + table_pages_, -2);
                throw;
            }
        }
    }
    g_tokens_.narrow(0, 0, B).copy_(h_tokens_.narrow(0, 0, B), true);
    if (drawn) g_tokens_.narrow(0, 0, n).copy_(*drawn, true);   // (after the draw that made them: one stream)
    g_positions64_.narrow(0, 0, B).copy_(h_positions64_.narrow(0, 0, B), true);
    g_positions_.narrow(0, 0, B).copy_(h_positions_.narrow(0, 0, B), true);
    g_rows_.narrow(0, 0, B).copy_(h_rows_.narrow(0, 0, B), true);
    g_visible_.narrow(0, 0, B).copy_(h_visible_.narrow(0, 0, B), true);
    replay_inputs_copied_.record(at::cuda::getCurrentCUDAStream());
    g_live_.fill_(static_cast<std::int32_t>(n));   // (the rows past them pad the bucket: their experts skipped)
    graph->graph.replay();
    if (every_row) return graph->logits.narrow(0, 0, n);
    // (every row's logits are made; the sampled ones gathered, in order: the
    // rows' list from pinned memory, so its copy does not wait for the step)
    auto rows_wanted = torch::empty({static_cast<std::int64_t>(sampled.size())},
                                    torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    std::copy(sampled.begin(), sampled.end(), rows_wanted.data_ptr<std::int64_t>());
    return graph->logits.index_select(0, rows_wanted.to(graph->logits.device(), true));
}

void Engine::capture_graphs() {
    const auto t0 = std::chrono::steady_clock::now();
    const auto pool = at::cuda::graph_pool_handle();
    for (const auto B : kGraphBuckets) {
        // (none past the first that holds every slot)
        if (!graphs_.empty() && graphs_.back()->batch >= config_.slots) break;
        StepBatch b;
        b.tokens = g_tokens_.narrow(0, 0, B);
        b.positions64 = g_positions64_.narrow(0, 0, B);
        b.attention.positions = g_positions_.narrow(0, 0, B);
        b.attention.rows = g_rows_.narrow(0, 0, B);
        b.attention.visible_end = g_visible_.narrow(0, 0, B);
        b.attention.page_tables = g_tables_;
        b.sample_rows = g_sample_.narrow(0, 0, B);
        b.live = g_live_;
        // Run once first: lazily created library handles must not be made
        // inside the capture.
        forward(b, decode_lane_);
        at::cuda::getCurrentCUDAStream().synchronize();
        auto graph = std::make_unique<DecodeGraph>();
        graph->batch = B;
        // The burrow's allocator admits a capture only under the process-wide
        // capture gate (as CudaGraphSession takes it; this card has no managed
        // arena, so the session itself does not apply). The gate refuses at
        // once under contention: try again shortly, for a bounded while.
        bool captured = false;
        for (int attempt = 0; attempt < 500 && !captured; ++attempt) {
            fb::VmmSpace::CaptureBarrier gate;
            if (!gate) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            try {
                // Thread-local capture: the burrow's other cards keep working meanwhile.
                graph->graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
                graph->logits = forward(b, decode_lane_);
                graph->graph.capture_end();
                captured = true;
            } catch (...) {
                // Never leave the stream capturing: every later step on it would fail.
                const auto stream = at::cuda::getCurrentCUDAStream().stream();
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
                    cudaGraph_t partial = nullptr;
                    (void)cudaStreamEndCapture(stream, &partial);
                    if (partial) (void)cudaGraphDestroy(partial);
                }
                (void)cudaGetLastError();
                throw;
            }
        }
        if (!captured) throw std::runtime_error("the capture gate stayed busy for 5 s");
        graphs_.push_back(std::move(graph));
    }
    spdlog::info("gemma4 engine: {} decode graphs captured in {:.1f} s", graphs_.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void Engine::run_largest_steps() {
    const auto device = w_.final_norm.device();
    // Every page of every table is the scratch page: the steps read and write
    // only it, whatever positions they stand at.
    const auto max_pages = table_pages_;
    std::vector<std::int32_t> tables(static_cast<std::size_t>(kGroups * config_.slots * max_pages),
                                     static_cast<std::int32_t>(config_.pages));
    const auto upload = [&](auto& v, torch::ScalarType type) {
        return torch::from_blob(v.data(), {static_cast<std::int64_t>(v.size())}, type).to(device);
    };
    // T tokens as `parts` sequences (rows 0..parts-1), each at the context's
    // end, each sampled: the fewest parts form the most prompt keys, one a
    // slot samples the most rows.
    const auto run = [&](std::int64_t T, std::int64_t parts, Lane& lane) {
        const c10::cuda::CUDAStreamGuard on_lane(*lane.main);
        std::vector<std::int64_t> tokens(static_cast<std::size_t>(T), 0), positions64(static_cast<std::size_t>(T)), sample_rows;
        std::vector<std::int32_t> positions(static_cast<std::size_t>(T)), rows(static_cast<std::size_t>(T)),
            visible(static_cast<std::size_t>(T));
        std::vector<std::pair<std::int32_t, std::int32_t>> runs;
        std::vector<std::array<std::int64_t, 3>> candidates;
        // (the remainder one token each to the first parts: no part longer than ceil(T / parts), so within a
        // context whenever parts is at least T's fewest)
        const auto per = T / parts, extra = T % parts;
        for (std::int64_t p = 0, first = 0; p < parts; first += per + (p < extra ? 1 : 0), ++p) {
            const auto count = per + (p < extra ? 1 : 0);
            for (std::int64_t i = 0; i < count; ++i) {
                const auto at = static_cast<std::size_t>(first + i);
                const auto pos = config_.context - count + i;
                positions64[at] = pos;
                positions[at] = static_cast<std::int32_t>(pos);
                rows[at] = static_cast<std::int32_t>(p);
                visible[at] = static_cast<std::int32_t>(pos);
            }
            runs.emplace_back(static_cast<std::int32_t>(first), static_cast<std::int32_t>(count));
            candidates.push_back({p, config_.context, count});
            sample_rows.push_back(first + count - 1);
        }
        StepBatch b;
        b.tokens = upload(tokens, torch::kInt64);
        b.positions64 = upload(positions64, torch::kInt64);
        b.attention.positions = upload(positions, torch::kInt32);
        b.attention.rows = upload(rows, torch::kInt32);
        b.attention.visible_end = upload(visible, torch::kInt32);
        b.attention.page_tables = torch::from_blob(tables.data(), {kGroups, config_.slots, max_pages}, torch::kInt32).to(device);
        if (T > parts) {
            auto global_tiles = attention_tiles(runs, kGlobalTileTokens);
            auto sliding_tiles = attention_tiles(runs, kSlidingTileTokens);
            b.attention.global_tiles = upload(global_tiles, torch::kInt32).view({-1, 2});
            b.attention.sliding_tiles = upload(sliding_tiles, torch::kInt32).view({-1, 2});
            attach_prompt_keys(b.attention, std::move(candidates), lane.prompt_keys, config_.slots, device);
        }
        b.sample_rows = upload(sample_rows, torch::kInt64);
        (void)forward(b, lane);
        lane.main->synchronize();
        if (lane.experts) lane.experts->synchronize();
    };
    // (no part longer than a context, as no sequence is: T needs this many at least)
    const auto T = max_step_tokens();
    const auto fewest = (T + config_.context - 1) / config_.context;
    run(T, fewest, prompt_lane_);
    run(T, std::max(fewest, std::min<std::int64_t>(config_.slots, T)), prompt_lane_);
    // Decodes past the largest graph run eagerly, every slot at once at most: one row each, and every slot
    // at its most rows (kMaxDecodeRows), which forms prompt keys and takes the grouped experts on the decode
    // lane. One row sampled a part, as there: an eager step is never drafted (a draft's room is the largest
    // graph's rows less the step's, none past it), so its extra rows are forced tokens, read and not drawn.
    if (graphs_.empty() || graphs_.back()->batch < config_.slots) run(config_.slots, config_.slots, decode_lane_);
    if (graphs_.empty() || graphs_.back()->batch < config_.slots * kMaxDecodeRows)
        run(config_.slots * kMaxDecodeRows, config_.slots, decode_lane_);
    // The dearest draw, on the decode lane: every slot grammar-masked, top-p
    // over the whole vocabulary, with log-probabilities and the best 20.
    // (The allocator keeps a stream's freed blocks for that stream, so what
    // each lane took stays counted beside the other's, as when a draw runs
    // while a chunk is read: an upper bound, the lanes' peaks summed.)
    {
        const c10::cuda::CUDAStreamGuard on_decode(*decode_lane_.main);
        const auto logits = torch::randn({config_.slots, static_cast<std::int64_t>(kVocabSize)},
                                         torch::TensorOptions().dtype(torch::kFloat32).device(device));
        const auto allowed = torch::ones({config_.slots, static_cast<std::int64_t>(kVocabSize)},
                                         torch::TensorOptions().dtype(torch::kBool).device(device));
        std::vector<std::unique_ptr<Sequence>> held;
        std::vector<Pending> rows;
        for (int i = 0; i < config_.slots; ++i) {
            auto s = std::make_unique<Sequence>(tok_);
            s->sampling.temperature = 1.0;
            s->sampling.top_k = 0;
            s->sampling.logprobs = true;
            s->sampling.top_logprobs = 20;
            s->mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), -1);
            s->masked = true;
            s->mask_row = i;
            rows.push_back(Pending{s.get(), logits[i]});
            held.push_back(std::move(s));
        }
        (void)draw_all(rows, allowed);
        decode_lane_.main->synchronize();
    }
}

// Whether every layer's norm weights are as the fused tails take them: bf16,
// contiguous, on x's card.
static bool tail_norms_fit(const Weights& w, const torch::Tensor& x) {
    for (const auto& L : w.layers)
        for (const auto* n : {&L.input_norm, &L.post_attention_norm, &L.pre_ffw_norm, &L.pre_ffw_norm_2,
                              &L.post_ffw_norm_1, &L.post_ffw_norm_2, &L.post_ffw_norm})
            if (!n->defined() || n->scalar_type() != torch::kBFloat16 || !n->is_contiguous() || n->device() != x.device())
                return false;
    return true;
}

// Whether the attention tail can make the router's input for this step: the
// fast few-token router will take it (routed_experts), and every layer's
// router_scale is bf16 on x's card. Otherwise the router makes it itself.
static bool tail_routes(const Weights& w, const torch::Tensor& x) {
    const auto& c = w.config;
    if (x.size(0) > kGemvChunkTokens || !router_few_fits(c.experts, c.top_k, c.hidden)) return false;
    for (const auto& L : w.layers) {
        const auto& s = L.router_scale;
        if (!s.defined() || s.scalar_type() != torch::kBFloat16 || !s.is_contiguous() || s.device() != x.device())
            return false;
    }
    return true;
}

torch::Tensor Engine::forward(const StepBatch& b, Lane& lane) {
    const auto& c = w_.config;
    const auto T = b.tokens.size(0);
    auto x = ops::embed(w_, b.tokens);
    if (b.image_rows.defined()) x.index_copy_(0, b.image_rows, b.image_embeds.to(x.scalar_type()));
    // The norms and residual adds between the layers' matrix work, two
    // launches a layer (gemma4_fused.hpp), bit for bit the op chain below;
    // the feed-forward tail also makes the next layer's input norm.
    const bool fused = fused_tails_fit(x) && tail_norms_fit(w_, x);
    const bool routes = fused && tail_routes(w_, x);
    torch::Tensor next_h;
    for (std::size_t l = 0; l < w_.layers.size(); ++l) {
        const auto& L = w_.layers[l];
        const auto slot = slots_[l];
        const std::int64_t D = L.global ? c.global_head_dim : c.sliding_head_dim;
        const std::int64_t kvh = L.global ? c.global_kv_heads : c.sliding_kv_heads;
        const auto& inv = L.global ? global_inv_freq_ : sliding_inv_freq_;
        const auto h = next_h.defined() ? next_h : ops::rms_norm(x, L.input_norm, c.rms_eps);
        // q, k and v of few tokens in one launch over their stacked rows.
        torch::Tensor qp, kp, vp;
        bool stacked = false;
        if (auto parts = ops::linear_parts(h, L.qkv, L.global ? std::vector<std::int64_t>{L.q.out, L.k.out}
                                                              : std::vector<std::int64_t>{L.q.out, L.k.out, L.v.out})) {
            qp = std::move((*parts)[0]);
            kp = std::move((*parts)[1]);
            if (!L.global) vp = std::move((*parts)[2]);
            stacked = true;
        } else {
            qp = ops::linear(h, L.q, true);
            kp = ops::linear(h, L.k, true);
            if (!L.global) vp = ops::linear(h, L.v, true);
        }
        // Few tokens (the projections from the stack, contiguous on the card):
        // q's norm and RoPE and the step's keys and values into the pool in one
        // launch (sliding_prologue / global_prologue), bit for bit the four below.
        torch::Tensor q;
        if (stacked && L.q_norm.scalar_type() == torch::kBFloat16
            && (L.global || L.k_norm.scalar_type() == torch::kBFloat16)) {
            q = L.global ? global_prologue(qp, kp, L.q_norm, b.positions64, inv, c.rms_eps, pool_, slot.slot, b.attention)
                         : sliding_prologue(qp, kp, vp, L.q_norm, L.k_norm, b.positions64, inv, c.rms_eps, pool_,
                                            slot.group, slot.slot, b.attention);
        } else {
            q = norm_rope(qp.view({T, c.heads, D}), L.q_norm, b.positions64, inv, c.rms_eps);
            const auto t = kp.view({T, kvh, D});
            if (L.global) {
                kv_write_global(pool_, slot.slot, ops::rms_norm(t, torch::Tensor(), c.rms_eps).contiguous(), b.attention);
            } else {
                const auto k = norm_rope(t, L.k_norm, b.positions64, inv, c.rms_eps);
                const auto v = ops::rms_norm(vp.view({T, kvh, D}), torch::Tensor(), c.rms_eps).contiguous();
                kv_write_sliding(pool_, slot.group, slot.slot, k, v, b.attention);
            }
        }
        const auto attn = L.global ? attention_global(q, pool_, slot.slot, L.k_norm, inv, b.attention)
                                   : attention_sliding(q, pool_, slot.group, slot.slot, b.attention, c.window);
        const auto o = ops::linear(attn.reshape({T, c.heads * D}), L.o, true);
        if (fused) {
            const auto a = attention_tail(x.contiguous(), o.contiguous(), L.post_attention_norm, L.pre_ffw_norm,
                                          L.pre_ffw_norm_2, c.rms_eps, routes ? L.router_scale : torch::Tensor());
            // The experts on the lane's second stream while the dense MLP runs
            // on this one (see Lane). What keeps the caching allocator safe:
            // the inputs the experts read (a.x, a.u) are this stream's and are
            // freed only after the join; the experts' own blocks (their output
            // included, freed here after the feed-forward tail reads it) go back
            // to the expert stream, whose next allocation comes after the next
            // fork, which waits for everything this stream has queued. Expert
            // work that does not start with a fork would break that (each lane
            // has its own expert stream and events).
            torch::Tensor dense, experts;
            if (lane.experts && l < lane.fork.size()) {
                const auto main = at::cuda::getCurrentCUDAStream();
                lane.fork[l].record(main);
                lane.fork[l].block(*lane.experts);
                // Joined explicitly below, where a failure throws; joined on the
                // way out too if a step throws first (a capture with an
                // unjoined stream cannot end cleanly), errors then dropped
                // for the one already in flight.
                struct Join {
                    at::cuda::CUDAEvent& event;
                    c10::cuda::CUDAStream from, into;
                    bool joined = false;
                    void join() {
                        event.record(from);
                        event.block(into);
                        joined = true;   // (only once it holds: a failure is retried on unwind)
                    }
                    ~Join() {
                        if (joined) return;
                        try {
                            join();
                        } catch (...) {
                        }
                    }
                } join{lane.join[l], *lane.experts, main};
                {
                    const c10::cuda::CUDAStreamGuard on_experts(*lane.experts);
                    experts = ops::routed_experts(w_, L, a.x, a.u, true, a.r, b.live,
                                                  lane.expert_pairs ? &*lane.expert_pairs : nullptr);
                }
                dense = ops::dense_mlp(L, a.m, true);
                join.join();
            } else {
                dense = ops::dense_mlp(L, a.m, true);
                experts = ops::routed_experts(w_, L, a.x, a.u, true, a.r, b.live,
                                              lane.expert_pairs ? &*lane.expert_pairs : nullptr);
            }
            const bool last = l + 1 == w_.layers.size();
            auto f = feed_forward_tail(a.x, dense.contiguous(), experts.contiguous(), L.post_ffw_norm_1,
                                       L.post_ffw_norm_2, L.post_ffw_norm, L.layer_scalar,
                                       last ? torch::Tensor() : w_.layers[l + 1].input_norm, c.rms_eps);
            x = std::move(f.x);
            next_h = std::move(f.h);
        } else {
            x = x + ops::rms_norm(o, L.post_attention_norm, c.rms_eps);
            x = (x + ops::feed_forward(w_, L, x, true)) * static_cast<double>(L.layer_scalar);
        }
    }
    const auto hidden = ops::rms_norm(x.index_select(0, b.sample_rows), w_.final_norm, c.rms_eps);
    return ops::logits(w_, hidden);
}

std::vector<std::int32_t> Engine::propose_draft(const Sequence& s, std::int64_t room) {
    // Prompt lookup (SuffixDecoding's simplest form): the earlier occurrence,
    // within the last kLookupWindow tokens, that matches the longest suffix
    // of the tokens (most recent first among equals), and what followed it,
    // as many tokens as the match is long: a strong match drafts far, a
    // weak one not at all.
    const auto& t = s.tokens;
    const auto n = static_cast<std::int64_t>(t.size());
    std::vector<std::int32_t> draft;
    if (room <= 0 || n <= kMinMatch) return draft;
    std::int64_t best_len = 0, best_end = -1;
    const auto last = t[static_cast<std::size_t>(n - 1)];
    for (auto e = n - 2; e >= std::max<std::int64_t>(0, n - kLookupWindow); --e) {
        // (e: where an earlier occurrence ends; t[e + 1], what followed it, exists)
        if (t[static_cast<std::size_t>(e)] != last) continue;
        std::int64_t len = 1;
        while (len < kMaxMatch && e - len >= 0
               && t[static_cast<std::size_t>(e - len)] == t[static_cast<std::size_t>(n - 1 - len)])
            ++len;
        if (len > best_len) {
            best_len = len;
            best_end = e;
            if (len == kMaxMatch) break;
        }
    }
    if (best_len < kMinMatch) return draft;
    const auto count = std::min({room, kMaxDraft, best_len, n - 1 - best_end});
    for (std::int64_t i = 1; i <= count; ++i) draft.push_back(t[static_cast<std::size_t>(best_end + i)]);
    return draft;
}

// How much of a jump-forward string is really forced. xgrammar's
// FindJumpForwardString follows character edges only: where the grammar also
// allows a special token at a point, it takes the character alternative as
// the only one. In the tool-call grammar a string value opens with Token(52),
// so after `keywords:[` it saw only `]` and returned `keywords:[]}`; forced up
// to its lone `:` (the `[]}` left to draw), the model, wanting `<|"|>` there,
// drew `[]`: every array of strings in a tool call came back empty from
// 2026-10-26 to 10-28. The string is walked a code point at a time on the
// matcher and cut where the grammar allows any special token; the walk is
// rolled back. Only as far as the text of the first `room` + 1 tokens: no
// more can be forced (the last is the model's to draw), and each step fills
// a whole token mask.
//
// REVISIT on the next xgrammar release: upstream PR #980 (merged 2026-10-13,
// after v0.2.8) stops FindJumpForwardString at token-level alternatives and
// adds find_jump_forward_tokens(). With it, this walk and forced_after's own
// tokenizing go (owner, 2026-10-28: keep this fix until the release).
std::size_t Engine::forced_length(Sequence& s, const std::string& text, std::int64_t room) const {
    if (text.empty() || room <= 0) return 0;
    std::vector<std::int32_t> ids;
    tok_.encode_plain(text, ids);
    std::size_t limit = 0;
    for (std::size_t i = 0; i < ids.size() && static_cast<std::int64_t>(i) <= room; ++i)
        limit += tok_.piece_text(ids[i]).size();
    limit = std::min(limit, text.size());
    thread_local std::vector<std::int32_t> mask;
    mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), 0);
    std::int64_t shape[1] = {static_cast<std::int64_t>(mask.size())};
    DLTensor bitmask{};
    bitmask.data = mask.data();
    bitmask.device = DLDevice{kDLCPU, 0};
    bitmask.ndim = 1;
    bitmask.dtype = xgrammar::GetBitmaskDLType();
    bitmask.shape = shape;
    const auto allows_special = [&] {
        if (!s.matcher->FillNextTokenBitmask(&bitmask)) return true;   // (everything allowed)
        return std::any_of(special_bits_.begin(), special_bits_.end(), [&](const auto& word) {
            return word.first < mask.size() && (static_cast<std::uint32_t>(mask[word.first]) & word.second) != 0;
        });
    };
    std::size_t at = 0;
    int steps = 0;
    while (at < limit && !allows_special()) {
        // (one whole UTF-8 code point a step)
        const auto lead = static_cast<unsigned char>(text[at]);
        const std::size_t n = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
        if (at + n > limit || !s.matcher->AcceptString(text.substr(at, n))) break;
        ++steps;
        at += n;
    }
    if (steps > 0) s.matcher->Rollback(steps);
    return at;
}

std::vector<std::int32_t> Engine::forced_after(Sequence& s, std::int32_t token, std::int64_t room) const {
    std::vector<std::int32_t> forced;
    if (room <= 0 || !s.matcher || s.matcher->IsTerminated()) return forced;
    auto text = s.matcher->FindJumpForwardString();
    text.resize(forced_length(s, text, room));
    if (text.empty()) return forced;
    // The string's tokens as the tokenizer cuts it. (Ordinary text only: the
    // grammar names special tokens by Token(N) edges, which forced_length
    // stops before.)
    std::vector<std::int32_t> ids;
    tok_.encode_plain(text, ids);
    // The boundary with the token just accepted must be the tokenizer's own
    // (the model reads the cut it was trained on): that token's text and the
    // string cut as one must give that token, then the string's own tokens.
    // Otherwise no jump: the reply goes on a token at a time.
    if (!tok_.is_special(token)) {
        std::vector<std::int32_t> together, alone{token};
        tok_.encode_plain(tok_.piece_text(token) + text, together);
        tok_.encode_plain(text, alone);
        if (together != alone) return forced;
    }
    // The other end too: the string's last token is the model's to draw
    // (with what follows it, it may be a token of its own: a key's closing
    // quote and the colon after it are one token, `":`, which a forced lone
    // quote would keep from the model; measured, the answer then went
    // astray).
    if (!ids.empty()) ids.pop_back();
    for (const auto id : ids) {
        if (static_cast<std::int64_t>(forced.size()) >= room || !s.matcher->AcceptToken(id)) break;
        forced.push_back(id);
        if (s.matcher->IsTerminated()) break;
    }
    return forced;
}

void Engine::fill_mask(Sequence& s) {
    s.masked = false;
    s.block_channel = false;
    // A thought to close (its budget spent at a sentence end, or repeating
    // itself, emit()): the only next token is the channel's end.
    if (s.in_thought && s.close_thought) {
        s.mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), 0);
        s.mask[static_cast<std::size_t>(kChannelEnd / 32)] = static_cast<std::int32_t>(1u << (kChannelEnd % 32));
        s.masked = true;
        return;
    }
    // An answer repeating itself (emit()): its turn's end, where nothing
    // constrains it.
    const auto turn_end_only = [&] {
        s.mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), 0);
        s.mask[static_cast<std::size_t>(kTurnEnd / 32)] = static_cast<std::int32_t>(1u << (kTurnEnd % 32));
        s.masked = true;
    };
    // A reply whose thinking budget is spent opens no new thought: each one
    // would be closed after a token or two (emit()), and the reply could go
    // on so to max_tokens.
    // (under a grammar the bit is taken out of its mask; with none the one
    // token is taken out in the draw, Sequence::block_channel: a whole mask a
    // step for it measured 1.6% of a tool-free reply's rate)
    const bool budget_spent = !s.in_thought && s.sampling.thinking_budget >= 0 && s.thought_tokens >= s.sampling.thinking_budget;
    const auto no_new_thought = [&] {
        if (!budget_spent) return;
        if (!s.masked) {
            s.mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), -1);
            s.masked = true;
        }
        s.mask[static_cast<std::size_t>(kChannel / 32)] &= static_cast<std::int32_t>(~(1u << (kChannel % 32)));
    };
    if (s.grammar == Sequence::Grammar::Off) {
        if (s.end_answer && !s.in_thought) turn_end_only();
        else s.block_channel = budget_spent;
        return;
    }
    if (s.grammar == Sequence::Grammar::Thinking) {
        // Inside the thought channel anything goes except ending the turn:
        // the constrained answer must still come after it.
        std::fill(s.mask.begin(), s.mask.end(), -1);
        for (const auto stop : {kEos, kTurnEnd, kToolResponse})
            s.mask[static_cast<std::size_t>(stop / 32)] &= static_cast<std::int32_t>(~(1u << (stop % 32)));
        s.masked = true;
        return;
    }
    std::int64_t shape[1] = {static_cast<std::int64_t>(s.mask.size())};
    DLTensor bitmask{};
    bitmask.data = s.mask.data();
    bitmask.device = DLDevice{kDLCPU, 0};
    bitmask.ndim = 1;
    bitmask.dtype = xgrammar::GetBitmaskDLType();
    bitmask.shape = shape;
    s.masked = s.matcher->FillNextTokenBitmask(&bitmask);
    // The answer may instead begin with the thought channel.
    if (s.masked && s.grammar == Sequence::Grammar::MayThink)
        s.mask[kChannel / 32] = static_cast<std::int32_t>(static_cast<std::uint32_t>(s.mask[kChannel / 32]) | (1u << (kChannel % 32)));
    // An answer repeating itself ends now where the grammar would let its turn
    // end (its free text, before or between tool calls), never inside a call
    // or a JSON value: the grammar's own mask then, until it may (a value
    // looping inside is cut kLoopEndGrace tokens on, emit()). Once a call is complete the end
    // is <|tool_response> where the grammar allows it, the turn's native end
    // after calls (llm_http reports "tool_calls" from the calls parsed either
    // way); <turn|> otherwise.
    if (s.end_answer && !s.in_thought && s.grammar == Sequence::Grammar::On) {
        const auto allows = [&](std::int32_t t) {
            return !s.masked || (static_cast<std::uint32_t>(s.mask[static_cast<std::size_t>(t / 32)]) & (1u << (t % 32))) != 0;
        };
        const bool after_calls = s.called && s.masked && allows(kToolResponse);
        if (after_calls || allows(kTurnEnd)) {
            const auto end = after_calls ? kToolResponse : kTurnEnd;
            s.mask.assign(static_cast<std::size_t>(GrammarCompiler::bitmask_words()), 0);
            s.mask[static_cast<std::size_t>(end / 32)] = static_cast<std::int32_t>(1u << (end % 32));
            s.masked = true;
        }
    }
    no_new_thought();
}

// DRY (SamplingParams::dry_multiplier): the words that would extend a run of
// words the thought already holds, and what each one's logit loses. The
// thought's last tokens are a suffix; wherever its last token stood before
// (within the last dry_last_n tokens of the thought), the tokens before both
// are matched backwards (never across a breaker, at most kDryMaxRun tokens),
// and the token that followed there is penalized by the longest such match:
// multiplier * base^(words - allowed), from `allowed` words on.
//
// In words, not tokens: a run's length is the words begun in it (tokens with
// a leading space), and only a token that begins a word is penalized.
// Measured 2026-11-11 with the token form (llama.cpp's) on 160 real
// requests: the thought could not write a long name twice
// ("molKeunMix_deepnavyV2EPS" came out "molKeunMix_deennavyV2EPS",
// "molKeunMix_深navyV2EPS"), and 4 to 8 of 54 image calls then named a model
// that does not exist. A name is one word here, and its inner pieces are
// never penalized; its first token can be, like any word's, after a run of
// repeated words before it (the thought then says something else there,
// rather than a broken name). A token of a space and punctuation (" (", " -")
// counts as a word. (A script without spaces has no word starts: nothing is
// penalized there, and the loop stop still ends its loops.)
//
// Only inside the thought channel, and not on a row that must close it. A few
// hundred comparisons a token (the last token's earlier places are few), on
// the host while the card runs the step.
constexpr float kDryMaxPenalty = 1.0e4f;

void Engine::fill_dry(Sequence& s) const {
    s.dry.clear();
    const auto& p = s.sampling;
    if (p.dry_multiplier <= 0.0 || !s.in_thought || s.close_thought) return;
    const std::size_t end = s.tokens.size();
    const std::size_t window = static_cast<std::size_t>(std::max(0, p.dry_last_n));
    const std::size_t from = std::max(s.thought_from, end > window ? end - window : 0);
    if (end < from + 2) return;
    const auto& t = s.tokens;
    const auto last = t[end - 1];
    if (dry_breaker_[static_cast<std::size_t>(last)] != 0) return;
    const auto allowed = static_cast<std::size_t>(std::max(1, p.dry_allowed_length));
    for (std::size_t i = from; i + 1 < end; ++i) {
        if (t[i] != last) continue;
        // (only a token that begins a word is penalized)
        const auto next = t[i + 1];
        if (dry_word_[static_cast<std::size_t>(next)] == 0) continue;
        // (the run ending at i that equals the one ending at the thought's
        // end, and the words begun in it)
        std::size_t length = 1, words = dry_word_[static_cast<std::size_t>(last)];
        while (length < static_cast<std::size_t>(kDryMaxRun) && i >= from + length && t[i - length] == t[end - 1 - length]
               && dry_breaker_[static_cast<std::size_t>(t[i - length])] == 0) {
            words += dry_word_[static_cast<std::size_t>(t[i - length])];
            ++length;
        }
        if (words < allowed) continue;
        const auto penalty = static_cast<float>(std::min<double>(
            kDryMaxPenalty, p.dry_multiplier * std::pow(p.dry_base, static_cast<double>(words - allowed))));
        const auto at = std::find_if(s.dry.begin(), s.dry.end(), [&](const auto& e) { return e.first == next; });
        if (at == s.dry.end()) s.dry.emplace_back(next, penalty);
        else at->second = std::max(at->second, penalty);
    }
}

// Every sampled row of the step drawn together: one argmax over the greedy
// rows, one top-k and top-p pick over the top-k rows (each scaled by its
// temperature), one sorted top-p draw over the rows without a top-k (each
// with its own uniform from its own generator, drawn here), and the
// log-probabilities of the rows that want them; all copied to pinned host
// memory, nothing waited on (Drawn). A row at a time, each sequence's
// .item() and copies waited on the card in turn: it sat idle 0.8 ms between
// decode steps at four conversations (and a row without a top-k, or with
// log-probabilities, still waited five times). Rows that have failed their
// grammar, or that it leaves no token, are left for emit() to fail.
Engine::Drawn Engine::draw_all(std::vector<Pending>& rows, const torch::Tensor& allowed) {
    Drawn out;
    auto& host = out.host;
    std::vector<std::int64_t> greedy, sampled, whole;   // indices into rows
    std::vector<float> inverse_temperature, whole_inverse, whole_top_p;
    std::vector<double> whole_u;
    // (a top-k row picked on the card: its k, top_p and uniform; a lazy row's
    // uniform is drawn on the host when its row is reached, 0 here)
    std::vector<std::int64_t> sampled_k;
    std::vector<double> sampled_top_p, sampled_u;
    std::int64_t kmax = 0, tmax = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& s = *rows[i].s;
        const auto& p = s.sampling;
        if (!s.grammar_error.empty()) continue;
        // (a row its grammar leaves no token: emit() fails it)
        if (s.masked && std::all_of(s.mask.begin(), s.mask.end(), [](std::int32_t w) { return w == 0; })) continue;
        if (p.temperature <= 0.0) {
            greedy.push_back(static_cast<std::int64_t>(i));
        } else if (p.top_k > 0) {
            sampled.push_back(static_cast<std::int64_t>(i));
            inverse_temperature.push_back(inverse(p.temperature));
            const auto k = std::min<std::int64_t>(p.top_k, rows[i].row.size(0));
            kmax = std::max(kmax, k);
            sampled_k.push_back(k);
            sampled_top_p.push_back(p.top_p);
            sampled_u.push_back(rows[i].lazy ? 0.0 : std::uniform_real_distribution<double>(0.0, 1.0)(s.rng));
        } else {
            // (its one uniform of the token)
            whole.push_back(static_cast<std::int64_t>(i));
            whole_inverse.push_back(inverse(p.temperature));
            whole_top_p.push_back(static_cast<float>(p.top_p));
            whole_u.push_back(std::uniform_real_distribution<double>(0.0, 1.0)(s.rng));
        }
        if (p.logprobs) tmax = std::max<std::int64_t>(tmax, std::min(p.top_logprobs, 20));
    }
    if (greedy.empty() && sampled.empty() && whole.empty()) return out;
    const auto device = rows.front().row.device();
    // Every row's token on the card, -1 where drawn on the host (a lazy row)
    // or not drawn (a failed grammar): what a step launched from these tokens
    // reads (launch_chained).
    out.tokens = torch::full({static_cast<std::int64_t>(rows.size())}, -1,
                             torch::TensorOptions().dtype(torch::kInt64).device(device));
    // Small host vectors to the card through pinned memory: a copy from
    // pageable memory waits for the stream first (CUDA syncs it before the
    // copy), which held the top-k draw until the whole step was done and
    // launched its kernels only then (measured: a sampled reply 1.5% slower
    // than a greedy one). A pinned source is held by the copy until it lands.
    auto upload = [&](auto& v, torch::ScalarType type) {
        if (sizeof(v[0]) != c10::elementSize(type)) throw std::logic_error("gemma4 engine: an upload of another element size");
        auto pinned = torch::empty({static_cast<std::int64_t>(v.size())},
                                   torch::TensorOptions().dtype(type).device(torch::kCPU).pinned_memory(true));
        if (!v.empty()) std::memcpy(pinned.data_ptr(), v.data(), v.size() * sizeof(v[0]));
        return pinned.to(device, true);
    };
    // The chosen rows as one matrix, each grammar-masked row by its mask.
    auto gather = [&](const std::vector<std::int64_t>& which) {
        std::vector<torch::Tensor> list;
        std::vector<std::int64_t> at, mask_rows;
        for (std::size_t j = 0; j < which.size(); ++j) {
            const auto& row = rows[static_cast<std::size_t>(which[j])];
            list.push_back(row.row);
            if (row.s->masked) {
                at.push_back(static_cast<std::int64_t>(j));
                mask_rows.push_back(row.s->mask_row);
            }
        }
        auto m = torch::stack(list);
        if (!at.empty()) {
            const auto ia = upload(at, torch::kInt64), im = upload(mask_rows, torch::kInt64);
            m.index_put_({ia}, m.index_select(0, ia).masked_fill(allowed.index_select(0, im).logical_not(),
                                                               -std::numeric_limits<float>::infinity()));
        }
        // DRY: each penalized token's logit less its penalty (fill_dry), one
        // scatter for the group's rows that have any.
        std::vector<std::int64_t> dry_rows, dry_tokens;
        std::vector<float> dry_penalties;
        for (std::size_t j = 0; j < which.size(); ++j) {
            const auto& row = rows[static_cast<std::size_t>(which[j])];
            // (a draft's rows too: every row of a reply that may open no thought)
            if (row.s->block_channel) {
                dry_rows.push_back(static_cast<std::int64_t>(j));
                dry_tokens.push_back(kChannel);
                dry_penalties.push_back(-std::numeric_limits<float>::infinity());
            }
            if (row.lazy) continue;
            for (const auto& [token, penalty] : row.s->dry) {
                dry_rows.push_back(static_cast<std::int64_t>(j));
                dry_tokens.push_back(token);
                dry_penalties.push_back(-penalty);
            }
        }
        if (!dry_rows.empty())
            m.index_put_({upload(dry_rows, torch::kInt64), upload(dry_tokens, torch::kInt64)},
                         upload(dry_penalties, torch::kFloat32).to(m.dtype()), true);
        return m;
    };
    auto to_host = [&](const torch::Tensor& t) {
        auto h = torch::empty(t.sizes(), t.options().device(torch::kCPU).pinned_memory(true));
        h.copy_(t, true);
        host.push_back(h);
        return h;
    };
    // The log-probabilities of a group's rows that want them: the model's own
    // (before any grammar mask or temperature) of `chosen`'s tokens ([rows,
    // width]: the token drawn, or each top-k candidate), and the best tmax.
    struct Logprobs {
        std::vector<std::int64_t> at;   // the rows, by place in the group
        std::int64_t width = 0;
        torch::Tensor chosen, top_values, top_indices;   // pinned host
    };
    auto logprobs_of = [&](const std::vector<std::int64_t>& which, const torch::Tensor& chosen) {
        Logprobs out;
        std::vector<torch::Tensor> list;
        for (std::size_t j = 0; j < which.size(); ++j) {
            const auto& row = rows[static_cast<std::size_t>(which[j])];
            if (!row.s->sampling.logprobs) continue;
            out.at.push_back(static_cast<std::int64_t>(j));
            list.push_back(row.row);
        }
        if (list.empty()) return out;
        const auto all = torch::log_softmax(torch::stack(list), -1);
        const auto picked = chosen.dim() == 1 ? chosen.unsqueeze(1) : chosen;
        out.width = picked.size(1);
        out.chosen = to_host(all.gather(1, picked.index_select(0, upload(out.at, torch::kInt64))).contiguous());
        if (tmax > 0) {
            const auto [v, ix] = torch::topk(all, tmax);
            out.top_values = to_host(v.contiguous());
            out.top_indices = to_host(ix.contiguous());
        }
        return out;
    };
    torch::Tensor tokens, values, indices, whole_tokens, picked_tokens, picks;
    Logprobs greedy_lp, sampled_lp, whole_lp;
    if (!greedy.empty()) {
        const auto chosen = gather(greedy).argmax(-1);
        tokens = to_host(chosen);
        out.tokens.index_put_({upload(greedy, torch::kInt64)}, chosen);
        greedy_lp = logprobs_of(greedy, chosen);
    }
    if (!sampled.empty()) {
        // Each row's k largest scaled logits (largest first) and the top-p
        // pick among them on the card: the candidates' softmax (a masked
        // one, -inf, has none), the shortest prefix whose sum reaches top_p,
        // counting a candidate while the sum before it is short; the uniform
        // times that sum; the first candidate with any probability where the
        // running sum passes it, else the last such in the prefix.
        torch::Tensor ix, chosen, pick;
        const auto vocab = rows[static_cast<std::size_t>(sampled.front())].row.size(0);
        if (topk_sample_fits(vocab, kmax)) {
            // In two launches (§7 item 8; torch::topk and the pick's chain
            // were about seventeen), the pick made as emit() makes a lazy
            // row's, its sums in the same order (its exponentials the
            // card's, which may differ from the host's in the last bit).
            const auto draw = topk_sample(gather(sampled), upload(inverse_temperature, torch::kFloat32),
                                          upload(sampled_k, torch::kInt64), upload(sampled_top_p, torch::kFloat64),
                                          upload(sampled_u, torch::kFloat64), kmax);
            values = to_host(draw.values);
            ix = draw.indices;
            chosen = draw.tokens;
            pick = draw.picks;
        } else {
            // (past the kernels' k: torch::topk, and the pick by the same
            // rule in tensor operations, whose sums are the card's reductions)
            const auto t = upload(inverse_temperature, torch::kFloat32).unsqueeze(1);
            const auto [v, top_ix] = torch::topk(gather(sampled) * t, kmax);   // sorted, largest first
            ix = top_ix;
            values = to_host(v.contiguous());
            const auto S = static_cast<std::int64_t>(sampled.size());
            const auto col = torch::arange(kmax, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0);
            const auto valid = col < upload(sampled_k, torch::kInt64).unsqueeze(1);
            const auto vd = v.to(torch::kFloat64);
            auto pr = torch::where((vd != -std::numeric_limits<double>::infinity()) & valid,
                                   torch::exp(vd - vd.narrow(1, 0, 1)), torch::zeros_like(vd));
            pr = pr / pr.sum(1, true);
            const auto cum = pr.cumsum(1);
            const auto before = torch::cat({torch::zeros({S, 1}, vd.options()), cum.narrow(1, 0, kmax - 1)}, 1);
            auto prefix = (before < upload(sampled_top_p, torch::kFloat64).unsqueeze(1)) & valid;
            prefix.select(1, 0).fill_(true);
            const auto n = prefix.sum(1);
            const auto kept = cum.gather(1, (n - 1).unsqueeze(1));
            const auto target = upload(sampled_u, torch::kFloat64).unsqueeze(1) * kept;
            const auto live = (pr > 0) & prefix;
            const auto passed = (cum > target) & live;
            const auto first = passed.to(torch::kInt64).argmax(1);
            const auto last_live = (live.to(torch::kInt64) * (col + 1)).argmax(1);
            pick = torch::where(passed.any(1), first, last_live);
            chosen = ix.gather(1, pick.unsqueeze(1)).squeeze(1);
        }
        indices = to_host(ix.contiguous());
        sampled_lp = logprobs_of(sampled, ix);
        picked_tokens = to_host(chosen);
        picks = to_host(pick);
        // (a lazy row's token stays -1 on the card: drawn on the host)
        std::vector<std::int64_t> eager_rows, eager_at;
        for (std::size_t j = 0; j < sampled.size(); ++j)
            if (!rows[static_cast<std::size_t>(sampled[j])].lazy) {
                eager_rows.push_back(sampled[j]);
                eager_at.push_back(static_cast<std::int64_t>(j));
            }
        if (!eager_rows.empty())
            out.tokens.index_put_({upload(eager_rows, torch::kInt64)}, chosen.index_select(0, upload(eager_at, torch::kInt64)));
    }
    if (!whole.empty()) {
        // Top-p over the whole vocabulary: the probabilities sorted, the
        // smallest prefix reaching top_p kept (tokens with any probability
        // only: the grammar's masked-out ones, and underflow, sort last), the
        // row's uniform scaled to what is kept, and the token where the
        // running sum passes it (rounding cannot carry it past the cut).
        const auto scaled = gather(whole) * upload(whole_inverse, torch::kFloat32).unsqueeze(1);
        const auto [sorted, order] = torch::sort(torch::softmax(scaled, -1), -1, true);
        const auto cumulative = sorted.cumsum(-1);
        const auto live = sorted.gt(0).sum(-1).clamp_min(1);
        const auto cut = torch::minimum(
            live, (cumulative.lt(upload(whole_top_p, torch::kFloat32).unsqueeze(1)).sum(-1) + 1).clamp_min(1));
        const auto kept = cumulative.gather(1, (cut - 1).unsqueeze(1));
        // (u times what is kept in double, then float, as the sum it is compared with)
        const auto target = (upload(whole_u, torch::kFloat64).unsqueeze(1) * kept.to(torch::kFloat64)).to(torch::kFloat32);
        const auto pick = torch::minimum(torch::searchsorted(cumulative, target, false, true).squeeze(1), cut - 1);
        const auto chosen = order.gather(1, pick.unsqueeze(1)).squeeze(1);
        whole_tokens = to_host(chosen);
        out.tokens.index_put_({upload(whole, torch::kInt64)}, chosen);
        whole_lp = logprobs_of(whole, chosen);
    }
    // Nothing waited on: the rows are filled from the pinned buffers once
    // `ready` has passed (Drawn::fill, finish_sample).
    out.ready.record(at::cuda::getCurrentCUDAStream());
    out.fill = [=](std::vector<Pending>& filled) {
        const auto attach = [&](const std::vector<std::int64_t>& which, const Logprobs& lp) {
            for (std::size_t n = 0; n < lp.at.size(); ++n) {
                auto& row = filled[static_cast<std::size_t>(which[static_cast<std::size_t>(lp.at[n])])];
                row.chosen_logprobs = lp.chosen.data_ptr<float>() + static_cast<std::int64_t>(n) * lp.width;
                if (tmax == 0) continue;
                row.top_values = lp.top_values.data_ptr<float>() + static_cast<std::int64_t>(n) * tmax;
                row.top_indices = lp.top_indices.data_ptr<std::int64_t>() + static_cast<std::int64_t>(n) * tmax;
                row.top_n = std::min<std::int64_t>(tmax, std::min(row.s->sampling.top_logprobs, 20));
            }
        };
        for (std::size_t j = 0; j < greedy.size(); ++j)
            filled[static_cast<std::size_t>(greedy[j])].token = static_cast<std::int32_t>(tokens.data_ptr<std::int64_t>()[j]);
        for (std::size_t j = 0; j < whole.size(); ++j)
            filled[static_cast<std::size_t>(whole[j])].token =
                static_cast<std::int32_t>(whole_tokens.data_ptr<std::int64_t>()[j]);
        for (std::size_t j = 0; j < sampled.size(); ++j) {
            auto& row = filled[static_cast<std::size_t>(sampled[j])];
            row.k = std::min<std::int64_t>(row.s->sampling.top_k, row.row.size(0));
            if (row.lazy) {
                row.values = values.data_ptr<float>() + j * static_cast<std::size_t>(kmax);
                row.indices = indices.data_ptr<std::int64_t>() + j * static_cast<std::size_t>(kmax);
            } else {
                row.token = static_cast<std::int32_t>(picked_tokens.data_ptr<std::int64_t>()[j]);
                row.pick = picks.data_ptr<std::int64_t>()[j];
            }
        }
        attach(greedy, greedy_lp);
        attach(sampled, sampled_lp);
        attach(whole, whole_lp);
    };
    return out;
}

bool Engine::emit(const Pending& row) {
    auto& s = *row.s;
    auto fail = [&](std::string error) {
        GenerationEvent failed;
        failed.kind = GenerationEvent::Kind::Failed;
        failed.error = std::move(error);
        failed.prompt_tokens = s.prompt_len;
        failed.cached_tokens = s.cached;
        failed.completion_tokens = s.generated;
        s.stream->push(std::move(failed));
        return true;
    };
    if (!s.grammar_error.empty()) return fail("structured output: " + s.grammar_error);
    const auto& p = s.sampling;
    if (s.masked && std::all_of(s.mask.begin(), s.mask.end(), [](std::int32_t w) { return w == 0; }))
        return fail("structured output: the grammar allows no next token");
    // (every other row the batched draw served: drawn there, masked there)
    if (row.token < 0 && !row.values) return fail("the engine drew no token for this row");

    std::int32_t token = row.token;
    std::int64_t pick = 0;   // a top-k row's candidate
    if (row.values) {
        // The top-k of the scaled row, largest first, from the batched draw.
        const auto k = row.k;
        const float* values = row.values;
        // Their softmax (a masked-out token, -inf, has probability 0).
        std::vector<double> pr(static_cast<std::size_t>(k), 0.0);
        double z = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            if (values[i] == -std::numeric_limits<float>::infinity()) continue;
            pr[static_cast<std::size_t>(i)] = std::exp(static_cast<double>(values[i]) - static_cast<double>(values[0]));
            z += pr[static_cast<std::size_t>(i)];
        }
        for (auto& x : pr) x /= z;
        double kept = 0;
        std::int64_t n = 0;
        while (n < k && (n == 0 || kept < p.top_p)) kept += pr[static_cast<std::size_t>(n++)];
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(s.rng) * kept, acc = 0;
        // Should rounding carry u past the last bucket, the last token with
        // any probability is taken, never one the grammar masked out.
        for (std::int64_t i = 0; i < n; ++i) {
            if (pr[static_cast<std::size_t>(i)] <= 0) continue;
            pick = i;
            acc += pr[static_cast<std::size_t>(i)];
            if (u < acc) break;
        }
        token = static_cast<std::int32_t>(row.indices[pick]);
    }
    // Log-probabilities are the model's own, before any grammar mask.
    TokenLogprob lp;
    if (p.logprobs) {
        if (!row.chosen_logprobs) return fail("the engine drew no log-probabilities for this row");
        lp.id = token;
        // (a top-k row's candidates: picked here for a lazy row, on the card
        // otherwise; any other row's one chosen token)
        lp.logprob = row.chosen_logprobs[row.values ? pick : row.pick];
        for (std::int64_t j = 0; j < row.top_n; ++j)
            lp.top.emplace_back(static_cast<std::int32_t>(row.top_indices[j]), row.top_values[j]);
    }

    // The thought channel's length, for the thinking budget (fill_mask).
    if (token == kChannel) {
        // (thought_tokens counts on from a reply's earlier thought: a thought
        // closed at its budget and opened again, measured 3,291 tokens
        // against a budget of 2,500, closes at its first sentence end)
        s.in_thought = true;
        s.thought_from = s.tokens.size() + 1;
        s.close_thought = false;
    } else if (token == kChannelEnd) {
        s.in_thought = false;
        s.close_thought = false;
        s.answer_from = s.tokens.size() + 1;
    } else if (s.in_thought) {
        ++s.thought_tokens;
    } else if (token == kToolCallEnd) {
        s.called = true;
    }

    switch (s.grammar) {
        case Sequence::Grammar::MayThink:
            if (token == kChannel) {
                s.grammar = Sequence::Grammar::Thinking;
                break;
            }
            s.grammar = Sequence::Grammar::On;
            [[fallthrough]];
        case Sequence::Grammar::On:
            // Sampled from inside the mask, so a refusal is the grammar engine's defect.
            if (!s.matcher->AcceptToken(token))
                return fail("structured output: the grammar refused token " + std::to_string(token) + " it had allowed");
            break;
        case Sequence::Grammar::Thinking:
            if (token == kChannelEnd) s.grammar = Sequence::Grammar::On;
            break;
        case Sequence::Grammar::Off:
            break;
    }

    s.tokens.push_back(token);
    ++s.generated;
    if (!s.dry.empty()) {
        ++s.dry_steps;
        s.dry.clear();
    }

    // A thought that has spent its budget closes at its next sentence end (or
    // kThoughtGrace past it); one repeating itself closes at once: the next
    // token is the channel's end (fill_mask), and the answer follows. An
    // answer repeating itself ends at its next token where its turn may end
    // (fill_mask: never inside a tool call, which would not parse). The run
    // found has gone out already, streamed: it is not taken back.
    if (s.in_thought && token != kChannel && !s.close_thought) {
        const auto budget = p.thinking_budget;
        // (the text of up to `n` tokens before this one, within the thought)
        const auto text_before = [&](std::size_t n) {
            const std::size_t last = s.tokens.size() - 1;
            const std::size_t first = last > s.thought_from + n ? last - n : s.thought_from;
            std::string text;
            for (std::size_t k = first; k < last; ++k) text += tok_.piece_text(s.tokens[k]);
            return text;
        };
        if (repeating(s.tokens, s.thought_from, kLoopThoughtSpan)) {
            s.close_thought = true;
            s.cut += fmt::format("{}thought closed after {} tokens: it repeated itself", s.cut.empty() ? "" : "; ", s.thought_tokens);
        } else if (budget >= 0 && s.thought_tokens >= budget
                   && (ends_sentence(text_before(3), tok_.piece_text(token)) || s.thought_tokens >= budget + kThoughtGrace)) {
            s.close_thought = true;
            s.cut += fmt::format("{}thought closed at its budget ({} tokens)", s.cut.empty() ? "" : "; ", s.thought_tokens);
        }
    } else if (!s.in_thought && token != kChannelEnd && !s.end_answer
               && repeating(s.tokens, std::max<std::size_t>(s.answer_from, static_cast<std::size_t>(s.prompt_len)), kLoopAnswerSpan)) {
        s.end_answer = true;
        s.end_answer_at = s.generated;
        s.cut += fmt::format("{}answer repeating itself after {} tokens: ended where its turn may end",
                             s.cut.empty() ? "" : "; ", s.generated);
    }
    GenerationEvent delta;
    delta.prompt_tokens = s.prompt_len;
    delta.cached_tokens = s.cached;
    delta.completion_tokens = s.generated;
    if (s.generated == 1) {
        // (the first token: the consumer's first-token time and rate start here)
        delta.made = std::chrono::steady_clock::now();
        delta.waited = std::chrono::duration<double>(s.stream->waited()).count();
    }
    auto finish = [&](std::string reason) {
        delta.text += s.held + s.decoder.finish();
        s.held.clear();
        if (!delta.text.empty() || !delta.ids.empty()) s.stream->push(delta);
        GenerationEvent done;
        done.kind = GenerationEvent::Kind::Finished;
        done.finish_reason = std::move(reason);
        done.prompt_tokens = s.prompt_len;
        done.cached_tokens = s.cached;
        done.completion_tokens = s.generated;
        done.cut = s.cut;
        done.dry_steps = s.dry_steps;
        s.stream->push(std::move(done));
        return true;
    };
    // Stop tokens end the turn and are not part of the output (nor are their
    // log-probabilities: one went out only when text was held back with it).
    // <|tool_response> ends a turn that made tool calls: the client runs them.
    if (token == gemma4::kEos || token == gemma4::kTurnEnd) return finish("stop");
    if (token == gemma4::kToolResponse) return finish("tool_calls");

    if (p.logprobs) delta.logprobs.push_back(lp);
    delta.ids.push_back(token);
    s.held += s.decoder.push(token);
    // Jump-forward (§5.6): what the grammar now allows as the only
    // continuation is the reply's at once, read with its last token in the
    // next decode step (sampled after the last of them), a few at a time.
    // (Not where log-probabilities are asked for: the model drew none of them.)
    if (config_.jump_forward && s.grammar == Sequence::Grammar::On && !p.logprobs) {
        for (const auto f : forced_after(s, token, std::min(kMaxForced, p.max_tokens - s.generated))) {
            s.tokens.push_back(f);
            ++s.generated;
            delta.ids.push_back(f);
            s.held += s.decoder.push(f);
            forced_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (s.generated >= p.max_tokens) return finish("length");
    // (fill_mask ends a repeating answer at its next token wherever the turn
    // may end; still going this much later, it is inside a value it will not
    // leave)
    if (s.end_answer && s.generated - s.end_answer_at >= kLoopEndGrace) {
        s.cut += fmt::format("; cut after {} tokens: still repeating inside a value its grammar does not let end", s.generated);
        return finish("length");
    }
    delta.text = std::move(s.held);
    s.held.clear();
    s.stream->push(std::move(delta));
    return false;
}

}  // namespace foxburrow::gemma4
