#pragma once

// The Gemma 4 serving engine for one LLM card (LLM_DESIGN §5): continuous
// batching over a paged KV cache, admission that refuses at once, sampling,
// detokenisation and stop handling. Requests come in as token ids (the API
// layer renders the chat template and tokenises); results go out as events on
// the request's own queue, which an HTTP thread drains as it streams.
//
// One engine thread runs the card. Each step it reads every running
// sequence's next token (decode) and, within the step's token budget, the
// next prompt chunk of sequences still reading their prompt; a chunk never
// splits an image's tokens. Logits are taken only where a token is sampled.

#include "foxburrow/gemma4_gemv.hpp"   // ExpertScratch
#include "foxburrow/gemma4_grammar.hpp"
#include "foxburrow/gemma4_kv.hpp"
#include "foxburrow/gemma4_kv_host.hpp"
#include "foxburrow/gemma4_model.hpp"
#include "foxburrow/gemma4_tokenizer.hpp"

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace foxburrow::gemma4 {

// DRY: the longest run matched, in tokens. SamplingParams::dry_allowed_length
// (in words) is at most this: a run of 64 tokens holds 64 words at the very
// most, so a larger allowance could never penalize; one near it rarely does.
inline constexpr std::int64_t kDryMaxRun = 64;

struct SamplingParams {
    double temperature = 1.0;          // 0: greedy
    double top_p = 0.95;
    int top_k = 64;                    // 0: no top-k
    std::optional<std::uint64_t> seed;
    std::int64_t max_tokens = 1024;
    bool logprobs = false;
    int top_logprobs = 0;              // 0..20
    // Tokens the thought channel may take; when they are spent the engine
    // closes the channel, so the answer is always reached. -1: no budget.
    std::int64_t thinking_budget = -1;
    // DRY ("don't repeat yourself"), inside the thought channel only: a word
    // that would extend a run of words the thought already holds is
    // penalized, its first token's logit less dry_multiplier * dry_base^(words
    // in the run - dry_allowed_length), for runs of dry_allowed_length words
    // or more found in the thought's last dry_last_n tokens (a run never
    // crosses a line break or a breaker: Engine::dry_breaker_; lengths are in
    // words, Engine::fill_dry). 0: off. The answer, a tool call's or a
    // grammar's, is never penalized.
    //
    // On for every reply that thinks (owner, 2026-11-11: not optional), at
    // 0.8, 1.75, 3 words; a request's own fields replace them (0 turns it off:
    // a comparison's). Measured on 160 real requests, each with the same seed
    // off and on: no model name broken (0 of 57 image calls), repeated thought
    // lines 3.3% -> 0.2%, tool calls and thought lengths the same. It does not
    // shorten a thought that goes on without repeating itself: the thinking
    // budget does.
    //
    // Its cost, one stream, off and on alternating: none for a reply under a
    // grammar (the bot's chat, which sends tools: 196.4 and 195.9 tok/s; such
    // a reply never drafts or chains anyway). A reply with no grammar loses
    // drafts and chained steps while it thinks (may_draft, chainable: a
    // chained step is all its replies or none): 223.7 -> 210.9 tok/s, 6%, on
    // a tool-free request that thinks (the bot's compaction, in the
    // background). The engine check and bench tools run with it on, as prod.
    double dry_multiplier = 0.8;
    double dry_base = 1.75;
    int dry_allowed_length = 3;
    int dry_last_n = 4096;
};

struct GenerationRequest {
    std::vector<std::int32_t> prompt;
    std::vector<ImageSpan> images;
    // bf16 [tokens, 1152], the encoder's native width (the card projects):
    // the images sent with data, in prompt order.
    torch::Tensor image_embeddings;
    std::vector<std::size_t> images_by_reference;   // indices of images sent without data
    SamplingParams sampling;
    // Structured output or tool calls: every token of the answer must keep it
    // inside this grammar.
    std::optional<Constraint> constraint;
};

struct TokenLogprob {
    std::int32_t id = 0;
    float logprob = 0.f;
    std::vector<std::pair<std::int32_t, float>> top;
};

// Stop strings are the API layer's: they apply to the content, after the
// reasoning and tool calls are separated, so the engine stops only on stop
// tokens, max_tokens, or a cancelled stream.
struct GenerationEvent {
    enum class Kind { Delta, Finished, Failed } kind = Kind::Delta;
    std::string text;                  // Delta: newly released text (special tokens included)
    std::vector<std::int32_t> ids;     // Delta: the tokens behind it
    std::vector<TokenLogprob> logprobs;
    std::string finish_reason;         // Finished: "stop", "length", "tool_calls"
    std::string error;                 // Failed
    // The Delta of a reply's first token: when the engine made it, and how
    // long the request had waited (queued, parked) by then: its first token's
    // time and the reply's rate leave the waits out, wherever the consumer
    // reads it.
    std::chrono::steady_clock::time_point made{};
    double waited = 0;
    // Delta, Finished and Failed: the prompt, its cached part, the tokens
    // sampled so far (a stop token included). A reply the API layer ends at
    // a stop string reports the Delta's.
    std::int64_t prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0;
    // Finished: what the engine itself cut short, for the log ("" when nothing):
    // a thought closed at its budget or for repeating itself, an answer
    // stopped for repeating itself.
    std::string cut;
    // Finished: the tokens drawn with a DRY penalty on some candidate
    // (SamplingParams::dry_multiplier).
    std::int64_t dry_steps = 0;
};

// The consumer's end of one request.
class GenerationStream {
public:
    // Next event, or nullopt when `deadline` passes first or the wait for
    // admission ends (the consumer looks for a client that left then).
    std::optional<GenerationEvent> next(std::chrono::steady_clock::time_point deadline);
    // The client left: the engine frees the sequence at its next step (or
    // drops the request from the queue).
    void cancel() { cancelled_.store(true, std::memory_order_release); }
    bool cancelled() const { return cancelled_.load(std::memory_order_acquire); }
    void push(GenerationEvent event);
    // Waiting (queued by Engine::submit_or_wait, or parked while the pool
    // was full) until the engine admits it or fails it; how long it has
    // waited in all.
    bool waiting() const { return waiting_.load(std::memory_order_acquire); }
    std::chrono::steady_clock::duration waited() const;
    void begin_wait();
    void end_wait();
private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<GenerationEvent> events_;
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> waiting_{false};
    std::chrono::steady_clock::time_point wait_from_{};   // (under mu_) the wait under way began
    std::chrono::steady_clock::duration waited_{};        // (under mu_) the waits ended
    bool wait_ended_ = false;   // (under mu_) not yet seen by next()
};

struct EngineConfig {
    int slots = 32;
    std::int64_t context = 65536;
    std::int64_t step_tokens = 2048;   // most new tokens one step reads
    std::int64_t pages = 0;            // KV pool pages (set from the card's room)
    // A sequence's KV reservation: its prompt and this much of its reply,
    // grown by as much again as the reply reaches it (the pool holds what
    // replies use, not what max_tokens allows: a request without max_tokens
    // was given the rest of the context and held it all from admission).
    // (The engine check sets it small, so a short reply grows and parks.)
    std::int64_t reply_reserve = 1024;
    // A probe: the engine captures its decode graphs and runs the largest
    // steps it would take (a whole step of prompt at the context's end, as
    // one part and as one part a slot; an eager decode of every slot past
    // the graphs), then serves nothing. What the card gave them beyond the
    // pool is the working set the real pool leaves room for (LlmService).
    bool measure = false;
    // The KV pool's element (LLM_DESIGN §5.2, [llm] kv_dtype): bf16, or fp8
    // (kFloat8_e4m3fn, kFloat8_e5m2) at half the bytes a page, so twice the
    // pages in the same room (kv_page_bytes).
    torch::ScalarType kv_dtype = torch::kBFloat16;
    // Model-free speculation (LLM_DESIGN §5.7): a reply whose last tokens
    // occurred earlier in its conversation is given what followed them there
    // as a draft, read with its next token in the same decode step and kept
    // while the draws agree ([llm] speculate).
    bool speculate = true;
    // Jump-forward (§5.6): what a grammar forces taken without a draw (off:
    // the engine check's comparison).
    bool jump_forward = true;
    // The overlap (§5.1): a decode step whose replies simply go on launched
    // from the step before's tokens on the card, before the host delivers
    // those (off: the engine check's comparison).
    bool overlap = true;
    // The CPU KV tier (LLM_DESIGN §5.4, gemma4_kv_host.hpp): warm prefix
    // pages kept in the burrow's host memory domain once the card lets them
    // go (needs a host pool for `llm-kv`; the service's engine only).
    bool host_tier = false;
};

// The KV pool's element by its [llm] kv_dtype name: "bf16", "fp8_e4m3" or
// "fp8_e5m2" (std::invalid_argument for any other).
torch::ScalarType kv_dtype_named(const std::string& name);
// The bytes one KV page takes with that element (its five layer slots).
std::int64_t kv_page_bytes(torch::ScalarType kv_dtype);

class Engine {
public:
    Engine(const Weights& weights, const Gemma4Tokenizer& tokenizer, EngineConfig config);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    struct Submitted {
        Refusal refusal = Refusal::None;
        std::vector<std::size_t> missing_images;   // ImageMissing: indices into the request's images
        std::shared_ptr<GenerationStream> stream;
        std::int64_t cached_tokens = 0;            // admitted: the prompt tokens the cache held
    };
    // Admission happens here, at once; an admitted request is running from
    // the next step on.
    Submitted submit(GenerationRequest request);
    // As submit(), but a request the card cannot take now (every slot in use,
    // or the KV cache full) waits, and is admitted once room frees, the ones
    // that fit in arrival order: its stream says it is waiting and yields
    // nothing until then. Refused at once only what can never be taken
    // (Context, Capacity) or lacks its images (ImageMissing). No bound on
    // the queue (as vLLM's): a client that leaves cancels its stream and
    // leaves it. (submit() goes ahead of any waiting: the bot's requests
    // either start now or go to another provider.)
    Submitted submit_or_wait(GenerationRequest request);
    // Requests waiting now.
    std::size_t waiting() const { return waiting_count_.load(std::memory_order_acquire); }
    // Several requests admitted at once and handed to the engine together, so
    // they enter the same step (a check of the batched paths needs that; the
    // endpoint submits one at a time).
    std::vector<Submitted> submit_all(std::vector<GenerationRequest> requests);

    KvManager::Stats kv_stats() const { return kv_.stats(); }
    // A probe's (EngineConfig::measure) failure, empty when its steps ran.
    const std::string& measure_failure() const { return measure_failure_; }
    // Sequences parked so far (the pool could not fund a reply's growth).
    std::uint64_t parks() const { return parks_.load(std::memory_order_relaxed); }
    // Draft tokens read so far (speculation), and of them those kept.
    std::uint64_t drafted() const { return drafted_.load(std::memory_order_relaxed); }
    std::uint64_t kept() const { return kept_.load(std::memory_order_relaxed); }
    // Tokens a grammar forced so far (jump-forward), taken without a draw.
    std::uint64_t forced() const { return forced_.load(std::memory_order_relaxed); }
    // Decode steps launched chained so far (the overlap).
    std::uint64_t chained() const { return chained_.load(std::memory_order_relaxed); }
    const EngineConfig& config() const { return config_; }

private:
    struct Sequence;
    struct StepBatch;
    struct DecodeGraph;
    const Weights& w_;
    const Gemma4Tokenizer& tok_;
    // The special tokens as grammar-bitmask words and their bits (forced_length).
    std::vector<std::pair<std::size_t, std::uint32_t>> special_bits_;
    EngineConfig config_;
    KvManager kv_;
    // config.pages pages for the manager, then one scratch page the padding
    // rows of a captured decode step write into.
    torch::Tensor pool_;
    // (after kv_ and pool_: ended before them)
    std::unique_ptr<KvHostTier> host_;
    torch::Tensor sliding_inv_freq_, global_inv_freq_;
    std::array<LayerSlot, 30> slots_;

    // A lane a forward runs on: its stream, and a second one for the routed
    // experts (the dense MLP and the experts read the same inputs and are
    // summed after, so each layer runs the experts there while the MLP runs
    // on the lane's own, forked and joined by these events, in the captured
    // graphs too). Decode steps run on a high-priority lane, prompt chunks on
    // a low-priority one beside them: a decode step in a prompt chunk's step
    // waited for the whole chunk (three conversations at 105 tok/s fell to
    // 3.8 while a 30K prompt was read). Made on the engine thread (loop).
    // The lanes meet on the card where pages change hands: a chunk starts
    // after every decode step queued before it (decoded_, recorded after
    // each), whose pages it may have been given or may share.
    struct Lane {
        std::optional<c10::cuda::CUDAStream> main, experts;
        std::vector<at::cuda::CUDAEvent> fork, join;
        // The keys its steps' global layers form ahead for parts of more than
        // one row, a context's at most (prompt_key_scratch): a prompt chunk's,
        // and a decode step's drafts or forced tokens.
        torch::Tensor prompt_keys;
        // Its steps' routed-expert pairs (expert_scratch), at its largest
        // step's (prompt: max_step_tokens; decode: every slot at
        // kMaxDecodeRows); none on a lane whose steps never take the grouped
        // path.
        std::optional<ExpertScratch> expert_pairs;
    };
    // The most tokens one step on the prompt lane reads: its budget
    // (step_tokens), and the rest of the one image a chunk's budget ends
    // inside, which is read whole (an image is at most kMaxSoftTokens).
    std::int64_t max_step_tokens() const;
    Lane decode_lane_, prompt_lane_;
    at::cuda::CUDAEvent decoded_{cudaEventDisableTiming};

    // Decode steps of up to every slot (32 at most) replay a CUDA graph
    // captured per batch bucket at startup, over these static inputs. Row
    // `config.slots` of the page tables is the padding rows' scratch row.
    std::vector<std::unique_ptr<DecodeGraph>> graphs_;
    std::string measure_failure_;
    // The probe's steps (EngineConfig::measure), on the engine thread.
    void run_largest_steps();
    torch::Tensor g_tokens_, g_positions64_, g_positions_, g_rows_, g_visible_, g_sample_, g_tables_;
    torch::Tensor g_live_;   // int32 [1]: the replayed step's real rows (the rest pad its bucket)
    torch::Tensor bit_shifts_;   // int32 0..31 on the card: unpacks grammar bitmasks
    // DRY (SamplingParams::dry_multiplier): the tokens a repeated run never
    // crosses (a line break in them, or one of : " * as the whole token, and
    // every special token), by id; and this step's penalties of a sequence
    // (fill_dry, before its draw).
    std::vector<std::uint8_t> dry_breaker_;
    std::vector<std::uint8_t> dry_word_;   // the tokens that begin a word (a leading space), by id
    void fill_dry(Sequence& s) const;
    std::int64_t table_pages_ = 0;
    // The static inputs' pinned host side (for the page tables, a mirror of
    // the card's), copied without a wait; free again once the last replay's
    // copies are done (replay_inputs_copied_).
    torch::Tensor h_tokens_, h_positions64_, h_positions_, h_rows_, h_visible_, h_tables_;
    at::cuda::CUDAEvent replay_inputs_copied_{cudaEventDisableTiming};
    void capture_graphs();

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<Sequence>> incoming_;
    std::vector<std::unique_ptr<Sequence>> running_;
    bool stopping_ = false;
    bool captured_ = false;
    std::thread thread_;

    // Requests waiting for room (submit_or_wait), and sequences parked when
    // the pool could not fund a reply's growth (in front of the others,
    // oldest first; they resume from the prefix cache with their sampling
    // state). The engine thread admits every one that fits, in that order: a
    // request that does not fit holds back no smaller request behind it, but
    // a parked reply that does not fit holds back every entry behind it (its
    // room is not taken by later arrivals). submit() is not held back.
    struct Waiting {
        GenerationRequest request;              // (a parked sequence: empty)
        std::shared_ptr<GenerationStream> stream;
        std::vector<Digest> hashes;             // its tokens' chain hashes (admission's prefix match)
        std::unique_ptr<Sequence> parked;
    };
    std::mutex waiting_mu_;
    std::deque<Waiting> waiting_;
    std::uint64_t enqueued_ = 0;               // (under waiting_mu_) entries ever queued
    bool closed_ = false;                      // (under waiting_mu_) the engine has ended: nothing waits
    // (under waiting_mu_) A park under way: its replies' pages are room
    // before they are in the queue, and a request that comes meanwhile
    // joins the queue behind them rather than taking that room.
    bool parking_ = false;
    // (written under mu_ too, so the engine thread's sleep cannot miss it)
    std::atomic<std::size_t> waiting_count_{0};
    std::atomic<std::uint64_t> next_order_{0};
    std::atomic<std::uint64_t> parks_{0};
    std::atomic<std::uint64_t> drafted_{0}, kept_{0}, forced_{0}, chained_{0};
    // (the engine thread) Speculation's measurements, moving averages in
    // ms: a graphed decode step with no draft by bucket, and what a draft
    // row adds to one by its conversation's length (a row also reads its
    // conversation's keys: below 4K, 8K, 16K, 32K, and past), each taken
    // only with no prompt chunk beside it.
    std::array<double, 8> plain_ms_{};
    std::array<double, 5> row_ms_{};
    // (the engine thread) The queue is looked over again once a sequence has
    // ended since its last look, something was queued, kWaitRetry passed
    // (sliding pages leave as sequences read on: room with none ended), or
    // nothing runs (admission hashes nothing: entries carry their hashes).
    static constexpr auto kWaitRetry = std::chrono::milliseconds(50);
    // Decode steps a reply may skip in a row for want of growth, waiting for
    // newer replies to read themselves back, before it parks itself instead.
    static constexpr int kMaxDeferredSteps = 64;
    std::uint64_t ended_ = 0, tried_ended_ = 0, tried_enqueued_ = 0;
    std::chrono::steady_clock::time_point tried_at_{};
    // The engine thread: every waiting entry that fits now, in order, into
    // running_ (the ones whose clients left dropped first).
    void admit_waiting();
    // The engine thread, before a step's decodes: each decoding sequence's
    // reservation grown past its next token, oldest first; while the pool
    // cannot fund one, the newest running sequence that came by
    // submit_or_wait (else the newest; never one whose chunk is in flight)
    // is parked, the sequence itself if it is that one.
    void reserve_decodes();
    // A parked sequence admitted again: from its cached prefix, reading the
    // rest as a prompt (the last chunk samples its next token).
    Submitted readmit(Sequence& s, const std::vector<Digest>& hashes, bool cached);
    // The engine's end: every waiting request failed, and none queued after.
    void fail_waiting(const std::string& why);
    static void fail_waiter(const Waiting& w, const std::string& why);
    static void fail_stream(GenerationStream& stream, std::int64_t prompt, std::int64_t cached, std::int64_t generated,
                            const std::string& why);
    // Each image's embedding row (-1: sent by reference); throws when the
    // rows sent do not match the images sent with data.
    static std::vector<std::int64_t> image_rows(const GenerationRequest& request);
    // A stream whose one event says the request failed (the engine ended).
    static std::shared_ptr<GenerationStream> failed_stream(std::int64_t prompt_tokens, const std::string& why);

    // One sequence's share of a step: tokens [from, to) (past its tokens, its
    // draft's), its last `sampled` rows sampled if `sample` (a draft's part:
    // every row; otherwise the last).
    struct Part { Sequence* s; std::int64_t from, to; bool sample; std::int64_t sampled = 1; };
    // A sampled row of the step and what the batched draw left on the host for
    // it: the token (greedy, or drawn over the whole vocabulary), or the row's
    // top-k (scaled by its temperature, largest first) for the top-p pick;
    // with log-probabilities, the chosen token's (each top-k candidate's, in
    // the same order) and the row's best. Neither token nor top-k: a row the
    // draw left alone (its grammar failed or allows nothing), which emit() fails.
    // (`lazy`: a draft's row, its top-p pick made on the host as the row is
    // reached, so a row past the first disagreement takes no uniform; any
    // other top-k row is picked on the card, `pick` its candidate.)
    struct Pending {
        Sequence* s;
        torch::Tensor row;   // its logits, unmasked
        bool lazy = false;
        std::int32_t token = -1;
        std::int64_t pick = 0;
        const float* values = nullptr;
        const std::int64_t* indices = nullptr;
        std::int64_t k = 0;
        const float* chosen_logprobs = nullptr;
        const float* top_values = nullptr;
        const std::int64_t* top_indices = nullptr;
        std::int64_t top_n = 0;
    };
    // A batched draw under way: the pinned buffers its rows point into (read
    // once `ready` has passed), and every row's token on the card (-1 where
    // it is drawn on the host), for a decode step launched from them.
    struct Drawn {
        std::vector<torch::Tensor> host;
        at::cuda::CUDAEvent ready{cudaEventDisableTiming};
        torch::Tensor tokens;
        // The rows' fields from the pinned buffers (the tokens, the top-k
        // of a lazy row, the log-probabilities), once `ready` has passed.
        std::function<void(std::vector<Pending>&)> fill;
    };
    // A step whose rows are drawn on the card, not yet delivered.
    struct Launched {
        std::vector<Part> parts;
        std::vector<Pending> pending;
        Drawn drawn;
        bool graphed = false;
    };
    // The overlap (§5.1): a decode step launched from the one before's tokens
    // on the card, while the host delivers that one's (the engine thread
    // delivers it first thing in its next pass); and the sequences that
    // ended meanwhile, kept until no step in flight names them.
    std::optional<Launched> inflight_;
    std::vector<std::unique_ptr<Sequence>> retired_;
    bool in_inflight(const Sequence* s) const;
    // The grammar masks made and the draw enqueued, nothing waited on.
    Launched launch_sample(std::vector<Part> parts, const torch::Tensor& logits);
    // Its tokens committed, its draw waited on and delivered, its finished
    // sequences let go (kept in retired_ while `next` names them). Returns
    // when the draw was on the host (speculation's timing).
    std::chrono::steady_clock::time_point finish_sample(Launched& step, const Launched* next);
    // A launched decode step delivered, the next launched first from its
    // tokens on the card when the same replies simply go on (chainable).
    // Returns finish_sample's time.
    std::chrono::steady_clock::time_point deliver(Launched step);
    bool chainable(const Launched& step) const;
    // The chained step (none where a reply's growth or next page cannot be
    // had: the next pass decodes as usual).
    std::optional<Launched> launch_chained(const Launched& step);
    // Whether the sequence drafts at all among `decoding` decodes (§5.7).
    bool may_draft(const Sequence& s, std::size_t decoding) const;
    // How many of a proposed draft's tokens pay for their rows: the i-th
    // only while its chance of being kept (the reply's rate, to the i-th
    // power) times `token_ms` (a token's cost in a step without drafts at
    // this batch) covers a row at the conversation's length (not measured
    // there yet: the nearest shorter length's, a lower bound: a row costs
    // more the longer); every one while either is unmeasured (drafts are
    // read to measure them).
    std::size_t draft_pays(const Sequence& s, std::size_t proposed, double token_ms) const;

    // The prompt chunk in flight on the prompt lane, at most one: its parts,
    // its sampled rows' logits, its end on the card. Its sequences' pages are
    // the card's until it ends: a sequence that left waits for it.
    struct Chunk {
        std::vector<Part> parts;
        torch::Tensor logits;
        at::cuda::CUDAEvent done;
    };
    std::optional<Chunk> chunk_;
    // (engine thread) The Sequence::order of the read a chunk passed over
    // (served another ahead of it, the oldest, and did not finish it), until
    // a chunk serves it: while it is still the oldest read, each chunk offers
    // it the budget first. (A read, not a flag: one cancelled or parked meanwhile
    // hands no claim to the next oldest, never passed over.)
    std::optional<std::uint64_t> passed_over_;
    // (under mu_) chunks launched (each counted before its landing host
    // function is queued), and the count as of the last landing or
    // settle_lanes: the chunk in flight has landed exactly when the two are
    // equal. A landing counts only if its chunk is the latest launched (a
    // late one of the chunk before cannot pass for it). settle_lanes makes
    // them agree, the landings a sticky error kept from running included.
    std::uint64_t chunks_launched_ = 0, chunks_landed_ = 0;
    std::uintptr_t landing_id_ = 0;   // this engine's id to its chunks' landings (set by loop)
    bool in_chunk(const Sequence* s) const;

    // Admission and the sequence built for an admitted request (out stays
    // empty on a refusal, the request untouched); submit() and submit_all()
    // hand it to the loop. `may_wait`: it came by submit_or_wait. `stream`:
    // the waiting request's own (else a new one); `hashes`: its prompt's.
    Submitted admit_request(GenerationRequest& request, std::unique_ptr<Sequence>& out, bool may_wait,
                            std::shared_ptr<GenerationStream> stream = nullptr,
                            const std::vector<Digest>* hashes = nullptr, bool cached = true);
    void loop();
    bool step();
    // A chunk of prompt reads launched on the prompt lane; its end handled
    // (its tokens committed, its last chunks' first tokens drawn) once the
    // card is done with it.
    void launch_chunk(std::vector<Part> parts);
    void finish_chunk();
    // The next chunk of prompt reads, when none is in flight (`worked` set
    // when one is launched).
    void launch_prompt_chunk(bool& worked);
    // Parts the current stream just ran, none a step in flight names: their
    // tokens committed, the sampled ones' next tokens drawn and delivered,
    // finished sequences released.
    void sample(const std::vector<Part>& parts, const torch::Tensor& logits);
    // The card done with both lanes (a failing step's or the engine's end,
    // before any page goes back), the chunk in flight, if any, dropped.
    void settle_lanes();
    StepBatch build_batch(const std::vector<Part>& parts, const Lane& lane);
    // The logits of the decodes' sampled rows, in order. `drawn` (int64 on
    // the card, a row a part): their input tokens there, not on the host.
    torch::Tensor replay(const std::vector<Part>& decodes, const torch::Tensor* drawn = nullptr);
    // A draft for the sequence's next decode step (§5.7), at most `room`
    // tokens: what followed the longest recent earlier occurrence of its last
    // tokens. Empty where none is strong enough.
    static std::vector<std::int32_t> propose_draft(const Sequence& s, std::int64_t room);
    // Tokens the grammar allows as the only continuation after the one just
    // accepted (jump-forward, §5.6), accepted by its matcher: at most `room`,
    // none where the token boundary they would make is not the tokenizer's own.
    std::vector<std::int32_t> forced_after(Sequence& s, std::int32_t token, std::int64_t room) const;
    std::size_t forced_length(Sequence& s, const std::string& text, std::int64_t room) const;
    torch::Tensor forward(const StepBatch& batch, Lane& lane);
    // The grammar's allowed set for the sequence's next token, computed on
    // the host while the card runs the step.
    static void fill_mask(Sequence& s);
    // Every pending row's draw in a few batched launches, nothing waited on:
    // the rows point into its pinned buffers, valid once `ready` has passed.
    Drawn draw_all(std::vector<Pending>& rows, const torch::Tensor& allowed);
    // The sequence's next token from the batched draw (the top-p pick of a
    // top-k row made here), delivered with the tokens its grammar then
    // forces (forced_after); true when the sequence is finished.
    bool emit(const Pending& row);
};

}  // namespace foxburrow::gemma4
