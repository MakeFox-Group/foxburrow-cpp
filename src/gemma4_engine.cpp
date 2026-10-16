#include "foxburrow/gemma4_engine.hpp"

#include "foxburrow/gemma4_attention.hpp"
#include "foxburrow/gemma4_ops.hpp"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <random>
#include <stdexcept>

namespace foxburrow::gemma4 {

// ---- GenerationStream ---------------------------------------------------------

std::optional<GenerationEvent> GenerationStream::next(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock lock(mu_);
    if (!cv_.wait_until(lock, deadline, [&] { return !events_.empty(); })) return std::nullopt;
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

// ---- Engine state -------------------------------------------------------------

struct Engine::Sequence {
    int slot = -1;
    std::shared_ptr<GenerationStream> stream;
    std::vector<std::int32_t> tokens;   // the prompt, then what has been sampled
    std::int64_t prompt_len = 0;
    std::int64_t cached = 0;            // prompt tokens the prefix cache already held
    std::int64_t computed = 0;          // tokens whose KV is written
    std::vector<ImageSpan> images;
    torch::Tensor image_embeddings;     // native [image tokens, 1152], then projected [.., hidden]
    bool projected = false;
    SamplingParams sampling;
    std::mt19937_64 rng;
    Gemma4Tokenizer::StreamDecoder decoder;
    std::string held;                   // text kept back while it may begin a stop string
    std::int64_t generated = 0;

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
};

Engine::Engine(const Weights& weights, const Gemma4Tokenizer& tokenizer, EngineConfig config)
    : w_(weights), tok_(tokenizer), config_(config),
      kv_(KvLimits{config.pages, config.slots, config.context, config.step_tokens, weights.config.window}),
      slots_(layer_slots(weights.config.global_layer)) {
    const auto device = w_.final_norm.device();
    pool_ = torch::empty({config_.pages, kLayersPerGroup, kRegion},
                         torch::TensorOptions().dtype(torch::kBFloat16).device(device));
    sliding_inv_freq_ = ops::sliding_inv_freq(w_.config, device);
    global_inv_freq_ = ops::global_inv_freq(w_.config, device);
    thread_ = std::thread([this] { loop(); });
}

Engine::~Engine() {
    {
        std::lock_guard lock(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

Engine::Submitted Engine::submit(GenerationRequest request) {
    Submitted result;
    const auto max_new = std::max<std::int64_t>(1, request.sampling.max_tokens);
    auto admission = kv_.admit(request.prompt, request.images, request.images_by_reference, max_new);
    result.refusal = admission.refusal;
    result.missing_images = std::move(admission.missing_images);
    if (result.refusal != Refusal::None) return result;

    auto s = std::make_unique<Sequence>(tok_);
    s->slot = admission.sequence;
    s->stream = std::make_shared<GenerationStream>();
    s->prompt_len = static_cast<std::int64_t>(request.prompt.size());
    s->tokens = std::move(request.prompt);
    s->cached = admission.cached_tokens;
    s->computed = admission.cached_tokens;
    s->images = std::move(request.images);
    s->image_embeddings = std::move(request.image_embeddings);
    s->sampling = std::move(request.sampling);
    s->sampling.max_tokens = max_new;
    s->rng.seed(s->sampling.seed ? *s->sampling.seed : std::random_device{}());
    result.stream = s->stream;
    {
        std::lock_guard lock(mu_);
        incoming_.push_back(std::move(s));
    }
    cv_.notify_all();
    return result;
}

void Engine::loop() {
    const auto device = w_.final_norm.device();
    // cudaSetDevice must precede CUDAGuard on a fresh thread: the guard's
    // device query otherwise probes for a context this thread does not have.
    C10_CUDA_CHECK(cudaSetDevice(device.index()));
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getStreamFromPool(true, device.index());
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    torch::NoGradGuard no_grad;
    for (;;) {
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stopping_ || !incoming_.empty() || !running_.empty(); });
            if (stopping_) break;
            for (auto& s : incoming_) running_.push_back(std::move(s));
            incoming_.clear();
        }
        try {
            if (!step()) {
                // Nothing could be funded this step (every chunk waits on the
                // shared reserve another sequence's chunk holds): look again
                // shortly rather than spinning.
                std::unique_lock lock(mu_);
                cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
        } catch (const std::exception& e) {
            // A failed step fails every sequence in it; the card stays up.
            spdlog::error("gemma4 engine: step failed: {}", e.what());
            for (auto& s : running_) {
                GenerationEvent event;
                event.kind = GenerationEvent::Kind::Failed;
                event.error = e.what();
                s->stream->push(std::move(event));
                kv_.release(s->slot);
            }
            running_.clear();
        }
    }
    for (auto& s : running_) kv_.release(s->slot);
    running_.clear();
}

bool Engine::step() {
    // Clients that left: free their sequences now.
    std::erase_if(running_, [&](const std::unique_ptr<Sequence>& s) {
        if (!s->stream->cancelled()) return false;
        kv_.release(s->slot);
        return true;
    });
    if (running_.empty()) return false;

    struct Part { Sequence* s; std::int64_t from, to; bool sample; };
    std::vector<Part> parts;
    std::int64_t budget = config_.step_tokens;
    // Every decode first: one token each, so prompt reads never stall them.
    for (auto& s : running_) {
        if (s->computed < s->prompt_len) continue;
        const auto from = s->computed;
        if (!kv_.prepare(s->slot, from, from + 1)) continue;
        parts.push_back({s.get(), from, from + 1, true});
        --budget;
    }
    // Then prompt chunks in admission order, never splitting an image.
    for (auto& s : running_) {
        if (s->computed >= s->prompt_len || budget <= 0) continue;
        const auto from = s->computed;
        auto to = std::min(s->prompt_len, from + budget);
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
        parts.push_back({s.get(), from, to, to == s->prompt_len});
        budget -= to - from;
    }
    if (parts.empty()) return false;

    // Host-side batch.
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
    std::int64_t at = 0;
    for (const auto& p : parts) {
        auto& s = *p.s;
        for (int g = 0; g < kGroups; ++g) {
            const auto& table = kv_.page_table(s.slot, g);
            std::copy(table.begin(), table.end(),
                      tables.begin() + static_cast<std::ptrdiff_t>((g * config_.slots + s.slot) * max_pages));
        }
        for (auto pos = p.from; pos < p.to; ++pos, ++at) {
            const auto i = static_cast<std::size_t>(at);
            tokens[i] = s.tokens[static_cast<std::size_t>(pos)];
            positions64[i] = pos;
            positions[i] = static_cast<std::int32_t>(pos);
            rows[i] = s.slot;
            visible[i] = static_cast<std::int32_t>(pos);
            std::int64_t embed_row = 0;
            for (const auto& image : s.images) {
                if (pos >= image.start && pos < image.start + image.length) {
                    visible[i] = static_cast<std::int32_t>(image.start + image.length - 1);
                    image_rows.push_back(at);
                    if (!s.projected) {
                        // The card applies the projector (§6.1): Linear(1152 -> hidden) on rmsnorm_noweight.
                        s.image_embeddings = torch::matmul(
                            ops::rms_norm(s.image_embeddings.to(w_.final_norm.device()), torch::Tensor(), w_.config.rms_eps),
                            w_.vision_projection.t());
                        s.projected = true;
                    }
                    image_parts.push_back(s.image_embeddings[embed_row + (pos - image.start)]);
                    break;
                }
                embed_row += image.length;
            }
        }
        if (p.sample) sample_rows.push_back(at - 1);
    }

    const auto device = w_.final_norm.device();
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
    batch.sample_rows = to_device(sample_rows, torch::kInt64);
    if (!image_rows.empty()) {
        batch.image_rows = to_device(image_rows, torch::kInt64);
        batch.image_embeds = torch::stack(image_parts);
    }

    const auto logits = forward(batch);

    std::int64_t sampled = 0;
    std::vector<Sequence*> finished;
    for (const auto& p : parts) {
        auto& s = *p.s;
        s.computed = p.to;
        kv_.commit(s.slot, std::span<const std::int32_t>(s.tokens).first(static_cast<std::size_t>(s.computed)));
        if (p.sample && emit(s, logits[sampled++])) finished.push_back(&s);
    }
    for (auto* s : finished) kv_.release(s->slot);
    std::erase_if(running_, [&](const std::unique_ptr<Sequence>& s) {
        return std::find(finished.begin(), finished.end(), s.get()) != finished.end();
    });
    return true;
}

torch::Tensor Engine::forward(const StepBatch& b) {
    const auto& c = w_.config;
    const auto T = b.tokens.size(0);
    auto x = ops::embed(w_, b.tokens);
    if (b.image_rows.defined()) x.index_copy_(0, b.image_rows, b.image_embeds.to(x.scalar_type()));
    for (std::size_t l = 0; l < w_.layers.size(); ++l) {
        const auto& L = w_.layers[l];
        const auto slot = slots_[l];
        const std::int64_t D = L.global ? c.global_head_dim : c.sliding_head_dim;
        const std::int64_t kvh = L.global ? c.global_kv_heads : c.sliding_kv_heads;
        const auto& inv = L.global ? global_inv_freq_ : sliding_inv_freq_;
        const auto h = ops::rms_norm(x, L.input_norm, c.rms_eps);
        const auto q = ops::rope(ops::rms_norm(ops::linear(h, L.q, true).view({T, c.heads, D}), L.q_norm, c.rms_eps),
                                 b.positions64, inv).contiguous();
        const auto t = ops::linear(h, L.k, true).view({T, kvh, D});
        torch::Tensor attn;
        if (L.global) {
            const auto n = ops::rms_norm(t, torch::Tensor(), c.rms_eps).contiguous();
            kv_write_global(pool_, slot.slot, n, b.attention);
            attn = attention_global(q, pool_, slot.slot, L.k_norm, inv, b.attention);
        } else {
            const auto k = ops::rope(ops::rms_norm(t, L.k_norm, c.rms_eps), b.positions64, inv).contiguous();
            const auto v = ops::rms_norm(ops::linear(h, L.v, true).view({T, kvh, D}), torch::Tensor(), c.rms_eps).contiguous();
            kv_write_sliding(pool_, slot.group, slot.slot, k, v, b.attention);
            attn = attention_sliding(q, pool_, slot.group, slot.slot, b.attention, c.window);
        }
        x = x + ops::rms_norm(ops::linear(attn.reshape({T, c.heads * D}), L.o, true), L.post_attention_norm, c.rms_eps);
        x = (x + ops::feed_forward(w_, L, x, true)) * static_cast<double>(L.layer_scalar);
    }
    const auto hidden = ops::rms_norm(x.index_select(0, b.sample_rows), w_.final_norm, c.rms_eps);
    return ops::logits(w_, hidden);
}

bool Engine::emit(Sequence& s, const torch::Tensor& logits_row) {
    const auto& p = s.sampling;
    TokenLogprob lp;
    torch::Tensor logprobs;
    if (p.logprobs) logprobs = torch::log_softmax(logits_row, -1);

    std::int32_t token;
    if (p.temperature <= 0.0) {
        token = static_cast<std::int32_t>(logits_row.argmax().item<std::int64_t>());
    } else {
        const auto scaled = logits_row / p.temperature;
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        if (p.top_k > 0) {
            const auto k = std::min<std::int64_t>(p.top_k, logits_row.size(0));
            const auto [values, indices] = torch::topk(scaled, k);   // sorted, largest first
            const auto probs = torch::softmax(values, -1).to(torch::kCPU);
            const auto idx = indices.to(torch::kCPU);
            const auto* pr = probs.data_ptr<float>();
            double kept = 0;
            std::int64_t n = 0;
            while (n < k && (n == 0 || kept < p.top_p)) kept += pr[n++];
            double u = uniform(s.rng) * kept, acc = 0;
            std::int64_t pick = n - 1;
            for (std::int64_t i = 0; i < n; ++i) {
                acc += pr[i];
                if (u < acc) { pick = i; break; }
            }
            token = static_cast<std::int32_t>(idx[pick].item<std::int64_t>());
        } else {
            const auto [sorted, order] = torch::sort(torch::softmax(scaled, -1), -1, true);
            const auto cumulative = sorted.cumsum(0);
            const auto cut = std::max<std::int64_t>(1, cumulative.lt(p.top_p).sum().item<std::int64_t>() + 1);
            const auto kept = cumulative[std::min(cut, cumulative.size(0)) - 1].item<double>();
            const auto u = torch::full({1}, uniform(s.rng) * kept, cumulative.options());
            const auto pick = std::min<std::int64_t>(torch::searchsorted(cumulative, u, false, true).item<std::int64_t>(), cut - 1);
            token = static_cast<std::int32_t>(order[pick].item<std::int64_t>());
        }
    }
    if (p.logprobs) {
        lp.id = token;
        lp.logprob = logprobs[token].item<float>();
        if (p.top_logprobs > 0) {
            const auto [values, indices] = torch::topk(logprobs, std::min(p.top_logprobs, 20));
            const auto v = values.to(torch::kCPU), i = indices.to(torch::kCPU);
            for (std::int64_t j = 0; j < v.size(0); ++j)
                lp.top.emplace_back(static_cast<std::int32_t>(i[j].item<std::int64_t>()), v[j].item<float>());
        }
    }

    s.tokens.push_back(token);
    ++s.generated;
    GenerationEvent delta;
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
        s.stream->push(std::move(done));
        return true;
    };
    if (p.logprobs) delta.logprobs.push_back(lp);
    // Stop tokens end the turn and are not part of the output. <|tool_response>
    // ends a turn that made tool calls: the client runs them.
    if (token == gemma4::kEos || token == gemma4::kTurnEnd) return finish("stop");
    if (token == gemma4::kToolResponse) return finish("tool_calls");

    delta.ids.push_back(token);
    s.held += s.decoder.push(token);
    if (s.generated >= p.max_tokens) return finish("length");
    delta.text = std::move(s.held);
    s.held.clear();
    s.stream->push(std::move(delta));
    return false;
}

}  // namespace foxburrow::gemma4
