#include "foxburrow/joycaption.hpp"
#include "foxburrow/content_digest.hpp"

#include "foxburrow/cuda_arena.hpp"   // LifetimeScope -- weights are not Transient

#include "foxburrow/image_io.hpp"
#include "foxburrow/safetensors.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <optional>
#include <stdexcept>

namespace foxburrow {

JoyCaption::JoyCaption(SigLIP2Vision vision, LlavaProjector proj,
                       Llama3Model llm, Llama3Tokenizer tok,
                       torch::Device dev)
    : vision_(std::move(vision)),
      proj_(std::move(proj)),
      llm_(std::move(llm)),
      tok_(std::move(tok)),
      device_(dev)
{}

// SERIAL disk-read phase: tokenizer + mmap/parse of every shard. VlmModel's
// materialise() runs this under the global disk-loader gate, then releases the
// permit before build_from_shards (the parallel-safe GPU phase).
JoyCaption::ShardSet JoyCaption::open_shards(
    const std::filesystem::path& model_dir, const DirectoryContentIdentity* source)
{
    namespace fs = std::filesystem;

    ShardSet out;
    // 1. Tokenizer.
    out.tok = Llama3Tokenizer::load(model_dir / "tokenizer.json",
        source ? std::optional<FileVersion>{source->member_version(model_dir / "tokenizer.json")}
               : std::nullopt);

    // 2. Discover + open safetensors shards.
    std::vector<fs::path> shard_paths;
    for (auto& entry : fs::directory_iterator(model_dir)) {
        const auto& p = entry.path();
        const auto name = p.filename().string();
        if (name.rfind("model-", 0) == 0 &&
            name.find(".safetensors") != std::string::npos)
        {
            shard_paths.push_back(p);
        }
    }
    std::sort(shard_paths.begin(), shard_paths.end());
    if (shard_paths.empty()) {
        throw std::runtime_error("JoyCaption: no model-*.safetensors in " + model_dir.string());
    }
    for (const auto& p : shard_paths) {
        out.shards.push_back(SafetensorsFile::open(p,
            source ? std::optional<FileVersion>{source->member_version(p)} : std::nullopt));
        spdlog::info("JoyCaption: opened shard {} ({} tensors, {} MiB)",
                     p.filename().string(),
                     out.shards.back()->tensor_count(),
                     out.shards.back()->file_size() / (1024 * 1024));
    }
    return out;
}

// Parallel-safe GPU phase: build modules, ->to(device, bf16), load_from, sync.
// Runs AFTER the disk gate is released so a cold load doesn't hold a global
// permit through the H2D copies + dtype conversion.
std::unique_ptr<JoyCaption> JoyCaption::build_from_shards(
    ShardSet&& ss, torch::Device device)
{
    torch::NoGradGuard ng;
    // WEIGHTS, not Transient (section 0.1). The nested load_from calls carry
    // their own scopes now, but the ->to(device, bf16) that PRECEDES each one is
    // what actually allocates the module's storage -- load_from only fills it.
    // Without a scope here those three materialisations are Transient while the
    // fills that follow are Weights, which is the worst of both: the storage
    // lives in a lane band and the loader believes it is arena-backed.
    fb::LifetimeScope _fb_weights(fb::Lifetime::Weights);
    const auto& shards = ss.shards;

    auto t0 = std::chrono::steady_clock::now();

    SigLIP2Config vcfg;
    auto vision = SigLIP2Vision(vcfg);
    vision->to(device, at::kBFloat16);
    vision->load_from(shards, device);

    auto proj = LlavaProjector(vcfg.hidden_size, 4096);
    proj->to(device, at::kBFloat16);
    proj->load_from(shards, device);

    Llama3Config lcfg;
    auto llm = Llama3Model(lcfg);
    llm->to(device, at::kBFloat16);
    llm->load_from(shards, device);

    if (device.is_cuda()) {
        cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(device.index()).stream());
    }

    auto t1 = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    spdlog::info("JoyCaption loaded onto {} in {} ms", device.str(), ms);

    return std::unique_ptr<JoyCaption>(
        new JoyCaption(vision, proj, llm, std::move(ss.tok), device));
}

std::unique_ptr<JoyCaption> JoyCaption::load(
    const std::filesystem::path& model_dir,
    torch::Device device)
{
    auto ss = open_shards(model_dir);
    return build_from_shards(std::move(ss), device);
}

torch::Tensor JoyCaption::preprocess_image_(const torch::Tensor& hwc_u8) const {
    TORCH_CHECK(hwc_u8.dim() == 3, "JoyCaption: image must be HWC");
    TORCH_CHECK(hwc_u8.scalar_type() == at::kByte, "JoyCaption: image must be uint8");
    // Normalise to 3 channels. Covered 4 and 1 but fell through on 2
    // (grey+alpha), handing a 2-channel buffer to a resize + patch path that
    // reads H*W*3 — the heap over-read class round 3 closed on the SDXL enhance
    // path, at a site that fix did not reach.
    auto img = foxburrow::to_rgb_hwc(hwc_u8);
    // Lanczos resize to 384×384 (matches SiglipImageProcessor resample=1).
    auto resized = lanczos_resize_u8(img, 384, 384);

    // To bf16 [-1, 1], BCHW.
    auto f = resized.to(at::kFloat).div_(255.0).sub_(0.5).div_(0.5);
    f = f.permute({2, 0, 1}).contiguous().unsqueeze(0);  // [1, 3, 384, 384]
    return f.to(device_, at::kBFloat16);
}

torch::Tensor JoyCaption::encode_image_(const torch::Tensor& pixel_values) const {
    auto feats = vision_->forward_features(pixel_values);  // [B, 729, 1152]
    auto proj  = proj_->forward(feats);                    // [B, 729, 4096]
    return proj;
}

// Top-p sample, fully on the input device. Returns a 0-D int64 tensor with
// the chosen token id. Caller does ONE .item() if it needs the host value.
//
// All intermediate work (sort, softmax, cumsum, mask, multinomial, gather)
// is enqueued on the device's default stream — no .item() in this function,
// no host↔device transfer. Removes ~4 per-token sync stalls (~3-5 ms each).
//
// `gen` is a PER-CALL generator (nullopt → libtorch's default generator). A
// dedicated per-call generator keeps two concurrent captions on a shared
// (immutable) JoyCaption from stomping each other's RNG state — and avoids the
// global at::manual_seed mutation the old single-instance path relied on.
static torch::Tensor sample_top_p_dev(const torch::Tensor& logits,
                                      double temperature,
                                      double top_p,
                                      const std::optional<at::Generator>& gen)
{
    // Greedy fast path.
    if (temperature <= 0.0) {
        return std::get<1>(logits.flatten().max(0));
    }

    auto scaled = logits.to(at::kFloat).flatten() / temperature;

    auto sorted_pair = scaled.sort(/*dim=*/-1, /*descending=*/true);
    auto sorted_logits  = std::get<0>(sorted_pair);
    auto sorted_indices = std::get<1>(sorted_pair);

    auto probs   = torch::softmax(sorted_logits, /*dim=*/-1);
    auto cumprob = probs.cumsum(-1);

    // Build keep mask. Position k is kept iff the cumulative prob BEFORE k
    // is < top_p; the top token (k=0) is always kept. This guarantees we
    // include the first token that crosses the threshold without an
    // explicit shift+index_put combo.
    auto shifted = torch::cat({
        torch::zeros({1}, cumprob.options()),
        cumprob.slice(0, 0, cumprob.size(0) - 1)
    });
    auto keep   = shifted.lt(top_p).to(probs.dtype());
    auto masked = probs * keep;
    masked = masked / masked.sum();

    // CUDA-side multinomial — libtorch supports this directly. Pass the
    // per-call generator so concurrent captions stay independent + deterministic.
    auto pick = torch::multinomial(masked, /*num_samples=*/1, /*replacement=*/false, gen);
    // Gather via index_select to stay capture-safe (avoids the .item()
    // shortcut some libtorch builds take for integer-style indexing).
    return sorted_indices.index_select(0, pick).squeeze();
}

std::string JoyCaption::caption(
    const std::vector<std::uint8_t>& image_bytes,
    const std::string& system_prompt,
    const std::string& user_prompt,
    const JoyCaptionOptions& opts) const
{
    auto img = decode_image_bytes(image_bytes, /*prefer_rgba=*/false);
    return caption_from_tensor(img, system_prompt, user_prompt, opts);
}

std::string JoyCaption::caption_from_tensor(
    const torch::Tensor& image_hwc_u8,
    const std::string& system_prompt,
    const std::string& user_prompt,
    const JoyCaptionOptions& opts) const
{
    torch::NoGradGuard ng;
    auto t_total0 = std::chrono::steady_clock::now();

    // ---- Preprocess image ----
    auto pixel_values = preprocess_image_(image_hwc_u8);

    // ---- Vision + projector ----
    auto t_v0 = std::chrono::steady_clock::now();
    auto image_features = encode_image_(pixel_values);   // [1, 729, 4096]
    auto t_v1 = std::chrono::steady_clock::now();

    // ---- Tokenize prompt ----
    auto prompt_ids = tok_.apply_joycaption_template(system_prompt, user_prompt);

    // Find the image token position (single occurrence of 128077).
    int64_t image_pos = -1;
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == tok_.image_token_id()) {
            image_pos = static_cast<int64_t>(i);
            break;
        }
    }
    if (image_pos < 0) {
        throw std::runtime_error("JoyCaption: image token id 128077 not in prompt");
    }

    // ---- Build prefill input embeddings ----
    // Replace the single image token at image_pos with num_image_tokens
    // image embeddings. Final length = prompt_ids.size() - 1 + 729.
    auto ids_tensor = torch::from_blob(
        const_cast<std::int64_t*>(prompt_ids.data()),
        {1, static_cast<int64_t>(prompt_ids.size())},
        torch::TensorOptions().dtype(at::kLong)).clone().to(device_);

    auto text_embeds = llm_->embed(ids_tensor);  // [1, T_prompt, 4096] bf16

    auto pre  = text_embeds.slice(1, 0, image_pos);
    auto post = text_embeds.slice(1, image_pos + 1,
                                  static_cast<int64_t>(prompt_ids.size()));
    auto prefill_embeds = torch::cat({pre, image_features, post}, /*dim=*/1);
    const int64_t T_prefill = prefill_embeds.size(1);

    // ---- KV cache: size for prefill + max_new_tokens ----
    // Clamp max_new_tokens: the KV cache AND the generation loop are sized from it, but
    // admission reserves a flat budget — an unclamped caller value would OOM the card.
    // 4096 covers any real caption.
    const int64_t max_new = std::clamp<int64_t>(opts.max_new_tokens, 1, 4096);
    const int64_t max_seq = T_prefill + max_new + 8;
    auto caches = llm_->alloc_kv_cache(/*batch=*/1, max_seq, device_);

    // ---- Prefill ----
    auto t_p0 = std::chrono::steady_clock::now();
    auto logits = llm_->forward(prefill_embeds, /*pos_offset=*/0, caches);
    // logits: [1, T_prefill, vocab] — we want the last position.
    auto last_logits = logits.index({0, T_prefill - 1});  // [vocab]

    // EOS set.
    auto eos = opts.eos_ids.empty() ? tok_.eos_ids() : opts.eos_ids;
    auto is_eos = [&](std::int64_t id) {
        return std::find(eos.begin(), eos.end(), id) != eos.end();
    };

    // Per-call generator so CUDA multinomial is deterministic when the caller
    // asks for it WITHOUT touching the global default generator — two captions
    // can run concurrently on this shared (immutable) instance. ONLY seed == -1
    // is the random sentinel; every other value (including other negatives) is a
    // valid signed seed, reinterpreted into uint64 exactly like the other pipes.
    std::optional<at::Generator> gen;
    if (device_.is_cuda()) {
        auto g = at::cuda::detail::createCUDAGenerator(device_.index());
        if (opts.seed != -1) g.set_current_seed(static_cast<uint64_t>(opts.seed));
        else                 g.seed();   // random nondeterministic seed
        gen = g;
    } else {
        auto g = at::detail::createCPUGenerator();
        if (opts.seed != -1) g.set_current_seed(static_cast<uint64_t>(opts.seed));
        else                 g.seed();
        gen = g;
    }

    std::vector<std::int64_t> out_ids;
    out_ids.reserve(max_new);

    // Sample first token. The result is a 0-D int64 CUDA tensor; one .item()
    // here is the only host↔device sync in the per-token critical path.
    auto next_id_dev = sample_top_p_dev(last_logits, opts.temperature, opts.top_p, gen);
    auto next_id = next_id_dev.item<std::int64_t>();
    if (is_eos(next_id)) {
        return "";
    }
    out_ids.push_back(next_id);

    auto t_p1 = std::chrono::steady_clock::now();

    // ---- Decode loop ----
    //
    // We tried capturing the per-token forward into a CUDAGraph; it didn't
    // help. With the fused NF4 GEMV kernel already deployed, CPU launch
    // overhead per op (~1-5 µs at the libtorch dispatcher level × ~700 ops)
    // is ~1-3 ms / token — meaningfully less than the ~40 ms of actual
    // GPU work the bf16 path is doing. The captured version was actually
    // slower because index_select + index_copy_ over a full-length KV slab
    // forces SDPA into its math/efficient backend instead of the no-mask
    // flash path. So we keep the simpler eager loop and look for the real
    // win in kernel-level work (custom flash-decode, better GEMV occupancy).
    auto tok_buf = torch::empty({1, 1},
        torch::TensorOptions().dtype(at::kLong).device(device_));

    int generated = 1;
    while (generated < max_new) {
        tok_buf.view({1}).copy_(next_id_dev.view({1}));
        auto emb = llm_->embed(tok_buf);
        auto step_logits = llm_->forward(emb,
            /*pos_offset=*/T_prefill + generated - 1, caches);
        auto step_last = step_logits.select(0, 0).select(0, 0);
        next_id_dev = sample_top_p_dev(step_last, opts.temperature, opts.top_p, gen);
        next_id = next_id_dev.item<std::int64_t>();
        if (is_eos(next_id)) break;
        out_ids.push_back(next_id);
        ++generated;
    }

    if (device_.is_cuda()) {
        cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(device_.index()).stream());
    }

    auto t_total1 = std::chrono::steady_clock::now();
    auto ms_total   = std::chrono::duration_cast<std::chrono::milliseconds>(t_total1 - t_total0).count();
    auto ms_vision  = std::chrono::duration_cast<std::chrono::milliseconds>(t_v1 - t_v0).count();
    auto ms_prefill = std::chrono::duration_cast<std::chrono::milliseconds>(t_p1 - t_p0).count();
    spdlog::info("JoyCaption: total={} ms vision={} ms prefill={} ms decode={} tokens (~{} ms/tok)",
                 ms_total, ms_vision, ms_prefill, out_ids.size(),
                 out_ids.empty() ? 0 : (ms_total - ms_vision - ms_prefill) / std::max<int64_t>(1, out_ids.size()));

    return tok_.decode(out_ids, /*skip_specials=*/true);
}

}  // namespace foxburrow
