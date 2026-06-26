// Flux2Pipeline — production wrapper for FLUX.2-klein text-to-image.
//
// Mirrors ZImagePipeline's shape: a bundle of 3 SafetensorsFile shared_ptrs
// (DiT + VAE + text encoder), lazy per-component load with VRAMRegistry
// residency, and a generate() that runs the same DAG-ready stages used
// from flux2_stages.cpp.

#include "foxburrow/flux2_pipeline.hpp"

#include "foxburrow/flux2_dit.hpp"
#include "foxburrow/component_id.hpp"            // content_tag / payload_hash_of
#include "foxburrow/component_module_cache.hpp"  // content-addressed shared VAE cache
#include "foxburrow/stage_bus.hpp"   // ComponentLoadScope / stage_model_or (load timing)
#include "foxburrow/flux2_vae.hpp"
#include "foxburrow/module_bytes.hpp"
#include "foxburrow/noise_blend.hpp"
#include "foxburrow/qwen3_encoder.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/safetensors.hpp"
#include "foxburrow/state_dict_loader.hpp"
#include "foxburrow/cost_model.hpp"
#include "foxburrow/vram_registry.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <random>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

namespace foxburrow {

namespace {

constexpr int kMaxLength      = 512;
constexpr int kVaeStride      = 16;   // 8× conv downsample × 2 patch shuffle
constexpr int kInChannels     = 128;  // DiT in_channels = 32 × 2×2
constexpr int kQwenLayer1     = 8;    // HF hidden_states[9]  (0-idx)
constexpr int kQwenLayer2     = 17;
constexpr int kQwenLayer3     = 26;
constexpr std::int64_t kPadId = 151643;

torch::Tensor make_img_ids(int B, int H, int W, torch::Device device) {
    auto h_axis = torch::arange(H, torch::TensorOptions().dtype(torch::kInt64));
    auto w_axis = torch::arange(W, torch::TensorOptions().dtype(torch::kInt64));
    auto grid = torch::meshgrid({h_axis, w_axis}, "ij");
    auto hh = grid[0].flatten();
    auto ww = grid[1].flatten();
    auto zero = torch::zeros({hh.size(0)}, hh.options());
    auto ids = torch::stack({zero, hh, ww, zero}, /*dim=*/-1);
    return ids.unsqueeze(0).expand({B, -1, -1}).contiguous().to(device);
}
torch::Tensor make_txt_ids(int B, int L, torch::Device device) {
    auto l_axis = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64));
    auto zero = torch::zeros({L}, l_axis.options());
    auto ids = torch::stack({zero, zero, zero, l_axis}, /*dim=*/-1);
    return ids.unsqueeze(0).expand({B, -1, -1}).contiguous().to(device);
}
double generalized_time_snr_shift(double t, double mu, double sigma) {
    return std::exp(mu) / (std::exp(mu) + std::pow(1.0 / t - 1.0, sigma));
}
double compute_empirical_mu(int image_seq_len, int num_steps) {
    constexpr double a1 = 8.73809524e-05, b1 = 1.89833333;
    constexpr double a2 = 0.00016927, b2 = 0.45666666;
    if (image_seq_len > 4300) return a2 * image_seq_len + b2;
    const double m_200 = a2 * image_seq_len + b2;
    const double m_10  = a1 * image_seq_len + b1;
    const double a = (m_200 - m_10) / 190.0;
    const double b = m_200 - 200.0 * a;
    return a * num_steps + b;
}
std::vector<double> get_schedule(int num_steps, int image_seq_len) {
    const double mu = compute_empirical_mu(image_seq_len, num_steps);
    std::vector<double> ts(num_steps + 1);
    for (int i = 0; i <= num_steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / num_steps;
        ts[i] = generalized_time_snr_shift(t, mu, 1.0);
    }
    return ts;
}

// §7.6.2 process-wide content-addressed Flux2 VAE cache, mirroring the SDXL
// CLIP-L/CLIP-G caches and zimage_vae_cache(). The Flux2VAE is stateless across
// forwards (read-only weights), so a byte-identical VAE across checkpoints resolves
// to ONE refcounted GPU copy keyed by content payload. (global_vae_cache() is NOT
// reusable: it hard-codes the AutoencoderKL holder and keys on a source pointer.)
ComponentModuleCache<Flux2VAE>& flux2_vae_cache() {
    static ComponentModuleCache<Flux2VAE> inst;
    return inst;
}

}  // namespace

// ---------------------------------------------------------------------------
// Flux2Pipeline::Impl — owns components + tokens.
// ---------------------------------------------------------------------------
struct Flux2Pipeline::Impl {
    torch::Device device;
    c10::ScalarType inference_dtype;
    const Qwen3Tokenizer& tokenizer;
    Bundle bundle;

    Qwen3Model       qwen{nullptr};
    bool             qwen_loaded = false;
    VRAMRegistry::Token tok_qwen = VRAMRegistry::kInvalidToken;
    Flux2DiT         dit{nullptr};
    bool             dit_loaded = false;
    VRAMRegistry::Token tok_dit = VRAMRegistry::kInvalidToken;
    Flux2VAE         vae{nullptr};
    bool             vae_loaded = false;
    VRAMRegistry::Token tok_vae = VRAMRegistry::kInvalidToken;

    // Per-block streaming state — set up at load_dit time, used by sample().
    std::shared_ptr<SafetensorsFile> dit_file;

    int dit_prefetch_depth = 0;

    // Liveness guard for registry eviction hooks — identical rationale to
    // ZImagePipeline::Impl. The per-device VRAMRegistry stores our unload
    // lambdas and invokes them OUTSIDE its lock; a cross-thread evictor can
    // extract a hook and call it AFTER this Impl was destroyed on a family
    // switch (dispatcher erases the pipeline), reading a freed `device` —
    // a UAF. Each hook captures this shared_ptr by value and checks alive
    // under the mutex before touching `this`, so a dead Impl is a clean
    // no-op. ~Impl flips alive=false then forgets the tokens.
    struct Life { std::mutex m; bool alive = true; };
    std::shared_ptr<Life> life_ = std::make_shared<Life>();

    Impl(torch::Device d, c10::ScalarType dt, const Qwen3Tokenizer& tok)
        : device(d), inference_dtype(dt), tokenizer(tok) {}

    ~Impl() {
        // Block any in-flight eviction hook + make future ones no-op, then
        // forget our registry entries so the ledger's resident_bytes_ is
        // decremented (else each family switch leaks admission capacity)
        // and no dangling hook points at freed members.
        { std::lock_guard<std::mutex> lk(life_->m); life_->alive = false; }
        if (auto* reg = vram_registry_for(device)) {
            if (tok_qwen != VRAMRegistry::kInvalidToken) reg->forget(tok_qwen);
            if (tok_dit  != VRAMRegistry::kInvalidToken) reg->forget(tok_dit);
            // tok_vae is NOT forgotten: the VAE's registry entry belongs to the
            // content-addressed flux2_vae_cache(), not this pipeline. Dropping the
            // `vae` holder member below releases our use_count ref; the cache's
            // eviction hook reclaims the entry once the last holder releases.
        }
        // Release our shared VAE ref so the cache use_count can fall to 1.
        vae = Flux2VAE(nullptr);
    }

    void empty_cache() {
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard g(device);
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
    }

    // Sum the on-disk (serialized) bytes of every file key starting with
    // `prefix`. Used to size ONE streamed layer/block at its real file dtype
    // (fp8/nvfp4/bf16) — the basis for the streaming-peak budget. Mirrors
    // zimage's sum_file_bytes_with_prefix.
    static std::size_t sum_file_bytes_with_prefix(const SafetensorsFile& f,
                                                  const std::string& prefix) {
        std::size_t total = 0;
        for (const auto& k : f.keys()) {
            if (k.compare(0, prefix.size(), prefix) == 0) {
                if (auto e = f.get(k)) total += e->bytes;
            }
        }
        return total;
    }

    // Streaming footprint = resident head/tail (device-guarded, excludes the
    // CPU-resident streamed blocks) + (prefetch_depth + 1) × one streamed
    // block's file bytes. dit_prefetch_depth==0 means auto (BlockPrefetcher
    // caps ≤ D); assume 2 (→ conc 3) to be defensive, matching zimage.
    std::size_t streaming_footprint(std::size_t resident_bytes,
                                    std::size_t one_block_file_bytes) const {
        const int conc = (dit_prefetch_depth > 0 ? dit_prefetch_depth : 2) + 1;
        return resident_bytes
             + static_cast<std::size_t>(conc) * one_block_file_bytes;
    }

    void unload_qwen_inner() {
        if (qwen_loaded) {
            spdlog::info("[{}] unloading Flux2 Qwen3-8B", device.str());
            if (tok_qwen != VRAMRegistry::kInvalidToken) {
                if (auto* reg = vram_registry_for(device)) reg->forget(tok_qwen);
                tok_qwen = VRAMRegistry::kInvalidToken;
            }
            qwen = Qwen3Model(nullptr); qwen_loaded = false; empty_cache();
        }
    }
    void unload_dit_inner() {
        if (dit_loaded) {
            spdlog::info("[{}] unloading Flux2 DiT", device.str());
            if (tok_dit != VRAMRegistry::kInvalidToken) {
                if (auto* reg = vram_registry_for(device)) reg->forget(tok_dit);
                tok_dit = VRAMRegistry::kInvalidToken;
            }
            dit = Flux2DiT(nullptr); dit_loaded = false;
            dit_file.reset();
            empty_cache();
        }
    }
    void unload_vae_inner() {
        if (vae_loaded) {
            spdlog::info("[{}] unloading Flux2 VAE", device.str());
            // The VAE is now content-shared in flux2_vae_cache(): the registry token
            // + entry belong to the CACHE, not this pipeline. Just drop our holder ref
            // (and forget our token reference WITHOUT touching the registry) — the
            // cache's eviction hook reclaims the GPU copy once the last holder
            // (use_count) releases. reg->forget here would yank the cache's entry.
            tok_vae = VRAMRegistry::kInvalidToken;
            vae = Flux2VAE(nullptr); vae_loaded = false; empty_cache();
        }
    }

    VRAMRegistry::Token register_flux2_bytes(const char* subkind,
                                             const std::string& label,
                                             std::size_t bytes,
                                             std::function<void()> unload_hook)
    {
        auto* reg = vram_registry_for(device);
        if (!reg) return VRAMRegistry::kInvalidToken;
        VRAMRegistry::Entry e;
        e.family  = "flux2";
        e.subkind = subkind;
        e.label   = label;
        e.bytes   = bytes;
        // Flux2 components are single-owner — wrap the void hook to always report freed.
        e.unload  = [h = std::move(unload_hook)]() -> bool { if (h) h(); return true; };
        return reg->register_entry(std::move(e));
    }

    // ---- Qwen3-8B (streamed) ----
    // Allocate GPU storage ONLY for non-`layers.*` params (embed_tokens
    // + final norm). Layers are CPU-empty until the streaming forward
    // copies them in. Same pattern z-image uses for Qwen3-4B.
    Qwen3Model& load_qwen() {
        if (qwen_loaded) return qwen;
        if (!bundle.text_encoder) throw std::runtime_error("Flux2: no text encoder");
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading Flux2 Qwen3-8B (streaming layers)", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_TEXT_ENCODER, stage_model_or("Qwen3-8B"));
        qwen = Qwen3Model(
            /*vocab=*/151936, /*hidden=*/4096, /*num_layers=*/36,
            /*num_heads=*/32, /*num_kv=*/8, /*head_dim=*/128,
            /*intermediate=*/12288, /*rope_theta=*/1000000.0, /*max_pos=*/40960);
        {
            torch::NoGradGuard ng;
            for (auto& kv : qwen->named_parameters(/*recurse=*/true)) {
                auto& t = kv.value();
                if (!t.defined() || t.numel() == 0) continue;
                if (kv.key().rfind("layers.", 0) == 0) continue;
                const auto tdt = at::isFloatingType(t.scalar_type())
                    ? inference_dtype : t.scalar_type();
                t.set_data(at::empty(t.sizes(),
                    at::TensorOptions().device(device).dtype(tdt)));
            }
            // Load embed + norm
            for (auto& kv : qwen->named_parameters(/*recurse=*/true)) {
                auto& dst = kv.value();
                if (!dst.defined() || dst.numel() == 0) continue;
                if (kv.key().rfind("layers.", 0) == 0) continue;
                const std::string file_key = "model." + kv.key();
                auto entry = bundle.text_encoder->get(file_key);
                if (!entry) { spdlog::warn("Qwen3-8B missing: {}", file_key); continue; }
                auto cpu = bundle.text_encoder->materialize(file_key);
                if (cpu.scalar_type() != dst.scalar_type()) cpu = cpu.to(dst.scalar_type());
                dst.data().copy_(cpu, /*non_blocking=*/true);
            }
            if (device.is_cuda()) {
                c10::cuda::CUDAGuard g(device);
                torch::cuda::synchronize(device.index());
            }
        }
        // Streaming source — layers load per-forward through BlockPrefetcher.
        Qwen3StreamingSource src;
        src.file = bundle.text_encoder.get();
        src.is_fp8_mixed = bundle.text_encoder->get(
            "model.layers.0.mlp.gate_proj.weight_scale").has_value();
        src.device = device;
        src.dtype = inference_dtype;
        src.prefetch_depth = dit_prefetch_depth;
        qwen->set_streaming_source(std::move(src));
        qwen_loaded = true;

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        // Real footprint: GPU-resident embed/norm (device-guarded; the streamed
        // layers sit CPU-side, excluded) + a streaming-peak window for the
        // layers in flight. NOT the full declared 8B footprint — that would
        // make the ledger evict Qwen3 after every encode.
        const std::size_t resident = resident_module_bytes(*qwen, device);
        const std::size_t layer0 = sum_file_bytes_with_prefix(
            *bundle.text_encoder, "model.layers.0.");
        const auto bytes = streaming_footprint(resident, layer0);
        spdlog::info("[{}] Flux2 Qwen3-8B loaded in {} ms (resident={:.1f} MiB + "
                     "stream-peak over {:.1f} MiB/layer = {:.1f} MiB)",
                     device.str(), ms, resident / (1024.0 * 1024.0),
                     layer0 / (1024.0 * 1024.0), bytes / (1024.0 * 1024.0));
        tok_qwen = register_flux2_bytes("qwen3_8b", "klein-9b",
            bytes, [this, life = life_]{ std::lock_guard<std::mutex> lk(life->m); if (!life->alive) return; unload_qwen_inner(); });
        return qwen;
    }

    // ---- Flux2 DiT (head/tail resident, blocks streamed per-forward) ----
    // Same trick as Qwen3: allocate GPU storage only for non-block params
    // (img_in, txt_in, time_in, modulations, final_layer). Blocks stay
    // CPU-empty; the sample() forward streams each block in/out.
    Flux2DiT& load_dit() {
        if (dit_loaded) return dit;
        if (!bundle.primary) throw std::runtime_error("Flux2: no DiT");
        const auto t0 = std::chrono::steady_clock::now();
        spdlog::info("[{}] loading Flux2 DiT (streaming blocks)", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_DIT, stage_model_or("Flux2 DiT"));
        Klein9BParams params;   // klein-9b-kv has identical arch to klein-9b
        dit = Flux2DiT(params);
        dit_file = bundle.primary;
        auto is_block = [](const std::string& k) {
            return k.rfind("double_blocks.", 0) == 0
                || k.rfind("single_blocks.", 0) == 0;
        };
        {
            torch::NoGradGuard ng;
            for (auto& kv : dit->named_parameters(/*recurse=*/true)) {
                auto& t = kv.value();
                if (!t.defined() || t.numel() == 0) continue;
                if (is_block(kv.key())) continue;
                const auto tdt = at::isFloatingType(t.scalar_type())
                    ? inference_dtype : t.scalar_type();
                t.set_data(at::empty(t.sizes(),
                    at::TensorOptions().device(device).dtype(tdt)));
            }
            for (auto& kv : dit->named_parameters(/*recurse=*/true)) {
                auto& dst = kv.value();
                if (!dst.defined() || dst.numel() == 0) continue;
                if (is_block(kv.key())) continue;
                auto entry = dit_file->get(kv.key());
                if (!entry) { spdlog::warn("Flux2 DiT missing resident: {}", kv.key()); continue; }
                auto cpu = dit_file->materialize(kv.key());
                if (cpu.scalar_type() != dst.scalar_type()) cpu = cpu.to(dst.scalar_type());
                dst.data().copy_(cpu, /*non_blocking=*/true);
            }
            if (device.is_cuda()) {
                c10::cuda::CUDAGuard g(device);
                torch::cuda::synchronize(device.index());
            }
        }
        dit_loaded = true;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        // Real footprint: GPU-resident head/tail (device-guarded; the streamed
        // double/single blocks sit CPU-side, excluded) + a streaming-peak
        // window sized off the LARGER of one double- vs one single-block.
        const std::size_t resident = resident_module_bytes(*dit, device);
        const std::size_t db0 = sum_file_bytes_with_prefix(*dit_file, "double_blocks.0.");
        const std::size_t sb0 = sum_file_bytes_with_prefix(*dit_file, "single_blocks.0.");
        const std::size_t block0 = std::max(db0, sb0);
        const auto bytes = streaming_footprint(resident, block0);
        spdlog::info("[{}] Flux2 DiT loaded in {} ms (resident={:.1f} MiB + "
                     "stream-peak over {:.1f} MiB/block = {:.1f} MiB, blocks streamed)",
                     device.str(), ms, resident / (1024.0 * 1024.0),
                     block0 / (1024.0 * 1024.0), bytes / (1024.0 * 1024.0));
        tok_dit = register_flux2_bytes("flux2_dit", "klein-9b",
            bytes, [this, life = life_]{ std::lock_guard<std::mutex> lk(life->m); if (!life->alive) return; unload_dit_inner(); });
        return dit;
    }

    // ---- Flux2 VAE (fully resident, ~336 MB at fp32) ----
    Flux2VAE& load_vae() {
        if (vae_loaded) return vae;
        if (!bundle.vae) throw std::runtime_error("Flux2: no VAE");
        spdlog::info("[{}] loading Flux2 VAE", device.str());
        ComponentLoadScope load_scope(StageKind::LOAD_VAE, stage_model_or("Flux2 VAE"));

        // §7.6.2 content-addressed shared VAE. Key on the source file's size/mtime
        // fingerprint (content_tag) — a byte-identical VAE across checkpoints resolves
        // to ONE refcounted GPU copy. src_pin = the bundle's VAE SafetensorsFile so the
        // raw source can't dangle while the module is cached. The Flux2 VAE loads fp32.
        const auto payload = payload_hash_of(
            content_tag(bundle.vae->path()) + ":vae");
        auto loaded = flux2_vae_cache().get(
            payload, device, torch::kFloat32, "vae",
            stage_model_or("Flux2 VAE"), /*evict_priority=*/1.0,
            bundle.vae,   // src_pin (type-erased; lifetime only)
            [src = bundle.vae](Flux2VAE& m, torch::Device dev, c10::ScalarType dt) {
                m = Flux2VAE();
                m->to(dev);
                auto stats = load_state_dict_with_prefix(
                    *m, *src, /*prefix=*/"", dev, dt);
                for (const auto& miss : stats.missing)
                    spdlog::warn("Flux2 VAE missing: {}", miss);
            },
            /*family=*/"flux2");
        vae        = loaded.model;
        tok_vae    = loaded.token;
        vae_loaded = true;
        return vae;
    }

    // ---- DiT block streaming helpers (replicate test_flux2's lambdas) ----
    void stream_load_block(torch::nn::Module& block,
                           const std::string& block_prefix) {
        torch::NoGradGuard ng;
        for (auto& kv : block.named_parameters(/*recurse=*/true)) {
            auto& dst = kv.value();
            if (!dst.defined()) continue;
            const std::string fkey = block_prefix + kv.key();
            auto entry = dit_file->get(fkey);
            if (!entry) { spdlog::warn("flux2 dit block missing: {}", fkey); continue; }
            std::vector<int64_t> sizes(entry->shape.begin(), entry->shape.end());
            dst.set_data(at::empty(sizes,
                at::TensorOptions().device(device).dtype(inference_dtype)));
            auto cpu = dit_file->materialize(fkey);
            if (cpu.scalar_type() != inference_dtype) cpu = cpu.to(inference_dtype);
            dst.data().copy_(cpu, /*non_blocking=*/true);
        }
        c10::cuda::CUDAGuard g(device);
        torch::cuda::synchronize(device.index());
    }
    void stream_unload_block(torch::nn::Module& block) {
        torch::NoGradGuard ng;
        for (auto& kv : block.named_parameters(/*recurse=*/true)) {
            auto& dst = kv.value();
            if (!dst.defined()) continue;
            dst.set_data(at::empty({1},
                at::TensorOptions().device(torch::kCPU).dtype(dst.scalar_type())));
        }
    }

    // ---- Full streamed DiT forward (mirrors test_flux2's logic) ----
    torch::Tensor dit_forward_streamed(const torch::Tensor& x,
                                       const torch::Tensor& x_ids,
                                       const torch::Tensor& t_in,
                                       const torch::Tensor& ctx_in,
                                       const torch::Tensor& ctx_ids,
                                       const torch::Tensor& guidance,
                                       const Klein9BParams& params)
    {
        const int64_t num_txt = ctx_in.size(1);
        auto time_emb = timestep_embedding(t_in, 256);
        auto vec = dit->time_in->forward(time_emb);
        if (params.use_guidance_embed) {
            auto g_emb = timestep_embedding(guidance, 256);
            vec = vec + dit->guidance_in->forward(g_emb);
        }
        auto mod_img = dit->double_stream_modulation_img->forward(vec);
        auto mod_txt = dit->double_stream_modulation_txt->forward(vec);
        auto mod_sgl = dit->single_stream_modulation->forward(vec).first;

        auto img = dit->img_in->forward(x);
        auto txt = dit->txt_in->forward(ctx_in);
        auto pe_x   = dit->pe_embedder.forward(x_ids);
        auto pe_ctx = dit->pe_embedder.forward(ctx_ids);

        for (size_t i = 0; i < dit->double_blocks->size(); ++i) {
            auto* blk = dit->double_blocks[i]->as<DoubleStreamBlockImpl>();
            const std::string prefix = "double_blocks." + std::to_string(i) + ".";
            stream_load_block(*blk, prefix);
            auto r = blk->forward(img, txt, pe_x, pe_ctx, mod_img, mod_txt);
            img = r.first; txt = r.second;
            stream_unload_block(*blk);
        }
        auto stream = torch::cat({txt, img}, /*dim=*/1);
        auto pe_full = torch::cat({pe_ctx, pe_x}, /*dim=*/2);
        for (size_t i = 0; i < dit->single_blocks->size(); ++i) {
            auto* blk = dit->single_blocks[i]->as<SingleStreamBlockImpl>();
            const std::string prefix = "single_blocks." + std::to_string(i) + ".";
            stream_load_block(*blk, prefix);
            stream = blk->forward(stream, pe_full, mod_sgl);
            stream_unload_block(*blk);
        }
        auto img_out = stream.slice(/*dim=*/1, num_txt);
        return dit->final_layer->forward(img_out, vec);
    }

    // ---- End-to-end generate ----
    GeneratedImage generate(const GenerateParams& req) {
        c10::cuda::CUDAGuard g(device);
        torch::NoGradGuard ng;
        // Resolve the seed once. -1 means "pick a random seed" (A1111
        // convention). Any other value — including negative ints from the
        // bot's signed-int32 GetRandomInt32 — is a valid seed and must
        // pass through unchanged.
        int64_t effective_seed = req.seed;
        if (effective_seed == -1) {
            std::random_device rd;
            effective_seed = (static_cast<int64_t>(rd()) << 32) | rd();
            if (effective_seed < 0) effective_seed = -effective_seed;
        }
        // audit: do NOT seed the process-global torch RNG — noise is drawn from the per-device
        // make_job_generator(effective_seed) below; the global manual_seed/cuda::manual_seed was a
        // cross-job data race (two concurrent generates clobbering shared state) and nothing reads it.

        // ---- Tokenize + Qwen3-8B encode ----
        auto chat = tokenizer.apply_chat_template(req.positive_prompt,
                                                  /*enable_thinking=*/false);
        auto ids = tokenizer.encode(chat);
        if (static_cast<int>(ids.size()) > kMaxLength) ids.resize(kMaxLength);
        while (static_cast<int>(ids.size()) < kMaxLength) ids.push_back(kPadId);
        auto input_ids = torch::tensor(ids,
            torch::TensorOptions().dtype(torch::kInt64))
            .reshape({1, kMaxLength}).to(device);

        load_qwen();
        auto ctx = qwen->encode_concat_layers(input_ids,
            {kQwenLayer1, kQwenLayer2, kQwenLayer3});

        // Build sampling inputs. Variation-seed-aware noise — A1111
        // subseed semantics carry over even though Flux2 is rectified-flow
        // (not diffusion). The slerp interpolates between two random
        // initial-noise tensors as for SDXL/Z-Image.
        const int Hlat = req.height / kVaeStride;
        const int Wlat = req.width  / kVaeStride;
        const int L_img = Hlat * Wlat;
        auto gen = foxburrow::make_job_generator(device, static_cast<uint64_t>(effective_seed));
        auto noise = foxburrow::build_init_noise_for(gen,
            req.subseed, req.subseed_strength,
            {1, L_img, kInChannels}, device).to(inference_dtype);
        auto img_ids = make_img_ids(/*B=*/1, Hlat, Wlat, device);
        auto txt_ids = make_txt_ids(/*B=*/1, kMaxLength, device);

        // Use req.steps if set, else 4 (klein is step-distilled).
        const int steps = std::max(1, req.steps > 0 ? req.steps : 4);
        auto schedule = get_schedule(steps, L_img);

        // ---- DiT sample ----
        load_dit();
        Klein9BParams params;
        auto img_lat = noise;
        auto guidance = torch::Tensor{};   // klein 9b: use_guidance_embed=false
        for (int step = 0; step < steps; ++step) {
            const double t_curr = schedule[step];
            const double t_prev = schedule[step + 1];
            auto t_vec = torch::full({1}, t_curr,
                torch::TensorOptions().dtype(inference_dtype).device(device));
            auto pred = dit_forward_streamed(
                img_lat, img_ids, t_vec, ctx, txt_ids, guidance, params);
            img_lat = img_lat + (t_prev - t_curr) * pred;
        }

        // ---- VAE decode ----
        load_vae();
        auto z = img_lat.transpose(1, 2).contiguous()
                 .reshape({1, kInChannels, Hlat, Wlat})
                 .to(torch::kFloat32);
        auto img_out = vae->decode(z);

        // ---- Convert to GeneratedImage ----
        img_out = (img_out.clamp(-1.0, 1.0) + 1.0) * 127.5;
        img_out = img_out.clamp(0.0, 255.0).to(torch::kByte).cpu();
        img_out = img_out.squeeze(0).permute({1, 2, 0}).contiguous();
        const int H = img_out.size(0);
        const int W = img_out.size(1);
        GeneratedImage out;
        out.width  = W;
        out.height = H;
        const size_t nbytes = static_cast<size_t>(H) * W * 3;
        out.rgb.resize(nbytes);
        std::memcpy(out.rgb.data(), img_out.data_ptr<uint8_t>(), nbytes);
        return out;
    }
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
Flux2Pipeline::Flux2Pipeline(torch::Device device,
                             c10::ScalarType inference_dtype,
                             const Qwen3Tokenizer& tokenizer)
    : impl_(std::make_unique<Impl>(device, inference_dtype, tokenizer)) {}

Flux2Pipeline::~Flux2Pipeline() = default;

void Flux2Pipeline::set_bundle(Bundle bundle) {
    // Identity short-circuit (same trick z-image uses): if all three
    // shared_ptrs are identical to the current bundle, the components
    // are still valid — no need to evict.
    const bool same = impl_->bundle.primary      == bundle.primary
                   && impl_->bundle.vae          == bundle.vae
                   && impl_->bundle.text_encoder == bundle.text_encoder;
    // audit: key the short-circuit on bundle IDENTITY (like Z-Image), not on all-three-loaded. The
    // stage path deliberately drops Qwen3 mid-gen (stage_dit_sample → unload_qwen_inner), so requiring
    // qwen_loaded fell through on every consecutive same-checkpoint gen and unconditionally evicted the
    // still-resident 9B DiT + VAE → a full klein-9b cold reload (~9.9s/16.5s) each time. The lazy
    // loaders re-load Qwen3 on demand, so a stage that dropped it won't cascade-evict the valid DiT/VAE.
    if (same && impl_->bundle.primary) {
        return;
    }
    impl_->unload_qwen_inner();
    impl_->unload_dit_inner();
    impl_->unload_vae_inner();
    impl_->bundle = std::move(bundle);
}

void Flux2Pipeline::invalidate_loaded() {
    impl_->unload_qwen_inner();
    impl_->unload_dit_inner();
    impl_->unload_vae_inner();
}

GeneratedImage Flux2Pipeline::generate(const GenerateParams& req) {
    return impl_->generate(req);
}

// ---- Stage entry points (mirror Z-Image's stage_* layout) ----
//
// Each Stage subclass in src/stage_decomposers.cpp dispatches into exactly
// one of these. Calling them in sequence on the same GPU reproduces
// what impl_->generate() does — byte-identical output is the contract.

torch::Tensor Flux2Pipeline::stage_text_encode(const GenerateParams& req)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    auto chat = impl_->tokenizer.apply_chat_template(req.positive_prompt,
                                                     /*enable_thinking=*/false);
    auto ids = impl_->tokenizer.encode(chat);
    if (static_cast<int>(ids.size()) > kMaxLength) ids.resize(kMaxLength);
    while (static_cast<int>(ids.size()) < kMaxLength) ids.push_back(kPadId);
    auto input_ids = torch::tensor(ids,
        torch::TensorOptions().dtype(torch::kInt64))
        .reshape({1, kMaxLength}).to(device);
    impl_->load_qwen();
    return impl_->qwen->encode_concat_layers(input_ids,
        {kQwenLayer1, kQwenLayer2, kQwenLayer3});
}

torch::Tensor Flux2Pipeline::stage_init_latent(const GenerateParams& req)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    int64_t effective_seed = req.seed;
    if (effective_seed == -1) {
        std::random_device rd;
        effective_seed = (static_cast<int64_t>(rd()) << 32) | rd();
        if (effective_seed < 0) effective_seed = -effective_seed;
    }
    torch::manual_seed(static_cast<uint64_t>(effective_seed));
    if (device.is_cuda()) torch::cuda::manual_seed(
        static_cast<uint64_t>(effective_seed));
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    const int L_img = Hlat * Wlat;
    auto gen = foxburrow::make_job_generator(device,
        static_cast<uint64_t>(effective_seed));
    return foxburrow::build_init_noise_for(gen,
        req.subseed, req.subseed_strength,
        {1, L_img, kInChannels}, device).to(impl_->inference_dtype);
}

torch::Tensor Flux2Pipeline::stage_dit_sample(const GenerateParams& req,
                                              const torch::Tensor& text_ctx,
                                              const torch::Tensor& init_noise)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    // Qwen3 weights are large; the original generate() drops them
    // before loading the DiT. Same here.
    impl_->unload_qwen_inner();
    // Reserve transient DiT activation against the ledger (one authority).
    // Held across the sampling loop (function scope). No probe — DiT peak is
    // mid-loop and freed by return, so the pessimistic seed is the authority.
    const std::size_t f2_dit_seed = static_cast<std::size_t>(
        vram_coeff::kFlux2DitSeedBpp * double(req.width) * double(req.height));
    VRAMReservation dit_hold;
    if (auto* reg = vram_registry_for(device)) {
        const StagePeakMeter::Key dit_key{
            "flux2:dit_denoise", hash_shape({req.height, req.width})};
        const std::size_t dit_act =
            vram_cost::resolve(reg->peaks(), dit_key, f2_dit_seed, 0).transient_bytes;
        dit_hold = ensure_vram_for_stage(dit_act, {Component::DiT});
    }
    impl_->load_dit();
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    const int L_img = Hlat * Wlat;
    auto img_ids = make_img_ids(/*B=*/1, Hlat, Wlat, device);
    auto txt_ids = make_txt_ids(/*B=*/1, kMaxLength, device);
    const int steps = std::max(1, req.steps > 0 ? req.steps : 4);
    auto schedule = get_schedule(steps, L_img);
    Klein9BParams params;
    auto img_lat = init_noise;
    auto guidance = torch::Tensor{};
    for (int step = 0; step < steps; ++step) {
        const double t_curr = schedule[step];
        const double t_prev = schedule[step + 1];
        auto t_vec = torch::full({1}, t_curr,
            torch::TensorOptions().dtype(impl_->inference_dtype).device(device));
        auto pred = impl_->dit_forward_streamed(
            img_lat, img_ids, t_vec, text_ctx, txt_ids, guidance, params);
        img_lat = img_lat + (t_prev - t_curr) * pred;
    }
    return img_lat;
}

torch::Tensor Flux2Pipeline::stage_vae_decode(const GenerateParams& req,
                                              const torch::Tensor& img_lat)
{
    c10::cuda::CUDAGuard g(impl_->device);
    torch::NoGradGuard ng;
    const auto device = impl_->device;
    impl_->load_vae();
    const int Hlat = req.height / kVaeStride;
    const int Wlat = req.width  / kVaeStride;
    auto z = img_lat.transpose(1, 2).contiguous()
             .reshape({1, kInChannels, Hlat, Wlat})
             .to(torch::kFloat32);

    // Reserve the transient VAE decode peak against the ledger + probe it
    // (the accumulator is held to end-of-decode, so the probe captures the
    // real peak and ratchets future reservations). One authority.
    const std::size_t f2_vae_seed = static_cast<std::size_t>(
        vram_coeff::kFlux2VaeDecodeSeedBpp * double(req.width) * double(req.height));
    const StagePeakMeter::Key vae_key{
        "flux2:vae_decode", hash_shape({req.height, req.width})};
    auto* reg = vram_registry_for(device);
    VRAMReservation vae_hold;
    if (reg) {
        const std::size_t vae_act =
            vram_cost::resolve(reg->peaks(), vae_key, f2_vae_seed, 0).transient_bytes;
        vae_hold = ensure_vram_for_stage(vae_act, {Component::VAE});
    }
    std::optional<StagePeakMeter::Probe> probe;
    if (reg) probe.emplace(reg->peaks(), vae_key);
    auto img = impl_->vae->decode(z);
    if (device.is_cuda()) {
        c10::cuda::CUDAGuard sg(device);
        torch::cuda::synchronize(device.index());
    }
    if (probe) probe->sample();
    return img;
}

GeneratedImage Flux2Pipeline::stage_pack_image(const GenerateParams& /*req*/,
                                               const torch::Tensor& img_out_in)
{
    auto img_out = (img_out_in.clamp(-1.0, 1.0) + 1.0) * 127.5;
    img_out = img_out.clamp(0.0, 255.0).to(torch::kByte).cpu();
    img_out = img_out.squeeze(0).permute({1, 2, 0}).contiguous();
    const int H = img_out.size(0);
    const int W = img_out.size(1);
    GeneratedImage out;
    out.width  = W;
    out.height = H;
    const size_t nbytes = static_cast<size_t>(H) * W * 3;
    out.rgb.resize(nbytes);
    std::memcpy(out.rgb.data(), img_out.data_ptr<uint8_t>(), nbytes);
    return out;
}

void Flux2Pipeline::set_dit_prefetch_depth(int n) {
    impl_->dit_prefetch_depth = n;
}

torch::Device Flux2Pipeline::device() const { return impl_->device; }
c10::ScalarType Flux2Pipeline::inference_dtype() const { return impl_->inference_dtype; }
const Qwen3Tokenizer& Flux2Pipeline::tokenizer() const { return impl_->tokenizer; }
const Pipeline::Bundle& Flux2Pipeline::current_bundle() const { return impl_->bundle; }

Qwen3Model& Flux2Pipeline::load_qwen() { return impl_->load_qwen(); }
void Flux2Pipeline::unload_qwen()      { impl_->unload_qwen_inner(); }
bool Flux2Pipeline::qwen_loaded() const { return impl_->qwen_loaded; }
VRAMRegistry::Token Flux2Pipeline::qwen_token() const { return impl_->tok_qwen; }

Flux2DiT& Flux2Pipeline::load_dit() { return impl_->load_dit(); }
void Flux2Pipeline::unload_dit()    { impl_->unload_dit_inner(); }
bool Flux2Pipeline::dit_loaded() const { return impl_->dit_loaded; }
VRAMRegistry::Token Flux2Pipeline::dit_token() const { return impl_->tok_dit; }

Flux2VAE& Flux2Pipeline::load_vae() { return impl_->load_vae(); }
void Flux2Pipeline::unload_vae()    { impl_->unload_vae_inner(); }
bool Flux2Pipeline::vae_loaded() const { return impl_->vae_loaded; }
VRAMRegistry::Token Flux2Pipeline::vae_token() const { return impl_->tok_vae; }

VRAMReservation Flux2Pipeline::ensure_vram_for_stage(std::size_t activation_bytes,
                                          const std::set<Component>& keep)
{
    // Reserve the transient activation peak against the deterministic ledger
    // (same machinery as SDXL/Z-Image). hard_active = the keep set's loaded
    // tokens so they're never evicted mid-stage. Returns an RAII reservation
    // the caller must hold across the forward.
    auto* reg = vram_registry_for(impl_->device);
    if (!reg) return {};
    std::unordered_set<VRAMRegistry::Token> hard;
    for (auto c : keep) {
        VRAMRegistry::Token tk = VRAMRegistry::kInvalidToken;
        switch (c) {
            case Component::Qwen3: tk = impl_->tok_qwen; break;
            case Component::DiT:   tk = impl_->tok_dit;  break;
            case Component::VAE:   tk = impl_->tok_vae;  break;
        }
        if (tk != VRAMRegistry::kInvalidToken) hard.insert(tk);
    }
    constexpr std::size_t kCudnnWs = 256ULL * 1024 * 1024;
    const std::size_t hold = activation_bytes + kCudnnWs;
    return reg->reserve_activation(hold, hold, hard, /*soft_active=*/{});
}

}  // namespace foxburrow
