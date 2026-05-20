#pragma once

#include "foxburrow/pipeline.hpp"
#include "foxburrow/vram_registry.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>
#include <set>
#include <unordered_set>

namespace foxburrow {

// Forward declarations (real definitions come in separate headers).
struct Qwen3Tokenizer;
class  Qwen3ModelImpl;        struct Qwen3Model;
class  S3DiTImpl;             struct S3DiT;
class  FluxAutoencoderKLImpl; struct FluxAutoencoderKL;

// Z-Image family pipeline. Owns its component manager (Qwen3-4B encoder,
// S3-DiT transformer, Flux VAE) and a Qwen3 tokenizer reference.
//
// Bundle layout:
//   primary      → DiT safetensors
//   vae          → Flux VAE safetensors
//   text_encoder → Qwen3-4B safetensors
class ZImagePipeline : public Pipeline {
public:
    ZImagePipeline(torch::Device device,
                   c10::ScalarType inference_dtype,
                   const Qwen3Tokenizer& tokenizer);
    ~ZImagePipeline() override;

    ModelFamily family() const override { return ModelFamily::ZImage; }
    void set_bundle(Bundle bundle) override;
    void invalidate_loaded() override;
    GeneratedImage generate(const GenerateRequest& req) override;

    // Per-card BlockPrefetcher depth, passed to S3DiT's streaming source
    // when load_dit() runs. 0 = auto-tune from VRAM headroom. Set by the
    // dispatcher at pipeline creation time from the INI's
    // [GPU-...] prefetch_depth (with [defaults] fallback).
    void set_dit_prefetch_depth(int n);

    // ────────────────────────────────────────────────────────────────────
    // Stage-DAG accessors — used by zimage_stages.cpp when the stage
    // scheduler decomposes a Z-Image generate into per-op stages. The
    // monolithic generate() above remains a fallback for paths that
    // haven't been ported to stages.
    // ────────────────────────────────────────────────────────────────────

    torch::Device     device()           const;
    c10::ScalarType   inference_dtype()  const;
    const Qwen3Tokenizer& tokenizer()    const;
    const Bundle&     current_bundle()   const;

    Qwen3Model&         load_qwen();
    void                unload_qwen();
    bool                qwen_loaded()  const;
    VRAMRegistry::Token qwen_token()   const;

    S3DiT&              load_dit();
    void                unload_dit();
    bool                dit_loaded()   const;
    VRAMRegistry::Token dit_token()    const;

    FluxAutoencoderKL&  load_vae();
    void                unload_vae();
    bool                vae_loaded()   const;
    VRAMRegistry::Token vae_token()    const;

    // Which Z-Image component a stage WANTS to keep resident for the
    // duration of its run. Maps 1:1 onto the registered VRAMRegistry
    // entries on the pipeline's device (subkinds qwen3 / s3_dit /
    // flux_vae).
    enum class Component { Qwen3, DiT, VAE };

    // Mirror of ComponentManager::ensure_vram_for_stage for Z-Image:
    // tells the per-device VRAMRegistry to free `activation_bytes +
    // any unloaded component in `keep`` worth of room, using the
    // two-tier policy (hard_active = components in `keep` that are
    // loaded; soft_active = OTHER loaded Z-Image components, allowed
    // to evict only if the stale tier can't satisfy the deficit).
    void ensure_vram_for_stage(std::size_t activation_bytes,
                               const std::set<Component>& keep);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
