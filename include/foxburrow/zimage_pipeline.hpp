#pragma once

#include "foxburrow/pipeline.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <memory>

namespace foxburrow {

// Forward declarations (real definitions come in separate headers).
struct Qwen3Tokenizer;
class Qwen3ComponentManager;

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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace foxburrow
