#pragma once

// End-to-end LTX-2.3 text-to-video, as a standalone CLI path.
//
// This exists for the same reason wan_generate.hpp does: it exercises the
// text encoder, DiT and TAE against real geometry and writes a real MP4,
// WITHOUT the scheduler, work queue or stage machinery in the way. When a
// generated clip is wrong, this is where you find out whether the model is
// wrong or the plumbing is.
//
// The staged (production) path decomposes the same work into
// text_encode -> dit_sample -> vae_decode -> encode_video so each component
// can be evicted independently; see the LTX stage decomposer.

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct LtxGenerateArgs {
    std::string model_dir = "models/ltx23";
    std::string checkpoint =
        "ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled.safetensors";
    std::string prompt;
    std::string negative;
    std::string image;            // optional init image -> I2V
    std::string lora;             // optional .safetensors
    double      lora_scale = 1.0;

    int width  = 1280;
    int height = 704;             // must be /32; 720 snaps down to 704
    int frames = 49;              // must be 8N-7
    int steps  = 8;               // the distilled 1.1 model is an 8-step model
    // 1.0 = no classifier-free guidance. The distilled model is trained to run
    // guidance-free; a second forward per step doubles cost for a model that
    // does not want it.
    double cfg   = 1.0;
    int64_t seed = -1;
    double  eta  = 0.0;      // distilled checkpoint: SamplerEulerAncestral[0,1]

    int device_index = 0;
    // 24: what the official blueprint conditions on (LTXVConditioning) and
    // outputs. The temporal rotary axis is in SECONDS, so this is not a
    // container detail — telling the model 15 changes the motion it generates.
    int fps = 25;
    int cq  = 23;

    std::string out = "ltx.mp4";
    std::string dump_frames;      // optional PNG dump directory
};

int ltx_generate(const LtxGenerateArgs& a);

}  // namespace foxburrow
