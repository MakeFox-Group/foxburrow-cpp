#pragma once

// Standalone Wan 2.2 TI2V-5B video generation, used to validate the whole path
// before it is decomposed into scheduler stages. See src/wan_generate.cpp for
// the phase/residency rationale.

#include <string>

namespace foxburrow {

struct WanGenerateArgs {
    std::string models_dir  = "models/wan";
    std::string checkpoint  = "wan2.2_ti2v_5B_fp16.safetensors";
    std::string lora;                       // empty = no LoRA
    float       lora_scale  = 1.0f;
    std::string init_image;                 // empty = pure T2V
    std::string prompt;
    std::string negative;
    std::string output      = "wan_out.mp4";
    std::string dump_frames;                // non-empty = also write PNGs here

    int    device_index = 0;
    int    width  = 704;
    int    height = 1280;
    int    frames = 121;                    // snapped to 4n+1
    int    steps  = 4;                      // turbo LoRA schedule
    double shift  = 8.0;                    // ComfyUI's Wan default
    double cfg    = 1.0;                    // turbo LoRA is distilled: no CFG
    long   seed   = 0;
    int    fps    = 24;
    int    cq     = 23;
    bool   fp8    = false;                  // quantize DiT blocks to E4M3
    std::string sampler = "euler";   // euler | dpmpp_2m | res_multistep
    bool   sage   = true;                   // SageAttention (--no-sage to disable)
    long   ffn_chunk = 8192;                // FFN token slice (0 = whole sequence)
};

int wan_generate(const WanGenerateArgs& args);

}  // namespace foxburrow
