#pragma once

// Per-kind operator parameters for foxburrow's atomic ops.
//
// Each foxburrow::Job subclass (TagJob, UpscaleJob, BgremoveJob,
// CaptionJob) populates one of these structs and calls the matching
// foxburrow::run_* function. The legacy variant-based Job, JobStore,
// per-kind JobKind enum, and PipelineStage progress hook are gone —
// the foxburrow WorkQueue owns Job state directly.

#include <cstdint>
#include <string>
#include <vector>

namespace foxburrow {

struct UpscaleParams {
    std::string upscaler_name;          // e.g. "RealESRGAN_x2plus"
    std::vector<std::uint8_t> input;    // PNG/JPEG bytes
    // Optional engine override for benchmarking ("" → auto-pick).
    std::string forced_engine;
    int tile_size_override = 0;         // 0 = auto
    int tile_pad = 10;
    int tile_batch_override = 0;        // 0 = use default
    bool channels_last = true;
};

struct TagParams {
    std::string tagger_name;            // "" → default JTP_PILOT2 if present
    std::vector<std::uint8_t> input;
    float threshold = 0.2f;
    int top_k = 250;
};

struct BgremoveParams {
    std::string bgremover_name;         // "" → first available
    std::vector<std::uint8_t> input;
    std::string output_format = "rgba"; // "rgba" | "alpha"
};

struct CaptionParams {
    std::vector<std::uint8_t> input;
    std::string model;   // VLM model name (routes JoyCaption vs Qwen2.5-VL)
    std::string system_prompt = "You are a helpful image captioner.";
    std::string user_prompt   = "Write a descriptive caption for this image in a formal tone.";
    int    max_new_tokens = 256;
    double temperature    = 0.6;
    double top_p          = 0.9;
    std::int64_t seed     = -1;
};

}  // namespace foxburrow
