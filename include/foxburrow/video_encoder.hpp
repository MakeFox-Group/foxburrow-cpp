#pragma once

// GPU-resident H.264 video encoder (NVENC) with in-memory MP4 muxing.
//
// Design constraint that drives everything in here: raw frames must NEVER cross
// PCIe. Production boxes have weak CPUs and a congested PCIe fabric, so the only
// thing that travels host-ward is the compressed bitstream. Concretely that means:
//
//   • The RGB->NV12 colour conversion runs as a CUDA kernel (src/rgb_to_nv12.cu)
//     directly on the tensor's device memory.
//   • NVENC consumes that NV12 surface as a registered CUDA device pointer.
//   • Only nvEncLockBitstream output (a few hundred KiB per frame) is copied out.
//
// See src/video_encoder.cpp for the CUDA-context subtleties (primary context) and
// the colour-space rationale (BT.709 limited + matching VUI).

#include <torch/torch.h>
#include "foxburrow/stage_resource_plan.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <memory>
#include <utility>
#include <vector>

namespace foxburrow {

struct VideoEncoderPool;

// Sets a card's NVENC limits: at most `count` sessions, none larger than
// max_width x max_height. Nothing is opened: a session is opened at a video's
// own size when one is needed, reused by a video as large or smaller, and
// closed when the card goes to other work (close_idle_video_encoders). Its
// driver memory is charged to the card's arena while it is open.
void initialize_video_encoder_pool(int device, int max_width, int max_height, int count);
// The card's session count limit.
std::size_t video_encoder_session_capacity(int device);
// Marks the card's idle sessions to be closed, their memory to go back to its
// arena (the scheduler: the card has turned to other work). Returns how many.
// Never closes one on the calling thread: a close waits for the card's queued
// work, and the scheduler must not. The mark wakes the card's own closer
// thread; a video that wants a marked session before its close begins reuses
// it instead, and each close that ends asks the scheduler for a pass.
std::size_t close_idle_video_encoders(int device) noexcept;
// Marks the card's idle sessions that fit none of `videos` (width, height),
// each of which would be replaced at an encode anyway: their memory goes back
// soon, for the videos' own stages before it (the scheduler: videos to run here).
std::size_t close_idle_video_encoders_fitting_none(int device,
                                                   const std::vector<std::pair<int, int>>& videos) noexcept;
// Call after all stage owners and deferred returns have retired. False means
// native resources remain quarantined and library exit handlers cannot run.
bool shutdown_video_encoder_pool() noexcept;
StageResourcePlan video_encoder_resource_plan(const std::vector<torch::Tensor>& inputs, int device);
// The (width, height) an encode's first input (its decoded clip, NCHW or NHWC RGB) is encoded at; throws
// when it is not a clip the encoder takes.
std::pair<int, int> video_encoder_frame_size(const std::vector<torch::Tensor>& inputs);

// A card's NVENC session promised to one encode (its execution owner) until that encode leases it or the
// promise is released. reuse: an idle open session at least the video's size, its surfaces already
// charged; otherwise a session slot to open at exactly the video's size (replacing an idle smaller one at
// the card's count when `replaces`).
struct NvencEarmark {
    std::uint64_t id = 0;
    bool reuse = false, replaces = false;
};
// Every NVENC session of a card was lost to an encoder fault (quarantined in use, held for process
// recovery): no earmark can ever be given there. Not a refusal to wait out: it fails the encode that asks.
struct NvencSessionsLost : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Earmarks a session for `execution` (the hold's owner name) or says why none can be: every session of
// the card is leased or earmarked (count reached), or the video exceeds the card's NVENC cap. Never
// blocks. Throws NvencSessionsLost.
std::optional<NvencEarmark> earmark_video_encoder(int device, int width, int height,
                                                  const std::string& execution, std::string& reason);
void release_video_encoder_earmark(std::uint64_t id) noexcept;   // idempotent

struct VideoEncodeParams {
    int width = 0;
    int height = 0;   // both must be even (4:2:0 chroma subsampling)
    int fps_num = 24;
    int fps_den = 1;
    int cq = 23;      // VBR target quality, 0..51 (lower = better), NVENC "targetQuality"
};

// Physical input-surface storage for this geometry, using the same pitch,
// ring count and allocation granularity as the encoder. Excludes codec-owned
// internal allocations. Persistent pool initialization owns this storage;
// codec-owned storage is retained within the final measured boot overhead.
std::size_t video_encoder_surface_bytes(int width, int height, int device);

// Encode a CUDA frame tensor to a complete, faststart (moov-before-mdat) MP4.
//
// `frames` must be a CUDA tensor shaped [T, H, W, 3] (NHWC) or [T, 3, H, W] (NCHW),
// with dtype uint8 / float16 / bfloat16 / float32. Float values are interpreted as
// [0,1]; uint8 as [0,255]. p.width/p.height must match the tensor's spatial dims
// and must both be even.
//
// Throws std::runtime_error with a descriptive message on any failure (no NVENC,
// unsupported tensor, session exhaustion, encode error, mux error).
std::vector<std::uint8_t> encode_video_h264(const torch::Tensor& frames,
                                            const VideoEncodeParams& p);

// As above, with a soundtrack muxed in as an AAC-LC track. Submits the clip to
// NVENC in chunks straight from VRAM, so no raw frame crosses PCIe — only the
// compressed bitstream comes back. `waveform` is [C, L] float in [-1, 1]; an
// undefined or empty tensor yields a plain video-only MP4.
std::vector<std::uint8_t> encode_video_h264_with_audio(const torch::Tensor& frames,
                                                       const torch::Tensor& waveform,
                                                       int sample_rate,
                                                       const VideoEncodeParams& p);

// Streaming variant of the above: borrow one initialized session, push frames into it as
// they are produced, and get the finished MP4 back at the end.
//
// This exists so that callers do not have to materialise the whole [T,3,H,W] clip
// in VRAM before encoding. At 1280x704x121 that buffer alone is ~650 MiB, and the
// torch::cat that builds it transiently doubles that — on a 12 GiB card, next to a
// video VAE that is already near the ceiling, it is the difference between fitting
// and OOM. Encode each chunk the moment it exists and drop it.
//
// Usage (inside the encode's hold: an earmark of its card's session, earmark_video_encoder, taken for the
// execution the encode runs under, fb::ExecutionScope; the engine's is Gpu::EncodeHold. A session
// constructed under an execution with no earmark is refused):
//     VideoEncoderSession enc({.width=W, .height=H, .fps_num=24}, dev);
//     enc.submit(first_chunk);   // [1,3,H,W]
//     enc.submit(next_chunk);    // [4,3,H,W]  ... any number of frames per call
//     std::vector<std::uint8_t> mp4 = enc.finish();
//
// Notes:
//   • p.width and p.height are REQUIRED here (both > 0, both even): the session
//     opens before any frame exists, so the geometry cannot be inferred.
//   • The total frame count is never needed in advance; timing and the chunk-offset
//     tables are built incrementally and finalised in finish().
//   • Not thread-safe. One session belongs to one producer thread.
//   • The session borrows the pool entry its execution's earmark names (an idle one reused, or one
//     opened at the video's size) until finish() proves completion.
//     Unfinished or failed submissions retain that entry through retirement.
//   • submit()/finish() throw std::runtime_error on failure. The destructor never
//     throws; if it has to clean up an unfinished session it logs and swallows.
class VideoEncoderSession {
public:
    // Leases the session earmarked for the current execution. The requested
    // geometry must fit the card's INI envelope; submitted tensors stay on this device.
    VideoEncoderSession(const VideoEncodeParams& p, int device_index);
    ~VideoEncoderSession();

    VideoEncoderSession(const VideoEncoderSession&) = delete;
    VideoEncoderSession& operator=(const VideoEncoderSession&) = delete;
    VideoEncoderSession(VideoEncoderSession&&) noexcept;
    VideoEncoderSession& operator=(VideoEncoderSession&&) noexcept;

    // Encode `frames`, a CUDA tensor shaped [t,H,W,3] or [t,3,H,W] with t >= 1 and
    // H/W matching the params. dtype uint8 (0..255) or float16/bfloat16/float32
    // (0..1). Layout and dtype may differ between calls. The tensor may be released
    // as soon as this returns.
    void submit(const torch::Tensor& frames);

    // Flush the encoder, mux, and return the complete faststart MP4. May be called
    // exactly once, and only after at least one frame has been submitted.
    std::vector<std::uint8_t> finish();

    // Frames handed to submit() so far.
    std::int64_t frames_submitted() const noexcept;

    // Attach a soundtrack. `waveform` is [C, L] float in [-1, 1] (or [L] mono).
    // Must be called before finish(); the samples are AAC-LC encoded and muxed
    // as a second track there, because the audio track cannot be added to the
    // MP4 until the encoder has produced its AudioSpecificConfig.
    //
    // This is the one CPU-side codec in this file. There is no NVENC equivalent
    // for audio, and the cost is bounded: a 5-second stereo clip is ~320 KiB of
    // PCM. The VIDEO still never leaves VRAM until it is already H.264.
    void set_audio(const torch::Tensor& waveform, int sample_rate);

private:
    friend struct VideoEncoderPool;
    struct Impl;
    struct ImplDeleter { void operator()(Impl*) const noexcept; };
    std::unique_ptr<Impl, ImplDeleter> impl_;
    std::int64_t submitted_ = 0;
};

// True when libnvidia-encode.so.1 is present AND the driver's max supported NVENC
// API version is >= the version this translation unit was built against. Cached
// after the first call. Callers should degrade gracefully (e.g. fall back to an
// animated PNG / CPU encoder) when this returns false rather than catching the
// exception from encode_video_h264().
bool nvenc_available();
// Native sessions retained by the initialized pools, including quarantined
// resources after failed completion. Idle entries still own their native state.
std::size_t nvenc_sessions_in_use();

}  // namespace foxburrow
