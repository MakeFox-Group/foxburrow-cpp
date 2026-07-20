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

#include <cstdint>
#include <vector>

namespace foxburrow {

struct VideoEncodeParams {
    int width = 0;
    int height = 0;   // both must be even (4:2:0 chroma subsampling)
    int fps_num = 24;
    int fps_den = 1;
    int cq = 23;      // VBR target quality, 0..51 (lower = better), NVENC "targetQuality"
};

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

// True when libnvidia-encode.so.1 is present AND the driver's max supported NVENC
// API version is >= the version this translation unit was built against. Cached
// after the first call. Callers should degrade gracefully (e.g. fall back to an
// animated PNG / CPU encoder) when this returns false rather than catching the
// exception from encode_video_h264().
bool nvenc_available();

}  // namespace foxburrow
